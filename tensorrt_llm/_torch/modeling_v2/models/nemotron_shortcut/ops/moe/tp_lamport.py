# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lock-free dual-ring NVLink Lamport collectives for single-node TP2 / TP4 / TP8 decode.

Provides three fused kernels designed for dual-stream overlap on Rubin (SM107, 212 SMs) and
Blackwell GPUs without cross-stream collective serialization (`ar1_ev` / `ar2_ev`):

1. `tp_lamport_ar_rmsnorm` (dedicated `moe_stream` ring, bounded <= 32 CTAs):
   Fuses FP32 TP AllReduce + BF16-rounded RMSNorm + inline FP8/NVFP4 activation quantization
   (`plan_fc2`) with PDL support.
2. `tp_lamport_ar_wide_residual` (dedicated `main_stream` ring, bounded <= 32 CTAs):
   Fuses BF16 TP AllReduce (+ optional replicated addend, e.g. `routed`) + S=3 WideResidual
   stream update + 1-2 RMSNorm reads + inline FP8/NVFP4 quantization (`plan_x`, `plan_routed`,
   `plan_shared`) with PDL support.
3. `tp_lamport_argmax_exchange` (dedicated tiny argmax ring, 8 bytes/row per split):
   Fuses split-V local vocab-shard argmax + NVLink P2P reduction across TP ranks, eliminating
   full-vocab AllGather on greedy verify and MTP draft steps.

Deadlock-freedom guarantee:
   Both concurrently spinning rings (`moe_stream` <= 32 CTAs + `main_stream` <= 32 CTAs, and
   `small_m_experts` with `spare_sms >= _MAIN_CTAS + 4`) stay strictly below the GPU SM count
   (212 SMs on VR200, 148 SMs on GB300), guaranteeing simultaneous hardware residency across
   all ranks with zero Coffman hold-and-wait cycle. All rings use 4-slot post-poll clearing
   (`clear_slot = (slot + 2) % 4`) for safe back-to-back CUDA graph replay.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from tensorrt_llm.logger import logger

from .. import act_quant
from ..attention.qsa_paged_kv_store_nvfp4 import _e2m1x2, _rcp_approx
from .rubin_nvls_lamport import (
    MAX_NVLS_ROWS,
    RubinNvlsRing,
    build_rubin_nvls_ring,
    nvls_tp_overlap_spare_sms,
    rubin_nvls_ar_add_rms_norm,
    rubin_nvls_ar_rmsnorm,
    rubin_nvls_ar_wide_residual,
    warmup_rubin_nvls_rings,
)

if TYPE_CHECKING:
    from tensorrt_llm._ipc_utils import IpcMemory

SLOTS = 4
# Quiet non-canonical NaN in FP32 and both BF16 halves; impossible as a finite value or token ID.
SENTINEL = 0x7FC17FC1
_SENTINEL_C = tl.constexpr(0x7FC17FC1)
_SENTINEL_I64_C = tl.constexpr(0x7FC17FC17FC17FC1)
_FALLBACK_F32_C = tl.constexpr(0x7FC00000)
_FALLBACK_BF16_C = tl.constexpr(0x7FC07FC0)
_E4M3_MAX_C = tl.constexpr(448.0)

_BLOCK = 256
# Strictly bounded CTA budgets: _MAIN_CTAS (32) + small_m_experts (S - TP_OVERLAP_SPARE_SMS) < S
# guaranteeing simultaneous hardware residency and zero Coffman hold-and-wait deadlock.
_MOE_CTAS = int(os.environ.get("TLLM_SHORTCUT_TP_LAMPORT_MOE_CTAS", "32"))
_MAIN_CTAS = int(os.environ.get("TLLM_SHORTCUT_TP_LAMPORT_MAIN_CTAS", "32"))
_ARGMAX_CTAS = int(os.environ.get("TLLM_SHORTCUT_TP_LAMPORT_ARGMAX_CTAS", "192"))
TP_OVERLAP_SPARE_SMS = max(_MAIN_CTAS + 4, 36)


@dataclass(frozen=True)
class TpPending:
    """Deferred un-reduced BF16 partial from a TP projection, with optional replicated addend."""

    u_local: torch.Tensor
    add_replicated: torch.Tensor | None = None


@dataclass(frozen=True)
class TpLamportRing:
    """4-slot CUDA IPC ring for one TP stream."""

    rank: int
    world: int
    max_words: int
    buffers: IpcMemory
    state: torch.Tensor
    args: torch.Tensor

    def fits(self, per_rank_words: int) -> bool:
        return 0 < per_rank_words * self.world <= self.max_words


def tp_overlap_spare_sms(rows: int, ring: Any = None) -> int:
    """SMs reserved for concurrent main-stream TP Lamport AR (Coffman deadlock-free)."""
    if isinstance(ring, RubinNvlsRing):
        return nvls_tp_overlap_spare_sms(rows)
    return TP_OVERLAP_SPARE_SMS


def build_tp_lamport_ring(
    mapping,
    max_per_rank_words: int,
    device: torch.device,
    *,
    tag: str = "tp",
    use_nvls: bool = False,
    bf16_sentinel: bool = False,
) -> TpLamportRing | RubinNvlsRing | None:
    """Allocate a 4-slot NVLS (preferred on SM107) or CUDA IPC ring for TP2 / TP4 / TP8."""
    if use_nvls:
        return build_rubin_nvls_ring(
            mapping, max_per_rank_words, device, bf16_sentinel=bf16_sentinel, tag=tag
        )
    world = mapping.tp_size
    if world not in (2, 4, 8) or mapping.is_multi_node() or world > mapping.gpus_per_node:
        return None
    try:
        from tensorrt_llm._ipc_utils import IpcMemory, cuda

        max_words = int(max_per_rank_words) * world
        ipc = IpcMemory(mapping, SLOTS * max_words * 4, open_ipc=True)
        if not ipc.open_ipc:
            return None
        (err,) = cuda.cuMemsetD32(ipc.local_ptr, SENTINEL, SLOTS * max_words)
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of TP Lamport ring ({tag}) failed: {err!r}")
        from tensorrt_llm._torch.distributed.communicator import Distributed

        torch.cuda.synchronize()
        Distributed.get(mapping).tp_allgather(b"")
        # state[0] = slot (0..3), state[2] = ticket, state[3..6] = per-slot peer words to clear.
        state = torch.zeros(8, dtype=torch.int32, device=device)
        peers = [int(ptr) for ptr in ipc.peer_ptrs]
        args = torch.tensor(peers + [0] * (8 - world), dtype=torch.int64, device=device)
        ring = TpLamportRing(
            rank=mapping.tp_rank,
            world=world,
            max_words=max_words,
            buffers=ipc,
            state=state,
            args=args,
        )
        logger.info(
            f"Nemotron Shortcut TP{world} Lamport ring ({tag}) active: "
            f"{SLOTS * max_words * 4 / (1 << 20):.2f} MiB/rank"
        )
        return ring
    except Exception as error:  # noqa: BLE001 (fall back cleanly to stock tp_reduce)
        logger.warning(
            f"Nemotron Shortcut TP Lamport ({tag}) init disabled ({type(error).__name__}: {error})"
        )
        return None


# ---------------------------------------------------------------------------
# 1. Fused TP Lamport FP32 AllReduce + RMSNorm (+ inline FP8/NVFP4 quant)
#    Runs on dedicated `moe_stream` ring (`_MOE_CTAS` <= 32 CTAs).
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["rows", "padded_rows", "n_words", "rank", "slot_words", "eps"])
def _tp_lamport_ar_rmsnorm_kernel(
    src_i32,
    norm_w,
    gs_ptr,
    dst_bf16,
    dst_q,
    dst_sf,
    args,
    state,
    rows,
    padded_rows,
    n_words,
    rank,
    slot_words,
    eps,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    QUANT_NVFP4: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    N_BLK: tl.constexpr = L // 16
    N_BLK_PAD: tl.constexpr = L_PAD // 16
    HALF_L: tl.constexpr = L // 2
    HALF_L_PAD: tl.constexpr = L_PAD // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.atomic_add(state, 0, sem="acquire", scope="gpu")
    clear_slot = (slot + 2) % 4
    prev_words = tl.load(state + 3 + clear_slot, cache_modifier=".cg")
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    nw64 = n_words.to(tl.int64)
    own_off = rank.to(tl.int64) * nw64

    # 1. Push FP32 words to all peers in flat vectorized bursts (saturates all CTAs even at M=1..3).
    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        v = tl.load(src_i32 + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_F32_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own_off + w, vp, mask=mw)

    # 2. Poll peers per row, deterministic rank-order FP32 sum, BF16-rounded RMSNorm (+ inline quant).
    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    wn = tl.load(norm_w + cols, mask=col_ok, other=0.0).to(tl.float32)
    if QUANT_NVFP4:
        gs = tl.load(gs_ptr)
        inv_gs = _rcp_approx(gs)
        rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
        blk = tl.arange(0, N_BLK_PAD)
        blk_ok = blk < N_BLK
        half_cols = tl.arange(0, HALF_L_PAD)
        half_ok = half_cols < HALF_L
    if QUANT_FP8:
        inv_fp8_s = tl.math.div_rn(1.0, tl.load(gs_ptr))

    for row in range(pid, rows, nprog):
        row64 = row.to(tl.int64)
        row_off = row64 * L
        acc = tl.zeros([L_PAD], dtype=tl.float32)
        for q in tl.static_range(WORLD):
            if q == rank:
                v = tl.load(src_i32 + row_off + cols, mask=col_ok, other=0)
            else:
                q_ptr = local + slot_off + q * nw64 + row_off + cols
                v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
            acc = acc + tl.where(col_ok, v.to(tl.float32, bitcast=True), 0.0)
        x_bf = tl.where(col_ok, acc.to(tl.bfloat16).to(tl.float32), 0.0)
        inv = tl.math.rsqrt(tl.sum(x_bf * x_bf, axis=0) * (1.0 / L) + eps)
        normed = (x_bf * inv).to(tl.bfloat16).to(tl.float32)
        out_bf = (normed * wn).to(tl.bfloat16)
        tl.store(dst_bf16 + row_off + cols, out_bf, mask=col_ok)
        if QUANT_FP8:
            q_fp8 = tl.clamp(out_bf.to(tl.float32) * inv_fp8_s, -_E4M3_MAX_C, _E4M3_MAX_C).to(
                tl.float8e4nv
            )
            tl.store(dst_q + row_off + cols, q_fp8.to(tl.uint8, bitcast=True), mask=col_ok)
        if QUANT_NVFP4:
            v_blk = tl.reshape(tl.where(col_ok, out_bf.to(tl.float32), 0.0), [N_BLK_PAD, 16])
            block_max = tl.max(tl.abs(v_blk), axis=1)
            sf_val = tl.minimum(gs * (block_max * rcp_6), _E4M3_MAX_C)
            sf_code = sf_val.to(tl.float8e4nv)
            sf_rnd = sf_code.to(tl.float32)
            out_sc = tl.where(
                (block_max != 0.0) & (sf_rnd > 0.0), _rcp_approx(sf_rnd * inv_gs), 0.0
            )
            v_sc = v_blk * out_sc[:, None]
            v_even, v_odd = tl.split(tl.reshape(v_sc, [HALF_L_PAD, 2]))
            codes = (_e2m1x2(v_even, v_odd) & 0xFF).to(tl.uint8)
            tl.store(dst_q + row64 * HALF_L + half_cols, codes, mask=half_ok)
            sf_u8 = sf_code.to(tl.uint8, bitcast=True)
            sf_off = (
                (blk % 4)
                + (blk // 4) * 512
                + (row64 % 32) * 16
                + ((row64 % 128) // 32) * 4
                + (row64 // 128) * (128 * N_BLK)
            )
            tl.store(dst_sf + sf_off, sf_u8, mask=blk_ok)

    if QUANT_NVFP4:
        z_sf = tl.zeros([N_BLK_PAD], tl.uint8)
        for prow in range(rows + pid, padded_rows, nprog):
            p64 = prow.to(tl.int64)
            sf_off = (
                (blk % 4)
                + (blk // 4) * 512
                + (p64 % 32) * 16
                + ((p64 % 128) // 32) * 4
                + (p64 // 128) * (128 * N_BLK)
            )
            tl.store(dst_sf + sf_off, z_sf, mask=blk_ok)

    # 3. Post-poll clear of clear_slot = (slot + 2) % 4 (peer slices q != rank only) & advance slot.
    prev_off = clear_slot.to(tl.int64) * slot_words
    prev64 = prev_words.to(tl.int64)
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev64
            for start in range(pid * BLOCK, prev_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_words,
                    cache_modifier=".cg",
                )
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, n_words, cache_modifier=".cg")
        tl.store(state + 3 + clear_slot, 0, cache_modifier=".cg")
        tl.store(state + 2, 0, cache_modifier=".cg")
        tl.atomic_xchg(state, (slot + 1) % 4, sem="release", scope="gpu")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def tp_lamport_ar_rmsnorm(
    mixed_local: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    ring: TpLamportRing | RubinNvlsRing,
    plan: Any = None,
) -> torch.Tensor:
    """Fused TP Lamport FP32 AllReduce + BF16-rounded RMSNorm (+ inline FP8/NVFP4 quant)."""
    if isinstance(ring, RubinNvlsRing):
        return rubin_nvls_ar_rmsnorm(mixed_local, norm_weight, eps, ring, plan=plan)
    rows, lat = mixed_local.shape
    assert (
        mixed_local.dtype == torch.float32
        and norm_weight.dtype == torch.bfloat16
        and lat % 64 == 0
    )
    n_words = rows * lat
    assert ring.fits(n_words)
    xc = mixed_local.contiguous()
    out_bf16 = torch.empty((rows, lat), dtype=norm_weight.dtype, device=xc.device)
    quant_nvfp4 = False
    quant_fp8 = False
    qbuf = None
    if plan is not None and plan.wants(rows):
        if plan.kind == act_quant.NVFP4:
            quant_nvfp4 = True
            qbuf = act_quant.buffers(plan, rows, lat, xc.device)
            dst_q = qbuf.data
            dst_sf = qbuf.scales
            gs_ptr = plan.scale
            p_rows = act_quant.padded_rows(rows)
        elif plan.kind == act_quant.FP8:
            quant_fp8 = True
            qbuf = act_quant.buffers(plan, rows, lat, xc.device)
            dst_q = qbuf.data.view(torch.uint8)
            dst_sf = dst_q
            gs_ptr = plan.scale
            p_rows = rows
        else:
            dst_q = out_bf16.view(torch.uint8)
            dst_sf = dst_q
            gs_ptr = norm_weight
            p_rows = rows
    else:
        dst_q = out_bf16.view(torch.uint8)
        dst_sf = dst_q
        gs_ptr = norm_weight
        p_rows = rows
    l_pad = triton.next_power_of_2(lat)
    pdl = get_env_enable_pdl()
    _tp_lamport_ar_rmsnorm_kernel[(_MOE_CTAS,)](
        xc.view(torch.int32).reshape(-1),
        norm_weight,
        gs_ptr,
        out_bf16,
        dst_q,
        dst_sf,
        ring.args,
        ring.state,
        rows,
        p_rows,
        n_words,
        ring.rank,
        ring.max_words,
        float(eps),
        L=lat,
        L_PAD=l_pad,
        WORLD=ring.world,
        BLOCK=_BLOCK,
        QUANT_NVFP4=quant_nvfp4,
        QUANT_FP8=quant_fp8,
        USE_PDL=pdl,
        num_warps=4 if lat <= 1024 else 8,
        launch_pdl=pdl,
    )
    if qbuf is not None:
        act_quant.attach(out_bf16, qbuf)
    return out_bf16


# ---------------------------------------------------------------------------
# 2. Fused TP Lamport BF16 AllReduce (+ optional replicated add) + S=3 WideResidual
#    + 1-2 RMSNorm reads (+ inline FP8/NVFP4 quantization per read)
#    Runs on dedicated `main_stream` ring (`_MAIN_CTAS` <= 64 CTAs).
# ---------------------------------------------------------------------------
@triton.jit(
    do_not_specialize=[
        "rows",
        "padded_rows",
        "n_words",
        "rank",
        "slot_words",
        "s_stride_row",
        "s_stride_stream",
        "os_stride_row",
        "os_stride_stream",
        "add_stride_row",
        "eps",
    ]
)
def _tp_lamport_ar_wide_residual_kernel(
    src_i32,
    add_i32,
    streams_ptr,
    out_streams_ptr,
    write_f_ptr,
    retain_f_ptr,
    r0_f_ptr,
    w0_ptr,
    out0_i32,
    q0_scale_ptr,
    q0_data_ptr,
    q0_sf_ptr,
    r1_f_ptr,
    w1_ptr,
    out1_i32,
    q1_scale_ptr,
    q1_data_ptr,
    q1_sf_ptr,
    args,
    state,
    rows,
    padded_rows,
    n_words,
    rank,
    slot_words,
    s_stride_row,
    s_stride_stream,
    os_stride_row,
    os_stride_stream,
    add_stride_row,
    eps,
    H: tl.constexpr,
    H_WORDS: tl.constexpr,
    H_WORDS_PAD: tl.constexpr,
    HAS_ADD: tl.constexpr,
    STORE_STREAMS: tl.constexpr,
    NUM_READS: tl.constexpr,
    Q0_KIND: tl.constexpr,
    Q1_KIND: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    N_BLK: tl.constexpr = H // 16
    N_BLK_PAD: tl.constexpr = H_WORDS_PAD // 8
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.atomic_add(state, 0, sem="acquire", scope="gpu")
    clear_slot = (slot + 2) % 4
    prev_words = tl.load(state + 3 + clear_slot, cache_modifier=".cg")
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    nw64 = n_words.to(tl.int64)
    own_off = rank.to(tl.int64) * nw64

    # 1. All CTAs push BF16x2 packed int32 words to all peers in parallel bursts.
    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        v = tl.load(src_i32 + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_BF16_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own_off + w, vp, mask=mw)

    # 2. Row CTAs poll row r, sum BF16 (+ optional add_replicated), update S=3 streams,
    #    compute 1-2 RMSNorm reads, and write inline FP8/NVFP4 quantized outputs.
    blk = tl.arange(0, N_BLK_PAD)
    blk_ok = blk < N_BLK
    if pid < rows:
        w_idx = tl.arange(0, H_WORDS_PAD)
        w_ok = w_idx < H_WORDS
        c_lo = w_idx * 2
        c_hi = c_lo + 1

        rt0 = tl.load(retain_f_ptr + 0)
        rt1 = tl.load(retain_f_ptr + 1)
        rt2 = tl.load(retain_f_ptr + 2)
        wr0 = tl.load(write_f_ptr + 0)
        wr1 = tl.load(write_f_ptr + 1)
        wr2 = tl.load(write_f_ptr + 2)
        f00 = tl.load(r0_f_ptr + 0)
        f01 = tl.load(r0_f_ptr + 1)
        f02 = tl.load(r0_f_ptr + 2)
        if NUM_READS == 2:
            f10 = tl.load(r1_f_ptr + 0)
            f11 = tl.load(r1_f_ptr + 1)
            f12 = tl.load(r1_f_ptr + 2)
        if Q0_KIND == 1:
            inv_fp8_0 = tl.math.div_rn(1.0, tl.load(q0_scale_ptr))
        if Q0_KIND == 2:
            gs0 = tl.load(q0_scale_ptr)
            inv_gs0 = _rcp_approx(gs0)
            rcp_6_0 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
        if NUM_READS == 2 and Q1_KIND == 1:
            inv_fp8_1 = tl.math.div_rn(1.0, tl.load(q1_scale_ptr))
        if NUM_READS == 2 and Q1_KIND == 2:
            gs1 = tl.load(q1_scale_ptr)
            inv_gs1 = _rcp_approx(gs1)
            rcp_6_1 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))

        for r in range(pid, rows, nprog):
            r64 = r.to(tl.int64)
            row_w = r64 * H_WORDS + w_idx
            acc_lo = tl.zeros([H_WORDS_PAD], dtype=tl.float32)
            acc_hi = tl.zeros([H_WORDS_PAD], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    vq = tl.load(src_i32 + row_w, mask=w_ok, other=0)
                else:
                    q_ptr = local + slot_off + q * nw64 + row_w
                    vq = tl.load(q_ptr, mask=w_ok, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & w_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        vq = tl.load(q_ptr, mask=w_ok, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & w_ok).to(tl.int32), axis=0)
                acc_lo += (vq & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                acc_hi += (
                    ((vq >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                )

            u_lo = acc_lo.to(tl.bfloat16).to(tl.float32)
            u_hi = acc_hi.to(tl.bfloat16).to(tl.float32)
            if HAS_ADD:
                av = tl.load(add_i32 + r64 * add_stride_row + w_idx, mask=w_ok, other=0)
                a_lo = (av & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                a_hi = (
                    ((av >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                )
                u_lo = (u_lo + a_lo).to(tl.bfloat16).to(tl.float32)
                u_hi = (u_hi + a_hi).to(tl.bfloat16).to(tl.float32)

            base = streams_ptr + r64 * s_stride_row
            s0_lo = (
                tl.load(base + 0 * s_stride_stream + c_lo, mask=w_ok, other=0.0).to(tl.float32)
                * rt0
                + u_lo * wr0
            )
            s0_hi = (
                tl.load(base + 0 * s_stride_stream + c_hi, mask=w_ok, other=0.0).to(tl.float32)
                * rt0
                + u_hi * wr0
            )
            s1_lo = (
                tl.load(base + 1 * s_stride_stream + c_lo, mask=w_ok, other=0.0).to(tl.float32)
                * rt1
                + u_lo * wr1
            )
            s1_hi = (
                tl.load(base + 1 * s_stride_stream + c_hi, mask=w_ok, other=0.0).to(tl.float32)
                * rt1
                + u_hi * wr1
            )
            s2_lo = (
                tl.load(base + 2 * s_stride_stream + c_lo, mask=w_ok, other=0.0).to(tl.float32)
                * rt2
                + u_lo * wr2
            )
            s2_hi = (
                tl.load(base + 2 * s_stride_stream + c_hi, mask=w_ok, other=0.0).to(tl.float32)
                * rt2
                + u_hi * wr2
            )

            if STORE_STREAMS:
                obase = out_streams_ptr + r64 * os_stride_row
                tl.store(obase + 0 * os_stride_stream + c_lo, s0_lo, mask=w_ok)
                tl.store(obase + 0 * os_stride_stream + c_hi, s0_hi, mask=w_ok)
                tl.store(obase + 1 * os_stride_stream + c_lo, s1_lo, mask=w_ok)
                tl.store(obase + 1 * os_stride_stream + c_hi, s1_hi, mask=w_ok)
                tl.store(obase + 2 * os_stride_stream + c_lo, s2_lo, mask=w_ok)
                tl.store(obase + 2 * os_stride_stream + c_hi, s2_hi, mask=w_ok)

            # Read 0: blend -> BF16 -> RMSNorm -> BF16 (+ optional inline FP8 / NVFP4 quant)
            m0_lo = tl.where(
                w_ok, (s0_lo * f00 + s1_lo * f01 + s2_lo * f02).to(tl.bfloat16).to(tl.float32), 0.0
            )
            m0_hi = tl.where(
                w_ok, (s0_hi * f00 + s1_hi * f01 + s2_hi * f02).to(tl.bfloat16).to(tl.float32), 0.0
            )
            inv0 = tl.math.rsqrt(tl.sum(m0_lo * m0_lo + m0_hi * m0_hi, axis=0) * (1.0 / H) + eps)
            nw0_lo = tl.load(w0_ptr + c_lo, mask=w_ok, other=0.0).to(tl.float32)
            nw0_hi = tl.load(w0_ptr + c_hi, mask=w_ok, other=0.0).to(tl.float32)
            o0_lo_bf = ((m0_lo * inv0).to(tl.bfloat16).to(tl.float32) * nw0_lo).to(tl.bfloat16)
            o0_hi_bf = ((m0_hi * inv0).to(tl.bfloat16).to(tl.float32) * nw0_hi).to(tl.bfloat16)
            o0_lo_u = o0_lo_bf.to(tl.uint16, bitcast=True).to(tl.int32)
            o0_hi_u = o0_hi_bf.to(tl.uint16, bitcast=True).to(tl.int32)
            tl.store(out0_i32 + row_w, o0_lo_u | (o0_hi_u << 16), mask=w_ok)
            if Q0_KIND == 1:
                q0_lo = (
                    tl.clamp(o0_lo_bf.to(tl.float32) * inv_fp8_0, -_E4M3_MAX_C, _E4M3_MAX_C)
                    .to(tl.float8e4nv)
                    .to(tl.uint8, bitcast=True)
                    .to(tl.uint16)
                )
                q0_hi = (
                    tl.clamp(o0_hi_bf.to(tl.float32) * inv_fp8_0, -_E4M3_MAX_C, _E4M3_MAX_C)
                    .to(tl.float8e4nv)
                    .to(tl.uint8, bitcast=True)
                    .to(tl.uint16)
                )
                tl.store(q0_data_ptr + row_w, (q0_lo | (q0_hi << 8)).to(tl.int16, bitcast=True), mask=w_ok)
            if Q0_KIND == 2:
                f0_lo = tl.where(w_ok, o0_lo_bf.to(tl.float32), 0.0)
                f0_hi = tl.where(w_ok, o0_hi_bf.to(tl.float32), 0.0)
                vmax0 = tl.max(
                    tl.maximum(
                        tl.abs(tl.reshape(f0_lo, [N_BLK_PAD, 8])),
                        tl.abs(tl.reshape(f0_hi, [N_BLK_PAD, 8])),
                    ),
                    axis=1,
                )
                sf0_code = tl.minimum(gs0 * (vmax0 * rcp_6_0), _E4M3_MAX_C).to(tl.float8e4nv)
                sf0_rnd = sf0_code.to(tl.float32)
                sc0_blk = tl.where(
                    (vmax0 != 0.0) & (sf0_rnd > 0.0), _rcp_approx(sf0_rnd * inv_gs0), 0.0
                )
                sc0 = tl.reshape(tl.broadcast_to(sc0_blk[:, None], [N_BLK_PAD, 8]), [H_WORDS_PAD])
                c0 = (_e2m1x2(f0_lo * sc0, f0_hi * sc0) & 0xFF).to(tl.uint8)
                tl.store(q0_data_ptr + row_w, c0, mask=w_ok)
                sf0_off = (
                    (blk % 4)
                    + (blk // 4) * 512
                    + (r64 % 32) * 16
                    + ((r64 % 128) // 32) * 4
                    + (r64 // 128) * (128 * N_BLK)
                )
                tl.store(q0_sf_ptr + sf0_off, sf0_code.to(tl.uint8, bitcast=True), mask=blk_ok)

            if NUM_READS == 2:
                m1_lo = tl.where(
                    w_ok,
                    (s0_lo * f10 + s1_lo * f11 + s2_lo * f12).to(tl.bfloat16).to(tl.float32),
                    0.0,
                )
                m1_hi = tl.where(
                    w_ok,
                    (s0_hi * f10 + s1_hi * f11 + s2_hi * f12).to(tl.bfloat16).to(tl.float32),
                    0.0,
                )
                inv1 = tl.math.rsqrt(
                    tl.sum(m1_lo * m1_lo + m1_hi * m1_hi, axis=0) * (1.0 / H) + eps
                )
                nw1_lo = tl.load(w1_ptr + c_lo, mask=w_ok, other=0.0).to(tl.float32)
                nw1_hi = tl.load(w1_ptr + c_hi, mask=w_ok, other=0.0).to(tl.float32)
                o1_lo_bf = ((m1_lo * inv1).to(tl.bfloat16).to(tl.float32) * nw1_lo).to(tl.bfloat16)
                o1_hi_bf = ((m1_hi * inv1).to(tl.bfloat16).to(tl.float32) * nw1_hi).to(tl.bfloat16)
                o1_lo_u = o1_lo_bf.to(tl.uint16, bitcast=True).to(tl.int32)
                o1_hi_u = o1_hi_bf.to(tl.uint16, bitcast=True).to(tl.int32)
                tl.store(out1_i32 + row_w, o1_lo_u | (o1_hi_u << 16), mask=w_ok)
                if Q1_KIND == 1:
                    q1_lo = (
                        tl.clamp(o1_lo_bf.to(tl.float32) * inv_fp8_1, -_E4M3_MAX_C, _E4M3_MAX_C)
                        .to(tl.float8e4nv)
                        .to(tl.uint8, bitcast=True)
                        .to(tl.uint16)
                    )
                    q1_hi = (
                        tl.clamp(o1_hi_bf.to(tl.float32) * inv_fp8_1, -_E4M3_MAX_C, _E4M3_MAX_C)
                        .to(tl.float8e4nv)
                        .to(tl.uint8, bitcast=True)
                        .to(tl.uint16)
                    )
                    tl.store(
                        q1_data_ptr + row_w,
                        (q1_lo | (q1_hi << 8)).to(tl.int16, bitcast=True),
                        mask=w_ok,
                    )
                if Q1_KIND == 2:
                    f1_lo = tl.where(w_ok, o1_lo_bf.to(tl.float32), 0.0)
                    f1_hi = tl.where(w_ok, o1_hi_bf.to(tl.float32), 0.0)
                    vmax1 = tl.max(
                        tl.maximum(
                            tl.abs(tl.reshape(f1_lo, [N_BLK_PAD, 8])),
                            tl.abs(tl.reshape(f1_hi, [N_BLK_PAD, 8])),
                        ),
                        axis=1,
                    )
                    sf1_code = tl.minimum(gs1 * (vmax1 * rcp_6_1), _E4M3_MAX_C).to(tl.float8e4nv)
                    sf1_rnd = sf1_code.to(tl.float32)
                    sc1_blk = tl.where(
                        (vmax1 != 0.0) & (sf1_rnd > 0.0), _rcp_approx(sf1_rnd * inv_gs1), 0.0
                    )
                    sc1 = tl.reshape(
                        tl.broadcast_to(sc1_blk[:, None], [N_BLK_PAD, 8]), [H_WORDS_PAD]
                    )
                    c1 = (_e2m1x2(f1_lo * sc1, f1_hi * sc1) & 0xFF).to(tl.uint8)
                    tl.store(q1_data_ptr + row_w, c1, mask=w_ok)
                    sf1_off = (
                        (blk % 4)
                        + (blk // 4) * 512
                        + (r64 % 32) * 16
                        + ((r64 % 128) // 32) * 4
                        + (r64 // 128) * (128 * N_BLK)
                    )
                    tl.store(q1_sf_ptr + sf1_off, sf1_code.to(tl.uint8, bitcast=True), mask=blk_ok)

    if Q0_KIND == 2 or (NUM_READS == 2 and Q1_KIND == 2):
        z_sf = tl.zeros([N_BLK_PAD], tl.uint8)
        for prow in range(rows + pid, padded_rows, nprog):
            p64 = prow.to(tl.int64)
            sf_off = (
                (blk % 4)
                + (blk // 4) * 512
                + (p64 % 32) * 16
                + ((p64 % 128) // 32) * 4
                + (p64 // 128) * (128 * N_BLK)
            )
            if Q0_KIND == 2:
                tl.store(q0_sf_ptr + sf_off, z_sf, mask=blk_ok)
            if NUM_READS == 2 and Q1_KIND == 2:
                tl.store(q1_sf_ptr + sf_off, z_sf, mask=blk_ok)

    # 3. Post-poll clear of clear_slot = (slot + 2) % 4 (peer slices q != rank only) & advance slot.
    prev_off = clear_slot.to(tl.int64) * slot_words
    prev64 = prev_words.to(tl.int64)
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev64
            for start in range(pid * BLOCK, prev_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_words,
                    cache_modifier=".cg",
                )
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, n_words, cache_modifier=".cg")
        tl.store(state + 3 + clear_slot, 0, cache_modifier=".cg")
        tl.store(state + 2, 0, cache_modifier=".cg")
        tl.atomic_xchg(state, (slot + 1) % 4, sem="release", scope="gpu")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _prep_read_quant(plan: Any, rows: int, hidden: int, fallback: torch.Tensor):
    if plan is None or not plan.wants(rows):
        u8 = fallback.view(torch.uint8)
        return 0, None, fallback, u8, u8
    if plan.kind == act_quant.FP8:
        qbuf = act_quant.buffers(plan, rows, hidden, fallback.device)
        return 1, qbuf, plan.scale, qbuf.data.view(torch.int16), qbuf.data.view(torch.uint8)
    if plan.kind == act_quant.NVFP4:
        qbuf = act_quant.buffers(plan, rows, hidden, fallback.device)
        return 2, qbuf, plan.scale, qbuf.data, qbuf.scales
    u8 = fallback.view(torch.uint8)
    return 0, None, fallback, u8, u8


def tp_lamport_ar_wide_residual(
    u_local: torch.Tensor,
    streams: torch.Tensor,
    write_f: torch.Tensor,
    retain_f: torch.Tensor,
    reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    eps: float,
    ring: TpLamportRing | RubinNvlsRing,
    *,
    add_replicated: torch.Tensor | None = None,
    store_streams: bool = True,
    plans: tuple[Any, Any] = (None, None),
) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
    """Fused TP Lamport BF16 AR (+ optional replicated add) + S=3 WideResidual + 1-2 RMSNorm + quant."""
    if isinstance(ring, RubinNvlsRing):
        return rubin_nvls_ar_wide_residual(
            u_local,
            streams,
            write_f,
            retain_f,
            reads,
            eps,
            ring,
            add_replicated=add_replicated,
            store_streams=store_streams,
            plans=plans,
        )
    if (
        not streams.is_cuda
        or streams.ndim != 3
        or streams.shape[1] != 3
        or streams.dtype != torch.float32
        or streams.stride(2) != 1
        or u_local.dtype != torch.bfloat16
        or (add_replicated is not None and add_replicated.dtype != torch.bfloat16)
        or len(reads) not in (1, 2)
        or any(w.dtype != torch.bfloat16 for _, w in reads)
    ):
        return None
    rows, _, hidden = streams.shape
    if rows == 0 or hidden % 64 != 0 or hidden > 8192:
        return None
    h_words = hidden // 2
    n_words = rows * h_words
    if not ring.fits(n_words):
        return None

    uc = u_local.contiguous()
    has_add = add_replicated is not None
    addc = add_replicated.contiguous() if has_add else uc
    broadcast = streams.stride(1) == 0
    if store_streams:
        out_streams = (
            torch.empty((rows, 3, hidden), dtype=torch.float32, device=streams.device)
            if broadcast
            else streams
        )
    else:
        out_streams = streams

    r0_f, w0 = reads[0]
    out0 = torch.empty((rows, hidden), dtype=w0.dtype, device=streams.device)
    q0_kind, q0_buf, q0_sc, q0_data, q0_sf = _prep_read_quant(plans[0], rows, hidden, out0)
    if len(reads) == 2:
        r1_f, w1 = reads[1]
        out1 = torch.empty((rows, hidden), dtype=w1.dtype, device=streams.device)
        q1_kind, q1_buf, q1_sc, q1_data, q1_sf = _prep_read_quant(plans[1], rows, hidden, out1)
    else:
        r1_f, w1, out1 = r0_f, w0, out0
        q1_kind, q1_buf, q1_sc, q1_data, q1_sf = 0, None, w0, out0.view(torch.uint8), out0.view(torch.uint8)

    p_rows = act_quant.padded_rows(rows) if (q0_kind == 2 or q1_kind == 2) else rows
    pdl = get_env_enable_pdl()
    _tp_lamport_ar_wide_residual_kernel[(_MAIN_CTAS,)](
        uc.view(torch.int32).reshape(-1),
        addc.view(torch.int32).reshape(-1),
        streams,
        out_streams,
        write_f,
        retain_f,
        r0_f,
        w0,
        out0.view(torch.int32).reshape(-1),
        q0_sc,
        q0_data,
        q0_sf,
        r1_f,
        w1,
        out1.view(torch.int32).reshape(-1),
        q1_sc,
        q1_data,
        q1_sf,
        ring.args,
        ring.state,
        rows,
        p_rows,
        n_words,
        ring.rank,
        ring.max_words,
        streams.stride(0),
        streams.stride(1),
        out_streams.stride(0),
        out_streams.stride(1),
        h_words,
        float(eps),
        H=hidden,
        H_WORDS=h_words,
        H_WORDS_PAD=triton.next_power_of_2(h_words),
        HAS_ADD=has_add,
        STORE_STREAMS=store_streams,
        NUM_READS=len(reads),
        Q0_KIND=q0_kind,
        Q1_KIND=q1_kind,
        WORLD=ring.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    if q0_buf is not None:
        act_quant.attach(out0, q0_buf)
    if q1_buf is not None:
        act_quant.attach(out1, q1_buf)
    outs = [out0, out1] if len(reads) == 2 else [out0]
    return out_streams, outs


# ---------------------------------------------------------------------------
# 2b. Fused TP Lamport BF16 AllReduce (+ optional replicated add) + residual add + RMSNorm
#     Used in MTP DraftLayer (`pre_moe_norm` & `final_norm`) on `_tp_lam_main`.
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["rows", "n_words", "rank", "slot_words", "eps"])
def _tp_lamport_ar_add_rmsnorm_kernel(
    src_i32,
    add_i32,
    x_i32,
    norm_w,
    sum_i32,
    out_i32,
    args,
    state,
    rows,
    n_words,
    rank,
    slot_words,
    eps,
    H: tl.constexpr,
    H_WORDS: tl.constexpr,
    H_WORDS_PAD: tl.constexpr,
    HAS_ADD: tl.constexpr,
    KEEP_SUM: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.atomic_add(state, 0, sem="acquire", scope="gpu")
    clear_slot = (slot + 2) % 4
    prev_words = tl.load(state + 3 + clear_slot, cache_modifier=".cg")
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    nw64 = n_words.to(tl.int64)
    own_off = rank.to(tl.int64) * nw64

    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        v = tl.load(src_i32 + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_BF16_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own_off + w, vp, mask=mw)

    if pid < rows:
        w_idx = tl.arange(0, H_WORDS_PAD)
        w_ok = w_idx < H_WORDS
        c_lo = w_idx * 2
        c_hi = c_lo + 1
        nw_lo = tl.load(norm_w + c_lo, mask=w_ok, other=0.0).to(tl.float32)
        nw_hi = tl.load(norm_w + c_hi, mask=w_ok, other=0.0).to(tl.float32)
        for r in range(pid, rows, nprog):
            row_w = r.to(tl.int64) * H_WORDS + w_idx
            acc_lo = tl.zeros([H_WORDS_PAD], dtype=tl.float32)
            acc_hi = tl.zeros([H_WORDS_PAD], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    vq = tl.load(src_i32 + row_w, mask=w_ok, other=0)
                else:
                    q_ptr = local + slot_off + q * nw64 + row_w
                    vq = tl.load(q_ptr, mask=w_ok, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & w_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        vq = tl.load(q_ptr, mask=w_ok, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & w_ok).to(tl.int32), axis=0)
                acc_lo += (vq & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                acc_hi += (
                    ((vq >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                )
            u_lo = acc_lo.to(tl.bfloat16).to(tl.float32)
            u_hi = acc_hi.to(tl.bfloat16).to(tl.float32)
            if HAS_ADD:
                av = tl.load(add_i32 + row_w, mask=w_ok, other=0)
                a_lo = (av & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                a_hi = (
                    ((av >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                )
                u_lo = (u_lo + a_lo).to(tl.bfloat16).to(tl.float32)
                u_hi = (u_hi + a_hi).to(tl.bfloat16).to(tl.float32)
            xv = tl.load(x_i32 + row_w, mask=w_ok, other=0)
            x_lo = (xv & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            x_hi = (
                ((xv >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            )
            s_lo_bf = (x_lo + u_lo).to(tl.bfloat16)
            s_hi_bf = (x_hi + u_hi).to(tl.bfloat16)
            if KEEP_SUM:
                s_lo_u = s_lo_bf.to(tl.uint16, bitcast=True).to(tl.int32)
                s_hi_u = s_hi_bf.to(tl.uint16, bitcast=True).to(tl.int32)
                tl.store(sum_i32 + row_w, s_lo_u | (s_hi_u << 16), mask=w_ok)
            s_lo = tl.where(w_ok, s_lo_bf.to(tl.float32), 0.0)
            s_hi = tl.where(w_ok, s_hi_bf.to(tl.float32), 0.0)
            inv = tl.math.rsqrt(tl.sum(s_lo * s_lo + s_hi * s_hi, axis=0) * (1.0 / H) + eps)
            o_lo = ((s_lo * inv).to(tl.bfloat16).to(tl.float32) * nw_lo).to(tl.bfloat16)
            o_hi = ((s_hi * inv).to(tl.bfloat16).to(tl.float32) * nw_hi).to(tl.bfloat16)
            o_lo_u = o_lo.to(tl.uint16, bitcast=True).to(tl.int32)
            o_hi_u = o_hi.to(tl.uint16, bitcast=True).to(tl.int32)
            tl.store(out_i32 + row_w, o_lo_u | (o_hi_u << 16), mask=w_ok)

    prev_off = clear_slot.to(tl.int64) * slot_words
    prev64 = prev_words.to(tl.int64)
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev64
            for start in range(pid * BLOCK, prev_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_words,
                    cache_modifier=".cg",
                )
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, n_words, cache_modifier=".cg")
        tl.store(state + 3 + clear_slot, 0, cache_modifier=".cg")
        tl.store(state + 2, 0, cache_modifier=".cg")
        tl.atomic_xchg(state, (slot + 1) % 4, sem="release", scope="gpu")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def tp_lamport_ar_add_rms_norm(
    u_local: torch.Tensor,
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    ring: TpLamportRing | RubinNvlsRing,
    *,
    add_replicated: torch.Tensor | None = None,
    keep_sum: bool = True,
    plan: Any = None,
) -> tuple[torch.Tensor | None, torch.Tensor] | None:
    """Fused TP Lamport BF16 AR (+ optional replicated add) + residual add + RMSNorm."""
    if isinstance(ring, RubinNvlsRing):
        return rubin_nvls_ar_add_rms_norm(
            u_local,
            x,
            norm_weight,
            eps,
            ring,
            add_replicated=add_replicated,
            keep_sum=keep_sum,
            plan=plan,
        )
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or u_local.dtype != torch.bfloat16
        or norm_weight.dtype != torch.bfloat16
        or (add_replicated is not None and add_replicated.dtype != torch.bfloat16)
        or x.ndim != 2
        or u_local.shape != x.shape
    ):
        return None
    rows, hidden = x.shape
    if rows == 0 or hidden % 64 != 0 or hidden > 8192:
        return None
    h_words = hidden // 2
    n_words = rows * h_words
    if not ring.fits(n_words):
        return None
    uc = u_local.contiguous()
    xc = x.contiguous()
    has_add = add_replicated is not None
    addc = add_replicated.contiguous() if has_add else uc
    sum_out = torch.empty_like(xc) if keep_sum else xc
    norm_out = torch.empty_like(xc)
    pdl = get_env_enable_pdl()
    _tp_lamport_ar_add_rmsnorm_kernel[(_MAIN_CTAS,)](
        uc.view(torch.int32).reshape(-1),
        addc.view(torch.int32).reshape(-1),
        xc.view(torch.int32).reshape(-1),
        norm_weight,
        sum_out.view(torch.int32).reshape(-1),
        norm_out.view(torch.int32).reshape(-1),
        ring.args,
        ring.state,
        rows,
        n_words,
        ring.rank,
        ring.max_words,
        float(eps),
        H=hidden,
        H_WORDS=h_words,
        H_WORDS_PAD=triton.next_power_of_2(h_words),
        HAS_ADD=has_add,
        KEEP_SUM=keep_sum,
        WORLD=ring.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return (sum_out if keep_sum else None), norm_out


# ---------------------------------------------------------------------------
# 3. Zero-NCCL TP Split-V Argmax + Single-Word 64-bit Lamport Exchange
#    Replaces full-vocab [M, V] AllGather on greedy verify & MTP draft steps.
#    Every valid global_idx < 2^31 yields inv_idx = 0xFFFFFFFF - gidx >= 0x80000000
#    (bit 31 = 1), which can NEVER equal _SENTINEL_I64_C (0x7FC17FC17FC17FC1, bit 31 = 0).
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["rows", "v_shard", "rank", "slot_words64"])
def _tp_lamport_argmax_exchange_kernel(
    shard_ptr,
    out_i32,
    args,
    state,
    rows,
    v_shard,
    rank,
    slot_words64,
    WORLD: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    TOTAL_PS: tl.constexpr = WORLD * SPLITS
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.atomic_add(state, 0, sem="acquire", scope="gpu")
    clear_slot = (slot + 2) % 4
    prev_tot64 = tl.load(state + 3 + clear_slot, cache_modifier=".cg")
    offs = tl.arange(0, BLOCK)
    local64 = tl.load(args + rank).to(tl.pointer_type(tl.int64))
    slot_off64 = slot.to(tl.int64) * slot_words64
    v64 = v_shard.to(tl.int64)
    gbase = rank.to(tl.int64) * v64
    total_tasks = rows * SPLITS
    chunk_v = (v_shard + SPLITS - 1) // SPLITS

    # 1. Register-only local scan per (row, split), single block reduction, 1x 64-bit .cg push/peer.
    for task in range(pid, total_tasks, nprog):
        r = task // SPLITS
        s_idx = task - r * SPLITS
        c_start = s_idx * chunk_v
        c_end = tl.minimum(c_start + chunk_v, v_shard)
        row_ptr = shard_ptr + r.to(tl.int64) * v64
        best_v = tl.full([BLOCK], -float("inf"), tl.float32)
        best_c = tl.full([BLOCK], 0x7FFFFFFF, tl.int32)
        for c0 in range(c_start, c_end, BLOCK):
            col = c0 + offs
            mc = col < c_end
            val = tl.load(row_ptr + col, mask=mc, other=-float("inf")).to(tl.float32)
            val_nan = val != val
            cur_nan = best_v != best_v
            better = mc & (
                (best_c == 0x7FFFFFFF)
                | (val_nan & (~cur_nan))
                | ((~cur_nan) & (~val_nan) & (val > best_v))
            )
            best_v = tl.where(better, val, best_v)
            best_c = tl.where(better, col, best_c)
        bv = best_v + 0.0
        v_bits = bv.to(tl.uint32, bitcast=True)
        v_flip = tl.where(
            (v_bits >> 31) != 0,
            tl.full([BLOCK], 0xFFFFFFFF, tl.uint32),
            tl.full([BLOCK], 0x80000000, tl.uint32),
        )
        ku = tl.where(bv != bv, tl.full([BLOCK], 0xFFFFFFFF, tl.uint32), v_bits ^ v_flip)
        iu = (gbase + best_c.to(tl.int64)).to(tl.uint32)
        inv_iu = (tl.full([BLOCK], 0xFFFFFFFF, tl.uint32) - iu).to(tl.uint64)
        valid = best_c != 0x7FFFFFFF
        pk_vec = tl.where(valid, (ku.to(tl.uint64) << 32) | inv_iu, tl.zeros([BLOCK], tl.uint64))
        split_pk = tl.max(pk_vec, axis=0).to(tl.int64, bitcast=True)
        off_ps = r.to(tl.int64) * TOTAL_PS + (rank * SPLITS + s_idx)
        for q in tl.static_range(WORLD):
            peer64 = tl.load(args + q).to(tl.pointer_type(tl.int64))
            tl.store(peer64 + slot_off64 + off_ps, split_pk, cache_modifier=".cg")

    # 2. Vectorized contiguous poll of all WORLD * SPLITS partials per row & single-op tie-broken max.
    ps_offs = tl.arange(0, TOTAL_PS)
    for r in range(pid, rows, nprog):
        row_base = local64 + slot_off64 + r.to(tl.int64) * TOTAL_PS
        v64_vec = tl.load(row_base + ps_offs, volatile=True)
        while tl.min(v64_vec != _SENTINEL_I64_C, axis=0) == 0:
            v64_vec = tl.load(row_base + ps_offs, volatile=True)
        best_pk = tl.max(v64_vec.to(tl.uint64, bitcast=True), axis=0)
        final_idx = (0xFFFFFFFF - (best_pk & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        tl.store(out_i32 + r, final_idx)

    # 3. Vectorized post-poll clear of clear_slot = (slot + 2) % 4 & advance slot state.
    prev_off64 = clear_slot.to(tl.int64) * slot_words64
    clr_offs = tl.arange(0, 256)
    for start in range(pid * 256, prev_tot64, nprog * 256):
        w = start + clr_offs
        tl.store(
            local64 + prev_off64 + w,
            tl.full([256], _SENTINEL_I64_C, tl.int64),
            mask=w < prev_tot64,
            cache_modifier=".cg",
        )
    cur_tot64 = rows * TOTAL_PS
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, cur_tot64, cache_modifier=".cg")
        tl.store(state + 3 + clear_slot, 0, cache_modifier=".cg")
        tl.store(state + 2, 0, cache_modifier=".cg")
        tl.atomic_xchg(state, (slot + 1) % 4, sem="release", scope="gpu")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def tp_lamport_argmax_exchange(
    shard_out: torch.Tensor, ring: TpLamportRing, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Split-V local shard argmax + 8B/split NVLink P2P reduction across TP ranks."""
    rows, v_shard = shard_out.shape
    if out is None:
        out = torch.empty((rows,), dtype=torch.int32, device=shard_out.device)
    if rows <= 4:
        splits = 32
    elif rows <= 16:
        splits = 16
    elif rows <= 64:
        splits = 4
    else:
        splits = 2
    while splits > 1 and (splits > v_shard or not ring.fits(rows * splits * 2)):
        splits //= 2
    assert ring.fits(rows * splits * 2)
    nprog = min(_ARGMAX_CTAS, rows * splits)
    pdl = get_env_enable_pdl()
    _tp_lamport_argmax_exchange_kernel[(nprog,)](
        shard_out,
        out,
        ring.args,
        ring.state,
        rows,
        v_shard,
        ring.rank,
        ring.max_words // 2,
        WORLD=ring.world,
        SPLITS=splits,
        BLOCK=1024,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return out


def warmup_tp_lamport(
    main_ring: TpLamportRing | RubinNvlsRing | None,
    moe_ring: TpLamportRing | RubinNvlsRing | None,
    arg_ring: TpLamportRing | None,
    hidden: int,
    latent: int,
    eps: float,
    device: torch.device,
) -> None:
    """Pre-compile TP Lamport specializations before CUDA graph capture."""
    if isinstance(main_ring, RubinNvlsRing) or isinstance(moe_ring, RubinNvlsRing):
        warmup_rubin_nvls_rings(
            main_ring if isinstance(main_ring, RubinNvlsRing) else None,
            moe_ring if isinstance(moe_ring, RubinNvlsRing) else None,
            hidden,
            latent,
            eps,
            device,
        )
        if arg_ring is not None:
            for r in (1, 8, 32, 80):
                if arg_ring.fits(r * 2 * 2):
                    for dt in (torch.bfloat16, torch.float32):
                        w_sh = torch.zeros((r, 64), dtype=dt, device=device)
                        tp_lamport_argmax_exchange(w_sh, arg_ring)
            torch.cuda.synchronize()
        return
    if arg_ring is not None:
        # Warm up all 4 split factors (32, 16, 4, 2) for both BF16 and FP32 shard outputs.
        for r in (1, 8, 32, 80):
            if arg_ring.fits(r * 2 * 2):
                for dt in (torch.bfloat16, torch.float32):
                    w_sh = torch.zeros((r, 64), dtype=dt, device=device)
                    tp_lamport_argmax_exchange(w_sh, arg_ring)
    if moe_ring is not None and latent % 64 == 0 and moe_ring.fits(latent):
        w_m = torch.zeros((1, latent), dtype=torch.float32, device=device)
        w_n = torch.ones((latent,), dtype=torch.bfloat16, device=device)
        w_sc = torch.ones((1,), dtype=torch.float32, device=device)
        tp_lamport_ar_rmsnorm(w_m, w_n, eps, moe_ring, plan=None)
        for kind in (act_quant.FP8, act_quant.NVFP4):
            plan = act_quant.QuantPlan(kind=kind, scale=w_sc, consumers=(), min_rows=1)
            tp_lamport_ar_rmsnorm(w_m, w_n, eps, moe_ring, plan=plan)
    if main_ring is not None and hidden % 64 == 0 and main_ring.fits(hidden // 2):
        w_u = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
        w_s = torch.zeros((1, 3, hidden), dtype=torch.float32, device=device)
        w_f = torch.ones((3,), dtype=torch.float32, device=device)
        w_n = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
        w_sc = torch.ones((1,), dtype=torch.float32, device=device)
        p_fp8 = act_quant.QuantPlan(kind=act_quant.FP8, scale=w_sc, consumers=(), min_rows=1)
        p_fp4 = act_quant.QuantPlan(kind=act_quant.NVFP4, scale=w_sc, consumers=(), min_rows=1)
        for add in (None, w_u):
            for store in (True, False):
                for p0 in (None, p_fp8, p_fp4):
                    tp_lamport_ar_wide_residual(
                        w_u,
                        w_s,
                        w_f,
                        w_f,
                        ((w_f, w_n),),
                        eps,
                        main_ring,
                        add_replicated=add,
                        store_streams=store,
                        plans=(p0, None),
                    )
            for p0 in (None, p_fp8, p_fp4):
                for p1 in (None, p_fp8, p_fp4):
                    tp_lamport_ar_wide_residual(
                        w_u,
                        w_s,
                        w_f,
                        w_f,
                        ((w_f, w_n), (w_f, w_n)),
                        eps,
                        main_ring,
                        add_replicated=add,
                        store_streams=True,
                        plans=(p0, p1),
                    )
        for add in (None, w_u):
            for keep in (True, False):
                tp_lamport_ar_add_rms_norm(
                    w_u, w_u, w_n, eps, main_ring, add_replicated=add, keep_sum=keep
                )
    torch.cuda.synchronize()
