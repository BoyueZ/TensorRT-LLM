# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) single-node NVLink P2P one-shot Lamport collectives (4-rank and 8-rank).

Clean SM90-native implementation (zero SM100-only PTX) covering:
  1. DEP4 / DEP8 MoE packed AllGather: (latent BF16, ids int32, weights FP32) in 1 launch.
  2. DEP4 / DEP8 MoE fused FP32 ReduceScatter + fc2_norm RMSNorm in 1 launch.
  3. DEP4 / DEP8 BF16 Vocab-Sharded LMHead: Lamport BF16 AllGather, direct-transpose AllToAll,
     and split-V zero-A2A local-shard greedy argmax (DepDraftHead).
  4. TP4 / TP8 low-M one-shot Lamport BF16/FP32 AllReduce (replaces NCCL on decode <= 128 rows).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._ipc_utils import IpcMemory

SLOTS = 3
SENTINEL = 0x7FC17FC1
_SENTINEL_C = tl.constexpr(0x7FC17FC1)
_FALLBACK_C = tl.constexpr(0x7FC00000)
_FALLBACK_BF16_C = tl.constexpr(0x7FC07FC0)
_PROGRAMS = 128
_BLOCK = 256


@dataclass(frozen=True)
class _Ring:
    rank: int
    world: int
    max_words: int
    buffers: "IpcMemory"
    state: torch.Tensor
    args: torch.Tensor


@dataclass(frozen=True)
class DepLamportSm90:
    rank: int
    world: int
    max_rows: int
    latent: int
    topk: int
    ag: _Ring
    rs: _Ring

    def fits_rows(self, rows: int) -> bool:
        return 0 < rows <= self.max_rows


@dataclass(frozen=True)
class DepLmHeadLamportSm90:
    rank: int
    world: int
    max_rows: int
    hidden: int
    vocab_shard: int
    elem_bytes: int
    ag: _Ring
    a2a: _Ring
    arg: _Ring

    def fits_rows(self, rows: int, elem_bytes: int = 2) -> bool:
        return 0 < rows <= self.max_rows and elem_bytes <= self.elem_bytes


@dataclass(frozen=True)
class TpLamportArSm90:
    rank: int
    world: int
    max_words_per_rank: int
    ring: _Ring

    def fits(self, num_words: int) -> bool:
        return 0 < num_words <= self.max_words_per_rank


def _build_ring(mapping, max_words: int, device: torch.device) -> _Ring | None:
    from tensorrt_llm._ipc_utils import IpcMemory, can_access_peer, cuda

    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4, 8) or not can_access_peer(mapping):
        return None
    ipc = IpcMemory(mapping, SLOTS * max_words * 4, open_ipc=True)
    if not ipc.open_ipc:
        return None
    (err,) = cuda.cuMemsetD32(ipc.local_ptr, SENTINEL, SLOTS * max_words)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemsetD32 of SM90 Lamport ring failed: {err!r}")
    state = torch.zeros(12, dtype=torch.int32, device=device)
    peers = [int(ptr) for ptr in ipc.peer_ptrs]
    args = torch.tensor(peers + [0] * (8 - world), dtype=torch.int64, device=device)
    return _Ring(rank=rank, world=world, max_words=max_words, buffers=ipc, state=state, args=args)


def build_dep_lamport_sm90(
    mapping, latent: int, topk: int, *, max_rows: int = 512, device: torch.device
) -> DepLamportSm90 | None:
    world = mapping.tp_size
    if world not in (2, 4, 8) or latent % 2 != 0:
        return None
    ag_words_per_rank = max_rows * (latent // 2 + 2 * topk)
    rs_words_per_rank = max_rows * latent
    ag = _build_ring(mapping, world * ag_words_per_rank, device)
    if ag is None:
        return None
    rs = _build_ring(mapping, world * rs_words_per_rank, device)
    if rs is None:
        return None
    logger.info(
        f"Nemotron Shortcut SM90 DEP{world} Lamport IPC active "
        f"(rank={mapping.tp_rank}, max_rows={max_rows})"
    )
    return DepLamportSm90(
        rank=mapping.tp_rank, world=world, max_rows=max_rows, latent=latent, topk=topk, ag=ag, rs=rs
    )


def build_dep_lmhead_lamport_sm90(
    mapping,
    hidden: int,
    vocab_shard: int,
    *,
    max_rows: int = 256,
    elem_bytes: int = 2,
    device: torch.device,
) -> DepLmHeadLamportSm90 | None:
    world = mapping.tp_size
    if world not in (2, 4, 8) or hidden % 2 != 0 or (vocab_shard * elem_bytes) % 4 != 0:
        return None
    ag_words = world * max_rows * (hidden // 2)
    a2a_words = world * max_rows * ((vocab_shard * elem_bytes) // 4)
    arg_words = world * max_rows * 2  # (val_f32_bits, global_idx_i32) per row
    ag = _build_ring(mapping, ag_words, device)
    a2a = _build_ring(mapping, a2a_words, device) if ag is not None else None
    arg = _build_ring(mapping, arg_words, device) if a2a is not None else None
    if ag is None or a2a is None or arg is None:
        return None
    logger.info(
        f"Nemotron Shortcut SM90 DEP{world} LMHead Lamport IPC active "
        f"(rank={mapping.tp_rank}, max_rows={max_rows}, shard={vocab_shard})"
    )
    return DepLmHeadLamportSm90(
        rank=mapping.tp_rank,
        world=world,
        max_rows=max_rows,
        hidden=hidden,
        vocab_shard=vocab_shard,
        elem_bytes=elem_bytes,
        ag=ag,
        a2a=a2a,
        arg=arg,
    )


def build_tp_lamport_ar_sm90(
    mapping, *, max_words: int = 64 * 8192, device: torch.device
) -> TpLamportArSm90 | None:
    world = mapping.tp_size
    if world not in (2, 4, 8):
        return None
    ring = _build_ring(mapping, world * max_words, device)
    if ring is None:
        return None
    logger.info(
        f"Nemotron Shortcut SM90 TP{world} Lamport AllReduce IPC active "
        f"(rank={mapping.tp_rank}, max_words={max_words})"
    )
    return TpLamportArSm90(
        rank=mapping.tp_rank, world=world, max_words_per_rank=max_words, ring=ring
    )


# ---------------------------------------------------------------------------
# 1. DEP Packed AllGather (latent BF16 + ids int32 + weights FP32)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n_lat", "n_kw", "share", "rank", "slot_words"])
def _dep_lamport_ag_kernel(
    src_lat,
    src_ids,
    src_w,
    dst_lat,
    dst_ids,
    dst_w,
    args,
    state,
    n_lat,
    n_kw,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own0 = rank.to(tl.int64) * share64
    n_lat64 = n_lat.to(tl.int64)
    n_kw64 = n_kw.to(tl.int64)
    n_lat_kw = n_lat + n_kw

    # 1. Copy own data into dst and push packed words to all peers
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        mw = w < share
        is_lat = w < n_lat
        is_id = (~is_lat) & (w < n_lat_kw)
        is_wt = (~is_lat) & (~is_id) & mw
        v_lat = tl.load(src_lat + w, mask=is_lat, other=0)
        v_id = tl.load(src_ids + (w - n_lat), mask=is_id, other=0)
        v_wt = tl.load(src_w + (w - n_lat_kw), mask=is_wt, other=0)
        v = tl.where(is_lat, v_lat, tl.where(is_id, v_id, v_wt))
        tl.store(dst_lat + rank.to(tl.int64) * n_lat64 + w, v, mask=is_lat)
        tl.store(dst_ids + rank.to(tl.int64) * n_kw64 + (w - n_lat), v, mask=is_id)
        tl.store(dst_w + rank.to(tl.int64) * n_kw64 + (w - n_lat_kw), v, mask=is_wt)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, vp, mask=mw)

    # 2. Clear previous slot's peer shares
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )

    # 3. Poll peers and unpack into dst_lat / dst_ids / dst_w
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                is_lat = w < n_lat
                is_id = (~is_lat) & (w < n_lat_kw)
                is_wt = (~is_lat) & (~is_id) & mw
                tl.store(dst_lat + q * n_lat64 + w, v, mask=is_lat)
                tl.store(dst_ids + q * n_kw64 + (w - n_lat), v, mask=is_id)
                tl.store(dst_w + q * n_kw64 + (w - n_lat_kw), v, mask=is_wt)

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)


def dep_lamport_allgather_sm90(
    latent: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, lam: DepLamportSm90
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = latent.shape[0]
    w = lam.world
    dev = latent.device
    dst_lat = torch.empty((w * m, lam.latent), dtype=latent.dtype, device=dev)
    dst_ids = torch.empty((w * m, lam.topk), dtype=ids.dtype, device=dev)
    dst_w = torch.empty((w * m, lam.topk), dtype=weights.dtype, device=dev)
    n_lat = m * (lam.latent // 2)
    n_kw = m * lam.topk
    share = n_lat + 2 * n_kw
    pdl = get_env_enable_pdl()
    _dep_lamport_ag_kernel[(_PROGRAMS,)](
        latent.contiguous().view(torch.int32).reshape(-1),
        ids.contiguous().view(torch.int32).reshape(-1),
        weights.contiguous().view(torch.int32).reshape(-1),
        dst_lat.view(torch.int32).reshape(-1),
        dst_ids.view(torch.int32).reshape(-1),
        dst_w.view(torch.int32).reshape(-1),
        lam.ag.args,
        lam.ag.state,
        n_lat,
        n_kw,
        share,
        lam.rank,
        lam.ag.max_words,
        WORLD=w,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return dst_lat, dst_ids, dst_w


# ---------------------------------------------------------------------------
# 2. DEP Fused FP32 ReduceScatter + fc2_norm RMSNorm
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["rows", "share", "rank", "slot_words", "eps"])
def _dep_lamport_rs_rmsnorm_kernel(
    src_f32,
    norm_w,
    dst_bf16,
    args,
    state,
    rows,
    share,
    rank,
    slot_words,
    eps,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Row-strided FP32 ReduceScatter fused with fc2_norm RMSNorm -> BF16."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own_off = rank.to(tl.int64) * share64

    # 1. Push each peer's rows in row-strided order matching poll order!
    for r in range(pid, rows, nprog):
        row_off = r.to(tl.int64) * L + cols
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                v = tl.load(src_f32 + q * share64 + row_off, mask=col_ok, other=0)
                vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                tl.store(peer + slot_off + own_off + row_off, vp, mask=col_ok)

    # 2. Clear previous slot's peer shares
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    prev_rows = prev_share // L
    for r in range(pid, prev_rows, nprog):
        row_off = r.to(tl.int64) * L + cols
        for q in tl.static_range(WORLD):
            if q != rank:
                tl.store(
                    local + prev_off + q * prev_share.to(tl.int64) + row_off,
                    tl.full([L_PAD], _SENTINEL_C, tl.int32),
                    mask=col_ok,
                )

    # 3. Poll peers, sum in deterministic rank order 0..WORLD-1, apply RMSNorm -> BF16
    nw = tl.load(norm_w + cols, mask=col_ok, other=0.0).to(tl.float32)
    for r in range(pid, rows, nprog):
        row_off = r.to(tl.int64) * L + cols
        acc = tl.zeros([L_PAD], dtype=tl.float32)
        for q in tl.static_range(WORLD):
            if q == rank:
                vq = tl.load(src_f32 + rank.to(tl.int64) * share64 + row_off, mask=col_ok, other=0)
            else:
                q_ptr = local + slot_off + q * share64 + row_off
                vq = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                pending = tl.sum(((vq == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                while pending > 0:
                    vq = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
            acc += vq.to(tl.float32, bitcast=True)
        # Round sum to BF16 before RMSNorm (exact match to mixed.to(latent.dtype) + rms_norm)
        x_f = tl.where(col_ok, acc.to(tl.bfloat16).to(tl.float32), 0.0)
        inv = tl.math.rsqrt(tl.sum(x_f * x_f, axis=0) * (1.0 / L) + eps)
        out_bf = ((x_f * inv) * nw).to(tl.bfloat16)
        tl.store(dst_bf16 + row_off, out_bf, mask=col_ok)

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)


def dep_lamport_reducescatter_rmsnorm_sm90(
    mixed: torch.Tensor, norm_weight: torch.Tensor, eps: float, lam: DepLamportSm90
) -> torch.Tensor:
    rows = mixed.shape[0] // lam.world
    L = lam.latent
    dst = torch.empty((rows, L), dtype=norm_weight.dtype, device=mixed.device)
    share = rows * L
    pdl = get_env_enable_pdl()
    _dep_lamport_rs_rmsnorm_kernel[(_PROGRAMS,)](
        mixed.contiguous().view(torch.int32).reshape(-1),
        norm_weight,
        dst,
        lam.rs.args,
        lam.rs.state,
        rows,
        share,
        lam.rank,
        lam.rs.max_words,
        float(eps),
        L=L,
        L_PAD=triton.next_power_of_2(L),
        WORLD=lam.world,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return dst


# ---------------------------------------------------------------------------
# 3. DEP BF16 LMHead Lamport: AllGather + AllToAll Transpose + Split-V Greedy Argmax
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["share", "rank", "slot_words"])
def _dep_lmhead_ag_bf16_kernel(
    src_i32,
    dst_i32,
    args,
    state,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own0 = rank.to(tl.int64) * share64

    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        mw = w < share
        v = tl.load(src_i32 + w, mask=mw, other=0)
        tl.store(dst_i32 + own0 + w, v, mask=mw)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_BF16_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, vp, mask=mw)

    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(local + prev_off + q0 + w, tl.full([BLOCK], _SENTINEL_C, tl.int32), mask=w < prev_share)

    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share64
            q_dst = dst_i32 + q * share64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                tl.store(q_dst + w, v, mask=mw)

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)


@triton.jit(do_not_specialize=["m", "vw", "share", "rank", "slot_words"])
def _dep_lmhead_a2a_transpose_kernel(
    src_i32,
    dst_i32,
    args,
    state,
    m,
    vw,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    vw64 = vw.to(tl.int64)
    full_vw64 = WORLD * vw64
    own_slot_off = rank.to(tl.int64) * share64

    for q in tl.static_range(WORLD):
        if q != rank:
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            src_q = src_i32 + q * share64
            dst_p = peer + slot_off + own_slot_off
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(src_q + w, mask=mw, other=0)
                tl.store(dst_p + w, tl.where(v == _SENTINEL_C, _FALLBACK_BF16_C, v), mask=mw)

    src_own = src_i32 + rank.to(tl.int64) * share64
    own_col0 = rank.to(tl.int64) * vw64
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        mw = w < share
        row = w // vw
        col = w - row * vw
        v = tl.load(src_own + w, mask=mw, other=0)
        tl.store(dst_i32 + row.to(tl.int64) * full_vw64 + own_col0 + col.to(tl.int64), v, mask=mw)

    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(local + prev_off + q0 + w, tl.full([BLOCK], _SENTINEL_C, tl.int32), mask=w < prev_share)

    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share64
            q_col0 = q * vw64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                row = w // vw
                col = w - row * vw
                tl.store(dst_i32 + row.to(tl.int64) * full_vw64 + q_col0 + col.to(tl.int64), v, mask=mw)

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)


@triton.jit
def _local_argmax_shard_kernel(
    logits_ptr,
    val_out_ptr,
    idx_out_ptr,
    total_rows,
    v_shard,
    v_offset,
    BLOCK: tl.constexpr,
):
    """Per-row local argmax over [WORLD * m, v_shard] (plain FP32 max, exact smallest-index tie-break)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= total_rows:
        return
    offs = tl.arange(0, BLOCK)
    best_v = float("-inf")
    best_i = 0
    base = logits_ptr + row * v_shard
    for c0 in range(0, v_shard, BLOCK):
        c = c0 + offs
        mask = c < v_shard
        v = tl.load(base + c, mask=mask, other=float("-inf")).to(tl.float32)
        vmax = tl.max(v, axis=0)
        if vmax > best_v:
            best_v = vmax
            best_i = tl.min(tl.where(mask & (v == vmax), c, v_shard), axis=0)
    tl.store(val_out_ptr + row, best_v)
    tl.store(idx_out_ptr + row, (best_i + v_offset).to(tl.int32))


@triton.jit(do_not_specialize=["m", "rank", "slot_words"])
def _dep_argmax_exchange_kernel(
    val_f32,
    idx_i32,
    out_tok_i32,
    args,
    state,
    m,
    rank,
    slot_words,
    WORLD: tl.constexpr,
):
    """1-CTA NVLink P2P exchange of (val, idx) across WORLD ranks -> exact global argmax per row."""
    slot = tl.load(state)
    prev_m = tl.load(state + 1)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    # Push each peer q's m pairs (2 words/row)
    for r in range(0, m):
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                src_r = q * m + r
                vb = tl.load(val_f32 + src_r).to(tl.int32, bitcast=True)
                ib = tl.load(idx_i32 + src_r)
                vb = tl.where(vb == _SENTINEL_C, _FALLBACK_C, vb)
                base_p = peer + slot_off + (rank * m + r) * 2
                tl.store(base_p, vb)
                tl.store(base_p + 1, ib)

    # Clear previous slot
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for r in range(0, prev_m):
        for q in tl.static_range(WORLD):
            if q != rank:
                base_c = local + prev_off + (q * prev_m + r) * 2
                tl.store(base_c, _SENTINEL_C)
                tl.store(base_c + 1, _SENTINEL_C)

    # Poll peers and reduce global argmax for own m rows
    for r in range(0, m):
        best_v = tl.load(val_f32 + rank * m + r)
        best_i = tl.load(idx_i32 + rank * m + r)
        for q in tl.static_range(WORLD):
            if q != rank:
                base_q = local + slot_off + (q * m + r) * 2
                vb = tl.load(base_q, volatile=True)
                while vb == _SENTINEL_C:
                    vb = tl.load(base_q, volatile=True)
                ib = tl.load(base_q + 1, volatile=True)
                while ib == _SENTINEL_C:
                    ib = tl.load(base_q + 1, volatile=True)
                vf = vb.to(tl.float32, bitcast=True)
                better = (vf > best_v) | ((vf == best_v) & (ib < best_i))
                best_v = tl.where(better, vf, best_v)
                best_i = tl.where(better, ib, best_i)
        tl.store(out_tok_i32 + r, best_i)

    tl.store(state, (slot + 1) % 3)
    tl.store(state + 1, m)


def dep_lmhead_allgather_bf16_sm90(x: torch.Tensor, lam: DepLmHeadLamportSm90) -> torch.Tensor:
    m, h = x.shape
    dst = torch.empty((lam.world * m, h), dtype=x.dtype, device=x.device)
    share = m * (h // 2)
    pdl = get_env_enable_pdl()
    _dep_lmhead_ag_bf16_kernel[(_PROGRAMS,)](
        x.contiguous().view(torch.int32).reshape(-1),
        dst.view(torch.int32).reshape(-1),
        lam.ag.args,
        lam.ag.state,
        share,
        lam.rank,
        lam.ag.max_words,
        WORLD=lam.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return dst


def dep_lmhead_alltoall_transpose_sm90(
    shard_out: torch.Tensor, lam: DepLmHeadLamportSm90
) -> torch.Tensor:
    m = shard_out.shape[0] // lam.world
    v_shard = shard_out.shape[1]
    elem_b = shard_out.element_size()
    vw = (v_shard * elem_b) // 4
    share = m * vw
    dst = torch.empty((m, lam.world * v_shard), dtype=shard_out.dtype, device=shard_out.device)
    pdl = get_env_enable_pdl()
    _dep_lmhead_a2a_transpose_kernel[(_PROGRAMS,)](
        shard_out.contiguous().view(torch.int32).reshape(-1),
        dst.view(torch.int32).reshape(-1),
        lam.a2a.args,
        lam.a2a.state,
        m,
        vw,
        share,
        lam.rank,
        lam.a2a.max_words,
        WORLD=lam.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return dst


def dep_lmhead_argmax_exchange_sm90(
    shard_out: torch.Tensor, lam: DepLmHeadLamportSm90
) -> torch.Tensor:
    total_rows, v_shard = shard_out.shape
    m = total_rows // lam.world
    dev = shard_out.device
    vals = torch.empty((total_rows,), dtype=torch.float32, device=dev)
    idxs = torch.empty((total_rows,), dtype=torch.int32, device=dev)
    _local_argmax_shard_kernel[(total_rows,)](
        shard_out.contiguous(),
        vals,
        idxs,
        total_rows,
        v_shard,
        lam.rank * v_shard,
        BLOCK=2048,
        num_warps=8,
    )
    out = torch.empty((m,), dtype=torch.int32, device=dev)
    _dep_argmax_exchange_kernel[(1,)](
        vals, idxs, out, lam.arg.args, lam.arg.state, m, lam.rank, lam.arg.max_words, WORLD=lam.world, num_warps=1
    )
    return out


# ---------------------------------------------------------------------------
# 4. TP4 / TP8 One-Shot NVLink P2P Lamport AllReduce (BF16 / FP32)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n_words", "rank", "slot_words"])
def _tp_lamport_ar_kernel(
    src_i32,
    dst_i32,
    args,
    state,
    n_words,
    rank,
    slot_words,
    IS_BF16: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_words = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    nw64 = n_words.to(tl.int64)
    own_off = rank.to(tl.int64) * nw64
    fb = _FALLBACK_BF16_C if IS_BF16 else _FALLBACK_C

    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        v = tl.load(src_i32 + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, fb, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own_off + w, vp, mask=mw)

    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_words.to(tl.int64)
            for start in range(pid * BLOCK, prev_words, nprog * BLOCK):
                w = start + offs
                tl.store(local + prev_off + q0 + w, tl.full([BLOCK], _SENTINEL_C, tl.int32), mask=w < prev_words)

    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        if IS_BF16:
            acc_lo = tl.zeros([BLOCK], dtype=tl.float32)
            acc_hi = tl.zeros([BLOCK], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    vq = tl.load(src_i32 + w, mask=mw, other=0)
                else:
                    q_ptr = local + slot_off + q * nw64 + w
                    vq = tl.load(q_ptr, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                    while pending > 0:
                        vq = tl.load(q_ptr, mask=mw, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                lo = (vq & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                hi = ((vq >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                acc_lo += lo
                acc_hi += hi
            lo16 = acc_lo.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
            hi16 = acc_hi.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
            tl.store(dst_i32 + w, lo16 | (hi16 << 16), mask=mw)
        else:
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    vq = tl.load(src_i32 + w, mask=mw, other=0)
                else:
                    q_ptr = local + slot_off + q * nw64 + w
                    vq = tl.load(q_ptr, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                    while pending > 0:
                        vq = tl.load(q_ptr, mask=mw, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                acc += vq.to(tl.float32, bitcast=True)
            tl.store(dst_i32 + w, acc.to(tl.int32, bitcast=True), mask=mw)

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, n_words)
        tl.store(state + 2, 0)


def tp_lamport_allreduce_sm90(x: torch.Tensor, ar: TpLamportArSm90) -> torch.Tensor:
    is_bf16 = x.dtype == torch.bfloat16
    xc = x.contiguous()
    n_words = xc.numel() // 2 if is_bf16 else xc.numel()
    dst = torch.empty_like(xc)
    pdl = get_env_enable_pdl()
    _tp_lamport_ar_kernel[(_PROGRAMS,)](
        xc.view(torch.int32).reshape(-1),
        dst.view(torch.int32).reshape(-1),
        ar.ring.args,
        ar.ring.state,
        n_words,
        ar.rank,
        ar.ring.max_words,
        IS_BF16=is_bf16,
        WORLD=ar.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return dst
