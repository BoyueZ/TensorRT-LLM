# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-cleaning 1-way NVLS Lamport collectives for Rubin (SM107) and Blackwell TP2 / TP4 / TP8.

Each ring allocates a 4-slot ``McastGPUBuffer`` initialized to the ``-0.0`` sentinel
(``0x80000000`` for FP32, ``0x80008000`` for BF16x2). Every call advances a 2-word GPU
rotation state once per CTA, emits an early PDL trigger so the following GEMM can prefetch
weights during NVLink flight, pushes the local shard via a single 1-way ``multimem.st``,
polls only peer slots while self-cleaning each received 16-byte vector back to ``-0.0``
inline, and fuses the rank-order FP32 sum with RMSNorm / WideResidual + FP8/NVFP4 quant.

Deadlock-freedom guarantee (dual-ring concurrency on ``moe_stream`` || ``main_stream``):
- Ring A (``RubinSelfCleanArRmsNormKernel``): at most ``MAX_RING_A_CTAS`` (96 on >=200-SM GPUs, 64 otherwise) CTAs.
- Ring B (``RubinSelfCleanWideResidualKernel`` / ``RubinSelfCleanArAddRmsNormKernel``):
  at most ``MAX_RING_B_CTAS`` (96) CTAs.
- ``96 + 96 = 192 < 212`` SMs on VR200 (and ``tp_overlap_spare_sms(rows)`` reserves
  ``ring_b_ctas(rows) + 4`` SMs for ``small_m_experts``), guaranteeing simultaneous hardware
  residency with zero Coffman hold-and-wait cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int8, Int16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from tensorrt_llm.logger import logger

from .. import act_quant
from ..aten_reduce import VECTOR, mean_factor, vectorized_row_block
from ..ptx_math import (
    ENABLE_PDL,
    add_rn,
    cluster_address,
    fma_rn,
    mul_rn,
    rsqrt_approx,
    store_cluster_f32,
)
from ..rms_norm import accumulate_squares, aten_block_sum, combine_lanes, normalize_into

NUM_SLOTS = 4
MAX_RING_A_CTAS = 48
MAX_RING_B_CTAS = 96
MAX_NVLS_ROWS = 96


@functools.cache
def _ring_a_cap(dev_idx: int) -> int:
    return MAX_RING_A_CTAS


# ---------------------------------------------------------------------------
# Self-contained PTX primitives
# ---------------------------------------------------------------------------


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(v, *, loc=None, ip=None):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _lv(v, *, loc=None, ip=None):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _fv(v, *, loc=None, ip=None):
    return Float32(v).ir_value(loc=loc, ip=ip)


def _unpack(res, ty, cls, n, *, loc=None, ip=None):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ld_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _ld_volatile_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _multimem_st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_volatile_v4_neg0_f32(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)],
        "st.volatile.global.v4.b32 [$0], {0x80000000, 0x80000000, 0x80000000, 0x80000000};",
        "l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_volatile_v4_neg0_bf16(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)],
        "st.volatile.global.v4.b32 [$0], {0x80008000, 0x80008000, 0x80008000, 0x80008000};",
        "l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_gpu_u32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_release_gpu_u32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_acq_rel_u32(addr, val, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _gdc_launch(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _sanitize_f32(w, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.eq.b32 p, $1, 0x80000000;\nselp.b32 $0, 0, $1, p;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sanitize_bf16x2(word, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(word, loc=loc, ip=ip)],
            "{\n.reg .pred p, q;\n.reg .b32 l, h;\n"
            "and.b32 l, $1, 0xffff;\nsetp.eq.b32 p, l, 0x8000;\nselp.b32 l, 0, l, p;\n"
            "and.b32 h, $1, 0xffff0000;\nsetp.eq.b32 q, h, 0x80000000;\nselp.b32 h, 0, h, q;\n"
            "or.b32 $0, l, h;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clean4_f32(w0, w1, w2, w3, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .pred p;\n"
            "setp.ne.b32 p, $1, 0x80000000;\nsetp.ne.and.b32 p, $2, 0x80000000, p;\n"
            "setp.ne.and.b32 p, $3, 0x80000000, p;\nsetp.ne.and.b32 p, $4, 0x80000000, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clean4_bf16(w0, w1, w2, w3, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .b32 a, b, c, d, m;\n.reg .pred p;\n"
            "xor.b32 a, $1, 0x80008000;\nxor.b32 b, $2, 0x80008000;\n"
            "xor.b32 c, $3, 0x80008000;\nxor.b32 d, $4, 0x80008000;\n"
            "and.b32 m, a, 0xffff;\nsetp.ne.b32 p, m, 0;\n"
            "and.b32 m, a, 0xffff0000;\nsetp.ne.and.b32 p, m, 0, p;\n"
            "and.b32 m, b, 0xffff;\nsetp.ne.and.b32 p, m, 0, p;\n"
            "and.b32 m, b, 0xffff0000;\nsetp.ne.and.b32 p, m, 0, p;\n"
            "and.b32 m, c, 0xffff;\nsetp.ne.and.b32 p, m, 0, p;\n"
            "and.b32 m, c, 0xffff0000;\nsetp.ne.and.b32 p, m, 0, p;\n"
            "and.b32 m, d, 0xffff;\nsetp.ne.and.b32 p, m, 0, p;\n"
            "and.b32 m, d, 0xffff0000;\nsetp.ne.and.b32 p, m, 0, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _i32_to_f32_bits(w, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_iv(w, loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def _acc_bf16x2(word, acc_lo, acc_hi, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_iv(word, loc=loc, ip=ip), _fv(acc_lo, loc=loc, ip=ip), _fv(acc_hi, loc=loc, ip=ip)],
        "{\n.reg .b32 l, h;\n.reg .f32 fl, fh;\n"
        "shl.b32 l, $2, 16;\nand.b32 h, $2, 0xffff0000;\n"
        "mov.b32 fl, l;\nmov.b32 fh, h;\n"
        "add.rn.f32 $0, $3, fl;\nadd.rn.f32 $1, $4, fh;\n}",
        "=f,=f,r,f,f",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.f32(), Float32, 2, loc=loc, ip=ip)


@dsl_user_op
def _unpack_bf16x2(word, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_iv(word, loc=loc, ip=ip)],
        "{\n.reg .b32 l, h;\n"
        "shl.b32 l, $2, 16;\nand.b32 h, $2, 0xffff0000;\n"
        "mov.b32 $0, l;\nmov.b32 $1, h;\n}",
        "=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.f32(), Float32, 2, loc=loc, ip=ip)


@dsl_user_op
def _round_f32_bf16_f32(v, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(v, loc=loc, ip=ip)],
            "{\n.reg .b16 h;\n.reg .b32 b;\ncvt.rn.bf16.f32 h, $1;\ncvt.u32.u16 b, h;\n"
            "shl.b32 b, b, 16;\nmov.b32 $0, b;\n}",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _advance_ring_step(
    ring_state: Int64,
    total_ctas: Int32,
    step: Int32,
    launch_pdl: cutlass.Constexpr[bool] = False,
):
    old = _atom_add_acq_rel_u32(ring_state + Int64(4), Int32(1))
    if old == total_ctas - 1:
        _st_release_gpu_u32(ring_state + Int64(4), Int32(0))
        _st_release_gpu_u32(ring_state, step + Int32(1))
        if cutlass.const_expr(launch_pdl):
            _gdc_launch()


# ---------------------------------------------------------------------------
# Workspace & SM-budget helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RubinNvlsRing:
    """4-slot NVLS multicast ring initialized with ``-0.0`` Lamport sentinels."""

    rank: int
    world: int
    max_words: int
    buf_bytes: int
    handle: Any
    uc_buf: torch.Tensor
    mc_buf: torch.Tensor
    uc_base: int
    mc_base: int
    ring_state: torch.Tensor
    ring_state_ptr: int
    sentinel_word: int

    def fits(self, per_rank_words: int) -> bool:
        return 0 < per_rank_words * self.world <= self.max_words


def wr_nvls_split(tokens: int) -> int:
    """Cluster split for Ring B, keeping total CTAs ``<= MAX_RING_B_CTAS`` (96)."""
    if tokens * 4 <= MAX_RING_B_CTAS:
        return 4
    if tokens * 2 <= MAX_RING_B_CTAS:
        return 2
    return 1


def nvls_tp_overlap_spare_sms(rows: int) -> int:
    """Even SM count reserved for concurrent Ring B + margin (Coffman deadlock-free)."""
    ring_b_ctas = min(max(1, rows), MAX_RING_B_CTAS) * wr_nvls_split(max(1, rows))
    raw = ring_b_ctas + 4
    return (raw + 1) & ~1


def build_rubin_nvls_ring(
    mapping,
    max_per_rank_words: int,
    device: torch.device,
    *,
    bf16_sentinel: bool,
    tag: str = "nvls",
) -> RubinNvlsRing | None:
    """Allocate a 4-slot NVLS multicast ring for single-node TP2 / TP4 / TP8, or None."""
    world = mapping.tp_size
    if world not in (2, 4, 8) or mapping.is_multi_node() or world > mapping.gpus_per_node:
        return None
    try:
        from tensorrt_llm._torch.distributed.ops import get_or_scale_allreduce_mnnvl_workspace
        from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer

        comm = get_or_scale_allreduce_mnnvl_workspace(mapping, torch.bfloat16)["comm"]
        max_words = int(max_per_rank_words) * world
        need_bytes = max_words * 4
        buf_bytes = -(-need_bytes // (1 << 20)) << 20
        handle = McastGPUBuffer(
            NUM_SLOTS * buf_bytes,
            world,
            mapping.tp_rank,
            mapping.local_rank,
            mapping.is_multi_node(),
            comm.py2f(),
        )
        sentinel_word = 0x80008000 if bf16_sentinel else 0x80000000
        uc_buf = handle.get_uc_buffer(
            mapping.tp_rank, (NUM_SLOTS * buf_bytes // 4,), torch.uint32, 0
        )
        mc_buf = handle.get_mc_buffer((1,), torch.uint8, 0)
        uc_buf.fill_(sentinel_word)
        torch.cuda.synchronize()
        comm.Barrier()
        ring_state = torch.zeros((2,), dtype=torch.uint32, device=device)
        ring = RubinNvlsRing(
            rank=mapping.tp_rank,
            world=world,
            max_words=buf_bytes // 4,
            buf_bytes=buf_bytes,
            handle=handle,
            uc_buf=uc_buf,
            mc_buf=mc_buf,
            uc_base=int(uc_buf.data_ptr()),
            mc_base=int(mc_buf.data_ptr()),
            ring_state=ring_state,
            ring_state_ptr=int(ring_state.data_ptr()),
            sentinel_word=sentinel_word,
        )
        logger.info(
            f"Nemotron Shortcut Rubin Self-Clean NVLS TP{world} ring ({tag}) active: "
            f"{NUM_SLOTS * buf_bytes / (1 << 20):.1f} MiB/rank ({NUM_SLOTS} slots)"
        )
        return ring
    except Exception as error:  # noqa: BLE001 (fall back cleanly to stock tp_reduce)
        logger.warning(
            f"Nemotron Shortcut Rubin NVLS ring ({tag}) init disabled "
            f"({type(error).__name__}: {error})"
        )
        return None


# ---------------------------------------------------------------------------
# 1. Ring A: Self-Clean 1-Way NVLS FP32 AR + BF16-round + RMSNorm + Quant
# ---------------------------------------------------------------------------


class RubinSelfCleanArRmsNormKernel:
    """1-kernel self-cleaning 1-way NVLS FP32 AR + BF16 round + ATen RMSNorm + FP8/NVFP4."""

    def __init__(
        self,
        width: int,
        world: int,
        block: int,
        max_ctas: int,
        quant: int,
        skip_bf16: bool = False,
    ):
        assert width % 64 == 0 and block % 32 == 0 and block <= 1024
        self.width = width
        self.world = world
        self.block = block
        self.num_warps = block // 32
        self.max_ctas = max_ctas
        self.quant = quant
        self.skip_bf16 = bool(skip_bf16 and quant != act_quant.NONE)
        self.vectors = width // VECTOR
        self.iters = -(-self.vectors // block)
        self.row_bytes = width * 4
        self.padded_cols = act_quant.padded_scale_cols(width)

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        uc_base: Int64,
        mc_base: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        m: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        grid_x = m if m < self.max_ctas else Int32(self.max_ctas)
        self.kernel(
            x_ptr,
            uc_base,
            mc_base,
            ring_state,
            buf_bytes,
            weight,
            out,
            q_scale,
            q_data,
            q_sf,
            m,
            rank,
            grid_x,
            factor,
            eps,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.block, 1, 1),
            stream=stream,
            use_pdl=ENABLE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: Int64,
        uc_base: Int64,
        mc_base: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        m: Int32,
        rank: Int32,
        grid_x: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31

        smem = cutlass.memory.SmemAllocator()
        wsum = smem.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)
        scale_s = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=16)

        w_vecs = cute.zipped_divide(weight, (VECTOR,))
        w_frags = []
        for it in cutlass.range_constexpr(self.iters):
            j = tid + it * self.block
            wf = cute.make_rmem_tensor((VECTOR,), BFloat16)
            if j < self.vectors:
                cute.autovec_copy(w_vecs[(None, j)], wf)
            w_frags.append(wf)
        qc = (
            act_quant.QuantConstants(self.quant, q_scale)
            if cutlass.const_expr(self.quant != act_quant.NONE)
            else None
        )

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()
        gstep = _ld_acquire_gpu_u32(ring_state)
        slot = gstep & Int32(NUM_SLOTS - 1)

        slot_off = Int64(slot) * Int64(buf_bytes)
        mc_cur = mc_base + slot_off
        uc_cur = uc_base + slot_off

        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            row_in = x_ptr + Int64(row) * Int64(self.row_bytes)
            slot_mc = mc_cur + Int64(row * self.world + rank) * Int64(self.row_bytes)
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                if j < self.vectors:
                    off = Int64(j) * 16
                    w = _ld_v4(row_in + off)
                    _multimem_st_v4(
                        slot_mc + off,
                        _sanitize_f32(w[0]),
                        _sanitize_f32(w[1]),
                        _sanitize_f32(w[2]),
                        _sanitize_f32(w[3]),
                    )

        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            row_in = x_ptr + Int64(row) * Int64(self.row_bytes)
            row_uc = uc_cur + Int64(row * self.world) * Int64(self.row_bytes)
            acc_sq = cute.make_rmem_tensor((VECTOR,), Float32)
            acc_sq.fill(0.0)
            kept = []
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                vals = cute.make_rmem_tensor((VECTOR,), Float32)
                vals.fill(0.0)
                if j < self.vectors:
                    off = Int64(j) * 16
                    own_w = _ld_v4(row_in + off)
                    words = cute.make_rmem_tensor((self.world * 4,), Int32)
                    arrived = cute.make_rmem_tensor((self.world,), Int32)
                    for r in cutlass.range_constexpr(self.world):
                        if r == rank:
                            words[r * 4 + 0] = own_w[0]
                            words[r * 4 + 1] = own_w[1]
                            words[r * 4 + 2] = own_w[2]
                            words[r * 4 + 3] = own_w[3]
                            arrived[r] = Int32(1)
                        else:
                            arrived[r] = Int32(0)
                    done = Int32(0)
                    while done == 0:
                        done = Int32(1)
                        for r in cutlass.range_constexpr(self.world):
                            if arrived[r] == 0:
                                paddr = row_uc + Int64(r * self.row_bytes) + off
                                pw = _ld_volatile_v4(paddr)
                                if _clean4_f32(pw[0], pw[1], pw[2], pw[3]) != 0:
                                    words[r * 4 + 0] = pw[0]
                                    words[r * 4 + 1] = pw[1]
                                    words[r * 4 + 2] = pw[2]
                                    words[r * 4 + 3] = pw[3]
                                    _st_volatile_v4_neg0_f32(paddr)
                                    arrived[r] = Int32(1)
                                else:
                                    done = Int32(0)
                    for e in cutlass.range_constexpr(4):
                        s = _i32_to_f32_bits(words[0 * 4 + e])
                        for r in cutlass.range_constexpr(1, self.world):
                            s = add_rn(s, _i32_to_f32_bits(words[r * 4 + e]))
                        vals[e] = _round_f32_bf16_f32(s)
                    accumulate_squares(acc_sq, vals)
                kept.append(vals)

            ws = combine_lanes(acc_sq)
            for hop in cutlass.range_constexpr(5):
                ws = add_rn(ws, cute.arch.shuffle_sync_down(ws, offset=16 >> hop))
            if lane == 0:
                wsum[warp] = ws
            cute.arch.sync_threads()
            if tid == 0:
                rs = wsum[0]
                for w in cutlass.range_constexpr(1, self.num_warps):
                    rs = add_rn(rs, wsum[w])
                scale_s[0] = rsqrt_approx(add_rn(mul_rn(rs, factor), eps))
            cute.arch.sync_threads()
            if row + grid_x >= m:
                if tid == 0:
                    _advance_ring_step(ring_state, grid_x, gstep, launch_pdl=ENABLE_PDL)
            inv = scale_s[0]

            o_vecs = cute.zipped_divide(out[row, None], (VECTOR,))
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                res = cute.make_rmem_tensor((VECTOR,), BFloat16)
                res.fill(0.0)
                if j < self.vectors:
                    normalize_into(res, kept[it].load(), inv, w_vecs, j, w_frags[it])
                    if cutlass.const_expr(not self.skip_bf16):
                        cute.autovec_copy(res, o_vecs[(None, j)])
                if cutlass.const_expr(self.quant != act_quant.NONE):
                    qf = cute.make_rmem_tensor((VECTOR,), Float32)
                    qf.store(res.load().to(Float32))
                    code, byte = act_quant.quantize_vector(qc, qf)
                    if j < self.vectors:
                        act_quant.store_codes(self.quant, q_data, row, j, code)
                        if cutlass.const_expr(self.quant == act_quant.NVFP4):
                            if j % 4 == 0:
                                act_quant.store_scale(q_sf, row, j, self.padded_cols, byte)
            if row + grid_x < m:
                cute.arch.sync_threads()
        if cutlass.const_expr(self.quant == act_quant.NVFP4):
            act_quant.zero_scale_pad(
                q_sf, m, self.padded_cols, bidx * self.block + tid, grid_x * self.block
            )


RubinSelfCleanArRmsNormKernel.kernel.set_name_prefix(
    RubinSelfCleanArRmsNormKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile_sc_ar_rmsnorm(
    width: int, world: int, block: int, max_ctas: int, quant: int, skip_bf16: bool = False
):
    rows, w = cute.sym_int(), cute.sym_int(divisibility=VECTOR)
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinSelfCleanArRmsNormKernel(
        width, world, block, max_ctas, quant, skip_bf16=skip_bf16
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        cute.runtime.make_fake_compact_tensor(BFloat16, (w,), assumed_align=8),
        cute.runtime.make_fake_tensor(
            BFloat16, (rows, w), stride=(cute.sym_int64(divisibility=VECTOR), 1), assumed_align=8
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def _prep_quant_args(plan: Any, rows: int, width: int, fallback: torch.Tensor):
    if plan is None or not plan.wants(rows):
        q_code = torch.int16
        dummy_s = torch.empty((1,), dtype=torch.float32, device=fallback.device)
        dummy_d = fallback.view(q_code)
        dummy_sf = fallback.view(torch.int8).reshape(-1)
        return act_quant.NONE, None, dummy_s, dummy_d, dummy_sf
    qbuf = act_quant.buffers(plan, rows, width, fallback.device)
    if plan.kind == act_quant.FP8:
        q_data = qbuf.data.view(torch.int32)
        q_sf = fallback.view(torch.int8).reshape(-1)
    else:
        q_data = qbuf.data.view(torch.int16)
        q_sf = qbuf.scales.view(torch.int8).reshape(-1)
    return plan.kind, qbuf, plan.scale, q_data, q_sf


def _nvls_row_block(width: int) -> int:
    b = vectorized_row_block(1, width)
    if b is not None:
        return b
    dim0 = width // VECTOR
    return max(32, min(1 << (dim0.bit_length() - 1), 512))


def _nvls_poll_block(width: int, vec: int = VECTOR) -> int:
    """Smallest power-of-2 CTA width (<= 1024) covering a row in one NVLink poll iteration."""
    vecs = max(1, (width + vec - 1) // vec)
    p2 = 1 << (vecs - 1).bit_length()
    return max(32, min(p2, 1024))


def rubin_nvls_ar_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    ring: RubinNvlsRing,
    *,
    plan: Any = None,
) -> torch.Tensor:
    """Self-clean 1-way NVLS FP32 AR + BF16 round + RMSNorm (+ optional FP8/NVFP4 quant)."""
    rows, width = x.shape
    xc = x.contiguous()
    out = torch.empty((rows, width), dtype=weight.dtype, device=x.device)
    qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(plan, rows, width, out)
    skip_bf16 = qkind != act_quant.NONE and act_quant.can_skip_bf16(plan, rows)
    block = _nvls_poll_block(width, VECTOR)
    fn = _compile_sc_ar_rmsnorm(
        width, ring.world, block, _ring_a_cap(x.device.index), qkind, skip_bf16
    )
    fn(
        int(xc.data_ptr()),
        ring.uc_base,
        ring.mc_base,
        ring.ring_state_ptr,
        ring.buf_bytes,
        weight,
        out,
        q_scale,
        q_data,
        q_sf,
        rows,
        ring.rank,
        mean_factor(rows, width),
        float(eps),
    )
    if qbuf is not None:
        act_quant.attach(out, qbuf)
    return out


# ---------------------------------------------------------------------------
# 2. Ring B: Self-Clean 1-Way NVLS BF16x8 AR + Overlapped Streams + WideResidual
#            (1 or 2 reads, optional replicated addend, inline FP8/NVFP4 quant)
# ---------------------------------------------------------------------------


class RubinSelfCleanWideResidualKernel:
    """1-kernel self-cleaning 1-way NVLS BF16x8 AR + S=3 WideResidual + 1-2 RMSNorm + Quant."""

    def __init__(
        self,
        hidden: int,
        world: int,
        block: int,
        split: int,
        num_reads: int,
        has_add: bool,
        store: bool,
        q0: int,
        q1: int,
    ):
        assert hidden % 64 == 0 and split in (1, 2, 4) and block % 32 == 0
        assert num_reads in (1, 2)
        self.hidden = hidden
        self.world = world
        self.split = split
        self.num_reads = num_reads
        self.has_add = has_add
        self.store = store
        self.q0 = q0
        self.q1 = q1 if num_reads == 2 else act_quant.NONE
        self.run = 32 // split
        self.vectors = hidden // VECTOR
        self.slots = -(-self.vectors // 32) * self.run
        self.lanes = block // split
        self.threads = max(128, self.lanes)
        self.iters = -(-self.slots // self.threads)
        self.sum_iters = -(-self.slots // self.lanes)
        self.vec8_run = self.run // 2
        self.vec8_total = hidden // 8
        self.slots8 = self.slots // 2
        self.iters8 = -(-self.slots8 // self.threads)
        self.row_bytes = hidden * 2
        self.padded_cols = act_quant.padded_scale_cols(hidden)

    def _vector(self, slot, crank):
        return (slot // self.run) * 32 + crank * self.run + slot % self.run

    def _vec8(self, slot8, crank):
        return (slot8 // self.vec8_run) * 16 + crank * self.vec8_run + slot8 % self.vec8_run

    @cute.jit
    def __call__(
        self,
        streams: cute.Tensor,
        u_ptr: Int64,
        add_ptr: Int64,
        uc_base: Int64,
        mc_base: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        write_f: cute.Tensor,
        retain_f: cute.Tensor,
        read_f0: cute.Tensor,
        weight0: cute.Tensor,
        out0: cute.Tensor,
        q0_scale: cute.Tensor,
        q0_data: cute.Tensor,
        q0_sf: cute.Tensor,
        read_f1: cute.Tensor,
        weight1: cute.Tensor,
        out1: cute.Tensor,
        q1_scale: cute.Tensor,
        q1_data: cute.Tensor,
        q1_sf: cute.Tensor,
        tp_rank: Int32,
        factor: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        m = streams.shape[0]
        self.kernel(
            streams,
            u_ptr,
            add_ptr,
            uc_base,
            mc_base,
            ring_state,
            buf_bytes,
            write_f,
            retain_f,
            read_f0,
            weight0,
            out0,
            q0_scale,
            q0_data,
            q0_sf,
            read_f1,
            weight1,
            out1,
            q1_scale,
            q1_data,
            q1_sf,
            m,
            tp_rank,
            factor,
            eps,
        ).launch(
            grid=(m * self.split, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.split, 1, 1) if cutlass.const_expr(self.split > 1) else None,
            stream=stream,
            use_pdl=ENABLE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        streams: cute.Tensor,
        u_ptr: Int64,
        add_ptr: Int64,
        uc_base: Int64,
        mc_base: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        write_f: cute.Tensor,
        retain_f: cute.Tensor,
        read_f0: cute.Tensor,
        weight0: cute.Tensor,
        out0: cute.Tensor,
        q0_scale: cute.Tensor,
        q0_data: cute.Tensor,
        q0_sf: cute.Tensor,
        read_f1: cute.Tensor,
        weight1: cute.Tensor,
        out1: cute.Tensor,
        q1_scale: cute.Tensor,
        q1_data: cute.Tensor,
        q1_sf: cute.Tensor,
        m: Int32,
        tp_rank: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        row = cta // self.split
        crank = cta % self.split

        smem = cutlass.memory.SmemAllocator()
        width = self.slots * VECTOR
        mixed0 = smem.allocate_tensor(BFloat16, cute.make_layout((width,)), byte_alignment=16)
        partial0 = smem.allocate_tensor(
            Float32, cute.make_layout((self.lanes,)), byte_alignment=16
        )
        gather0 = smem.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)
        mixed1 = (
            smem.allocate_tensor(BFloat16, cute.make_layout((width,)), byte_alignment=16)
            if cutlass.const_expr(self.num_reads == 2)
            else mixed0
        )
        partial1 = (
            smem.allocate_tensor(Float32, cute.make_layout((self.lanes,)), byte_alignment=16)
            if cutlass.const_expr(self.num_reads == 2)
            else partial0
        )
        gather1 = (
            smem.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)
            if cutlass.const_expr(self.num_reads == 2)
            else gather0
        )
        meta = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=16)
        scale_s = smem.allocate_tensor(Float32, cute.make_layout((2,)), byte_alignment=16)

        f0 = [Float32(read_f0[k]) for k in range(3)]
        f1 = [Float32(read_f1[k]) for k in range(3)] if cutlass.const_expr(self.num_reads == 2) else f0
        gains = [Float32(write_f[k]) for k in range(3)]
        keeps = [Float32(retain_f[k]) for k in range(3)]

        w0_vecs = cute.zipped_divide(weight0, (VECTOR,))
        w0_frags = []
        for it in cutlass.range_constexpr(self.iters):
            jw = self._vector(tid + it * self.threads, crank)
            wf = cute.make_rmem_tensor((VECTOR,), BFloat16)
            if jw < self.vectors:
                cute.autovec_copy(w0_vecs[(None, jw)], wf)
            w0_frags.append(wf)
        w1_vecs = cute.zipped_divide(weight1, (VECTOR,))
        w1_frags = []
        if cutlass.const_expr(self.num_reads == 2):
            for it in cutlass.range_constexpr(self.iters):
                jw = self._vector(tid + it * self.threads, crank)
                wf = cute.make_rmem_tensor((VECTOR,), BFloat16)
                if jw < self.vectors:
                    cute.autovec_copy(w1_vecs[(None, jw)], wf)
                w1_frags.append(wf)

        qc0 = (
            act_quant.QuantConstants(self.q0, q0_scale)
            if cutlass.const_expr(self.q0 != act_quant.NONE)
            else None
        )
        qc1 = (
            act_quant.QuantConstants(self.q1, q1_scale)
            if cutlass.const_expr(self.num_reads == 2 and self.q1 != act_quant.NONE)
            else None
        )

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()
        if tid == 0:
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(NUM_SLOTS - 1)
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]

        slot_off = Int64(slot) * Int64(buf_bytes)
        mc_slot = mc_base + slot_off + Int64(row * self.world + tp_rank) * Int64(self.row_bytes)
        uc_row = uc_base + slot_off + Int64(row * self.world) * Int64(self.row_bytes)
        u_row = u_ptr + Int64(row) * Int64(self.row_bytes)
        add_row = add_ptr + Int64(row) * Int64(self.row_bytes)

        # Step 1: 1-way 16 B multimem.st push of own rank's BF16x8 chunks.
        own_u = []
        for it8 in cutlass.range_constexpr(self.iters8):
            j8 = self._vec8(tid + it8 * self.threads, crank)
            u0 = Int32(0)
            u1 = Int32(0)
            u2 = Int32(0)
            u3 = Int32(0)
            if j8 < self.vec8_total:
                off = Int64(j8) * 16
                w = _ld_v4(u_row + off)
                u0 = _sanitize_bf16x2(w[0])
                u1 = _sanitize_bf16x2(w[1])
                u2 = _sanitize_bf16x2(w[2])
                u3 = _sanitize_bf16x2(w[3])
                _multimem_st_v4(mc_slot + off, u0, u1, u2, u3)
            own_u.append((u0, u1, u2, u3))

        # Step 2: Overlapped with NVLink flight: load all 3 FP32 streams (+ optional addend).
        s_vecs = cute.zipped_divide(streams[row, None], (VECTOR,))
        m0_vecs = cute.zipped_divide(mixed0, (VECTOR,))
        m1_vecs = cute.zipped_divide(mixed1, (VECTOR,))
        s_held = []
        add_held = []
        for it8 in cutlass.range_constexpr(self.iters8):
            j8 = self._vec8(tid + it8 * self.threads, crank)
            frags0 = [cute.make_rmem_tensor((VECTOR,), Float32) for _ in range(3)]
            frags1 = [cute.make_rmem_tensor((VECTOR,), Float32) for _ in range(3)]
            a0 = Int32(0)
            a1 = Int32(0)
            a2 = Int32(0)
            a3 = Int32(0)
            if j8 < self.vec8_total:
                j0 = j8 * 2
                j1 = j0 + 1
                for k in cutlass.range_constexpr(3):
                    cute.autovec_copy(s_vecs[(None, k * self.vectors + j0)], frags0[k])
                    cute.autovec_copy(s_vecs[(None, k * self.vectors + j1)], frags1[k])
                if cutlass.const_expr(self.has_add):
                    aw = _ld_v4(add_row + Int64(j8) * 16)
                    a0, a1, a2, a3 = aw[0], aw[1], aw[2], aw[3]
            s_held.append((frags0, frags1))
            if cutlass.const_expr(self.has_add):
                add_held.append((a0, a1, a2, a3))

        # Step 3: Poll peer slots + inline self-clean + rank-order FP32 sum + stream update + blends.
        for it8 in cutlass.range_constexpr(self.iters8):
            slot8 = tid + it8 * self.threads
            j8 = self._vec8(slot8, crank)
            if j8 < self.vec8_total:
                off = Int64(j8) * 16
                words = cute.make_rmem_tensor((self.world * 4,), Int32)
                arrived = cute.make_rmem_tensor((self.world,), Int32)
                for r in cutlass.range_constexpr(self.world):
                    if r == tp_rank:
                        words[r * 4 + 0] = own_u[it8][0]
                        words[r * 4 + 1] = own_u[it8][1]
                        words[r * 4 + 2] = own_u[it8][2]
                        words[r * 4 + 3] = own_u[it8][3]
                        arrived[r] = Int32(1)
                    else:
                        arrived[r] = Int32(0)
                done = Int32(0)
                while done == 0:
                    done = Int32(1)
                    for r in cutlass.range_constexpr(self.world):
                        if arrived[r] == 0:
                            paddr = uc_row + Int64(r * self.row_bytes) + off
                            pw = _ld_volatile_v4(paddr)
                            if _clean4_bf16(pw[0], pw[1], pw[2], pw[3]) != 0:
                                words[r * 4 + 0] = pw[0]
                                words[r * 4 + 1] = pw[1]
                                words[r * 4 + 2] = pw[2]
                                words[r * 4 + 3] = pw[3]
                                _st_volatile_v4_neg0_bf16(paddr)
                                arrived[r] = Int32(1)
                            else:
                                done = Int32(0)
                acc = [Float32(0.0) for _ in range(8)]
                for r in cutlass.range_constexpr(self.world):
                    acc[0], acc[1] = _acc_bf16x2(words[r * 4 + 0], acc[0], acc[1])
                    acc[2], acc[3] = _acc_bf16x2(words[r * 4 + 1], acc[2], acc[3])
                    acc[4], acc[5] = _acc_bf16x2(words[r * 4 + 2], acc[4], acc[5])
                    acc[6], acc[7] = _acc_bf16x2(words[r * 4 + 3], acc[6], acc[7])
                u_val = [_round_f32_bf16_f32(acc[e]) for e in range(8)]
                if cutlass.const_expr(self.has_add):
                    aw = add_held[it8]
                    for wi in cutlass.range_constexpr(4):
                        al, ah = _unpack_bf16x2(aw[wi])
                        u_val[wi * 2] = _round_f32_bf16_f32(add_rn(al, u_val[wi * 2]))
                        u_val[wi * 2 + 1] = _round_f32_bf16_f32(add_rn(ah, u_val[wi * 2 + 1]))
                u_pair = (
                    (u_val[0], u_val[1], u_val[2], u_val[3]),
                    (u_val[4], u_val[5], u_val[6], u_val[7]),
                )
                frags_pair = s_held[it8]
                j0 = j8 * 2
                s0 = slot8 * 2
                for half in cutlass.range_constexpr(2):
                    uh = u_pair[half]
                    xs = frags_pair[half]
                    jh = j0 + half
                    sh = s0 + half
                    for k in cutlass.range_constexpr(3):
                        for e in cutlass.range_constexpr(4):
                            xs[k][e] = fma_rn(uh[e], gains[k], mul_rn(xs[k][e], keeps[k]))
                        if cutlass.const_expr(self.store):
                            cute.autovec_copy(xs[k], s_vecs[(None, k * self.vectors + jh)])
                    mix0_f = cute.make_rmem_tensor((VECTOR,), Float32)
                    for e in cutlass.range_constexpr(4):
                        a = fma_rn(f0[0], xs[0][e], Float32(0.0))
                        a = fma_rn(f0[1], xs[1][e], a)
                        mix0_f[e] = fma_rn(f0[2], xs[2][e], a)
                    mix0_bf = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    mix0_bf.store(mix0_f.load().to(BFloat16))
                    cute.autovec_copy(mix0_bf, m0_vecs[(None, sh)])
                    if cutlass.const_expr(self.num_reads == 2):
                        mix1_f = cute.make_rmem_tensor((VECTOR,), Float32)
                        for e in cutlass.range_constexpr(4):
                            a = fma_rn(f1[0], xs[0][e], Float32(0.0))
                            a = fma_rn(f1[1], xs[1][e], a)
                            mix1_f[e] = fma_rn(f1[2], xs[2][e], a)
                        mix1_bf = cute.make_rmem_tensor((VECTOR,), BFloat16)
                        mix1_bf.store(mix1_f.load().to(BFloat16))
                        cute.autovec_copy(mix1_bf, m1_vecs[(None, sh)])
        cute.arch.sync_threads()

        # Step 4: ATen-exact RMSNorm reduction (ONE shared cluster barrier for 1 or 2 reads).
        acc0 = cute.make_rmem_tensor((VECTOR,), Float32)
        acc0.fill(0.0)
        acc1 = cute.make_rmem_tensor((VECTOR,), Float32)
        acc1.fill(0.0)
        if cutlass.const_expr(self.lanes == self.threads) or tid < self.lanes:
            for step in cutlass.range_constexpr(self.sum_iters):
                ms = tid + step * self.lanes
                if self._vector(ms, crank) < self.vectors:
                    raw0 = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    cute.autovec_copy(m0_vecs[(None, ms)], raw0)
                    vf0 = cute.make_rmem_tensor((VECTOR,), Float32)
                    vf0.store(raw0.load().to(Float32))
                    accumulate_squares(acc0, vf0)
                    if cutlass.const_expr(self.num_reads == 2):
                        raw1 = cute.make_rmem_tensor((VECTOR,), BFloat16)
                        cute.autovec_copy(m1_vecs[(None, ms)], raw1)
                        vf1 = cute.make_rmem_tensor((VECTOR,), Float32)
                        vf1.store(raw1.load().to(Float32))
                        accumulate_squares(acc1, vf1)
            partial0[tid] = combine_lanes(acc0)
            if cutlass.const_expr(self.num_reads == 2):
                partial1[tid] = combine_lanes(acc1)
        for level in cutlass.range_constexpr((self.lanes // self.run).bit_length() - 1):
            offset = (self.lanes // 2) >> level
            cute.arch.sync_threads()
            if tid < offset:
                partial0[tid] = add_rn(partial0[tid], partial0[tid + offset])
                if cutlass.const_expr(self.num_reads == 2):
                    partial1[tid] = add_rn(partial1[tid], partial1[tid + offset])
        cute.arch.sync_threads()
        if cutlass.const_expr(self.split > 1):
            if tid < 32:
                peer = tid // self.run
                own = tid % self.run
                slot_g0 = gather0.iterator + (crank * self.run + own)
                store_cluster_f32(cluster_address(slot_g0, peer), partial0[own])
                if cutlass.const_expr(self.num_reads == 2):
                    slot_g1 = gather1.iterator + (crank * self.run + own)
                    store_cluster_f32(cluster_address(slot_g1, peer), partial1[own])
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            last0 = gather0
            last1 = gather1
        else:
            last0 = partial0
            last1 = partial1
        if tid < 32:
            rsum0 = last0[tid]
            for hop in cutlass.range_constexpr(5):
                rsum0 = add_rn(rsum0, cute.arch.shuffle_sync_down(rsum0, offset=16 >> hop))
            if tid == 0:
                scale_s[0] = rsqrt_approx(add_rn(mul_rn(rsum0, factor), eps))
            if cutlass.const_expr(self.num_reads == 2):
                rsum1 = last1[tid]
                for hop in cutlass.range_constexpr(5):
                    rsum1 = add_rn(rsum1, cute.arch.shuffle_sync_down(rsum1, offset=16 >> hop))
                if tid == 0:
                    scale_s[1] = rsqrt_approx(add_rn(mul_rn(rsum1, factor), eps))
        cute.arch.sync_threads()
        if tid == 0:
            _advance_ring_step(ring_state, m * self.split, gstep, launch_pdl=ENABLE_PDL)

        # Step 5: Store normalized BF16 + inline FP8/NVFP4 quant for read 0 (and read 1).
        inv0 = scale_s[0]
        o0_vecs = cute.zipped_divide(out0[row, None], (VECTOR,))
        for it in cutlass.range_constexpr(self.iters):
            mo = tid + it * self.threads
            jo = self._vector(mo, crank)
            res = cute.make_rmem_tensor((VECTOR,), BFloat16)
            res.fill(0.0)
            if jo < self.vectors:
                raw = cute.make_rmem_tensor((VECTOR,), BFloat16)
                cute.autovec_copy(m0_vecs[(None, mo)], raw)
                normalize_into(res, raw.load().to(Float32), inv0, w0_vecs, jo, w0_frags[it])
                cute.autovec_copy(res, o0_vecs[(None, jo)])
            if cutlass.const_expr(self.q0 != act_quant.NONE):
                qf = cute.make_rmem_tensor((VECTOR,), Float32)
                qf.store(res.load().to(Float32))
                code, byte = act_quant.quantize_vector(qc0, qf)
                if jo < self.vectors:
                    act_quant.store_codes(self.q0, q0_data, row, jo, code)
                    if cutlass.const_expr(self.q0 == act_quant.NVFP4):
                        if jo % 4 == 0:
                            act_quant.store_scale(q0_sf, row, jo, self.padded_cols, byte)
        if cutlass.const_expr(self.num_reads == 2):
            inv1 = scale_s[1]
            o1_vecs = cute.zipped_divide(out1[row, None], (VECTOR,))
            for it in cutlass.range_constexpr(self.iters):
                mo = tid + it * self.threads
                jo = self._vector(mo, crank)
                res = cute.make_rmem_tensor((VECTOR,), BFloat16)
                res.fill(0.0)
                if jo < self.vectors:
                    raw = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    cute.autovec_copy(m1_vecs[(None, mo)], raw)
                    normalize_into(res, raw.load().to(Float32), inv1, w1_vecs, jo, w1_frags[it])
                    cute.autovec_copy(res, o1_vecs[(None, jo)])
                if cutlass.const_expr(self.q1 != act_quant.NONE):
                    qf = cute.make_rmem_tensor((VECTOR,), Float32)
                    qf.store(res.load().to(Float32))
                    code, byte = act_quant.quantize_vector(qc1, qf)
                    if jo < self.vectors:
                        act_quant.store_codes(self.q1, q1_data, row, jo, code)
                        if cutlass.const_expr(self.q1 == act_quant.NVFP4):
                            if jo % 4 == 0:
                                act_quant.store_scale(q1_sf, row, jo, self.padded_cols, byte)

        if cutlass.const_expr(self.q0 == act_quant.NVFP4 or self.q1 == act_quant.NVFP4):
            global_tid = cta * self.threads + tid
            total_threads = m * (self.split * self.threads)
            if cutlass.const_expr(self.q0 == act_quant.NVFP4):
                act_quant.zero_scale_pad(q0_sf, m, self.padded_cols, global_tid, total_threads)
            if cutlass.const_expr(self.num_reads == 2 and self.q1 == act_quant.NVFP4):
                act_quant.zero_scale_pad(q1_sf, m, self.padded_cols, global_tid, total_threads)


RubinSelfCleanWideResidualKernel.kernel.set_name_prefix(
    RubinSelfCleanWideResidualKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile_sc_wr(
    hidden: int,
    world: int,
    block: int,
    split: int,
    num_reads: int,
    has_add: bool,
    store: bool,
    q0: int,
    q1: int,
):
    rows = cute.sym_int()
    q0_code = Int32 if q0 == act_quant.FP8 else Int16
    q1_code = Int32 if q1 == act_quant.FP8 else Int16
    kern = RubinSelfCleanWideResidualKernel(
        hidden, world, block, split, num_reads, has_add, store, q0, q1
    )
    return cute.compile(
        kern,
        cute.runtime.make_fake_tensor(
            Float32,
            (rows, 3 * hidden),
            stride=(cute.sym_int64(divisibility=VECTOR), 1),
            assumed_align=16,
        ),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        cute.runtime.make_fake_compact_tensor(Float32, (3,), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Float32, (3,), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Float32, (3,), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(BFloat16, (hidden,), assumed_align=8),
        cute.runtime.make_fake_tensor(
            BFloat16,
            (rows, hidden),
            stride=(cute.sym_int64(divisibility=VECTOR), 1),
            assumed_align=8,
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q0_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Float32, (3,), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(BFloat16, (hidden,), assumed_align=8),
        cute.runtime.make_fake_tensor(
            BFloat16,
            (rows, hidden),
            stride=(cute.sym_int64(divisibility=VECTOR), 1),
            assumed_align=8,
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q1_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def rubin_nvls_ar_wide_residual(
    u_local: torch.Tensor,
    streams: torch.Tensor,
    write_f: torch.Tensor,
    retain_f: torch.Tensor,
    reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    eps: float,
    ring: RubinNvlsRing,
    *,
    add_replicated: torch.Tensor | None = None,
    store_streams: bool = True,
    plans: tuple[Any, Any] = (None, None),
) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
    """Self-clean 1-way NVLS BF16 AR (+ replicated add) + S=3 WideResidual + 1-2 RMSNorm."""
    if (
        not streams.is_cuda
        or streams.ndim != 3
        or streams.shape[1] != 3
        or streams.dtype != torch.float32
        or u_local.dtype != torch.bfloat16
        or (add_replicated is not None and add_replicated.dtype != torch.bfloat16)
        or len(reads) not in (1, 2)
        or any(w.dtype != torch.bfloat16 for _, w in reads)
    ):
        return None
    rows, _, hidden = streams.shape
    if rows <= 0 or rows > MAX_NVLS_ROWS or hidden % 64 != 0:
        return None
    if not ring.fits(rows * (hidden // 2)):
        return None
    if not streams.is_contiguous():
        if streams.stride(1) == 0 and streams.stride(2) == 1:
            streams = streams.contiguous()
        else:
            return None

    uc = u_local.contiguous()
    has_add = add_replicated is not None
    addc = add_replicated.contiguous() if has_add else uc
    r0_f, w0 = reads[0]
    out0 = torch.empty((rows, hidden), dtype=w0.dtype, device=streams.device)
    q0_kind, q0_buf, q0_s, q0_d, q0_sf = _prep_quant_args(plans[0], rows, hidden, out0)
    if len(reads) == 2:
        r1_f, w1 = reads[1]
        out1 = torch.empty((rows, hidden), dtype=w1.dtype, device=streams.device)
        q1_kind, q1_buf, q1_s, q1_d, q1_sf = _prep_quant_args(plans[1], rows, hidden, out1)
    else:
        r1_f, w1, out1 = r0_f, w0, out0
        q1_kind, q1_buf, q1_s, q1_d, q1_sf = (
            act_quant.NONE,
            None,
            q0_s,
            out0.view(torch.int16),
            out0.view(torch.int8).reshape(-1),
        )

    block = _nvls_row_block(hidden)
    split = wr_nvls_split(rows)
    fn = _compile_sc_wr(
        hidden,
        ring.world,
        block,
        split,
        len(reads),
        has_add,
        store_streams,
        q0_kind,
        q1_kind,
    )
    fn(
        streams.view(rows, 3 * hidden),
        int(uc.data_ptr()),
        int(addc.data_ptr()),
        ring.uc_base,
        ring.mc_base,
        ring.ring_state_ptr,
        ring.buf_bytes,
        write_f,
        retain_f,
        r0_f,
        w0,
        out0,
        q0_s,
        q0_d,
        q0_sf,
        r1_f,
        w1,
        out1,
        q1_s,
        q1_d,
        q1_sf,
        ring.rank,
        mean_factor(rows, hidden),
        float(eps),
    )
    if q0_buf is not None:
        act_quant.attach(out0, q0_buf)
    if q1_buf is not None:
        act_quant.attach(out1, q1_buf)
    return streams, ([out0, out1] if len(reads) == 2 else [out0])


# ---------------------------------------------------------------------------
# 3. Ring B (MTP): Self-Clean 1-Way NVLS BF16x8 AR + Residual Add + RMSNorm
# ---------------------------------------------------------------------------


class RubinSelfCleanArAddRmsNormKernel:
    """1-kernel self-cleaning 1-way NVLS BF16x8 AR (+ replicated add) + x add + RMSNorm (+ inline quant)."""

    def __init__(
        self,
        hidden: int,
        world: int,
        block: int,
        max_ctas: int,
        has_add: bool,
        keep_sum: bool,
        quant: int = act_quant.NONE,
    ):
        assert hidden % 64 == 0 and block % 32 == 0
        self.hidden = hidden
        self.world = world
        self.block = block
        self.max_ctas = max_ctas
        self.has_add = has_add
        self.keep_sum = keep_sum
        self.quant = quant
        self.padded_cols = act_quant.padded_scale_cols(hidden)
        self.vectors = hidden // VECTOR
        self.iters = -(-self.vectors // block)
        self.vec8_total = hidden // 8
        self.iters8 = -(-self.vec8_total // block)
        self.row_bytes = hidden * 2

    @cute.jit
    def __call__(
        self,
        u_ptr: Int64,
        add_ptr: Int64,
        x_ptr: Int64,
        uc_base: Int64,
        mc_base: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        weight: cute.Tensor,
        sum_out: cute.Tensor,
        norm_out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        m: Int32,
        tp_rank: Int32,
        factor: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        grid_x = m if m < self.max_ctas else Int32(self.max_ctas)
        self.kernel(
            u_ptr,
            add_ptr,
            x_ptr,
            uc_base,
            mc_base,
            ring_state,
            buf_bytes,
            weight,
            sum_out,
            norm_out,
            q_scale,
            q_data,
            q_sf,
            m,
            tp_rank,
            grid_x,
            factor,
            eps,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.block, 1, 1),
            stream=stream,
            use_pdl=ENABLE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        u_ptr: Int64,
        add_ptr: Int64,
        x_ptr: Int64,
        uc_base: Int64,
        mc_base: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        weight: cute.Tensor,
        sum_out: cute.Tensor,
        norm_out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        m: Int32,
        tp_rank: Int32,
        grid_x: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        smem = cutlass.memory.SmemAllocator()
        mixed = smem.allocate_tensor(
            BFloat16, cute.make_layout((self.hidden,)), byte_alignment=16
        )
        partial = smem.allocate_tensor(Float32, cute.make_layout((self.block,)), byte_alignment=16)
        meta = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=16)
        scale_s = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=16)

        w_vecs = cute.zipped_divide(weight, (VECTOR,))
        w_frags = []
        for it in cutlass.range_constexpr(self.iters):
            j = tid + it * self.block
            wf = cute.make_rmem_tensor((VECTOR,), BFloat16)
            if j < self.vectors:
                cute.autovec_copy(w_vecs[(None, j)], wf)
            w_frags.append(wf)
        qc = (
            act_quant.QuantConstants(self.quant, q_scale)
            if cutlass.const_expr(self.quant != act_quant.NONE)
            else None
        )

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()
        if tid == 0:
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(NUM_SLOTS - 1)
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]

        slot_off = Int64(slot) * Int64(buf_bytes)
        mc_cur = mc_base + slot_off
        uc_cur = uc_base + slot_off

        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            u_row = u_ptr + Int64(row) * Int64(self.row_bytes)
            mc_slot = mc_cur + Int64(row * self.world + tp_rank) * Int64(self.row_bytes)
            for it8 in cutlass.range_constexpr(self.iters8):
                j8 = tid + it8 * self.block
                if j8 < self.vec8_total:
                    off = Int64(j8) * 16
                    w = _ld_v4(u_row + off)
                    _multimem_st_v4(
                        mc_slot + off,
                        _sanitize_bf16x2(w[0]),
                        _sanitize_bf16x2(w[1]),
                        _sanitize_bf16x2(w[2]),
                        _sanitize_bf16x2(w[3]),
                    )

        m_vecs = cute.zipped_divide(mixed, (VECTOR,))
        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            u_row = u_ptr + Int64(row) * Int64(self.row_bytes)
            add_row = add_ptr + Int64(row) * Int64(self.row_bytes)
            x_row = x_ptr + Int64(row) * Int64(self.row_bytes)
            uc_row = uc_cur + Int64(row * self.world) * Int64(self.row_bytes)
            s_vecs = cute.zipped_divide(sum_out[row, None], (VECTOR,))
            for it8 in cutlass.range_constexpr(self.iters8):
                j8 = tid + it8 * self.block
                if j8 < self.vec8_total:
                    off = Int64(j8) * 16
                    xw = _ld_v4(x_row + off)
                    aw = _ld_v4(add_row + off) if cutlass.const_expr(self.has_add) else xw
                    own_raw = _ld_v4(u_row + off)
                    words = cute.make_rmem_tensor((self.world * 4,), Int32)
                    arrived = cute.make_rmem_tensor((self.world,), Int32)
                    for r in cutlass.range_constexpr(self.world):
                        if r == tp_rank:
                            words[r * 4 + 0] = _sanitize_bf16x2(own_raw[0])
                            words[r * 4 + 1] = _sanitize_bf16x2(own_raw[1])
                            words[r * 4 + 2] = _sanitize_bf16x2(own_raw[2])
                            words[r * 4 + 3] = _sanitize_bf16x2(own_raw[3])
                            arrived[r] = Int32(1)
                        else:
                            arrived[r] = Int32(0)
                    done = Int32(0)
                    while done == 0:
                        done = Int32(1)
                        for r in cutlass.range_constexpr(self.world):
                            if arrived[r] == 0:
                                paddr = uc_row + Int64(r * self.row_bytes) + off
                                pw = _ld_volatile_v4(paddr)
                                if _clean4_bf16(pw[0], pw[1], pw[2], pw[3]) != 0:
                                    words[r * 4 + 0] = pw[0]
                                    words[r * 4 + 1] = pw[1]
                                    words[r * 4 + 2] = pw[2]
                                    words[r * 4 + 3] = pw[3]
                                    _st_volatile_v4_neg0_bf16(paddr)
                                    arrived[r] = Int32(1)
                                else:
                                    done = Int32(0)
                    acc = [Float32(0.0) for _ in range(8)]
                    for r in cutlass.range_constexpr(self.world):
                        acc[0], acc[1] = _acc_bf16x2(words[r * 4 + 0], acc[0], acc[1])
                        acc[2], acc[3] = _acc_bf16x2(words[r * 4 + 1], acc[2], acc[3])
                        acc[4], acc[5] = _acc_bf16x2(words[r * 4 + 2], acc[4], acc[5])
                        acc[6], acc[7] = _acc_bf16x2(words[r * 4 + 3], acc[6], acc[7])
                    tot = [Float32(0.0) for _ in range(8)]
                    for wi in cutlass.range_constexpr(4):
                        xl, xh = _unpack_bf16x2(xw[wi])
                        ul = _round_f32_bf16_f32(acc[wi * 2])
                        uh = _round_f32_bf16_f32(acc[wi * 2 + 1])
                        if cutlass.const_expr(self.has_add):
                            al, ah = _unpack_bf16x2(aw[wi])
                            ul = _round_f32_bf16_f32(add_rn(al, ul))
                            uh = _round_f32_bf16_f32(add_rn(ah, uh))
                        tot[wi * 2] = _round_f32_bf16_f32(add_rn(xl, ul))
                        tot[wi * 2 + 1] = _round_f32_bf16_f32(add_rn(xh, uh))
                    for half in cutlass.range_constexpr(2):
                        vf = cute.make_rmem_tensor((VECTOR,), Float32)
                        for e in cutlass.range_constexpr(4):
                            vf[e] = tot[half * 4 + e]
                        vbf = cute.make_rmem_tensor((VECTOR,), BFloat16)
                        vbf.store(vf.load().to(BFloat16))
                        jh = j8 * 2 + half
                        cute.autovec_copy(vbf, m_vecs[(None, jh)])
                        if cutlass.const_expr(self.keep_sum):
                            cute.autovec_copy(vbf, s_vecs[(None, jh)])
            cute.arch.sync_threads()

            acc_sq = cute.make_rmem_tensor((VECTOR,), Float32)
            acc_sq.fill(0.0)
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                if j < self.vectors:
                    raw = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    cute.autovec_copy(m_vecs[(None, j)], raw)
                    vf = cute.make_rmem_tensor((VECTOR,), Float32)
                    vf.store(raw.load().to(Float32))
                    accumulate_squares(acc_sq, vf)
            row_sum = aten_block_sum(combine_lanes(acc_sq), partial, tid, self.block, self.block)
            if tid == 0:
                scale_s[0] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
            cute.arch.sync_threads()
            if row + grid_x >= m:
                if tid == 0:
                    _advance_ring_step(ring_state, grid_x, gstep, launch_pdl=ENABLE_PDL)
            inv = scale_s[0]

            o_vecs = cute.zipped_divide(norm_out[row, None], (VECTOR,))
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                res = cute.make_rmem_tensor((VECTOR,), BFloat16)
                res.fill(0.0)
                if j < self.vectors:
                    raw = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    cute.autovec_copy(m_vecs[(None, j)], raw)
                    normalize_into(res, raw.load().to(Float32), inv, w_vecs, j, w_frags[it])
                    cute.autovec_copy(res, o_vecs[(None, j)])
                if cutlass.const_expr(self.quant != act_quant.NONE):
                    qf = cute.make_rmem_tensor((VECTOR,), Float32)
                    qf.store(res.load().to(Float32))
                    code, byte = act_quant.quantize_vector(qc, qf)
                    if j < self.vectors:
                        act_quant.store_codes(self.quant, q_data, row, j, code)
                        if cutlass.const_expr(self.quant == act_quant.NVFP4):
                            if j % 4 == 0:
                                act_quant.store_scale(q_sf, row, j, self.padded_cols, byte)
            cute.arch.sync_threads()
        if cutlass.const_expr(self.quant == act_quant.NVFP4):
            act_quant.zero_scale_pad(
                q_sf, m, self.padded_cols, bidx * self.block + tid, grid_x * self.block
            )


RubinSelfCleanArAddRmsNormKernel.kernel.set_name_prefix(
    RubinSelfCleanArAddRmsNormKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile_sc_ar_add_rmsnorm(
    hidden: int,
    world: int,
    block: int,
    max_ctas: int,
    has_add: bool,
    keep_sum: bool,
    quant: int = act_quant.NONE,
):
    rows = cute.sym_int()
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinSelfCleanArAddRmsNormKernel(
        hidden, world, block, max_ctas, has_add, keep_sum, quant
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        cute.runtime.make_fake_compact_tensor(BFloat16, (hidden,), assumed_align=8),
        cute.runtime.make_fake_tensor(
            BFloat16,
            (rows, hidden),
            stride=(cute.sym_int64(divisibility=VECTOR), 1),
            assumed_align=8,
        ),
        cute.runtime.make_fake_tensor(
            BFloat16,
            (rows, hidden),
            stride=(cute.sym_int64(divisibility=VECTOR), 1),
            assumed_align=8,
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def rubin_nvls_ar_add_rms_norm(
    u_local: torch.Tensor,
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    ring: RubinNvlsRing,
    *,
    add_replicated: torch.Tensor | None = None,
    keep_sum: bool = True,
    plan: Any = None,
) -> tuple[torch.Tensor | None, torch.Tensor] | None:
    """Self-clean 1-way NVLS BF16 AR (+ replicated add) + residual add + RMSNorm (+ inline quant)."""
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
    if rows <= 0 or rows > MAX_NVLS_ROWS or hidden % 64 != 0:
        return None
    if not ring.fits(rows * (hidden // 2)):
        return None
    uc = u_local.contiguous()
    xc = x.contiguous()
    has_add = add_replicated is not None
    addc = add_replicated.contiguous() if has_add else uc
    sum_out = torch.empty_like(xc) if keep_sum else xc
    norm_out = torch.empty_like(xc)
    q_kind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(plan, rows, hidden, norm_out)
    block = _nvls_poll_block(hidden, 8)
    fn = _compile_sc_ar_add_rmsnorm(
        hidden, ring.world, block, _ring_a_cap(x.device.index), has_add, keep_sum, q_kind
    )
    fn(
        int(uc.data_ptr()),
        int(addc.data_ptr()),
        int(xc.data_ptr()),
        ring.uc_base,
        ring.mc_base,
        ring.ring_state_ptr,
        ring.buf_bytes,
        norm_weight,
        sum_out,
        norm_out,
        q_scale,
        q_data,
        q_sf,
        rows,
        ring.rank,
        mean_factor(rows, hidden),
        float(eps),
    )
    if qbuf is not None:
        act_quant.attach(norm_out, qbuf)
    return (sum_out if keep_sum else None), norm_out


def warmup_rubin_nvls_rings(
    main_ring: RubinNvlsRing | None,
    moe_ring: RubinNvlsRing | None,
    hidden: int,
    latent: int,
    eps: float,
    device: torch.device,
) -> None:
    """Pre-compile the exact Self-Clean NVLS specializations used by decode CUDA graphs."""
    if moe_ring is not None and latent % 64 == 0 and moe_ring.fits(latent):
        w_m = torch.zeros((1, latent), dtype=torch.float32, device=device)
        w_n = torch.ones((latent,), dtype=torch.bfloat16, device=device)
        w_sc = torch.ones((1,), dtype=torch.float32, device=device)
        rubin_nvls_ar_rmsnorm(w_m, w_n, eps, moe_ring, plan=None)
        for kind in (act_quant.FP8, act_quant.NVFP4):
            plan = act_quant.QuantPlan(kind=kind, scale=w_sc, consumers=(), min_rows=1)
            rubin_nvls_ar_rmsnorm(w_m, w_n, eps, moe_ring, plan=plan)
    if main_ring is not None and hidden % 64 == 0 and main_ring.fits(hidden // 2):
        # Compile splits (4, 2, 1) via representative row counts (1, 32, 64) for all active plans.
        w_f = torch.ones((3,), dtype=torch.float32, device=device)
        w_n = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
        w_sc = torch.ones((1,), dtype=torch.float32, device=device)
        p_fp8 = act_quant.QuantPlan(kind=act_quant.FP8, scale=w_sc, consumers=(), min_rows=1)
        p_fp4 = act_quant.QuantPlan(kind=act_quant.NVFP4, scale=w_sc, consumers=(), min_rows=1)
        for rows in (1, 32, 64):
            if rows > MAX_NVLS_ROWS or not main_ring.fits(rows * (hidden // 2)):
                continue
            w_u = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
            w_s = torch.zeros((rows, 3, hidden), dtype=torch.float32, device=device)
            # 1-read layers: GDP/MLP/mixer (has_add=False, store=True, q0 in NONE/NVFP4)
            # + final readout (has_add in False/True, store=False, q0=NONE)
            for add in (None, w_u):
                for p0 in (None, p_fp4):
                    rubin_nvls_ar_wide_residual(
                        w_u,
                        w_s,
                        w_f,
                        w_f,
                        ((w_f, w_n),),
                        eps,
                        main_ring,
                        add_replicated=add,
                        store_streams=True,
                        plans=(p0, None),
                    )
            for add in (None, w_u):
                rubin_nvls_ar_wide_residual(
                    w_u,
                    w_s,
                    w_f,
                    w_f,
                    ((w_f, w_n),),
                    eps,
                    main_ring,
                    add_replicated=add,
                    store_streams=False,
                    plans=(None, None),
                )
                # 2-read layers: (routed_in, x) -> (NONE/FP8, NONE/FP8/NVFP4)
                for p0 in (None, p_fp8):
                    for p1 in (None, p_fp8, p_fp4):
                        rubin_nvls_ar_wide_residual(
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
        w_u1 = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
        for add in (None, w_u1):
            for keep in (True, False):
                rubin_nvls_ar_add_rms_norm(
                    w_u1, w_u1, w_n, eps, main_ring, add_replicated=add, keep_sum=keep
                )
        for p_mtp in (p_fp8, p_fp4):
            rubin_nvls_ar_add_rms_norm(
                w_u1, w_u1, w_n, eps, main_ring, add_replicated=None, keep_sum=True, plan=p_mtp
            )
    torch.cuda.synchronize()
