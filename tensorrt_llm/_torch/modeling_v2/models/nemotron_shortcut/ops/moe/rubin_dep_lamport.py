# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rubin (SM107) 1-hop CuTe DSL self-clean DEP2/DEP4 Lamport collectives.

Replaces the Triton 3-slot clear-then-poll DEP Lamport kernels on SM107 with
4-slot self-cleaning CuTe DSL kernels that:
  1. Push 128-bit (`v4.b32`) vectors over unicast NVLink 6 P2P directly from
     registers / SMEM (1 CTA per row for m <= 128, matching receiver CTA order).
  2. Poll 128-bit (`ld.volatile.global.v4.b32`) vectors per thread with zero
     block-wide reduction in the spin loop and immediately self-clean each
     received vector back to its sentinel (`-0.0f` for FP32 RS; `0x7FC17FC1`
     for packed NVFP4 AG) right after loading — eliminating the previous-slot
     clearing pass and mid-kernel atomic barrier.
  3. Fuse deterministic rank-order FP32 ReduceScatter + BF16-rounded RMSNorm +
     inline FP8/NVFP4 quantization (with coalesced 32-bit `act_quant.zero_scale_pad`),
     and inline NVFP4 quantization + AllGather `(x_q, x_sf, ids, weights)`.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int8, Int16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

from .. import act_quant
from ..aten_reduce import VECTOR, mean_factor
from ..ptx_math import add_rn, mul_rn, rsqrt_approx
from ..rms_norm import accumulate_squares, aten_block_sum, combine_lanes, normalize_into
from .rubin_nvls_lamport import (
    _advance_ring_step,
    _clean4_f32,
    _gdc_launch,
    _gdc_wait,
    _i32_to_f32_bits,
    _ld_acquire_gpu_u32,
    _ld_v4,
    _ld_volatile_v4,
    _nvls_poll_block,
    _prep_quant_args,
    _round_f32_bf16_f32,
    _sanitize_f32,
    _st_volatile_v4_neg0_f32,
    _unpack_bf16x2,
)

NUM_SLOTS = 4
NEG0_F32 = 0x80000000
AG_SENTINEL = 0x7FC17FC1
MAX_RS_CTAS = int(os.environ.get("TLLM_SHORTCUT_RUBIN_DEP_RS_CTAS", "128"))
_SM107_RAGGED_RS_V2 = os.environ.get("TLLM_SHORTCUT_SM107_RAGGED_RS_V2", "1") != "0"
MAX_AG_CTAS = 128
ENABLE_PDL = get_env_enable_pdl()
USE_RUBIN_DEP_SC = os.environ.get("TLLM_SHORTCUT_RUBIN_DEP_SC", "0") == "1"
USE_RUBIN_DEP_SC_RS = os.environ.get("TLLM_SHORTCUT_RUBIN_DEP_SC_RS", "1") == "1"
USE_RUBIN_DEP_SC_AG = os.environ.get("TLLM_SHORTCUT_RUBIN_DEP_SC_AG", "0") == "1"


def _asm(result_types, args, text, constraints, loc, ip):
    return llvm.inline_asm(
        result_types,
        args,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _lv(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _iv(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _st_v4_volatile(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)] + [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v4_global(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)] + [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_u32_global(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip), _iv(val, loc, ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_u32_global(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc, ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_volatile_v4_sentinel(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)],
        "st.volatile.global.v4.b32 [$0], {0x7fc17fc1, 0x7fc17fc1, 0x7fc17fc1, 0x7fc17fc1};",
        "l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sanitize_u32_fp4(w, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc, ip)],
            "{\n.reg .pred p;\nsetp.eq.b32 p, $1, 0x7fc17fc1;\n"
            "selp.b32 $0, 0x7fc07fc0, $1, p;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sanitize_u32_f32(w, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc, ip)],
            "{\n.reg .pred p;\nsetp.eq.b32 p, $1, 0x7fc17fc1;\n"
            "selp.b32 $0, 0x7fc00000, $1, p;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clean4_sentinel(w0, w1, w2, w3, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .pred p;\n"
            "setp.ne.b32 p, $1, 0x7fc17fc1;\nsetp.ne.and.b32 p, $2, 0x7fc17fc1, p;\n"
            "setp.ne.and.b32 p, $3, 0x7fc17fc1, p;\nsetp.ne.and.b32 p, $4, 0x7fc17fc1, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_f32x2_bf16_sanitized(w_lo, w_hi, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w_lo, loc, ip), _iv(w_hi, loc, ip)],
            "{\n.reg .f32 f0, f1;\n.reg .b32 p;\n.reg .pred q;\n"
            "mov.b32 f0, $1;\nmov.b32 f1, $2;\n"
            "cvt.rn.bf16x2.f32 p, f1, f0;\n"
            "setp.eq.b32 q, p, 0x7fc17fc1;\n"
            "selp.b32 $0, 0x7fc07fc0, p, q;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_v2_volatile(addr, w0, w1, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip), _iv(w0, loc, ip), _iv(w1, loc, ip)],
        "st.volatile.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_volatile_v2_sentinel(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)],
        "st.volatile.global.v2.b32 [$0], {0x7fc17fc1, 0x7fc17fc1};",
        "l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_volatile_v2(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [_lv(addr, loc, ip)],
        "ld.volatile.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _clean2_sentinel(w0, w1, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w0, loc, ip), _iv(w1, loc, ip)],
            "{\n.reg .pred p;\n"
            "setp.ne.b32 p, $1, 0x7fc17fc1;\n"
            "setp.ne.and.b32 p, $2, 0x7fc17fc1, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _multimem_st_v4_b32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)] + [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dataclass(frozen=True)
class RubinDepScRing:
    """4-slot self-clean unicast/NVLS-multicast IPC ring for DEP2/DEP4 collectives."""

    rank: int
    world: int
    max_rows: int
    buf_bytes: int
    buffers: Any
    local_ptr: int
    peer_ptrs: tuple[int, int, int, int]
    ring_state: torch.Tensor
    ring_state_ptr: int
    sentinel: int
    mc_ptr: int = 0
    _keepalive: Any = None


@dataclass(frozen=True)
class RubinDepScRings:
    """Pair of 4-slot self-clean IPC rings (RS + optional AG) for Rubin DEP2/DEP4."""

    rs: RubinDepScRing | None
    ag: RubinDepScRing | None


def _ag_row_layout(width: int, topk: int) -> tuple[int, int, int, int, int, int]:
    """Return `(fp4_bytes, sf_bytes, sf_words, kw_bytes, n_vecs, row_ipc_bytes)`."""
    fp4_bytes = width // 2
    sf_bytes = width // 16
    sf_words = sf_bytes // 4
    kw_bytes = topk * 4
    fp4_vecs = fp4_bytes // 16
    sf_vecs = (sf_words + 3) // 4
    kw_vecs = (topk + 3) // 4
    n_vecs = fp4_vecs + sf_vecs + 2 * kw_vecs
    return fp4_bytes, sf_bytes, sf_words, kw_bytes, n_vecs, n_vecs * 16


# ---------------------------------------------------------------------------
# Kernel 1: 1-hop self-clean DEP ReduceScatter + BF16-rounded RMSNorm + quant
# ---------------------------------------------------------------------------


class RubinDepSelfCleanRsRmsNormKernel:
    """1-hop 4-slot self-clean P2P FP32 ReduceScatter + RMSNorm (+ FP8/NVFP4 quant)."""

    def __init__(
        self,
        width: int,
        world: int,
        block: int,
        max_ctas: int = MAX_RS_CTAS,
        quant: int = act_quant.NONE,
        early_pdl: bool = False,
        skip_bf16: bool = False,
    ):
        self.width = width
        self.world = world
        self.block = block
        self.max_ctas = max_ctas
        self.quant = quant
        self.early_pdl = early_pdl
        self.skip_bf16 = bool(skip_bf16 and quant != act_quant.NONE)
        self.vectors = width // VECTOR
        self.iters = (self.vectors + block - 1) // block
        self.row_bytes = width * 4
        self.padded_cols = act_quant.padded_scale_cols(width)

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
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
        stream,
    ):
        grid_x = m if m < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            src_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            weight,
            out,
            q_scale,
            q_data,
            q_sf,
            m,
            rank,
            factor,
            eps,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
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
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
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
            if cutlass.const_expr(ENABLE_PDL and self.early_pdl):
                if bidx == 0:
                    _gdc_launch()
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]

        peers = (p0, p1, p2, p3)
        slot_off = Int64(slot) * Int64(buf_bytes)
        share_bytes = Int64(m) * Int64(self.row_bytes)
        own_slot_off = Int64(rank) * share_bytes

        # Phase 1: push each peer q's slice src[q * m : (q + 1) * m] in row-strided 128-bit stores.
        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            row_off = Int64(row) * Int64(self.row_bytes)
            for q in cutlass.range_constexpr(self.world):
                if q != rank:
                    src_row = src_ptr + Int64(q) * share_bytes + row_off
                    dst_row = peers[q] + slot_off + own_slot_off + row_off
                    for it in cutlass.range_constexpr(self.iters):
                        j = tid + it * self.block
                        if j < self.vectors:
                            off = Int64(j) * 16
                            w = _ld_v4(src_row + off)
                            _st_v4_volatile(
                                dst_row + off,
                                _sanitize_f32(w[0]),
                                _sanitize_f32(w[1]),
                                _sanitize_f32(w[2]),
                                _sanitize_f32(w[3]),
                            )

        # Phase 2: self-clean 128-bit poll + deterministic rank-order FP32 sum + RMSNorm (+ quant).
        local_slot = local_ptr + slot_off
        own_src_base = src_ptr + own_slot_off
        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            row_off = Int64(row) * Int64(self.row_bytes)
            own_row = own_src_base + row_off
            acc_sq = cute.make_rmem_tensor((VECTOR,), Float32)
            acc_sq.fill(0.0)
            kept = []
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                vals = cute.make_rmem_tensor((VECTOR,), Float32)
                vals.fill(0.0)
                if j < self.vectors:
                    off = Int64(j) * 16
                    own_w = _ld_v4(own_row + off)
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
                                paddr = local_slot + Int64(r) * share_bytes + row_off + off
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

            row_sum = aten_block_sum(combine_lanes(acc_sq), partial, tid, self.block, self.block)
            if tid == 0:
                scale_s[0] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
            cute.arch.sync_threads()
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
            cute.arch.sync_threads()

        if cutlass.const_expr(self.quant == act_quant.NVFP4):
            act_quant.zero_scale_pad(
                q_sf, m, self.padded_cols, bidx * self.block + tid, grid_x * self.block
            )
            cute.arch.sync_threads()
        if tid == 0:
            _advance_ring_step(
                ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL and not self.early_pdl)
            )


RubinDepSelfCleanRsRmsNormKernel.kernel.set_name_prefix(
    RubinDepSelfCleanRsRmsNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_sc_rs_rmsnorm(
    width: int,
    world: int,
    block: int,
    max_ctas: int,
    quant: int,
    early_pdl: bool,
    skip_bf16: bool = False,
):
    rows, w = cute.sym_int(), cute.sym_int(divisibility=VECTOR)
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinDepSelfCleanRsRmsNormKernel(
        width, world, block, max_ctas, quant, early_pdl, skip_bf16=skip_bf16
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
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


def _balanced_rs_max_ctas(rows: int) -> int:
    """Wave-balanced 212-SM CTA bucket for SC_RS (only 3 cached compilations: 128, 192, 212)."""
    if 212 < rows <= 256:
        return 128
    if rows <= 192 or 256 < rows <= 384:
        return 192
    return 212


def rubin_dep_reducescatter_rmsnorm(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    ring: RubinDepScRing,
    *,
    plan: Any = None,
    early_pdl: bool = False,
    max_ctas: int | None = None,
) -> torch.Tensor:
    """1-hop CuTe DSL self-clean DEP ReduceScatter + RMSNorm (+ inline FP8/NVFP4 quant)."""
    total_rows, width = mixed.shape
    rows = total_rows // ring.world
    xc = mixed.contiguous()
    out = torch.empty((rows, width), dtype=norm_weight.dtype, device=mixed.device)
    qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(plan, rows, width, out)
    skip_bf16 = qkind != act_quant.NONE and act_quant.can_skip_bf16(plan, rows)
    block = _nvls_poll_block(width, VECTOR)
    ctas_cap = _balanced_rs_max_ctas(rows) if max_ctas is None else int(max_ctas)
    fn = _compile_dep_sc_rs_rmsnorm(
        width, ring.world, block, ctas_cap, qkind, early_pdl, skip_bf16
    )
    p0, p1, p2, p3 = ring.peer_ptrs
    fn(
        int(xc.data_ptr()),
        ring.local_ptr,
        p0,
        p1,
        p2,
        p3,
        ring.ring_state_ptr,
        ring.buf_bytes,
        norm_weight,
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
# Kernel 2: 1-hop self-clean DEP inline NVFP4 quant + AllGather
# ---------------------------------------------------------------------------


class RubinDepSelfCleanAgNvfp4Kernel:
    """1-hop 4-slot self-clean P2P inline NVFP4 quantize + AllGather `(x_q, x_sf, ids, weights)`."""

    def __init__(
        self,
        width: int,
        topk: int,
        world: int,
        block: int,
        max_ctas: int = MAX_AG_CTAS,
        early_pdl: bool = False,
    ):
        self.width = width
        self.topk = topk
        self.world = world
        self.block = block
        self.max_ctas = max_ctas
        self.early_pdl = early_pdl
        self.n_blks = width // 16
        self.fp4_bytes, self.sf_bytes, self.sf_words, self.kw_bytes, self.n_vecs, self.row_ipc_bytes = (
            _ag_row_layout(width, topk)
        )
        self.fp4_vecs = self.fp4_bytes // 16
        self.sf_vecs = (self.sf_words + 3) // 4
        self.kw_vecs = (topk + 3) // 4
        self.v_sf0 = self.fp4_vecs
        self.v_id0 = self.v_sf0 + self.sf_vecs
        self.v_w0 = self.v_id0 + self.kw_vecs
        self.sf_word_off = self.fp4_vecs * 4
        self.id_word_off = self.v_id0 * 4
        self.w_word_off = self.v_w0 * 4
        self.row_ipc_words = self.n_vecs * 4
        self.blk_iters = (self.n_blks + block - 1) // block
        self.vec_iters = (self.n_vecs + block - 1) // block
        self.has_pad_words = (self.sf_words % 4 != 0) or (topk % 4 != 0)

    @cute.jit
    def __call__(
        self,
        lat_ptr: Int64,
        ids_ptr: Int64,
        w_ptr: Int64,
        out_fp4_ptr: Int64,
        out_sf_ptr: Int64,
        out_ids_ptr: Int64,
        out_w_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        inv_scale: cute.Tensor,
        m: Int32,
        rank: Int32,
        stream,
    ):
        grid_x = m if m < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            lat_ptr,
            ids_ptr,
            w_ptr,
            out_fp4_ptr,
            out_sf_ptr,
            out_ids_ptr,
            out_w_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            inv_scale,
            m,
            rank,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        lat_ptr: Int64,
        ids_ptr: Int64,
        w_ptr: Int64,
        out_fp4_ptr: Int64,
        out_sf_ptr: Int64,
        out_ids_ptr: Int64,
        out_w_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        inv_scale: cute.Tensor,
        m: Int32,
        rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
        s_row = smem.allocate_tensor(Int32, cute.make_layout((self.row_ipc_words,)), byte_alignment=16)
        meta = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=16)

        sf_scale = Float32(inv_scale[0])
        rcp_sf_scale = act_quant.rcp_approx_ftz(sf_scale)
        rcp_six = act_quant.rcp_approx_ftz(Float32(6.0))

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()
        if tid == 0:
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(NUM_SLOTS - 1)
            if cutlass.const_expr(ENABLE_PDL and self.early_pdl):
                if bidx == 0:
                    _gdc_launch()
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]

        peers = (p0, p1, p2, p3)
        slot_off = Int64(slot) * Int64(buf_bytes)
        share_bytes = Int64(m) * Int64(self.row_ipc_bytes)
        own_slot_off = Int64(rank) * share_bytes
        row_lat_bytes = Int64(self.width * 2)

        # Phase 1: inline NVFP4 quantize own rows, write local outputs, and 128-bit P2P push.
        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            own_dst_row = Int64(rank) * Int64(m) + Int64(row)
            lat_row = lat_ptr + Int64(row) * row_lat_bytes
            fp4_dst = out_fp4_ptr + own_dst_row * Int64(self.fp4_bytes)
            sf_dst = out_sf_ptr + own_dst_row * Int64(self.sf_bytes)

            if cutlass.const_expr(self.has_pad_words):
                for it in cutlass.range_constexpr(self.vec_iters):
                    v = tid + it * self.block
                    if v < self.n_vecs:
                        s_row[v * 4 + 0] = Int32(0)
                        s_row[v * 4 + 1] = Int32(0)
                        s_row[v * 4 + 2] = Int32(0)
                        s_row[v * 4 + 3] = Int32(0)
                cute.arch.sync_threads()

            for it in cutlass.range_constexpr(self.blk_iters):
                blk = tid + it * self.block
                sfb = Int32(0)
                if blk < self.n_blks:
                    b_addr = lat_row + Int64(blk) * 32
                    raw0 = _ld_v4(b_addr)
                    raw1 = _ld_v4(b_addr + 16)
                    v0, v1 = _unpack_bf16x2(raw0[0])
                    v2, v3 = _unpack_bf16x2(raw0[1])
                    v4, v5 = _unpack_bf16x2(raw0[2])
                    v6, v7 = _unpack_bf16x2(raw0[3])
                    v8, v9 = _unpack_bf16x2(raw1[0])
                    v10, v11 = _unpack_bf16x2(raw1[1])
                    v12, v13 = _unpack_bf16x2(raw1[2])
                    v14, v15 = _unpack_bf16x2(raw1[3])
                    m0 = act_quant.abs_max4(v0, v1, v2, v3)
                    m1 = act_quant.abs_max4(v4, v5, v6, v7)
                    m2 = act_quant.abs_max4(v8, v9, v10, v11)
                    m3 = act_quant.abs_max4(v12, v13, v14, v15)
                    vmax = act_quant.max_f32(
                        act_quant.max_f32(m0, m1), act_quant.max_f32(m2, m3)
                    )
                    sfb, osc = act_quant.nvfp4_block_scale(vmax, sf_scale, rcp_sf_scale, rcp_six)
                    c0 = act_quant.e2m1x4(v0, v1, v2, v3, osc)
                    c1 = act_quant.e2m1x4(v4, v5, v6, v7, osc)
                    c2 = act_quant.e2m1x4(v8, v9, v10, v11, osc)
                    c3 = act_quant.e2m1x4(v12, v13, v14, v15, osc)
                    w0 = c0 | (c1 << Int32(16))
                    w1 = c2 | (c3 << Int32(16))
                    sw0 = _sanitize_u32_fp4(w0)
                    sw1 = _sanitize_u32_fp4(w1)
                    _st_u32_global(fp4_dst + Int64(blk) * 8, sw0)
                    _st_u32_global(fp4_dst + Int64(blk) * 8 + 4, sw1)
                    s_row[blk * 2] = sw0
                    s_row[blk * 2 + 1] = sw1
                s1 = cute.arch.shuffle_sync_down(sfb, 1)
                p16 = (sfb & Int32(0xFF)) | ((s1 & Int32(0xFF)) << Int32(8))
                p16_hi = cute.arch.shuffle_sync_down(p16, 2)
                sf32 = p16 | (p16_hi << Int32(16))
                if blk < self.n_blks:
                    if (blk & Int32(3)) == Int32(0):
                        sw = blk >> Int32(2)
                        ssf = _sanitize_u32_fp4(sf32)
                        _st_u32_global(sf_dst + Int64(sw) * 4, ssf)
                        s_row[self.sf_word_off + sw] = ssf

            if tid < self.topk:
                src_kw = Int64(row) * Int64(self.kw_bytes) + Int64(tid) * 4
                dst_kw = own_dst_row * Int64(self.kw_bytes) + Int64(tid) * 4
                id_val = _ld_u32_global(ids_ptr + src_kw)
                w_val = _sanitize_u32_f32(_ld_u32_global(w_ptr + src_kw))
                _st_u32_global(out_ids_ptr + dst_kw, id_val)
                _st_u32_global(out_w_ptr + dst_kw, w_val)
                s_row[self.id_word_off + tid] = id_val
                s_row[self.w_word_off + tid] = w_val

            cute.arch.sync_threads()

            row_ipc_off = Int64(row) * Int64(self.row_ipc_bytes)
            for it in cutlass.range_constexpr(self.vec_iters):
                v = tid + it * self.block
                if v < self.n_vecs:
                    w0 = s_row[v * 4 + 0]
                    w1 = s_row[v * 4 + 1]
                    w2 = s_row[v * 4 + 2]
                    w3 = s_row[v * 4 + 3]
                    v_off = row_ipc_off + Int64(v) * 16
                    for q in cutlass.range_constexpr(self.world):
                        if q != rank:
                            _st_v4_volatile(peers[q] + slot_off + own_slot_off + v_off, w0, w1, w2, w3)
            cute.arch.sync_threads()

        # Phase 2: 128-bit self-clean poll and direct unpack for every peer rank.
        local_slot = local_ptr + slot_off
        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            row_ipc_off = Int64(row) * Int64(self.row_ipc_bytes)
            for it in cutlass.range_constexpr(self.vec_iters):
                v = tid + it * self.block
                if v < self.n_vecs:
                    v_off = row_ipc_off + Int64(v) * 16
                    arrived = cute.make_rmem_tensor((self.world,), Int32)
                    for r in cutlass.range_constexpr(self.world):
                        if r == rank:
                            arrived[r] = Int32(1)
                        else:
                            arrived[r] = Int32(0)
                    done = Int32(0)
                    while done == 0:
                        done = Int32(1)
                        for r in cutlass.range_constexpr(self.world):
                            if arrived[r] == 0:
                                paddr = local_slot + Int64(r) * share_bytes + v_off
                                pw = _ld_volatile_v4(paddr)
                                if _clean4_sentinel(pw[0], pw[1], pw[2], pw[3]) != 0:
                                    _st_volatile_v4_sentinel(paddr)
                                    arrived[r] = Int32(1)
                                    dst_row = Int64(r) * Int64(m) + Int64(row)
                                    if v < self.v_sf0:
                                        _st_v4_global(
                                            out_fp4_ptr
                                            + dst_row * Int64(self.fp4_bytes)
                                            + Int64(v) * 16,
                                            pw[0],
                                            pw[1],
                                            pw[2],
                                            pw[3],
                                        )
                                    elif v < self.v_id0:
                                        vi = v - self.v_sf0
                                        sf_base = out_sf_ptr + dst_row * Int64(self.sf_bytes)
                                        if cutlass.const_expr(self.sf_words % 4 == 0):
                                            _st_v4_global(
                                                sf_base + Int64(vi) * 16,
                                                pw[0],
                                                pw[1],
                                                pw[2],
                                                pw[3],
                                            )
                                        else:
                                            for e in cutlass.range_constexpr(4):
                                                wi = vi * 4 + e
                                                if wi < self.sf_words:
                                                    _st_u32_global(sf_base + Int64(wi) * 4, pw[e])
                                    elif v < self.v_w0:
                                        vi = v - self.v_id0
                                        id_base = out_ids_ptr + dst_row * Int64(self.kw_bytes)
                                        if cutlass.const_expr(self.topk % 4 == 0):
                                            _st_v4_global(
                                                id_base + Int64(vi) * 16,
                                                pw[0],
                                                pw[1],
                                                pw[2],
                                                pw[3],
                                            )
                                        else:
                                            for e in cutlass.range_constexpr(4):
                                                wi = vi * 4 + e
                                                if wi < self.topk:
                                                    _st_u32_global(id_base + Int64(wi) * 4, pw[e])
                                    else:
                                        vi = v - self.v_w0
                                        w_base = out_w_ptr + dst_row * Int64(self.kw_bytes)
                                        if cutlass.const_expr(self.topk % 4 == 0):
                                            _st_v4_global(
                                                w_base + Int64(vi) * 16,
                                                pw[0],
                                                pw[1],
                                                pw[2],
                                                pw[3],
                                            )
                                        else:
                                            for e in cutlass.range_constexpr(4):
                                                wi = vi * 4 + e
                                                if wi < self.topk:
                                                    _st_u32_global(w_base + Int64(wi) * 4, pw[e])
                                else:
                                    done = Int32(0)

        cute.arch.sync_threads()
        if tid == 0:
            _advance_ring_step(
                ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL and not self.early_pdl)
            )


RubinDepSelfCleanAgNvfp4Kernel.kernel.set_name_prefix(
    RubinDepSelfCleanAgNvfp4Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _ag_block(width: int) -> int:
    n_blks = width // 16
    p2 = 1 << max(0, n_blks - 1).bit_length()
    return max(32, min(p2, 256))


@functools.cache
def _compile_dep_sc_ag_nvfp4(
    width: int, topk: int, world: int, block: int, max_ctas: int, early_pdl: bool
):
    kern = RubinDepSelfCleanAgNvfp4Kernel(width, topk, world, block, max_ctas, early_pdl)
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        Int32(1),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def rubin_dep_allgather_nvfp4(
    latent: torch.Tensor,
    inv_input_scale: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    ring: RubinDepScRing,
    *,
    early_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-hop CuTe DSL self-clean DEP inline NVFP4 quant + AllGather."""
    rows, width = latent.shape
    topk = ids.shape[1]
    lat_c = latent.contiguous()
    ids_c = ids.contiguous()
    w_c = weights.contiguous()
    dev = latent.device
    total_rows = ring.world * rows
    out_fp4 = torch.empty((total_rows, width // 2), dtype=torch.uint8, device=dev)
    out_sf = torch.empty((total_rows * (width // 16),), dtype=torch.uint8, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    block = _ag_block(width)
    fn = _compile_dep_sc_ag_nvfp4(width, topk, ring.world, block, MAX_AG_CTAS, early_pdl)
    p0, p1, p2, p3 = ring.peer_ptrs
    fn(
        int(lat_c.data_ptr()),
        int(ids_c.data_ptr()),
        int(w_c.data_ptr()),
        int(out_fp4.data_ptr()),
        int(out_sf.data_ptr()),
        int(out_ids.data_ptr()),
        int(out_w.data_ptr()),
        ring.local_ptr,
        p0,
        p1,
        p2,
        p3,
        ring.ring_state_ptr,
        ring.buf_bytes,
        inv_input_scale.reshape(1),
        rows,
        ring.rank,
    )
    return out_fp4, out_sf, out_ids, out_w


# ---------------------------------------------------------------------------
# Workspace builder
# ---------------------------------------------------------------------------


def _build_sc_ring(
    mapping, max_rows: int, buf_bytes: int, sentinel: int, device: torch.device
) -> RubinDepScRing | None:
    from tensorrt_llm._ipc_utils import IpcMemory, cuda

    rank, world = mapping.tp_rank, mapping.tp_size
    total_bytes = NUM_SLOTS * buf_bytes
    ipc = IpcMemory(mapping, total_bytes, open_ipc=True)
    if not ipc.open_ipc:
        return None
    (err,) = cuda.cuMemsetD32(ipc.local_ptr, sentinel, total_bytes // 4)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemsetD32 of Rubin DEP self-clean ring failed: {err!r}")
    ring_state = torch.zeros(2, dtype=torch.int32, device=device)
    ptrs = [int(p) for p in ipc.peer_ptrs] + [0] * (4 - world)
    return RubinDepScRing(
        rank=rank,
        world=world,
        max_rows=max_rows,
        buf_bytes=buf_bytes,
        buffers=ipc,
        local_ptr=int(ipc.local_ptr),
        peer_ptrs=(ptrs[0], ptrs[1], ptrs[2], ptrs[3]),
        ring_state=ring_state,
        ring_state_ptr=int(ring_state.data_ptr()),
        sentinel=sentinel,
    )


def build_rubin_dep_sc_rings(
    mapping, latent: int, topk: int, max_rows: int, device: torch.device
) -> RubinDepScRings | None:
    """Build 4-slot self-clean IPC rings for Rubin SM107 DEP2/DEP4 RS+RMSNorm (and optional AG)."""
    from ..rubin_tcgen05 import is_sm107

    if (not USE_RUBIN_DEP_SC_RS and not USE_RUBIN_DEP_SC_AG) or not is_sm107(device):
        return None
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4) or latent % 64 != 0 or max_rows <= 0 or topk <= 0 or topk > 32:
        return None
    try:
        rs = None
        ag = None
        rs_mib = 0.0
        ag_mib = 0.0
        if USE_RUBIN_DEP_SC_RS:
            rs_buf_bytes = world * max_rows * latent * 4
            rs = _build_sc_ring(mapping, max_rows, rs_buf_bytes, NEG0_F32, device)
            rs_mib = rs_buf_bytes * NUM_SLOTS / 1048576
        if USE_RUBIN_DEP_SC_AG:
            _, _, _, _, _, row_ipc_bytes = _ag_row_layout(latent, topk)
            ag_buf_bytes = world * max_rows * row_ipc_bytes
            ag = _build_sc_ring(mapping, max_rows, ag_buf_bytes, AG_SENTINEL, device)
            ag_mib = ag_buf_bytes * NUM_SLOTS / 1048576
        if rs is None and ag is None:
            return None
        logger.info(
            f"Rubin SM107 1-hop self-clean DEP{world} rings active "
            f"(rank {rank}, max_rows={max_rows}, rs={rs_mib:.1f} MiB, ag={ag_mib:.1f} MiB)"
        )
        return RubinDepScRings(rs=rs, ag=ag)
    except Exception as error:  # noqa: BLE001
        logger.warning(
            f"Rubin SM107 self-clean DEP rings disabled ({type(error).__name__}: {error})"
        )
        return None


# ---------------------------------------------------------------------------
# Kernel 3: 1-hop self-clean RAGGED DEP ReduceScatter + RMSNorm (+ inline quant)
# ---------------------------------------------------------------------------


class RubinDepRaggedScRsRmsNormKernel:
    """1-hop 4-slot self-clean ragged DEP2/DEP4 FP32 ReduceScatter + RMSNorm (+ inline FP8/NVFP4).

    Eliminates Triton's 3-slot clear-next-slot overhead and lossy WIRE_BF16 fallback on
    TB4.1 1M mixed prefill+decode steps while remaining bit-exact against FP32 reference and
    lockstep-safe even when a rank has `own_rows == 0`.
    """

    def __init__(
        self,
        width: int,
        world: int,
        block: int,
        max_ctas: int = 212,
        quant: int = act_quant.NONE,
        early_pdl: bool = False,
        skip_bf16: bool = False,
    ):
        self.width = width
        self.world = world
        self.block = block
        self.max_ctas = max_ctas
        self.quant = quant
        self.early_pdl = early_pdl
        self.skip_bf16 = bool(skip_bf16 and quant != act_quant.NONE)
        self.vectors = width // VECTOR
        self.iters = (self.vectors + block - 1) // block
        self.row_bytes = width * 4
        self.padded_cols = act_quant.padded_scale_cols(width)

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
        stream,
    ):
        mx01 = s0 if s0 >= s1 else s1
        mx23 = s2 if s2 >= s3 else s3
        mx = mx01 if mx01 >= mx23 else mx23
        if mx < Int32(1):
            mx = Int32(1)
        grid_x = mx if mx < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            src_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            max_rank_rows,
            weight,
            out,
            q_scale,
            q_data,
            q_sf,
            s0,
            s1,
            s2,
            s3,
            rank,
            factor,
            eps,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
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

        peers = (p0, p1, p2, p3)
        sizes = (s0, s1, s2, s3)
        offs = (Int32(0), s0, s0 + s1, s0 + s1 + s2)
        slot_off = Int64(slot) * Int64(buf_bytes)
        peer_stride_bytes = Int64(max_rank_rows) * Int64(self.row_bytes)
        own_peer_off = Int64(rank) * peer_stride_bytes

        # Phase 1: push each peer q's exact slice s[q] rows in 128-bit coalesced stores.
        # When sq == 0, CTA 0 thread 0 writes a 16-byte zero ack so a 0-row peer still runs in lockstep.
        for q in cutlass.range_constexpr(self.world):
            if q != rank:
                sq = sizes[q]
                src_q_base = src_ptr + Int64(offs[q]) * Int64(self.row_bytes)
                dst_q_base = peers[q] + slot_off + own_peer_off
                if sq == Int32(0):
                    if bidx == Int32(0):
                        if tid == Int32(0):
                            _st_v4_volatile(dst_q_base, Int32(0), Int32(0), Int32(0), Int32(0))
                else:
                    for row in cutlass.range(bidx, sq, grid_x, unroll=1):
                        row_off = Int64(row) * Int64(self.row_bytes)
                        src_row = src_q_base + row_off
                        dst_row = dst_q_base + row_off
                        for it in cutlass.range_constexpr(self.iters):
                            j = tid + it * self.block
                            if j < self.vectors:
                                off = Int64(j) * 16
                                w = _ld_v4(src_row + off)
                                _st_v4_volatile(
                                    dst_row + off,
                                    _sanitize_f32(w[0]),
                                    _sanitize_f32(w[1]),
                                    _sanitize_f32(w[2]),
                                    _sanitize_f32(w[3]),
                                )

        # Phase 2: self-clean 128-bit poll + deterministic rank-order FP32 sum + RMSNorm (+ quant).
        own_rows = Int32(0)
        own_off = Int32(0)
        for q in cutlass.range_constexpr(self.world):
            if q == rank:
                own_rows = sizes[q]
                own_off = offs[q]

        local_slot = local_ptr + slot_off
        if own_rows == Int32(0):
            if bidx == Int32(0):
                if tid == Int32(0):
                    for r in cutlass.range_constexpr(self.world):
                        if r != rank:
                            paddr = local_slot + Int64(r) * peer_stride_bytes
                            pw = _ld_volatile_v4(paddr)
                            while _clean4_f32(pw[0], pw[1], pw[2], pw[3]) == 0:
                                pw = _ld_volatile_v4(paddr)
                            _st_volatile_v4_neg0_f32(paddr)
        own_src_base = src_ptr + Int64(own_off) * Int64(self.row_bytes)
        for row in cutlass.range(bidx, own_rows, grid_x, unroll=1):
            row_off = Int64(row) * Int64(self.row_bytes)
            own_row = own_src_base + row_off
            acc_sq = cute.make_rmem_tensor((VECTOR,), Float32)
            acc_sq.fill(0.0)
            kept = []
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                vals = cute.make_rmem_tensor((VECTOR,), Float32)
                vals.fill(0.0)
                if j < self.vectors:
                    off = Int64(j) * 16
                    own_w = _ld_v4(own_row + off)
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
                                paddr = local_slot + Int64(r) * peer_stride_bytes + row_off + off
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

            row_sum = aten_block_sum(combine_lanes(acc_sq), partial, tid, self.block, self.block)
            if tid == 0:
                scale_s[0] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
            cute.arch.sync_threads()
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
            cute.arch.sync_threads()

        if cutlass.const_expr(self.quant == act_quant.NVFP4):
            if own_rows > Int32(0):
                act_quant.zero_scale_pad(
                    q_sf, own_rows, self.padded_cols, bidx * self.block + tid, grid_x * self.block
                )
                cute.arch.sync_threads()
        if tid == 0:
            _advance_ring_step(ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL))


RubinDepRaggedScRsRmsNormKernel.kernel.set_name_prefix(
    RubinDepRaggedScRsRmsNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_ragged_sc_rs_rmsnorm(
    width: int,
    world: int,
    block: int,
    max_ctas: int,
    quant: int,
    skip_bf16: bool = False,
):
    rows, w = cute.sym_int(), cute.sym_int(divisibility=VECTOR)
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinDepRaggedScRsRmsNormKernel(
        width, world, block, max_ctas, quant, skip_bf16=skip_bf16
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(1),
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
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def build_rubin_dep_ragged_sc_rs(
    mapping, latent: int, max_rank_rows: int, device: torch.device
) -> RubinDepScRing | None:
    """Build 4-slot self-clean IPC ring for ragged DEP2/DEP4 RS+RMSNorm."""
    from ..rubin_tcgen05 import is_sm107

    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4) or latent % 64 != 0 or max_rank_rows <= 0 or not is_sm107(device):
        return None
    try:
        cap = min(max_rank_rows, 16384)
        buf_bytes = world * cap * latent * 4
        return _build_sc_ring(mapping, cap, buf_bytes, NEG0_F32, device)
    except Exception as error:  # noqa: BLE001
        logger.warning(
            f"Rubin SM107 ragged self-clean DEP RS disabled ({type(error).__name__}: {error})"
        )
        return None


def rubin_dep_reducescatter_ragged_rmsnorm(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    ring: RubinDepScRing,
    *,
    plan: Any = None,
    max_ctas: int = 212,
) -> torch.Tensor:
    """1-hop CuTe DSL self-clean ragged DEP ReduceScatter + RMSNorm (+ inline FP8/NVFP4 quant)."""
    total_rows, width = mixed.shape
    assert mixed.dtype == torch.float32 and total_rows == sum(sizes)
    assert max(sizes) <= ring.max_rows
    s0 = int(sizes[0])
    s1 = int(sizes[1])
    s2 = int(sizes[2]) if ring.world > 2 else 0
    s3 = int(sizes[3]) if ring.world > 3 else 0
    own_rows = int(sizes[ring.rank])
    xc = mixed.contiguous()
    out = torch.empty((own_rows, width), dtype=norm_weight.dtype, device=mixed.device)
    if own_rows > 0:
        qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(plan, own_rows, width, out)
        out_arg = out
    else:
        dummy = torch.empty((1, width), dtype=norm_weight.dtype, device=mixed.device)
        qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(None, 1, width, dummy)
        out_arg = dummy
    block = _nvls_poll_block(width, VECTOR)
    skip_bf16 = qkind != act_quant.NONE and act_quant.can_skip_bf16(plan, own_rows)
    fn = _compile_dep_ragged_sc_rs_rmsnorm(
        width, ring.world, block, int(max_ctas), qkind, skip_bf16
    )
    p0, p1, p2, p3 = ring.peer_ptrs
    fn(
        int(xc.data_ptr()),
        ring.local_ptr,
        p0,
        p1,
        p2,
        p3,
        ring.ring_state_ptr,
        ring.buf_bytes,
        ring.max_rows,
        norm_weight,
        out_arg,
        q_scale,
        q_data,
        q_sf,
        s0,
        s1,
        s2,
        s3,
        ring.rank,
        mean_factor(max(own_rows, 1), width),
        float(eps),
    )
    if qbuf is not None:
        act_quant.attach(out, qbuf)
    return out


# ---------------------------------------------------------------------------
# Kernel 3B: 1-hop self-clean RAGGED DEP WIRE_BF16 ReduceScatter + RMSNorm (+ quant)
# ---------------------------------------------------------------------------


class RubinDepRaggedScRsBf16RmsNormKernel:
    """1-hop 4-slot self-clean ragged DEP2/DEP4 BF16-wire ReduceScatter + RMSNorm (+ quant).

    Halves NVLink6 traffic vs FP32 wire (`width * 2` bytes/row via coalesced 64-bit
    `st/ld.volatile.global.v2.b32`), eliminates Triton's Phase-2 sentinel-clear pass and
    GPU-wide atomic barrier, and matches Triton `WIRE_BF16=True` bit-for-bit.
    """

    def __init__(
        self,
        width: int,
        world: int,
        block: int,
        max_ctas: int = 424,
        quant: int = act_quant.NONE,
        early_pdl: bool = False,
        skip_bf16: bool = False,
    ):
        self.width = width
        self.world = world
        self.block = block
        self.max_ctas = max_ctas
        self.quant = quant
        self.early_pdl = early_pdl
        self.skip_bf16 = bool(skip_bf16 and quant != act_quant.NONE)
        self.vectors = width // VECTOR
        self.iters = (self.vectors + block - 1) // block
        self.src_row_bytes = width * 4
        self.wire_row_bytes = width * 2
        self.padded_cols = act_quant.padded_scale_cols(width)

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
        stream,
    ):
        mx01 = s0 if s0 >= s1 else s1
        mx23 = s2 if s2 >= s3 else s3
        mx = mx01 if mx01 >= mx23 else mx23
        if mx < Int32(1):
            mx = Int32(1)
        grid_x = mx if mx < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            src_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            max_rank_rows,
            weight,
            out,
            q_scale,
            q_data,
            q_sf,
            s0,
            s1,
            s2,
            s3,
            rank,
            factor,
            eps,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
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

        peers = (p0, p1, p2, p3)
        sizes = (s0, s1, s2, s3)
        offs = (Int32(0), s0, s0 + s1, s0 + s1 + s2)
        slot_off = Int64(slot) * Int64(buf_bytes)
        peer_stride_bytes = Int64(max_rank_rows) * Int64(self.wire_row_bytes)
        own_peer_off = Int64(rank) * peer_stride_bytes

        # Phase 1: push each peer q's exact slice as packed BF16x2 in coalesced 64-bit stores.
        for q in cutlass.range_constexpr(self.world):
            if q != rank:
                sq = sizes[q]
                src_q_base = src_ptr + Int64(offs[q]) * Int64(self.src_row_bytes)
                dst_q_base = peers[q] + slot_off + own_peer_off
                if sq == Int32(0):
                    if bidx == Int32(0):
                        if tid == Int32(0):
                            _st_v2_volatile(dst_q_base, Int32(0), Int32(0))
                else:
                    for row in cutlass.range(bidx, sq, grid_x, unroll=1):
                        src_row = src_q_base + Int64(row) * Int64(self.src_row_bytes)
                        dst_row = dst_q_base + Int64(row) * Int64(self.wire_row_bytes)
                        for it in cutlass.range_constexpr(self.iters):
                            j = tid + it * self.block
                            if j < self.vectors:
                                w = _ld_v4(src_row + Int64(j) * 16)
                                bp0 = _pack_f32x2_bf16_sanitized(w[0], w[1])
                                bp1 = _pack_f32x2_bf16_sanitized(w[2], w[3])
                                _st_v2_volatile(dst_row + Int64(j) * 8, bp0, bp1)

        # Phase 2: self-clean 64-bit poll + deterministic rank-order FP32 sum + RMSNorm (+ quant).
        own_rows = Int32(0)
        own_off = Int32(0)
        for q in cutlass.range_constexpr(self.world):
            if q == rank:
                own_rows = sizes[q]
                own_off = offs[q]

        local_slot = local_ptr + slot_off
        if own_rows == Int32(0):
            if bidx == Int32(0):
                if tid == Int32(0):
                    for r in cutlass.range_constexpr(self.world):
                        if r != rank:
                            paddr = local_slot + Int64(r) * peer_stride_bytes
                            pw0, pw1 = _ld_volatile_v2(paddr)
                            while _clean2_sentinel(pw0, pw1) == 0:
                                pw0, pw1 = _ld_volatile_v2(paddr)
                            _st_volatile_v2_sentinel(paddr)
        own_src_base = src_ptr + Int64(own_off) * Int64(self.src_row_bytes)
        for row in cutlass.range(bidx, own_rows, grid_x, unroll=1):
            src_row_off = Int64(row) * Int64(self.src_row_bytes)
            wire_row_off = Int64(row) * Int64(self.wire_row_bytes)
            own_row = own_src_base + src_row_off
            acc_sq = cute.make_rmem_tensor((VECTOR,), Float32)
            acc_sq.fill(0.0)
            kept = []
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                vals = cute.make_rmem_tensor((VECTOR,), Float32)
                vals.fill(0.0)
                if j < self.vectors:
                    own_w = _ld_v4(own_row + Int64(j) * 16)
                    f_arr = cute.make_rmem_tensor((self.world * 4,), Float32)
                    arrived = cute.make_rmem_tensor((self.world,), Int32)
                    for r in cutlass.range_constexpr(self.world):
                        if r == rank:
                            f_arr[r * 4 + 0] = _i32_to_f32_bits(own_w[0])
                            f_arr[r * 4 + 1] = _i32_to_f32_bits(own_w[1])
                            f_arr[r * 4 + 2] = _i32_to_f32_bits(own_w[2])
                            f_arr[r * 4 + 3] = _i32_to_f32_bits(own_w[3])
                            arrived[r] = Int32(1)
                        else:
                            arrived[r] = Int32(0)
                    done = Int32(0)
                    j_wire_off = Int64(j) * 8
                    while done == 0:
                        done = Int32(1)
                        for r in cutlass.range_constexpr(self.world):
                            if arrived[r] == 0:
                                paddr = (
                                    local_slot
                                    + Int64(r) * peer_stride_bytes
                                    + wire_row_off
                                    + j_wire_off
                                )
                                pw0, pw1 = _ld_volatile_v2(paddr)
                                if _clean2_sentinel(pw0, pw1) != 0:
                                    u0, u1 = _unpack_bf16x2(pw0)
                                    u2, u3 = _unpack_bf16x2(pw1)
                                    f_arr[r * 4 + 0] = u0
                                    f_arr[r * 4 + 1] = u1
                                    f_arr[r * 4 + 2] = u2
                                    f_arr[r * 4 + 3] = u3
                                    _st_volatile_v2_sentinel(paddr)
                                    arrived[r] = Int32(1)
                                else:
                                    done = Int32(0)
                    for e in cutlass.range_constexpr(4):
                        s = f_arr[0 * 4 + e]
                        for r in cutlass.range_constexpr(1, self.world):
                            s = add_rn(s, f_arr[r * 4 + e])
                        vals[e] = _round_f32_bf16_f32(s)
                    accumulate_squares(acc_sq, vals)
                kept.append(vals)

            row_sum = aten_block_sum(combine_lanes(acc_sq), partial, tid, self.block, self.block)
            if tid == 0:
                scale_s[0] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
            cute.arch.sync_threads()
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
            cute.arch.sync_threads()

        if cutlass.const_expr(self.quant == act_quant.NVFP4):
            if own_rows > Int32(0):
                act_quant.zero_scale_pad(
                    q_sf, own_rows, self.padded_cols, bidx * self.block + tid, grid_x * self.block
                )
                cute.arch.sync_threads()
        if tid == 0:
            _advance_ring_step(ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL))


RubinDepRaggedScRsBf16RmsNormKernel.kernel.set_name_prefix(
    RubinDepRaggedScRsBf16RmsNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_ragged_sc_rs_bf16_rmsnorm(
    width: int,
    world: int,
    block: int,
    max_ctas: int,
    quant: int,
    skip_bf16: bool = False,
):
    rows, w = cute.sym_int(), cute.sym_int(divisibility=VECTOR)
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinDepRaggedScRsBf16RmsNormKernel(
        width, world, block, max_ctas, quant, skip_bf16=skip_bf16
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(1),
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
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


class RubinDepRaggedScRsBf16V2Kernel:
    """128-bit v4.b32, zero-idle-thread, ring-rotated, L2-chunked Ragged DEP4 RS+RMSNorm."""

    def __init__(
        self,
        width: int,
        world: int,
        max_ctas: int = 848,
        quant: int = act_quant.NONE,
        chunk_waves: int = 0,
        ring_rotate: bool = True,
        skip_bf16: bool = False,
    ):
        assert width % 256 == 0 and world == 4
        self.width = width
        self.world = world
        self.block = width // 8
        assert self.block % 32 == 0 and self.block <= 512
        self.n_warps = self.block // 32
        self.max_ctas = max_ctas
        self.quant = quant
        self.skip_bf16 = bool(skip_bf16 and quant != act_quant.NONE)
        self.chunk_waves = int(chunk_waves)
        self.ring_rotate = bool(ring_rotate)
        self.src_row_bytes = width * 4
        self.wire_row_bytes = width * 2
        self.padded_cols = act_quant.padded_scale_cols(width)

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
        stream,
    ):
        mx01 = s0 if s0 >= s1 else s1
        mx23 = s2 if s2 >= s3 else s3
        mx = mx01 if mx01 >= mx23 else mx23
        if mx < Int32(1):
            mx = Int32(1)
        grid_x = mx if mx < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            src_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            max_rank_rows,
            weight,
            out,
            q_scale,
            q_data,
            q_sf,
            s0,
            s1,
            s2,
            s3,
            rank,
            factor,
            eps,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        warp_id = tid >> Int32(5)
        lane_id = tid & Int32(31)

        smem = cutlass.memory.SmemAllocator()
        warp_sums = smem.allocate_tensor(
            Float32, cute.make_layout((self.n_warps,)), byte_alignment=16
        )
        meta = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=16)
        scale_s = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=16)

        w_vecs = cute.zipped_divide(weight, (8,))
        wf = cute.make_rmem_tensor((8,), BFloat16)
        cute.autovec_copy(w_vecs[(None, tid)], wf)
        wf_f32 = cute.make_rmem_tensor((8,), Float32)
        for e in cutlass.range_constexpr(8):
            wf_f32[e] = Float32(wf[e])

        qc = (
            act_quant.QuantConstants(self.quant, q_scale)
            if cutlass.const_expr(self.quant != act_quant.NONE)
            else None
        )

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()
        if tid == Int32(0):
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(NUM_SLOTS - 1)
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]

        peers = (p0, p1, p2, p3)
        sizes = (s0, s1, s2, s3)
        offs = (Int32(0), s0, s0 + s1, s0 + s1 + s2)
        slot_off = Int64(slot) * Int64(buf_bytes)
        peer_stride_bytes = Int64(max_rank_rows) * Int64(self.wire_row_bytes)
        own_peer_off = Int64(rank) * peer_stride_bytes
        local_slot = local_ptr + slot_off

        own_rows = Int32(0)
        own_off = Int32(0)
        for q in cutlass.range_constexpr(4):
            if q == rank:
                own_rows = sizes[q]
                own_off = offs[q]
        own_src_base = src_ptr + Int64(own_off) * Int64(self.src_row_bytes)

        mx01 = s0 if s0 >= s1 else s1
        mx23 = s2 if s2 >= s3 else s3
        max_s = mx01 if mx01 >= mx23 else mx23

        if bidx == Int32(0):
            if tid == Int32(0):
                for q in cutlass.range_constexpr(4):
                    if q != rank:
                        if sizes[q] == Int32(0):
                            _st_v4_volatile(
                                peers[q] + slot_off + own_peer_off,
                                Int32(0),
                                Int32(0),
                                Int32(0),
                                Int32(0),
                            )

        tid_src_off = Int64(tid) * Int64(32)
        tid_wire_off = Int64(tid) * Int64(16)
        j0 = tid * Int32(2)
        j1 = j0 + Int32(1)

        if cutlass.const_expr(self.chunk_waves > 0):
            c_step = Int32(self.chunk_waves) * grid_x
        else:
            c_step = max_s if max_s > Int32(0) else Int32(1)

        c_start = Int32(0)
        while c_start < max_s:
            c_end = c_start + c_step

            for d in cutlass.range_constexpr(1, 4):
                if cutlass.const_expr(self.ring_rotate):
                    q_target = (rank + Int32(d)) & Int32(3)
                else:
                    q_target = Int32(d) if Int32(d) != rank else Int32(0)
                for q in cutlass.range_constexpr(4):
                    if q == q_target:
                        sq = sizes[q]
                        q_end = sq if sq < c_end else c_end
                        if c_start < q_end:
                            src_q_base = src_ptr + Int64(offs[q]) * Int64(self.src_row_bytes)
                            dst_q_base = peers[q] + slot_off + own_peer_off
                            for row in cutlass.range(c_start + bidx, q_end, grid_x, unroll=1):
                                srow = (
                                    src_q_base
                                    + Int64(row) * Int64(self.src_row_bytes)
                                    + tid_src_off
                                )
                                drow = (
                                    dst_q_base
                                    + Int64(row) * Int64(self.wire_row_bytes)
                                    + tid_wire_off
                                )
                                wa = _ld_v4(srow)
                                wb = _ld_v4(srow + Int64(16))
                                bp0 = _pack_f32x2_bf16_sanitized(wa[0], wa[1])
                                bp1 = _pack_f32x2_bf16_sanitized(wa[2], wa[3])
                                bp2 = _pack_f32x2_bf16_sanitized(wb[0], wb[1])
                                bp3 = _pack_f32x2_bf16_sanitized(wb[2], wb[3])
                                _st_v4_volatile(drow, bp0, bp1, bp2, bp3)

            o_end = own_rows if own_rows < c_end else c_end
            for row in cutlass.range(c_start + bidx, o_end, grid_x, unroll=1):
                src_row_off = Int64(row) * Int64(self.src_row_bytes)
                wire_row_off = Int64(row) * Int64(self.wire_row_bytes)
                own_row = own_src_base + src_row_off + tid_src_off
                owa = _ld_v4(own_row)
                owb = _ld_v4(own_row + Int64(16))

                f_arr = cute.make_rmem_tensor((32,), Float32)
                arrived = cute.make_rmem_tensor((4,), Int32)
                for r in cutlass.range_constexpr(4):
                    if r == rank:
                        f_arr[r * 8 + 0] = _i32_to_f32_bits(owa[0])
                        f_arr[r * 8 + 1] = _i32_to_f32_bits(owa[1])
                        f_arr[r * 8 + 2] = _i32_to_f32_bits(owa[2])
                        f_arr[r * 8 + 3] = _i32_to_f32_bits(owa[3])
                        f_arr[r * 8 + 4] = _i32_to_f32_bits(owb[0])
                        f_arr[r * 8 + 5] = _i32_to_f32_bits(owb[1])
                        f_arr[r * 8 + 6] = _i32_to_f32_bits(owb[2])
                        f_arr[r * 8 + 7] = _i32_to_f32_bits(owb[3])
                        arrived[r] = Int32(1)
                    else:
                        arrived[r] = Int32(0)

                done = Int32(0)
                while done == Int32(0):
                    done = Int32(1)
                    for r in cutlass.range_constexpr(4):
                        if arrived[r] == Int32(0):
                            paddr = (
                                local_slot
                                + Int64(r) * peer_stride_bytes
                                + wire_row_off
                                + tid_wire_off
                            )
                            pw0, pw1, pw2, pw3 = _ld_volatile_v4(paddr)
                            if _clean4_sentinel(pw0, pw1, pw2, pw3) != Int32(0):
                                u0, u1 = _unpack_bf16x2(pw0)
                                u2, u3 = _unpack_bf16x2(pw1)
                                u4, u5 = _unpack_bf16x2(pw2)
                                u6, u7 = _unpack_bf16x2(pw3)
                                f_arr[r * 8 + 0] = u0
                                f_arr[r * 8 + 1] = u1
                                f_arr[r * 8 + 2] = u2
                                f_arr[r * 8 + 3] = u3
                                f_arr[r * 8 + 4] = u4
                                f_arr[r * 8 + 5] = u5
                                f_arr[r * 8 + 6] = u6
                                f_arr[r * 8 + 7] = u7
                                _st_volatile_v4_sentinel(paddr)
                                arrived[r] = Int32(1)
                            else:
                                done = Int32(0)

                vals = cute.make_rmem_tensor((8,), Float32)
                sq = Float32(0.0)
                for e in cutlass.range_constexpr(8):
                    s = add_rn(
                        add_rn(add_rn(f_arr[0 * 8 + e], f_arr[1 * 8 + e]), f_arr[2 * 8 + e]),
                        f_arr[3 * 8 + e],
                    )
                    v = _round_f32_bf16_f32(s)
                    vals[e] = v
                    sq = add_rn(sq, mul_rn(v, v))

                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=16))
                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=8))
                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=4))
                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=2))
                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=1))
                if lane_id == Int32(0):
                    warp_sums[warp_id] = sq
                cute.arch.sync_threads()
                if tid == Int32(0):
                    rs = warp_sums[0]
                    for wi in cutlass.range_constexpr(1, self.n_warps):
                        rs = add_rn(rs, warp_sums[wi])
                    scale_s[0] = rsqrt_approx(add_rn(mul_rn(rs, factor), eps))
                cute.arch.sync_threads()
                inv = scale_s[0]

                res = cute.make_rmem_tensor((8,), BFloat16)
                for e in cutlass.range_constexpr(8):
                    res[e] = BFloat16(mul_rn(mul_rn(vals[e], inv), wf_f32[e]))
                if cutlass.const_expr(not self.skip_bf16):
                    o_vecs = cute.zipped_divide(out[row, None], (8,))
                    cute.autovec_copy(res, o_vecs[(None, tid)])

                if cutlass.const_expr(self.quant != act_quant.NONE):
                    q0 = Float32(res[0])
                    q1 = Float32(res[1])
                    q2 = Float32(res[2])
                    q3 = Float32(res[3])
                    q4 = Float32(res[4])
                    q5 = Float32(res[5])
                    q6 = Float32(res[6])
                    q7 = Float32(res[7])
                    if cutlass.const_expr(self.quant == act_quant.FP8):
                        c0 = act_quant.e4m3x4(q0, q1, q2, q3, qc.factor)
                        c1 = act_quant.e4m3x4(q4, q5, q6, q7, qc.factor)
                        q_data[row, j0] = c0
                        q_data[row, j1] = c1
                    else:
                        m0 = act_quant.abs_max4(q0, q1, q2, q3)
                        m1 = act_quant.abs_max4(q4, q5, q6, q7)
                        m8 = act_quant.max_f32(m0, m1)
                        vmax = act_quant.max_f32(m8, cute.arch.shuffle_sync_bfly(m8, offset=1))
                        byte, os_f = act_quant.nvfp4_block_scale(
                            vmax, qc.sf_scale, qc.rcp_sf_scale, qc.rcp_six
                        )
                        c0 = act_quant.e2m1x4(q0, q1, q2, q3, os_f)
                        c1 = act_quant.e2m1x4(q4, q5, q6, q7, os_f)
                        q_data[row, j0] = Int16(c0)
                        q_data[row, j1] = Int16(c1)
                        if (tid & Int32(1)) == Int32(0):
                            act_quant.store_scale(q_sf, row, j0, self.padded_cols, byte)
                cute.arch.sync_threads()

            c_start = c_end

        if own_rows == Int32(0):
            if bidx == Int32(0):
                if tid == Int32(0):
                    for r in cutlass.range_constexpr(4):
                        if r != rank:
                            paddr = local_slot + Int64(r) * peer_stride_bytes
                            pw0, pw1, pw2, pw3 = _ld_volatile_v4(paddr)
                            while _clean4_sentinel(pw0, pw1, pw2, pw3) == Int32(0):
                                pw0, pw1, pw2, pw3 = _ld_volatile_v4(paddr)
                            _st_volatile_v4_sentinel(paddr)

        if cutlass.const_expr(self.quant == act_quant.NVFP4):
            if own_rows > Int32(0):
                act_quant.zero_scale_pad(
                    q_sf, own_rows, self.padded_cols, bidx * self.block + tid, grid_x * self.block
                )
                cute.arch.sync_threads()
        if tid == Int32(0):
            _advance_ring_step(ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL))


RubinDepRaggedScRsBf16V2Kernel.kernel.set_name_prefix(
    RubinDepRaggedScRsBf16V2Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_ragged_sc_rs_bf16_v2(
    width: int,
    max_ctas: int,
    quant: int,
    chunk_waves: int,
    ring_rotate: bool = True,
    skip_bf16: bool = False,
):
    rows, w = cute.sym_int(), cute.sym_int(divisibility=8)
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinDepRaggedScRsBf16V2Kernel(
        width,
        4,
        max_ctas=max_ctas,
        quant=quant,
        chunk_waves=chunk_waves,
        ring_rotate=ring_rotate,
        skip_bf16=skip_bf16,
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(1),
        cute.runtime.make_fake_compact_tensor(BFloat16, (w,), assumed_align=16),
        cute.runtime.make_fake_tensor(
            BFloat16, (rows, w), stride=(cute.sym_int64(divisibility=8), 1), assumed_align=16
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def build_rubin_dep_ragged_sc_rs_bf16(
    mapping, latent: int, max_rank_rows: int, device: torch.device
) -> RubinDepScRing | None:
    """Build 4-slot self-clean IPC ring for BF16-wire ragged DEP2/DEP4 RS+RMSNorm."""
    from ..rubin_tcgen05 import is_sm107

    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4) or latent % 64 != 0 or max_rank_rows <= 0 or not is_sm107(device):
        return None
    try:
        cap = min(max_rank_rows, 16384)
        buf_bytes = world * cap * latent * 2
        ring = _build_sc_ring(mapping, cap, buf_bytes, AG_SENTINEL, device)
        if _SM107_RAGGED_RS_V2 and world == 4 and latent % 256 == 0 and 256 <= latent <= 4096:
            block = _nvls_poll_block(latent, VECTOR)
            for qk in (act_quant.NONE, act_quant.FP8, act_quant.NVFP4):
                _compile_dep_ragged_sc_rs_bf16_v2(latent, 848, qk, 0, True)
                _compile_dep_ragged_sc_rs_bf16_v2(latent, 848, qk, 1, True)
                _compile_dep_ragged_sc_rs_bf16_rmsnorm(latent, world, block, 848, qk)
        return ring
    except Exception as error:  # noqa: BLE001
        logger.warning(
            f"Rubin SM107 ragged self-clean BF16 DEP RS disabled ({type(error).__name__}: {error})"
        )
        return None


def rubin_dep_reducescatter_ragged_bf16_rmsnorm(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    ring: RubinDepScRing,
    *,
    plan: Any = None,
    max_ctas: int = 424,
) -> torch.Tensor:
    """1-hop CuTe DSL self-clean BF16-wire ragged DEP ReduceScatter + RMSNorm (+ inline quant)."""
    total_rows, width = mixed.shape
    assert mixed.dtype == torch.float32 and total_rows == sum(sizes)
    assert max(sizes) <= ring.max_rows
    s0 = int(sizes[0])
    s1 = int(sizes[1])
    s2 = int(sizes[2]) if ring.world > 2 else 0
    s3 = int(sizes[3]) if ring.world > 3 else 0
    own_rows = int(sizes[ring.rank])
    xc = mixed.contiguous()
    out = torch.empty((own_rows, width), dtype=norm_weight.dtype, device=mixed.device)
    if own_rows > 0:
        qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(plan, own_rows, width, out)
        out_arg = out
    else:
        dummy = torch.empty((1, width), dtype=norm_weight.dtype, device=mixed.device)
        qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(None, 1, width, dummy)
        out_arg = dummy
    max_r = max(s0, s1, s2, s3)
    min_r = min(s0, s1, s2, s3)
    skewed_1p3d = (max_r - min_r) > 2048 and min_r > 0
    skip_bf16 = qkind != act_quant.NONE and act_quant.can_skip_bf16(plan, own_rows)
    if (
        _SM107_RAGGED_RS_V2
        and not skewed_1p3d
        and ring.world == 4
        and width % 256 == 0
        and 256 <= width <= 4096
    ):
        chunk_waves = 1 if (max_r <= 8192 and (max_r - min_r) <= 4096) else 0
        fn = _compile_dep_ragged_sc_rs_bf16_v2(
            width, 848, qkind, chunk_waves, True, skip_bf16
        )
    else:
        block = _nvls_poll_block(width, VECTOR)
        fn = _compile_dep_ragged_sc_rs_bf16_rmsnorm(
            width, ring.world, block, int(max_ctas), qkind, skip_bf16
        )
    p0, p1, p2, p3 = ring.peer_ptrs
    fn(
        int(xc.data_ptr()),
        ring.local_ptr,
        p0,
        p1,
        p2,
        p3,
        ring.ring_state_ptr,
        ring.buf_bytes,
        ring.max_rows,
        norm_weight,
        out_arg,
        q_scale,
        q_data,
        q_sf,
        s0,
        s1,
        s2,
        s3,
        ring.rank,
        mean_factor(max(own_rows, 1), width),
        float(eps),
    )
    if qbuf is not None:
        act_quant.attach(out, qbuf)
    return out


# ---------------------------------------------------------------------------
# Kernel 4: V2 Zero-SMEM Register-Direct Multi-CTA DEP AllGather (Uniform + Ragged)
# ---------------------------------------------------------------------------


@cute.jit
def _quant_block16(
    lat_row: Int64, blk: Int32, sf_scale: Float32, rcp_sf_scale: Float32, rcp_six: Float32
):
    b_addr = lat_row + Int64(blk) * 32
    raw0 = _ld_v4(b_addr)
    raw1 = _ld_v4(b_addr + 16)
    v0, v1 = _unpack_bf16x2(raw0[0])
    v2, v3 = _unpack_bf16x2(raw0[1])
    v4, v5 = _unpack_bf16x2(raw0[2])
    v6, v7 = _unpack_bf16x2(raw0[3])
    v8, v9 = _unpack_bf16x2(raw1[0])
    v10, v11 = _unpack_bf16x2(raw1[1])
    v12, v13 = _unpack_bf16x2(raw1[2])
    v14, v15 = _unpack_bf16x2(raw1[3])
    m0 = act_quant.abs_max4(v0, v1, v2, v3)
    m1 = act_quant.abs_max4(v4, v5, v6, v7)
    m2 = act_quant.abs_max4(v8, v9, v10, v11)
    m3 = act_quant.abs_max4(v12, v13, v14, v15)
    vmax = act_quant.max_f32(act_quant.max_f32(m0, m1), act_quant.max_f32(m2, m3))
    sfb, osc = act_quant.nvfp4_block_scale(vmax, sf_scale, rcp_sf_scale, rcp_six)
    c0 = act_quant.e2m1x4(v0, v1, v2, v3, osc)
    c1 = act_quant.e2m1x4(v4, v5, v6, v7, osc)
    c2 = act_quant.e2m1x4(v8, v9, v10, v11, osc)
    c3 = act_quant.e2m1x4(v12, v13, v14, v15, osc)
    return c0 | (c1 << Int32(16)), c2 | (c3 << Int32(16)), sfb


def _ag_v2_split_and_block(width: int, topk: int, rows: int, max_ctas: int = 212) -> tuple[int, int]:
    sf_vecs = width // 256
    kw_vecs = (topk + 3) // 4
    row_split = 1
    for cand in (4, 3, 2, 1):
        if sf_vecs % cand == 0:
            if rows * cand <= max_ctas or rows <= 32:
                row_split = cand
                break
    sf_per = sf_vecs // row_split
    fp4_per = sf_per * 8
    need = max(fp4_per + sf_per + 2 * kw_vecs, fp4_per)
    p2 = 1 << max(0, need - 1).bit_length()
    block = max(32, min(p2, 128))
    return row_split, block


class RubinDepSelfCleanAgNvfp4V2Kernel:
    """Zero-SMEM, register-direct 2-block 128-bit NVFP4 quant + multi-CTA 1-hop self-clean DEP AG.

    Eliminates V1's SMEM staging buffer, per-row `sync_threads()`, and scalar 32-bit stores,
    while splitting rows across CTAs (`row_split` in 1..4) to saturate SM107's 212 SMs from M=16.
    """

    def __init__(
        self,
        width: int,
        topk: int,
        world: int,
        row_split: int,
        block: int,
        max_ctas: int = 212,
        early_pdl: bool = False,
    ):
        assert width % 256 == 0 and (width // 256) % row_split == 0 and block % 32 == 0
        self.width = width
        self.topk = topk
        self.world = world
        self.row_split = row_split
        self.block = block
        self.max_ctas = max_ctas
        self.early_pdl = early_pdl
        self.fp4_bytes, self.sf_bytes, self.sf_words, self.kw_bytes, self.n_vecs, self.row_ipc_bytes = (
            _ag_row_layout(width, topk)
        )
        self.fp4_vecs = self.fp4_bytes // 16
        self.sf_vecs = width // 256
        self.kw_vecs = (topk + 3) // 4
        self.v_sf0 = self.fp4_vecs
        self.v_id0 = self.v_sf0 + self.sf_vecs
        self.v_w0 = self.v_id0 + self.kw_vecs
        self.sf_per_slice = self.sf_vecs // row_split
        self.fp4_per_slice = self.sf_per_slice * 8
        self.fp4_iters = (self.fp4_per_slice + block - 1) // block
        self.poll_max_0 = self.fp4_per_slice + self.sf_per_slice + 2 * self.kw_vecs
        self.poll_iters = (self.poll_max_0 + block - 1) // block

    @cute.jit
    def __call__(
        self,
        lat_ptr: Int64,
        ids_ptr: Int64,
        w_ptr: Int64,
        out_fp4_ptr: Int64,
        out_sf_ptr: Int64,
        out_ids_ptr: Int64,
        out_w_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        inv_scale: cute.Tensor,
        m: Int32,
        rank: Int32,
        stream,
    ):
        total_tasks = m * Int32(self.row_split)
        grid_x = total_tasks if total_tasks < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            lat_ptr,
            ids_ptr,
            w_ptr,
            out_fp4_ptr,
            out_sf_ptr,
            out_ids_ptr,
            out_w_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            inv_scale,
            m,
            rank,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        lat_ptr: Int64,
        ids_ptr: Int64,
        w_ptr: Int64,
        out_fp4_ptr: Int64,
        out_sf_ptr: Int64,
        out_ids_ptr: Int64,
        out_w_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        inv_scale: cute.Tensor,
        m: Int32,
        rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
        meta = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=16)

        sf_scale = Float32(inv_scale[0])
        rcp_sf_scale = act_quant.rcp_approx_ftz(sf_scale)
        rcp_six = act_quant.rcp_approx_ftz(Float32(6.0))

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()
        if tid == 0:
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(NUM_SLOTS - 1)
            if cutlass.const_expr(ENABLE_PDL and self.early_pdl):
                if bidx == 0:
                    _gdc_launch()
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]

        peers = (p0, p1, p2, p3)
        slot_off = Int64(slot) * Int64(buf_bytes)
        share_bytes = Int64(m) * Int64(self.row_ipc_bytes)
        own_slot_off = Int64(rank) * share_bytes
        row_lat_bytes = Int64(self.width * 2)
        total_tasks = m * Int32(self.row_split)

        # Phase 1: zero-SMEM register-direct 2-block 128-bit quant + local store + P2P push.
        for task in cutlass.range(bidx, total_tasks, grid_x, unroll=1):
            row = task // Int32(self.row_split)
            s = task % Int32(self.row_split)
            v0 = s * Int32(self.fp4_per_slice)
            sv0 = s * Int32(self.sf_per_slice)
            own_dst_row = Int64(rank) * Int64(m) + Int64(row)
            lat_row = lat_ptr + Int64(row) * row_lat_bytes
            fp4_dst = out_fp4_ptr + own_dst_row * Int64(self.fp4_bytes)
            sf_dst = out_sf_ptr + own_dst_row * Int64(self.sf_bytes)
            row_ipc_off = Int64(row) * Int64(self.row_ipc_bytes)

            for it in cutlass.range_constexpr(self.fp4_iters):
                lv = tid + it * self.block
                v = v0 + lv
                p16 = Int32(0)
                if lv < self.fp4_per_slice:
                    w0, w1, sfb0 = _quant_block16(lat_row, v * 2, sf_scale, rcp_sf_scale, rcp_six)
                    w2, w3, sfb1 = _quant_block16(
                        lat_row, v * 2 + 1, sf_scale, rcp_sf_scale, rcp_six
                    )
                    sw0 = _sanitize_u32_fp4(w0)
                    sw1 = _sanitize_u32_fp4(w1)
                    sw2 = _sanitize_u32_fp4(w2)
                    sw3 = _sanitize_u32_fp4(w3)
                    _st_v4_global(fp4_dst + Int64(v) * 16, sw0, sw1, sw2, sw3)
                    v_off = row_ipc_off + Int64(v) * 16
                    for q in cutlass.range_constexpr(self.world):
                        if q != rank:
                            _st_v4_volatile(
                                peers[q] + slot_off + own_slot_off + v_off, sw0, sw1, sw2, sw3
                            )
                    p16 = (sfb0 & Int32(0xFF)) | ((sfb1 & Int32(0xFF)) << Int32(8))
                p16_hi = cute.arch.shuffle_sync_down(p16, 1)
                sf32 = p16 | (p16_hi << Int32(16))
                sf_w1 = cute.arch.shuffle_sync_down(sf32, 2)
                sf_w2 = cute.arch.shuffle_sync_down(sf32, 4)
                sf_w3 = cute.arch.shuffle_sync_down(sf32, 6)
                if lv < self.fp4_per_slice:
                    if (lv & Int32(7)) == Int32(0):
                        sv = sv0 + (lv >> Int32(3))
                        ssf0 = _sanitize_u32_fp4(sf32)
                        ssf1 = _sanitize_u32_fp4(sf_w1)
                        ssf2 = _sanitize_u32_fp4(sf_w2)
                        ssf3 = _sanitize_u32_fp4(sf_w3)
                        _st_v4_global(sf_dst + Int64(sv) * 16, ssf0, ssf1, ssf2, ssf3)
                        sv_off = row_ipc_off + Int64(self.v_sf0 + sv) * 16
                        for q in cutlass.range_constexpr(self.world):
                            if q != rank:
                                _st_v4_volatile(
                                    peers[q] + slot_off + own_slot_off + sv_off,
                                    ssf0,
                                    ssf1,
                                    ssf2,
                                    ssf3,
                                )

            if s == Int32(0):
                if cutlass.const_expr(self.topk % 4 == 0):
                    if tid < self.kw_vecs:
                        src_kw = Int64(row) * Int64(self.kw_bytes) + Int64(tid) * 16
                        dst_kw = own_dst_row * Int64(self.kw_bytes) + Int64(tid) * 16
                        idv = _ld_v4(ids_ptr + src_kw)
                        wv = _ld_v4(w_ptr + src_kw)
                        ws0 = _sanitize_u32_f32(wv[0])
                        ws1 = _sanitize_u32_f32(wv[1])
                        ws2 = _sanitize_u32_f32(wv[2])
                        ws3 = _sanitize_u32_f32(wv[3])
                        _st_v4_global(out_ids_ptr + dst_kw, idv[0], idv[1], idv[2], idv[3])
                        _st_v4_global(out_w_ptr + dst_kw, ws0, ws1, ws2, ws3)
                        id_off = row_ipc_off + Int64(self.v_id0 + tid) * 16
                        w_off = row_ipc_off + Int64(self.v_w0 + tid) * 16
                        for q in cutlass.range_constexpr(self.world):
                            if q != rank:
                                _st_v4_volatile(
                                    peers[q] + slot_off + own_slot_off + id_off,
                                    idv[0],
                                    idv[1],
                                    idv[2],
                                    idv[3],
                                )
                                _st_v4_volatile(
                                    peers[q] + slot_off + own_slot_off + w_off,
                                    ws0,
                                    ws1,
                                    ws2,
                                    ws3,
                                )
                else:
                    if tid < 32:
                        id_val = Int32(0)
                        ws = Int32(0)
                        if tid < self.topk:
                            src_kw = Int64(row) * Int64(self.kw_bytes) + Int64(tid) * 4
                            dst_kw = own_dst_row * Int64(self.kw_bytes) + Int64(tid) * 4
                            id_val = _ld_u32_global(ids_ptr + src_kw)
                            ws = _sanitize_u32_f32(_ld_u32_global(w_ptr + src_kw))
                            _st_u32_global(out_ids_ptr + dst_kw, id_val)
                            _st_u32_global(out_w_ptr + dst_kw, ws)
                        id1 = cute.arch.shuffle_sync_down(id_val, 1)
                        id2 = cute.arch.shuffle_sync_down(id_val, 2)
                        id3 = cute.arch.shuffle_sync_down(id_val, 3)
                        ws1 = cute.arch.shuffle_sync_down(ws, 1)
                        ws2 = cute.arch.shuffle_sync_down(ws, 2)
                        ws3 = cute.arch.shuffle_sync_down(ws, 3)
                        if (tid & Int32(3)) == Int32(0):
                            kv = tid >> Int32(2)
                            if kv < self.kw_vecs:
                                id_off = row_ipc_off + Int64(self.v_id0 + kv) * 16
                                w_off = row_ipc_off + Int64(self.v_w0 + kv) * 16
                                for q in cutlass.range_constexpr(self.world):
                                    if q != rank:
                                        _st_v4_volatile(
                                            peers[q] + slot_off + own_slot_off + id_off,
                                            id_val,
                                            id1,
                                            id2,
                                            id3,
                                        )
                                        _st_v4_volatile(
                                            peers[q] + slot_off + own_slot_off + w_off,
                                            ws,
                                            ws1,
                                            ws2,
                                            ws3,
                                        )

        # Phase 2: single-pass concurrent 128-bit self-clean poll + direct unpack of all vectors.
        local_slot = local_ptr + slot_off
        for task in cutlass.range(bidx, total_tasks, grid_x, unroll=1):
            row = task // Int32(self.row_split)
            s = task % Int32(self.row_split)
            v0 = s * Int32(self.fp4_per_slice)
            sv0 = s * Int32(self.sf_per_slice)
            n_poll = (
                Int32(self.poll_max_0)
                if s == Int32(0)
                else Int32(self.fp4_per_slice + self.sf_per_slice)
            )
            row_ipc_off = Int64(row) * Int64(self.row_ipc_bytes)
            for it in cutlass.range_constexpr(self.poll_iters):
                p = tid + it * self.block
                if p < n_poll:
                    kind = Int32(0)
                    v_ipc = Int32(0)
                    sub_idx = Int32(0)
                    if p < self.fp4_per_slice:
                        kind = Int32(0)
                        v_ipc = v0 + p
                        sub_idx = v_ipc
                    elif p < self.fp4_per_slice + self.sf_per_slice:
                        kind = Int32(1)
                        sub_idx = sv0 + (p - self.fp4_per_slice)
                        v_ipc = self.v_sf0 + sub_idx
                    elif p < self.fp4_per_slice + self.sf_per_slice + self.kw_vecs:
                        kind = Int32(2)
                        sub_idx = p - (self.fp4_per_slice + self.sf_per_slice)
                        v_ipc = self.v_id0 + sub_idx
                    else:
                        kind = Int32(3)
                        sub_idx = p - (self.fp4_per_slice + self.sf_per_slice + self.kw_vecs)
                        v_ipc = self.v_w0 + sub_idx

                    v_off = row_ipc_off + Int64(v_ipc) * 16
                    arrived = cute.make_rmem_tensor((self.world,), Int32)
                    for r in cutlass.range_constexpr(self.world):
                        arrived[r] = Int32(1) if r == rank else Int32(0)
                    done = Int32(0)
                    while done == 0:
                        done = Int32(1)
                        for r in cutlass.range_constexpr(self.world):
                            if arrived[r] == 0:
                                paddr = local_slot + Int64(r) * share_bytes + v_off
                                pw = _ld_volatile_v4(paddr)
                                if _clean4_sentinel(pw[0], pw[1], pw[2], pw[3]) != 0:
                                    _st_volatile_v4_sentinel(paddr)
                                    arrived[r] = Int32(1)
                                    dst_row = Int64(r) * Int64(m) + Int64(row)
                                    if kind == Int32(0):
                                        _st_v4_global(
                                            out_fp4_ptr
                                            + dst_row * Int64(self.fp4_bytes)
                                            + Int64(sub_idx) * 16,
                                            pw[0],
                                            pw[1],
                                            pw[2],
                                            pw[3],
                                        )
                                    elif kind == Int32(1):
                                        _st_v4_global(
                                            out_sf_ptr
                                            + dst_row * Int64(self.sf_bytes)
                                            + Int64(sub_idx) * 16,
                                            pw[0],
                                            pw[1],
                                            pw[2],
                                            pw[3],
                                        )
                                    elif kind == Int32(2):
                                        id_base = out_ids_ptr + dst_row * Int64(self.kw_bytes)
                                        if cutlass.const_expr(self.topk % 4 == 0):
                                            _st_v4_global(
                                                id_base + Int64(sub_idx) * 16,
                                                pw[0],
                                                pw[1],
                                                pw[2],
                                                pw[3],
                                            )
                                        else:
                                            for e in cutlass.range_constexpr(4):
                                                wi = sub_idx * 4 + e
                                                if wi < self.topk:
                                                    _st_u32_global(id_base + Int64(wi) * 4, pw[e])
                                    else:
                                        w_base = out_w_ptr + dst_row * Int64(self.kw_bytes)
                                        if cutlass.const_expr(self.topk % 4 == 0):
                                            _st_v4_global(
                                                w_base + Int64(sub_idx) * 16,
                                                pw[0],
                                                pw[1],
                                                pw[2],
                                                pw[3],
                                            )
                                        else:
                                            for e in cutlass.range_constexpr(4):
                                                wi = sub_idx * 4 + e
                                                if wi < self.topk:
                                                    _st_u32_global(w_base + Int64(wi) * 4, pw[e])
                                else:
                                    done = Int32(0)

        cute.arch.sync_threads()
        if tid == 0:
            _advance_ring_step(
                ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL and not self.early_pdl)
            )


RubinDepSelfCleanAgNvfp4V2Kernel.kernel.set_name_prefix(
    RubinDepSelfCleanAgNvfp4V2Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_sc_ag_nvfp4_v2(
    width: int, topk: int, world: int, row_split: int, block: int, max_ctas: int, early_pdl: bool
):
    kern = RubinDepSelfCleanAgNvfp4V2Kernel(
        width, topk, world, row_split, block, max_ctas, early_pdl
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        Int32(1),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def rubin_dep_allgather_nvfp4_v2(
    latent: torch.Tensor,
    inv_input_scale: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    ring: RubinDepScRing,
    *,
    early_pdl: bool = False,
    max_ctas: int = 212,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """V2 zero-SMEM register-direct multi-CTA 1-hop self-clean DEP inline NVFP4 quant + AG."""
    rows, width = latent.shape
    if width % 256 != 0:
        return rubin_dep_allgather_nvfp4(
            latent, inv_input_scale, ids, weights, ring, early_pdl=early_pdl
        )
    topk = ids.shape[1]
    lat_c = latent.contiguous()
    ids_c = ids.contiguous()
    w_c = weights.contiguous()
    dev = latent.device
    total_rows = ring.world * rows
    out_fp4 = torch.empty((total_rows, width // 2), dtype=torch.uint8, device=dev)
    out_sf = torch.empty((total_rows * (width // 16),), dtype=torch.uint8, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    row_split, block = _ag_v2_split_and_block(width, topk, rows, max_ctas=max_ctas)
    fn = _compile_dep_sc_ag_nvfp4_v2(
        width, topk, ring.world, row_split, block, int(max_ctas), early_pdl
    )
    p0, p1, p2, p3 = ring.peer_ptrs
    fn(
        int(lat_c.data_ptr()),
        int(ids_c.data_ptr()),
        int(w_c.data_ptr()),
        int(out_fp4.data_ptr()),
        int(out_sf.data_ptr()),
        int(out_ids.data_ptr()),
        int(out_w.data_ptr()),
        ring.local_ptr,
        p0,
        p1,
        p2,
        p3,
        ring.ring_state_ptr,
        ring.buf_bytes,
        inv_input_scale.reshape(1),
        rows,
        ring.rank,
    )
    return out_fp4, out_sf, out_ids, out_w


class RubinDepRaggedScAgNvfp4Kernel:
    """Zero-SMEM register-direct multi-CTA 1-hop self-clean RAGGED DEP inline NVFP4 quant + AG.

    Supports both cyclic P2P unicast and hardware NVLS multicast (`use_nvls=True`).
    Lockstep-safe for TB4.1 1M ragged mixed prefill+decode steps (including `own_rows == 0`).
    """

    def __init__(
        self,
        width: int,
        topk: int,
        world: int,
        row_split: int,
        block: int,
        max_ctas: int = 212,
        use_nvls: bool = False,
    ):
        assert width % 256 == 0 and (width // 256) % row_split == 0 and block % 32 == 0
        self.width = width
        self.topk = topk
        self.world = world
        self.row_split = row_split
        self.block = block
        self.max_ctas = max_ctas
        self.use_nvls = use_nvls
        self.fp4_bytes, self.sf_bytes, self.sf_words, self.kw_bytes, self.n_vecs, self.row_ipc_bytes = (
            _ag_row_layout(width, topk)
        )
        self.fp4_vecs = self.fp4_bytes // 16
        self.sf_vecs = width // 256
        self.kw_vecs = (topk + 3) // 4
        self.v_sf0 = self.fp4_vecs
        self.v_id0 = self.v_sf0 + self.sf_vecs
        self.v_w0 = self.v_id0 + self.kw_vecs
        self.sf_per_slice = self.sf_vecs // row_split
        self.fp4_per_slice = self.sf_per_slice * 8
        self.fp4_iters = (self.fp4_per_slice + block - 1) // block
        self.poll_max_0 = self.fp4_per_slice + self.sf_per_slice + 2 * self.kw_vecs
        self.poll_iters = (self.poll_max_0 + block - 1) // block

    @cute.jit
    def __call__(
        self,
        lat_ptr: Int64,
        ids_ptr: Int64,
        w_ptr: Int64,
        out_fp4_ptr: Int64,
        out_sf_ptr: Int64,
        out_ids_ptr: Int64,
        out_w_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        max_rank_rows: Int32,
        inv_scale: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        stream,
    ):
        mx01 = s0 if s0 >= s1 else s1
        mx23 = s2 if s2 >= s3 else s3
        mx = mx01 if mx01 >= mx23 else mx23
        if mx < Int32(1):
            mx = Int32(1)
        total_tasks = mx * Int32(self.row_split)
        grid_x = total_tasks if total_tasks < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            lat_ptr,
            ids_ptr,
            w_ptr,
            out_fp4_ptr,
            out_sf_ptr,
            out_ids_ptr,
            out_w_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            max_rank_rows,
            inv_scale,
            s0,
            s1,
            s2,
            s3,
            rank,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        lat_ptr: Int64,
        ids_ptr: Int64,
        w_ptr: Int64,
        out_fp4_ptr: Int64,
        out_sf_ptr: Int64,
        out_ids_ptr: Int64,
        out_w_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        max_rank_rows: Int32,
        inv_scale: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        sf_scale = Float32(inv_scale[0])
        rcp_sf_scale = act_quant.rcp_approx_ftz(sf_scale)
        rcp_six = act_quant.rcp_approx_ftz(Float32(6.0))

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()
        gstep = _ld_acquire_gpu_u32(ring_state)
        slot = gstep & Int32(NUM_SLOTS - 1)

        peers = (p0, p1, p2, p3)
        sizes = (s0, s1, s2, s3)
        offs = (Int32(0), s0, s0 + s1, s0 + s1 + s2)
        own_rows = Int32(0)
        own_off = Int32(0)
        for q in cutlass.range_constexpr(self.world):
            if q == rank:
                own_rows = sizes[q]
                own_off = offs[q]

        slot_off = Int64(slot) * Int64(buf_bytes)
        peer_stride_bytes = Int64(max_rank_rows) * Int64(self.row_ipc_bytes)
        own_peer_off = Int64(rank) * peer_stride_bytes
        row_lat_bytes = Int64(self.width * 2)
        mc_own_base = p0 + slot_off + own_peer_off

        # Phase 1: quantize & push own `own_rows` to local output and all peers.
        # If own_rows == 0, write a 16-byte ack so all peers still advance in lockstep.
        if own_rows == Int32(0):
            if bidx == Int32(0) and tid == Int32(0):
                if cutlass.const_expr(self.use_nvls):
                    _multimem_st_v4_b32(mc_own_base, Int32(0), Int32(0), Int32(0), Int32(0))
                else:
                    for d in cutlass.range_constexpr(1, self.world):
                        q = (rank + d) % self.world
                        for qi in cutlass.range_constexpr(self.world):
                            if qi == q:
                                _st_v4_volatile(
                                    peers[qi] + slot_off + own_peer_off,
                                    Int32(0),
                                    Int32(0),
                                    Int32(0),
                                    Int32(0),
                                )
        own_tasks = own_rows * Int32(self.row_split)
        for task in cutlass.range(bidx, own_tasks, grid_x, unroll=1):
            row = task // Int32(self.row_split)
            s = task % Int32(self.row_split)
            v0 = s * Int32(self.fp4_per_slice)
            sv0 = s * Int32(self.sf_per_slice)
            own_dst_row = Int64(own_off + row)
            lat_row = lat_ptr + Int64(row) * row_lat_bytes
            fp4_dst = out_fp4_ptr + own_dst_row * Int64(self.fp4_bytes)
            sf_dst = out_sf_ptr + own_dst_row * Int64(self.sf_bytes)
            row_ipc_off = Int64(row) * Int64(self.row_ipc_bytes)

            for it in cutlass.range_constexpr(self.fp4_iters):
                lv = tid + it * self.block
                v = v0 + lv
                p16 = Int32(0)
                if lv < self.fp4_per_slice:
                    w0, w1, sfb0 = _quant_block16(lat_row, v * 2, sf_scale, rcp_sf_scale, rcp_six)
                    w2, w3, sfb1 = _quant_block16(
                        lat_row, v * 2 + 1, sf_scale, rcp_sf_scale, rcp_six
                    )
                    sw0 = _sanitize_u32_fp4(w0)
                    sw1 = _sanitize_u32_fp4(w1)
                    sw2 = _sanitize_u32_fp4(w2)
                    sw3 = _sanitize_u32_fp4(w3)
                    _st_v4_global(fp4_dst + Int64(v) * 16, sw0, sw1, sw2, sw3)
                    v_off = row_ipc_off + Int64(v) * 16
                    if cutlass.const_expr(self.use_nvls):
                        _multimem_st_v4_b32(mc_own_base + v_off, sw0, sw1, sw2, sw3)
                    else:
                        for d in cutlass.range_constexpr(1, self.world):
                            q = (rank + d) % self.world
                            for qi in cutlass.range_constexpr(self.world):
                                if qi == q:
                                    _st_v4_volatile(
                                        peers[qi] + slot_off + own_peer_off + v_off,
                                        sw0,
                                        sw1,
                                        sw2,
                                        sw3,
                                    )
                    p16 = (sfb0 & Int32(0xFF)) | ((sfb1 & Int32(0xFF)) << Int32(8))
                p16_hi = cute.arch.shuffle_sync_down(p16, 1)
                sf32 = p16 | (p16_hi << Int32(16))
                sf_w1 = cute.arch.shuffle_sync_down(sf32, 2)
                sf_w2 = cute.arch.shuffle_sync_down(sf32, 4)
                sf_w3 = cute.arch.shuffle_sync_down(sf32, 6)
                if lv < self.fp4_per_slice:
                    if (lv & Int32(7)) == Int32(0):
                        sv = sv0 + (lv >> Int32(3))
                        ssf0 = _sanitize_u32_fp4(sf32)
                        ssf1 = _sanitize_u32_fp4(sf_w1)
                        ssf2 = _sanitize_u32_fp4(sf_w2)
                        ssf3 = _sanitize_u32_fp4(sf_w3)
                        _st_v4_global(sf_dst + Int64(sv) * 16, ssf0, ssf1, ssf2, ssf3)
                        sv_off = row_ipc_off + Int64(self.v_sf0 + sv) * 16
                        if cutlass.const_expr(self.use_nvls):
                            _multimem_st_v4_b32(mc_own_base + sv_off, ssf0, ssf1, ssf2, ssf3)
                        else:
                            for d in cutlass.range_constexpr(1, self.world):
                                q = (rank + d) % self.world
                                for qi in cutlass.range_constexpr(self.world):
                                    if qi == q:
                                        _st_v4_volatile(
                                            peers[qi] + slot_off + own_peer_off + sv_off,
                                            ssf0,
                                            ssf1,
                                            ssf2,
                                            ssf3,
                                        )

            if s == Int32(0):
                if cutlass.const_expr(self.topk % 4 == 0):
                    if tid < self.kw_vecs:
                        src_kw = Int64(row) * Int64(self.kw_bytes) + Int64(tid) * 16
                        dst_kw = own_dst_row * Int64(self.kw_bytes) + Int64(tid) * 16
                        idv = _ld_v4(ids_ptr + src_kw)
                        wv = _ld_v4(w_ptr + src_kw)
                        ws0 = _sanitize_u32_f32(wv[0])
                        ws1 = _sanitize_u32_f32(wv[1])
                        ws2 = _sanitize_u32_f32(wv[2])
                        ws3 = _sanitize_u32_f32(wv[3])
                        _st_v4_global(out_ids_ptr + dst_kw, idv[0], idv[1], idv[2], idv[3])
                        _st_v4_global(out_w_ptr + dst_kw, ws0, ws1, ws2, ws3)
                        id_off = row_ipc_off + Int64(self.v_id0 + tid) * 16
                        w_off = row_ipc_off + Int64(self.v_w0 + tid) * 16
                        if cutlass.const_expr(self.use_nvls):
                            _multimem_st_v4_b32(
                                mc_own_base + id_off, idv[0], idv[1], idv[2], idv[3]
                            )
                            _multimem_st_v4_b32(mc_own_base + w_off, ws0, ws1, ws2, ws3)
                        else:
                            for d in cutlass.range_constexpr(1, self.world):
                                q = (rank + d) % self.world
                                for qi in cutlass.range_constexpr(self.world):
                                    if qi == q:
                                        _st_v4_volatile(
                                            peers[qi] + slot_off + own_peer_off + id_off,
                                            idv[0],
                                            idv[1],
                                            idv[2],
                                            idv[3],
                                        )
                                        _st_v4_volatile(
                                            peers[qi] + slot_off + own_peer_off + w_off,
                                            ws0,
                                            ws1,
                                            ws2,
                                            ws3,
                                        )
                else:
                    if tid < 32:
                        id_val = Int32(0)
                        ws = Int32(0)
                        if tid < self.topk:
                            src_kw = Int64(row) * Int64(self.kw_bytes) + Int64(tid) * 4
                            dst_kw = own_dst_row * Int64(self.kw_bytes) + Int64(tid) * 4
                            id_val = _ld_u32_global(ids_ptr + src_kw)
                            ws = _sanitize_u32_f32(_ld_u32_global(w_ptr + src_kw))
                            _st_u32_global(out_ids_ptr + dst_kw, id_val)
                            _st_u32_global(out_w_ptr + dst_kw, ws)
                        id1 = cute.arch.shuffle_sync_down(id_val, 1)
                        id2 = cute.arch.shuffle_sync_down(id_val, 2)
                        id3 = cute.arch.shuffle_sync_down(id_val, 3)
                        ws1 = cute.arch.shuffle_sync_down(ws, 1)
                        ws2 = cute.arch.shuffle_sync_down(ws, 2)
                        ws3 = cute.arch.shuffle_sync_down(ws, 3)
                        if (tid & Int32(3)) == Int32(0):
                            kv = tid >> Int32(2)
                            if kv < self.kw_vecs:
                                id_off = row_ipc_off + Int64(self.v_id0 + kv) * 16
                                w_off = row_ipc_off + Int64(self.v_w0 + kv) * 16
                                if cutlass.const_expr(self.use_nvls):
                                    _multimem_st_v4_b32(
                                        mc_own_base + id_off, id_val, id1, id2, id3
                                    )
                                    _multimem_st_v4_b32(mc_own_base + w_off, ws, ws1, ws2, ws3)
                                else:
                                    for d in cutlass.range_constexpr(1, self.world):
                                        q = (rank + d) % self.world
                                        for qi in cutlass.range_constexpr(self.world):
                                            if qi == q:
                                                _st_v4_volatile(
                                                    peers[qi] + slot_off + own_peer_off + id_off,
                                                    id_val,
                                                    id1,
                                                    id2,
                                                    id3,
                                                )
                                                _st_v4_volatile(
                                                    peers[qi] + slot_off + own_peer_off + w_off,
                                                    ws,
                                                    ws1,
                                                    ws2,
                                                    ws3,
                                                )

        # Phase 2: cyclic self-clean 128-bit poll & direct unpack for each peer rank's `sizes[r]` rows.
        local_slot = local_ptr + slot_off
        for d in cutlass.range_constexpr(1, self.world):
            r = (rank + self.world - d) % self.world
            sr = Int32(0)
            off_r = Int32(0)
            for ri in cutlass.range_constexpr(self.world):
                if ri == r:
                    sr = sizes[ri]
                    off_r = offs[ri]
            r_tasks = sr * Int32(self.row_split)
            r_base = local_slot + Int64(r) * peer_stride_bytes
            if sr == Int32(0):
                if bidx == Int32(0) and tid == Int32(0):
                    pw = _ld_volatile_v4(r_base)
                    while _clean4_sentinel(pw[0], pw[1], pw[2], pw[3]) == 0:
                        pw = _ld_volatile_v4(r_base)
                    _st_volatile_v4_sentinel(r_base)
            for task in cutlass.range(bidx, r_tasks, grid_x, unroll=1):
                row = task // Int32(self.row_split)
                s = task % Int32(self.row_split)
                v0 = s * Int32(self.fp4_per_slice)
                sv0 = s * Int32(self.sf_per_slice)
                n_poll = (
                    Int32(self.poll_max_0)
                    if s == Int32(0)
                    else Int32(self.fp4_per_slice + self.sf_per_slice)
                )
                row_ipc_off = Int64(row) * Int64(self.row_ipc_bytes)
                dst_row = Int64(off_r + row)
                for it in cutlass.range_constexpr(self.poll_iters):
                    p = tid + it * self.block
                    if p < n_poll:
                        kind = Int32(0)
                        v_ipc = Int32(0)
                        sub_idx = Int32(0)
                        if p < self.fp4_per_slice:
                            kind = Int32(0)
                            v_ipc = v0 + p
                            sub_idx = v_ipc
                        elif p < self.fp4_per_slice + self.sf_per_slice:
                            kind = Int32(1)
                            sub_idx = sv0 + (p - self.fp4_per_slice)
                            v_ipc = self.v_sf0 + sub_idx
                        elif p < self.fp4_per_slice + self.sf_per_slice + self.kw_vecs:
                            kind = Int32(2)
                            sub_idx = p - (self.fp4_per_slice + self.sf_per_slice)
                            v_ipc = self.v_id0 + sub_idx
                        else:
                            kind = Int32(3)
                            sub_idx = p - (
                                self.fp4_per_slice + self.sf_per_slice + self.kw_vecs
                            )
                            v_ipc = self.v_w0 + sub_idx

                        paddr = r_base + row_ipc_off + Int64(v_ipc) * 16
                        pw = _ld_volatile_v4(paddr)
                        while _clean4_sentinel(pw[0], pw[1], pw[2], pw[3]) == 0:
                            pw = _ld_volatile_v4(paddr)
                        _st_volatile_v4_sentinel(paddr)
                        if kind == Int32(0):
                            _st_v4_global(
                                out_fp4_ptr
                                + dst_row * Int64(self.fp4_bytes)
                                + Int64(sub_idx) * 16,
                                pw[0],
                                pw[1],
                                pw[2],
                                pw[3],
                            )
                        elif kind == Int32(1):
                            _st_v4_global(
                                out_sf_ptr
                                + dst_row * Int64(self.sf_bytes)
                                + Int64(sub_idx) * 16,
                                pw[0],
                                pw[1],
                                pw[2],
                                pw[3],
                            )
                        elif kind == Int32(2):
                            id_base = out_ids_ptr + dst_row * Int64(self.kw_bytes)
                            if cutlass.const_expr(self.topk % 4 == 0):
                                _st_v4_global(
                                    id_base + Int64(sub_idx) * 16,
                                    pw[0],
                                    pw[1],
                                    pw[2],
                                    pw[3],
                                )
                            else:
                                for e in cutlass.range_constexpr(4):
                                    wi = sub_idx * 4 + e
                                    if wi < self.topk:
                                        _st_u32_global(id_base + Int64(wi) * 4, pw[e])
                        else:
                            w_base = out_w_ptr + dst_row * Int64(self.kw_bytes)
                            if cutlass.const_expr(self.topk % 4 == 0):
                                _st_v4_global(
                                    w_base + Int64(sub_idx) * 16,
                                    pw[0],
                                    pw[1],
                                    pw[2],
                                    pw[3],
                                )
                            else:
                                for e in cutlass.range_constexpr(4):
                                    wi = sub_idx * 4 + e
                                    if wi < self.topk:
                                        _st_u32_global(w_base + Int64(wi) * 4, pw[e])

        cute.arch.sync_threads()
        if tid == 0:
            _advance_ring_step(ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL))


RubinDepRaggedScAgNvfp4Kernel.kernel.set_name_prefix(
    RubinDepRaggedScAgNvfp4Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_ragged_sc_ag_nvfp4(
    width: int,
    topk: int,
    world: int,
    row_split: int,
    block: int,
    max_ctas: int,
    use_nvls: bool = False,
):
    kern = RubinDepRaggedScAgNvfp4Kernel(
        width, topk, world, row_split, block, max_ctas, use_nvls=use_nvls
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(1),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def build_rubin_dep_ragged_sc_ag(
    mapping, latent: int, topk: int, max_rank_rows: int, device: torch.device
) -> RubinDepScRing | None:
    """Build 4-slot self-clean NVLS-multicast (preferred) or P2P IPC ring for ragged DEP AG."""
    from ..rubin_tcgen05 import is_sm107

    rank, world = mapping.tp_rank, mapping.tp_size
    if (
        world not in (2, 4)
        or latent % 256 != 0
        or topk <= 0
        or topk > 32
        or max_rank_rows <= 0
        or not is_sm107(device)
    ):
        return None
    cap = min(max_rank_rows, 16384)
    _, _, _, _, _, row_ipc_bytes = _ag_row_layout(latent, topk)
    buf_bytes = world * cap * row_ipc_bytes
    use_nvls = (
        os.environ.get("TLLM_SHORTCUT_RUBIN_RAGGED_NVLS_AG", "1") != "0"
        and not mapping.is_multi_node()
        and world <= mapping.gpus_per_node
    )
    if use_nvls:
        nvls_ring = None
        try:
            from tensorrt_llm._torch.distributed.communicator import Distributed
            from tensorrt_llm._torch.distributed.ops import get_or_scale_allreduce_mnnvl_workspace
            from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer

            mc_buf_bytes = -(-buf_bytes // (1 << 20)) << 20
            comm = get_or_scale_allreduce_mnnvl_workspace(mapping, torch.bfloat16)["comm"]
            handle = McastGPUBuffer(
                NUM_SLOTS * mc_buf_bytes,
                world,
                rank,
                mapping.local_rank,
                mapping.is_multi_node(),
                comm.py2f(),
            )
            uc_buf = handle.get_uc_buffer(
                rank, (NUM_SLOTS * mc_buf_bytes // 4,), torch.uint32, 0
            )
            mc_buf = handle.get_mc_buffer((1,), torch.uint8, 0)
            uc_buf.fill_(AG_SENTINEL)
            torch.cuda.synchronize()
            comm.Barrier()
            ring_state = torch.zeros(2, dtype=torch.int32, device=device)
            nvls_ring = RubinDepScRing(
                rank=rank,
                world=world,
                max_rows=cap,
                buf_bytes=mc_buf_bytes,
                buffers=handle,
                local_ptr=int(uc_buf.data_ptr()),
                peer_ptrs=(int(mc_buf.data_ptr()), 0, 0, 0),
                ring_state=ring_state,
                ring_state_ptr=int(ring_state.data_ptr()),
                sentinel=AG_SENTINEL,
                mc_ptr=int(mc_buf.data_ptr()),
                _keepalive=(handle, uc_buf, mc_buf),
            )
            _compile_dep_ragged_sc_ag_nvfp4(latent, topk, world, 1, 128, 636, use_nvls=True)
        except Exception as error:  # noqa: BLE001
            logger.warning(
                f"Rubin SM107 ragged NVLS multicast DEP AG fallback to P2P "
                f"({type(error).__name__}: {error})"
            )
            nvls_ring = None
        try:
            from tensorrt_llm._torch.distributed.communicator import Distributed

            ok_all = all(Distributed.get(mapping).tp_allgather(nvls_ring is not None))
        except Exception:  # noqa: BLE001
            ok_all = nvls_ring is not None
        if ok_all and nvls_ring is not None:
            logger.info(
                f"Rubin SM107 ragged NVLS multicast DEP{world} AG active "
                f"(rank {rank}, max_rows={cap}, {NUM_SLOTS * nvls_ring.buf_bytes / 1048576:.1f} MiB)"
            )
            return nvls_ring
    try:
        return _build_sc_ring(mapping, cap, buf_bytes, AG_SENTINEL, device)
    except Exception as error:  # noqa: BLE001
        logger.warning(
            f"Rubin SM107 ragged self-clean DEP AG disabled ({type(error).__name__}: {error})"
        )
        return None


def rubin_dep_allgather_ragged_nvfp4(
    latent: torch.Tensor,
    inv_input_scale: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: list[int],
    ring: RubinDepScRing,
    *,
    max_ctas: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """V2 zero-SMEM multi-CTA 1-hop self-clean ragged DEP inline NVFP4 quant + AllGather."""
    own_rows, width = latent.shape
    topk = ids.shape[1]
    assert width % 256 == 0 and own_rows == sizes[ring.rank] and max(sizes) <= ring.max_rows
    total_rows = sum(sizes)
    s0 = int(sizes[0])
    s1 = int(sizes[1])
    s2 = int(sizes[2]) if ring.world > 2 else 0
    s3 = int(sizes[3]) if ring.world > 3 else 0
    dev = latent.device
    lat_c = latent.contiguous()
    ids_c = ids.contiguous()
    w_c = weights.contiguous()
    out_fp4 = torch.empty((total_rows, width // 2), dtype=torch.uint8, device=dev)
    out_sf = torch.empty((total_rows * (width // 16),), dtype=torch.uint8, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    use_nvls = ring.mc_ptr != 0
    eff_ctas = (636 if use_nvls else 424) if max_ctas is None else int(max_ctas)
    row_split, block = _ag_v2_split_and_block(width, topk, max(sizes), max_ctas=eff_ctas)
    fn = _compile_dep_ragged_sc_ag_nvfp4(
        width, topk, ring.world, row_split, block, eff_ctas, use_nvls=use_nvls
    )
    p0, p1, p2, p3 = ring.peer_ptrs
    fn(
        int(lat_c.data_ptr()) if own_rows > 0 else 0,
        int(ids_c.data_ptr()) if own_rows > 0 else 0,
        int(w_c.data_ptr()) if own_rows > 0 else 0,
        int(out_fp4.data_ptr()),
        int(out_sf.data_ptr()),
        int(out_ids.data_ptr()),
        int(out_w.data_ptr()),
        ring.local_ptr,
        ring.mc_ptr if use_nvls else p0,
        p1,
        p2,
        p3,
        ring.ring_state_ptr,
        ring.buf_bytes,
        ring.max_rows,
        inv_input_scale.reshape(1),
        s0,
        s1,
        s2,
        s3,
        ring.rank,
    )
    return out_fp4, out_sf, out_ids, out_w


# ---------------------------------------------------------------------------
# Kernel 6: Hardware NVLS multimem.ld_reduce Ragged DEP RS + RMSNorm (+ quant)
# ---------------------------------------------------------------------------


NUM_NVLS_RS_SLOTS = 2


def _unpack4_f32(res, loc, ip):
    out = []
    for idx in range(4):
        out.append(Float32(llvm.extractvalue(T.f32(), res, [idx], loc=loc, ip=ip)))
    return tuple(out)


def _unpack4_i32(res, loc, ip):
    return tuple(
        Int32(llvm.extractvalue(T.i32(), res, [idx], loc=loc, ip=ip)) for idx in range(4)
    )


@dsl_user_op
def _multimem_ld_reduce_v4_f32(addr, *, loc=None, ip=None):
    struct_ty = llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()])
    res = _asm(
        struct_ty,
        [_lv(addr, loc, ip)],
        "multimem.ld_reduce.weak.global.add.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _unpack4_f32(res, loc, ip)


@dsl_user_op
def _multimem_ld_reduce_v4_bf16x2_acc_f32(addr, *, loc=None, ip=None):
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = _asm(
        struct_ty,
        [_lv(addr, loc, ip)],
        "multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _unpack4_i32(res, loc, ip)


@dsl_user_op
def _multimem_red_release_sys_add_u32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip), _iv(val, loc, ip)],
        "multimem.red.release.sys.global.add.u32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_sys_u32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc, ip)],
            "ld.acquire.sys.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_acq_rel_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _atom_acq_rel_gpu_add_u32(addr, val, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc, ip), _iv(val, loc, ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_release_gpu_u32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip), _iv(val, loc, ip)],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v2_global(addr, w0, w1, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip), _iv(w0, loc, ip), _iv(w1, loc, ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pack_f32x2_bf16_raw(w_lo, w_hi, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w_lo, loc, ip), _iv(w_hi, loc, ip)],
            "{\n.reg .f32 f0, f1;\nmov.b32 f0, $1;\nmov.b32 f1, $2;\n"
            "cvt.rn.bf16x2.f32 $0, f1, f0;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dataclass(frozen=True)
class RubinDepNvlsRsRing:
    """2-slot NVLS multicast ring with in-buffer sys-scope flags for hardware multimem.ld_reduce RS."""

    rank: int
    world: int
    max_total_rows: int
    slot_bytes: int
    flag_off: int
    wire_bf16: bool
    uc_ptr: int
    mc_ptr: int
    ring_state: torch.Tensor
    ring_state_ptr: int
    _keepalive: Any = None


class RubinDepRaggedNvlsRsRmsNormKernel:
    """2-slot hardware NVLS `multimem.ld_reduce` ragged DEP2/DEP4 RS + RMSNorm (+ inline quant).

    Eliminates 3x unicast P2P pushes, per-vector sentinel polling, and self-clean stores:
      1. All CTAs copy local `mixed[0..total_rows)` into `uc_buf[slot]` (skipped when `zero_copy`).
      2. Single GPU-wide arrival + 1-word `multimem.red.release.sys` barrier per GPU.
      3. Only `own_rows` are reduced directly in NVLink 6 switch fabric via `multimem.ld_reduce`
         (`v4.f32` full FP32 or `v2.bf16x2.acc::f32` half-bandwidth), fused with RMSNorm + quant.
      4. Single `multimem.red.release.sys` done signal releases `slot` for 2-slot pipelined reuse.
    """

    def __init__(
        self,
        width: int,
        world: int,
        block: int,
        max_ctas: int = 424,
        quant: int = act_quant.NONE,
        wire_bf16: bool = False,
        zero_copy: bool = False,
    ):
        self.width = width
        self.world = world
        self.block = block
        self.max_ctas = max_ctas
        self.quant = quant
        self.wire_bf16 = bool(wire_bf16)
        self.zero_copy = bool(zero_copy)
        self.vectors = width // VECTOR
        self.vec8 = width // 8
        self.iters = (self.vectors + block - 1) // block
        self.iters8 = (self.vec8 + block - 1) // block
        self.src_row_bytes = width * 4
        self.buf_row_bytes = width * (2 if self.wire_bf16 else 4)
        self.padded_cols = act_quant.padded_scale_cols(width)

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        uc_ptr: Int64,
        mc_ptr: Int64,
        ring_state: Int64,
        slot_bytes: Int64,
        flag_off: Int64,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
        stream,
    ):
        total = s0 + s1 + s2 + s3
        copy_rows = total if total > Int32(0) else Int32(1)
        copy_grid = copy_rows if copy_rows < Int32(self.max_ctas) else Int32(self.max_ctas)
        if cutlass.const_expr(self.zero_copy):
            copy_grid = Int32(1)
        self.copy_kernel(
            src_ptr,
            uc_ptr,
            mc_ptr,
            ring_state,
            slot_bytes,
            flag_off,
            total,
        ).launch(grid=(copy_grid, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=False)

        own_rows = Int32(0)
        if rank == Int32(0):
            own_rows = s0
        elif rank == Int32(1):
            own_rows = s1
        elif rank == Int32(2):
            own_rows = s2
        else:
            own_rows = s3
        red_rows = own_rows if own_rows > Int32(0) else Int32(1)
        red_grid = red_rows if red_rows < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            uc_ptr,
            mc_ptr,
            ring_state,
            slot_bytes,
            flag_off,
            weight,
            out,
            q_scale,
            q_data,
            q_sf,
            s0,
            s1,
            s2,
            s3,
            rank,
            factor,
            eps,
        ).launch(grid=(red_grid, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def copy_kernel(
        self,
        src_ptr: Int64,
        uc_ptr: Int64,
        mc_ptr: Int64,
        ring_state: Int64,
        slot_bytes: Int64,
        flag_off: Int64,
        total_rows: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
        meta = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        if tid == 0:
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(1)
            meta[2] = (gstep >> Int32(1)) + Int32(1)
        cute.arch.sync_threads()
        slot = meta[1]
        gen = meta[2]

        slot_off = Int64(slot) * slot_bytes
        uc_slot = uc_ptr + slot_off
        mc_ready_ptr = mc_ptr + flag_off + Int64(slot) * 4
        uc_done_ptr = uc_ptr + flag_off + Int64(64) + Int64(slot) * 4

        # Wait for all ranks to finish previous generation on `slot` (0 intra-GPU barrier).
        if gen > Int32(1):
            if tid == 0:
                need_done = Int32(self.world) * (gen - Int32(1))
                while _ld_acquire_sys_u32(uc_done_ptr) < need_done:
                    pass
            cute.arch.sync_threads()

        if cutlass.const_expr(not self.zero_copy):
            for row in cutlass.range(bidx, total_rows, grid_x, unroll=1):
                src_row = src_ptr + Int64(row) * Int64(self.src_row_bytes)
                dst_row = uc_slot + Int64(row) * Int64(self.buf_row_bytes)
                if cutlass.const_expr(self.wire_bf16):
                    for it8 in cutlass.range_constexpr(self.iters8):
                        j8 = tid + it8 * self.block
                        if j8 < self.vec8:
                            wa = _ld_v4(src_row + Int64(j8) * 32)
                            wb = _ld_v4(src_row + Int64(j8) * 32 + Int64(16))
                            p0 = _pack_f32x2_bf16_raw(wa[0], wa[1])
                            p1 = _pack_f32x2_bf16_raw(wa[2], wa[3])
                            p2 = _pack_f32x2_bf16_raw(wb[0], wb[1])
                            p3 = _pack_f32x2_bf16_raw(wb[2], wb[3])
                            _st_v4_global(dst_row + Int64(j8) * 16, p0, p1, p2, p3)
                else:
                    for it in cutlass.range_constexpr(self.iters):
                        j = tid + it * self.block
                        if j < self.vectors:
                            w = _ld_v4(src_row + Int64(j) * 16)
                            _st_v4_global(dst_row + Int64(j) * 16, w[0], w[1], w[2], w[3])

        cute.arch.sync_threads()
        if tid == 0:
            _fence_acq_rel_sys()
            ticket1 = _atom_acq_rel_gpu_add_u32(ring_state + Int64(4), Int32(1))
            if ticket1 == grid_x - Int32(1):
                _st_u32_global(ring_state + Int64(4), Int32(0))
                _multimem_red_release_sys_add_u32(mc_ready_ptr, Int32(1))

    @cute.kernel
    def kernel(
        self,
        uc_ptr: Int64,
        mc_ptr: Int64,
        ring_state: Int64,
        slot_bytes: Int64,
        flag_off: Int64,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
        partial = smem.allocate_tensor(Float32, cute.make_layout((self.block,)), byte_alignment=16)
        meta = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        scale_s = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=16)

        w_vecs = cute.zipped_divide(weight, (VECTOR,))
        w_frags = []
        if cutlass.const_expr(self.wire_bf16):
            for it8 in cutlass.range_constexpr(self.iters8):
                j8 = tid + it8 * self.block
                wf0 = cute.make_rmem_tensor((VECTOR,), BFloat16)
                wf1 = cute.make_rmem_tensor((VECTOR,), BFloat16)
                if j8 < self.vec8:
                    cute.autovec_copy(w_vecs[(None, j8 * 2)], wf0)
                    cute.autovec_copy(w_vecs[(None, j8 * 2 + 1)], wf1)
                w_frags.append((wf0, wf1))
        else:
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

        if tid == 0:
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(1)
            meta[2] = (gstep >> Int32(1)) + Int32(1)
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]
        gen = meta[2]

        slot_off = Int64(slot) * slot_bytes
        mc_slot = mc_ptr + slot_off
        uc_ready_ptr = uc_ptr + flag_off + Int64(slot) * 4
        mc_done_ptr = mc_ptr + flag_off + Int64(64) + Int64(slot) * 4

        # Wait for all ranks' copy_kernel to arrive (0 intra-GPU barrier, 2-stream deadlock-free).
        if tid == 0:
            need_ready = Int32(self.world) * gen
            while _ld_acquire_sys_u32(uc_ready_ptr) < need_ready:
                pass
        cute.arch.sync_threads()

        sizes = (s0, s1, s2, s3)
        offs = (Int32(0), s0, s0 + s1, s0 + s1 + s2)
        own_rows = Int32(0)
        own_off = Int32(0)
        for r in cutlass.range_constexpr(self.world):
            if r == rank:
                own_rows = sizes[r]
                own_off = offs[r]

        # Step 2: hardware NVLS multimem.ld_reduce ONLY over `own_rows`, fused with RMSNorm + quant.
        for row in cutlass.range(bidx, own_rows, grid_x, unroll=1):
            grow = own_off + row
            mc_row = mc_slot + Int64(grow) * Int64(self.buf_row_bytes)
            acc_sq = cute.make_rmem_tensor((VECTOR,), Float32)
            acc_sq.fill(0.0)
            if cutlass.const_expr(self.wire_bf16):
                kept = []
                for it8 in cutlass.range_constexpr(self.iters8):
                    j8 = tid + it8 * self.block
                    v0 = cute.make_rmem_tensor((VECTOR,), Float32)
                    v1 = cute.make_rmem_tensor((VECTOR,), Float32)
                    v0.fill(0.0)
                    v1.fill(0.0)
                    if j8 < self.vec8:
                        b0, b1, b2, b3 = _multimem_ld_reduce_v4_bf16x2_acc_f32(
                            mc_row + Int64(j8) * 16
                        )
                        f0, f1 = _unpack_bf16x2(b0)
                        f2, f3 = _unpack_bf16x2(b1)
                        f4, f5 = _unpack_bf16x2(b2)
                        f6, f7 = _unpack_bf16x2(b3)
                        v0[0], v0[1], v0[2], v0[3] = f0, f1, f2, f3
                        v1[0], v1[1], v1[2], v1[3] = f4, f5, f6, f7
                        accumulate_squares(acc_sq, v0)
                        accumulate_squares(acc_sq, v1)
                    kept.append((v0, v1))

                row_sum = aten_block_sum(combine_lanes(acc_sq), partial, tid, self.block, self.block)
                if tid == 0:
                    scale_s[0] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
                cute.arch.sync_threads()
                inv = scale_s[0]

                o_vecs = cute.zipped_divide(out[row, None], (VECTOR,))
                for it8 in cutlass.range_constexpr(self.iters8):
                    j8 = tid + it8 * self.block
                    res0 = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    res1 = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    res0.fill(0.0)
                    res1.fill(0.0)
                    if j8 < self.vec8:
                        normalize_into(res0, kept[it8][0].load(), inv, w_vecs, j8 * 2, w_frags[it8][0])
                        normalize_into(
                            res1, kept[it8][1].load(), inv, w_vecs, j8 * 2 + 1, w_frags[it8][1]
                        )
                        cute.autovec_copy(res0, o_vecs[(None, j8 * 2)])
                        cute.autovec_copy(res1, o_vecs[(None, j8 * 2 + 1)])
                    if cutlass.const_expr(self.quant != act_quant.NONE):
                        qf0 = cute.make_rmem_tensor((VECTOR,), Float32)
                        qf1 = cute.make_rmem_tensor((VECTOR,), Float32)
                        qf0.store(res0.load().to(Float32))
                        qf1.store(res1.load().to(Float32))
                        if cutlass.const_expr(self.quant == act_quant.FP8):
                            c0 = act_quant.e4m3x4(qf0[0], qf0[1], qf0[2], qf0[3], qc.factor)
                            c1 = act_quant.e4m3x4(qf1[0], qf1[1], qf1[2], qf1[3], qc.factor)
                            if j8 < self.vec8:
                                act_quant.store_codes(self.quant, q_data, row, j8 * 2, c0)
                                act_quant.store_codes(self.quant, q_data, row, j8 * 2 + 1, c1)
                        else:
                            m0 = act_quant.abs_max4(qf0[0], qf0[1], qf0[2], qf0[3])
                            m1 = act_quant.abs_max4(qf1[0], qf1[1], qf1[2], qf1[3])
                            vmax = act_quant.max_f32(m0, m1)
                            vmax = act_quant.max_f32(
                                vmax, cute.arch.shuffle_sync_bfly(vmax, offset=1)
                            )
                            byte, out_scale = act_quant.nvfp4_block_scale(
                                vmax, qc.sf_scale, qc.rcp_sf_scale, qc.rcp_six
                            )
                            c0 = act_quant.e2m1x4(qf0[0], qf0[1], qf0[2], qf0[3], out_scale)
                            c1 = act_quant.e2m1x4(qf1[0], qf1[1], qf1[2], qf1[3], out_scale)
                            if j8 < self.vec8:
                                act_quant.store_codes(self.quant, q_data, row, j8 * 2, c0)
                                act_quant.store_codes(self.quant, q_data, row, j8 * 2 + 1, c1)
                                if j8 % 2 == 0:
                                    act_quant.store_scale(
                                        q_sf, row, j8 * 2, self.padded_cols, byte
                                    )
                cute.arch.sync_threads()
            else:
                kept = []
                for it in cutlass.range_constexpr(self.iters):
                    j = tid + it * self.block
                    vals = cute.make_rmem_tensor((VECTOR,), Float32)
                    vals.fill(0.0)
                    if j < self.vectors:
                        f0, f1, f2, f3 = _multimem_ld_reduce_v4_f32(mc_row + Int64(j) * 16)
                        vals[0] = _round_f32_bf16_f32(f0)
                        vals[1] = _round_f32_bf16_f32(f1)
                        vals[2] = _round_f32_bf16_f32(f2)
                        vals[3] = _round_f32_bf16_f32(f3)
                        accumulate_squares(acc_sq, vals)
                    kept.append(vals)

                row_sum = aten_block_sum(combine_lanes(acc_sq), partial, tid, self.block, self.block)
                if tid == 0:
                    scale_s[0] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
                cute.arch.sync_threads()
                inv = scale_s[0]

                o_vecs = cute.zipped_divide(out[row, None], (VECTOR,))
                for it in cutlass.range_constexpr(self.iters):
                    j = tid + it * self.block
                    res = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    res.fill(0.0)
                    if j < self.vectors:
                        normalize_into(res, kept[it].load(), inv, w_vecs, j, w_frags[it])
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
            if own_rows > Int32(0):
                act_quant.zero_scale_pad(
                    q_sf, own_rows, self.padded_cols, bidx * self.block + tid, grid_x * self.block
                )
        cute.arch.sync_threads()

        # Step 3: signal NVLS done so peers may reuse `slot` on gen+1, and advance local gstep.
        if tid == 0:
            _fence_acq_rel_sys()
            ticket2 = _atom_acq_rel_gpu_add_u32(ring_state + Int64(20), Int32(1))
            if ticket2 == grid_x - Int32(1):
                _st_u32_global(ring_state + Int64(20), Int32(0))
                _st_release_gpu_u32(ring_state, gstep + Int32(1))
                _multimem_red_release_sys_add_u32(mc_done_ptr, Int32(1))
                if cutlass.const_expr(ENABLE_PDL):
                    _gdc_launch()


RubinDepRaggedNvlsRsRmsNormKernel.copy_kernel.set_name_prefix(
    RubinDepRaggedNvlsRsRmsNormKernel.__name__ + "Copy",
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
RubinDepRaggedNvlsRsRmsNormKernel.kernel.set_name_prefix(
    RubinDepRaggedNvlsRsRmsNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_ragged_nvls_rs_rmsnorm(
    width: int,
    world: int,
    block: int,
    max_ctas: int,
    quant: int,
    wire_bf16: bool,
    zero_copy: bool = False,
):
    rows, w = cute.sym_int(), cute.sym_int(divisibility=VECTOR)
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinDepRaggedNvlsRsRmsNormKernel(
        width, world, block, max_ctas, quant, wire_bf16=wire_bf16, zero_copy=zero_copy
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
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
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def build_rubin_dep_ragged_nvls_rs(
    mapping,
    latent: int,
    max_total_rows: int,
    device: torch.device,
    *,
    wire_bf16: bool = False,
) -> RubinDepNvlsRsRing | None:
    """Build 2-slot NVLS multicast ring for hardware `multimem.ld_reduce` ragged DEP RS+RMSNorm."""
    from ..rubin_tcgen05 import is_sm107

    rank, world = mapping.tp_rank, mapping.tp_size
    if (
        world not in (2, 4)
        or latent % 64 != 0
        or max_total_rows <= 0
        or mapping.is_multi_node()
        or world > mapping.gpus_per_node
        or not is_sm107(device)
    ):
        return None
    elem_bytes = 2 if wire_bf16 else 4
    raw_slot_bytes = max_total_rows * latent * elem_bytes
    slot_bytes = -(-raw_slot_bytes // (1 << 20)) << 20
    flag_off = NUM_NVLS_RS_SLOTS * slot_bytes
    total_bytes = flag_off + (1 << 20)
    ring = None
    try:
        from tensorrt_llm._torch.distributed.ops import get_or_scale_allreduce_mnnvl_workspace
        from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer

        comm = get_or_scale_allreduce_mnnvl_workspace(mapping, torch.bfloat16)["comm"]
        handle = McastGPUBuffer(
            total_bytes,
            world,
            rank,
            mapping.local_rank,
            mapping.is_multi_node(),
            comm.py2f(),
        )
        uc_buf = handle.get_uc_buffer(rank, (total_bytes // 4,), torch.uint32, 0)
        mc_buf = handle.get_mc_buffer((1,), torch.uint8, 0)
        uc_buf.zero_()
        torch.cuda.synchronize()
        comm.Barrier()
        ring_state = torch.zeros(8, dtype=torch.int32, device=device)
        ring = RubinDepNvlsRsRing(
            rank=rank,
            world=world,
            max_total_rows=max_total_rows,
            slot_bytes=slot_bytes,
            flag_off=flag_off,
            wire_bf16=wire_bf16,
            uc_ptr=int(uc_buf.data_ptr()),
            mc_ptr=int(mc_buf.data_ptr()),
            ring_state=ring_state,
            ring_state_ptr=int(ring_state.data_ptr()),
            _keepalive=(handle, uc_buf, mc_buf),
        )
    except Exception as error:  # noqa: BLE001
        logger.warning(
            f"Rubin SM107 ragged NVLS ld_reduce RS disabled ({type(error).__name__}: {error})"
        )
        ring = None
    try:
        from tensorrt_llm._torch.distributed.communicator import Distributed

        ok_all = all(Distributed.get(mapping).tp_allgather(ring is not None))
    except Exception:  # noqa: BLE001
        ok_all = ring is not None
    if ok_all and ring is not None:
        mode = "bf16_acc_f32" if wire_bf16 else "fp32"
        logger.info(
            f"Rubin SM107 ragged NVLS ld_reduce DEP{world} RS active "
            f"(rank {rank}, mode={mode}, max_total_rows={max_total_rows}, "
            f"{total_bytes / 1048576:.1f} MiB)"
        )
        return ring
    return None


def rubin_dep_rs_ragged_nvls_rmsnorm(
    mixed: torch.Tensor,
    sizes: list[int],
    weight: torch.Tensor,
    eps: float,
    ring: RubinDepNvlsRsRing,
    *,
    plan: Any = None,
    max_ctas: int = 424,
    block: int = 128,
    zero_copy: bool = False,
) -> torch.Tensor:
    """Hardware NVLS `multimem.ld_reduce` ragged DEP2/DEP4 RS + RMSNorm (+ optional FP8/NVFP4)."""
    total_rows, width = mixed.shape
    assert total_rows == sum(sizes) and total_rows <= ring.max_total_rows and width % 64 == 0
    own_rows = int(sizes[ring.rank])
    s0 = int(sizes[0])
    s1 = int(sizes[1])
    s2 = int(sizes[2]) if ring.world > 2 else 0
    s3 = int(sizes[3]) if ring.world > 3 else 0
    dev = mixed.device
    xc = mixed.contiguous()
    out = torch.empty((own_rows, width), dtype=weight.dtype, device=dev)
    if own_rows > 0:
        qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(plan, own_rows, width, out)
        out_arg = out
    else:
        dummy = torch.empty((1, width), dtype=weight.dtype, device=dev)
        qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(None, 1, width, dummy)
        out_arg = dummy
    fn = _compile_dep_ragged_nvls_rs_rmsnorm(
        width,
        ring.world,
        block,
        int(max_ctas),
        qkind,
        ring.wire_bf16,
        zero_copy=zero_copy,
    )
    fn(
        int(xc.data_ptr()) if total_rows > 0 else 0,
        ring.uc_ptr,
        ring.mc_ptr,
        ring.ring_state_ptr,
        ring.slot_bytes,
        ring.flag_off,
        weight.contiguous(),
        out_arg,
        q_scale,
        q_data,
        q_sf,
        s0,
        s1,
        s2,
        s3,
        ring.rank,
        mean_factor(max(own_rows, 1), width),
        float(eps),
    )
    if qbuf is not None:
        act_quant.attach(out, qbuf)
    return out
