# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) CuTe DSL LDG.E.128 vectorized MXFP8 GEMV & Pair-Grid MoE GEMV.

Each warp (32 lanes) computes 1 output row n across K in 512-element sweeps:
  - Each lane issues 1 coalesced 128-bit load (16 E4M3 weights = half a 32-elem MXFP8 block)
    plus 1 UE8M0 scale byte shared by adjacent lanes (2j, 2j+1) -> 100% HBM3e cache-line efficiency.
  - Native Hopper PTX `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` decodes 16 weights in 8 hardware ops
    with zero shared memory and zero register spills, targeting 3.8-4.3 TB/s on H200 HBM3e.
"""

from __future__ import annotations

import functools
import torch

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.runtime import from_dlpack


@dsl_user_op
def _ld_u32x4(addr: Int64, *, loc=None, ip=None):
    """Coalesced 128-bit global load returning four Uint32 words."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    w0 = Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip))
    w1 = Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip))
    w2 = Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip))
    w3 = Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip))
    return w0, w1, w2, w3


@dsl_user_op
def _dot4_e4m3_bf16x4(w_u32: Uint32, x01_u32: Uint32, x23_u32: Uint32, acc: Float32, *, loc=None, ip=None) -> Float32:
    """Fused dot of 4 packed E4M3 weights (w_u32) with 4 packed BF16 activations (x01, x23) -> acc."""
    out = llvm.inline_asm(
        T.f32(),
        [
            Uint32(w_u32).ir_value(loc=loc, ip=ip),
            Uint32(x01_u32).ir_value(loc=loc, ip=ip),
            Uint32(x23_u32).ir_value(loc=loc, ip=ip),
            Float32(acc).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b16 lo16, hi16;
            .reg .b32 h01, h23;
            .reg .f16 f0, f1, f2, f3;
            .reg .f32 w0, w1, w2, w3;
            .reg .b32 xb0, xb1, xb2, xb3;
            .reg .f32 xf0, xf1, xf2, xf3;
            mov.b32 {lo16, hi16}, $1;
            cvt.rn.f16x2.e4m3x2 h01, lo16;
            cvt.rn.f16x2.e4m3x2 h23, hi16;
            mov.b32 {f0, f1}, h01;
            mov.b32 {f2, f3}, h23;
            cvt.f32.f16 w0, f0;
            cvt.f32.f16 w1, f1;
            cvt.f32.f16 w2, f2;
            cvt.f32.f16 w3, f3;
            shl.b32 xb0, $2, 16;
            and.b32 xb1, $2, 0xffff0000;
            shl.b32 xb2, $3, 16;
            and.b32 xb3, $3, 0xffff0000;
            mov.b32 xf0, xb0;
            mov.b32 xf1, xb1;
            mov.b32 xf2, xb2;
            mov.b32 xf3, xb3;
            fma.rn.f32 $0, w0, xf0, $4;
            fma.rn.f32 $0, w1, xf1, $0;
            fma.rn.f32 $0, w2, xf2, $0;
            fma.rn.f32 $0, w3, xf3, $0;
        }""",
        "=f,r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(out)


@dsl_user_op
def _ue8m0_byte_to_f32(sb: Int32, *, loc=None, ip=None) -> Float32:
    """Exact IEEE-754 float32 power-of-two decode of UE8M0 scale byte."""
    out = llvm.inline_asm(
        T.f32(),
        [Int32(sb).ir_value(loc=loc, ip=ip)],
        """{
            .reg .pred p0, p255;
            .reg .b32 e, bits;
            and.b32 e, $1, 255;
            setp.eq.u32 p0, e, 0;
            setp.eq.u32 p255, e, 255;
            shl.b32 bits, e, 23;
            selp.b32 bits, 0x00400000, bits, p0;
            selp.b32 bits, 0x7fc00000, bits, p255;
            mov.b32 $0, bits;
        }""",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(out)


@dsl_user_op
def _ld_u8(addr: Int64, *, loc=None, ip=None) -> Int32:
    out = llvm.inline_asm(
        T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.u8 $0, [$1];",
        "=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


@dsl_user_op
def _tanh_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atomic_add_f32(addr: Int64, val: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        asm_string="red.global.add.f32 [$0], $1;",
        constraints="l,f",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_bf16(addr: Int64, val: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        asm_string="{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; st.global.u16 [$0], b; }",
        constraints="l,f",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32_round_bf16(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; cvt.f32.bf16 $0, b; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class Mxfp8DenseGemvSm90Kernel:
    """2-stage software-pipelined warp-per-row LDG.E.128 MXFP8 Dense GEMV for M in {1, 2, 3, 4}."""

    def __init__(self, m_static: int, k_dim: int, warps_per_cta: int = 8):
        assert m_static in (1, 2, 3, 4)
        assert k_dim % 32 == 0
        self.m_static = m_static
        self.k_dim = k_dim
        self.warps_per_cta = warps_per_cta
        self.threads = warps_per_cta * 32

    @cute.jit
    def __call__(
        self,
        x_addr: Int64,
        w_addr: Int64,
        s_addr: Int64,
        out_addr: Int64,
        n_dim: Int32,
        x_stride_bytes: Int64,
        w_stride_bytes: Int64,
        s_stride_bytes: Int64,
        out_stride_bytes: Int64,
        stream,
    ):
        grid_n = (n_dim + self.warps_per_cta - 1) // self.warps_per_cta
        self.kernel(
            x_addr, w_addr, s_addr, out_addr,
            n_dim, x_stride_bytes, w_stride_bytes, s_stride_bytes, out_stride_bytes,
        ).launch(grid=[grid_n, 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        w_addr: Int64,
        s_addr: Int64,
        out_addr: Int64,
        n_dim: Int32,
        x_stride_bytes: Int64,
        w_stride_bytes: Int64,
        s_stride_bytes: Int64,
        out_stride_bytes: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_id = tidx >> 5
        lane = tidx & 31
        n = bidx * self.warps_per_cta + warp_id
        if n < n_dim:
            n64 = Int64(n)
            w_row = w_addr + n64 * w_stride_bytes
            s_row = s_addr + n64 * s_stride_bytes

            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)

            # 2-stage unrolled 1024-elem sweeps keep 2x LDG.E.128 in flight per lane
            k_full = (self.k_dim // 1024) * 1024
            for kbase in cutlass.range_constexpr(0, k_full, 1024):
                ka = Int64(kbase + lane * 16)
                kb = Int64(kbase + 512 + lane * 16)
                wa0, wa1, wa2, wa3 = _ld_u32x4(w_row + ka)
                wb0, wb1, wb2, wb3 = _ld_u32x4(w_row + kb)
                sfa = _ue8m0_byte_to_f32(_ld_u8(s_row + Int64((kbase + lane * 16) >> 5)))
                sfb = _ue8m0_byte_to_f32(_ld_u8(s_row + Int64((kbase + 512 + lane * 16) >> 5)))

                xa0, xa1, xa2, xa3 = _ld_u32x4(x_addr + ka * Int64(2))
                xa4, xa5, xa6, xa7 = _ld_u32x4(x_addr + ka * Int64(2) + Int64(16))
                xb0, xb1, xb2, xb3 = _ld_u32x4(x_addr + kb * Int64(2))
                xb4, xb5, xb6, xb7 = _ld_u32x4(x_addr + kb * Int64(2) + Int64(16))
                pa = _dot4_e4m3_bf16x4(wa3, xa6, xa7, _dot4_e4m3_bf16x4(wa2, xa4, xa5, _dot4_e4m3_bf16x4(wa1, xa2, xa3, _dot4_e4m3_bf16x4(wa0, xa0, xa1, Float32(0.0)))))
                pb = _dot4_e4m3_bf16x4(wb3, xb6, xb7, _dot4_e4m3_bf16x4(wb2, xb4, xb5, _dot4_e4m3_bf16x4(wb1, xb2, xb3, _dot4_e4m3_bf16x4(wb0, xb0, xb1, Float32(0.0)))))
                acc0 = acc0 + pa * sfa + pb * sfb

                if cutlass.const_expr(self.m_static >= 2):
                    x1 = x_addr + x_stride_bytes
                    xa0, xa1, xa2, xa3 = _ld_u32x4(x1 + ka * Int64(2))
                    xa4, xa5, xa6, xa7 = _ld_u32x4(x1 + ka * Int64(2) + Int64(16))
                    xb0, xb1, xb2, xb3 = _ld_u32x4(x1 + kb * Int64(2))
                    xb4, xb5, xb6, xb7 = _ld_u32x4(x1 + kb * Int64(2) + Int64(16))
                    pa = _dot4_e4m3_bf16x4(wa3, xa6, xa7, _dot4_e4m3_bf16x4(wa2, xa4, xa5, _dot4_e4m3_bf16x4(wa1, xa2, xa3, _dot4_e4m3_bf16x4(wa0, xa0, xa1, Float32(0.0)))))
                    pb = _dot4_e4m3_bf16x4(wb3, xb6, xb7, _dot4_e4m3_bf16x4(wb2, xb4, xb5, _dot4_e4m3_bf16x4(wb1, xb2, xb3, _dot4_e4m3_bf16x4(wb0, xb0, xb1, Float32(0.0)))))
                    acc1 = acc1 + pa * sfa + pb * sfb

                if cutlass.const_expr(self.m_static >= 3):
                    x2 = x_addr + x_stride_bytes * Int64(2)
                    xa0, xa1, xa2, xa3 = _ld_u32x4(x2 + ka * Int64(2))
                    xa4, xa5, xa6, xa7 = _ld_u32x4(x2 + ka * Int64(2) + Int64(16))
                    xb0, xb1, xb2, xb3 = _ld_u32x4(x2 + kb * Int64(2))
                    xb4, xb5, xb6, xb7 = _ld_u32x4(x2 + kb * Int64(2) + Int64(16))
                    pa = _dot4_e4m3_bf16x4(wa3, xa6, xa7, _dot4_e4m3_bf16x4(wa2, xa4, xa5, _dot4_e4m3_bf16x4(wa1, xa2, xa3, _dot4_e4m3_bf16x4(wa0, xa0, xa1, Float32(0.0)))))
                    pb = _dot4_e4m3_bf16x4(wb3, xb6, xb7, _dot4_e4m3_bf16x4(wb2, xb4, xb5, _dot4_e4m3_bf16x4(wb1, xb2, xb3, _dot4_e4m3_bf16x4(wb0, xb0, xb1, Float32(0.0)))))
                    acc2 = acc2 + pa * sfa + pb * sfb

                if cutlass.const_expr(self.m_static >= 4):
                    x3 = x_addr + x_stride_bytes * Int64(3)
                    xa0, xa1, xa2, xa3 = _ld_u32x4(x3 + ka * Int64(2))
                    xa4, xa5, xa6, xa7 = _ld_u32x4(x3 + ka * Int64(2) + Int64(16))
                    xb0, xb1, xb2, xb3 = _ld_u32x4(x3 + kb * Int64(2))
                    xb4, xb5, xb6, xb7 = _ld_u32x4(x3 + kb * Int64(2) + Int64(16))
                    pa = _dot4_e4m3_bf16x4(wa3, xa6, xa7, _dot4_e4m3_bf16x4(wa2, xa4, xa5, _dot4_e4m3_bf16x4(wa1, xa2, xa3, _dot4_e4m3_bf16x4(wa0, xa0, xa1, Float32(0.0)))))
                    pb = _dot4_e4m3_bf16x4(wb3, xb6, xb7, _dot4_e4m3_bf16x4(wb2, xb4, xb5, _dot4_e4m3_bf16x4(wb1, xb2, xb3, _dot4_e4m3_bf16x4(wb0, xb0, xb1, Float32(0.0)))))
                    acc3 = acc3 + pa * sfa + pb * sfb

            # Tail <= 512 elements (e.g. K=5632 = 5*1024 + 512)
            if cutlass.const_expr(self.k_dim > k_full):
                k_tail_iters = (self.k_dim - k_full + 511) // 512
                for ti in cutlass.range_constexpr(k_tail_iters):
                    k = k_full + ti * 512 + lane * 16
                    if k < self.k_dim:
                        ka = Int64(k)
                        wa0, wa1, wa2, wa3 = _ld_u32x4(w_row + ka)
                        sfa = _ue8m0_byte_to_f32(_ld_u8(s_row + Int64(k >> 5)))
                        xa0, xa1, xa2, xa3 = _ld_u32x4(x_addr + ka * Int64(2))
                        xa4, xa5, xa6, xa7 = _ld_u32x4(x_addr + ka * Int64(2) + Int64(16))
                        pa = _dot4_e4m3_bf16x4(wa3, xa6, xa7, _dot4_e4m3_bf16x4(wa2, xa4, xa5, _dot4_e4m3_bf16x4(wa1, xa2, xa3, _dot4_e4m3_bf16x4(wa0, xa0, xa1, Float32(0.0)))))
                        acc0 = acc0 + pa * sfa
                        if cutlass.const_expr(self.m_static >= 2):
                            x1 = x_addr + x_stride_bytes
                            xa0, xa1, xa2, xa3 = _ld_u32x4(x1 + ka * Int64(2))
                            xa4, xa5, xa6, xa7 = _ld_u32x4(x1 + ka * Int64(2) + Int64(16))
                            pa = _dot4_e4m3_bf16x4(wa3, xa6, xa7, _dot4_e4m3_bf16x4(wa2, xa4, xa5, _dot4_e4m3_bf16x4(wa1, xa2, xa3, _dot4_e4m3_bf16x4(wa0, xa0, xa1, Float32(0.0)))))
                            acc1 = acc1 + pa * sfa
                        if cutlass.const_expr(self.m_static >= 3):
                            x2 = x_addr + x_stride_bytes * Int64(2)
                            xa0, xa1, xa2, xa3 = _ld_u32x4(x2 + ka * Int64(2))
                            xa4, xa5, xa6, xa7 = _ld_u32x4(x2 + ka * Int64(2) + Int64(16))
                            pa = _dot4_e4m3_bf16x4(wa3, xa6, xa7, _dot4_e4m3_bf16x4(wa2, xa4, xa5, _dot4_e4m3_bf16x4(wa1, xa2, xa3, _dot4_e4m3_bf16x4(wa0, xa0, xa1, Float32(0.0)))))
                            acc2 = acc2 + pa * sfa
                        if cutlass.const_expr(self.m_static >= 4):
                            x3 = x_addr + x_stride_bytes * Int64(3)
                            xa0, xa1, xa2, xa3 = _ld_u32x4(x3 + ka * Int64(2))
                            xa4, xa5, xa6, xa7 = _ld_u32x4(x3 + ka * Int64(2) + Int64(16))
                            pa = _dot4_e4m3_bf16x4(wa3, xa6, xa7, _dot4_e4m3_bf16x4(wa2, xa4, xa5, _dot4_e4m3_bf16x4(wa1, xa2, xa3, _dot4_e4m3_bf16x4(wa0, xa0, xa1, Float32(0.0)))))
                            acc3 = acc3 + pa * sfa

            # Warp butterfly reduction
            for off in (16, 8, 4, 2, 1):
                acc0 = acc0 + cute.arch.shuffle_sync_bfly(acc0, offset=off)
                if cutlass.const_expr(self.m_static >= 2):
                    acc1 = acc1 + cute.arch.shuffle_sync_bfly(acc1, offset=off)
                if cutlass.const_expr(self.m_static >= 3):
                    acc2 = acc2 + cute.arch.shuffle_sync_bfly(acc2, offset=off)
                if cutlass.const_expr(self.m_static >= 4):
                    acc3 = acc3 + cute.arch.shuffle_sync_bfly(acc3, offset=off)

            if lane == 0:
                _st_bf16(out_addr + n64 * Int64(2), acc0)
                if cutlass.const_expr(self.m_static >= 2):
                    _st_bf16(out_addr + out_stride_bytes + n64 * Int64(2), acc1)
                if cutlass.const_expr(self.m_static >= 3):
                    _st_bf16(out_addr + out_stride_bytes * Int64(2) + n64 * Int64(2), acc2)
                if cutlass.const_expr(self.m_static >= 4):
                    _st_bf16(out_addr + out_stride_bytes * Int64(3) + n64 * Int64(2), acc3)


class Mxfp8MoePairFc1Sm90Kernel:
    """Warp-per-row LDG.E.128 Pair-Grid MoE FC1 + ClampedReLU2 * score on Hopper SM90."""

    def __init__(self, k_dim: int, topk: int, clamp: float, warps_per_cta: int = 4):
        assert k_dim % 32 == 0
        self.k_dim = k_dim
        self.topk = topk
        self.clamp = float(clamp)
        self.inv_clamp = float(1.0 / clamp)
        self.warps_per_cta = warps_per_cta
        self.threads = warps_per_cta * 32

    @cute.jit
    def __call__(
        self,
        x_addr: Int64,
        eids_addr: Int64,
        scores_addr: Int64,
        w_addr: Int64,
        s_addr: Int64,
        inter_addr: Int64,
        n_pairs: Int32,
        ep_start: Int32,
        num_local: Int32,
        n_dim: Int32,
        x_stride_bytes: Int64,
        w_stride_e: Int64,
        w_stride_n: Int64,
        s_stride_e: Int64,
        s_stride_n: Int64,
        inter_stride_p: Int64,
        stream,
    ):
        grid_n = (n_dim + self.warps_per_cta - 1) // self.warps_per_cta
        self.kernel(
            x_addr, eids_addr, scores_addr, w_addr, s_addr, inter_addr,
            ep_start, num_local, n_dim,
            x_stride_bytes, w_stride_e, w_stride_n, s_stride_e, s_stride_n, inter_stride_p,
        ).launch(grid=[n_pairs, grid_n, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        eids_addr: Int64,
        scores_addr: Int64,
        w_addr: Int64,
        s_addr: Int64,
        inter_addr: Int64,
        ep_start: Int32,
        num_local: Int32,
        n_dim: Int32,
        x_stride_bytes: Int64,
        w_stride_e: Int64,
        w_stride_n: Int64,
        s_stride_e: Int64,
        s_stride_n: Int64,
        inter_stride_p: Int64,
    ):
        p, bidn, _ = cute.arch.block_idx()
        e = Int32(
            llvm.inline_asm(
                T.i32(),
                [Int64(eids_addr + Int64(p) * Int64(4)).ir_value()],
                "ld.global.nc.s32 $0, [$1];",
                "=r,l",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        ) - ep_start
        if e >= 0 and e < num_local:
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> 5
            lane = tidx & 31
            n = bidn * self.warps_per_cta + warp_id
            if n < n_dim:
                e64 = Int64(e)
                n64 = Int64(n)
                tok64 = Int64(p // self.topk)
                w_row = w_addr + e64 * w_stride_e + n64 * w_stride_n
                s_row = s_addr + e64 * s_stride_e + n64 * s_stride_n
                x_row = x_addr + tok64 * x_stride_bytes

                acc = Float32(0.0)
                k_iters = (self.k_dim + 511) // 512
                for it in cutlass.range_constexpr(k_iters):
                    k = it * 512 + lane * 16
                    if k < self.k_dim:
                        k64 = Int64(k)
                        w0, w1, w2, w3 = _ld_u32x4(w_row + k64)
                        sb = _ld_u8(s_row + Int64(k >> 5))
                        sf = _ue8m0_byte_to_f32(sb)
                        xa0, xa1, xa2, xa3 = _ld_u32x4(x_row + k64 * Int64(2))
                        xb0, xb1, xb2, xb3 = _ld_u32x4(x_row + k64 * Int64(2) + Int64(16))
                        p0 = Float32(0.0)
                        p0 = _dot4_e4m3_bf16x4(w0, xa0, xa1, p0)
                        p0 = _dot4_e4m3_bf16x4(w1, xa2, xa3, p0)
                        p0 = _dot4_e4m3_bf16x4(w2, xb0, xb1, p0)
                        p0 = _dot4_e4m3_bf16x4(w3, xb2, xb3, p0)
                        acc = acc + p0 * sf

                for off in (16, 8, 4, 2, 1):
                    acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=off)

                if lane == 0:
                    sc = Float32(
                        llvm.inline_asm(
                            T.f32(),
                            [Int64(scores_addr + Int64(p) * Int64(4)).ir_value()],
                            "ld.global.nc.f32 $0, [$1];",
                            "=f,l",
                            has_side_effects=False,
                            is_align_stack=False,
                            asm_dialect=llvm.AsmDialect.AD_ATT,
                        )
                    )
                    h_bf = _f32_round_bf16(acc)
                    lim = _f32_round_bf16(Float32(self.clamp) * _tanh_approx(h_bf * Float32(self.inv_clamp)))
                    pos = Float32(0.0) if lim < Float32(0.0) else lim
                    sq = _f32_round_bf16(pos * pos)
                    _st_bf16(inter_addr + Int64(p) * inter_stride_p + n64 * Int64(2), sq * sc)


class Mxfp8MoePairFc2Sm90Kernel:
    """Warp-per-row LDG.E.128 Pair-Grid MoE FC2 + atomic FP32 finalize on Hopper SM90."""

    def __init__(self, k_dim: int, topk: int, warps_per_cta: int = 4):
        assert k_dim % 32 == 0
        self.k_dim = k_dim
        self.topk = topk
        self.warps_per_cta = warps_per_cta
        self.threads = warps_per_cta * 32

    @cute.jit
    def __call__(
        self,
        inter_addr: Int64,
        eids_addr: Int64,
        w_addr: Int64,
        s_addr: Int64,
        out_addr: Int64,
        n_pairs: Int32,
        ep_start: Int32,
        num_local: Int32,
        n_dim: Int32,
        inter_stride_p: Int64,
        w_stride_e: Int64,
        w_stride_n: Int64,
        s_stride_e: Int64,
        s_stride_n: Int64,
        out_stride_t: Int64,
        stream,
    ):
        grid_n = (n_dim + self.warps_per_cta - 1) // self.warps_per_cta
        self.kernel(
            inter_addr, eids_addr, w_addr, s_addr, out_addr,
            ep_start, num_local, n_dim,
            inter_stride_p, w_stride_e, w_stride_n, s_stride_e, s_stride_n, out_stride_t,
        ).launch(grid=[n_pairs, grid_n, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        inter_addr: Int64,
        eids_addr: Int64,
        w_addr: Int64,
        s_addr: Int64,
        out_addr: Int64,
        ep_start: Int32,
        num_local: Int32,
        n_dim: Int32,
        inter_stride_p: Int64,
        w_stride_e: Int64,
        w_stride_n: Int64,
        s_stride_e: Int64,
        s_stride_n: Int64,
        out_stride_t: Int64,
    ):
        p, bidn, _ = cute.arch.block_idx()
        e = Int32(
            llvm.inline_asm(
                T.i32(),
                [Int64(eids_addr + Int64(p) * Int64(4)).ir_value()],
                "ld.global.nc.s32 $0, [$1];",
                "=r,l",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        ) - ep_start
        if e >= 0 and e < num_local:
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> 5
            lane = tidx & 31
            n = bidn * self.warps_per_cta + warp_id
            if n < n_dim:
                e64 = Int64(e)
                n64 = Int64(n)
                w_row = w_addr + e64 * w_stride_e + n64 * w_stride_n
                s_row = s_addr + e64 * s_stride_e + n64 * s_stride_n
                a_row = inter_addr + Int64(p) * inter_stride_p

                acc = Float32(0.0)
                k_iters = (self.k_dim + 511) // 512
                for it in cutlass.range_constexpr(k_iters):
                    k = it * 512 + lane * 16
                    if k < self.k_dim:
                        k64 = Int64(k)
                        w0, w1, w2, w3 = _ld_u32x4(w_row + k64)
                        sb = _ld_u8(s_row + Int64(k >> 5))
                        sf = _ue8m0_byte_to_f32(sb)
                        aa0, aa1, aa2, aa3 = _ld_u32x4(a_row + k64 * Int64(2))
                        ab0, ab1, ab2, ab3 = _ld_u32x4(a_row + k64 * Int64(2) + Int64(16))
                        p0 = Float32(0.0)
                        p0 = _dot4_e4m3_bf16x4(w0, aa0, aa1, p0)
                        p0 = _dot4_e4m3_bf16x4(w1, aa2, aa3, p0)
                        p0 = _dot4_e4m3_bf16x4(w2, ab0, ab1, p0)
                        p0 = _dot4_e4m3_bf16x4(w3, ab2, ab3, p0)
                        acc = acc + p0 * sf

                for off in (16, 8, 4, 2, 1):
                    acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=off)

                if lane == 0:
                    tok64 = Int64(p // self.topk)
                    _atomic_add_f32(out_addr + tok64 * out_stride_t + n64 * Int64(4), _f32_round_bf16(acc))


@functools.lru_cache(maxsize=64)
def _compile_dense(m_static: int, k_dim: int, warps_per_cta: int = 8):
    ker = Mxfp8DenseGemvSm90Kernel(m_static, k_dim, warps_per_cta)
    if hasattr(ker.kernel, "set_name_prefix"):
        ker.kernel.set_name_prefix(
            Mxfp8DenseGemvSm90Kernel.__name__,
            remove_cutlass_symbol=True,
            keep_mangled_name=False,
        )
    from cuda.bindings import driver as _drv
    return cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0),
        Int32(0), Int64(0), Int64(0), Int64(0), Int64(0),
        _drv.CUstream(0),
    )


@functools.lru_cache(maxsize=32)
def _compile_moe_fc1(k_dim: int, topk: int, clamp: float, warps_per_cta: int = 4):
    ker = Mxfp8MoePairFc1Sm90Kernel(k_dim, topk, clamp, warps_per_cta)
    from cuda.bindings import driver as _drv
    return cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Int32(0),
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        _drv.CUstream(0),
    )


@functools.lru_cache(maxsize=32)
def _compile_moe_fc2(k_dim: int, topk: int, warps_per_cta: int = 4):
    ker = Mxfp8MoePairFc2Sm90Kernel(k_dim, topk, warps_per_cta)
    from cuda.bindings import driver as _drv
    return cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Int32(0),
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        _drv.CUstream(0),
    )


def warmup_cute_dense_gemv_sm90(k_dims: tuple[int, ...] = (1024, 2560, 4096, 5632, 7168)) -> None:
    """Pre-compile CuTe DSL LDG.E.128 GEMV kernels during startup to avoid first-step JIT spikes."""
    for k in k_dims:
        for m in (1, 2, 3):
            _compile_dense(m, k, 8)


def mxfp8_cute_dense_gemv_sm90(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, warps_per_cta: int = 8
) -> torch.Tensor:
    M, K = x.shape
    N = weight.shape[0]
    assert 1 <= M <= 4 and K % 32 == 0 and x.dtype == torch.bfloat16
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    fn = _compile_dense(M, K, warps_per_cta)
    from cuda.bindings import driver as _drv
    stream = _drv.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    fn(
        Int64(x.data_ptr()),
        Int64(weight.data_ptr()),
        Int64(weight_scale.data_ptr()),
        Int64(out.data_ptr()),
        Int32(N),
        Int64(x.stride(0) * 2),
        Int64(weight.stride(0)),
        Int64(weight_scale.stride(0)),
        Int64(out.stride(0) * 2),
        stream,
    )
    return out


def mxfp8_cute_moe_pair_sm90(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    ep_rank: int,
    clamp: float,
    inter_buf: torch.Tensor,
    warps_per_cta: int = 4,
) -> torch.Tensor:
    T, latent = x.shape
    topk = expert_ids.shape[1]
    n_pairs = T * topk
    num_local, inter_dim, _ = up_weight.shape
    ep_start = ep_rank * num_local
    from cuda.bindings import driver as _drv
    stream = _drv.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    fn1 = _compile_moe_fc1(latent, topk, float(clamp), warps_per_cta)
    fn1(
        Int64(x.data_ptr()),
        Int64(expert_ids.data_ptr()),
        Int64(scores.data_ptr()),
        Int64(up_weight.data_ptr()),
        Int64(up_scale.data_ptr()),
        Int64(inter_buf.data_ptr()),
        Int32(n_pairs),
        Int32(ep_start),
        Int32(num_local),
        Int32(inter_dim),
        Int64(x.stride(0) * 2),
        Int64(up_weight.stride(0)),
        Int64(up_weight.stride(1)),
        Int64(up_scale.stride(0)),
        Int64(up_scale.stride(1)),
        Int64(inter_buf.stride(0) * 2),
        stream,
    )
    out = torch.zeros((T, latent), dtype=torch.float32, device=x.device)
    fn2 = _compile_moe_fc2(inter_dim, topk, warps_per_cta)
    fn2(
        Int64(inter_buf.data_ptr()),
        Int64(expert_ids.data_ptr()),
        Int64(down_weight.data_ptr()),
        Int64(down_scale.data_ptr()),
        Int64(out.data_ptr()),
        Int32(n_pairs),
        Int32(ep_start),
        Int32(num_local),
        Int32(latent),
        Int64(inter_buf.stride(0) * 2),
        Int64(down_weight.stride(0)),
        Int64(down_weight.stride(1)),
        Int64(down_scale.stride(0)),
        Int64(down_scale.stride(1)),
        Int64(out.stride(0) * 4),
        stream,
    )
    return out
