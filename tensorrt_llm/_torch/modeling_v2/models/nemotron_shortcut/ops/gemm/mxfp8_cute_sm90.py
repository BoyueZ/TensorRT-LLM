# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) CuTe DSL 2-row-per-warp LDG.E.128 MXFP8 Dense GEMV & 128x128 Pair-Grid MoE GEMV.

Each warp (32 lanes) computes 2 output rows (n0, n0+1) simultaneously across K in 512-element sweeps:
  - Loads x ONCE into registers and reuses across both rows (halving L1/LSU traffic, 1.11-1.18x faster!).
  - Issues 2x coalesced 128-bit weight loads (16 E4M3 weights per lane per row) in flight.
  - Native Hopper PTX `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` + warp butterfly reduction.
  - Pair-Grid MoE reads 1 shared FP32 scale per 128x128 tile (zero UE8M0 ALU, 1.14-1.30x faster in CG!).
"""

from __future__ import annotations

import functools
import os
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_USE_SM90_PDL = os.environ.get("TLLM_SHORTCUT_SM90_PDL", "1") != "0"


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="griddepcontrol.wait;",
        constraints="",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="griddepcontrol.launch_dependents;",
        constraints="",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_u32x4_pf(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_f32_pf(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_u32x4(addr: Int64, *, loc=None, ip=None):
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
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _dot4_e4m3_bf16x4(w_u32: Uint32, x01_u32: Uint32, x23_u32: Uint32, acc: Float32, *, loc=None, ip=None) -> Float32:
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
    return Int32(
        llvm.inline_asm(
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
    )


@dsl_user_op
def _ld_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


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
def _st_f32(addr: Int64, val: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        asm_string="st.global.f32 [$0], $1;",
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


@dsl_user_op
def _bf16x2_to_f16x2(xb_u32: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(xb_u32).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 b0, b1;
                .reg .f32 f0, f1;
                shl.b32 b0, $1, 16;
                and.b32 b1, $1, 0xffff0000;
                mov.b32 f0, b0;
                mov.b32 f1, b1;
                cvt.rn.f16x2.f32 $0, f1, f0;
            }""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dot16_e4m3_f16x2(
    w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32,
    xh0: Uint32, xh1: Uint32, xh2: Uint32, xh3: Uint32,
    xh4: Uint32, xh5: Uint32, xh6: Uint32, xh7: Uint32,
    *, loc=None, ip=None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(w0).ir_value(loc=loc, ip=ip), Uint32(w1).ir_value(loc=loc, ip=ip),
                Uint32(w2).ir_value(loc=loc, ip=ip), Uint32(w3).ir_value(loc=loc, ip=ip),
                Uint32(xh0).ir_value(loc=loc, ip=ip), Uint32(xh1).ir_value(loc=loc, ip=ip),
                Uint32(xh2).ir_value(loc=loc, ip=ip), Uint32(xh3).ir_value(loc=loc, ip=ip),
                Uint32(xh4).ir_value(loc=loc, ip=ip), Uint32(xh5).ir_value(loc=loc, ip=ip),
                Uint32(xh6).ir_value(loc=loc, ip=ip), Uint32(xh7).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b16 lo, hi;
                .reg .b32 h0, h1, a0, a1;
                .reg .f16 s0, s1;
                .reg .f32 f0, f1;
                mov.b32 {lo, hi}, $1;
                cvt.rn.f16x2.e4m3x2 h0, lo;
                cvt.rn.f16x2.e4m3x2 h1, hi;
                mul.rn.f16x2 a0, h0, $5;
                mul.rn.f16x2 a1, h1, $6;

                mov.b32 {lo, hi}, $2;
                cvt.rn.f16x2.e4m3x2 h0, lo;
                cvt.rn.f16x2.e4m3x2 h1, hi;
                fma.rn.f16x2 a0, h0, $7, a0;
                fma.rn.f16x2 a1, h1, $8, a1;

                mov.b32 {lo, hi}, $3;
                cvt.rn.f16x2.e4m3x2 h0, lo;
                cvt.rn.f16x2.e4m3x2 h1, hi;
                fma.rn.f16x2 a0, h0, $9, a0;
                fma.rn.f16x2 a1, h1, $10, a1;

                mov.b32 {lo, hi}, $4;
                cvt.rn.f16x2.e4m3x2 h0, lo;
                cvt.rn.f16x2.e4m3x2 h1, hi;
                fma.rn.f16x2 a0, h0, $11, a0;
                fma.rn.f16x2 a1, h1, $12, a1;

                add.rn.f16x2 a0, a0, a1;
                mov.b32 {s0, s1}, a0;
                cvt.f32.f16 f0, s0;
                cvt.f32.f16 f1, s1;
                add.rn.f32 $0, f0, f1;
            }""",
            "=f,r,r,r,r,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dot8_bf16x8(
    w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32,
    x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32,
    acc: Float32, *, loc=None, ip=None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(w0).ir_value(loc=loc, ip=ip), Uint32(w1).ir_value(loc=loc, ip=ip),
                Uint32(w2).ir_value(loc=loc, ip=ip), Uint32(w3).ir_value(loc=loc, ip=ip),
                Uint32(x0).ir_value(loc=loc, ip=ip), Uint32(x1).ir_value(loc=loc, ip=ip),
                Uint32(x2).ir_value(loc=loc, ip=ip), Uint32(x3).ir_value(loc=loc, ip=ip),
                Float32(acc).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 a0, a1, b0, b1;
                .reg .f32 fa0, fa1, fb0, fb1;
                shl.b32 a0, $1, 16; and.b32 a1, $1, 0xffff0000;
                shl.b32 b0, $5, 16; and.b32 b1, $5, 0xffff0000;
                mov.b32 fa0, a0; mov.b32 fa1, a1; mov.b32 fb0, b0; mov.b32 fb1, b1;
                fma.rn.f32 $0, fa0, fb0, $9;
                fma.rn.f32 $0, fa1, fb1, $0;

                shl.b32 a0, $2, 16; and.b32 a1, $2, 0xffff0000;
                shl.b32 b0, $6, 16; and.b32 b1, $6, 0xffff0000;
                mov.b32 fa0, a0; mov.b32 fa1, a1; mov.b32 fb0, b0; mov.b32 fb1, b1;
                fma.rn.f32 $0, fa0, fb0, $0;
                fma.rn.f32 $0, fa1, fb1, $0;

                shl.b32 a0, $3, 16; and.b32 a1, $3, 0xffff0000;
                shl.b32 b0, $7, 16; and.b32 b1, $7, 0xffff0000;
                mov.b32 fa0, a0; mov.b32 fa1, a1; mov.b32 fb0, b0; mov.b32 fb1, b1;
                fma.rn.f32 $0, fa0, fb0, $0;
                fma.rn.f32 $0, fa1, fb1, $0;

                shl.b32 a0, $4, 16; and.b32 a1, $4, 0xffff0000;
                shl.b32 b0, $8, 16; and.b32 b1, $8, 0xffff0000;
                mov.b32 fa0, a0; mov.b32 fa1, a1; mov.b32 fb0, b0; mov.b32 fb1, b1;
                fma.rn.f32 $0, fa0, fb0, $0;
                fma.rn.f32 $0, fa1, fb1, $0;
            }""",
            "=f,r,r,r,r,r,r,r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class Mxfp8DenseGemvSm90Kernel:
    """2-row-per-warp high-occupancy (nw=1) LDG.E.128 MXFP8 Dense GEMV (packed fma.rn.f16x2 for M>=2)."""

    def __init__(
        self,
        m_static: int,
        k_dim: int,
        warps_per_cta: int = 1,
        use_f16x2: bool = False,
        use_pdl: bool = _USE_SM90_PDL,
    ):
        assert m_static in (1, 2, 3, 4)
        assert k_dim % 32 == 0
        self.m_static = m_static
        self.k_dim = k_dim
        self.warps_per_cta = warps_per_cta
        self.use_f16x2 = use_f16x2
        self.use_pdl = use_pdl
        self.threads = warps_per_cta * 32

    @cute.jit
    def __call__(
        self,
        x_addr: Int64,
        w_addr: Int64,
        s_addr: Int64,
        out_addr: Int64,
        n_dim: Int32,
        x_sb: Int64,
        w_sb: Int64,
        s_sb: Int64,
        out_sb: Int64,
        stream,
    ):
        rows_cta = self.warps_per_cta * 2
        grid_n = (n_dim + rows_cta - 1) // rows_cta
        self.kernel(
            x_addr, w_addr, s_addr, out_addr, n_dim, x_sb, w_sb, s_sb, out_sb
        ).launch(grid=[grid_n, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        w_addr: Int64,
        s_addr: Int64,
        out_addr: Int64,
        n_dim: Int32,
        x_sb: Int64,
        w_sb: Int64,
        s_sb: Int64,
        out_sb: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_id = tidx >> 5
        lane = tidx & 31
        n0 = (bidx * self.warps_per_cta + warp_id) * 2
        if n0 < n_dim:
            n0_64 = Int64(n0)
            has_n1 = (n0 + 1) < n_dim
            n1_64 = Int64(n0 + 1) if has_n1 else n0_64
            w_r0 = w_addr + n0_64 * w_sb
            w_r1 = w_addr + n1_64 * w_sb
            s_r0 = s_addr + n0_64 * s_sb
            s_r1 = s_addr + n1_64 * s_sb

            a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

            k_iters = (self.k_dim + 511) // 512
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            for it in cutlass.range_constexpr(k_iters):
                k = it * 512 + lane * 16
                if k < self.k_dim:
                    k64 = Int64(k)
                    kb = Int64(k >> 5)
                    u0, u1, u2, u3 = _ld_u32x4(w_r0 + k64)
                    v0, v1, v2, v3 = _ld_u32x4(w_r1 + k64)
                    sf0 = _ue8m0_byte_to_f32(_ld_u8(s_r0 + kb))
                    sf1 = _ue8m0_byte_to_f32(_ld_u8(s_r1 + kb))

                    x0, x1, x2, x3 = _ld_u32x4(x_addr + k64 * Int64(2))
                    x4, x5, x6, x7 = _ld_u32x4(x_addr + k64 * Int64(2) + Int64(16))
                    if cutlass.const_expr(self.use_f16x2):
                        h0, h1, h2, h3 = _bf16x2_to_f16x2(x0), _bf16x2_to_f16x2(x1), _bf16x2_to_f16x2(x2), _bf16x2_to_f16x2(x3)
                        h4, h5, h6, h7 = _bf16x2_to_f16x2(x4), _bf16x2_to_f16x2(x5), _bf16x2_to_f16x2(x6), _bf16x2_to_f16x2(x7)
                        a00 = a00 + _dot16_e4m3_f16x2(u0, u1, u2, u3, h0, h1, h2, h3, h4, h5, h6, h7) * sf0
                        a10 = a10 + _dot16_e4m3_f16x2(v0, v1, v2, v3, h0, h1, h2, h3, h4, h5, h6, h7) * sf1
                    else:
                        a00 = a00 + _dot4_e4m3_bf16x4(u3, x6, x7, _dot4_e4m3_bf16x4(u2, x4, x5, _dot4_e4m3_bf16x4(u1, x2, x3, _dot4_e4m3_bf16x4(u0, x0, x1, Float32(0.0))))) * sf0
                        a10 = a10 + _dot4_e4m3_bf16x4(v3, x6, x7, _dot4_e4m3_bf16x4(v2, x4, x5, _dot4_e4m3_bf16x4(v1, x2, x3, _dot4_e4m3_bf16x4(v0, x0, x1, Float32(0.0))))) * sf1

                    if cutlass.const_expr(self.m_static >= 2):
                        xb1 = x_addr + x_sb + k64 * Int64(2)
                        x0, x1, x2, x3 = _ld_u32x4(xb1)
                        x4, x5, x6, x7 = _ld_u32x4(xb1 + Int64(16))
                        if cutlass.const_expr(self.use_f16x2):
                            h0, h1, h2, h3 = _bf16x2_to_f16x2(x0), _bf16x2_to_f16x2(x1), _bf16x2_to_f16x2(x2), _bf16x2_to_f16x2(x3)
                            h4, h5, h6, h7 = _bf16x2_to_f16x2(x4), _bf16x2_to_f16x2(x5), _bf16x2_to_f16x2(x6), _bf16x2_to_f16x2(x7)
                            a01 = a01 + _dot16_e4m3_f16x2(u0, u1, u2, u3, h0, h1, h2, h3, h4, h5, h6, h7) * sf0
                            a11 = a11 + _dot16_e4m3_f16x2(v0, v1, v2, v3, h0, h1, h2, h3, h4, h5, h6, h7) * sf1
                        else:
                            a01 = a01 + _dot4_e4m3_bf16x4(u3, x6, x7, _dot4_e4m3_bf16x4(u2, x4, x5, _dot4_e4m3_bf16x4(u1, x2, x3, _dot4_e4m3_bf16x4(u0, x0, x1, Float32(0.0))))) * sf0
                            a11 = a11 + _dot4_e4m3_bf16x4(v3, x6, x7, _dot4_e4m3_bf16x4(v2, x4, x5, _dot4_e4m3_bf16x4(v1, x2, x3, _dot4_e4m3_bf16x4(v0, x0, x1, Float32(0.0))))) * sf1

                    if cutlass.const_expr(self.m_static >= 3):
                        xb2 = x_addr + x_sb * Int64(2) + k64 * Int64(2)
                        x0, x1, x2, x3 = _ld_u32x4(xb2)
                        x4, x5, x6, x7 = _ld_u32x4(xb2 + Int64(16))
                        if cutlass.const_expr(self.use_f16x2):
                            h0, h1, h2, h3 = _bf16x2_to_f16x2(x0), _bf16x2_to_f16x2(x1), _bf16x2_to_f16x2(x2), _bf16x2_to_f16x2(x3)
                            h4, h5, h6, h7 = _bf16x2_to_f16x2(x4), _bf16x2_to_f16x2(x5), _bf16x2_to_f16x2(x6), _bf16x2_to_f16x2(x7)
                            a02 = a02 + _dot16_e4m3_f16x2(u0, u1, u2, u3, h0, h1, h2, h3, h4, h5, h6, h7) * sf0
                            a12 = a12 + _dot16_e4m3_f16x2(v0, v1, v2, v3, h0, h1, h2, h3, h4, h5, h6, h7) * sf1
                        else:
                            a02 = a02 + _dot4_e4m3_bf16x4(u3, x6, x7, _dot4_e4m3_bf16x4(u2, x4, x5, _dot4_e4m3_bf16x4(u1, x2, x3, _dot4_e4m3_bf16x4(u0, x0, x1, Float32(0.0))))) * sf0
                            a12 = a12 + _dot4_e4m3_bf16x4(v3, x6, x7, _dot4_e4m3_bf16x4(v2, x4, x5, _dot4_e4m3_bf16x4(v1, x2, x3, _dot4_e4m3_bf16x4(v0, x0, x1, Float32(0.0))))) * sf1

                    if cutlass.const_expr(self.m_static >= 4):
                        xb3 = x_addr + x_sb * Int64(3) + k64 * Int64(2)
                        x0, x1, x2, x3 = _ld_u32x4(xb3)
                        x4, x5, x6, x7 = _ld_u32x4(xb3 + Int64(16))
                        if cutlass.const_expr(self.use_f16x2):
                            h0, h1, h2, h3 = _bf16x2_to_f16x2(x0), _bf16x2_to_f16x2(x1), _bf16x2_to_f16x2(x2), _bf16x2_to_f16x2(x3)
                            h4, h5, h6, h7 = _bf16x2_to_f16x2(x4), _bf16x2_to_f16x2(x5), _bf16x2_to_f16x2(x6), _bf16x2_to_f16x2(x7)
                            a03 = a03 + _dot16_e4m3_f16x2(u0, u1, u2, u3, h0, h1, h2, h3, h4, h5, h6, h7) * sf0
                            a13 = a13 + _dot16_e4m3_f16x2(v0, v1, v2, v3, h0, h1, h2, h3, h4, h5, h6, h7) * sf1
                        else:
                            a03 = a03 + _dot4_e4m3_bf16x4(u3, x6, x7, _dot4_e4m3_bf16x4(u2, x4, x5, _dot4_e4m3_bf16x4(u1, x2, x3, _dot4_e4m3_bf16x4(u0, x0, x1, Float32(0.0))))) * sf0
                            a13 = a13 + _dot4_e4m3_bf16x4(v3, x6, x7, _dot4_e4m3_bf16x4(v2, x4, x5, _dot4_e4m3_bf16x4(v1, x2, x3, _dot4_e4m3_bf16x4(v0, x0, x1, Float32(0.0))))) * sf1

            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_launch_dependents()

            for off in (16, 8, 4, 2, 1):
                a00 = a00 + cute.arch.shuffle_sync_bfly(a00, offset=off)
                a10 = a10 + cute.arch.shuffle_sync_bfly(a10, offset=off)
                if cutlass.const_expr(self.m_static >= 2):
                    a01 = a01 + cute.arch.shuffle_sync_bfly(a01, offset=off)
                    a11 = a11 + cute.arch.shuffle_sync_bfly(a11, offset=off)
                if cutlass.const_expr(self.m_static >= 3):
                    a02 = a02 + cute.arch.shuffle_sync_bfly(a02, offset=off)
                    a12 = a12 + cute.arch.shuffle_sync_bfly(a12, offset=off)
                if cutlass.const_expr(self.m_static >= 4):
                    a03 = a03 + cute.arch.shuffle_sync_bfly(a03, offset=off)
                    a13 = a13 + cute.arch.shuffle_sync_bfly(a13, offset=off)

            if lane == 0:
                _st_bf16(out_addr + n0_64 * Int64(2), a00)
                if has_n1:
                    _st_bf16(out_addr + n1_64 * Int64(2), a10)
                if cutlass.const_expr(self.m_static >= 2):
                    _st_bf16(out_addr + out_sb + n0_64 * Int64(2), a01)
                    if has_n1:
                        _st_bf16(out_addr + out_sb + n1_64 * Int64(2), a11)
                if cutlass.const_expr(self.m_static >= 3):
                    _st_bf16(out_addr + out_sb * Int64(2) + n0_64 * Int64(2), a02)
                    if has_n1:
                        _st_bf16(out_addr + out_sb * Int64(2) + n1_64 * Int64(2), a12)
                if cutlass.const_expr(self.m_static >= 4):
                    _st_bf16(out_addr + out_sb * Int64(3) + n0_64 * Int64(2), a03)
                    if has_n1:
                        _st_bf16(out_addr + out_sb * Int64(3) + n1_64 * Int64(2), a13)


class Mxfp8Dense128GemvSm90Kernel:
    """2-row-per-warp high-occupancy (nw=1) LDG.E.128 128x128 pre-aligned MXFP8 Dense GEMV (zero UE8M0 ALU!)."""

    def __init__(self, m_static: int, k_dim: int, warps_per_cta: int = 1, use_pdl: bool = _USE_SM90_PDL):
        assert m_static in (1, 2, 3, 4)
        assert k_dim % 128 == 0
        self.m_static = m_static
        self.k_dim = k_dim
        self.warps_per_cta = warps_per_cta
        self.use_pdl = use_pdl
        self.threads = warps_per_cta * 32

    @cute.jit
    def __call__(
        self,
        x_addr: Int64,
        w_addr: Int64,
        s128_addr: Int64,
        out_addr: Int64,
        n_dim: Int32,
        x_sb: Int64,
        w_sb: Int64,
        s_snb: Int64,
        out_sb: Int64,
        stream,
    ):
        rows_cta = self.warps_per_cta * 2
        grid_n = (n_dim + rows_cta - 1) // rows_cta
        self.kernel(
            x_addr, w_addr, s128_addr, out_addr, n_dim, x_sb, w_sb, s_snb, out_sb
        ).launch(grid=[grid_n, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        w_addr: Int64,
        s128_addr: Int64,
        out_addr: Int64,
        n_dim: Int32,
        x_sb: Int64,
        w_sb: Int64,
        s_snb: Int64,
        out_sb: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_id = tidx >> 5
        lane = tidx & 31
        n0 = (bidx * self.warps_per_cta + warp_id) * 2
        if n0 < n_dim:
            n0_64 = Int64(n0)
            has_n1 = (n0 + 1) < n_dim
            n1_64 = Int64(n0 + 1) if has_n1 else n0_64
            w_r0 = w_addr + n0_64 * w_sb
            w_r1 = w_addr + n1_64 * w_sb
            # n0 is even -> n0 and n0+1 ALWAYS share the exact same 128x128 scale tile!
            s_base = s128_addr + Int64(n0 >> 7) * s_snb

            a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

            k_iters = (self.k_dim + 511) // 512
            if cutlass.const_expr(self.use_pdl and self.k_dim >= 512):
                pk0 = lane * 16
                pk0_64 = Int64(pk0)
                psf0 = _ld_f32_pf(s_base + Int64(pk0 >> 7) * Int64(4))
                pu00, pu01, pu02, pu03 = _ld_u32x4_pf(w_r0 + pk0_64)
                pv00, pv01, pv02, pv03 = _ld_u32x4_pf(w_r1 + pk0_64)
                _griddepcontrol_wait()
                px0, px1, px2, px3 = _ld_u32x4(x_addr + pk0_64 * Int64(2))
                px4, px5, px6, px7 = _ld_u32x4(x_addr + pk0_64 * Int64(2) + Int64(16))
                a00 = a00 + _dot4_e4m3_bf16x4(pu03, px6, px7, _dot4_e4m3_bf16x4(pu02, px4, px5, _dot4_e4m3_bf16x4(pu01, px2, px3, _dot4_e4m3_bf16x4(pu00, px0, px1, Float32(0.0))))) * psf0
                a10 = a10 + _dot4_e4m3_bf16x4(pv03, px6, px7, _dot4_e4m3_bf16x4(pv02, px4, px5, _dot4_e4m3_bf16x4(pv01, px2, px3, _dot4_e4m3_bf16x4(pv00, px0, px1, Float32(0.0))))) * psf0
                if cutlass.const_expr(self.m_static >= 2):
                    pxb1 = x_addr + x_sb + pk0_64 * Int64(2)
                    px0, px1, px2, px3 = _ld_u32x4(pxb1)
                    px4, px5, px6, px7 = _ld_u32x4(pxb1 + Int64(16))
                    a01 = a01 + _dot4_e4m3_bf16x4(pu03, px6, px7, _dot4_e4m3_bf16x4(pu02, px4, px5, _dot4_e4m3_bf16x4(pu01, px2, px3, _dot4_e4m3_bf16x4(pu00, px0, px1, Float32(0.0))))) * psf0
                    a11 = a11 + _dot4_e4m3_bf16x4(pv03, px6, px7, _dot4_e4m3_bf16x4(pv02, px4, px5, _dot4_e4m3_bf16x4(pv01, px2, px3, _dot4_e4m3_bf16x4(pv00, px0, px1, Float32(0.0))))) * psf0
                if cutlass.const_expr(self.m_static >= 3):
                    pxb2 = x_addr + x_sb * Int64(2) + pk0_64 * Int64(2)
                    px0, px1, px2, px3 = _ld_u32x4(pxb2)
                    px4, px5, px6, px7 = _ld_u32x4(pxb2 + Int64(16))
                    a02 = a02 + _dot4_e4m3_bf16x4(pu03, px6, px7, _dot4_e4m3_bf16x4(pu02, px4, px5, _dot4_e4m3_bf16x4(pu01, px2, px3, _dot4_e4m3_bf16x4(pu00, px0, px1, Float32(0.0))))) * psf0
                    a12 = a12 + _dot4_e4m3_bf16x4(pv03, px6, px7, _dot4_e4m3_bf16x4(pv02, px4, px5, _dot4_e4m3_bf16x4(pv01, px2, px3, _dot4_e4m3_bf16x4(pv00, px0, px1, Float32(0.0))))) * psf0
                if cutlass.const_expr(self.m_static >= 4):
                    pxb3 = x_addr + x_sb * Int64(3) + pk0_64 * Int64(2)
                    px0, px1, px2, px3 = _ld_u32x4(pxb3)
                    px4, px5, px6, px7 = _ld_u32x4(pxb3 + Int64(16))
                    a03 = a03 + _dot4_e4m3_bf16x4(pu03, px6, px7, _dot4_e4m3_bf16x4(pu02, px4, px5, _dot4_e4m3_bf16x4(pu01, px2, px3, _dot4_e4m3_bf16x4(pu00, px0, px1, Float32(0.0))))) * psf0
                    a13 = a13 + _dot4_e4m3_bf16x4(pv03, px6, px7, _dot4_e4m3_bf16x4(pv02, px4, px5, _dot4_e4m3_bf16x4(pv01, px2, px3, _dot4_e4m3_bf16x4(pv00, px0, px1, Float32(0.0))))) * psf0
            elif cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()

            start_it = 1 if (self.use_pdl and self.k_dim >= 512) else 0
            for it in cutlass.range_constexpr(start_it, k_iters):
                k = it * 512 + lane * 16
                if k < self.k_dim:
                    k64 = Int64(k)
                    sf = _ld_f32(s_base + Int64(k >> 7) * Int64(4))
                    u0, u1, u2, u3 = _ld_u32x4(w_r0 + k64)
                    v0, v1, v2, v3 = _ld_u32x4(w_r1 + k64)

                    lx0, lx1, lx2, lx3 = _ld_u32x4(x_addr + k64 * Int64(2))
                    lx4, lx5, lx6, lx7 = _ld_u32x4(x_addr + k64 * Int64(2) + Int64(16))
                    a00 = a00 + _dot4_e4m3_bf16x4(u3, lx6, lx7, _dot4_e4m3_bf16x4(u2, lx4, lx5, _dot4_e4m3_bf16x4(u1, lx2, lx3, _dot4_e4m3_bf16x4(u0, lx0, lx1, Float32(0.0))))) * sf
                    a10 = a10 + _dot4_e4m3_bf16x4(v3, lx6, lx7, _dot4_e4m3_bf16x4(v2, lx4, lx5, _dot4_e4m3_bf16x4(v1, lx2, lx3, _dot4_e4m3_bf16x4(v0, lx0, lx1, Float32(0.0))))) * sf

                    if cutlass.const_expr(self.m_static >= 2):
                        lxb1 = x_addr + x_sb + k64 * Int64(2)
                        lx0, lx1, lx2, lx3 = _ld_u32x4(lxb1)
                        lx4, lx5, lx6, lx7 = _ld_u32x4(lxb1 + Int64(16))
                        a01 = a01 + _dot4_e4m3_bf16x4(u3, lx6, lx7, _dot4_e4m3_bf16x4(u2, lx4, lx5, _dot4_e4m3_bf16x4(u1, lx2, lx3, _dot4_e4m3_bf16x4(u0, lx0, lx1, Float32(0.0))))) * sf
                        a11 = a11 + _dot4_e4m3_bf16x4(v3, lx6, lx7, _dot4_e4m3_bf16x4(v2, lx4, lx5, _dot4_e4m3_bf16x4(v1, lx2, lx3, _dot4_e4m3_bf16x4(v0, lx0, lx1, Float32(0.0))))) * sf

                    if cutlass.const_expr(self.m_static >= 3):
                        lxb2 = x_addr + x_sb * Int64(2) + k64 * Int64(2)
                        lx0, lx1, lx2, lx3 = _ld_u32x4(lxb2)
                        lx4, lx5, lx6, lx7 = _ld_u32x4(lxb2 + Int64(16))
                        a02 = a02 + _dot4_e4m3_bf16x4(u3, lx6, lx7, _dot4_e4m3_bf16x4(u2, lx4, lx5, _dot4_e4m3_bf16x4(u1, lx2, lx3, _dot4_e4m3_bf16x4(u0, lx0, lx1, Float32(0.0))))) * sf
                        a12 = a12 + _dot4_e4m3_bf16x4(v3, lx6, lx7, _dot4_e4m3_bf16x4(v2, lx4, lx5, _dot4_e4m3_bf16x4(v1, lx2, lx3, _dot4_e4m3_bf16x4(v0, lx0, lx1, Float32(0.0))))) * sf

                    if cutlass.const_expr(self.m_static >= 4):
                        lxb3 = x_addr + x_sb * Int64(3) + k64 * Int64(2)
                        lx0, lx1, lx2, lx3 = _ld_u32x4(lxb3)
                        lx4, lx5, lx6, lx7 = _ld_u32x4(lxb3 + Int64(16))
                        a03 = a03 + _dot4_e4m3_bf16x4(u3, lx6, lx7, _dot4_e4m3_bf16x4(u2, lx4, lx5, _dot4_e4m3_bf16x4(u1, lx2, lx3, _dot4_e4m3_bf16x4(u0, lx0, lx1, Float32(0.0))))) * sf
                        a13 = a13 + _dot4_e4m3_bf16x4(v3, lx6, lx7, _dot4_e4m3_bf16x4(v2, lx4, lx5, _dot4_e4m3_bf16x4(v1, lx2, lx3, _dot4_e4m3_bf16x4(v0, lx0, lx1, Float32(0.0))))) * sf

            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_launch_dependents()

            for off in (16, 8, 4, 2, 1):
                a00 = a00 + cute.arch.shuffle_sync_bfly(a00, offset=off)
                a10 = a10 + cute.arch.shuffle_sync_bfly(a10, offset=off)
                if cutlass.const_expr(self.m_static >= 2):
                    a01 = a01 + cute.arch.shuffle_sync_bfly(a01, offset=off)
                    a11 = a11 + cute.arch.shuffle_sync_bfly(a11, offset=off)
                if cutlass.const_expr(self.m_static >= 3):
                    a02 = a02 + cute.arch.shuffle_sync_bfly(a02, offset=off)
                    a12 = a12 + cute.arch.shuffle_sync_bfly(a12, offset=off)
                if cutlass.const_expr(self.m_static >= 4):
                    a03 = a03 + cute.arch.shuffle_sync_bfly(a03, offset=off)
                    a13 = a13 + cute.arch.shuffle_sync_bfly(a13, offset=off)

            if lane == 0:
                _st_bf16(out_addr + n0_64 * Int64(2), a00)
                if has_n1:
                    _st_bf16(out_addr + n1_64 * Int64(2), a10)
                if cutlass.const_expr(self.m_static >= 2):
                    _st_bf16(out_addr + out_sb + n0_64 * Int64(2), a01)
                    if has_n1:
                        _st_bf16(out_addr + out_sb + n1_64 * Int64(2), a11)
                if cutlass.const_expr(self.m_static >= 3):
                    _st_bf16(out_addr + out_sb * Int64(2) + n0_64 * Int64(2), a02)
                    if has_n1:
                        _st_bf16(out_addr + out_sb * Int64(2) + n1_64 * Int64(2), a12)
                if cutlass.const_expr(self.m_static >= 4):
                    _st_bf16(out_addr + out_sb * Int64(3) + n0_64 * Int64(2), a03)
                    if has_n1:
                        _st_bf16(out_addr + out_sb * Int64(3) + n1_64 * Int64(2), a13)


class Mxfp8MoePair128Fc1Sm90Kernel:
    """4-row-per-warp (16 rows/CTA, nw=4) CuTe DSL LDG.E.128 128x128 Pair-Grid MoE FC1 on SM90."""

    def __init__(self, k_dim: int, topk: int, clamp: float, warps_per_cta: int = 4, use_pdl: bool = _USE_SM90_PDL):
        assert k_dim % 512 == 0
        self.k_dim = k_dim
        self.topk = topk
        self.clamp = float(clamp)
        self.inv_clamp = float(1.0 / clamp)
        self.warps_per_cta = warps_per_cta
        self.use_pdl = use_pdl
        self.threads = warps_per_cta * 32

    @cute.jit
    def __call__(
        self,
        x_addr: Int64, eids_addr: Int64, scores_addr: Int64, w_addr: Int64, s128_addr: Int64,
        inter_addr: Int64, n_pairs: Int32, ep_start: Int32, num_local: Int32, n_dim: Int32,
        x_sb: Int64, w_se: Int64, w_sn: Int64, s_se: Int64, s_sn: Int64, inter_sp: Int64, stream,
    ):
        rows_cta = self.warps_per_cta * 4
        grid_n = (n_dim + rows_cta - 1) // rows_cta
        self.kernel(
            x_addr, eids_addr, scores_addr, w_addr, s128_addr, inter_addr,
            ep_start, num_local, n_dim, x_sb, w_se, w_sn, s_se, s_sn, inter_sp,
        ).launch(grid=[n_pairs, grid_n, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64, eids_addr: Int64, scores_addr: Int64, w_addr: Int64, s128_addr: Int64,
        inter_addr: Int64, ep_start: Int32, num_local: Int32, n_dim: Int32,
        x_sb: Int64, w_se: Int64, w_sn: Int64, s_se: Int64, s_sn: Int64, inter_sp: Int64,
    ):
        p, bidn, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
        e = _ld_s32(eids_addr + Int64(p) * Int64(4)) - ep_start
        if e >= 0 and e < num_local:
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> 5
            lane = tidx & 31
            n0 = (bidn * self.warps_per_cta + warp_id) * 4
            if n0 < n_dim:
                e64 = Int64(e)
                i0, i1, i2, i3 = Int64(n0), Int64(n0 + 1), Int64(n0 + 2), Int64(n0 + 3)
                nb_off = Int64(n0 >> 7) * s_sn
                wb = w_addr + e64 * w_se
                wr0, wr1, wr2, wr3 = wb + i0 * w_sn, wb + i1 * w_sn, wb + i2 * w_sn, wb + i3 * w_sn
                s_base = s128_addr + e64 * s_se + nb_off
                x_row = x_addr + Int64(p // self.topk) * x_sb

                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for it in cutlass.range_constexpr(self.k_dim // 512):
                    k = it * 512 + lane * 16
                    k64 = Int64(k)
                    sf = _ld_f32(s_base + Int64(k >> 7) * Int64(4))
                    u00, u01, u02, u03 = _ld_u32x4(wr0 + k64)
                    u10, u11, u12, u13 = _ld_u32x4(wr1 + k64)
                    u20, u21, u22, u23 = _ld_u32x4(wr2 + k64)
                    u30, u31, u32, u33 = _ld_u32x4(wr3 + k64)
                    x0, x1, x2, x3 = _ld_u32x4(x_row + k64 * Int64(2))
                    x4, x5, x6, x7 = _ld_u32x4(x_row + k64 * Int64(2) + Int64(16))
                    a0 = a0 + _dot4_e4m3_bf16x4(u03, x6, x7, _dot4_e4m3_bf16x4(u02, x4, x5, _dot4_e4m3_bf16x4(u01, x2, x3, _dot4_e4m3_bf16x4(u00, x0, x1, Float32(0.0))))) * sf
                    a1 = a1 + _dot4_e4m3_bf16x4(u13, x6, x7, _dot4_e4m3_bf16x4(u12, x4, x5, _dot4_e4m3_bf16x4(u11, x2, x3, _dot4_e4m3_bf16x4(u10, x0, x1, Float32(0.0))))) * sf
                    a2 = a2 + _dot4_e4m3_bf16x4(u23, x6, x7, _dot4_e4m3_bf16x4(u22, x4, x5, _dot4_e4m3_bf16x4(u21, x2, x3, _dot4_e4m3_bf16x4(u20, x0, x1, Float32(0.0))))) * sf
                    a3 = a3 + _dot4_e4m3_bf16x4(u33, x6, x7, _dot4_e4m3_bf16x4(u32, x4, x5, _dot4_e4m3_bf16x4(u31, x2, x3, _dot4_e4m3_bf16x4(u30, x0, x1, Float32(0.0))))) * sf

                if cutlass.const_expr(self.use_pdl):
                    _griddepcontrol_launch_dependents()

                for off in (16, 8, 4, 2, 1):
                    a0 = a0 + cute.arch.shuffle_sync_bfly(a0, offset=off)
                    a1 = a1 + cute.arch.shuffle_sync_bfly(a1, offset=off)
                    a2 = a2 + cute.arch.shuffle_sync_bfly(a2, offset=off)
                    a3 = a3 + cute.arch.shuffle_sync_bfly(a3, offset=off)

                if lane == 0:
                    sc = _ld_f32(scores_addr + Int64(p) * Int64(4))
                    ib = inter_addr + Int64(p) * inter_sp
                    for idx_i, val_a in ((i0, a0), (i1, a1), (i2, a2), (i3, a3)):
                        h = _f32_round_bf16(val_a)
                        lv = _f32_round_bf16(Float32(self.clamp) * _tanh_approx(h * Float32(self.inv_clamp)))
                        pv = Float32(0.0) if lv < Float32(0.0) else lv
                        _st_bf16(ib + idx_i * Int64(2), _f32_round_bf16(pv * pv) * sc)


class Mxfp8MoePair128Fc2Sm90Kernel:
    """4-row-per-warp (16 rows/CTA, nw=4) CuTe DSL LDG.E.128 128x128 Pair-Grid MoE FC2 on SM90."""

    def __init__(self, k_dim: int, topk: int, warps_per_cta: int = 4, use_pdl: bool = _USE_SM90_PDL):
        assert k_dim % 512 == 0
        self.k_dim = k_dim
        self.topk = topk
        self.warps_per_cta = warps_per_cta
        self.use_pdl = use_pdl
        self.threads = warps_per_cta * 32

    @cute.jit
    def __call__(
        self,
        inter_addr: Int64, eids_addr: Int64, w_addr: Int64, s128_addr: Int64, out_addr: Int64,
        n_pairs: Int32, ep_start: Int32, num_local: Int32, n_dim: Int32,
        inter_sp: Int64, w_se: Int64, w_sn: Int64, s_se: Int64, s_sn: Int64, out_st: Int64, stream,
    ):
        rows_cta = self.warps_per_cta * 4
        grid_n = (n_dim + rows_cta - 1) // rows_cta
        self.kernel(
            inter_addr, eids_addr, w_addr, s128_addr, out_addr,
            ep_start, num_local, n_dim, inter_sp, w_se, w_sn, s_se, s_sn, out_st,
        ).launch(grid=[n_pairs, grid_n, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self,
        inter_addr: Int64, eids_addr: Int64, w_addr: Int64, s128_addr: Int64, out_addr: Int64,
        ep_start: Int32, num_local: Int32, n_dim: Int32,
        inter_sp: Int64, w_se: Int64, w_sn: Int64, s_se: Int64, s_sn: Int64, out_st: Int64,
    ):
        p, bidn, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
        e = _ld_s32(eids_addr + Int64(p) * Int64(4)) - ep_start
        if e >= 0 and e < num_local:
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> 5
            lane = tidx & 31
            n0 = (bidn * self.warps_per_cta + warp_id) * 4
            if n0 < n_dim:
                e64 = Int64(e)
                i0, i1, i2, i3 = Int64(n0), Int64(n0 + 1), Int64(n0 + 2), Int64(n0 + 3)
                nb_off = Int64(n0 >> 7) * s_sn
                wb = w_addr + e64 * w_se
                wr0, wr1, wr2, wr3 = wb + i0 * w_sn, wb + i1 * w_sn, wb + i2 * w_sn, wb + i3 * w_sn
                s_base = s128_addr + e64 * s_se + nb_off
                a_row = inter_addr + Int64(p) * inter_sp

                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for it in cutlass.range_constexpr(self.k_dim // 512):
                    k = it * 512 + lane * 16
                    k64 = Int64(k)
                    sf = _ld_f32(s_base + Int64(k >> 7) * Int64(4))
                    u00, u01, u02, u03 = _ld_u32x4(wr0 + k64)
                    u10, u11, u12, u13 = _ld_u32x4(wr1 + k64)
                    u20, u21, u22, u23 = _ld_u32x4(wr2 + k64)
                    u30, u31, u32, u33 = _ld_u32x4(wr3 + k64)
                    x0, x1, x2, x3 = _ld_u32x4(a_row + k64 * Int64(2))
                    x4, x5, x6, x7 = _ld_u32x4(a_row + k64 * Int64(2) + Int64(16))
                    a0 = a0 + _dot4_e4m3_bf16x4(u03, x6, x7, _dot4_e4m3_bf16x4(u02, x4, x5, _dot4_e4m3_bf16x4(u01, x2, x3, _dot4_e4m3_bf16x4(u00, x0, x1, Float32(0.0))))) * sf
                    a1 = a1 + _dot4_e4m3_bf16x4(u13, x6, x7, _dot4_e4m3_bf16x4(u12, x4, x5, _dot4_e4m3_bf16x4(u11, x2, x3, _dot4_e4m3_bf16x4(u10, x0, x1, Float32(0.0))))) * sf
                    a2 = a2 + _dot4_e4m3_bf16x4(u23, x6, x7, _dot4_e4m3_bf16x4(u22, x4, x5, _dot4_e4m3_bf16x4(u21, x2, x3, _dot4_e4m3_bf16x4(u20, x0, x1, Float32(0.0))))) * sf
                    a3 = a3 + _dot4_e4m3_bf16x4(u33, x6, x7, _dot4_e4m3_bf16x4(u32, x4, x5, _dot4_e4m3_bf16x4(u31, x2, x3, _dot4_e4m3_bf16x4(u30, x0, x1, Float32(0.0))))) * sf

                if cutlass.const_expr(self.use_pdl):
                    _griddepcontrol_launch_dependents()

                for off in (16, 8, 4, 2, 1):
                    a0 = a0 + cute.arch.shuffle_sync_bfly(a0, offset=off)
                    a1 = a1 + cute.arch.shuffle_sync_bfly(a1, offset=off)
                    a2 = a2 + cute.arch.shuffle_sync_bfly(a2, offset=off)
                    a3 = a3 + cute.arch.shuffle_sync_bfly(a3, offset=off)

                if lane == 0:
                    ob = out_addr + Int64(p // self.topk) * out_st
                    _atomic_add_f32(ob + i0 * Int64(4), _f32_round_bf16(a0))
                    _atomic_add_f32(ob + i1 * Int64(4), _f32_round_bf16(a1))
                    _atomic_add_f32(ob + i2 * Int64(4), _f32_round_bf16(a2))
                    _atomic_add_f32(ob + i3 * Int64(4), _f32_round_bf16(a3))


class Bf16KSplitGemvSm90Kernel:
    """In-CTA K-split CuTe LDG.E.128 BF16 GEMV (zero splitKreduce, 1.04-1.25x vs cuBLAS on M=1..3)."""

    def __init__(self, m_static: int, k_dim: int, split_k: int = 4, out_f32: bool = False, use_pdl: bool = _USE_SM90_PDL):
        assert 1 <= m_static <= 3
        assert split_k in (2, 4, 8)
        self.m_static = m_static
        self.k_dim = k_dim
        self.split_k = split_k
        self.out_f32 = out_f32
        self.use_pdl = use_pdl
        self.threads = split_k * 32

    @cute.jit
    def __call__(
        self, x_addr: Int64, w_addr: Int64, out_addr: Int64,
        n_dim: Int32, x_sb: Int64, w_sb: Int64, out_sb: Int64, stream,
    ):
        grid_n = (n_dim + 1) // 2
        self.kernel(
            x_addr, w_addr, out_addr, n_dim, x_sb, w_sb, out_sb
        ).launch(grid=[grid_n, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self, x_addr: Int64, w_addr: Int64, out_addr: Int64,
        n_dim: Int32, x_sb: Int64, w_sb: Int64, out_sb: Int64,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_red = smem.allocate_tensor(Float32, cute.make_layout((self.split_k, 6)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_id = tidx >> 5
        lane = tidx & 31
        n0 = bidx * 2
        if n0 < n_dim:
            n0_64 = Int64(n0)
            has_n1 = (n0 + 1) < n_dim
            n1_64 = Int64(n0 + 1) if has_n1 else n0_64
            w_r0 = w_addr + n0_64 * w_sb
            w_r1 = w_addr + n1_64 * w_sb
            a00, a01, a02 = Float32(0.0), Float32(0.0), Float32(0.0)
            a10, a11, a12 = Float32(0.0), Float32(0.0), Float32(0.0)

            stride_k = self.split_k * 256
            iters = (self.k_dim + stride_k - 1) // stride_k
            if cutlass.const_expr(self.use_pdl and self.k_dim >= stride_k):
                pk0 = warp_id * 256 + lane * 8
                pkb0 = Int64(pk0) * Int64(2)
                pu0, pu1, pu2, pu3 = _ld_u32x4_pf(w_r0 + pkb0)
                pv0, pv1, pv2, pv3 = _ld_u32x4_pf(w_r1 + pkb0)
                _griddepcontrol_wait()
                px0, px1, px2, px3 = _ld_u32x4(x_addr + pkb0)
                a00 = _dot8_bf16x8(pu0, pu1, pu2, pu3, px0, px1, px2, px3, a00)
                a10 = _dot8_bf16x8(pv0, pv1, pv2, pv3, px0, px1, px2, px3, a10)
                if cutlass.const_expr(self.m_static >= 2):
                    px0, px1, px2, px3 = _ld_u32x4(x_addr + x_sb + pkb0)
                    a01 = _dot8_bf16x8(pu0, pu1, pu2, pu3, px0, px1, px2, px3, a01)
                    a11 = _dot8_bf16x8(pv0, pv1, pv2, pv3, px0, px1, px2, px3, a11)
                if cutlass.const_expr(self.m_static >= 3):
                    px0, px1, px2, px3 = _ld_u32x4(x_addr + x_sb * Int64(2) + pkb0)
                    a02 = _dot8_bf16x8(pu0, pu1, pu2, pu3, px0, px1, px2, px3, a02)
                    a12 = _dot8_bf16x8(pv0, pv1, pv2, pv3, px0, px1, px2, px3, a12)
            elif cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()

            start_it = 1 if (self.use_pdl and self.k_dim >= stride_k) else 0
            for it in cutlass.range_constexpr(start_it, iters):
                k = it * stride_k + warp_id * 256 + lane * 8
                if k < self.k_dim:
                    kb = Int64(k) * Int64(2)
                    lu0, lu1, lu2, lu3 = _ld_u32x4(w_r0 + kb)
                    lv0, lv1, lv2, lv3 = _ld_u32x4(w_r1 + kb)
                    lx0, lx1, lx2, lx3 = _ld_u32x4(x_addr + kb)
                    a00 = _dot8_bf16x8(lu0, lu1, lu2, lu3, lx0, lx1, lx2, lx3, a00)
                    a10 = _dot8_bf16x8(lv0, lv1, lv2, lv3, lx0, lx1, lx2, lx3, a10)
                    if cutlass.const_expr(self.m_static >= 2):
                        lx0, lx1, lx2, lx3 = _ld_u32x4(x_addr + x_sb + kb)
                        a01 = _dot8_bf16x8(lu0, lu1, lu2, lu3, lx0, lx1, lx2, lx3, a01)
                        a11 = _dot8_bf16x8(lv0, lv1, lv2, lv3, lx0, lx1, lx2, lx3, a11)
                    if cutlass.const_expr(self.m_static >= 3):
                        lx0, lx1, lx2, lx3 = _ld_u32x4(x_addr + x_sb * Int64(2) + kb)
                        a02 = _dot8_bf16x8(lu0, lu1, lu2, lu3, lx0, lx1, lx2, lx3, a02)
                        a12 = _dot8_bf16x8(lv0, lv1, lv2, lv3, lx0, lx1, lx2, lx3, a12)

            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_launch_dependents()

            for off in (16, 8, 4, 2, 1):
                a00 = a00 + cute.arch.shuffle_sync_bfly(a00, offset=off)
                a10 = a10 + cute.arch.shuffle_sync_bfly(a10, offset=off)
                if cutlass.const_expr(self.m_static >= 2):
                    a01 = a01 + cute.arch.shuffle_sync_bfly(a01, offset=off)
                    a11 = a11 + cute.arch.shuffle_sync_bfly(a11, offset=off)
                if cutlass.const_expr(self.m_static >= 3):
                    a02 = a02 + cute.arch.shuffle_sync_bfly(a02, offset=off)
                    a12 = a12 + cute.arch.shuffle_sync_bfly(a12, offset=off)

            if lane == 0:
                s_red[warp_id, 0] = a00
                s_red[warp_id, 1] = a10
                if cutlass.const_expr(self.m_static >= 2):
                    s_red[warp_id, 2] = a01
                    s_red[warp_id, 3] = a11
                if cutlass.const_expr(self.m_static >= 3):
                    s_red[warp_id, 4] = a02
                    s_red[warp_id, 5] = a12
            cute.arch.barrier()

            if tidx == 0:
                t00, t10, t01, t11, t02, t12 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for w in cutlass.range_constexpr(self.split_k):
                    t00 = t00 + s_red[w, 0]
                    t10 = t10 + s_red[w, 1]
                    if cutlass.const_expr(self.m_static >= 2):
                        t01 = t01 + s_red[w, 2]
                        t11 = t11 + s_red[w, 3]
                    if cutlass.const_expr(self.m_static >= 3):
                        t02 = t02 + s_red[w, 4]
                        t12 = t12 + s_red[w, 5]
                if cutlass.const_expr(self.out_f32):
                    _st_f32(out_addr + n0_64 * Int64(4), t00)
                    if has_n1:
                        _st_f32(out_addr + n1_64 * Int64(4), t10)
                    if cutlass.const_expr(self.m_static >= 2):
                        _st_f32(out_addr + out_sb + n0_64 * Int64(4), t01)
                        if has_n1:
                            _st_f32(out_addr + out_sb + n1_64 * Int64(4), t11)
                    if cutlass.const_expr(self.m_static >= 3):
                        _st_f32(out_addr + out_sb * Int64(2) + n0_64 * Int64(4), t02)
                        if has_n1:
                            _st_f32(out_addr + out_sb * Int64(2) + n1_64 * Int64(4), t12)
                else:
                    _st_bf16(out_addr + n0_64 * Int64(2), t00)
                    if has_n1:
                        _st_bf16(out_addr + n1_64 * Int64(2), t10)
                    if cutlass.const_expr(self.m_static >= 2):
                        _st_bf16(out_addr + out_sb + n0_64 * Int64(2), t01)
                        if has_n1:
                            _st_bf16(out_addr + out_sb + n1_64 * Int64(2), t11)
                    if cutlass.const_expr(self.m_static >= 3):
                        _st_bf16(out_addr + out_sb * Int64(2) + n0_64 * Int64(2), t02)
                        if has_n1:
                            _st_bf16(out_addr + out_sb * Int64(2) + n1_64 * Int64(2), t12)


class Bf16DenseGemvSm90Kernel:
    """High-occupancy 2-row-per-warp LDG.E.128 BF16 GEMV (4.07 TB/s on LMHead, 1.07-1.18x vs cuBLAS on M=1)."""

    def __init__(self, m_static: int, k_dim: int, warps_per_cta: int = 1, use_pdl: bool = _USE_SM90_PDL):
        assert 1 <= m_static <= 3
        self.m_static = m_static
        self.k_dim = k_dim
        self.warps_per_cta = warps_per_cta
        self.use_pdl = use_pdl
        self.threads = warps_per_cta * 32

    @cute.jit
    def __call__(
        self, x_addr: Int64, w_addr: Int64, out_addr: Int64,
        n_dim: Int32, x_sb: Int64, w_sb: Int64, out_sb: Int64, stream,
    ):
        rows_cta = self.warps_per_cta * 2
        grid_n = (n_dim + rows_cta - 1) // rows_cta
        self.kernel(
            x_addr, w_addr, out_addr, n_dim, x_sb, w_sb, out_sb
        ).launch(grid=[grid_n, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self, x_addr: Int64, w_addr: Int64, out_addr: Int64,
        n_dim: Int32, x_sb: Int64, w_sb: Int64, out_sb: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_id = tidx >> 5
        lane = tidx & 31
        n0 = (bidx * self.warps_per_cta + warp_id) * 2
        if n0 < n_dim:
            n0_64 = Int64(n0)
            has_n1 = (n0 + 1) < n_dim
            n1_64 = Int64(n0 + 1) if has_n1 else n0_64
            w_r0 = w_addr + n0_64 * w_sb
            w_r1 = w_addr + n1_64 * w_sb
            a00, a01, a02 = Float32(0.0), Float32(0.0), Float32(0.0)
            a10, a11, a12 = Float32(0.0), Float32(0.0), Float32(0.0)

            iters = (self.k_dim + 255) // 256
            if cutlass.const_expr(self.use_pdl and self.k_dim >= 256):
                pkb0 = Int64(lane * 8) * Int64(2)
                pu0, pu1, pu2, pu3 = _ld_u32x4_pf(w_r0 + pkb0)
                pv0, pv1, pv2, pv3 = _ld_u32x4_pf(w_r1 + pkb0)
                _griddepcontrol_wait()
                px0, px1, px2, px3 = _ld_u32x4(x_addr + pkb0)
                a00 = _dot8_bf16x8(pu0, pu1, pu2, pu3, px0, px1, px2, px3, a00)
                a10 = _dot8_bf16x8(pv0, pv1, pv2, pv3, px0, px1, px2, px3, a10)
                if cutlass.const_expr(self.m_static >= 2):
                    px0, px1, px2, px3 = _ld_u32x4(x_addr + x_sb + pkb0)
                    a01 = _dot8_bf16x8(pu0, pu1, pu2, pu3, px0, px1, px2, px3, a01)
                    a11 = _dot8_bf16x8(pv0, pv1, pv2, pv3, px0, px1, px2, px3, a11)
                if cutlass.const_expr(self.m_static >= 3):
                    px0, px1, px2, px3 = _ld_u32x4(x_addr + x_sb * Int64(2) + pkb0)
                    a02 = _dot8_bf16x8(pu0, pu1, pu2, pu3, px0, px1, px2, px3, a02)
                    a12 = _dot8_bf16x8(pv0, pv1, pv2, pv3, px0, px1, px2, px3, a12)
            elif cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()

            start_it = 1 if (self.use_pdl and self.k_dim >= 256) else 0
            for it in cutlass.range_constexpr(start_it, iters):
                k = it * 256 + lane * 8
                if k < self.k_dim:
                    kb = Int64(k) * Int64(2)
                    lu0, lu1, lu2, lu3 = _ld_u32x4(w_r0 + kb)
                    lv0, lv1, lv2, lv3 = _ld_u32x4(w_r1 + kb)
                    lx0, lx1, lx2, lx3 = _ld_u32x4(x_addr + kb)
                    a00 = _dot8_bf16x8(lu0, lu1, lu2, lu3, lx0, lx1, lx2, lx3, a00)
                    a10 = _dot8_bf16x8(lv0, lv1, lv2, lv3, lx0, lx1, lx2, lx3, a10)
                    if cutlass.const_expr(self.m_static >= 2):
                        lx0, lx1, lx2, lx3 = _ld_u32x4(x_addr + x_sb + kb)
                        a01 = _dot8_bf16x8(lu0, lu1, lu2, lu3, lx0, lx1, lx2, lx3, a01)
                        a11 = _dot8_bf16x8(lv0, lv1, lv2, lv3, lx0, lx1, lx2, lx3, a11)
                    if cutlass.const_expr(self.m_static >= 3):
                        lx0, lx1, lx2, lx3 = _ld_u32x4(x_addr + x_sb * Int64(2) + kb)
                        a02 = _dot8_bf16x8(lu0, lu1, lu2, lu3, lx0, lx1, lx2, lx3, a02)
                        a12 = _dot8_bf16x8(lv0, lv1, lv2, lv3, lx0, lx1, lx2, lx3, a12)

            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_launch_dependents()

            for off in (16, 8, 4, 2, 1):
                a00 = a00 + cute.arch.shuffle_sync_bfly(a00, offset=off)
                a10 = a10 + cute.arch.shuffle_sync_bfly(a10, offset=off)
                if cutlass.const_expr(self.m_static >= 2):
                    a01 = a01 + cute.arch.shuffle_sync_bfly(a01, offset=off)
                    a11 = a11 + cute.arch.shuffle_sync_bfly(a11, offset=off)
                if cutlass.const_expr(self.m_static >= 3):
                    a02 = a02 + cute.arch.shuffle_sync_bfly(a02, offset=off)
                    a12 = a12 + cute.arch.shuffle_sync_bfly(a12, offset=off)

            if lane == 0:
                _st_bf16(out_addr + n0_64 * Int64(2), a00)
                if has_n1:
                    _st_bf16(out_addr + n1_64 * Int64(2), a10)
                if cutlass.const_expr(self.m_static >= 2):
                    _st_bf16(out_addr + out_sb + n0_64 * Int64(2), a01)
                    if has_n1:
                        _st_bf16(out_addr + out_sb + n1_64 * Int64(2), a11)
                if cutlass.const_expr(self.m_static >= 3):
                    _st_bf16(out_addr + out_sb * Int64(2) + n0_64 * Int64(2), a02)
                    if has_n1:
                        _st_bf16(out_addr + out_sb * Int64(2) + n1_64 * Int64(2), a12)


def _set_prefix(ker, cls) -> None:
    if hasattr(ker.kernel, "set_name_prefix"):
        ker.kernel.set_name_prefix(
            cls.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
        )


@functools.lru_cache(maxsize=64)
def _compile_dense(m_static: int, k_dim: int, warps_per_cta: int = 1, use_f16x2: bool = False):
    from ..moe.tp_nvls_sm90 import _FastCuteLauncher

    ker = Mxfp8DenseGemvSm90Kernel(m_static, k_dim, warps_per_cta, use_f16x2)
    _set_prefix(ker, Mxfp8DenseGemvSm90Kernel)
    from cuda.bindings import driver as _drv
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0),
        Int32(0), Int64(0), Int64(0), Int64(0), Int64(0),
        _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 4 + ("i32",) + ("i64",) * 4)


@functools.lru_cache(maxsize=64)
def _compile_dense_128(m_static: int, k_dim: int, warps_per_cta: int = 1):
    from ..moe.tp_nvls_sm90 import _FastCuteLauncher

    ker = Mxfp8Dense128GemvSm90Kernel(m_static, k_dim, warps_per_cta)
    _set_prefix(ker, Mxfp8Dense128GemvSm90Kernel)
    from cuda.bindings import driver as _drv
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0),
        Int32(0), Int64(0), Int64(0), Int64(0), Int64(0),
        _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 4 + ("i32",) + ("i64",) * 4)


@functools.lru_cache(maxsize=64)
def _compile_bf16_dense(m_static: int, k_dim: int, warps_per_cta: int = 1):
    from ..moe.tp_nvls_sm90 import _FastCuteLauncher

    ker = Bf16DenseGemvSm90Kernel(m_static, k_dim, warps_per_cta)
    _set_prefix(ker, Bf16DenseGemvSm90Kernel)
    from cuda.bindings import driver as _drv
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0),
        Int32(0), Int64(0), Int64(0), Int64(0),
        _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 3 + ("i32",) + ("i64",) * 3)


@functools.lru_cache(maxsize=64)
def _compile_bf16_ksplit(m_static: int, k_dim: int, split_k: int = 4, out_f32: bool = False):
    from ..moe.tp_nvls_sm90 import _FastCuteLauncher

    ker = Bf16KSplitGemvSm90Kernel(m_static, k_dim, split_k, out_f32=out_f32)
    _set_prefix(ker, Bf16KSplitGemvSm90Kernel)
    from cuda.bindings import driver as _drv
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0),
        Int32(0), Int64(0), Int64(0), Int64(0),
        _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 3 + ("i32",) + ("i64",) * 3)


@functools.lru_cache(maxsize=32)
def _compile_moe_fc1_128(k_dim: int, topk: int, clamp: float, warps_per_cta: int = 4):
    from ..moe.tp_nvls_sm90 import _FastCuteLauncher

    ker = Mxfp8MoePair128Fc1Sm90Kernel(k_dim, topk, clamp, warps_per_cta)
    _set_prefix(ker, Mxfp8MoePair128Fc1Sm90Kernel)
    from cuda.bindings import driver as _drv
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Int32(0),
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 6 + ("i32",) * 4 + ("i64",) * 6)


@functools.lru_cache(maxsize=32)
def _compile_moe_fc2_128(k_dim: int, topk: int, warps_per_cta: int = 4):
    from ..moe.tp_nvls_sm90 import _FastCuteLauncher

    ker = Mxfp8MoePair128Fc2Sm90Kernel(k_dim, topk, warps_per_cta)
    _set_prefix(ker, Mxfp8MoePair128Fc2Sm90Kernel)
    from cuda.bindings import driver as _drv
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Int32(0),
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 5 + ("i32",) * 4 + ("i64",) * 6)


def _pick_bf16_split_k(m: int, n: int, k: int) -> int:
    if n <= 1536 and k >= 2048:
        return 8
    if m == 1 and k >= 2048 and n >= 4096:
        return 8
    if m >= 2 and 1536 < n <= 3072 and k >= 4096:
        return 2
    return 4


def warmup_cute_dense_gemv_sm90(
    k_dims: tuple[int, ...] = (1024, 1792, 2560, 3584, 4096, 5632, 7168),
    moe_latent: int = 1024,
    moe_inter: int = 2560,
    moe_topk: int = 8,
    moe_clamp: float = 7.0,
    bf16_shapes: tuple[tuple[int, int], ...] = (),
    use_128_dense: bool = False,
    router_f32_shapes: tuple[tuple[int, int], ...] = (),
) -> None:
    """Pre-compile CuTe DSL LDG.E.128 Dense, K-Split BF16 & 4-Row Pair-Grid MoE kernels during startup."""
    for k in k_dims:
        if k > 0 and k % 128 == 0:
            for m in (1, 2, 3, 4):
                if use_128_dense:
                    _compile_dense_128(m, k, 1)
                else:
                    _compile_dense(m, k, 1, use_f16x2=False)
    for n, k in bf16_shapes:
        if k >= 512 and k % 128 == 0:
            for m in (1, 2, 3):
                if n >= 16384:
                    _compile_bf16_dense(m, k, 1 if m == 1 else 2)
                else:
                    _compile_bf16_ksplit(m, k, _pick_bf16_split_k(m, n, k))
    for n, k in router_f32_shapes:
        if k >= 2048 and k % 128 == 0:
            for m in (1, 2, 3):
                _compile_bf16_ksplit(m, k, _pick_bf16_split_k(m, n, k), out_f32=True)
    if moe_latent % 512 == 0 and moe_inter % 512 == 0:
        _compile_moe_fc1_128(moe_latent, moe_topk, float(moe_clamp), 4)
        _compile_moe_fc2_128(moe_inter, moe_topk, 4)


def mxfp8_cute_dense_128_gemv_sm90(
    x: torch.Tensor,
    weight_128: torch.Tensor,
    weight_scale_128: torch.Tensor,
    out_features: int | None = None,
    warps_per_cta: int = 1,
) -> torch.Tensor:
    """Zero-UE8M0-ALU CuTe LDG.E.128 GEMV for 128x128 pre-aligned dense MXFP8 weights (M=1..4)."""
    M, K = x.shape
    N = int(out_features) if out_features is not None else weight_128.shape[0]
    assert 1 <= M <= 4 and K % 128 == 0 and x.dtype == torch.bfloat16
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    launcher = _compile_dense_128(M, K, warps_per_cta)
    launcher.launch(
        (
            x.data_ptr(),
            weight_128.data_ptr(),
            weight_scale_128.data_ptr(),
            out.data_ptr(),
            N,
            x.stride(0) * 2,
            weight_128.stride(0),
            weight_scale_128.stride(0) * 4,
            out.stride(0) * 2,
        ),
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    return out


def mxfp8_cute_dense_gemv_sm90(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, warps_per_cta: int = 1
) -> torch.Tensor:
    M, K = x.shape
    N = weight.shape[0]
    assert 1 <= M <= 4 and K % 32 == 0 and x.dtype == torch.bfloat16
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    launcher = _compile_dense(M, K, warps_per_cta, use_f16x2=False)
    launcher.launch(
        (
            x.data_ptr(),
            weight.data_ptr(),
            weight_scale.data_ptr(),
            out.data_ptr(),
            N,
            x.stride(0) * 2,
            weight.stride(0),
            weight_scale.stride(0),
            out.stride(0) * 2,
        ),
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    return out


def bf16_cute_dense_gemv_f32_sm90(
    x: torch.Tensor, weight_nk: torch.Tensor
) -> torch.Tensor:
    """In-CTA K-split CuTe LDG.E.128 BF16 GEMV writing exact FP32 logits (for MoE router M=1..3)."""
    M, K = x.shape
    N = weight_nk.shape[0]
    assert 1 <= M <= 3 and K % 128 == 0 and x.dtype == torch.bfloat16
    out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    launcher = _compile_bf16_ksplit(M, K, _pick_bf16_split_k(M, N, K), out_f32=True)
    launcher.launch(
        (
            x.data_ptr(),
            weight_nk.data_ptr(),
            out.data_ptr(),
            N,
            x.stride(0) * 2,
            weight_nk.stride(0) * 2,
            out.stride(0) * 4,
        ),
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    return out


def bf16_cute_dense_gemv_sm90(
    x: torch.Tensor, weight_nk: torch.Tensor, warps_per_cta: int = 1
) -> torch.Tensor:
    """High-occupancy LDG.E.128 BF16 GEMV (in-CTA K-split for QKV/O/Latent, 4.07 TB/s for LMHead)."""
    M, K = x.shape
    N = weight_nk.shape[0]
    assert 1 <= M <= 3 and K % 128 == 0 and x.dtype == torch.bfloat16
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if N >= 16384:
        launcher = _compile_bf16_dense(M, K, 1 if M == 1 else 2)
    else:
        launcher = _compile_bf16_ksplit(M, K, _pick_bf16_split_k(M, N, K))
    launcher.launch(
        (
            x.data_ptr(),
            weight_nk.data_ptr(),
            out.data_ptr(),
            N,
            x.stride(0) * 2,
            weight_nk.stride(0) * 2,
            out.stride(0) * 2,
        ),
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    return out


def mxfp8_cute_moe_pair128_sm90(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale_128: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale_128: torch.Tensor,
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
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    l1 = _compile_moe_fc1_128(latent, topk, float(clamp), warps_per_cta)
    l1.launch(
        (
            x.data_ptr(),
            expert_ids.data_ptr(),
            scores.data_ptr(),
            up_weight.data_ptr(),
            up_scale_128.data_ptr(),
            inter_buf.data_ptr(),
            n_pairs,
            ep_start,
            num_local,
            inter_dim,
            x.stride(0) * 2,
            up_weight.stride(0),
            up_weight.stride(1),
            up_scale_128.stride(0) * 4,
            up_scale_128.stride(1) * 4,
            inter_buf.stride(0) * 2,
        ),
        stream_ptr,
    )
    out = torch.zeros((T, latent), dtype=torch.float32, device=x.device)
    l2 = _compile_moe_fc2_128(inter_dim, topk, warps_per_cta)
    l2.launch(
        (
            inter_buf.data_ptr(),
            expert_ids.data_ptr(),
            down_weight.data_ptr(),
            down_scale_128.data_ptr(),
            out.data_ptr(),
            n_pairs,
            ep_start,
            num_local,
            latent,
            inter_buf.stride(0) * 2,
            down_weight.stride(0),
            down_weight.stride(1),
            down_scale_128.stride(0) * 4,
            down_scale_128.stride(1) * 4,
            out.stride(0) * 4,
        ),
        stream_ptr,
    )
    return out
