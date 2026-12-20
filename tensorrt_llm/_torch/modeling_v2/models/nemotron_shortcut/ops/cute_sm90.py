# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) CuTe DSL elementwise, routing, wide-residual, and MoE act-quant kernels."""

from __future__ import annotations

import functools
import os

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

_USE_CUTE_OPS = os.environ.get("TLLM_SHORTCUT_SM90_CUTE_OPS", "1") != "0"

_CUTE_READY = False
try:
    from cuda.bindings import driver as _drv
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32, Uint64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    _SmemAllocator = (
        getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
        or cutlass.utils.SmemAllocator
    )
    _CUTE_READY = True
except Exception as _exc:
    logger.debug("SM90 CuTe DSL auxiliary ops unavailable: %s", _exc)


if _CUTE_READY:

    @dsl_user_op
    def _ld_u32x2_cs(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.i32(), T.i32()]),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.global.cs.v2.u32 {$0, $1}, [$2];",
            constraints="=r,=r,l",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _ld_u32x2_nc(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.i32(), T.i32()]),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.global.nc.v2.u32 {$0, $1}, [$2];",
            constraints="=r,=r,l",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _ld_u32x4(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
            constraints="=r,=r,=r,=r,l",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), st, [2], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), st, [3], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _ld_f32x4(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
            constraints="=f,=f,=f,=f,l",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(T.f32(), st, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), st, [2], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), st, [3], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _ld_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[addr.ir_value(loc=loc, ip=ip)],
                asm_string="ld.global.nc.s32 $0, [$1];",
                constraints="=r,l",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[addr.ir_value(loc=loc, ip=ip)],
                asm_string="ld.global.nc.f32 $0, [$1];",
                constraints="=f,l",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_u32_cs(addr: Int64, v: Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
            asm_string="st.global.cs.u32 [$0], $1;",
            constraints="l,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_u32x2_cs(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[
                addr.ir_value(loc=loc, ip=ip),
                v0.ir_value(loc=loc, ip=ip),
                v1.ir_value(loc=loc, ip=ip),
            ],
            asm_string="st.global.cs.v2.u32 [$0], {$1, $2};",
            constraints="l,r,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_u32x4_cs(
        addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
    ):
        llvm.inline_asm(
            res=None,
            operands_=[
                addr.ir_value(loc=loc, ip=ip),
                v0.ir_value(loc=loc, ip=ip),
                v1.ir_value(loc=loc, ip=ip),
                v2.ir_value(loc=loc, ip=ip),
                v3.ir_value(loc=loc, ip=ip),
            ],
            asm_string="st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
            constraints="l,r,r,r,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_f32x4(
        addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
    ):
        llvm.inline_asm(
            res=None,
            operands_=[
                addr.ir_value(loc=loc, ip=ip),
                a.ir_value(loc=loc, ip=ip),
                b.ir_value(loc=loc, ip=ip),
                c.ir_value(loc=loc, ip=ip),
                d.ir_value(loc=loc, ip=ip),
            ],
            asm_string="st.global.v4.f32 [$0], {$1, $2, $3, $4};",
            constraints="l,f,f,f,f",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_i32(addr: Int64, v: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
            asm_string="st.global.s32 [$0], $1;",
            constraints="l,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_f32_cs(addr: Int64, v: Float32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
            asm_string="st.global.cs.f32 [$0], $1;",
            constraints="l,f",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_f32(addr: Int64, v: Float32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
            asm_string="st.global.f32 [$0], $1;",
            constraints="l,f",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _bf16x2_to_f32x2(u: Uint32, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.f32(), T.f32()]),
            operands_=[u.ir_value(loc=loc, ip=ip)],
            asm_string=(
                "{\n\t.reg .b32 lo, hi;\n\t"
                "shl.b32 lo, $2, 16;\n\t"
                "and.b32 hi, $2, 0xffff0000;\n\t"
                "mov.b32 $0, lo;\n\t"
                "mov.b32 $1, hi;\n\t}"
            ),
            constraints="=f,=f,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(T.f32(), st, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _f32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
                asm_string="cvt.rn.bf16x2.f32 $0, $2, $1;",
                constraints="=r,f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _round_bf16_f32(a: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[a.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t.reg .b16 h;\n\t.reg .b32 b;\n\t"
                    "cvt.rn.bf16.f32 h, $1;\n\t"
                    "cvt.u32.u16 b, h;\n\t"
                    "shl.b32 b, b, 16;\n\t"
                    "mov.b32 $0, b;\n\t}"
                ),
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _f32x4_to_e4m3x4(
        a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
    ) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[
                    a.ir_value(loc=loc, ip=ip),
                    b.ir_value(loc=loc, ip=ip),
                    c.ir_value(loc=loc, ip=ip),
                    d.ir_value(loc=loc, ip=ip),
                ],
                asm_string=(
                    "{\n\t.reg .b16 lo, hi;\n\t"
                    "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                    "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\t"
                    "mov.b32 $0, {lo, hi};\n\t}"
                ),
                constraints="=r,f,f,f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_bfly_f32(v: Float32, delta: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[v.ir_value(loc=loc, ip=ip), delta.ir_value(loc=loc, ip=ip)],
                asm_string="shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
                constraints="=f,f,r",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_bfly_max_f32(v: Float32, delta: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[v.ir_value(loc=loc, ip=ip), delta.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t.reg .f32 o;\n\t"
                    "shfl.sync.bfly.b32 o, $1, $2, 31, 0xffffffff;\n\t"
                    "max.f32 $0, $1, o;\n\t}"
                ),
                constraints="=f,f,r",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _silu_f32_exact(g: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[g.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t.reg .f32 ng, t, e, den, sig;\n\t"
                    "neg.f32 ng, $1;\n\t"
                    "mul.rn.f32 t, ng, 0f3fb8aa3b;\n\t"
                    "ex2.approx.ftz.f32 e, t;\n\t"
                    "add.rn.f32 den, e, 0f3f800000;\n\t"
                    "div.rn.f32 sig, 0f3f800000, den;\n\t"
                    "mul.rn.f32 $0, $1, sig;\n\t}"
                ),
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _sigmoid_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[x.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t.reg .f32 negx, t, e, den;\n\t"
                    "neg.f32 negx, $1;\n\t"
                    "mul.f32 t, negx, 0f3fb8aa3b;\n\t"
                    "ex2.approx.ftz.f32 e, t;\n\t"
                    "add.f32 den, e, 0f3f800000;\n\t"
                    "div.rn.f32 $0, 0f3f800000, den;\n\t}"
                ),
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rsqrt_f32_nr(a: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[a.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t.reg .f32 y, y2, ay2, half_a, corr;\n\t"
                    "rsqrt.approx.f32 y, $1;\n\t"
                    "mul.rn.f32 half_a, $1, 0f3f000000;\n\t"
                    "mul.rn.f32 y2, y, y;\n\t"
                    "mul.rn.f32 ay2, half_a, y2;\n\t"
                    "sub.rn.f32 corr, 0f3fc00000, ay2;\n\t"
                    "mul.rn.f32 $0, y, corr;\n\t}"
                ),
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _tanh_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[x.ir_value(loc=loc, ip=ip)],
                asm_string="tanh.approx.f32 $0, $1;",
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
                asm_string="max.f32 $0, $1, $2;",
                constraints="=f,f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _abs_f32(a: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[a.ir_value(loc=loc, ip=ip)],
                asm_string="abs.f32 $0, $1;",
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
                asm_string="div.rn.f32 $0, $1, $2;",
                constraints="=f,f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _min_i32(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
                asm_string="min.s32 $0, $1, $2;",
                constraints="=r,r,r",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _zero_if_ge_f32(val: Float32, idx: Int32, lim: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[
                    val.ir_value(loc=loc, ip=ip),
                    idx.ir_value(loc=loc, ip=ip),
                    lim.ir_value(loc=loc, ip=ip),
                ],
                asm_string="{\n\t.reg .pred p;\n\tsetp.lt.s32 p, $2, $3;\n\tselp.f32 $0, $1, 0f00000000, p;\n\t}",
                constraints="=f,f,r,r",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _radix_key_u64(val: Float32, expert: Int32, *, loc=None, ip=None) -> Uint64:
        return Uint64(
            llvm.inline_asm(
                res=T.i64(),
                operands_=[val.ir_value(loc=loc, ip=ip), expert.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t"
                    ".reg .pred p_nan, p_neg;\n\t"
                    ".reg .b32 b, flip, k, inv_e;\n\t"
                    ".reg .u64 k64, e64;\n\t"
                    "setp.nan.f32 p_nan, $1, $1;\n\t"
                    "mov.b32 b, $1;\n\t"
                    "setp.lt.s32 p_neg, b, 0;\n\t"
                    "selp.b32 flip, 0xffffffff, 0x80000000, p_neg;\n\t"
                    "xor.b32 k, b, flip;\n\t"
                    "selp.b32 k, 0xffffffff, k, p_nan;\n\t"
                    "sub.u32 inv_e, 65535, $2;\n\t"
                    "cvt.u64.u32 k64, k;\n\t"
                    "shl.b64 k64, k64, 16;\n\t"
                    "cvt.u64.u32 e64, inv_e;\n\t"
                    "or.b64 $0, k64, e64;\n\t"
                    "}"
                ),
                constraints="=l,f,r",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _max_u64_f32(ak: Uint64, al: Float32, bk: Uint64, bl: Float32, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.i64(), T.f32()]),
            operands_=[
                ak.ir_value(loc=loc, ip=ip),
                al.ir_value(loc=loc, ip=ip),
                bk.ir_value(loc=loc, ip=ip),
                bl.ir_value(loc=loc, ip=ip),
            ],
            asm_string=(
                "{\n\t.reg .pred p;\n\t"
                "setp.gt.u64 p, $4, $2;\n\t"
                "selp.u64 $0, $4, $2, p;\n\t"
                "selp.f32 $1, $5, $3, p;\n\t}"
            ),
            constraints="=l,=f,l,f,l,f",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Uint64(llvm.extractvalue(T.i64(), st, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _zero_if_eq_u64(cur: Uint64, tgt: Uint64, *, loc=None, ip=None) -> Uint64:
        return Uint64(
            llvm.inline_asm(
                res=T.i64(),
                operands_=[cur.ir_value(loc=loc, ip=ip), tgt.ir_value(loc=loc, ip=ip)],
                asm_string="{\n\t.reg .pred p;\n\tsetp.eq.u64 p, $1, $2;\n\tselp.u64 $0, 0, $1, p;\n\t}",
                constraints="=l,l,l",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _sel_if_lane_eq(
        lane: Int32,
        k: Int32,
        cur_id: Int32,
        cur_lg: Float32,
        win_k: Uint64,
        win_lg: Float32,
        *,
        loc=None,
        ip=None,
    ):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.i32(), T.f32()]),
            operands_=[
                lane.ir_value(loc=loc, ip=ip),
                k.ir_value(loc=loc, ip=ip),
                cur_id.ir_value(loc=loc, ip=ip),
                cur_lg.ir_value(loc=loc, ip=ip),
                win_k.ir_value(loc=loc, ip=ip),
                win_lg.ir_value(loc=loc, ip=ip),
            ],
            asm_string=(
                "{\n\t"
                ".reg .pred p;\n\t"
                ".reg .u32 low, wid;\n\t"
                "setp.eq.s32 p, $2, $3;\n\t"
                "cvt.u32.u64 low, $6;\n\t"
                "and.b32 low, low, 0xffff;\n\t"
                "sub.u32 wid, 65535, low;\n\t"
                "selp.s32 $0, wid, $4, p;\n\t"
                "selp.f32 $1, $7, $5, p;\n\t"
                "}"
            ),
            constraints="=r,=f,r,r,r,f,l,f",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _shfl_bfly_u64_f32_max(k: Uint64, lg: Float32, delta: Int32, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.i64(), T.f32()]),
            operands_=[
                k.ir_value(loc=loc, ip=ip),
                lg.ir_value(loc=loc, ip=ip),
                delta.ir_value(loc=loc, ip=ip),
            ],
            asm_string=(
                "{\n\t"
                ".reg .b32 lo, hi, olo, ohi;\n\t"
                ".reg .u64 ok;\n\t"
                ".reg .f32 olg;\n\t"
                ".reg .pred p;\n\t"
                "mov.b64 {lo, hi}, $2;\n\t"
                "shfl.sync.bfly.b32 olo, lo, $4, 31, 0xffffffff;\n\t"
                "shfl.sync.bfly.b32 ohi, hi, $4, 31, 0xffffffff;\n\t"
                "mov.b64 ok, {olo, ohi};\n\t"
                "shfl.sync.bfly.b32 olg, $3, $4, 31, 0xffffffff;\n\t"
                "setp.gt.u64 p, ok, $2;\n\t"
                "selp.u64 $0, ok, $2, p;\n\t"
                "selp.f32 $1, olg, $3, p;\n\t"
                "}"
            ),
            constraints="=l,=f,l,f,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Uint64(llvm.extractvalue(T.i64(), st, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gdc_wait(*, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[],
            asm_string="griddepcontrol.wait;",
            constraints="~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _gdc_launch_dependents(*, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[],
            asm_string="griddepcontrol.launch_dependents;",
            constraints="~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    class GatedRmsnormSm90Kernel:
        """Zero-SMEM coalesced CuTe DSL BF16 gated RMSNorm (dv=64, exact butterfly reduction)."""

        def __init__(self, heads: int, dv: int, block_r: int, eps: float, use_pdl: bool):
            assert dv == 64 and block_r % 8 == 0
            self.heads = heads
            self.dv = dv
            self.block_r = block_r
            self.iters = block_r // 8
            self.eps = float(eps)
            self.use_pdl = use_pdl

        @cute.jit
        def __call__(
            self,
            x_ptr: Int64,
            z_ptr: Int64,
            w_ptr: Int64,
            out_ptr: Int64,
            M: Int32,
            x_stride_bytes: Int64,
            z_stride_bytes: Int64,
            stream,
        ):
            grid_r = (M + Int32(self.block_r - 1)) // Int32(self.block_r)
            self.kernel(
                x_ptr, z_ptr, w_ptr, out_ptr, M, x_stride_bytes, z_stride_bytes
            ).launch(
                grid=(grid_r, self.heads, 1),
                block=(128, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            x_ptr: Int64,
            z_ptr: Int64,
            w_ptr: Int64,
            out_ptr: Int64,
            M: Int32,
            x_stride_bytes: Int64,
            z_stride_bytes: Int64,
        ):
            tid, _, _ = cute.arch.thread_idx()
            bx, head, _ = cute.arch.block_idx()
            if cutlass.const_expr(self.use_pdl):
                _gdc_wait()

            row_in_pass = tid >> Int32(4)
            sublane = tid & Int32(15)
            col_bytes = Int64(head * self.dv + sublane * Int32(4)) * Int64(2)

            wu0, wu1 = _ld_u32x2_nc(w_ptr + col_bytes)
            s0, s1 = _bf16x2_to_f32x2(wu0)
            s2, s3 = _bf16x2_to_f32x2(wu1)

            out_row_stride = Int64(self.heads * self.dv * 2)
            r0 = bx * Int32(self.block_r) + row_in_pass
            inv_dv = Float32(1.0 / float(self.dv))
            eps_f = Float32(self.eps)

            for it in cutlass.range_constexpr(self.iters):
                r = r0 + Int32(it * 8)
                if r < M:
                    r64 = Int64(r)
                    xu0, xu1 = _ld_u32x2_cs(x_ptr + r64 * x_stride_bytes + col_bytes)
                    zu0, zu1 = _ld_u32x2_cs(z_ptr + r64 * z_stride_bytes + col_bytes)
                    v0, v1 = _bf16x2_to_f32x2(xu0)
                    v2, v3 = _bf16x2_to_f32x2(xu1)
                    g0, g1 = _bf16x2_to_f32x2(zu0)
                    g2, g3 = _bf16x2_to_f32x2(zu1)

                    a0 = v0 * _silu_f32_exact(g0)
                    a1 = v1 * _silu_f32_exact(g1)
                    a2 = v2 * _silu_f32_exact(g2)
                    a3 = v3 * _silu_f32_exact(g3)

                    q0 = a0 * a0
                    q1 = a1 * a1
                    q2 = a2 * a2
                    q3 = a3 * a3

                    for lv in cutlass.range_constexpr(4):
                        d = 8 >> lv
                        q0 = q0 + _shfl_bfly_f32(q0, Int32(d))
                        q1 = q1 + _shfl_bfly_f32(q1, Int32(d))
                        q2 = q2 + _shfl_bfly_f32(q2, Int32(d))
                        q3 = q3 + _shfl_bfly_f32(q3, Int32(d))
                    ssum = (q0 + q2) + (q1 + q3)
                    inv_rms = _rsqrt_f32_nr(ssum * inv_dv + eps_f)

                    ou0 = _f32x2_to_bf16x2((a0 * inv_rms) * s0, (a1 * inv_rms) * s1)
                    ou1 = _f32x2_to_bf16x2((a2 * inv_rms) * s2, (a3 * inv_rms) * s3)
                    _st_u32x2_cs(out_ptr + r64 * out_row_stride + col_bytes, ou0, ou1)

            if cutlass.const_expr(self.use_pdl):
                _gdc_launch_dependents()

    class MaskedActQuantSm90Kernel:
        """Persistent CuTe DSL soft-clamped ReLU^2 * score + 1x128 FP8 quant over active expert slots."""

        def __init__(
            self,
            e_loc: int,
            inter: int,
            clamp: float,
            kb_chunk: int,
            num_ctas: int,
            use_pdl: bool,
        ):
            assert 1 <= e_loc <= 128 and inter % 128 == 0
            self.e_loc = e_loc
            self.bsearch_steps = max(1, (e_loc - 1).bit_length())
            self.inter = inter
            self.num_kb = inter // 128
            assert self.num_kb % kb_chunk == 0
            self.kb_chunk = kb_chunk
            self.num_kchunks = self.num_kb // kb_chunk
            self.clamp = float(clamp)
            self.inv_clamp = 1.0 / float(clamp)
            self.num_ctas = num_ctas
            self.use_pdl = use_pdl

        @cute.jit
        def __call__(
            self,
            h_ptr: Int64,
            masked_m_ptr: Int64,
            slot_score_ptr: Int64,
            a2_ptr: Int64,
            sa2_ptr: Int64,
            max_m: Int32,
            h_stride_e_bytes: Int64,
            h_stride_m_bytes: Int64,
            a2_stride_e_bytes: Int64,
            a2_stride_m_bytes: Int64,
            sa2_stride_e_bytes: Int64,
            sa2_stride_k_bytes: Int64,
            stream,
        ):
            self.kernel(
                h_ptr,
                masked_m_ptr,
                slot_score_ptr,
                a2_ptr,
                sa2_ptr,
                max_m,
                h_stride_e_bytes,
                h_stride_m_bytes,
                a2_stride_e_bytes,
                a2_stride_m_bytes,
                sa2_stride_e_bytes,
                sa2_stride_k_bytes,
            ).launch(
                grid=(self.num_ctas, 1, 1),
                block=(128, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            h_ptr: Int64,
            masked_m_ptr: Int64,
            slot_score_ptr: Int64,
            a2_ptr: Int64,
            sa2_ptr: Int64,
            max_m: Int32,
            h_stride_e_bytes: Int64,
            h_stride_m_bytes: Int64,
            a2_stride_e_bytes: Int64,
            a2_stride_m_bytes: Int64,
            sa2_stride_e_bytes: Int64,
            sa2_stride_k_bytes: Int64,
        ):
            tid, _, _ = cute.arch.thread_idx()
            bx, _, _ = cute.arch.block_idx()
            if cutlass.const_expr(self.use_pdl):
                _gdc_wait()

            smem = _SmemAllocator()
            ends = smem.allocate_tensor(
                Int32, cute.make_layout((self.e_loc,)), byte_alignment=16
            )

            if tid < Int32(self.e_loc):
                ends[tid] = _ld_i32(masked_m_ptr + Int64(tid) * Int64(4))
            cute.arch.sync_threads()

            if tid == Int32(0):
                run = Int32(0)
                for i in cutlass.range_constexpr(self.e_loc):
                    run = run + ends[i]
                    ends[i] = run
            cute.arch.sync_threads()

            total_slots = ends[self.e_loc - 1]
            total_tasks = total_slots * Int32(self.num_kchunks)

            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            stride = Int32(self.num_ctas * 4)
            task = bx * Int32(4) + warp

            clamp_f = Float32(self.clamp)
            inv_clamp_f = Float32(self.inv_clamp)
            zero_f = Float32(0.0)
            eps_f = Float32(1e-12)
            inv_448 = Float32(1.0 / 448.0)
            f448 = Float32(448.0)
            max_m64 = Int64(max_m)
            lane4 = Int64(lane * Int32(4))

            while task < total_tasks:
                slot_g = task // Int32(self.num_kchunks)
                kchunk = task - slot_g * Int32(self.num_kchunks)

                lo = Int32(0)
                hi = Int32(self.e_loc - 1)
                for _ in cutlass.range_constexpr(self.bsearch_steps):
                    mid = (lo + hi) >> Int32(1)
                    if ends[mid] > slot_g:
                        hi = mid
                    else:
                        lo = mid + Int32(1)
                e = lo
                prev_end = Int32(0)
                if e > Int32(0):
                    prev_end = ends[e - Int32(1)]
                s_local = slot_g - prev_end
                e64 = Int64(e)
                s64 = Int64(s_local)

                sc = _ld_f32(slot_score_ptr + (e64 * max_m64 + s64) * Int64(4))
                h_row_base = h_ptr + e64 * h_stride_e_bytes + s64 * h_stride_m_bytes
                a2_row_base = a2_ptr + e64 * a2_stride_e_bytes + s64 * a2_stride_m_bytes
                sa2_row_base = sa2_ptr + e64 * sa2_stride_e_bytes + s64 * Int64(4)
                kb0 = kchunk * Int32(self.kb_chunk)

                for dk in cutlass.range_constexpr(self.kb_chunk):
                    kb = kb0 + Int32(dk)
                    col = Int64(kb) * Int64(128) + lane4
                    hu0, hu1 = _ld_u32x2_cs(h_row_base + col * Int64(2))
                    v0, v1 = _bf16x2_to_f32x2(hu0)
                    v2, v3 = _bf16x2_to_f32x2(hu1)

                    l0 = _round_bf16_f32(
                        clamp_f * _tanh_approx_f32(_max_f32(v0, zero_f) * inv_clamp_f)
                    )
                    l1 = _round_bf16_f32(
                        clamp_f * _tanh_approx_f32(_max_f32(v1, zero_f) * inv_clamp_f)
                    )
                    l2 = _round_bf16_f32(
                        clamp_f * _tanh_approx_f32(_max_f32(v2, zero_f) * inv_clamp_f)
                    )
                    l3 = _round_bf16_f32(
                        clamp_f * _tanh_approx_f32(_max_f32(v3, zero_f) * inv_clamp_f)
                    )

                    sq0 = _round_bf16_f32(l0 * l0) * sc
                    sq1 = _round_bf16_f32(l1 * l1) * sc
                    sq2 = _round_bf16_f32(l2 * l2) * sc
                    sq3 = _round_bf16_f32(l3 * l3) * sc

                    am = _max_f32(
                        _max_f32(_abs_f32(sq0), _abs_f32(sq1)),
                        _max_f32(_abs_f32(sq2), _abs_f32(sq3)),
                    )
                    for lv in cutlass.range_constexpr(5):
                        am = _shfl_bfly_max_f32(am, Int32(16 >> lv))
                    am = _max_f32(am, eps_f)
                    inv_sc = _div_rn_f32(f448, am)
                    q4 = _f32x4_to_e4m3x4(sq0 * inv_sc, sq1 * inv_sc, sq2 * inv_sc, sq3 * inv_sc)
                    _st_u32_cs(a2_row_base + col, q4)
                    if lane == Int32(0):
                        _st_f32_cs(sa2_row_base + Int64(kb) * sa2_stride_k_bytes, am * inv_448)

                task = task + stride

            if cutlass.const_expr(self.use_pdl):
                _gdc_launch_dependents()

    class SelectExpertsSm90Kernel:
        """Warp-per-row CuTe DSL expert top-k selection with 128-bit loads and exact radix tie-break."""

        def __init__(
            self,
            experts: int,
            splits: int,
            topk: int,
            scale: float,
            warps_per_cta: int,
            use_pdl: bool,
        ):
            assert experts % 128 == 0 and experts <= 1024 and 1 <= topk <= 32
            self.experts = experts
            self.splits = splits
            self.topk = topk
            self.scale = float(scale)
            self.warps_per_cta = warps_per_cta
            self.use_pdl = use_pdl
            self.chunks = experts // 128

        @cute.jit
        def __call__(
            self,
            part_ptr: Int64,
            bias_ptr: Int64,
            w_ptr: Int64,
            ids_ptr: Int64,
            rows: Int32,
            split_stride: Int64,
            stream,
        ):
            n_ctas = (rows + Int32(self.warps_per_cta - 1)) // Int32(self.warps_per_cta)
            self.kernel(part_ptr, bias_ptr, w_ptr, ids_ptr, rows, split_stride).launch(
                grid=(n_ctas, 1, 1),
                block=(self.warps_per_cta * 32, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            part_ptr: Int64,
            bias_ptr: Int64,
            w_ptr: Int64,
            ids_ptr: Int64,
            rows: Int32,
            split_stride: Int64,
        ):
            tid, _, _ = cute.arch.thread_idx()
            pid, _, _ = cute.arch.block_idx()
            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            row = pid * Int32(self.warps_per_cta) + warp
            row_c = _min_i32(row, rows - Int32(1))
            if cutlass.const_expr(self.use_pdl):
                _gdc_wait()

            r64 = Int64(row_c)
            row_off = r64 * Int64(self.experts)
            lgs = []
            keys = []
            for c in cutlass.range_constexpr(self.chunks):
                e0 = Int32(c * 128) + (lane << Int32(2))
                b0, b1, b2, b3 = _ld_f32x4(bias_ptr + Int64(e0) * Int64(4))
                p0, p1, p2, p3 = _ld_f32x4(part_ptr + (row_off + Int64(e0)) * Int64(4))
                for s in cutlass.range_constexpr(1, self.splits):
                    q0, q1, q2, q3 = _ld_f32x4(
                        part_ptr + (Int64(s) * split_stride + row_off + Int64(e0)) * Int64(4)
                    )
                    p0 = p0 + q0
                    p1 = p1 + q1
                    p2 = p2 + q2
                    p3 = p3 + q3
                lgs.extend([p0, p1, p2, p3])
                keys.extend(
                    [
                        _radix_key_u64(p0 + b0, e0),
                        _radix_key_u64(p1 + b1, e0 + Int32(1)),
                        _radix_key_u64(p2 + b2, e0 + Int32(2)),
                        _radix_key_u64(p3 + b3, e0 + Int32(3)),
                    ]
                )

            my_id = Int32(0)
            my_lg = Float32(0.0)
            n_loc = self.chunks * 4
            for k in cutlass.range_constexpr(self.topk):
                bk = keys[0]
                bl = lgs[0]
                for j in cutlass.range_constexpr(1, n_loc):
                    bk, bl = _max_u64_f32(bk, bl, keys[j], lgs[j])
                bk, bl = _shfl_bfly_u64_f32_max(bk, bl, Int32(16))
                bk, bl = _shfl_bfly_u64_f32_max(bk, bl, Int32(8))
                bk, bl = _shfl_bfly_u64_f32_max(bk, bl, Int32(4))
                bk, bl = _shfl_bfly_u64_f32_max(bk, bl, Int32(2))
                bk, bl = _shfl_bfly_u64_f32_max(bk, bl, Int32(1))
                my_id, my_lg = _sel_if_lane_eq(lane, Int32(k), my_id, my_lg, bk, bl)
                keys = [_zero_if_eq_u64(keys[j], bk) for j in range(n_loc)]

            sc = _zero_if_ge_f32(_sigmoid_f32(my_lg), lane, Int32(self.topk))
            tot = sc
            if cutlass.const_expr(self.topk > 1):
                tot = tot + _shfl_bfly_f32(tot, Int32(1))
            if cutlass.const_expr(self.topk > 2):
                tot = tot + _shfl_bfly_f32(tot, Int32(2))
            if cutlass.const_expr(self.topk > 4):
                tot = tot + _shfl_bfly_f32(tot, Int32(4))
            if cutlass.const_expr(self.topk > 8):
                tot = tot + _shfl_bfly_f32(tot, Int32(8))
            if cutlass.const_expr(self.topk > 16):
                tot = tot + _shfl_bfly_f32(tot, Int32(16))
            if row < rows:
                if lane < Int32(self.topk):
                    out_off = (r64 * Int64(self.topk) + Int64(lane)) * Int64(4)
                    _st_i32(ids_ptr + out_off, my_id)
                    if cutlass.const_expr(self.topk > 1):
                        _st_f32(
                            w_ptr + out_off,
                            _div_rn_f32(sc, tot + Float32(1e-20)) * Float32(self.scale),
                        )
                    else:
                        _st_f32(w_ptr + out_off, sc * Float32(self.scale))

            if cutlass.const_expr(self.use_pdl):
                _gdc_launch_dependents()

    class WideResidualFp8Sm90Kernel:
        """128-bit vectorized fused wide-residual + 1-or-2 RMSNorm + inline 1x128 FP8 quant."""

        def __init__(
            self,
            hidden: int,
            num_reads: int,
            has_write: bool,
            has_u2: bool,
            store_streams: bool,
            wb0: bool,
            wf0: bool,
            wb1: bool,
            wf1: bool,
            threads: int,
            use_pdl: bool,
        ):
            assert hidden % 128 == 0 and threads in (128, 256)
            self.hidden = hidden
            self.v4_bf16 = hidden // 8
            self.num_reads = num_reads
            self.has_write = has_write
            self.has_u2 = has_u2
            self.store_streams = store_streams
            self.wb0, self.wf0, self.wb1, self.wf1 = wb0, wf0, wb1, wf1
            self.threads = threads
            self.warps = threads // 32
            self.iters = (self.v4_bf16 + threads - 1) // threads
            self.use_pdl = use_pdl

        @cute.jit
        def __call__(
            self,
            s_ptr: Int64,
            os_ptr: Int64,
            u_ptr: Int64,
            u2_ptr: Int64,
            wf_ptr: Int64,
            rtf_ptr: Int64,
            r0f_ptr: Int64,
            w0_ptr: Int64,
            out0_ptr: Int64,
            aq0_ptr: Int64,
            sa0_ptr: Int64,
            r1f_ptr: Int64,
            w1_ptr: Int64,
            out1_ptr: Int64,
            aq1_ptr: Int64,
            sa1_ptr: Int64,
            s_sr: Int64,
            s_ss: Int64,
            os_sr: Int64,
            os_ss: Int64,
            u_sr: Int64,
            u2_sr: Int64,
            rows: Int32,
            m_pad: Int64,
            eps: Float32,
            stream,
        ):
            self.kernel(
                s_ptr,
                os_ptr,
                u_ptr,
                u2_ptr,
                wf_ptr,
                rtf_ptr,
                r0f_ptr,
                w0_ptr,
                out0_ptr,
                aq0_ptr,
                sa0_ptr,
                r1f_ptr,
                w1_ptr,
                out1_ptr,
                aq1_ptr,
                sa1_ptr,
                s_sr,
                s_ss,
                os_sr,
                os_ss,
                u_sr,
                u2_sr,
                m_pad,
                eps,
            ).launch(
                grid=(rows, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            s_ptr: Int64,
            os_ptr: Int64,
            u_ptr: Int64,
            u2_ptr: Int64,
            wf_ptr: Int64,
            rtf_ptr: Int64,
            r0f_ptr: Int64,
            w0_ptr: Int64,
            out0_ptr: Int64,
            aq0_ptr: Int64,
            sa0_ptr: Int64,
            r1f_ptr: Int64,
            w1_ptr: Int64,
            out1_ptr: Int64,
            aq1_ptr: Int64,
            sa1_ptr: Int64,
            s_sr: Int64,
            s_ss: Int64,
            os_sr: Int64,
            os_ss: Int64,
            u_sr: Int64,
            u2_sr: Int64,
            m_pad: Int64,
            eps: Float32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            r64 = Int64(row)
            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            half_lane = tid & Int32(15)

            smem = _SmemAllocator()
            smem_red = smem.allocate_tensor(
                Float32, cute.make_layout(self.warps * 2), byte_alignment=16
            )

            if cutlass.const_expr(self.use_pdl):
                _gdc_wait()

            rt0 = _ld_f32(rtf_ptr) if cutlass.const_expr(self.has_write) else Float32(1.0)
            rt1 = (
                _ld_f32(rtf_ptr + Int64(4)) if cutlass.const_expr(self.has_write) else Float32(1.0)
            )
            rt2 = (
                _ld_f32(rtf_ptr + Int64(8)) if cutlass.const_expr(self.has_write) else Float32(1.0)
            )
            wr0 = _ld_f32(wf_ptr) if cutlass.const_expr(self.has_write) else Float32(0.0)
            wr1 = (
                _ld_f32(wf_ptr + Int64(4)) if cutlass.const_expr(self.has_write) else Float32(0.0)
            )
            wr2 = (
                _ld_f32(wf_ptr + Int64(8)) if cutlass.const_expr(self.has_write) else Float32(0.0)
            )
            f00 = _ld_f32(r0f_ptr)
            f01 = _ld_f32(r0f_ptr + Int64(4))
            f02 = _ld_f32(r0f_ptr + Int64(8))
            f10 = _ld_f32(r1f_ptr) if cutlass.const_expr(self.num_reads == 2) else Float32(0.0)
            f11 = (
                _ld_f32(r1f_ptr + Int64(4))
                if cutlass.const_expr(self.num_reads == 2)
                else Float32(0.0)
            )
            f12 = (
                _ld_f32(r1f_ptr + Int64(8))
                if cutlass.const_expr(self.num_reads == 2)
                else Float32(0.0)
            )

            s_base = s_ptr + r64 * s_sr * Int64(4)
            os_base = os_ptr + r64 * os_sr * Int64(4)
            ss_b = s_ss * Int64(4)
            oss_b = os_ss * Int64(4)
            u_base = u_ptr + r64 * u_sr * Int64(2)
            u2_base = u2_ptr + r64 * u2_sr * Int64(2)

            m0_reg = []
            m1_reg = []
            ss0 = Float32(0.0)
            ss1 = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                v = tid + Int32(it * self.threads)
                need_tail = (it + 1) * self.threads > self.v4_bf16
                vc = _min_i32(v, Int32(self.v4_bf16 - 1)) if cutlass.const_expr(need_tail) else v
                off_bf = Int64(vc) * Int64(16)
                off_f32 = Int64(vc) * Int64(32)
                sa = list(_ld_f32x4(s_base + off_f32)) + list(
                    _ld_f32x4(s_base + off_f32 + Int64(16))
                )
                sb = list(_ld_f32x4(s_base + ss_b + off_f32)) + list(
                    _ld_f32x4(s_base + ss_b + off_f32 + Int64(16))
                )
                sc = list(_ld_f32x4(s_base + Int64(2) * ss_b + off_f32)) + list(
                    _ld_f32x4(s_base + Int64(2) * ss_b + off_f32 + Int64(16))
                )
                if cutlass.const_expr(self.has_write):
                    ua0, ua1, ua2, ua3 = _ld_u32x4(u_base + off_bf)
                    uv = (
                        list(_bf16x2_to_f32x2(ua0))
                        + list(_bf16x2_to_f32x2(ua1))
                        + list(_bf16x2_to_f32x2(ua2))
                        + list(_bf16x2_to_f32x2(ua3))
                    )
                    if cutlass.const_expr(self.has_u2):
                        ub0, ub1, ub2, ub3 = _ld_u32x4(u2_base + off_bf)
                        u2v = (
                            list(_bf16x2_to_f32x2(ub0))
                            + list(_bf16x2_to_f32x2(ub1))
                            + list(_bf16x2_to_f32x2(ub2))
                            + list(_bf16x2_to_f32x2(ub3))
                        )
                        uv = [_round_bf16_f32(uv[i] + u2v[i]) for i in range(8)]
                    sa = [sa[i] * rt0 + uv[i] * wr0 for i in range(8)]
                    sb = [sb[i] * rt1 + uv[i] * wr1 for i in range(8)]
                    sc = [sc[i] * rt2 + uv[i] * wr2 for i in range(8)]
                    if cutlass.const_expr(self.store_streams):
                        if cutlass.const_expr(need_tail):
                            if v < Int32(self.v4_bf16):
                                _st_f32x4(os_base + off_f32, sa[0], sa[1], sa[2], sa[3])
                                _st_f32x4(os_base + off_f32 + Int64(16), sa[4], sa[5], sa[6], sa[7])
                                _st_f32x4(os_base + oss_b + off_f32, sb[0], sb[1], sb[2], sb[3])
                                _st_f32x4(
                                    os_base + oss_b + off_f32 + Int64(16),
                                    sb[4],
                                    sb[5],
                                    sb[6],
                                    sb[7],
                                )
                                _st_f32x4(
                                    os_base + Int64(2) * oss_b + off_f32,
                                    sc[0],
                                    sc[1],
                                    sc[2],
                                    sc[3],
                                )
                                _st_f32x4(
                                    os_base + Int64(2) * oss_b + off_f32 + Int64(16),
                                    sc[4],
                                    sc[5],
                                    sc[6],
                                    sc[7],
                                )
                        else:
                            _st_f32x4(os_base + off_f32, sa[0], sa[1], sa[2], sa[3])
                            _st_f32x4(os_base + off_f32 + Int64(16), sa[4], sa[5], sa[6], sa[7])
                            _st_f32x4(os_base + oss_b + off_f32, sb[0], sb[1], sb[2], sb[3])
                            _st_f32x4(
                                os_base + oss_b + off_f32 + Int64(16), sb[4], sb[5], sb[6], sb[7]
                            )
                            _st_f32x4(
                                os_base + Int64(2) * oss_b + off_f32, sc[0], sc[1], sc[2], sc[3]
                            )
                            _st_f32x4(
                                os_base + Int64(2) * oss_b + off_f32 + Int64(16),
                                sc[4],
                                sc[5],
                                sc[6],
                                sc[7],
                            )
                m0v = []
                m1v = []
                for i in cutlass.range_constexpr(8):
                    x0 = _round_bf16_f32(sa[i] * f00 + sb[i] * f01 + sc[i] * f02)
                    if cutlass.const_expr(need_tail):
                        x0 = _zero_if_ge_f32(x0, v, Int32(self.v4_bf16))
                    m0v.append(x0)
                    ss0 = ss0 + x0 * x0
                    if cutlass.const_expr(self.num_reads == 2):
                        x1 = _round_bf16_f32(sa[i] * f10 + sb[i] * f11 + sc[i] * f12)
                        if cutlass.const_expr(need_tail):
                            x1 = _zero_if_ge_f32(x1, v, Int32(self.v4_bf16))
                        m1v.append(x1)
                        ss1 = ss1 + x1 * x1
                m0_reg.append(m0v)
                if cutlass.const_expr(self.num_reads == 2):
                    m1_reg.append(m1v)

            for d in (16, 8, 4, 2, 1):
                ss0 = ss0 + _shfl_bfly_f32(ss0, Int32(d))
                if cutlass.const_expr(self.num_reads == 2):
                    ss1 = ss1 + _shfl_bfly_f32(ss1, Int32(d))
            if lane == Int32(0):
                smem_red[warp] = ss0
                if cutlass.const_expr(self.num_reads == 2):
                    smem_red[self.warps + warp] = ss1
            cute.arch.sync_threads()
            tot0 = Float32(0.0)
            tot1 = Float32(0.0)
            for w_i in cutlass.range_constexpr(self.warps):
                tot0 = tot0 + smem_red[w_i]
                if cutlass.const_expr(self.num_reads == 2):
                    tot1 = tot1 + smem_red[self.warps + w_i]
            inv0 = _rsqrt_f32_nr(tot0 * Float32(1.0 / self.hidden) + eps)
            inv1 = (
                _rsqrt_f32_nr(tot1 * Float32(1.0 / self.hidden) + eps)
                if cutlass.const_expr(self.num_reads == 2)
                else Float32(0.0)
            )

            out0_row = out0_ptr + r64 * Int64(self.hidden * 2)
            aq0_row = aq0_ptr + r64 * Int64(self.hidden)
            out1_row = out1_ptr + r64 * Int64(self.hidden * 2)
            aq1_row = aq1_ptr + r64 * Int64(self.hidden)
            for it in cutlass.range_constexpr(self.iters):
                v = tid + Int32(it * self.threads)
                need_tail = (it + 1) * self.threads > self.v4_bf16
                vc = _min_i32(v, Int32(self.v4_bf16 - 1)) if cutlass.const_expr(need_tail) else v
                off_bf = Int64(vc) * Int64(16)
                nw0, nw1, nw2, nw3 = _ld_u32x4(w0_ptr + off_bf)
                nw = (
                    list(_bf16x2_to_f32x2(nw0))
                    + list(_bf16x2_to_f32x2(nw1))
                    + list(_bf16x2_to_f32x2(nw2))
                    + list(_bf16x2_to_f32x2(nw3))
                )
                m0v = m0_reg[it]
                y0v = []
                am0 = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    y = _round_bf16_f32((m0v[i] * inv0) * nw[i])
                    y0v.append(y)
                    am0 = _max_f32(am0, _abs_f32(y))
                if cutlass.const_expr(self.wb0):
                    if cutlass.const_expr(need_tail):
                        if v < Int32(self.v4_bf16):
                            _st_u32x4_cs(
                                out0_row + off_bf,
                                _f32x2_to_bf16x2(y0v[0], y0v[1]),
                                _f32x2_to_bf16x2(y0v[2], y0v[3]),
                                _f32x2_to_bf16x2(y0v[4], y0v[5]),
                                _f32x2_to_bf16x2(y0v[6], y0v[7]),
                            )
                    else:
                        _st_u32x4_cs(
                            out0_row + off_bf,
                            _f32x2_to_bf16x2(y0v[0], y0v[1]),
                            _f32x2_to_bf16x2(y0v[2], y0v[3]),
                            _f32x2_to_bf16x2(y0v[4], y0v[5]),
                            _f32x2_to_bf16x2(y0v[6], y0v[7]),
                        )
                if cutlass.const_expr(self.wf0):
                    for d in (8, 4, 2, 1):
                        am0 = _shfl_bfly_max_f32(am0, Int32(d))
                    amax = _max_f32(am0, Float32(1e-12))
                    inv_s = _div_rn_f32(Float32(448.0), amax)
                    q0 = _f32x4_to_e4m3x4(
                        y0v[0] * inv_s, y0v[1] * inv_s, y0v[2] * inv_s, y0v[3] * inv_s
                    )
                    q1 = _f32x4_to_e4m3x4(
                        y0v[4] * inv_s, y0v[5] * inv_s, y0v[6] * inv_s, y0v[7] * inv_s
                    )
                    if cutlass.const_expr(need_tail):
                        if v < Int32(self.v4_bf16):
                            _st_u32x2_cs(aq0_row + Int64(v) * Int64(8), q0, q1)
                            if half_lane == Int32(0):
                                blk = v >> Int32(4)
                                _st_f32_cs(
                                    sa0_ptr + (Int64(blk) * m_pad + r64) * Int64(4),
                                    amax * Float32(1.0 / 448.0),
                                )
                    else:
                        _st_u32x2_cs(aq0_row + Int64(v) * Int64(8), q0, q1)
                        if half_lane == Int32(0):
                            blk = v >> Int32(4)
                            _st_f32_cs(
                                sa0_ptr + (Int64(blk) * m_pad + r64) * Int64(4),
                                amax * Float32(1.0 / 448.0),
                            )
                if cutlass.const_expr(self.num_reads == 2):
                    nw0, nw1, nw2, nw3 = _ld_u32x4(w1_ptr + off_bf)
                    nw = (
                        list(_bf16x2_to_f32x2(nw0))
                        + list(_bf16x2_to_f32x2(nw1))
                        + list(_bf16x2_to_f32x2(nw2))
                        + list(_bf16x2_to_f32x2(nw3))
                    )
                    m1v = m1_reg[it]
                    y1v = []
                    am1 = Float32(0.0)
                    for i in cutlass.range_constexpr(8):
                        y = _round_bf16_f32((m1v[i] * inv1) * nw[i])
                        y1v.append(y)
                        am1 = _max_f32(am1, _abs_f32(y))
                    if cutlass.const_expr(self.wb1):
                        if cutlass.const_expr(need_tail):
                            if v < Int32(self.v4_bf16):
                                _st_u32x4_cs(
                                    out1_row + off_bf,
                                    _f32x2_to_bf16x2(y1v[0], y1v[1]),
                                    _f32x2_to_bf16x2(y1v[2], y1v[3]),
                                    _f32x2_to_bf16x2(y1v[4], y1v[5]),
                                    _f32x2_to_bf16x2(y1v[6], y1v[7]),
                                )
                        else:
                            _st_u32x4_cs(
                                out1_row + off_bf,
                                _f32x2_to_bf16x2(y1v[0], y1v[1]),
                                _f32x2_to_bf16x2(y1v[2], y1v[3]),
                                _f32x2_to_bf16x2(y1v[4], y1v[5]),
                                _f32x2_to_bf16x2(y1v[6], y1v[7]),
                            )
                    if cutlass.const_expr(self.wf1):
                        for d in (8, 4, 2, 1):
                            am1 = _shfl_bfly_max_f32(am1, Int32(d))
                        amax = _max_f32(am1, Float32(1e-12))
                        inv_s = _div_rn_f32(Float32(448.0), amax)
                        q0 = _f32x4_to_e4m3x4(
                            y1v[0] * inv_s, y1v[1] * inv_s, y1v[2] * inv_s, y1v[3] * inv_s
                        )
                        q1 = _f32x4_to_e4m3x4(
                            y1v[4] * inv_s, y1v[5] * inv_s, y1v[6] * inv_s, y1v[7] * inv_s
                        )
                        if cutlass.const_expr(need_tail):
                            if v < Int32(self.v4_bf16):
                                _st_u32x2_cs(aq1_row + Int64(v) * Int64(8), q0, q1)
                                if half_lane == Int32(0):
                                    blk = v >> Int32(4)
                                    _st_f32_cs(
                                        sa1_ptr + (Int64(blk) * m_pad + r64) * Int64(4),
                                        amax * Float32(1.0 / 448.0),
                                    )
                        else:
                            _st_u32x2_cs(aq1_row + Int64(v) * Int64(8), q0, q1)
                            if half_lane == Int32(0):
                                blk = v >> Int32(4)
                                _st_f32_cs(
                                    sa1_ptr + (Int64(blk) * m_pad + r64) * Int64(4),
                                    amax * Float32(1.0 / 448.0),
                                )

            if cutlass.const_expr(self.use_pdl):
                _gdc_launch_dependents()

    @functools.cache
    def _compile_gated_rmsnorm(heads: int, dv: int, block_r: int, eps: float, use_pdl: bool):
        from .moe.tp_nvls_sm90 import _FastCuteLauncher

        kobj = GatedRmsnormSm90Kernel(heads=heads, dv=dv, block_r=block_r, eps=eps, use_pdl=use_pdl)
        if hasattr(kobj.kernel, "set_name_prefix"):
            kobj.kernel.set_name_prefix(
                GatedRmsnormSm90Kernel.__name__,
                remove_cutlass_symbol=True,
                keep_mangled_name=False,
            )
        fn = cute.compile(
            kobj,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(block_r),
            Int64(0),
            Int64(0),
            _drv.CUstream(0),
        )
        return _FastCuteLauncher(fn, ("i64", "i64", "i64", "i64", "i32", "i64", "i64"))

    @functools.cache
    def _compile_masked_act_quant(
        e_loc: int, inter: int, clamp: float, kb_chunk: int, num_ctas: int, use_pdl: bool
    ):
        from .moe.tp_nvls_sm90 import _FastCuteLauncher

        kobj = MaskedActQuantSm90Kernel(
            e_loc=e_loc,
            inter=inter,
            clamp=clamp,
            kb_chunk=kb_chunk,
            num_ctas=num_ctas,
            use_pdl=use_pdl,
        )
        if hasattr(kobj.kernel, "set_name_prefix"):
            kobj.kernel.set_name_prefix(
                MaskedActQuantSm90Kernel.__name__,
                remove_cutlass_symbol=True,
                keep_mangled_name=False,
            )
        fn = cute.compile(
            kobj,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(64),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            _drv.CUstream(0),
        )
        return _FastCuteLauncher(fn, ("i64",) * 5 + ("i32",) + ("i64",) * 6)

    @functools.cache
    def _compile_select_experts(
        experts: int, splits: int, topk: int, scale: float, warps_per_cta: int, use_pdl: bool
    ):
        from .moe.tp_nvls_sm90 import _FastCuteLauncher

        kobj = SelectExpertsSm90Kernel(
            experts=experts,
            splits=splits,
            topk=topk,
            scale=scale,
            warps_per_cta=warps_per_cta,
            use_pdl=use_pdl,
        )
        if hasattr(kobj.kernel, "set_name_prefix"):
            kobj.kernel.set_name_prefix(
                SelectExpertsSm90Kernel.__name__,
                remove_cutlass_symbol=True,
                keep_mangled_name=False,
            )
        fn = cute.compile(
            kobj,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int64(0),
            _drv.CUstream(0),
        )
        return _FastCuteLauncher(fn, ("i64", "i64", "i64", "i64", "i32", "i64"))

    @functools.cache
    def _compile_wide_residual(
        hidden: int,
        num_reads: int,
        has_write: bool,
        has_u2: bool,
        store_streams: bool,
        wb0: bool,
        wf0: bool,
        wb1: bool,
        wf1: bool,
        threads: int,
        use_pdl: bool,
    ):
        from .moe.tp_nvls_sm90 import _FastCuteLauncher

        kobj = WideResidualFp8Sm90Kernel(
            hidden=hidden,
            num_reads=num_reads,
            has_write=has_write,
            has_u2=has_u2,
            store_streams=store_streams,
            wb0=wb0,
            wf0=wf0,
            wb1=wb1,
            wf1=wf1,
            threads=threads,
            use_pdl=use_pdl,
        )
        if hasattr(kobj.kernel, "set_name_prefix"):
            kobj.kernel.set_name_prefix(
                WideResidualFp8Sm90Kernel.__name__,
                remove_cutlass_symbol=True,
                keep_mangled_name=False,
            )
        fn = cute.compile(
            kobj,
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
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int64(4),
            Float32(1e-6),
            _drv.CUstream(0),
        )
        return _FastCuteLauncher(fn, ("i64",) * 22 + ("i32", "i64", "f32"))


def gated_rmsnorm_cute_sm90(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> bool:
    """Run CuTe DSL gated RMSNorm for SM90 when rows >= 64 and dv == 64."""
    if not (_CUTE_READY and _USE_CUTE_OPS):
        return False
    rows, heads, dv = x.shape
    if (
        rows < 64
        or dv != 64
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or x.stride(1) != dv
        or x.stride(2) != 1
        or z.stride(1) != dv
        or z.stride(2) != 1
        or not weight.is_contiguous()
        or not out.is_contiguous()
    ):
        return False
    block_r = 16 if rows >= 512 else 8
    use_pdl = get_env_enable_pdl()
    launcher = _compile_gated_rmsnorm(heads, dv, block_r, float(eps), use_pdl)
    launcher.launch(
        (
            x.data_ptr(),
            z.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            rows,
            x.stride(0) * 2,
            z.stride(0) * 2,
        ),
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    return True


def masked_act_quant_cute_sm90(
    h1: torch.Tensor,
    masked_m: torch.Tensor,
    slot_score: torch.Tensor,
    a2: torch.Tensor,
    sa2_cm: torch.Tensor,
    *,
    T: int,
    e_loc: int,
    max_m: int,
    inter: int,
    clamp: float,
) -> bool:
    """Run persistent CuTe DSL masked act-quant for SM90 when T <= 128 and E_loc <= 128."""
    if not (_CUTE_READY and _USE_CUTE_OPS):
        return False
    if (
        T > 128
        or e_loc < 1
        or e_loc > 128
        or inter % 128 != 0
        or not h1.is_cuda
        or h1.dtype != torch.bfloat16
        or h1.stride(2) != 1
        or a2.stride(2) != 1
        or sa2_cm.stride(2) != 1
        or not masked_m.is_contiguous()
        or not slot_score.is_contiguous()
    ):
        return False
    use_pdl = get_env_enable_pdl()
    kb_chunk = 2 if (inter // 128) % 2 == 0 else 1
    launcher = _compile_masked_act_quant(e_loc, inter, float(clamp), kb_chunk, 1584, use_pdl)
    launcher.launch(
        (
            h1.data_ptr(),
            masked_m.data_ptr(),
            slot_score.data_ptr(),
            a2.data_ptr(),
            sa2_cm.data_ptr(),
            max_m,
            h1.stride(0) * 2,
            h1.stride(1) * 2,
            a2.stride(0),
            a2.stride(1),
            sa2_cm.stride(0) * 4,
            sa2_cm.stride(1) * 4,
        ),
        torch.cuda.current_stream(h1.device).cuda_stream,
    )
    return True


def select_experts_cute_sm90(
    part: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run warp-per-row CuTe DSL expert top-k selection for prefill shapes (rows >= 512, splits == 1)."""
    if not (_CUTE_READY and _USE_CUTE_OPS):
        return None
    splits, rows, experts = part.shape
    if (
        rows < 512
        or splits != 1
        or experts % 128 != 0
        or experts > 1024
        or not (1 <= topk <= 32)
        or not part.is_cuda
        or part.dtype != torch.float32
        or bias.dtype != torch.float32
        or not part.is_contiguous()
        or not bias.is_contiguous()
    ):
        return None
    weights = torch.empty((rows, topk), dtype=torch.float32, device=part.device)
    ids = torch.empty((rows, topk), dtype=torch.int32, device=part.device)
    use_pdl = get_env_enable_pdl()
    launcher = _compile_select_experts(experts, splits, topk, float(scale), 2, use_pdl)
    launcher.launch(
        (
            part.data_ptr(),
            bias.data_ptr(),
            weights.data_ptr(),
            ids.data_ptr(),
            rows,
            rows * experts,
        ),
        torch.cuda.current_stream(part.device).cuda_stream,
    )
    return weights, ids


def wide_residual_cute_sm90(
    streams: torch.Tensor,
    out_streams: torch.Tensor,
    u: torch.Tensor,
    u2: torch.Tensor,
    wr: torch.Tensor,
    rt: torch.Tensor,
    r0_f: torch.Tensor,
    w0: torch.Tensor,
    out0: torch.Tensor,
    aq0: torch.Tensor,
    sa0: torch.Tensor,
    r1_f: torch.Tensor,
    w1: torch.Tensor,
    out1: torch.Tensor,
    aq1: torch.Tensor,
    sa1: torch.Tensor,
    *,
    rows: int,
    hidden: int,
    m_pad: int,
    eps: float,
    num_reads: int,
    has_write: bool,
    has_u2: bool,
    store_streams: bool,
    wb0: bool,
    wf0: bool,
    wb1: bool,
    wf1: bool,
) -> bool:
    """Run 128-bit CuTe DSL fused wide-residual + RMSNorm + FP8 for large prefill batches (rows >= 512)."""
    if not (_CUTE_READY and _USE_CUTE_OPS):
        return False
    if (
        rows < 512
        or hidden % 128 != 0
        or hidden > 8192
        or num_reads not in (1, 2)
        or w0.dtype != torch.bfloat16
        or not w0.is_contiguous()
        or (num_reads == 2 and (w1.dtype != torch.bfloat16 or not w1.is_contiguous()))
        or (has_write and u.dtype != torch.bfloat16)
        or (has_u2 and u2.dtype != torch.bfloat16)
        or (wb0 and not out0.is_contiguous())
        or (wf0 and not aq0.is_contiguous())
        or (wb1 and not out1.is_contiguous())
        or (wf1 and not aq1.is_contiguous())
        or streams.stride(2) != 1
        or out_streams.stride(2) != 1
    ):
        return False
    use_pdl = get_env_enable_pdl()
    launcher = _compile_wide_residual(
        hidden,
        num_reads,
        has_write,
        has_u2,
        store_streams,
        wb0,
        wf0,
        wb1,
        wf1,
        256,
        use_pdl,
    )
    launcher.launch(
        (
            streams.data_ptr(),
            out_streams.data_ptr(),
            u.data_ptr(),
            u2.data_ptr(),
            wr.data_ptr(),
            rt.data_ptr(),
            r0_f.data_ptr(),
            w0.data_ptr(),
            out0.data_ptr(),
            aq0.data_ptr(),
            sa0.data_ptr(),
            r1_f.data_ptr(),
            w1.data_ptr(),
            out1.data_ptr(),
            aq1.data_ptr(),
            sa1.data_ptr(),
            streams.stride(0),
            streams.stride(1),
            out_streams.stride(0),
            out_streams.stride(1),
            u.stride(0) if has_write else 0,
            u2.stride(0) if has_u2 else 0,
            rows,
            m_pad,
            float(eps),
        ),
        torch.cuda.current_stream(streams.device).cuda_stream,
    )
    return True


def warmup_cute_ops_sm90(
    *,
    gdp_heads: int,
    gdp_dv: int,
    eps: float,
    e_loc: int,
    moe_inter: int,
    moe_clamp: float,
) -> None:
    """Pre-compile CUDA-graph-captured CuTe DSL auxiliary ops before graph capture."""
    if not (_CUTE_READY and _USE_CUTE_OPS):
        return
    use_pdl = get_env_enable_pdl()
    if gdp_dv == 64:
        _compile_gated_rmsnorm(gdp_heads, gdp_dv, 8, float(eps), use_pdl)
        _compile_gated_rmsnorm(gdp_heads, gdp_dv, 16, float(eps), use_pdl)
    if 1 <= e_loc <= 128 and moe_inter % 128 == 0:
        kb_chunk = 2 if (moe_inter // 128) % 2 == 0 else 1
        _compile_masked_act_quant(e_loc, moe_inter, float(moe_clamp), kb_chunk, 1584, use_pdl)
