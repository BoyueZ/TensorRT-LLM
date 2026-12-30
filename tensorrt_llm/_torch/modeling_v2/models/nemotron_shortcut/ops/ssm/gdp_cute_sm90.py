# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) CuTe DSL 128-bit coalesced GDP verify conv1d & warp-strided decode kernels with PDL."""

from __future__ import annotations

import functools
import os

import torch

from tensorrt_llm.logger import logger

_USE_CUTE_GDP = os.environ.get("TLLM_SHORTCUT_SM90_CUTE_GDP", "1") != "0"
_USE_SM90_PDL = os.environ.get("TLLM_SHORTCUT_SM90_PDL", "1") != "0"

_CUTE_READY = False
try:
    from cuda.bindings import driver as _drv
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    _SmemAllocator = (
        getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
        or cutlass.utils.SmemAllocator
    )
    _CUTE_READY = True
except Exception as _exc:
    logger.debug("SM90 CuTe DSL GDP kernels unavailable: %s", _exc)


if _CUTE_READY:

    @dsl_user_op
    def _ld_u32x4_cs(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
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
    def _ld_u32_nc(addr: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[addr.ir_value(loc=loc, ip=ip)],
                asm_string="ld.global.nc.u32 $0, [$1];",
                constraints="=r,l",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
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
    def _st_u32_cs(addr: Int64, v0: Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[addr.ir_value(loc=loc, ip=ip), v0.ir_value(loc=loc, ip=ip)],
            asm_string="st.global.cs.u32 [$0], $1;",
            constraints="l,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_f32x4_cs(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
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
    def _st_f32x4_cs(
        addr: Int64,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        *,
        loc=None,
        ip=None,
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
            asm_string="st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};",
            constraints="l,f,f,f,f",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_f16x4_to_f32x4_cs(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string=(
                "{\n\t"
                ".reg .b32 w0, w1;\n\t"
                ".reg .b16 h0, h1, h2, h3;\n\t"
                "ld.global.cs.v2.u32 {w0, w1}, [$4];\n\t"
                "mov.b32 {h0, h1}, w0;\n\t"
                "mov.b32 {h2, h3}, w1;\n\t"
                "cvt.f32.f16 $0, h0;\n\t"
                "cvt.f32.f16 $1, h1;\n\t"
                "cvt.f32.f16 $2, h2;\n\t"
                "cvt.f32.f16 $3, h3;\n\t"
                "}"
            ),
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
    def _st_f16x4_from_f32x4_cs(
        addr: Int64,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        *,
        loc=None,
        ip=None,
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
            asm_string=(
                "{\n\t"
                ".reg .b16 h0, h1, h2, h3;\n\t"
                ".reg .b32 w0, w1;\n\t"
                "cvt.rn.f16.f32 h0, $1;\n\t"
                "cvt.rn.f16.f32 h1, $2;\n\t"
                "cvt.rn.f16.f32 h2, $3;\n\t"
                "cvt.rn.f16.f32 h3, $4;\n\t"
                "mov.b32 w0, {h0, h1};\n\t"
                "mov.b32 w1, {h2, h3};\n\t"
                "st.global.cs.v2.u32 [$0], {w0, w1};\n\t"
                "}"
            ),
            constraints="l,f,f,f,f",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_bf16x4_to_f32x4(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string=(
                "{\n\t"
                ".reg .b32 w0, w1, b0, b1, b2, b3;\n\t"
                "ld.global.nc.v2.u32 {w0, w1}, [$4];\n\t"
                "shl.b32 b0, w0, 16;\n\t"
                "and.b32 b1, w0, 0xffff0000;\n\t"
                "shl.b32 b2, w1, 16;\n\t"
                "and.b32 b3, w1, 0xffff0000;\n\t"
                "mov.b32 $0, b0;\n\t"
                "mov.b32 $1, b1;\n\t"
                "mov.b32 $2, b2;\n\t"
                "mov.b32 $3, b3;\n\t"
                "}"
            ),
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
    def _ld_bf16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[addr.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t"
                    ".reg .u16 h;\n\t"
                    ".reg .b32 b;\n\t"
                    "ld.global.nc.u16 h, [$1];\n\t"
                    "cvt.u32.u16 b, h;\n\t"
                    "shl.b32 b, b, 16;\n\t"
                    "mov.b32 $0, b;\n\t"
                    "}"
                ),
                constraints="=f,l",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_f32_nc(addr: Int64, *, loc=None, ip=None) -> Float32:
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
    def _ld_i32_nc(addr: Int64, *, loc=None, ip=None) -> Int32:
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
    def _ld_u8_nc(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[addr.ir_value(loc=loc, ip=ip)],
                asm_string="{\n\t.reg .u16 b;\n\tld.global.nc.u8 b, [$1];\n\tcvt.u32.u16 $0, b;\n\t}",
                constraints="=r,l",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_u16_nc(addr: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[addr.ir_value(loc=loc, ip=ip)],
                asm_string="{\n\t.reg .u16 h;\n\tld.global.nc.u16 h, [$1];\n\tcvt.u32.u16 $0, h;\n\t}",
                constraints="=r,l",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_u16_cg(addr: Int64, v: Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
            asm_string="{\n\t.reg .u16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.cg.u16 [$0], h;\n\t}",
            constraints="l,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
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
    def _st_u32x2_cg(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[
                addr.ir_value(loc=loc, ip=ip),
                v0.ir_value(loc=loc, ip=ip),
                v1.ir_value(loc=loc, ip=ip),
            ],
            asm_string="st.global.cg.v2.u32 [$0], {$1, $2};",
            constraints="l,r,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_f32_cg(addr: Int64, v: Float32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
            asm_string="st.global.cg.f32 [$0], $1;",
            constraints="l,f",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_bf16_from_f32(addr: Int64, v: Float32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
            asm_string="{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.global.u16 [$0], h;\n\t}",
            constraints="l,f",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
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
    def _bf16x2_to_f32x2(u: Uint32, *, loc=None, ip=None):
        st = llvm.inline_asm(
            res=llvm.StructType.get_literal([T.f32(), T.f32()]),
            operands_=[u.ir_value(loc=loc, ip=ip)],
            asm_string=(
                "{\n\t"
                ".reg .b32 lo, hi;\n\t"
                "shl.b32 lo, $2, 16;\n\t"
                "and.b32 hi, $2, 0xffff0000;\n\t"
                "mov.b32 $0, lo;\n\t"
                "mov.b32 $1, hi;\n\t"
                "}"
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
    def _silu_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[x.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t"
                    ".reg .f32 t, e, d;\n\t"
                    "mul.f32 t, $1, 0fbfb8aa3b;\n\t"
                    "ex2.approx.f32 e, t;\n\t"
                    "add.f32 d, e, 0f3f800000;\n\t"
                    "div.rn.f32 $0, $1, d;\n\t"
                    "}"
                ),
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _u32_as_i32(u: Uint32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[u.ir_value(loc=loc, ip=ip)],
                asm_string="mov.b32 $0, $1;",
                constraints="=r,r",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _i32_as_u32(v: Int32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[v.ir_value(loc=loc, ip=ip)],
                asm_string="mov.b32 $0, $1;",
                constraints="=r,r",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _warp_sum_f32(v: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[v.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t.reg .f32 acc, tmp;\n\tmov.f32 acc, $1;\n\t"
                    "shfl.sync.bfly.b32 tmp, acc, 16, 0x1f, 0xffffffff;\n\tadd.f32 acc, acc, tmp;\n\t"
                    "shfl.sync.bfly.b32 tmp, acc, 8, 0x1f, 0xffffffff;\n\tadd.f32 acc, acc, tmp;\n\t"
                    "shfl.sync.bfly.b32 tmp, acc, 4, 0x1f, 0xffffffff;\n\tadd.f32 acc, acc, tmp;\n\t"
                    "shfl.sync.bfly.b32 tmp, acc, 2, 0x1f, 0xffffffff;\n\tadd.f32 acc, acc, tmp;\n\t"
                    "shfl.sync.bfly.b32 tmp, acc, 1, 0x1f, 0xffffffff;\n\tadd.f32 $0, acc, tmp;\n\t}"
                ),
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rsqrt_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[x.ir_value(loc=loc, ip=ip)],
                asm_string="rsqrt.approx.f32 $0, $1;",
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _exp_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[x.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t.reg .f32 t;\n\tmul.f32 t, $1, 0f3fb8aa3b;\n\tex2.approx.f32 $0, t;\n\t}"
                ),
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _log1p_exp_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[x.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t.reg .pred p;\n\t.reg .f32 t, e, s, l;\n\t"
                    "setp.gt.f32 p, $1, 0f41a00000;\n\tmul.f32 t, $1, 0f3fb8aa3b;\n\t"
                    "ex2.approx.f32 e, t;\n\tadd.f32 s, e, 0f3f800000;\n\t"
                    "lg2.approx.f32 l, s;\n\tmul.f32 l, l, 0f3f317218;\n\tselp.f32 $0, $1, l, p;\n\t}"
                ),
                constraints="=f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _sigmoid_bf16_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                res=T.f32(),
                operands_=[x.ir_value(loc=loc, ip=ip)],
                asm_string=(
                    "{\n\t.reg .f32 t, e, d, s;\n\t.reg .b16 h;\n\t.reg .b32 b;\n\t"
                    "mul.f32 t, $1, 0fbfb8aa3b;\n\tex2.approx.f32 e, t;\n\t"
                    "add.f32 d, e, 0f3f800000;\n\trcp.rn.f32 s, d;\n\t"
                    "cvt.rn.bf16.f32 h, s;\n\tcvt.u32.u16 b, h;\n\tshl.b32 b, b, 16;\n\tmov.b32 $0, b;\n\t}"
                ),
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

    class FusedVerifyConvSm90Kernel:
        """Coalesced 128-bit K=4 verify causal_conv1d using smem tap transpose and optional SM90 PDL."""

        def __init__(self, width: int, block_c: int = 256, use_pdl: bool = True):
            assert block_c in (64, 256)
            self.width = width
            self.block_c = block_c
            self.threads = 64 if block_c == 256 else 32
            self.ch_per_t = block_c // self.threads
            self.smem_u32 = (block_c * 3) // 2
            self.use_pdl = use_pdl

        @cute.jit
        def __call__(
            self,
            raw_ptr: Int64,
            w_ptr: Int64,
            pool_ptr: Int64,
            inter_ptr: Int64,
            slots_ptr: Int64,
            irows_ptr: Int64,
            out_ptr: Int64,
            C: Int32,
            raw_row_b: Int64,
            pool_s_b: Int64,
            inter_r_b: Int64,
            inter_w_b: Int64,
            out_row_b: Int64,
            B: Int32,
            stream,
        ):
            grid_c = C // Int32(self.block_c)
            self.kernel(
                raw_ptr,
                w_ptr,
                pool_ptr,
                inter_ptr,
                slots_ptr,
                irows_ptr,
                out_ptr,
                raw_row_b,
                pool_s_b,
                inter_r_b,
                inter_w_b,
                out_row_b,
            ).launch(
                grid=(grid_c, B, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            raw_ptr: Int64,
            w_ptr: Int64,
            pool_ptr: Int64,
            inter_ptr: Int64,
            slots_ptr: Int64,
            irows_ptr: Int64,
            out_ptr: Int64,
            raw_row_b: Int64,
            pool_s_b: Int64,
            inter_r_b: Int64,
            inter_w_b: Int64,
            out_row_b: Int64,
        ):
            pid_c, b, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            c_block = Int64(pid_c) * Int64(self.block_c)

            smem = _SmemAllocator()
            staps = smem.allocate_tensor(
                Int32, cute.make_layout((self.smem_u32,)), byte_alignment=16
            )

            slot = Int64(_ld_i32_nc(slots_ptr + Int64(b) * Int64(4)))
            irow = Int64(_ld_i32_nc(irows_ptr + Int64(b) * Int64(4)))
            active = slot >= Int64(0)

            if active:
                pool_base = pool_ptr + slot * pool_s_b + c_block * Int64(6)
                if cutlass.const_expr(self.block_c == 256):
                    u0, u1, u2, u3 = _ld_u32x4_cs(pool_base + Int64(tid) * Int64(16))
                    sb = tid * Int32(4)
                    staps[sb] = _u32_as_i32(u0)
                    staps[sb + Int32(1)] = _u32_as_i32(u1)
                    staps[sb + Int32(2)] = _u32_as_i32(u2)
                    staps[sb + Int32(3)] = _u32_as_i32(u3)
                    if tid < Int32(32):
                        u4, u5, u6, u7 = _ld_u32x4_cs(
                            pool_base + Int64(tid + Int32(64)) * Int64(16)
                        )
                        sb2 = (tid + Int32(64)) * Int32(4)
                        staps[sb2] = _u32_as_i32(u4)
                        staps[sb2 + Int32(1)] = _u32_as_i32(u5)
                        staps[sb2 + Int32(2)] = _u32_as_i32(u6)
                        staps[sb2 + Int32(3)] = _u32_as_i32(u7)
                else:
                    if tid < Int32(24):
                        u0, u1, u2, u3 = _ld_u32x4_cs(pool_base + Int64(tid) * Int64(16))
                        sb = tid * Int32(4)
                        staps[sb] = _u32_as_i32(u0)
                        staps[sb + Int32(1)] = _u32_as_i32(u1)
                        staps[sb + Int32(2)] = _u32_as_i32(u2)
                        staps[sb + Int32(3)] = _u32_as_i32(u3)
            cute.arch.sync_threads()

            c0_glob = c_block + Int64(tid * Int32(self.ch_per_t))
            w0 = [Float32(0.0)] * self.ch_per_t
            w1 = [Float32(0.0)] * self.ch_per_t
            w2 = [Float32(0.0)] * self.ch_per_t
            w3 = [Float32(0.0)] * self.ch_per_t
            h0 = [Float32(0.0)] * self.ch_per_t
            h1 = [Float32(0.0)] * self.ch_per_t
            h2 = [Float32(0.0)] * self.ch_per_t

            for ci in cutlass.range_constexpr(self.ch_per_t):
                w0[ci], w1[ci], w2[ci], w3[ci] = _ld_bf16x4_to_f32x4(
                    w_ptr + (c0_glob + Int64(ci)) * Int64(8)
                )

            if active:
                for p in cutlass.range_constexpr(self.ch_per_t // 2):
                    wb = (tid * Int32(self.ch_per_t // 2) + Int32(p)) * Int32(3)
                    a0, a1 = _bf16x2_to_f32x2(_i32_as_u32(staps[wb]))
                    a2, b0 = _bf16x2_to_f32x2(_i32_as_u32(staps[wb + Int32(1)]))
                    b1, b2 = _bf16x2_to_f32x2(_i32_as_u32(staps[wb + Int32(2)]))
                    h0[p * 2], h1[p * 2], h2[p * 2] = a0, a1, a2
                    h0[p * 2 + 1], h1[p * 2 + 1], h2[p * 2 + 1] = b0, b1, b2

            inter_row_base = inter_ptr + irow * inter_r_b + c_block * Int64(6)

            for step in cutlass.range_constexpr(self.width):
                row_idx = Int64(b * Int32(self.width) + Int32(step))
                raw_addr = raw_ptr + row_idx * raw_row_b + c0_glob * Int64(2)
                out_addr = out_ptr + row_idx * out_row_b + c0_glob * Int64(2)
                xs = [Float32(0.0)] * self.ch_per_t
                ys = [Float32(0.0)] * self.ch_per_t
                if cutlass.const_expr(self.ch_per_t == 4):
                    xs[0], xs[1], xs[2], xs[3] = _ld_bf16x4_to_f32x4(raw_addr)
                else:
                    xs[0], xs[1] = _bf16x2_to_f32x2(_ld_u32_nc(raw_addr))

                for ci in cutlass.range_constexpr(self.ch_per_t):
                    acc = w0[ci] * h0[ci] + w1[ci] * h1[ci] + w2[ci] * h2[ci] + w3[ci] * xs[ci]
                    h0[ci] = h1[ci]
                    h1[ci] = h2[ci]
                    h2[ci] = xs[ci]
                    ys[ci] = _silu_f32(acc) if active else xs[ci]

                if cutlass.const_expr(self.ch_per_t == 4):
                    _st_u32x2_cs(
                        out_addr,
                        _f32x2_to_bf16x2(ys[0], ys[1]),
                        _f32x2_to_bf16x2(ys[2], ys[3]),
                    )
                else:
                    _st_u32_cs(out_addr, _f32x2_to_bf16x2(ys[0], ys[1]))

                if active:
                    cute.arch.sync_threads()
                    for p in cutlass.range_constexpr(self.ch_per_t // 2):
                        wb = (tid * Int32(self.ch_per_t // 2) + Int32(p)) * Int32(3)
                        staps[wb] = _u32_as_i32(_f32x2_to_bf16x2(h0[p * 2], h1[p * 2]))
                        staps[wb + Int32(1)] = _u32_as_i32(
                            _f32x2_to_bf16x2(h2[p * 2], h0[p * 2 + 1])
                        )
                        staps[wb + Int32(2)] = _u32_as_i32(
                            _f32x2_to_bf16x2(h1[p * 2 + 1], h2[p * 2 + 1])
                        )
                    cute.arch.sync_threads()
                    ib = inter_row_base + Int64(step) * inter_w_b
                    if cutlass.const_expr(self.block_c == 256):
                        sb = tid * Int32(4)
                        _st_u32x4_cs(
                            ib + Int64(tid) * Int64(16),
                            _i32_as_u32(staps[sb]),
                            _i32_as_u32(staps[sb + Int32(1)]),
                            _i32_as_u32(staps[sb + Int32(2)]),
                            _i32_as_u32(staps[sb + Int32(3)]),
                        )
                        if tid < Int32(32):
                            sb2 = (tid + Int32(64)) * Int32(4)
                            _st_u32x4_cs(
                                ib + Int64(tid + Int32(64)) * Int64(16),
                                _i32_as_u32(staps[sb2]),
                                _i32_as_u32(staps[sb2 + Int32(1)]),
                                _i32_as_u32(staps[sb2 + Int32(2)]),
                                _i32_as_u32(staps[sb2 + Int32(3)]),
                            )
                    else:
                        if tid < Int32(24):
                            sb = tid * Int32(4)
                            _st_u32x4_cs(
                                ib + Int64(tid) * Int64(16),
                                _i32_as_u32(staps[sb]),
                                _i32_as_u32(staps[sb + Int32(1)]),
                                _i32_as_u32(staps[sb + Int32(2)]),
                                _i32_as_u32(staps[sb + Int32(3)]),
                            )

            if cutlass.const_expr(self.use_pdl):
                if tid == Int32(0):
                    _gdc_launch_dependents()

    class GdpDecodeWarpSm90Kernel:
        """Warp-per-4-V-rows 128-bit streaming GDP decode kernel with inline decay/beta & SM90 PDL."""

        def __init__(
            self,
            tokens: int,
            m: int,
            h: int,
            dv: int,
            warps: int = 2,
            rows_per_warp: int = 4,
            use_pdl: bool = True,
            state_fp16: bool = False,
        ):
            self.tokens = tokens
            self.m = m
            self.h = h
            self.dv = dv
            self.warps = warps
            self.r = rows_per_warp
            self.block_v = warps * rows_per_warp
            self.use_pdl = use_pdl
            self.state_fp16 = state_fp16

        @cute.jit
        def __call__(
            self,
            q_ptr: Int64,
            k_ptr: Int64,
            v_ptr: Int64,
            time_ptr: Int64,
            beta_ptr: Int64,
            a_log_ptr: Int64,
            dt_bias_ptr: Int64,
            pool_ptr: Int64,
            slots_ptr: Int64,
            out_ptr: Int64,
            inter_ptr: Int64,
            rows_ptr: Int64,
            q_row_b: Int64,
            k_row_b: Int64,
            v_row_b: Int64,
            time_row_b: Int64,
            beta_row_b: Int64,
            slot_stride_b: Int64,
            head_stride_b: Int64,
            inter_row_b: Int64,
            inter_tok_b: Int64,
            neg_g_clamp: Float32,
            decodes: Int32,
            stream,
        ):
            tiles = self.dv // self.block_v
            self.kernel(
                q_ptr,
                k_ptr,
                v_ptr,
                time_ptr,
                beta_ptr,
                a_log_ptr,
                dt_bias_ptr,
                pool_ptr,
                slots_ptr,
                out_ptr,
                inter_ptr,
                rows_ptr,
                q_row_b,
                k_row_b,
                v_row_b,
                time_row_b,
                beta_row_b,
                slot_stride_b,
                head_stride_b,
                inter_row_b,
                inter_tok_b,
                neg_g_clamp,
            ).launch(
                grid=(decodes, self.h, tiles),
                block=(self.warps * 32, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            q_ptr: Int64,
            k_ptr: Int64,
            v_ptr: Int64,
            time_ptr: Int64,
            beta_ptr: Int64,
            a_log_ptr: Int64,
            dt_bias_ptr: Int64,
            pool_ptr: Int64,
            slots_ptr: Int64,
            out_ptr: Int64,
            inter_ptr: Int64,
            rows_ptr: Int64,
            q_row_b: Int64,
            k_row_b: Int64,
            v_row_b: Int64,
            time_row_b: Int64,
            beta_row_b: Int64,
            slot_stride_b: Int64,
            head_stride_b: Int64,
            inter_row_b: Int64,
            inter_tok_b: Int64,
            neg_g_clamp: Float32,
        ):
            seq, head, tile = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp = tid >> Int32(5)
            lane = tid & Int32(31)

            # Prefetch initial recurrent state before PDL wait (independent of conv1d output)
            slot = Int64(_ld_i32_nc(slots_ptr + Int64(seq) * Int64(4)))
            v0_base = Int64(tile * self.block_v + warp * self.r)
            k_byte_state = Int64(lane) * Int64(8 if self.state_fp16 else 16)
            state_row_b = Int64(256 if self.state_fp16 else 512)
            k_byte_bf16 = Int64(lane) * Int64(8)

            s0 = [Float32(0.0)] * self.r
            s1 = [Float32(0.0)] * self.r
            s2 = [Float32(0.0)] * self.r
            s3 = [Float32(0.0)] * self.r
            pool_head = pool_ptr + slot * slot_stride_b + Int64(head) * head_stride_b
            if slot >= Int64(0):
                for r in cutlass.range_constexpr(self.r):
                    addr_r = pool_head + (v0_base + Int64(r)) * state_row_b + k_byte_state
                    if cutlass.const_expr(self.state_fp16):
                        s0[r], s1[r], s2[r], s3[r] = _ld_f16x4_to_f32x4_cs(addr_r)
                    else:
                        s0[r], s1[r], s2[r], s3[r] = _ld_f32x4_cs(addr_r)

            neg_exp_a = Float32(0.0) - _exp_f32(_ld_f32_nc(a_log_ptr + Int64(head) * Int64(4)))
            dt_b = _ld_f32_nc(dt_bias_ptr + Int64(head) * Int64(4))
            if cutlass.const_expr(self.tokens > 1):
                irow = Int64(_ld_i32_nc(rows_ptr + Int64(seq) * Int64(4)))
                inter_head = (
                    inter_ptr
                    + irow * inter_row_b
                    + Int64(head) * Int64(self.dv * (256 if self.state_fp16 else 512))
                )
            else:
                inter_head = pool_head
            inv_sqrt_dk = Float32(128.0**-0.5)
            eps = Float32(1e-6)

            if cutlass.const_expr(self.use_pdl):
                _gdc_wait()

            for t in cutlass.range_constexpr(self.tokens):
                tok = Int64(seq * Int32(self.tokens) + Int32(t))
                tv = _ld_bf16_to_f32(time_ptr + tok * time_row_b + Int64(head) * Int64(2)) + dt_b
                g_lin = _exp_f32(_max_f32(neg_exp_a * _log1p_exp_f32(tv), neg_g_clamp))
                for r in cutlass.range_constexpr(self.r):
                    s0[r] = s0[r] * g_lin
                    s1[r] = s1[r] * g_lin
                    s2[r] = s2[r] * g_lin
                    s3[r] = s3[r] * g_lin

                k_tok = k_ptr + tok * k_row_b
                v_tok = v_ptr + tok * v_row_b
                b_tok = beta_ptr + tok * beta_row_b
                for j in cutlass.range_constexpr(self.m):
                    jh = Int64(j * self.h + head)
                    k0, k1, k2, k3 = _ld_bf16x4_to_f32x4(k_tok + jh * Int64(256) + k_byte_bf16)
                    inv_k = _rsqrt_f32(
                        _warp_sum_f32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + eps
                    )
                    k0 = k0 * inv_k
                    k1 = k1 * inv_k
                    k2 = k2 * inv_k
                    k3 = k3 * inv_k
                    beta = _sigmoid_bf16_f32(_ld_bf16_to_f32(b_tok + jh * Int64(2)))
                    v_jh = v_tok + jh * Int64(self.dv * 2)
                    for r in cutlass.range_constexpr(self.r):
                        val_r = _ld_bf16_to_f32(v_jh + (v0_base + Int64(r)) * Int64(2))
                        dot_r = _warp_sum_f32(
                            s0[r] * k0 + s1[r] * k1 + s2[r] * k2 + s3[r] * k3
                        )
                        delta_r = (val_r - dot_r) * beta
                        s0[r] = s0[r] + delta_r * k0
                        s1[r] = s1[r] + delta_r * k1
                        s2[r] = s2[r] + delta_r * k2
                        s3[r] = s3[r] + delta_r * k3

                if slot >= Int64(0):
                    dst_base = (
                        inter_head + Int64(t) * inter_tok_b
                        if cutlass.const_expr(self.tokens > 1)
                        else pool_head
                    )
                    for r in cutlass.range_constexpr(self.r):
                        dst_r = dst_base + (v0_base + Int64(r)) * state_row_b + k_byte_state
                        if cutlass.const_expr(self.state_fp16):
                            _st_f16x4_from_f32x4_cs(dst_r, s0[r], s1[r], s2[r], s3[r])
                        else:
                            _st_f32x4_cs(dst_r, s0[r], s1[r], s2[r], s3[r])

                q0, q1, q2, q3 = _ld_bf16x4_to_f32x4(
                    q_ptr + tok * q_row_b + Int64(head) * Int64(256) + k_byte_bf16
                )
                inv_q = (
                    _rsqrt_f32(_warp_sum_f32(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + eps)
                    * inv_sqrt_dk
                )
                q0 = q0 * inv_q
                q1 = q1 * inv_q
                q2 = q2 * inv_q
                q3 = q3 * inv_q
                out_th = out_ptr + (tok * Int64(self.h) + Int64(head)) * Int64(self.dv * 2)
                for r in cutlass.range_constexpr(self.r):
                    o_r = _warp_sum_f32(s0[r] * q0 + s1[r] * q1 + s2[r] * q2 + s3[r] * q3)
                    if lane == Int32(0):
                        _st_bf16_from_f32(out_th + (v0_base + Int64(r)) * Int64(2), o_r)

    class GdpDecodeReplayVerifySm90Kernel:
        """Read-only speculative GDP verify kernel that logs compact (k, v, g, beta) replay records."""

        def __init__(
            self,
            tokens: int,
            m: int,
            h: int,
            dv: int,
            warps: int = 1,
            rows_per_warp: int = 4,
            use_pdl: bool = False,
            state_fp16: bool = False,
        ):
            self.tokens = tokens
            self.m = m
            self.h = h
            self.dv = dv
            self.warps = warps
            self.r = rows_per_warp
            self.block_v = warps * rows_per_warp
            self.use_pdl = use_pdl
            self.state_fp16 = state_fp16

        @cute.jit
        def __call__(
            self,
            q_ptr: Int64,
            k_ptr: Int64,
            v_ptr: Int64,
            time_ptr: Int64,
            beta_ptr: Int64,
            a_log_ptr: Int64,
            dt_bias_ptr: Int64,
            pool_ptr: Int64,
            slots_ptr: Int64,
            out_ptr: Int64,
            rk_ptr: Int64,
            rv_ptr: Int64,
            rg_ptr: Int64,
            rb_ptr: Int64,
            rows_ptr: Int64,
            q_row_b: Int64,
            k_row_b: Int64,
            v_row_b: Int64,
            time_row_b: Int64,
            beta_row_b: Int64,
            slot_stride_b: Int64,
            head_stride_b: Int64,
            neg_g_clamp: Float32,
            batch: Int32,
            stream: _drv.CUstream,
        ):
            dv_tiles = self.dv // self.block_v
            self.kernel(
                q_ptr,
                k_ptr,
                v_ptr,
                time_ptr,
                beta_ptr,
                a_log_ptr,
                dt_bias_ptr,
                pool_ptr,
                slots_ptr,
                out_ptr,
                rk_ptr,
                rv_ptr,
                rg_ptr,
                rb_ptr,
                rows_ptr,
                q_row_b,
                k_row_b,
                v_row_b,
                time_row_b,
                beta_row_b,
                slot_stride_b,
                head_stride_b,
                neg_g_clamp,
            ).launch(
                grid=(batch, self.h, dv_tiles),
                block=(self.warps * 32, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            q_ptr: Int64,
            k_ptr: Int64,
            v_ptr: Int64,
            time_ptr: Int64,
            beta_ptr: Int64,
            a_log_ptr: Int64,
            dt_bias_ptr: Int64,
            pool_ptr: Int64,
            slots_ptr: Int64,
            out_ptr: Int64,
            rk_ptr: Int64,
            rv_ptr: Int64,
            rg_ptr: Int64,
            rb_ptr: Int64,
            rows_ptr: Int64,
            q_row_b: Int64,
            k_row_b: Int64,
            v_row_b: Int64,
            time_row_b: Int64,
            beta_row_b: Int64,
            slot_stride_b: Int64,
            head_stride_b: Int64,
            neg_g_clamp: Float32,
        ):
            seq, head, tile = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp = tid >> Int32(5)
            lane = tid & Int32(31)

            slot = Int64(_ld_i32_nc(slots_ptr + Int64(seq) * Int64(4)))
            irow = Int64(_ld_i32_nc(rows_ptr + Int64(seq) * Int64(4)))
            v0_base = Int64(tile * self.block_v + warp * self.r)
            k_byte_state = Int64(lane) * Int64(8 if self.state_fp16 else 16)
            state_row_b = Int64(256 if self.state_fp16 else 512)
            k_byte_bf16 = Int64(lane) * Int64(8)

            s0 = [Float32(0.0)] * self.r
            s1 = [Float32(0.0)] * self.r
            s2 = [Float32(0.0)] * self.r
            s3 = [Float32(0.0)] * self.r
            pool_head = pool_ptr + slot * slot_stride_b + Int64(head) * head_stride_b
            if slot >= Int64(0):
                for r in cutlass.range_constexpr(self.r):
                    addr_r = pool_head + (v0_base + Int64(r)) * state_row_b + k_byte_state
                    if cutlass.const_expr(self.state_fp16):
                        s0[r], s1[r], s2[r], s3[r] = _ld_f16x4_to_f32x4_cs(addr_r)
                    else:
                        s0[r], s1[r], s2[r], s3[r] = _ld_f32x4_cs(addr_r)

            neg_exp_a = Float32(0.0) - _exp_f32(_ld_f32_nc(a_log_ptr + Int64(head) * Int64(4)))
            dt_b = _ld_f32_nc(dt_bias_ptr + Int64(head) * Int64(4))
            inv_sqrt_dk = Float32(128.0**-0.5)
            eps = Float32(1e-6)

            if cutlass.const_expr(self.use_pdl):
                _gdc_wait()

            for t in cutlass.range_constexpr(self.tokens):
                tok = Int64(seq * Int32(self.tokens) + Int32(t))
                tv = _ld_bf16_to_f32(time_ptr + tok * time_row_b + Int64(head) * Int64(2)) + dt_b
                g_lin = _exp_f32(_max_f32(neg_exp_a * _log1p_exp_f32(tv), neg_g_clamp))
                if (
                    slot >= Int64(0)
                    and irow >= Int64(0)
                    and tile == Int32(0)
                    and warp == Int32(0)
                    and lane == Int32(0)
                ):
                    rg_off = (
                        (irow * Int64(self.tokens) + Int64(t)) * Int64(self.h) + Int64(head)
                    ) * Int64(4)
                    _st_f32_cg(rg_ptr + rg_off, g_lin)
                for r in cutlass.range_constexpr(self.r):
                    s0[r] = s0[r] * g_lin
                    s1[r] = s1[r] * g_lin
                    s2[r] = s2[r] * g_lin
                    s3[r] = s3[r] * g_lin

                k_tok = k_ptr + tok * k_row_b
                v_tok = v_ptr + tok * v_row_b
                b_tok = beta_ptr + tok * beta_row_b
                for j in cutlass.range_constexpr(self.m):
                    jh = Int64(j * self.h + head)
                    k_src = k_tok + jh * Int64(256) + k_byte_bf16
                    if (
                        slot >= Int64(0)
                        and irow >= Int64(0)
                        and tile == Int32(0)
                        and warp == Int32(0)
                    ):
                        ku0, ku1 = _ld_u32x2_nc(k_src)
                        rk_idx = (
                            ((irow * Int64(self.tokens) + Int64(t)) * Int64(self.m) + Int64(j))
                            * Int64(self.h)
                            + Int64(head)
                        )
                        _st_u32x2_cg(rk_ptr + rk_idx * Int64(256) + k_byte_bf16, ku0, ku1)
                    k0, k1, k2, k3 = _ld_bf16x4_to_f32x4(k_src)
                    inv_k = _rsqrt_f32(
                        _warp_sum_f32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + eps
                    )
                    k0 = k0 * inv_k
                    k1 = k1 * inv_k
                    k2 = k2 * inv_k
                    k3 = k3 * inv_k
                    beta = _sigmoid_bf16_f32(_ld_bf16_to_f32(b_tok + jh * Int64(2)))
                    if (
                        slot >= Int64(0)
                        and irow >= Int64(0)
                        and tile == Int32(0)
                        and warp == Int32(0)
                        and lane == Int32(0)
                    ):
                        rb_idx = (
                            ((irow * Int64(self.tokens) + Int64(t)) * Int64(self.m) + Int64(j))
                            * Int64(self.h)
                            + Int64(head)
                        )
                        _st_f32_cg(rb_ptr + rb_idx * Int64(4), beta)
                    v_jh = v_tok + jh * Int64(self.dv * 2)
                    rv_base = (
                        ((irow * Int64(self.tokens) + Int64(t)) * Int64(self.m) + Int64(j))
                        * Int64(self.h)
                        + Int64(head)
                    ) * Int64(self.dv)
                    for r in cutlass.range_constexpr(self.r):
                        v_src = v_jh + (v0_base + Int64(r)) * Int64(2)
                        if slot >= Int64(0) and irow >= Int64(0) and lane == Int32(0):
                            vu = _ld_u16_nc(v_src)
                            _st_u16_cg(rv_ptr + (rv_base + v0_base + Int64(r)) * Int64(2), vu)
                        val_r = _ld_bf16_to_f32(v_src)
                        dot_r = _warp_sum_f32(
                            s0[r] * k0 + s1[r] * k1 + s2[r] * k2 + s3[r] * k3
                        )
                        delta_r = (val_r - dot_r) * beta
                        s0[r] = s0[r] + delta_r * k0
                        s1[r] = s1[r] + delta_r * k1
                        s2[r] = s2[r] + delta_r * k2
                        s3[r] = s3[r] + delta_r * k3

                q0, q1, q2, q3 = _ld_bf16x4_to_f32x4(
                    q_ptr + tok * q_row_b + Int64(head) * Int64(256) + k_byte_bf16
                )
                inv_q = (
                    _rsqrt_f32(_warp_sum_f32(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + eps)
                    * inv_sqrt_dk
                )
                q0 = q0 * inv_q
                q1 = q1 * inv_q
                q2 = q2 * inv_q
                q3 = q3 * inv_q
                out_th = out_ptr + (tok * Int64(self.h) + Int64(head)) * Int64(self.dv * 2)
                for r in cutlass.range_constexpr(self.r):
                    o_r = _warp_sum_f32(s0[r] * q0 + s1[r] * q1 + s2[r] * q2 + s3[r] * q3)
                    if lane == Int32(0):
                        _st_bf16_from_f32(out_th + (v0_base + Int64(r)) * Int64(2), o_r)

    class GdpReplayPromoteSm90Kernel:
        """Single-launch multi-layer in-place GDP state promotion by replaying accepted steps."""

        def __init__(
            self,
            tokens: int,
            m: int,
            h: int,
            dv: int,
            warps: int = 1,
            rows_per_warp: int = 8,
            state_fp16: bool = False,
        ):
            self.tokens = tokens
            self.m = m
            self.h = h
            self.dv = dv
            self.warps = warps
            self.r = rows_per_warp
            self.block_v = warps * rows_per_warp
            self.state_fp16 = state_fp16

        @cute.jit
        def __call__(
            self,
            pool_ptr: Int64,
            rk_ptr: Int64,
            rv_ptr: Int64,
            rg_ptr: Int64,
            rb_ptr: Int64,
            src_rows_ptr: Int64,
            acc_pos_ptr: Int64,
            dst_slots_ptr: Int64,
            dummy_ptr: Int64,
            pool_layer_b: Int64,
            pool_slot_b: Int64,
            pool_head_b: Int64,
            rk_layer_b: Int64,
            rv_layer_b: Int64,
            rg_layer_b: Int64,
            rb_layer_b: Int64,
            num_gens: Int32,
            total_pairs: Int32,
            stream: _drv.CUstream,
        ):
            dv_tiles = self.dv // self.block_v
            self.kernel(
                pool_ptr,
                rk_ptr,
                rv_ptr,
                rg_ptr,
                rb_ptr,
                src_rows_ptr,
                acc_pos_ptr,
                dst_slots_ptr,
                dummy_ptr,
                pool_layer_b,
                pool_slot_b,
                pool_head_b,
                rk_layer_b,
                rv_layer_b,
                rg_layer_b,
                rb_layer_b,
                num_gens,
            ).launch(
                grid=(total_pairs, self.h, dv_tiles),
                block=(self.warps * 32, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            pool_ptr: Int64,
            rk_ptr: Int64,
            rv_ptr: Int64,
            rg_ptr: Int64,
            rb_ptr: Int64,
            src_rows_ptr: Int64,
            acc_pos_ptr: Int64,
            dst_slots_ptr: Int64,
            dummy_ptr: Int64,
            pool_layer_b: Int64,
            pool_slot_b: Int64,
            pool_head_b: Int64,
            rk_layer_b: Int64,
            rv_layer_b: Int64,
            rg_layer_b: Int64,
            rb_layer_b: Int64,
            num_gens: Int32,
        ):
            pair, head, tile = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp = tid >> Int32(5)
            lane = tid & Int32(31)

            layer = Int64(pair // num_gens)
            g = Int64(pair % num_gens)
            is_dum = Int32(0)
            if dummy_ptr != Int64(0):
                is_dum = _ld_u8_nc(dummy_ptr + g)
            dst_slot = Int64(_ld_i32_nc(dst_slots_ptr + g * Int64(4)))
            irow = Int64(_ld_i32_nc(src_rows_ptr + g * Int64(4)))
            acc = _ld_i32_nc(acc_pos_ptr + g * Int64(4))
            if acc >= Int32(self.tokens):
                acc = Int32(self.tokens - 1)

            if is_dum == Int32(0) and dst_slot >= Int64(0) and irow >= Int64(0) and acc >= Int32(0):
                v0_base = Int64(tile * self.block_v + warp * self.r)
                k_byte_state = Int64(lane) * Int64(8 if self.state_fp16 else 16)
                state_row_b = Int64(256 if self.state_fp16 else 512)
                k_byte_bf16 = Int64(lane) * Int64(8)
                eps = Float32(1e-6)

                pool_head = (
                    pool_ptr
                    + layer * pool_layer_b
                    + dst_slot * pool_slot_b
                    + Int64(head) * pool_head_b
                )
                s0 = [Float32(0.0)] * self.r
                s1 = [Float32(0.0)] * self.r
                s2 = [Float32(0.0)] * self.r
                s3 = [Float32(0.0)] * self.r
                for r in cutlass.range_constexpr(self.r):
                    addr_r = pool_head + (v0_base + Int64(r)) * state_row_b + k_byte_state
                    if cutlass.const_expr(self.state_fp16):
                        s0[r], s1[r], s2[r], s3[r] = _ld_f16x4_to_f32x4_cs(addr_r)
                    else:
                        s0[r], s1[r], s2[r], s3[r] = _ld_f32x4_cs(addr_r)

                rk_l = rk_ptr + layer * rk_layer_b
                rv_l = rv_ptr + layer * rv_layer_b
                rg_l = rg_ptr + layer * rg_layer_b
                rb_l = rb_ptr + layer * rb_layer_b

                for t in cutlass.range_constexpr(self.tokens):
                    if Int32(t) <= acc:
                        rg_off = (
                            (irow * Int64(self.tokens) + Int64(t)) * Int64(self.h) + Int64(head)
                        ) * Int64(4)
                        g_lin = _ld_f32_nc(rg_l + rg_off)
                        for r in cutlass.range_constexpr(self.r):
                            s0[r] = s0[r] * g_lin
                            s1[r] = s1[r] * g_lin
                            s2[r] = s2[r] * g_lin
                            s3[r] = s3[r] * g_lin

                        for j in cutlass.range_constexpr(self.m):
                            idx_h = (
                                ((irow * Int64(self.tokens) + Int64(t)) * Int64(self.m) + Int64(j))
                                * Int64(self.h)
                                + Int64(head)
                            )
                            k0, k1, k2, k3 = _ld_bf16x4_to_f32x4(
                                rk_l + idx_h * Int64(256) + k_byte_bf16
                            )
                            inv_k = _rsqrt_f32(
                                _warp_sum_f32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + eps
                            )
                            k0 = k0 * inv_k
                            k1 = k1 * inv_k
                            k2 = k2 * inv_k
                            k3 = k3 * inv_k
                            beta = _ld_f32_nc(rb_l + idx_h * Int64(4))
                            rv_base = idx_h * Int64(self.dv)
                            for r in cutlass.range_constexpr(self.r):
                                val_r = _ld_bf16_to_f32(
                                    rv_l + (rv_base + v0_base + Int64(r)) * Int64(2)
                                )
                                dot_r = _warp_sum_f32(
                                    s0[r] * k0 + s1[r] * k1 + s2[r] * k2 + s3[r] * k3
                                )
                                delta_r = (val_r - dot_r) * beta
                                s0[r] = s0[r] + delta_r * k0
                                s1[r] = s1[r] + delta_r * k1
                                s2[r] = s2[r] + delta_r * k2
                                s3[r] = s3[r] + delta_r * k3

                for r in cutlass.range_constexpr(self.r):
                    addr_r = pool_head + (v0_base + Int64(r)) * state_row_b + k_byte_state
                    if cutlass.const_expr(self.state_fp16):
                        _st_f16x4_from_f32x4_cs(addr_r, s0[r], s1[r], s2[r], s3[r])
                    else:
                        _st_f32x4_cs(addr_r, s0[r], s1[r], s2[r], s3[r])

    @functools.cache
    def _compile_verify_conv(width: int, block_c: int, use_pdl: bool):
        from ..moe.tp_nvls_sm90 import _FastCuteLauncher

        kobj = FusedVerifyConvSm90Kernel(width=width, block_c=block_c, use_pdl=use_pdl)
        if hasattr(kobj.kernel, "set_name_prefix"):
            kobj.kernel.set_name_prefix(
                FusedVerifyConvSm90Kernel.__name__,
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
            Int32(block_c),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            _drv.CUstream(0),
        )
        return _FastCuteLauncher(fn, ("i64",) * 7 + ("i32",) + ("i64",) * 5 + ("i32",))

    @functools.cache
    def _compile_gdp_decode(
        tokens: int,
        m: int,
        h: int,
        dv: int,
        use_pdl: bool,
        warps: int = 1,
        rows_per_warp: int = 4,
        state_fp16: bool = False,
    ):
        from ..moe.tp_nvls_sm90 import _FastCuteLauncher

        kobj = GdpDecodeWarpSm90Kernel(
            tokens=tokens,
            m=m,
            h=h,
            dv=dv,
            warps=warps,
            rows_per_warp=rows_per_warp,
            use_pdl=use_pdl,
            state_fp16=state_fp16,
        )
        if hasattr(kobj.kernel, "set_name_prefix"):
            kobj.kernel.set_name_prefix(
                GdpDecodeWarpSm90Kernel.__name__,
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
            Float32(-20.0),
            Int32(1),
            _drv.CUstream(0),
        )
        return _FastCuteLauncher(fn, ("i64",) * 21 + ("f32", "i32"))

    @functools.cache
    def _compile_gdp_decode_replay_verify(
        tokens: int,
        m: int,
        h: int,
        dv: int,
        use_pdl: bool,
        warps: int = 1,
        rows_per_warp: int = 4,
        state_fp16: bool = False,
    ):
        from ..moe.tp_nvls_sm90 import _FastCuteLauncher

        kobj = GdpDecodeReplayVerifySm90Kernel(
            tokens=tokens,
            m=m,
            h=h,
            dv=dv,
            warps=warps,
            rows_per_warp=rows_per_warp,
            use_pdl=use_pdl,
            state_fp16=state_fp16,
        )
        if hasattr(kobj.kernel, "set_name_prefix"):
            kobj.kernel.set_name_prefix(
                GdpDecodeReplayVerifySm90Kernel.__name__,
                remove_cutlass_symbol=True,
                keep_mangled_name=False,
            )
        fn = cute.compile(
            kobj,
            *([Int64(0)] * 22),
            Float32(-50.0),
            Int32(1),
            _drv.CUstream(0),
        )
        return _FastCuteLauncher(fn, ("i64",) * 22 + ("f32", "i32"))

    @functools.cache
    def _compile_gdp_replay_promote(
        tokens: int,
        m: int,
        h: int,
        dv: int,
        warps: int = 1,
        rows_per_warp: int = 8,
        state_fp16: bool = False,
    ):
        from ..moe.tp_nvls_sm90 import _FastCuteLauncher

        kobj = GdpReplayPromoteSm90Kernel(
            tokens=tokens,
            m=m,
            h=h,
            dv=dv,
            warps=warps,
            rows_per_warp=rows_per_warp,
            state_fp16=state_fp16,
        )
        if hasattr(kobj.kernel, "set_name_prefix"):
            kobj.kernel.set_name_prefix(
                GdpReplayPromoteSm90Kernel.__name__,
                remove_cutlass_symbol=True,
                keep_mangled_name=False,
            )
        fn = cute.compile(
            kobj,
            *([Int64(0)] * 16),
            Int32(1),
            Int32(1),
            _drv.CUstream(0),
        )
        return _FastCuteLauncher(fn, ("i64",) * 16 + ("i32", "i32"))


def fused_verify_conv_cute_sm90(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_pool: torch.Tensor,
    inter_conv: torch.Tensor,
    slots: torch.Tensor,
    inter_rows: torch.Tensor,
    width: int,
) -> torch.Tensor | None:
    """CuTe DSL 128-bit coalesced K=4 verify causal_conv1d (returns None to fall back to Triton)."""
    if not (_CUTE_READY and _USE_CUTE_GDP):
        return None
    if (
        not raw.is_cuda
        or raw.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or conv_pool.dtype != torch.bfloat16
        or inter_conv.dtype != torch.bfloat16
        or slots.dtype != torch.int32
        or inter_rows.dtype != torch.int32
        or weight.shape[-1] != 4
        or width < 2
        or width > 8
    ):
        return None
    C = raw.shape[-1]
    B = slots.numel()
    if B <= 2 and C % 64 == 0:
        block_c = 64
        row_align_mask = 3
    elif C % 256 == 0:
        block_c = 256
        row_align_mask = 7
    elif C % 64 == 0:
        block_c = 64
        row_align_mask = 3
    else:
        return None
    if (
        raw.stride(1) != 1
        or weight.stride(0) != 4
        or weight.stride(1) != 1
        or conv_pool.stride(1) != 3
        or conv_pool.stride(2) != 1
        or inter_conv.stride(2) != 3
        or inter_conv.stride(3) != 1
        or slots.stride(0) != 1
        or inter_rows.stride(0) != 1
    ):
        return None
    raw_row_b = raw.stride(0) * 2
    pool_s_b = conv_pool.stride(0) * 2
    inter_r_b = inter_conv.stride(0) * 2
    inter_w_b = inter_conv.stride(1) * 2
    if (
        (raw.data_ptr() & row_align_mask) != 0
        or (raw_row_b & row_align_mask) != 0
        or (weight.data_ptr() & 7) != 0
        or (conv_pool.data_ptr() & 15) != 0
        or (pool_s_b & 15) != 0
        or (inter_conv.data_ptr() & 15) != 0
        or (inter_r_b & 15) != 0
        or (inter_w_b & 15) != 0
    ):
        return None
    B = slots.numel()
    if B == 0:
        return torch.empty((0, C), dtype=torch.bfloat16, device=raw.device)
    out = torch.empty((B * width, C), dtype=torch.bfloat16, device=raw.device)
    if (out.data_ptr() & row_align_mask) != 0:
        return None
    launcher = _compile_verify_conv(width, block_c, _USE_SM90_PDL)
    launcher.launch(
        (
            raw.data_ptr(),
            weight.data_ptr(),
            conv_pool.data_ptr(),
            inter_conv.data_ptr(),
            slots.data_ptr(),
            inter_rows.data_ptr(),
            out.data_ptr(),
            C,
            raw_row_b,
            pool_s_b,
            inter_r_b,
            inter_w_b,
            out.stride(0) * 2,
            B,
        ),
        torch.cuda.current_stream(raw.device).cuda_stream,
    )
    return out


def gdp_decode_cute_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_time: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    g_clamp: float,
    state: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
    intermediate: torch.Tensor | None,
    intermediate_rows: torch.Tensor | None,
    tokens_per_decode: int,
) -> bool:
    """CuTe DSL 128-bit streaming GDP decode (returns False to fall back to Triton)."""
    if not (_CUTE_READY and _USE_CUTE_GDP):
        return False
    if slots.numel() == 0:
        return True
    _, m, h, dk = k.shape
    dv = v.shape[-1]
    if (
        dk != 128
        or dv % 8 != 0
        or tokens_per_decode < 1
        or tokens_per_decode > 8
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or raw_time.dtype != torch.bfloat16
        or raw_beta.dtype != torch.bfloat16
        or a_log.dtype != torch.float32
        or dt_bias.dtype != torch.float32
        or state.dtype not in (torch.float32, torch.float16)
        or out.dtype != torch.bfloat16
        or slots.dtype != torch.int32
        or slots.stride(0) != 1
        or not a_log.is_contiguous()
        or not dt_bias.is_contiguous()
    ):
        return False
    if (
        q.stride(1) != 128
        or q.stride(2) != 1
        or k.stride(1) != h * 128
        or k.stride(2) != 128
        or k.stride(3) != 1
        or v.stride(1) != h * dv
        or v.stride(2) != dv
        or v.stride(3) != 1
        or raw_time.stride(1) != 1
        or out.stride(0) != h * dv
        or out.stride(1) != dv
        or out.stride(2) != 1
        or state.stride(2) != 128
        or state.stride(3) != 1
    ):
        return False
    if raw_beta.ndim == 2:
        if raw_beta.stride(1) != 1:
            return False
    elif raw_beta.ndim == 3:
        if raw_beta.stride(1) != h or raw_beta.stride(2) != 1:
            return False
    else:
        return False

    state_fp16 = state.dtype == torch.float16
    state_elem_b = 2 if state_fp16 else 4
    state_align = 7 if state_fp16 else 15
    q_row_b = q.stride(0) * 2
    k_row_b = k.stride(0) * 2
    v_row_b = v.stride(0) * 2
    time_row_b = raw_time.stride(0) * 2
    beta_row_b = raw_beta.stride(0) * 2
    slot_stride_b = state.stride(0) * state_elem_b
    head_stride_b = state.stride(1) * state_elem_b
    if (
        (q.data_ptr() & 7) != 0
        or (q_row_b & 7) != 0
        or (k.data_ptr() & 7) != 0
        or (k_row_b & 7) != 0
        or (state.data_ptr() & state_align) != 0
        or (slot_stride_b & state_align) != 0
        or (head_stride_b & state_align) != 0
    ):
        return False

    if tokens_per_decode > 1:
        if (
            intermediate is None
            or intermediate_rows is None
            or intermediate.dtype != state.dtype
            or intermediate_rows.dtype != torch.int32
            or intermediate_rows.stride(0) != 1
            or intermediate.stride(2) != dv * 128
            or intermediate.stride(3) != 128
            or intermediate.stride(4) != 1
        ):
            return False
        inter_ptr = intermediate.data_ptr()
        rows_ptr = intermediate_rows.data_ptr()
        inter_row_b = intermediate.stride(0) * state_elem_b
        inter_tok_b = intermediate.stride(1) * state_elem_b
        if (
            (inter_ptr & state_align) != 0
            or (inter_row_b & state_align) != 0
            or (inter_tok_b & state_align) != 0
        ):
            return False
        use_pdl = _USE_SM90_PDL
    else:
        inter_ptr = 0
        rows_ptr = 0
        inter_row_b = 0
        inter_tok_b = 0
        use_pdl = False

    batch = slots.numel()
    if batch <= 2:
        warps, rows_per_warp = 2, 2
    else:
        warps, rows_per_warp = 1, 4
    launcher = _compile_gdp_decode(
        tokens_per_decode, m, h, dv, use_pdl, warps, rows_per_warp, state_fp16
    )
    launcher.launch(
        (
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            raw_time.data_ptr(),
            raw_beta.data_ptr(),
            a_log.data_ptr(),
            dt_bias.data_ptr(),
            state.data_ptr(),
            slots.data_ptr(),
            out.data_ptr(),
            inter_ptr,
            rows_ptr,
            q_row_b,
            k_row_b,
            v_row_b,
            time_row_b,
            beta_row_b,
            slot_stride_b,
            head_stride_b,
            inter_row_b,
            inter_tok_b,
            -float(g_clamp),
            batch,
        ),
        torch.cuda.current_stream(q.device).cuda_stream,
    )
    return True


def is_cute_gdp_replay_ready() -> bool:
    """Return True when SM90 CuTe DSL GDP replay verify/promote kernels are available."""
    return bool(_CUTE_READY and _USE_CUTE_GDP)


def gdp_decode_replay_verify_cute_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_time: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    g_clamp: float,
    state: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
    replay_k: torch.Tensor,
    replay_v: torch.Tensor,
    replay_g: torch.Tensor,
    replay_beta: torch.Tensor,
    intermediate_rows: torch.Tensor,
    tokens_per_decode: int,
) -> bool:
    """Read-only CuTe DSL speculative GDP verify that logs compact (k, v, g, beta) replay records."""
    if not (_CUTE_READY and _USE_CUTE_GDP):
        return False
    if slots.numel() == 0:
        return True
    _, m, h, dk = k.shape
    dv = v.shape[-1]
    if (
        dk != 128
        or dv % 8 != 0
        or tokens_per_decode < 2
        or tokens_per_decode > 8
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or raw_time.dtype != torch.bfloat16
        or raw_beta.dtype != torch.bfloat16
        or a_log.dtype != torch.float32
        or dt_bias.dtype != torch.float32
        or state.dtype not in (torch.float32, torch.float16)
        or out.dtype != torch.bfloat16
        or slots.dtype != torch.int32
        or slots.stride(0) != 1
        or intermediate_rows.dtype != torch.int32
        or intermediate_rows.stride(0) != 1
        or not a_log.is_contiguous()
        or not dt_bias.is_contiguous()
        or not replay_k.is_contiguous()
        or not replay_v.is_contiguous()
        or not replay_g.is_contiguous()
        or not replay_beta.is_contiguous()
        or replay_k.dtype != torch.bfloat16
        or replay_v.dtype != torch.bfloat16
        or replay_g.dtype != torch.float32
        or replay_beta.dtype != torch.float32
    ):
        return False
    if (
        q.stride(1) != 128
        or q.stride(2) != 1
        or k.stride(1) != h * 128
        or k.stride(2) != 128
        or k.stride(3) != 1
        or v.stride(1) != h * dv
        or v.stride(2) != dv
        or v.stride(3) != 1
        or raw_time.stride(1) != 1
        or out.stride(0) != h * dv
        or out.stride(1) != dv
        or out.stride(2) != 1
        or state.stride(2) != 128
        or state.stride(3) != 1
    ):
        return False
    if raw_beta.ndim == 2:
        if raw_beta.stride(1) != 1:
            return False
    elif raw_beta.ndim == 3:
        if raw_beta.stride(1) != h or raw_beta.stride(2) != 1:
            return False
    else:
        return False

    state_fp16 = state.dtype == torch.float16
    state_elem_b = 2 if state_fp16 else 4
    state_align = 7 if state_fp16 else 15
    q_row_b = q.stride(0) * 2
    k_row_b = k.stride(0) * 2
    v_row_b = v.stride(0) * 2
    time_row_b = raw_time.stride(0) * 2
    beta_row_b = raw_beta.stride(0) * 2
    slot_stride_b = state.stride(0) * state_elem_b
    head_stride_b = state.stride(1) * state_elem_b
    if (
        (q.data_ptr() & 7) != 0
        or (q_row_b & 7) != 0
        or (k.data_ptr() & 7) != 0
        or (k_row_b & 7) != 0
        or (replay_k.data_ptr() & 7) != 0
        or (state.data_ptr() & state_align) != 0
        or (slot_stride_b & state_align) != 0
        or (head_stride_b & state_align) != 0
    ):
        return False

    batch = slots.numel()
    if batch <= 2:
        warps, rows_per_warp = 2, 2
    elif dv >= 128 and batch <= 8:
        warps, rows_per_warp = 2, 8
    elif dv >= 128:
        warps, rows_per_warp = 1, 8
    else:
        warps, rows_per_warp = 1, 4
    launcher = _compile_gdp_decode_replay_verify(
        tokens_per_decode, m, h, dv, _USE_SM90_PDL, warps, rows_per_warp, state_fp16
    )
    launcher.launch(
        (
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            raw_time.data_ptr(),
            raw_beta.data_ptr(),
            a_log.data_ptr(),
            dt_bias.data_ptr(),
            state.data_ptr(),
            slots.data_ptr(),
            out.data_ptr(),
            replay_k.data_ptr(),
            replay_v.data_ptr(),
            replay_g.data_ptr(),
            replay_beta.data_ptr(),
            intermediate_rows.data_ptr(),
            q_row_b,
            k_row_b,
            v_row_b,
            time_row_b,
            beta_row_b,
            slot_stride_b,
            head_stride_b,
            -float(g_clamp),
            batch,
        ),
        torch.cuda.current_stream(q.device).cuda_stream,
    )
    return True


def gdp_replay_promote_cute_sm90(
    stacked_ssm: torch.Tensor,
    replay_k: torch.Tensor,
    replay_v: torch.Tensor,
    replay_g: torch.Tensor,
    replay_beta: torch.Tensor,
    source_state_indices: torch.Tensor,
    accepted_positions: torch.Tensor,
    destination_state_indices: torch.Tensor,
    is_dummy_request: torch.Tensor | None = None,
) -> None:
    """Single-launch multi-layer in-place GDP state promotion from compact replay records."""
    num_gens = int(destination_state_indices.numel())
    if num_gens == 0:
        return
    num_layers, _, tokens, m, h, dk = replay_k.shape
    dv = replay_v.shape[-1]
    assert dk == 128 and dv % 8 == 0
    assert stacked_ssm.dtype in (torch.float32, torch.float16)
    state_fp16 = stacked_ssm.dtype == torch.float16
    state_elem_b = 2 if state_fp16 else 4
    src_rows = source_state_indices.to(torch.int32).contiguous()
    acc_pos = accepted_positions.to(torch.int32).contiguous()
    dst_slots = destination_state_indices.to(torch.int32).contiguous()
    dummy_ptr = 0
    if is_dummy_request is not None:
        dummy_buf = (
            is_dummy_request.view(torch.uint8)
            if is_dummy_request.dtype == torch.bool
            else is_dummy_request.to(torch.uint8)
        )
        if not dummy_buf.is_contiguous():
            dummy_buf = dummy_buf.contiguous()
        dummy_ptr = dummy_buf.data_ptr()

    if dv >= 128 and num_gens >= 8:
        warps, rows_per_warp = 4, 8
    else:
        warps, rows_per_warp = 1, 8
    launcher = _compile_gdp_replay_promote(
        tokens, m, h, dv, warps, rows_per_warp, state_fp16
    )
    launcher.launch(
        (
            stacked_ssm.data_ptr(),
            replay_k.data_ptr(),
            replay_v.data_ptr(),
            replay_g.data_ptr(),
            replay_beta.data_ptr(),
            src_rows.data_ptr(),
            acc_pos.data_ptr(),
            dst_slots.data_ptr(),
            dummy_ptr,
            stacked_ssm.stride(0) * state_elem_b,
            stacked_ssm.stride(1) * state_elem_b,
            stacked_ssm.stride(2) * state_elem_b,
            replay_k.stride(0) * 2,
            replay_v.stride(0) * 2,
            replay_g.stride(0) * 4,
            replay_beta.stride(0) * 4,
            num_gens,
            num_layers * num_gens,
        ),
        torch.cuda.current_stream(stacked_ssm.device).cuda_stream,
    )


def warmup_cute_gdp_sm90(
    *,
    m: int,
    h: int,
    dv: int,
    dk: int,
    widths: tuple[int, ...] = (1, 3, 4),
    state_fp16: bool = False,
) -> None:
    """Pre-compile CuTe DSL GDP verify conv, decode, and replay promote kernels before CG capture."""
    if not (_CUTE_READY and _USE_CUTE_GDP):
        return
    if dk != 128 or dv % 8 != 0:
        return
    conv_c = m * h * dv + m * h * dk + h * dk
    for w in widths:
        if w > 1:
            if conv_c % 256 == 0:
                _compile_verify_conv(w, 256, _USE_SM90_PDL)
            if conv_c % 64 == 0:
                _compile_verify_conv(w, 64, _USE_SM90_PDL)
            _compile_gdp_decode_replay_verify(
                w, m, h, dv, _USE_SM90_PDL, 2, 2, state_fp16
            )
            _compile_gdp_decode_replay_verify(
                w, m, h, dv, _USE_SM90_PDL, 1, 4, state_fp16
            )
            if dv >= 128:
                _compile_gdp_decode_replay_verify(
                    w, m, h, dv, _USE_SM90_PDL, 2, 8, state_fp16
                )
                _compile_gdp_decode_replay_verify(
                    w, m, h, dv, _USE_SM90_PDL, 1, 8, state_fp16
                )
            _compile_gdp_replay_promote(w, m, h, dv, 1, 8, state_fp16)
            if dv >= 128:
                _compile_gdp_replay_promote(w, m, h, dv, 4, 8, state_fp16)
        pdl = _USE_SM90_PDL if w > 1 else False
        _compile_gdp_decode(w, m, h, dv, pdl, 2, 2, state_fp16)
        _compile_gdp_decode(w, m, h, dv, pdl, 1, 4, state_fp16)
