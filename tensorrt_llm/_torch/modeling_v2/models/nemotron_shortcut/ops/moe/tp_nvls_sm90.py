# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) NVSwitch3 NVLS 1-Hop Inline-Self-Clean Cluster-DSMEM TP AllReduce.

All 3 fused TP AllReduce kernels use 1-hop NVSwitch3 multicast push + local spin-read with
inline self-clean on the hot cache line (ZERO inter-rank barriers, ZERO delay-clear loop,
ZERO variable-M stale-slot hazard) + SM90 Thread Block Cluster DSMEM reduction + SM90 PDL:

1. ``TpNvlsArRmsnormSm90Kernel`` (FP32 latent AR + RMSNorm):
   - 1-hop ``multimem.st.relaxed.sys.global.v4.f32`` (``-0.0f32`` sentinel ``0x80000000``).
   - 4-slot fixed rank-major ring, inline self-clean of remote peer vectors while polling.
2. ``TpNvlsArWideResidualSm90Kernel`` (BF16 AR + optional replicated add + S=3 WideResidual + 1/2 RMSNorm):
   - 1-hop ``multimem.st`` with SM90 1-cycle ``add.rn.bf16x2(..., +0.0)`` sentinel sanitize.
   - SM90 Thread Block Cluster (``split = 8`` for M<=8, ``4`` for M<=16, ``2`` for M<=32, ``1`` for M>32)
     spreading small-M rows across up to 8x more SMs with single-barrier DSMEM ``sum_sq`` reduction.
   - Overlaps all 3 FP32 residual-stream HBM loads with NVSwitch3 multicast flight; prefetches
     RMSNorm weights before ``griddepcontrol.wait`` under SM90 PDL.
3. ``TpNvlsArAddRmsnormSm90Kernel`` (BF16 AR + optional replicated add + residual add + RMSNorm):
   - Same 1-hop inline-self-clean 4-slot NVLS ring + SM90 Cluster DSMEM (``split = 8/4/2/1``) + PDL.

Hardware memory-ordering discipline:
  - ``state[0]`` (monotonic call step, ``slot = step & 3``) read with ``ld.acquire.gpu`` (``~{memory}``)
    and published by the last CTA (``atom.acq_rel.gpu.global.add`` on ``state[1]``) with
    ``st.release.gpu`` (``~{memory}``) so PTXAS cannot reorder ring advancement across self-cleans
    under high-rate CUDA-Graph replay.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import functools
import os
import threading
from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from tensorrt_llm.logger import logger

_NVLS_ENABLED = os.environ.get("TLLM_SHORTCUT_SM90_NVLS", "1") != "0"
_PDL_ENABLED = os.environ.get("TLLM_SHORTCUT_SM90_PDL", "1") != "0"
_FAST_LAUNCH_ENABLED = os.environ.get("TLLM_SHORTCUT_SM90_FAST_CUTE_LAUNCH", "1") != "0"
_NVLS_RS_SPLIT_BAR_ENABLED = os.environ.get("TLLM_SHORTCUT_SM90_NVLS_RS_SPLIT_BAR", "1") != "0"
_NVLS_AG_SPLIT_BAR_ENABLED = os.environ.get("TLLM_SHORTCUT_SM90_NVLS_AG_SPLIT_BAR", "1") != "0"

_NUM_SLOTS = 4
_RS_NUM_SLOTS = 2
_SENT_F32 = 0x80000000  # -0.0f32
_SENT_BF16X2 = 0x80008000  # (-0.0bf16, -0.0bf16)
_SENT_FP8W = 0x80808080  # 4x (-0.0fp8) / neg-subnormal f32 / -2139062144 i32


class _FastCuteLauncher:
    """Zero-allocation JitExecutor.run_compiled_program wrapper (~3.8us vs 29-84us eager dispatch)."""

    _CTYPE_MAP = {
        "i64": ctypes.c_int64,
        "i32": ctypes.c_int32,
        "f32": ctypes.c_float,
    }
    _CUTLASS_MAP = {
        "i64": Int64,
        "i32": Int32,
        "f32": Float32,
    }

    def __init__(self, fn: Any, scalar_kinds: tuple[str, ...]) -> None:
        self._fn = fn
        self._kinds = scalar_kinds
        self._n = len(scalar_kinds)
        self._tls = threading.local()
        self._stream_mode: str | None = None  # "int" | "c_void_p" | "custream" | "fallback"
        self._ex: Any = None

    def _init_executor(self, vals: tuple[Any, ...], stream_ptr: int) -> None:
        from cuda.bindings import driver as _drv

        wrapped = tuple(self._CUTLASS_MAP[k](v) for k, v in zip(self._kinds, vals))
        cs = _drv.CUstream(stream_ptr)
        self._fn(*wrapped, cs)
        if not _FAST_LAUNCH_ENABLED:
            self._stream_mode = "fallback"
            return
        ex = getattr(self._fn, "_default_executor", None)
        if ex is None or not hasattr(ex, "run_compiled_program"):
            self._stream_mode = "fallback"
            return
        try:
            tmpl, keep = self._fn.generate_execution_args(*wrapped, cs)
            if len(tmpl) != self._n + 1:
                self._stream_mode = "fallback"
                return
            last = tmpl[-1]
            if isinstance(last, int) and len(keep) == 1 and "Stream" in type(keep[0]).__name__:
                mode = "int_ptr"
            elif isinstance(last, ctypes.c_void_p):
                mode = "c_void_p_ptr"
            else:
                self._stream_mode = "fallback"
                return
            self._ex = ex
            self._stream_mode = mode
        except Exception:
            self._stream_mode = "fallback"

    def launch(self, vals: tuple[Any, ...], stream_ptr: int) -> None:
        mode = self._stream_mode
        if mode is None:
            if torch.cuda.is_current_stream_capturing():
                from cuda.bindings import driver as _drv

                wrapped = tuple(self._CUTLASS_MAP[k](v) for k, v in zip(self._kinds, vals))
                self._fn(*wrapped, _drv.CUstream(stream_ptr))
                return
            self._init_executor(vals, stream_ptr)
            return
        if mode == "fallback":
            from cuda.bindings import driver as _drv

            wrapped = tuple(self._CUTLASS_MAP[k](v) for k, v in zip(self._kinds, vals))
            self._fn(*wrapped, _drv.CUstream(stream_ptr))
            return
        state = getattr(self._tls, "buf", None)
        if state is None:
            slots = [self._CTYPE_MAP[k](0) for k in self._kinds]
            stream_slot = ctypes.c_void_p(0)
            exe_args: list[Any] = [ctypes.c_void_p(ctypes.addressof(s)) for s in slots]
            s_addr = ctypes.addressof(stream_slot)
            exe_args.append(s_addr if mode == "int_ptr" else ctypes.c_void_p(s_addr))
            state = (slots, stream_slot, exe_args)
            self._tls.buf = state
        slots, stream_slot, exe_args = state
        for i in range(self._n):
            slots[i].value = vals[i]
        stream_slot.value = int(stream_ptr)
        self._ex.run_compiled_program(exe_args)


# ---------------------------------------------------------------------------
# SM90 PTX primitives
# ---------------------------------------------------------------------------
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


@dsl_user_op
def _sanitize_f32(x: Uint32, *, loc=None, ip=None) -> Uint32:
    # IEEE-754: (-0.0f) + (+0.0f) = +0.0f; every other f32 bit pattern is unchanged.
    return Uint32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[x.ir_value(loc=loc, ip=ip)],
            asm_string=(
                "{\n\t"
                ".reg .f32 f_in, f_out;\n\t"
                "mov.b32 f_in, $1;\n\t"
                "add.rn.f32 f_out, f_in, 0f00000000;\n\t"
                "mov.b32 $0, f_out;\n\t"
                "}"
            ),
            constraints="=r,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sanitize_bf16x2(x: Uint32, *, loc=None, ip=None) -> Uint32:
    # SM90 1-cycle: (-0.0bf16, -0.0bf16) + (+0.0bf16, +0.0bf16) = (+0.0bf16, +0.0bf16).
    return Uint32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[x.ir_value(loc=loc, ip=ip)],
            asm_string=(
                "{\n\t"
                ".reg .b32 z;\n\t"
                "mov.b32 z, 0;\n\t"
                "add.rn.bf16x2 $0, $1, z;\n\t"
                "}"
            ),
            constraints="=r,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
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
def _ld_u32x4_pf(addr: Int64, *, loc=None, ip=None):
    """Side-effecting immutable weight load pinned before griddepcontrol.wait."""
    st = llvm.inline_asm(
        res=llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        operands_=[addr.ir_value(loc=loc, ip=ip)],
        asm_string="ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        constraints="=r,=r,=r,=r,l",
        has_side_effects=True,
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
def _ld_f32_pf(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            res=T.f32(),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.global.nc.f32 $0, [$1];",
            constraints="=f,l",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_u32x2_pf(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        res=llvm.StructType.get_literal([T.i32(), T.i32()]),
        operands_=[addr.ir_value(loc=loc, ip=ip)],
        asm_string="ld.global.nc.v2.u32 {$0, $1}, [$2];",
        constraints="=r,=r,l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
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
def _st_u32x4(addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[
            addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
            v2.ir_value(loc=loc, ip=ip),
            v3.ir_value(loc=loc, ip=ip),
        ],
        asm_string="st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        constraints="l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_u32x2(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[
            addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
        ],
        asm_string="st.global.v2.u32 [$0], {$1, $2};",
        constraints="l,r,r",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_f32x4(addr: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[
            addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
            v2.ir_value(loc=loc, ip=ip),
            v3.ir_value(loc=loc, ip=ip),
        ],
        asm_string="st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        constraints="l,f,f,f,f",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_gpu_v4_u32(
    addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
):
    """Tail self-clean write back to -0.0 sentinel in local L2 (unicast address on own GPU)."""
    llvm.inline_asm(
        res=None,
        operands_=[
            addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
            v2.ir_value(loc=loc, ip=ip),
            v3.ir_value(loc=loc, ip=ip),
        ],
        asm_string="st.relaxed.gpu.global.v4.u32 [$0], {$1, $2, $3, $4};",
        constraints="l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _multimem_st_v4_u32(
    mc_addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
):
    llvm.inline_asm(
        res=None,
        operands_=[
            mc_addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
            v2.ir_value(loc=loc, ip=ip),
            v3.ir_value(loc=loc, ip=ip),
        ],
        asm_string=(
            "{\n\t"
            ".reg .f32 f0, f1, f2, f3;\n\t"
            "mov.b32 f0, $1;\n\t"
            "mov.b32 f1, $2;\n\t"
            "mov.b32 f2, $3;\n\t"
            "mov.b32 f3, $4;\n\t"
            "multimem.st.relaxed.sys.global.v4.f32 [$0], {f0, f1, f2, f3};\n\t"
            "}"
        ),
        constraints="l,r,r,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_sys_v4_u32(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        res=llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        operands_=[addr.ir_value(loc=loc, ip=ip)],
        asm_string="ld.acquire.sys.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        constraints="=r,=r,=r,=r,l",
        has_side_effects=True,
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
def _clean4_f32(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[
                w0.ir_value(loc=loc, ip=ip),
                w1.ir_value(loc=loc, ip=ip),
                w2.ir_value(loc=loc, ip=ip),
                w3.ir_value(loc=loc, ip=ip),
            ],
            asm_string=(
                "{\n\t"
                ".reg .pred p;\n\t"
                "setp.ne.b32 p, $1, 0x80000000;\n\t"
                "setp.ne.and.b32 p, $2, 0x80000000, p;\n\t"
                "setp.ne.and.b32 p, $3, 0x80000000, p;\n\t"
                "setp.ne.and.b32 p, $4, 0x80000000, p;\n\t"
                "selp.u32 $0, 1, 0, p;\n\t"
                "}"
            ),
            constraints="=r,r,r,r,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clean4_bf16(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None) -> Int32:
    """Return 1 iff none of the 8 bf16 lanes equals the -0.0bf16 sentinel (0x8000)."""
    return Int32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[
                w0.ir_value(loc=loc, ip=ip),
                w1.ir_value(loc=loc, ip=ip),
                w2.ir_value(loc=loc, ip=ip),
                w3.ir_value(loc=loc, ip=ip),
            ],
            asm_string=(
                "{\n\t"
                ".reg .b32 a, b, c, d, m;\n\t"
                ".reg .pred p;\n\t"
                "xor.b32 a, $1, 0x80008000;\n\t"
                "xor.b32 b, $2, 0x80008000;\n\t"
                "xor.b32 c, $3, 0x80008000;\n\t"
                "xor.b32 d, $4, 0x80008000;\n\t"
                "and.b32 m, a, 0xffff;\n\tsetp.ne.b32 p, m, 0;\n\t"
                "and.b32 m, a, 0xffff0000;\n\tsetp.ne.and.b32 p, m, 0, p;\n\t"
                "and.b32 m, b, 0xffff;\n\tsetp.ne.and.b32 p, m, 0, p;\n\t"
                "and.b32 m, b, 0xffff0000;\n\tsetp.ne.and.b32 p, m, 0, p;\n\t"
                "and.b32 m, c, 0xffff;\n\tsetp.ne.and.b32 p, m, 0, p;\n\t"
                "and.b32 m, c, 0xffff0000;\n\tsetp.ne.and.b32 p, m, 0, p;\n\t"
                "and.b32 m, d, 0xffff;\n\tsetp.ne.and.b32 p, m, 0, p;\n\t"
                "and.b32 m, d, 0xffff0000;\n\tsetp.ne.and.b32 p, m, 0, p;\n\t"
                "selp.u32 $0, 1, 0, p;\n\t"
                "}"
            ),
            constraints="=r,r,r,r,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_acquire_gpu_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.acquire.gpu.global.u32 $0, [$1];",
            constraints="=r,l,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="st.relaxed.gpu.global.u32 [$0], $1;",
        constraints="l,r,~{memory}",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_release_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="st.release.gpu.global.u32 [$0], $1;",
        constraints="l,r,~{memory}",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_acq_rel_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            asm_string="atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            constraints="=r,l,r,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cluster_address(smem_ptr, rank, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                Int32(rank).ir_value(loc=loc, ip=ip),
            ],
            asm_string="mapa.shared::cluster.u32 $0, $1, $2;",
            constraints="=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store_cluster_f32(address: Int32, value: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[
            Int32(address).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        asm_string="st.shared::cluster.f32 [$0], $1;",
        constraints="r,f,~{memory}",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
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
def _u32_to_f32(u: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            res=T.f32(),
            operands_=[u.ir_value(loc=loc, ip=ip)],
            asm_string="mov.b32 $0, $1;",
            constraints="=f,r",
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
                "{\n\t"
                ".reg .b16 h;\n\t"
                ".reg .b32 b;\n\t"
                "cvt.rn.bf16.f32 h, $1;\n\t"
                "cvt.u32.u16 b, h;\n\t"
                "shl.b32 b, b, 16;\n\t"
                "mov.b32 $0, b;\n\t"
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
def _rsqrt_approx(x: Float32, *, loc=None, ip=None) -> Float32:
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
def _shfl_down_f32(v: Float32, delta: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            res=T.f32(),
            operands_=[v.ir_value(loc=loc, ip=ip), delta.ir_value(loc=loc, ip=ip)],
            asm_string="shfl.sync.down.b32 $0, $1, $2, 31, 0xffffffff;",
            constraints="=f,f,r",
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
def _f32x4_to_e4m3x4(
    a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> Uint32:
    """Pack 4 FP32 values into 4 FP8 E4M3 bytes (byte0=a, byte1=b, byte2=c, byte3=d)."""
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
                "{\n\t"
                ".reg .b16 lo, hi;\n\t"
                "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\t"
                "mov.b32 $0, {lo, hi};\n\t"
                "}"
            ),
            constraints="=r,f,f,f,f",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_to_u32(a: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[a.ir_value(loc=loc, ip=ip)],
            asm_string="mov.b32 $0, $1;",
            constraints="=r,f",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.global.u32 $0, [$1];",
            constraints="=r,l",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_u32(addr: Int64, v: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
        asm_string="st.global.u32 [$0], $1;",
        constraints="l,r",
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
def _sanitize_fp8w(u: Uint32, *, loc=None, ip=None) -> Uint32:
    """Replace 4x(-0.0fp8) sentinel 0x80808080 with 0x00000000 (exact 4x(+0.0fp8))."""
    return Uint32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[u.ir_value(loc=loc, ip=ip)],
            asm_string=(
                "{\n\t"
                ".reg .pred p;\n\t"
                "setp.eq.b32 p, $1, 0x80808080;\n\t"
                "selp.u32 $0, 0, $1, p;\n\t"
                "}"
            ),
            constraints="=r,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clean4_fp8w(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None) -> Int32:
    """Return 1 iff none of w0..w3 equals _SENT_FP8W (0x80808080)."""
    return Int32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[
                w0.ir_value(loc=loc, ip=ip),
                w1.ir_value(loc=loc, ip=ip),
                w2.ir_value(loc=loc, ip=ip),
                w3.ir_value(loc=loc, ip=ip),
            ],
            asm_string=(
                "{\n\t"
                ".reg .pred p;\n\t"
                "setp.ne.b32 p, $1, 0x80808080;\n\t"
                "setp.ne.and.b32 p, $2, 0x80808080, p;\n\t"
                "setp.ne.and.b32 p, $3, 0x80808080, p;\n\t"
                "setp.ne.and.b32 p, $4, 0x80808080, p;\n\t"
                "selp.u32 $0, 1, 0, p;\n\t"
                "}"
            ),
            constraints="=r,r,r,r,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_u32x2_cs(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip), v0.ir_value(loc=loc, ip=ip), v1.ir_value(loc=loc, ip=ip)],
        asm_string="st.global.cs.v2.u32 [$0], {$1, $2};",
        constraints="l,r,r",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_u32x4_cs(addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None):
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
def _multimem_red_release_sys_add_u32(addr: Int64, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="multimem.red.release.sys.global.add.u32 [$0], $1;",
        constraints="l,r,~{memory}",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_sys_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            res=T.i32(),
            operands_=[addr.ir_value(loc=loc, ip=ip)],
            asm_string="ld.acquire.sys.global.u32 $0, [$1];",
            constraints="=r,l,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _multimem_ld_reduce_add_v4_bf16x2(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        res=llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        operands_=[addr.ir_value(loc=loc, ip=ip)],
        asm_string="multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        constraints="=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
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
def _rsqrt_f32_nr(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            res=T.f32(),
            operands_=[x.ir_value(loc=loc, ip=ip)],
            asm_string=(
                "{\n\t"
                ".reg .f32 y, y2, xy2, corr;\n\t"
                "rsqrt.approx.f32 y, $1;\n\t"
                "mul.rn.f32 y2, y, y;\n\t"
                "mul.rn.f32 xy2, $1, y2;\n\t"
                "fma.rn.f32 corr, xy2, 0fBF000000, 0f3FC00000;\n\t"
                "mul.rn.f32 $0, y, corr;\n\t"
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
def _shfl_bfly_max_f32(v: Float32, delta: Int32, *, loc=None, ip=None) -> Float32:
    other = Float32(
        llvm.inline_asm(
            res=T.f32(),
            operands_=[v.ir_value(loc=loc, ip=ip), delta.ir_value(loc=loc, ip=ip)],
            asm_string="shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            constraints="=f,f,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )
    return _max_f32(v, other, loc=loc, ip=ip)


def _set_prefix(ker, cls):
    fn = getattr(ker, "kernel", None)
    if fn is not None and hasattr(fn, "set_name_prefix"):
        fn.set_name_prefix(cls.__name__, remove_cutlass_symbol=True, keep_mangled_name=False)


# ---------------------------------------------------------------------------
# Workspace handle
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TpNvlsArSm90:
    """4-slot NVSwitch3 McastGPUBuffer with separate FP32 (Ring A) & BF16 (Ring B) rings."""

    rank: int
    world: int
    max_rows: int
    max_latent: int
    max_hidden: int
    f32_rank_stride: int
    f32_slot_stride: int
    bf16_rank_stride: int
    bf16_slot_stride: int
    mcast_buf: Any
    uc_tensor: torch.Tensor
    mc_tensor: torch.Tensor
    f32_mc_ptr: int
    f32_uc_ptr: int
    bf16_mc_ptr: int
    bf16_uc_ptr: int
    state_f32: torch.Tensor
    state_bf16: torch.Tensor


# ---------------------------------------------------------------------------
# Kernel 1: Ring A — 1-Hop Inline-Self-Clean FP32 AR + RMSNorm (MoE fc2_norm)
# ---------------------------------------------------------------------------
class TpNvlsArRmsnormSm90Kernel:
    """1-hop NVLS FP32 AllReduce + RMSNorm -> BF16 or inline 1x128 FP8 with inline self-clean and SM90 PDL."""

    def __init__(
        self,
        world: int,
        cols: int,
        rank_stride: int,
        slot_stride: int,
        use_pdl: bool,
        write_fp8: bool = False,
    ):
        assert cols % 4 == 0
        if write_fp8:
            assert cols % 128 == 0
        self.world = world
        self.cols = cols
        self.v4_per_row = cols // 4
        self.row_bytes = cols * 4
        self.rank_stride = rank_stride
        self.slot_stride = slot_stride
        self.use_pdl = use_pdl
        self.write_fp8 = write_fp8
        self.threads = min(256, max(32, ((self.v4_per_row + 31) // 32) * 32))
        self.num_warps = self.threads // 32
        self.iters = (self.v4_per_row + self.threads - 1) // self.threads

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        nw_ptr: Int64,
        out_ptr: Int64,
        sa_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        m_pad: Int32,
        rank: Int32,
        eps: Float32,
        stream,
    ):
        self.kernel(
            x_ptr,
            nw_ptr,
            out_ptr,
            sa_ptr,
            mc_ptr,
            uc_ptr,
            state_ptr,
            m_rows,
            m_pad,
            rank,
            eps,
        ).launch(
            grid=(m_rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: Int64,
        nw_ptr: Int64,
        out_ptr: Int64,
        sa_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        m_pad: Int32,
        rank: Int32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        meta = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        # Prefetch immutable RMSNorm weights before griddepcontrol.wait (PDL overlap).
        nw_regs = []
        for it in cutlass.range_constexpr(self.iters):
            v_idx = tid + it * self.threads
            nw0 = Uint32(0)
            nw1 = Uint32(0)
            if v_idx < self.v4_per_row:
                nw0, nw1 = _ld_u32x2_pf(nw_ptr + Int64(v_idx) * Int64(8))
            nw_regs.append((nw0, nw1))

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()

        step = _ld_acquire_gpu_i32(state_ptr)
        slot = step & Int32(_NUM_SLOTS - 1)

        slot_off = Int64(slot) * Int64(self.slot_stride)
        mc_own = (
            mc_ptr
            + slot_off
            + Int64(rank) * Int64(self.rank_stride)
            + Int64(row) * Int64(self.row_bytes)
        )
        uc_slot = uc_ptr + slot_off
        x_row = x_ptr + Int64(row) * Int64(self.row_bytes)
        sent = Uint32(_SENT_F32)

        # Step 1: 1-way multimem.st push of own rank's sanitized FP32x4 vectors.
        own_vals = []
        for it in cutlass.range_constexpr(self.iters):
            v_idx = tid + it * self.threads
            s0 = Uint32(0)
            s1 = Uint32(0)
            s2 = Uint32(0)
            s3 = Uint32(0)
            if v_idx < self.v4_per_row:
                off = Int64(v_idx) * Int64(16)
                u0, u1, u2, u3 = _ld_u32x4(x_row + off)
                s0 = _sanitize_f32(u0)
                s1 = _sanitize_f32(u1)
                s2 = _sanitize_f32(u2)
                s3 = _sanitize_f32(u3)
                _multimem_st_v4_u32(mc_own + off, s0, s1, s2, s3)
            own_vals.append((s0, s1, s2, s3))

        # Step 2: Poll remote peers (pure ld.acquire.sys; tail-clean deferred after output store).
        sum_regs = []
        local_sq = Float32(0.0)
        for it in cutlass.range_constexpr(self.iters):
            v_idx = tid + it * self.threads
            f0 = Float32(0.0)
            f1 = Float32(0.0)
            f2 = Float32(0.0)
            f3 = Float32(0.0)
            if v_idx < self.v4_per_row:
                off = Int64(row) * Int64(self.row_bytes) + Int64(v_idx) * Int64(16)
                for p in cutlass.range_constexpr(self.world):
                    if p == rank:
                        f0 = f0 + _u32_to_f32(own_vals[it][0])
                        f1 = f1 + _u32_to_f32(own_vals[it][1])
                        f2 = f2 + _u32_to_f32(own_vals[it][2])
                        f3 = f3 + _u32_to_f32(own_vals[it][3])
                    else:
                        paddr = uc_slot + Int64(p) * Int64(self.rank_stride) + off
                        p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                        while _clean4_f32(p0, p1, p2, p3) == Int32(0):
                            p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                        f0 = f0 + _u32_to_f32(p0)
                        f1 = f1 + _u32_to_f32(p1)
                        f2 = f2 + _u32_to_f32(p2)
                        f3 = f3 + _u32_to_f32(p3)
                # Match core._norm(tp_reduce(mixed_local), fc2_norm) exact BF16 rounding before RMSNorm.
                f0 = _round_bf16_f32(f0)
                f1 = _round_bf16_f32(f1)
                f2 = _round_bf16_f32(f2)
                f3 = _round_bf16_f32(f3)
                local_sq = local_sq + f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3
            sum_regs.append((f0, f1, f2, f3))

        # Step 3: Single-barrier block RMSNorm reduction (every thread sums 6 warp partials).
        sq = local_sq
        sq = sq + _shfl_down_f32(sq, Int32(16))
        sq = sq + _shfl_down_f32(sq, Int32(8))
        sq = sq + _shfl_down_f32(sq, Int32(4))
        sq = sq + _shfl_down_f32(sq, Int32(2))
        sq = sq + _shfl_down_f32(sq, Int32(1))
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        if lane == 0:
            warp_sq[warp] = sq
        cute.arch.sync_threads()
        tot = Float32(0.0)
        for wi in cutlass.range_constexpr(self.num_warps):
            tot = tot + warp_sq[wi]
        inv = Float32(1.0) / cute.math.sqrt(tot * Float32(1.0 / float(self.cols)) + eps)

        # Step 4: Normalize & store BF16x4 or inline 1x128 FP8 directly from registers.
        if cutlass.const_expr(self.write_fp8):
            aq_row = out_ptr + Int64(row) * Int64(self.cols)
            for it in cutlass.range_constexpr(self.iters):
                v_idx = tid + it * self.threads
                y0 = Float32(0.0)
                y1 = Float32(0.0)
                y2 = Float32(0.0)
                y3 = Float32(0.0)
                am = Float32(0.0)
                if v_idx < self.v4_per_row:
                    f0, f1, f2, f3 = sum_regs[it]
                    nw0, nw1 = nw_regs[it]
                    w0, w1 = _bf16x2_to_f32x2(nw0)
                    w2, w3 = _bf16x2_to_f32x2(nw1)
                    o01 = _f32x2_to_bf16x2((f0 * inv) * w0, (f1 * inv) * w1)
                    o23 = _f32x2_to_bf16x2((f2 * inv) * w2, (f3 * inv) * w3)
                    y0, y1 = _bf16x2_to_f32x2(o01)
                    y2, y3 = _bf16x2_to_f32x2(o23)
                    am = _max_f32(_max_f32(_abs_f32(y0), _abs_f32(y1)), _max_f32(_abs_f32(y2), _abs_f32(y3)))
                # 32-lane warp = 32 * 4 = 128 elements = exact 1x128 FP8 block (unconditional full warp).
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(16)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(8)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(4)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(2)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(1)))
                if v_idx < self.v4_per_row:
                    q_amax = _max_f32(am, Float32(1e-12))
                    q_sc = q_amax * Float32(1.0 / 448.0)
                    q_inv_s = _div_rn_f32(Float32(448.0), q_amax)
                    q4 = _f32x4_to_e4m3x4(y0 * q_inv_s, y1 * q_inv_s, y2 * q_inv_s, y3 * q_inv_s)
                    _st_u32(aq_row + Int64(v_idx) * Int64(4), q4)
                    if lane == 0:
                        q_blk = v_idx >> Int32(5)
                        _st_f32(sa_ptr + (Int64(q_blk) * Int64(m_pad) + Int64(row)) * Int64(4), q_sc)
        else:
            out_row = out_ptr + Int64(row) * Int64(self.cols * 2)
            for it in cutlass.range_constexpr(self.iters):
                v_idx = tid + it * self.threads
                if v_idx < self.v4_per_row:
                    f0, f1, f2, f3 = sum_regs[it]
                    nw0, nw1 = nw_regs[it]
                    w0, w1 = _bf16x2_to_f32x2(nw0)
                    w2, w3 = _bf16x2_to_f32x2(nw1)
                    o01 = _f32x2_to_bf16x2((f0 * inv) * w0, (f1 * inv) * w1)
                    o23 = _f32x2_to_bf16x2((f2 * inv) * w2, (f3 * inv) * w3)
                    _st_u32x2(out_row + Int64(v_idx) * Int64(8), o01, o23)

        if cutlass.const_expr(self.use_pdl):
            if tid == 0:
                _gdc_launch_dependents()

        # Step 5: Tail self-clean of consumed remote peer slots in local L2 + release ring state.
        for it in cutlass.range_constexpr(self.iters):
            v_idx = tid + it * self.threads
            if v_idx < self.v4_per_row:
                off = Int64(row) * Int64(self.row_bytes) + Int64(v_idx) * Int64(16)
                for p in cutlass.range_constexpr(self.world):
                    if p != rank:
                        paddr = uc_slot + Int64(p) * Int64(self.rank_stride) + off
                        _st_relaxed_gpu_v4_u32(paddr, sent, sent, sent, sent)
        cute.arch.sync_threads()
        if tid == 0:
            if m_rows == Int32(1):
                _st_release_gpu_i32(state_ptr, step + Int32(1))
            else:
                old = _atom_add_acq_rel_i32(state_ptr + Int64(4), Int32(1))
                if old == m_rows - Int32(1):
                    _st_relaxed_gpu_i32(state_ptr + Int64(4), Int32(0))
                    _st_release_gpu_i32(state_ptr, step + Int32(1))


@functools.cache
def _compile_nvls_ar_rmsnorm(
    world: int,
    cols: int,
    rank_stride: int,
    slot_stride: int,
    use_pdl: bool,
    write_fp8: bool = False,
):
    from cuda.bindings import driver as _drv

    ker = TpNvlsArRmsnormSm90Kernel(world, cols, rank_stride, slot_stride, use_pdl, write_fp8)
    _set_prefix(ker, TpNvlsArRmsnormSm90Kernel)
    return cute.compile(
        ker,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(0.0),
        _drv.CUstream(0),
    )


# ---------------------------------------------------------------------------
# Kernel 2: Ring B — 1-Hop Inline-Self-Clean Cluster-DSMEM BF16 AR + WideResidual
# ---------------------------------------------------------------------------
class TpNvlsArWideResidualSm90Kernel:
    """1-hop NVLS BF16 AR (+ optional replicated add) + S=3 WideResidual + 1/2 RMSNorm (+ inline 1x128 FP8).

    Uses SM90 Thread Block Clusters (``split = 8/4/2/1`` CTAs per row) with DSMEM reduction,
    overlaps all 3 FP32 stream HBM loads with NVSwitch3 multicast flight, prefetches norm
    weights before ``griddepcontrol.wait`` (PDL), and keeps ``split = 8`` 100% register-resident.
    """

    def __init__(
        self,
        world: int,
        cols: int,
        rank_stride: int,
        slot_stride: int,
        split: int,
        num_reads: int,
        has_add_rep: bool,
        store_streams: bool,
        use_pdl: bool,
        write_bf0: bool = True,
        write_fp0: bool = False,
        write_bf1: bool = True,
        write_fp1: bool = False,
    ):
        assert cols % 8 == 0
        assert split in (1, 2, 4, 8)
        assert num_reads in (1, 2)
        self.world = world
        self.cols = cols
        self.v4_per_row = cols // 8
        self.row_bytes = cols * 2
        self.rank_stride = rank_stride
        self.slot_stride = slot_stride
        self.split = split
        self.num_reads = num_reads
        self.has_add_rep = has_add_rep
        self.store_streams = store_streams
        self.use_pdl = use_pdl
        self.write_bf0 = write_bf0
        self.write_fp0 = write_fp0
        self.write_bf1 = write_bf1 and (num_reads == 2)
        self.write_fp1 = write_fp1 and (num_reads == 2)
        self.chunk_v4 = (self.v4_per_row + split - 1) // split
        if self.write_fp0 or self.write_fp1:
            assert cols % 128 == 0 and self.chunk_v4 % 16 == 0
        self.threads = 256 if split == 1 else 128
        self.num_warps = self.threads // 32
        self.iters = (self.chunk_v4 + self.threads - 1) // self.threads
        self.prefetch_w = self.iters <= 2
        self.stage_smem = self.iters > 1

    @cute.jit
    def __call__(
        self,
        u_ptr: Int64,
        add_ptr: Int64,
        streams_ptr: Int64,
        out_streams_ptr: Int64,
        wf_ptr: Int64,
        rf_ptr: Int64,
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
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        m_pad: Int32,
        rank: Int32,
        eps: Float32,
        stream,
    ):
        self.kernel(
            u_ptr,
            add_ptr,
            streams_ptr,
            out_streams_ptr,
            wf_ptr,
            rf_ptr,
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
            mc_ptr,
            uc_ptr,
            state_ptr,
            m_rows,
            m_pad,
            rank,
            eps,
        ).launch(
            grid=(m_rows * self.split, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.split, 1, 1) if cutlass.const_expr(self.split > 1) else None,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        u_ptr: Int64,
        add_ptr: Int64,
        streams_ptr: Int64,
        out_streams_ptr: Int64,
        wf_ptr: Int64,
        rf_ptr: Int64,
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
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        m_pad: Int32,
        rank: Int32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        row = cta // self.split
        crank = cta % self.split
        v_base = crank * self.chunk_v4

        if cutlass.const_expr(self.split > 1):
            cute.arch.cluster_arrive_relaxed()

        smem = cutlass.utils.SmemAllocator()
        warp_sq0 = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        warp_sq1 = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        gather0 = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        gather1 = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        cta_part = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        inv_s = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        meta = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        smem_u4 = self.chunk_v4 * 4 if cutlass.const_expr(self.stage_smem) else 4
        mix0_s = smem.allocate_tensor(Int32, cute.make_layout((smem_u4,)), byte_alignment=16)
        mix1_s = smem.allocate_tensor(
            Int32,
            cute.make_layout((smem_u4 if cutlass.const_expr(self.num_reads == 2) else 4,)),
            byte_alignment=16,
        )

        # Step 0 (BEFORE griddepcontrol.wait): prefetch immutable scalars & RMSNorm weights.
        wr0 = _ld_f32_pf(wf_ptr + Int64(0))
        wr1 = _ld_f32_pf(wf_ptr + Int64(4))
        wr2 = _ld_f32_pf(wf_ptr + Int64(8))
        rt0 = _ld_f32_pf(rf_ptr + Int64(0))
        rt1 = _ld_f32_pf(rf_ptr + Int64(4))
        rt2 = _ld_f32_pf(rf_ptr + Int64(8))
        f00 = _ld_f32_pf(r0f_ptr + Int64(0))
        f01 = _ld_f32_pf(r0f_ptr + Int64(4))
        f02 = _ld_f32_pf(r0f_ptr + Int64(8))
        f10 = Float32(0.0)
        f11 = Float32(0.0)
        f12 = Float32(0.0)
        if cutlass.const_expr(self.num_reads == 2):
            f10 = _ld_f32_pf(r1f_ptr + Int64(0))
            f11 = _ld_f32_pf(r1f_ptr + Int64(4))
            f12 = _ld_f32_pf(r1f_ptr + Int64(8))

        w0_regs = []
        w1_regs = []
        if cutlass.const_expr(self.prefetch_w):
            for it in cutlass.range_constexpr(self.iters):
                lv = tid + it * self.threads
                gv = v_base + lv
                pw0 = Uint32(0)
                pw1 = Uint32(0)
                pw2 = Uint32(0)
                pw3 = Uint32(0)
                pw4 = Uint32(0)
                pw5 = Uint32(0)
                pw6 = Uint32(0)
                pw7 = Uint32(0)
                if lv < self.chunk_v4 and gv < self.v4_per_row:
                    off = Int64(gv) * Int64(16)
                    pw0, pw1, pw2, pw3 = _ld_u32x4_pf(w0_ptr + off)
                    if cutlass.const_expr(self.num_reads == 2):
                        pw4, pw5, pw6, pw7 = _ld_u32x4_pf(w1_ptr + off)
                w0_regs.append((pw0, pw1, pw2, pw3))
                w1_regs.append((pw4, pw5, pw6, pw7))

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()

        step = _ld_acquire_gpu_i32(state_ptr)
        slot = step & Int32(_NUM_SLOTS - 1)

        slot_off = Int64(slot) * Int64(self.slot_stride)
        mc_own = (
            mc_ptr
            + slot_off
            + Int64(rank) * Int64(self.rank_stride)
            + Int64(row) * Int64(self.row_bytes)
        )
        uc_slot = uc_ptr + slot_off
        u_row = u_ptr + Int64(row) * Int64(self.row_bytes)
        add_row = add_ptr + Int64(row) * Int64(self.row_bytes)
        s_row_bytes = Int64(self.cols * 4)
        s_base = streams_ptr + Int64(row) * Int64(3) * s_row_bytes
        os_base = out_streams_ptr + Int64(row) * Int64(3) * s_row_bytes
        sent = Uint32(_SENT_BF16X2)

        # Step 1: 1-way multimem.st push of ALL local chunks first so NVSwitch3 starts flying immediately.
        own_u = []
        for it in cutlass.range_constexpr(self.iters):
            lv = tid + it * self.threads
            gv = v_base + lv
            su0 = Uint32(0)
            su1 = Uint32(0)
            su2 = Uint32(0)
            su3 = Uint32(0)
            if lv < self.chunk_v4 and gv < self.v4_per_row:
                off = Int64(gv) * Int64(16)
                r0, r1, r2, r3 = _ld_u32x4(u_row + off)
                su0 = _sanitize_bf16x2(r0)
                su1 = _sanitize_bf16x2(r1)
                su2 = _sanitize_bf16x2(r2)
                su3 = _sanitize_bf16x2(r3)
                _multimem_st_v4_u32(mc_own + off, su0, su1, su2, su3)
            own_u.append((su0, su1, su2, su3))

        # Step 2 + 3: Load 3 FP32 streams (+ addend) BEFORE polling (overlapped with NVSwitch3 flight),
        # then poll remote peers + inline self-clean + rank-order sum + update streams + blend.
        local_sq0 = Float32(0.0)
        local_sq1 = Float32(0.0)
        rm0_0 = Uint32(0)
        rm0_1 = Uint32(0)
        rm0_2 = Uint32(0)
        rm0_3 = Uint32(0)
        rm1_0 = Uint32(0)
        rm1_1 = Uint32(0)
        rm1_2 = Uint32(0)
        rm1_3 = Uint32(0)

        for it in cutlass.range_constexpr(self.iters):
            lv = tid + it * self.threads
            gv = v_base + lv
            if lv < self.chunk_v4 and gv < self.v4_per_row:
                off16 = Int64(gv) * Int64(16)
                f_off0 = Int64(gv) * Int64(32)
                f_off1 = f_off0 + Int64(16)

                # Overlapped HBM/L2 loads of all 3 FP32 streams (+ optional replicated addend).
                s0a, s0b, s0c, s0d = _ld_f32x4(s_base + f_off0)
                s0e, s0f, s0g, s0h = _ld_f32x4(s_base + f_off1)
                s1a, s1b, s1c, s1d = _ld_f32x4(s_base + s_row_bytes + f_off0)
                s1e, s1f, s1g, s1h = _ld_f32x4(s_base + s_row_bytes + f_off1)
                s2a, s2b, s2c, s2d = _ld_f32x4(s_base + Int64(2) * s_row_bytes + f_off0)
                s2e, s2f, s2g, s2h = _ld_f32x4(s_base + Int64(2) * s_row_bytes + f_off1)

                ad0 = Uint32(0)
                ad1 = Uint32(0)
                ad2 = Uint32(0)
                ad3 = Uint32(0)
                if cutlass.const_expr(self.has_add_rep):
                    ad0, ad1, ad2, ad3 = _ld_u32x4(add_row + off16)

                # Poll remote peers (pure ld.acquire.sys) + rank-order FP32 accumulate.
                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                acc2 = Float32(0.0)
                acc3 = Float32(0.0)
                acc4 = Float32(0.0)
                acc5 = Float32(0.0)
                acc6 = Float32(0.0)
                acc7 = Float32(0.0)
                peer_off = Int64(row) * Int64(self.row_bytes) + off16
                for p in cutlass.range_constexpr(self.world):
                    q0 = Uint32(0)
                    q1 = Uint32(0)
                    q2 = Uint32(0)
                    q3 = Uint32(0)
                    if p == rank:
                        q0, q1, q2, q3 = own_u[it]
                    else:
                        paddr = uc_slot + Int64(p) * Int64(self.rank_stride) + peer_off
                        q0, q1, q2, q3 = _ld_acquire_sys_v4_u32(paddr)
                        while _clean4_bf16(q0, q1, q2, q3) == Int32(0):
                            q0, q1, q2, q3 = _ld_acquire_sys_v4_u32(paddr)
                    t0, t1 = _bf16x2_to_f32x2(q0)
                    t2, t3 = _bf16x2_to_f32x2(q1)
                    t4, t5 = _bf16x2_to_f32x2(q2)
                    t6, t7 = _bf16x2_to_f32x2(q3)
                    acc0 = acc0 + t0
                    acc1 = acc1 + t1
                    acc2 = acc2 + t2
                    acc3 = acc3 + t3
                    acc4 = acc4 + t4
                    acc5 = acc5 + t5
                    acc6 = acc6 + t6
                    acc7 = acc7 + t7

                u0 = _round_bf16_f32(acc0)
                u1 = _round_bf16_f32(acc1)
                u2 = _round_bf16_f32(acc2)
                u3 = _round_bf16_f32(acc3)
                u4 = _round_bf16_f32(acc4)
                u5 = _round_bf16_f32(acc5)
                u6 = _round_bf16_f32(acc6)
                u7 = _round_bf16_f32(acc7)

                if cutlass.const_expr(self.has_add_rep):
                    af0, af1 = _bf16x2_to_f32x2(ad0)
                    af2, af3 = _bf16x2_to_f32x2(ad1)
                    af4, af5 = _bf16x2_to_f32x2(ad2)
                    af6, af7 = _bf16x2_to_f32x2(ad3)
                    u0 = _round_bf16_f32(u0 + af0)
                    u1 = _round_bf16_f32(u1 + af1)
                    u2 = _round_bf16_f32(u2 + af2)
                    u3 = _round_bf16_f32(u3 + af3)
                    u4 = _round_bf16_f32(u4 + af4)
                    u5 = _round_bf16_f32(u5 + af5)
                    u6 = _round_bf16_f32(u6 + af6)
                    u7 = _round_bf16_f32(u7 + af7)

                # Update 3 FP32 streams.
                s0a = s0a * rt0 + u0 * wr0
                s0b = s0b * rt0 + u1 * wr0
                s0c = s0c * rt0 + u2 * wr0
                s0d = s0d * rt0 + u3 * wr0
                s0e = s0e * rt0 + u4 * wr0
                s0f = s0f * rt0 + u5 * wr0
                s0g = s0g * rt0 + u6 * wr0
                s0h = s0h * rt0 + u7 * wr0

                s1a = s1a * rt1 + u0 * wr1
                s1b = s1b * rt1 + u1 * wr1
                s1c = s1c * rt1 + u2 * wr1
                s1d = s1d * rt1 + u3 * wr1
                s1e = s1e * rt1 + u4 * wr1
                s1f = s1f * rt1 + u5 * wr1
                s1g = s1g * rt1 + u6 * wr1
                s1h = s1h * rt1 + u7 * wr1

                s2a = s2a * rt2 + u0 * wr2
                s2b = s2b * rt2 + u1 * wr2
                s2c = s2c * rt2 + u2 * wr2
                s2d = s2d * rt2 + u3 * wr2
                s2e = s2e * rt2 + u4 * wr2
                s2f = s2f * rt2 + u5 * wr2
                s2g = s2g * rt2 + u6 * wr2
                s2h = s2h * rt2 + u7 * wr2

                if cutlass.const_expr(self.store_streams):
                    _st_f32x4(os_base + f_off0, s0a, s0b, s0c, s0d)
                    _st_f32x4(os_base + f_off1, s0e, s0f, s0g, s0h)
                    _st_f32x4(os_base + s_row_bytes + f_off0, s1a, s1b, s1c, s1d)
                    _st_f32x4(os_base + s_row_bytes + f_off1, s1e, s1f, s1g, s1h)
                    _st_f32x4(os_base + Int64(2) * s_row_bytes + f_off0, s2a, s2b, s2c, s2d)
                    _st_f32x4(os_base + Int64(2) * s_row_bytes + f_off1, s2e, s2f, s2g, s2h)

                # Blend Read 0 (round to BF16 before RMSNorm to match reference bit-for-bit).
                m0a = _round_bf16_f32(s0a * f00 + s1a * f01 + s2a * f02)
                m0b = _round_bf16_f32(s0b * f00 + s1b * f01 + s2b * f02)
                m0c = _round_bf16_f32(s0c * f00 + s1c * f01 + s2c * f02)
                m0d = _round_bf16_f32(s0d * f00 + s1d * f01 + s2d * f02)
                m0e = _round_bf16_f32(s0e * f00 + s1e * f01 + s2e * f02)
                m0f = _round_bf16_f32(s0f * f00 + s1f * f01 + s2f * f02)
                m0g = _round_bf16_f32(s0g * f00 + s1g * f01 + s2g * f02)
                m0h = _round_bf16_f32(s0h * f00 + s1h * f01 + s2h * f02)
                local_sq0 = (
                    local_sq0
                    + m0a * m0a + m0b * m0b + m0c * m0c + m0d * m0d
                    + m0e * m0e + m0f * m0f + m0g * m0g + m0h * m0h
                )
                pm0 = _f32x2_to_bf16x2(m0a, m0b)
                pm1 = _f32x2_to_bf16x2(m0c, m0d)
                pm2 = _f32x2_to_bf16x2(m0e, m0f)
                pm3 = _f32x2_to_bf16x2(m0g, m0h)
                if cutlass.const_expr(self.stage_smem):
                    b_idx = lv * Int32(4)
                    mix0_s[b_idx + 0] = _u32_as_i32(pm0)
                    mix0_s[b_idx + 1] = _u32_as_i32(pm1)
                    mix0_s[b_idx + 2] = _u32_as_i32(pm2)
                    mix0_s[b_idx + 3] = _u32_as_i32(pm3)
                else:
                    rm0_0 = pm0
                    rm0_1 = pm1
                    rm0_2 = pm2
                    rm0_3 = pm3

                if cutlass.const_expr(self.num_reads == 2):
                    m1a = _round_bf16_f32(s0a * f10 + s1a * f11 + s2a * f12)
                    m1b = _round_bf16_f32(s0b * f10 + s1b * f11 + s2b * f12)
                    m1c = _round_bf16_f32(s0c * f10 + s1c * f11 + s2c * f12)
                    m1d = _round_bf16_f32(s0d * f10 + s1d * f11 + s2d * f12)
                    m1e = _round_bf16_f32(s0e * f10 + s1e * f11 + s2e * f12)
                    m1f = _round_bf16_f32(s0f * f10 + s1f * f11 + s2f * f12)
                    m1g = _round_bf16_f32(s0g * f10 + s1g * f11 + s2g * f12)
                    m1h = _round_bf16_f32(s0h * f10 + s1h * f11 + s2h * f12)
                    local_sq1 = (
                        local_sq1
                        + m1a * m1a + m1b * m1b + m1c * m1c + m1d * m1d
                        + m1e * m1e + m1f * m1f + m1g * m1g + m1h * m1h
                    )
                    qm0 = _f32x2_to_bf16x2(m1a, m1b)
                    qm1 = _f32x2_to_bf16x2(m1c, m1d)
                    qm2 = _f32x2_to_bf16x2(m1e, m1f)
                    qm3 = _f32x2_to_bf16x2(m1g, m1h)
                    if cutlass.const_expr(self.stage_smem):
                        b_idx = lv * Int32(4)
                        mix1_s[b_idx + 0] = _u32_as_i32(qm0)
                        mix1_s[b_idx + 1] = _u32_as_i32(qm1)
                        mix1_s[b_idx + 2] = _u32_as_i32(qm2)
                        mix1_s[b_idx + 3] = _u32_as_i32(qm3)
                    else:
                        rm1_0 = qm0
                        rm1_1 = qm1
                        rm1_2 = qm2
                        rm1_3 = qm3

        # Step 4: Warp + CTA + SM90 Cluster DSMEM reduction (1 barrier for 1 or 2 reads).
        sq0 = local_sq0
        sq0 = sq0 + _shfl_down_f32(sq0, Int32(16))
        sq0 = sq0 + _shfl_down_f32(sq0, Int32(8))
        sq0 = sq0 + _shfl_down_f32(sq0, Int32(4))
        sq0 = sq0 + _shfl_down_f32(sq0, Int32(2))
        sq0 = sq0 + _shfl_down_f32(sq0, Int32(1))
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        if lane == 0:
            warp_sq0[warp] = sq0
        if cutlass.const_expr(self.num_reads == 2):
            sq1 = local_sq1
            sq1 = sq1 + _shfl_down_f32(sq1, Int32(16))
            sq1 = sq1 + _shfl_down_f32(sq1, Int32(8))
            sq1 = sq1 + _shfl_down_f32(sq1, Int32(4))
            sq1 = sq1 + _shfl_down_f32(sq1, Int32(2))
            sq1 = sq1 + _shfl_down_f32(sq1, Int32(1))
            if lane == 0:
                warp_sq1[warp] = sq1
        cute.arch.sync_threads()

        if tid == 0:
            t0 = Float32(0.0)
            for wi in cutlass.range_constexpr(self.num_warps):
                t0 = t0 + warp_sq0[wi]
            cta_part[0] = t0
            if cutlass.const_expr(self.num_reads == 2):
                t1 = Float32(0.0)
                for wi in cutlass.range_constexpr(self.num_warps):
                    t1 = t1 + warp_sq1[wi]
                cta_part[1] = t1
        cute.arch.sync_threads()

        if cutlass.const_expr(self.split > 1):
            # Complete initial cluster arrival so every peer CTA's SMEM is guaranteed live.
            cute.arch.cluster_wait()
            if tid < self.split:
                p0_val = cta_part[0]
                _store_cluster_f32(_cluster_address(gather0.iterator + crank, tid), p0_val)
                if cutlass.const_expr(self.num_reads == 2):
                    p1_val = cta_part[1]
                    _store_cluster_f32(_cluster_address(gather1.iterator + crank, tid), p1_val)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if tid == 0:
                tot0 = Float32(0.0)
                for ci in cutlass.range_constexpr(self.split):
                    tot0 = tot0 + gather0[ci]
                inv_s[0] = Float32(1.0) / cute.math.sqrt(tot0 * Float32(1.0 / float(self.cols)) + eps)
                if cutlass.const_expr(self.num_reads == 2):
                    tot1 = Float32(0.0)
                    for ci in cutlass.range_constexpr(self.split):
                        tot1 = tot1 + gather1[ci]
                    inv_s[1] = Float32(1.0) / cute.math.sqrt(tot1 * Float32(1.0 / float(self.cols)) + eps)
        else:
            if tid == 0:
                inv_s[0] = Float32(1.0) / cute.math.sqrt(cta_part[0] * Float32(1.0 / float(self.cols)) + eps)
                if cutlass.const_expr(self.num_reads == 2):
                    inv_s[1] = Float32(1.0) / cute.math.sqrt(cta_part[1] * Float32(1.0 / float(self.cols)) + eps)

        cute.arch.sync_threads()

        # Step 5: Normalize & store BF16x8 and/or inline 1x128 FP8 output(s).
        inv0 = inv_s[0]
        inv1 = inv_s[1] if cutlass.const_expr(self.num_reads == 2) else Float32(0.0)
        o0_row = out0_ptr + Int64(row) * Int64(self.row_bytes)
        o1_row = out1_ptr + Int64(row) * Int64(self.row_bytes)
        aq0_row = aq0_ptr + Int64(row) * Int64(self.cols)
        aq1_row = aq1_ptr + Int64(row) * Int64(self.cols)
        half_lane = tid & Int32(15)

        for it in cutlass.range_constexpr(self.iters):
            lv = tid + it * self.threads
            gv = v_base + lv
            active = (lv < self.chunk_v4) and (gv < self.v4_per_row)
            off16 = Int64(gv) * Int64(16)
            z0 = Float32(0.0)
            z1 = Float32(0.0)
            z2 = Float32(0.0)
            z3 = Float32(0.0)
            z4 = Float32(0.0)
            z5 = Float32(0.0)
            z6 = Float32(0.0)
            z7 = Float32(0.0)
            am0 = Float32(0.0)
            if active:
                if cutlass.const_expr(self.stage_smem):
                    b_idx = lv * Int32(4)
                    pm0 = _i32_as_u32(mix0_s[b_idx + 0])
                    pm1 = _i32_as_u32(mix0_s[b_idx + 1])
                    pm2 = _i32_as_u32(mix0_s[b_idx + 2])
                    pm3 = _i32_as_u32(mix0_s[b_idx + 3])
                else:
                    pm0 = rm0_0
                    pm1 = rm0_1
                    pm2 = rm0_2
                    pm3 = rm0_3
                if cutlass.const_expr(self.prefetch_w):
                    nw0, nw1, nw2, nw3 = w0_regs[it]
                else:
                    nw0, nw1, nw2, nw3 = _ld_u32x4(w0_ptr + off16)
                x0, x1 = _bf16x2_to_f32x2(pm0)
                x2, x3 = _bf16x2_to_f32x2(pm1)
                x4, x5 = _bf16x2_to_f32x2(pm2)
                x6, x7 = _bf16x2_to_f32x2(pm3)
                g0, g1 = _bf16x2_to_f32x2(nw0)
                g2, g3 = _bf16x2_to_f32x2(nw1)
                g4, g5 = _bf16x2_to_f32x2(nw2)
                g6, g7 = _bf16x2_to_f32x2(nw3)
                b0 = _f32x2_to_bf16x2((x0 * inv0) * g0, (x1 * inv0) * g1)
                b1 = _f32x2_to_bf16x2((x2 * inv0) * g2, (x3 * inv0) * g3)
                b2 = _f32x2_to_bf16x2((x4 * inv0) * g4, (x5 * inv0) * g5)
                b3 = _f32x2_to_bf16x2((x6 * inv0) * g6, (x7 * inv0) * g7)
                if cutlass.const_expr(self.write_bf0):
                    _st_u32x4(o0_row + off16, b0, b1, b2, b3)
                if cutlass.const_expr(self.write_fp0):
                    z0, z1 = _bf16x2_to_f32x2(b0)
                    z2, z3 = _bf16x2_to_f32x2(b1)
                    z4, z5 = _bf16x2_to_f32x2(b2)
                    z6, z7 = _bf16x2_to_f32x2(b3)
                    am0 = _max_f32(
                        _max_f32(_max_f32(_abs_f32(z0), _abs_f32(z1)), _max_f32(_abs_f32(z2), _abs_f32(z3))),
                        _max_f32(_max_f32(_abs_f32(z4), _abs_f32(z5)), _max_f32(_abs_f32(z6), _abs_f32(z7))),
                    )
            if cutlass.const_expr(self.write_fp0):
                # Unconditional full-warp half-warp butterfly (delta=8,4,2,1 never crosses 16-lane boundary).
                am0 = _max_f32(am0, _shfl_bfly_f32(am0, Int32(8)))
                am0 = _max_f32(am0, _shfl_bfly_f32(am0, Int32(4)))
                am0 = _max_f32(am0, _shfl_bfly_f32(am0, Int32(2)))
                am0 = _max_f32(am0, _shfl_bfly_f32(am0, Int32(1)))
                if active:
                    amax0 = _max_f32(am0, Float32(1e-12))
                    sc0 = amax0 * Float32(1.0 / 448.0)
                    inv_s0 = _div_rn_f32(Float32(448.0), amax0)
                    q01 = _f32x4_to_e4m3x4(z0 * inv_s0, z1 * inv_s0, z2 * inv_s0, z3 * inv_s0)
                    q23 = _f32x4_to_e4m3x4(z4 * inv_s0, z5 * inv_s0, z6 * inv_s0, z7 * inv_s0)
                    _st_u32x2(aq0_row + Int64(gv) * Int64(8), q01, q23)
                    if half_lane == 0:
                        blk0 = gv >> Int32(4)
                        _st_f32(sa0_ptr + (Int64(blk0) * Int64(m_pad) + Int64(row)) * Int64(4), sc0)

            if cutlass.const_expr(self.num_reads == 2):
                w0_z = Float32(0.0)
                w1_z = Float32(0.0)
                w2_z = Float32(0.0)
                w3_z = Float32(0.0)
                w4_z = Float32(0.0)
                w5_z = Float32(0.0)
                w6_z = Float32(0.0)
                w7_z = Float32(0.0)
                am1 = Float32(0.0)
                if active:
                    if cutlass.const_expr(self.stage_smem):
                        b_idx = lv * Int32(4)
                        qm0 = _i32_as_u32(mix1_s[b_idx + 0])
                        qm1 = _i32_as_u32(mix1_s[b_idx + 1])
                        qm2 = _i32_as_u32(mix1_s[b_idx + 2])
                        qm3 = _i32_as_u32(mix1_s[b_idx + 3])
                    else:
                        qm0 = rm1_0
                        qm1 = rm1_1
                        qm2 = rm1_2
                        qm3 = rm1_3
                    if cutlass.const_expr(self.prefetch_w):
                        mw0, mw1, mw2, mw3 = w1_regs[it]
                    else:
                        mw0, mw1, mw2, mw3 = _ld_u32x4(w1_ptr + off16)
                    y0, y1 = _bf16x2_to_f32x2(qm0)
                    y2, y3 = _bf16x2_to_f32x2(qm1)
                    y4, y5 = _bf16x2_to_f32x2(qm2)
                    y6, y7 = _bf16x2_to_f32x2(qm3)
                    h0, h1 = _bf16x2_to_f32x2(mw0)
                    h2, h3 = _bf16x2_to_f32x2(mw1)
                    h4, h5 = _bf16x2_to_f32x2(mw2)
                    h6, h7 = _bf16x2_to_f32x2(mw3)
                    c0 = _f32x2_to_bf16x2((y0 * inv1) * h0, (y1 * inv1) * h1)
                    c1 = _f32x2_to_bf16x2((y2 * inv1) * h2, (y3 * inv1) * h3)
                    c2 = _f32x2_to_bf16x2((y4 * inv1) * h4, (y5 * inv1) * h5)
                    c3 = _f32x2_to_bf16x2((y6 * inv1) * h6, (y7 * inv1) * h7)
                    if cutlass.const_expr(self.write_bf1):
                        _st_u32x4(o1_row + off16, c0, c1, c2, c3)
                    if cutlass.const_expr(self.write_fp1):
                        w0_z, w1_z = _bf16x2_to_f32x2(c0)
                        w2_z, w3_z = _bf16x2_to_f32x2(c1)
                        w4_z, w5_z = _bf16x2_to_f32x2(c2)
                        w6_z, w7_z = _bf16x2_to_f32x2(c3)
                        am1 = _max_f32(
                            _max_f32(_max_f32(_abs_f32(w0_z), _abs_f32(w1_z)), _max_f32(_abs_f32(w2_z), _abs_f32(w3_z))),
                            _max_f32(_max_f32(_abs_f32(w4_z), _abs_f32(w5_z)), _max_f32(_abs_f32(w6_z), _abs_f32(w7_z))),
                        )
                if cutlass.const_expr(self.write_fp1):
                    am1 = _max_f32(am1, _shfl_bfly_f32(am1, Int32(8)))
                    am1 = _max_f32(am1, _shfl_bfly_f32(am1, Int32(4)))
                    am1 = _max_f32(am1, _shfl_bfly_f32(am1, Int32(2)))
                    am1 = _max_f32(am1, _shfl_bfly_f32(am1, Int32(1)))
                    if active:
                        amax1 = _max_f32(am1, Float32(1e-12))
                        sc1 = amax1 * Float32(1.0 / 448.0)
                        inv_s1 = _div_rn_f32(Float32(448.0), amax1)
                        r01 = _f32x4_to_e4m3x4(w0_z * inv_s1, w1_z * inv_s1, w2_z * inv_s1, w3_z * inv_s1)
                        r23 = _f32x4_to_e4m3x4(w4_z * inv_s1, w5_z * inv_s1, w6_z * inv_s1, w7_z * inv_s1)
                        _st_u32x2(aq1_row + Int64(gv) * Int64(8), r01, r23)
                        if half_lane == 0:
                            blk1 = gv >> Int32(4)
                            _st_f32(sa1_ptr + (Int64(blk1) * Int64(m_pad) + Int64(row)) * Int64(4), sc1)

        if cutlass.const_expr(self.use_pdl):
            if tid == 0:
                _gdc_launch_dependents()

        # Step 6: Tail self-clean remote peer slots in local L2 + release ring state.
        for it in cutlass.range_constexpr(self.iters):
            lv = tid + it * self.threads
            gv = v_base + lv
            if lv < self.chunk_v4 and gv < self.v4_per_row:
                peer_off = Int64(row) * Int64(self.row_bytes) + Int64(gv) * Int64(16)
                for p in cutlass.range_constexpr(self.world):
                    if p != rank:
                        paddr = uc_slot + Int64(p) * Int64(self.rank_stride) + peer_off
                        _st_relaxed_gpu_v4_u32(paddr, sent, sent, sent, sent)
        cute.arch.sync_threads()
        if tid == 0:
            old = _atom_add_acq_rel_i32(state_ptr + Int64(4), Int32(1))
            if old == m_rows * Int32(self.split) - Int32(1):
                _st_relaxed_gpu_i32(state_ptr + Int64(4), Int32(0))
                _st_release_gpu_i32(state_ptr, step + Int32(1))


@functools.cache
def _compile_nvls_ar_wr(
    world: int,
    cols: int,
    rank_stride: int,
    slot_stride: int,
    split: int,
    num_reads: int,
    has_add_rep: bool,
    store_streams: bool,
    use_pdl: bool,
    write_bf0: bool = True,
    write_fp0: bool = False,
    write_bf1: bool = True,
    write_fp1: bool = False,
):
    from cuda.bindings import driver as _drv

    ker = TpNvlsArWideResidualSm90Kernel(
        world,
        cols,
        rank_stride,
        slot_stride,
        split,
        num_reads,
        has_add_rep,
        store_streams,
        use_pdl,
        write_bf0=write_bf0,
        write_fp0=write_fp0,
        write_bf1=write_bf1,
        write_fp1=write_fp1,
    )
    _set_prefix(ker, TpNvlsArWideResidualSm90Kernel)
    return cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Float32(0.0), _drv.CUstream(0),
    )


# ---------------------------------------------------------------------------
# Kernel 3: Ring B — 1-Hop Inline-Self-Clean Cluster-DSMEM BF16 AR + Add + RMSNorm
# ---------------------------------------------------------------------------
class TpNvlsArAddRmsnormSm90Kernel:
    """1-hop NVLS BF16 AR (+ optional replicated add) + residual add + RMSNorm (MTP DraftLayer)."""

    def __init__(
        self,
        world: int,
        cols: int,
        rank_stride: int,
        slot_stride: int,
        split: int,
        has_add_rep: bool,
        store_x: bool,
        use_pdl: bool,
    ):
        assert cols % 8 == 0
        assert split in (1, 2, 4, 8)
        self.world = world
        self.cols = cols
        self.v4_per_row = cols // 8
        self.row_bytes = cols * 2
        self.rank_stride = rank_stride
        self.slot_stride = slot_stride
        self.split = split
        self.has_add_rep = has_add_rep
        self.store_x = store_x
        self.use_pdl = use_pdl
        self.chunk_v4 = (self.v4_per_row + split - 1) // split
        self.threads = 256 if split == 1 else 128
        self.num_warps = self.threads // 32
        self.iters = (self.chunk_v4 + self.threads - 1) // self.threads
        self.prefetch_w = self.iters <= 2
        self.stage_smem = self.iters > 1

    @cute.jit
    def __call__(
        self,
        u_ptr: Int64,
        add_ptr: Int64,
        x_res_ptr: Int64,
        nw_ptr: Int64,
        out_x_ptr: Int64,
        out_norm_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        rank: Int32,
        eps: Float32,
        stream,
    ):
        self.kernel(
            u_ptr,
            add_ptr,
            x_res_ptr,
            nw_ptr,
            out_x_ptr,
            out_norm_ptr,
            mc_ptr,
            uc_ptr,
            state_ptr,
            m_rows,
            rank,
            eps,
        ).launch(
            grid=(m_rows * self.split, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.split, 1, 1) if cutlass.const_expr(self.split > 1) else None,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        u_ptr: Int64,
        add_ptr: Int64,
        x_res_ptr: Int64,
        nw_ptr: Int64,
        out_x_ptr: Int64,
        out_norm_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        rank: Int32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        row = cta // self.split
        crank = cta % self.split
        v_base = crank * self.chunk_v4

        if cutlass.const_expr(self.split > 1):
            cute.arch.cluster_arrive_relaxed()

        smem = cutlass.utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        gather = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        cta_part = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        inv_s = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        meta = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        smem_u4 = self.chunk_v4 * 4 if cutlass.const_expr(self.stage_smem) else 4
        x_s = smem.allocate_tensor(Int32, cute.make_layout((smem_u4,)), byte_alignment=16)

        w_regs = []
        if cutlass.const_expr(self.prefetch_w):
            for it in cutlass.range_constexpr(self.iters):
                lv = tid + it * self.threads
                gv = v_base + lv
                pw0 = Uint32(0)
                pw1 = Uint32(0)
                pw2 = Uint32(0)
                pw3 = Uint32(0)
                if lv < self.chunk_v4 and gv < self.v4_per_row:
                    pw0, pw1, pw2, pw3 = _ld_u32x4_pf(nw_ptr + Int64(gv) * Int64(16))
                w_regs.append((pw0, pw1, pw2, pw3))

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()

        step = _ld_acquire_gpu_i32(state_ptr)
        slot = step & Int32(_NUM_SLOTS - 1)

        slot_off = Int64(slot) * Int64(self.slot_stride)
        mc_own = (
            mc_ptr
            + slot_off
            + Int64(rank) * Int64(self.rank_stride)
            + Int64(row) * Int64(self.row_bytes)
        )
        uc_slot = uc_ptr + slot_off
        u_row = u_ptr + Int64(row) * Int64(self.row_bytes)
        add_row = add_ptr + Int64(row) * Int64(self.row_bytes)
        xr_row = x_res_ptr + Int64(row) * Int64(self.row_bytes)
        ox_row = out_x_ptr + Int64(row) * Int64(self.row_bytes)
        on_row = out_norm_ptr + Int64(row) * Int64(self.row_bytes)
        sent = Uint32(_SENT_BF16X2)

        # Step 1: 1-way multimem.st push of all local chunks.
        own_u = []
        for it in cutlass.range_constexpr(self.iters):
            lv = tid + it * self.threads
            gv = v_base + lv
            su0 = Uint32(0)
            su1 = Uint32(0)
            su2 = Uint32(0)
            su3 = Uint32(0)
            if lv < self.chunk_v4 and gv < self.v4_per_row:
                off = Int64(gv) * Int64(16)
                r0, r1, r2, r3 = _ld_u32x4(u_row + off)
                su0 = _sanitize_bf16x2(r0)
                su1 = _sanitize_bf16x2(r1)
                su2 = _sanitize_bf16x2(r2)
                su3 = _sanitize_bf16x2(r3)
                _multimem_st_v4_u32(mc_own + off, su0, su1, su2, su3)
            own_u.append((su0, su1, su2, su3))

        # Step 2 + 3: Overlapped x_res (+ addend) load -> poll peers (pure ld.acquire.sys) -> add -> sq.
        local_sq = Float32(0.0)
        rx_0 = Uint32(0)
        rx_1 = Uint32(0)
        rx_2 = Uint32(0)
        rx_3 = Uint32(0)
        for it in cutlass.range_constexpr(self.iters):
            lv = tid + it * self.threads
            gv = v_base + lv
            if lv < self.chunk_v4 and gv < self.v4_per_row:
                off16 = Int64(gv) * Int64(16)
                xr0, xr1, xr2, xr3 = _ld_u32x4(xr_row + off16)
                ad0 = Uint32(0)
                ad1 = Uint32(0)
                ad2 = Uint32(0)
                ad3 = Uint32(0)
                if cutlass.const_expr(self.has_add_rep):
                    ad0, ad1, ad2, ad3 = _ld_u32x4(add_row + off16)

                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                acc2 = Float32(0.0)
                acc3 = Float32(0.0)
                acc4 = Float32(0.0)
                acc5 = Float32(0.0)
                acc6 = Float32(0.0)
                acc7 = Float32(0.0)
                peer_off = Int64(row) * Int64(self.row_bytes) + off16
                for p in cutlass.range_constexpr(self.world):
                    q0 = Uint32(0)
                    q1 = Uint32(0)
                    q2 = Uint32(0)
                    q3 = Uint32(0)
                    if p == rank:
                        q0, q1, q2, q3 = own_u[it]
                    else:
                        paddr = uc_slot + Int64(p) * Int64(self.rank_stride) + peer_off
                        q0, q1, q2, q3 = _ld_acquire_sys_v4_u32(paddr)
                        while _clean4_bf16(q0, q1, q2, q3) == Int32(0):
                            q0, q1, q2, q3 = _ld_acquire_sys_v4_u32(paddr)
                    t0, t1 = _bf16x2_to_f32x2(q0)
                    t2, t3 = _bf16x2_to_f32x2(q1)
                    t4, t5 = _bf16x2_to_f32x2(q2)
                    t6, t7 = _bf16x2_to_f32x2(q3)
                    acc0 = acc0 + t0
                    acc1 = acc1 + t1
                    acc2 = acc2 + t2
                    acc3 = acc3 + t3
                    acc4 = acc4 + t4
                    acc5 = acc5 + t5
                    acc6 = acc6 + t6
                    acc7 = acc7 + t7

                u0 = _round_bf16_f32(acc0)
                u1 = _round_bf16_f32(acc1)
                u2 = _round_bf16_f32(acc2)
                u3 = _round_bf16_f32(acc3)
                u4 = _round_bf16_f32(acc4)
                u5 = _round_bf16_f32(acc5)
                u6 = _round_bf16_f32(acc6)
                u7 = _round_bf16_f32(acc7)
                if cutlass.const_expr(self.has_add_rep):
                    af0, af1 = _bf16x2_to_f32x2(ad0)
                    af2, af3 = _bf16x2_to_f32x2(ad1)
                    af4, af5 = _bf16x2_to_f32x2(ad2)
                    af6, af7 = _bf16x2_to_f32x2(ad3)
                    u0 = _round_bf16_f32(u0 + af0)
                    u1 = _round_bf16_f32(u1 + af1)
                    u2 = _round_bf16_f32(u2 + af2)
                    u3 = _round_bf16_f32(u3 + af3)
                    u4 = _round_bf16_f32(u4 + af4)
                    u5 = _round_bf16_f32(u5 + af5)
                    u6 = _round_bf16_f32(u6 + af6)
                    u7 = _round_bf16_f32(u7 + af7)

                rf0, rf1 = _bf16x2_to_f32x2(xr0)
                rf2, rf3 = _bf16x2_to_f32x2(xr1)
                rf4, rf5 = _bf16x2_to_f32x2(xr2)
                rf6, rf7 = _bf16x2_to_f32x2(xr3)
                x0 = _round_bf16_f32(rf0 + u0)
                x1 = _round_bf16_f32(rf1 + u1)
                x2 = _round_bf16_f32(rf2 + u2)
                x3 = _round_bf16_f32(rf3 + u3)
                x4 = _round_bf16_f32(rf4 + u4)
                x5 = _round_bf16_f32(rf5 + u5)
                x6 = _round_bf16_f32(rf6 + u6)
                x7 = _round_bf16_f32(rf7 + u7)
                local_sq = (
                    local_sq
                    + x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                    + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7
                )
                px0 = _f32x2_to_bf16x2(x0, x1)
                px1 = _f32x2_to_bf16x2(x2, x3)
                px2 = _f32x2_to_bf16x2(x4, x5)
                px3 = _f32x2_to_bf16x2(x6, x7)
                if cutlass.const_expr(self.store_x):
                    _st_u32x4(ox_row + off16, px0, px1, px2, px3)
                if cutlass.const_expr(self.stage_smem):
                    b_idx = lv * Int32(4)
                    x_s[b_idx + 0] = _u32_as_i32(px0)
                    x_s[b_idx + 1] = _u32_as_i32(px1)
                    x_s[b_idx + 2] = _u32_as_i32(px2)
                    x_s[b_idx + 3] = _u32_as_i32(px3)
                else:
                    rx_0 = px0
                    rx_1 = px1
                    rx_2 = px2
                    rx_3 = px3

        # Step 4: Warp + CTA + SM90 Cluster DSMEM reduction.
        sq = local_sq
        sq = sq + _shfl_down_f32(sq, Int32(16))
        sq = sq + _shfl_down_f32(sq, Int32(8))
        sq = sq + _shfl_down_f32(sq, Int32(4))
        sq = sq + _shfl_down_f32(sq, Int32(2))
        sq = sq + _shfl_down_f32(sq, Int32(1))
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        if lane == 0:
            warp_sq[warp] = sq
        cute.arch.sync_threads()
        if tid == 0:
            t = Float32(0.0)
            for wi in cutlass.range_constexpr(self.num_warps):
                t = t + warp_sq[wi]
            cta_part[0] = t
        cute.arch.sync_threads()

        if cutlass.const_expr(self.split > 1):
            cute.arch.cluster_wait()
            if tid < self.split:
                _store_cluster_f32(_cluster_address(gather.iterator + crank, tid), cta_part[0])
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if tid == 0:
                tot = Float32(0.0)
                for ci in cutlass.range_constexpr(self.split):
                    tot = tot + gather[ci]
                inv_s[0] = Float32(1.0) / cute.math.sqrt(tot * Float32(1.0 / float(self.cols)) + eps)
        else:
            if tid == 0:
                inv_s[0] = Float32(1.0) / cute.math.sqrt(cta_part[0] * Float32(1.0 / float(self.cols)) + eps)

        cute.arch.sync_threads()

        inv = inv_s[0]
        for it in cutlass.range_constexpr(self.iters):
            lv = tid + it * self.threads
            gv = v_base + lv
            if lv < self.chunk_v4 and gv < self.v4_per_row:
                off16 = Int64(gv) * Int64(16)
                if cutlass.const_expr(self.stage_smem):
                    b_idx = lv * Int32(4)
                    px0 = _i32_as_u32(x_s[b_idx + 0])
                    px1 = _i32_as_u32(x_s[b_idx + 1])
                    px2 = _i32_as_u32(x_s[b_idx + 2])
                    px3 = _i32_as_u32(x_s[b_idx + 3])
                else:
                    px0 = rx_0
                    px1 = rx_1
                    px2 = rx_2
                    px3 = rx_3
                if cutlass.const_expr(self.prefetch_w):
                    nw0, nw1, nw2, nw3 = w_regs[it]
                else:
                    nw0, nw1, nw2, nw3 = _ld_u32x4(nw_ptr + off16)
                x0, x1 = _bf16x2_to_f32x2(px0)
                x2, x3 = _bf16x2_to_f32x2(px1)
                x4, x5 = _bf16x2_to_f32x2(px2)
                x6, x7 = _bf16x2_to_f32x2(px3)
                g0, g1 = _bf16x2_to_f32x2(nw0)
                g2, g3 = _bf16x2_to_f32x2(nw1)
                g4, g5 = _bf16x2_to_f32x2(nw2)
                g6, g7 = _bf16x2_to_f32x2(nw3)
                _st_u32x4(
                    on_row + off16,
                    _f32x2_to_bf16x2((x0 * inv) * g0, (x1 * inv) * g1),
                    _f32x2_to_bf16x2((x2 * inv) * g2, (x3 * inv) * g3),
                    _f32x2_to_bf16x2((x4 * inv) * g4, (x5 * inv) * g5),
                    _f32x2_to_bf16x2((x6 * inv) * g6, (x7 * inv) * g7),
                )

        if cutlass.const_expr(self.use_pdl):
            if tid == 0:
                _gdc_launch_dependents()

        # Step 5: Tail self-clean remote peer slots in local L2 + release ring state.
        for it in cutlass.range_constexpr(self.iters):
            lv = tid + it * self.threads
            gv = v_base + lv
            if lv < self.chunk_v4 and gv < self.v4_per_row:
                peer_off = Int64(row) * Int64(self.row_bytes) + Int64(gv) * Int64(16)
                for p in cutlass.range_constexpr(self.world):
                    if p != rank:
                        paddr = uc_slot + Int64(p) * Int64(self.rank_stride) + peer_off
                        _st_relaxed_gpu_v4_u32(paddr, sent, sent, sent, sent)
        cute.arch.sync_threads()
        if tid == 0:
            old = _atom_add_acq_rel_i32(state_ptr + Int64(4), Int32(1))
            if old == m_rows * Int32(self.split) - Int32(1):
                _st_relaxed_gpu_i32(state_ptr + Int64(4), Int32(0))
                _st_release_gpu_i32(state_ptr, step + Int32(1))


@functools.cache
def _compile_nvls_ar_add_rmsnorm(
    world: int,
    cols: int,
    rank_stride: int,
    slot_stride: int,
    split: int,
    has_add_rep: bool,
    store_x: bool,
    use_pdl: bool,
):
    from cuda.bindings import driver as _drv

    ker = TpNvlsArAddRmsnormSm90Kernel(
        world, cols, rank_stride, slot_stride, split, has_add_rep, store_x, use_pdl
    )
    _set_prefix(ker, TpNvlsArAddRmsnormSm90Kernel)
    return cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Float32(0.0), _drv.CUstream(0),
    )


def _choose_bf16_cluster_split(m_rows: int, cols: int) -> int:
    """Keep total CTAs <= 64 for small/mid M (Coffman-safe with concurrent moe_stream)."""
    v4 = cols // 8
    if m_rows <= 8 and v4 >= 8:
        return 8
    if m_rows <= 16 and v4 >= 4:
        return 4
    if m_rows <= 32 and v4 >= 2:
        return 2
    return 1


def build_tp_nvls_ar_sm90(
    mapping,
    *,
    max_rows: int = 96,
    max_hidden: int = 8192,
    max_latent: int = 1024,
    device: torch.device | None = None,
) -> TpNvlsArSm90 | None:
    """Allocate a 4-slot NVSwitch3 McastGPUBuffer with separate FP32 (Ring A) & BF16 (Ring B) rings."""
    if not _NVLS_ENABLED:
        return None
    if mapping is None or mapping.tp_size <= 1 or mapping.tp_size > 8:
        return None
    if mapping.tp_size > mapping.gpus_per_node or mapping.is_multi_node():
        return None
    try:
        from tensorrt_llm._utils import mpi_comm
        from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer
    except Exception as exc:
        logger.warning("SM90 NVLS import failed: %s", exc)
        return None

    dev = device or torch.device("cuda", torch.cuda.current_device())
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    world = int(mapping.tp_size)
    rank = int(mapping.tp_rank)

    f32_rank_stride = max_rows * max_latent * 4
    f32_slot_stride = world * f32_rank_stride
    f32_total = _NUM_SLOTS * f32_slot_stride

    bf16_offset = (f32_total + 255) & ~255
    bf16_rank_stride = max_rows * max_hidden * 2
    bf16_slot_stride = world * bf16_rank_stride
    bf16_total = _NUM_SLOTS * bf16_slot_stride

    total_bytes = bf16_offset + bf16_total
    alloc_bytes = ((total_bytes + (2 << 20) - 1) // (2 << 20)) * (2 << 20)

    try:
        base_comm = mpi_comm()
        if int(mapping.world_size) == world:
            tp_comm = base_comm
        else:
            tp_comm = base_comm.Split(color=int(mapping.tp_group[0]), key=rank)

        mcast = McastGPUBuffer(
            alloc_bytes,
            world,
            rank,
            dev_idx,
            False,
            tp_comm.py2f(),
        )
        uc_tensor = mcast.get_uc_buffer(rank, (alloc_bytes // 4,), torch.uint32, 0)
        mc_tensor = mcast.get_mc_buffer((alloc_bytes // 4,), torch.uint32, 0)
        uc_tensor[: f32_total // 4].fill_(_SENT_F32)
        uc_tensor[bf16_offset // 4 : (bf16_offset + bf16_total) // 4].fill_(_SENT_BF16X2)
        torch.cuda.synchronize(dev)
        tp_comm.Barrier()

        base_mc = int(mc_tensor.data_ptr())
        base_uc = int(uc_tensor.data_ptr())
        state_f32 = torch.zeros(2, dtype=torch.int32, device=dev)
        state_bf16 = torch.zeros(2, dtype=torch.int32, device=dev)

        return TpNvlsArSm90(
            rank=rank,
            world=world,
            max_rows=max_rows,
            max_latent=max_latent,
            max_hidden=max_hidden,
            f32_rank_stride=f32_rank_stride,
            f32_slot_stride=f32_slot_stride,
            bf16_rank_stride=bf16_rank_stride,
            bf16_slot_stride=bf16_slot_stride,
            mcast_buf=mcast,
            uc_tensor=uc_tensor,
            mc_tensor=mc_tensor,
            f32_mc_ptr=base_mc,
            f32_uc_ptr=base_uc,
            bf16_mc_ptr=base_mc + bf16_offset,
            bf16_uc_ptr=base_uc + bf16_offset,
            state_f32=state_f32,
            state_bf16=state_bf16,
        )
    except Exception as exc:
        logger.warning("SM90 NVLS McastGPUBuffer init failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Python Entrypoints (exact drop-in matches for dep_lamport_sm90.py)
# ---------------------------------------------------------------------------
def tp_nvls_ar_rmsnorm_sm90(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    nvls: TpNvlsArSm90,
) -> torch.Tensor | None:
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or norm_weight.dtype != torch.bfloat16
        or x.ndim != 2
    ):
        return None
    m_rows, cols = x.shape
    if m_rows <= 0 or m_rows > nvls.max_rows or cols <= 0 or cols > nvls.max_latent or cols % 4 != 0:
        return None
    if not x.is_contiguous():
        x = x.contiguous()
    if not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()

    from cuda.bindings import driver as _drv

    out = torch.empty((m_rows, cols), dtype=torch.bfloat16, device=x.device)
    fn = _compile_nvls_ar_rmsnorm(
        nvls.world, cols, nvls.f32_rank_stride, nvls.f32_slot_stride, _PDL_ENABLED, False
    )
    fn(
        Int64(x.data_ptr()),
        Int64(norm_weight.data_ptr()),
        Int64(out.data_ptr()),
        Int64(out.data_ptr()),
        Int64(nvls.f32_mc_ptr),
        Int64(nvls.f32_uc_ptr),
        Int64(nvls.state_f32.data_ptr()),
        Int32(m_rows),
        Int32(0),
        Int32(nvls.rank),
        Float32(eps),
        _drv.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    return out


def tp_nvls_ar_rmsnorm_fp8_sm90(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    nvls: TpNvlsArSm90,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """1-hop NVLS FP32 AllReduce + RMSNorm + inline 1x128 FP8 col-major quant."""
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or norm_weight.dtype != torch.bfloat16
        or x.ndim != 2
    ):
        return None
    m_rows, cols = x.shape
    if m_rows <= 0 or m_rows > nvls.max_rows or cols <= 0 or cols > nvls.max_latent or cols % 128 != 0:
        return None
    if not x.is_contiguous():
        x = x.contiguous()
    if not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()

    from cuda.bindings import driver as _drv

    m_pad = ((m_rows + 3) // 4) * 4
    aq = torch.empty((m_rows, cols), dtype=torch.float8_e4m3fn, device=x.device)
    sa = torch.empty((cols // 128, m_pad), dtype=torch.float32, device=x.device)
    fn = _compile_nvls_ar_rmsnorm(
        nvls.world, cols, nvls.f32_rank_stride, nvls.f32_slot_stride, _PDL_ENABLED, True
    )
    fn(
        Int64(x.data_ptr()),
        Int64(norm_weight.data_ptr()),
        Int64(aq.data_ptr()),
        Int64(sa.data_ptr()),
        Int64(nvls.f32_mc_ptr),
        Int64(nvls.f32_uc_ptr),
        Int64(nvls.state_f32.data_ptr()),
        Int32(m_rows),
        Int32(m_pad),
        Int32(nvls.rank),
        Float32(eps),
        _drv.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    return aq, sa


def tp_nvls_ar_wide_residual_sm90(
    u_local: torch.Tensor,
    streams: torch.Tensor,
    write_f: torch.Tensor,
    retain_f: torch.Tensor,
    reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    eps: float,
    nvls: TpNvlsArSm90,
    *,
    add_replicated: torch.Tensor | None = None,
    store_streams: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
    if (
        not u_local.is_cuda
        or u_local.dtype != torch.bfloat16
        or u_local.ndim != 2
        or streams.ndim != 3
        or streams.shape[1] != 3
        or streams.dtype != torch.float32
        or len(reads) not in (1, 2)
    ):
        return None
    m_rows, cols = u_local.shape
    if (
        m_rows <= 0
        or m_rows > nvls.max_rows
        or cols <= 0
        or cols > nvls.max_hidden
        or cols % 8 != 0
        or streams.shape[0] != m_rows
        or streams.shape[2] != cols
    ):
        return None
    if not u_local.is_contiguous():
        u_local = u_local.contiguous()
    if streams.stride(1) == 0 or not streams.is_contiguous():
        streams = streams.contiguous()
    out_streams = streams if store_streams else streams
    if add_replicated is not None:
        if add_replicated.dtype != torch.bfloat16 or add_replicated.shape != u_local.shape:
            return None
        if not add_replicated.is_contiguous():
            add_replicated = add_replicated.contiguous()

    r0_f, w0 = reads[0]
    if not w0.is_contiguous():
        w0 = w0.contiguous()
    out0 = torch.empty((m_rows, cols), dtype=torch.bfloat16, device=u_local.device)
    if len(reads) == 2:
        r1_f, w1 = reads[1]
        if not w1.is_contiguous():
            w1 = w1.contiguous()
        out1 = torch.empty((m_rows, cols), dtype=torch.bfloat16, device=u_local.device)
    else:
        r1_f, w1, out1 = r0_f, w0, out0

    from cuda.bindings import driver as _drv

    split = _choose_bf16_cluster_split(m_rows, cols)
    fn = _compile_nvls_ar_wr(
        nvls.world,
        cols,
        nvls.bf16_rank_stride,
        nvls.bf16_slot_stride,
        split,
        len(reads),
        add_replicated is not None,
        store_streams,
        _PDL_ENABLED,
        write_bf0=True,
        write_fp0=False,
        write_bf1=(len(reads) == 2),
        write_fp1=False,
    )
    fn(
        Int64(u_local.data_ptr()),
        Int64(add_replicated.data_ptr() if add_replicated is not None else u_local.data_ptr()),
        Int64(streams.data_ptr()),
        Int64(out_streams.data_ptr()),
        Int64(write_f.data_ptr()),
        Int64(retain_f.data_ptr()),
        Int64(r0_f.data_ptr()),
        Int64(w0.data_ptr()),
        Int64(out0.data_ptr()),
        Int64(out0.data_ptr()),
        Int64(out0.data_ptr()),
        Int64(r1_f.data_ptr()),
        Int64(w1.data_ptr()),
        Int64(out1.data_ptr()),
        Int64(out1.data_ptr()),
        Int64(out1.data_ptr()),
        Int64(nvls.bf16_mc_ptr),
        Int64(nvls.bf16_uc_ptr),
        Int64(nvls.state_bf16.data_ptr()),
        Int32(m_rows),
        Int32(0),
        Int32(nvls.rank),
        Float32(eps),
        _drv.CUstream(torch.cuda.current_stream(u_local.device).cuda_stream),
    )
    return out_streams, ([out0, out1] if len(reads) == 2 else [out0])


def tp_nvls_ar_wide_residual_fp8_sm90(
    u_local: torch.Tensor,
    streams: torch.Tensor,
    write_f: torch.Tensor,
    retain_f: torch.Tensor,
    reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    eps: float,
    nvls: TpNvlsArSm90,
    *,
    add_replicated: torch.Tensor | None = None,
    store_streams: bool = True,
    fp8_mask: tuple[bool, ...] | None = None,
    bf16_mask: tuple[bool, ...] | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor | None], list[tuple[torch.Tensor, torch.Tensor] | None]] | None:
    """1-hop NVLS BF16 AR + S=3 WideResidual + 1/2 RMSNorm + selective inline 1x128 FP8 quant."""
    if (
        not u_local.is_cuda
        or u_local.dtype != torch.bfloat16
        or u_local.ndim != 2
        or streams.ndim != 3
        or streams.shape[1] != 3
        or streams.dtype != torch.float32
        or len(reads) not in (1, 2)
    ):
        return None
    m_rows, cols = u_local.shape
    if (
        m_rows <= 0
        or m_rows > nvls.max_rows
        or cols <= 0
        or cols > nvls.max_hidden
        or cols % 128 != 0
        or streams.shape[0] != m_rows
        or streams.shape[2] != cols
    ):
        return None
    nr = len(reads)
    fm = (True,) * nr if fp8_mask is None else tuple(bool(x) for x in fp8_mask)
    bm = (False,) * nr if bf16_mask is None else tuple(bool(x) for x in bf16_mask)
    if len(fm) != nr or len(bm) != nr:
        return None
    split = _choose_bf16_cluster_split(m_rows, cols)
    chunk_v4 = ((cols // 8) + split - 1) // split
    if (fm[0] or (nr == 2 and fm[1])) and (chunk_v4 % 16 != 0):
        return None

    if not u_local.is_contiguous():
        u_local = u_local.contiguous()
    if streams.stride(1) == 0 or not streams.is_contiguous():
        streams = streams.contiguous()
    out_streams = streams if store_streams else streams
    if add_replicated is not None:
        if add_replicated.dtype != torch.bfloat16 or add_replicated.shape != u_local.shape:
            return None
        if not add_replicated.is_contiguous():
            add_replicated = add_replicated.contiguous()

    dev = u_local.device
    m_pad = ((m_rows + 3) // 4) * 4
    nb = cols // 128

    r0_f, w0 = reads[0]
    if not w0.is_contiguous():
        w0 = w0.contiguous()
    out0 = torch.empty((m_rows, cols), dtype=torch.bfloat16, device=dev) if bm[0] else None
    aq0 = torch.empty((m_rows, cols), dtype=torch.float8_e4m3fn, device=dev) if fm[0] else None
    sa0 = torch.empty((nb, m_pad), dtype=torch.float32, device=dev) if fm[0] else None
    if nr == 2:
        r1_f, w1 = reads[1]
        if not w1.is_contiguous():
            w1 = w1.contiguous()
        out1 = torch.empty((m_rows, cols), dtype=torch.bfloat16, device=dev) if bm[1] else None
        aq1 = torch.empty((m_rows, cols), dtype=torch.float8_e4m3fn, device=dev) if fm[1] else None
        sa1 = torch.empty((nb, m_pad), dtype=torch.float32, device=dev) if fm[1] else None
    else:
        r1_f, w1 = r0_f, w0
        out1 = aq1 = sa1 = None

    from cuda.bindings import driver as _drv

    dummy = int(u_local.data_ptr())
    fn = _compile_nvls_ar_wr(
        nvls.world,
        cols,
        nvls.bf16_rank_stride,
        nvls.bf16_slot_stride,
        split,
        nr,
        add_replicated is not None,
        store_streams,
        _PDL_ENABLED,
        write_bf0=bm[0],
        write_fp0=fm[0],
        write_bf1=(nr == 2 and bm[1]),
        write_fp1=(nr == 2 and fm[1]),
    )
    fn(
        Int64(u_local.data_ptr()),
        Int64(add_replicated.data_ptr() if add_replicated is not None else dummy),
        Int64(streams.data_ptr()),
        Int64(out_streams.data_ptr()),
        Int64(write_f.data_ptr()),
        Int64(retain_f.data_ptr()),
        Int64(r0_f.data_ptr()),
        Int64(w0.data_ptr()),
        Int64(out0.data_ptr() if out0 is not None else dummy),
        Int64(aq0.data_ptr() if aq0 is not None else dummy),
        Int64(sa0.data_ptr() if sa0 is not None else dummy),
        Int64(r1_f.data_ptr()),
        Int64(w1.data_ptr()),
        Int64(out1.data_ptr() if out1 is not None else dummy),
        Int64(aq1.data_ptr() if aq1 is not None else dummy),
        Int64(sa1.data_ptr() if sa1 is not None else dummy),
        Int64(nvls.bf16_mc_ptr),
        Int64(nvls.bf16_uc_ptr),
        Int64(nvls.state_bf16.data_ptr()),
        Int32(m_rows),
        Int32(m_pad),
        Int32(nvls.rank),
        Float32(eps),
        _drv.CUstream(torch.cuda.current_stream(dev).cuda_stream),
    )
    bf_outs = [out0, out1] if nr == 2 else [out0]
    fp_outs = (
        [(aq0, sa0) if aq0 is not None else None, (aq1, sa1) if aq1 is not None else None]
        if nr == 2
        else [(aq0, sa0) if aq0 is not None else None]
    )
    return out_streams, bf_outs, fp_outs


def tp_nvls_ar_add_rmsnorm_sm90(
    u_local: torch.Tensor,
    x_res: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    nvls: TpNvlsArSm90,
    *,
    add_replicated: torch.Tensor | None = None,
    store_x: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        not u_local.is_cuda
        or u_local.dtype != torch.bfloat16
        or x_res.dtype != torch.bfloat16
        or norm_weight.dtype != torch.bfloat16
        or u_local.ndim != 2
        or x_res.shape != u_local.shape
    ):
        return None
    m_rows, cols = u_local.shape
    if m_rows <= 0 or m_rows > nvls.max_rows or cols <= 0 or cols > nvls.max_hidden or cols % 8 != 0:
        return None
    if not u_local.is_contiguous():
        u_local = u_local.contiguous()
    if not x_res.is_contiguous():
        x_res = x_res.contiguous()
    if not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()
    if add_replicated is not None:
        if add_replicated.dtype != torch.bfloat16 or add_replicated.shape != u_local.shape:
            return None
        if not add_replicated.is_contiguous():
            add_replicated = add_replicated.contiguous()

    from cuda.bindings import driver as _drv

    out_x = torch.empty_like(x_res) if store_x else x_res
    out_norm = torch.empty((m_rows, cols), dtype=torch.bfloat16, device=u_local.device)
    split = _choose_bf16_cluster_split(m_rows, cols)
    fn = _compile_nvls_ar_add_rmsnorm(
        nvls.world,
        cols,
        nvls.bf16_rank_stride,
        nvls.bf16_slot_stride,
        split,
        add_replicated is not None,
        store_x,
        _PDL_ENABLED,
    )
    fn(
        Int64(u_local.data_ptr()),
        Int64(add_replicated.data_ptr() if add_replicated is not None else u_local.data_ptr()),
        Int64(x_res.data_ptr()),
        Int64(norm_weight.data_ptr()),
        Int64(out_x.data_ptr()),
        Int64(out_norm.data_ptr()),
        Int64(nvls.bf16_mc_ptr),
        Int64(nvls.bf16_uc_ptr),
        Int64(nvls.state_bf16.data_ptr()),
        Int32(m_rows),
        Int32(nvls.rank),
        Float32(eps),
        _drv.CUstream(torch.cuda.current_stream(u_local.device).cuda_stream),
    )
    return out_x, out_norm


# ---------------------------------------------------------------------------
# Kernel 4 (Wave 20): 1-Hop NVSwitch3 NVLS DEP FP8-Wire Packed AllGather
#   Each rank quantizes its own M rows inline in registers (1x128 FP8 + FP32 scale),
#   issues ONE hardware multicast push (multimem.st.v4) of (FP8x4, scale, ids, weights)
#   to all peers simultaneously (13.1x less egress NVLink4 traffic on DEP8 vs BF16 P2P),
#   polls remote rows directly into DeepGEMM-ready (xq, sx), and tail self-cleans.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DepNvlsAgSm90:
    """4-slot NVSwitch3 McastGPUBuffer for 1-hop DEP FP8-wire packed AllGather."""

    rank: int
    world: int
    max_rows: int
    latent: int
    topk: int
    row_bytes: int
    rank_stride: int
    slot_stride: int
    bar_off: int
    mcast_buf: Any
    uc_tensor: torch.Tensor
    mc_tensor: torch.Tensor
    mc_ptr: int
    uc_ptr: int
    state: torch.Tensor  # [0]=step (monotonic), [1]=cta_done_counter
    bar_state: torch.Tensor  # [0]=monotonic barrier step for 1-CTA split barrier

    def fits_rows(self, rows: int) -> bool:
        return 0 < rows <= self.max_rows

    def fits_ragged(self, sizes) -> bool:
        return len(sizes) == self.world and 0 < max(sizes) <= self.max_rows


def _dep_ag_row_layout(latent: int, topk: int) -> tuple[int, int, int, int, int]:
    """Return (v4_fp8, nb, meta_words, v4_row, row_bytes) for a packed FP8 DEP AG row."""
    assert latent % 128 == 0
    v4_fp8 = latent // 16
    nb = latent // 128
    meta_words = nb + 2 * topk
    v4_meta = (meta_words + 3) // 4
    v4_row = v4_fp8 + v4_meta
    return v4_fp8, nb, meta_words, v4_row, v4_row * 16


def _dep_ag_bf16_row_layout(latent: int, topk: int) -> tuple[int, int, int, int, int]:
    """Return (v4_bf16, meta_words, v4_meta, v4_row, row_bytes) for a packed BF16 DEP AG row."""
    assert latent % 8 == 0
    v4_bf16 = latent // 8
    meta_words = 2 * topk
    v4_meta = (meta_words + 3) // 4
    v4_row = v4_bf16 + v4_meta
    return v4_bf16, meta_words, v4_meta, v4_row, v4_row * 16


class DepNvlsAgFp8Sm90Kernel:
    """Uniform 1-hop NVLS DEP FP8-wire packed AllGather with inline 1x128 quant and tail self-clean."""

    def __init__(
        self,
        world: int,
        latent: int,
        topk: int,
        row_stride: int,
        rank_stride: int,
        slot_stride: int,
        use_pdl: bool,
    ):
        v4_fp8, nb, meta_words, v4_row, row_bytes = _dep_ag_row_layout(latent, topk)
        assert row_stride >= row_bytes and row_stride % 16 == 0
        self.world = world
        self.latent = latent
        self.topk = topk
        self.v4_lat_bf16 = latent // 8
        self.l_quads = latent // 4
        self.v4_fp8 = v4_fp8
        self.nb = nb
        self.meta_words = meta_words
        self.v4_meta = v4_row - v4_fp8
        self.v4_row = v4_row
        self.row_bytes = row_stride
        self.used_words = self.l_quads + meta_words
        self.pad_words = v4_row * 4 - self.used_words
        self.rank_stride = rank_stride
        self.slot_stride = slot_stride
        self.use_pdl = use_pdl
        self.threads = 128
        self.iters_bf = (self.v4_lat_bf16 + self.threads - 1) // self.threads
        self.iters_v4 = (self.v4_row + self.threads - 1) // self.threads

    @cute.jit
    def __call__(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_xq_ptr: Int64,
        dst_sx_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        total_m: Int32,
        rank: Int32,
        nprog: Int32,
        stream,
    ):
        self.kernel(
            src_lat_ptr,
            src_ids_ptr,
            src_w_ptr,
            dst_xq_ptr,
            dst_sx_ptr,
            dst_ids_ptr,
            dst_w_ptr,
            mc_ptr,
            uc_ptr,
            state_ptr,
            m_rows,
            total_m,
            rank,
            nprog,
        ).launch(
            grid=(nprog, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_xq_ptr: Int64,
        dst_sx_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        total_m: Int32,
        rank: Int32,
        nprog: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        smem_w = smem.allocate_tensor(Int32, cute.make_layout(self.v4_row * 4), byte_alignment=16)
        smem_meta = smem.allocate_tensor(Int32, cute.make_layout(self.v4_meta * 4), byte_alignment=16)
        slot_s = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()

        if tid == 0:
            slot_s[0] = _ld_acquire_gpu_i32(state_ptr)
        cute.arch.sync_threads()
        step = slot_s[0]
        slot = step & Int32(_NUM_SLOTS - 1)
        slot_off = Int64(slot) * Int64(self.slot_stride)
        mc_own = mc_ptr + slot_off + Int64(rank) * Int64(self.rank_stride)
        uc_slot = uc_ptr + slot_off
        sent = Uint32(_SENT_FP8W)
        half_lane = tid & Int32(15)
        my_o64 = Int64(rank) * Int64(m_rows)
        tot64 = Int64(total_m)

        # Step 1: Inline 1x128 FP8 quant of own rows + local store + 1-hop NVSwitch3 multicast push
        r = pid
        while r < m_rows:
            r64 = Int64(r)
            dst_r = my_o64 + r64
            src_row = src_lat_ptr + r64 * Int64(self.latent * 2)
            dst_xq_row = dst_xq_ptr + dst_r * Int64(self.latent)
            for it in cutlass.range_constexpr(self.iters_bf):
                v_idx = tid + it * self.threads
                x0 = Float32(0.0)
                x1 = Float32(0.0)
                x2 = Float32(0.0)
                x3 = Float32(0.0)
                x4 = Float32(0.0)
                x5 = Float32(0.0)
                x6 = Float32(0.0)
                x7 = Float32(0.0)
                am = Float32(0.0)
                if v_idx < self.v4_lat_bf16:
                    u0, u1, u2, u3 = _ld_u32x4(src_row + Int64(v_idx) * Int64(16))
                    x0, x1 = _bf16x2_to_f32x2(u0)
                    x2, x3 = _bf16x2_to_f32x2(u1)
                    x4, x5 = _bf16x2_to_f32x2(u2)
                    x6, x7 = _bf16x2_to_f32x2(u3)
                    am = _max_f32(
                        _max_f32(_max_f32(_abs_f32(x0), _abs_f32(x1)), _max_f32(_abs_f32(x2), _abs_f32(x3))),
                        _max_f32(_max_f32(_abs_f32(x4), _abs_f32(x5)), _max_f32(_abs_f32(x6), _abs_f32(x7))),
                    )
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(8)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(4)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(2)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(1)))
                if v_idx < self.v4_lat_bf16:
                    amax = _max_f32(am, Float32(1e-12))
                    sc = amax * Float32(1.0 / 448.0)
                    inv_s = _div_rn_f32(Float32(448.0), amax)
                    q0 = _f32x4_to_e4m3x4(x0 * inv_s, x1 * inv_s, x2 * inv_s, x3 * inv_s)
                    q1 = _f32x4_to_e4m3x4(x4 * inv_s, x5 * inv_s, x6 * inv_s, x7 * inv_s)
                    _st_u32x2(dst_xq_row + Int64(v_idx) * Int64(8), q0, q1)
                    smem_w[v_idx * Int32(2)] = _u32_as_i32(_sanitize_fp8w(q0))
                    smem_w[v_idx * Int32(2) + Int32(1)] = _u32_as_i32(_sanitize_fp8w(q1))
                    if half_lane == 0:
                        blk = v_idx >> Int32(4)
                        _st_f32(dst_sx_ptr + (Int64(blk) * tot64 + dst_r) * Int64(4), sc)
                        smem_w[self.l_quads + blk] = _u32_as_i32(_sanitize_fp8w(_f32_to_u32(sc)))
            if tid < self.topk:
                vid = _ld_u32(src_ids_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                vw = _ld_u32(src_w_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                _st_u32(dst_ids_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vid)
                _st_u32(dst_w_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vw)
                smem_w[self.l_quads + self.nb + tid] = _u32_as_i32(_sanitize_fp8w(vid))
                smem_w[self.l_quads + self.nb + self.topk + tid] = _u32_as_i32(_sanitize_fp8w(vw))
            if cutlass.const_expr(self.pad_words > 0):
                if tid < self.pad_words:
                    smem_w[self.used_words + tid] = Int32(0)
            cute.arch.sync_threads()

            mc_row = mc_own + r64 * Int64(self.row_bytes)
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    b = iv * Int32(4)
                    _multimem_st_v4_u32(
                        mc_row + Int64(iv) * Int64(16),
                        _i32_as_u32(smem_w[b]),
                        _i32_as_u32(smem_w[b + Int32(1)]),
                        _i32_as_u32(smem_w[b + Int32(2)]),
                        _i32_as_u32(smem_w[b + Int32(3)]),
                    )
            cute.arch.sync_threads()
            r = r + nprog

        # Step 2: Poll all (world - 1) * m_rows remote peer rows in parallel -> direct 16B stores
        total_remote = Int32(self.world - 1) * m_rows
        idx = pid
        while idx < total_remote:
            p_idx = idx // m_rows
            rr = idx - p_idx * m_rows
            q = p_idx + (Int32(1) if p_idx >= rank else Int32(0))
            dst_r = Int64(q) * Int64(m_rows) + Int64(rr)
            uc_row = uc_slot + Int64(q) * Int64(self.rank_stride) + Int64(rr) * Int64(self.row_bytes)
            dst_xq_row = dst_xq_ptr + dst_r * Int64(self.latent)
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    paddr = uc_row + Int64(iv) * Int64(16)
                    p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                    while _clean4_fp8w(p0, p1, p2, p3) == Int32(0):
                        p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                    if iv < self.v4_fp8:
                        _st_u32x4(dst_xq_row + Int64(iv) * Int64(16), p0, p1, p2, p3)
                    else:
                        mb = (iv - self.v4_fp8) * Int32(4)
                        smem_meta[mb] = _u32_as_i32(p0)
                        smem_meta[mb + Int32(1)] = _u32_as_i32(p1)
                        smem_meta[mb + Int32(2)] = _u32_as_i32(p2)
                        smem_meta[mb + Int32(3)] = _u32_as_i32(p3)
            cute.arch.sync_threads()
            if tid < self.nb:
                _st_f32(
                    dst_sx_ptr + (Int64(tid) * tot64 + dst_r) * Int64(4),
                    _u32_to_f32(_i32_as_u32(smem_meta[tid])),
                )
            elif tid < self.nb + self.topk:
                k = tid - self.nb
                _st_u32(
                    dst_ids_ptr + (dst_r * Int64(self.topk) + Int64(k)) * Int64(4),
                    _i32_as_u32(smem_meta[tid]),
                )
            elif tid < self.nb + Int32(2) * self.topk:
                k = tid - self.nb - self.topk
                _st_u32(
                    dst_w_ptr + (dst_r * Int64(self.topk) + Int64(k)) * Int64(4),
                    _i32_as_u32(smem_meta[tid]),
                )
            cute.arch.sync_threads()
            idx = idx + nprog

        # Step 3: Tail self-clean consumed remote peer slots in local L2 + release ring state + PDL
        idx = pid
        while idx < total_remote:
            p_idx = idx // m_rows
            rr = idx - p_idx * m_rows
            q = p_idx + (Int32(1) if p_idx >= rank else Int32(0))
            uc_row = uc_slot + Int64(q) * Int64(self.rank_stride) + Int64(rr) * Int64(self.row_bytes)
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    _st_relaxed_gpu_v4_u32(uc_row + Int64(iv) * Int64(16), sent, sent, sent, sent)
            idx = idx + nprog
        cute.arch.sync_threads()
        if tid == 0:
            old = _atom_add_acq_rel_i32(state_ptr + Int64(4), Int32(1))
            if old == nprog - Int32(1):
                _st_relaxed_gpu_i32(state_ptr + Int64(4), Int32(0))
                _st_release_gpu_i32(state_ptr, step + Int32(1))
                if cutlass.const_expr(self.use_pdl):
                    _gdc_launch_dependents()


class DepNvlsAgRaggedFp8Sm90Kernel:
    """Ragged 1-hop NVLS DEP FP8-wire packed AllGather (with zero-row heartbeat safety)."""

    def __init__(
        self,
        world: int,
        latent: int,
        topk: int,
        max_rows: int,
        row_stride: int,
        rank_stride: int,
        slot_stride: int,
        use_pdl: bool,
    ):
        v4_fp8, nb, meta_words, v4_row, row_bytes = _dep_ag_row_layout(latent, topk)
        assert row_stride >= row_bytes and row_stride % 16 == 0
        self.world = world
        self.latent = latent
        self.topk = topk
        self.max_rows = max_rows
        self.hb_off = max_rows * row_stride
        self.v4_lat_bf16 = latent // 8
        self.l_quads = latent // 4
        self.v4_fp8 = v4_fp8
        self.nb = nb
        self.meta_words = meta_words
        self.v4_meta = v4_row - v4_fp8
        self.v4_row = v4_row
        self.row_bytes = row_stride
        self.used_words = self.l_quads + meta_words
        self.pad_words = v4_row * 4 - self.used_words
        self.rank_stride = rank_stride
        self.slot_stride = slot_stride
        self.use_pdl = use_pdl
        self.threads = 128
        self.iters_bf = (self.v4_lat_bf16 + self.threads - 1) // self.threads
        self.iters_v4 = (self.v4_row + self.threads - 1) // self.threads

    @cute.jit
    def __call__(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_xq_ptr: Int64,
        dst_sx_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        s0: Int32, s1: Int32, s2: Int32, s3: Int32, s4: Int32, s5: Int32, s6: Int32, s7: Int32,
        o0: Int32, o1: Int32, o2: Int32, o3: Int32, o4: Int32, o5: Int32, o6: Int32, o7: Int32,
        my_m: Int32,
        my_o: Int32,
        total_m: Int32,
        rank: Int32,
        nprog: Int32,
        stream,
    ):
        self.kernel(
            src_lat_ptr, src_ids_ptr, src_w_ptr,
            dst_xq_ptr, dst_sx_ptr, dst_ids_ptr, dst_w_ptr,
            mc_ptr, uc_ptr, state_ptr,
            s0, s1, s2, s3, s4, s5, s6, s7,
            o0, o1, o2, o3, o4, o5, o6, o7,
            my_m, my_o, total_m, rank, nprog,
        ).launch(
            grid=(nprog, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_xq_ptr: Int64,
        dst_sx_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        s0: Int32, s1: Int32, s2: Int32, s3: Int32, s4: Int32, s5: Int32, s6: Int32, s7: Int32,
        o0: Int32, o1: Int32, o2: Int32, o3: Int32, o4: Int32, o5: Int32, o6: Int32, o7: Int32,
        my_m: Int32,
        my_o: Int32,
        total_m: Int32,
        rank: Int32,
        nprog: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        smem_w = smem.allocate_tensor(Int32, cute.make_layout(self.v4_row * 4), byte_alignment=16)
        smem_meta = smem.allocate_tensor(Int32, cute.make_layout(self.v4_meta * 4), byte_alignment=16)
        slot_s = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()

        if tid == 0:
            slot_s[0] = _ld_acquire_gpu_i32(state_ptr)
        cute.arch.sync_threads()
        step = slot_s[0]
        slot = step & Int32(_NUM_SLOTS - 1)
        slot_off = Int64(slot) * Int64(self.slot_stride)
        mc_own = mc_ptr + slot_off + Int64(rank) * Int64(self.rank_stride)
        uc_slot = uc_ptr + slot_off
        sent = Uint32(_SENT_FP8W)
        half_lane = tid & Int32(15)
        my_o64 = Int64(my_o)
        tot64 = Int64(total_m)

        # Step 1: Inline 1x128 FP8 quant + 1-hop NVSwitch3 multicast push (or zero-row heartbeat)
        if my_m == Int32(0):
            if pid == Int32(0) and tid == Int32(0):
                _multimem_st_v4_u32(
                    mc_own + Int64(self.hb_off), Uint32(1), Uint32(1), Uint32(1), Uint32(1)
                )
        else:
            r = pid
            while r < my_m:
                r64 = Int64(r)
                dst_r = my_o64 + r64
                src_row = src_lat_ptr + r64 * Int64(self.latent * 2)
                dst_xq_row = dst_xq_ptr + dst_r * Int64(self.latent)
                for it in cutlass.range_constexpr(self.iters_bf):
                    v_idx = tid + it * self.threads
                    x0 = Float32(0.0)
                    x1 = Float32(0.0)
                    x2 = Float32(0.0)
                    x3 = Float32(0.0)
                    x4 = Float32(0.0)
                    x5 = Float32(0.0)
                    x6 = Float32(0.0)
                    x7 = Float32(0.0)
                    am = Float32(0.0)
                    if v_idx < self.v4_lat_bf16:
                        u0, u1, u2, u3 = _ld_u32x4(src_row + Int64(v_idx) * Int64(16))
                        x0, x1 = _bf16x2_to_f32x2(u0)
                        x2, x3 = _bf16x2_to_f32x2(u1)
                        x4, x5 = _bf16x2_to_f32x2(u2)
                        x6, x7 = _bf16x2_to_f32x2(u3)
                        am = _max_f32(
                            _max_f32(_max_f32(_abs_f32(x0), _abs_f32(x1)), _max_f32(_abs_f32(x2), _abs_f32(x3))),
                            _max_f32(_max_f32(_abs_f32(x4), _abs_f32(x5)), _max_f32(_abs_f32(x6), _abs_f32(x7))),
                        )
                    am = _max_f32(am, _shfl_bfly_f32(am, Int32(8)))
                    am = _max_f32(am, _shfl_bfly_f32(am, Int32(4)))
                    am = _max_f32(am, _shfl_bfly_f32(am, Int32(2)))
                    am = _max_f32(am, _shfl_bfly_f32(am, Int32(1)))
                    if v_idx < self.v4_lat_bf16:
                        amax = _max_f32(am, Float32(1e-12))
                        sc = amax * Float32(1.0 / 448.0)
                        inv_s = _div_rn_f32(Float32(448.0), amax)
                        q0 = _f32x4_to_e4m3x4(x0 * inv_s, x1 * inv_s, x2 * inv_s, x3 * inv_s)
                        q1 = _f32x4_to_e4m3x4(x4 * inv_s, x5 * inv_s, x6 * inv_s, x7 * inv_s)
                        _st_u32x2(dst_xq_row + Int64(v_idx) * Int64(8), q0, q1)
                        smem_w[v_idx * Int32(2)] = _u32_as_i32(_sanitize_fp8w(q0))
                        smem_w[v_idx * Int32(2) + Int32(1)] = _u32_as_i32(_sanitize_fp8w(q1))
                        if half_lane == 0:
                            blk = v_idx >> Int32(4)
                            _st_f32(dst_sx_ptr + (Int64(blk) * tot64 + dst_r) * Int64(4), sc)
                            smem_w[self.l_quads + blk] = _u32_as_i32(_sanitize_fp8w(_f32_to_u32(sc)))
                if tid < self.topk:
                    vid = _ld_u32(src_ids_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                    vw = _ld_u32(src_w_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                    _st_u32(dst_ids_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vid)
                    _st_u32(dst_w_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vw)
                    smem_w[self.l_quads + self.nb + tid] = _u32_as_i32(_sanitize_fp8w(vid))
                    smem_w[self.l_quads + self.nb + self.topk + tid] = _u32_as_i32(_sanitize_fp8w(vw))
                if cutlass.const_expr(self.pad_words > 0):
                    if tid < self.pad_words:
                        smem_w[self.used_words + tid] = Int32(0)
                cute.arch.sync_threads()

                mc_row = mc_own + r64 * Int64(self.row_bytes)
                for iv_it in cutlass.range_constexpr(self.iters_v4):
                    iv = tid + iv_it * self.threads
                    if iv < self.v4_row:
                        b = iv * Int32(4)
                        _multimem_st_v4_u32(
                            mc_row + Int64(iv) * Int64(16),
                            _i32_as_u32(smem_w[b]),
                            _i32_as_u32(smem_w[b + Int32(1)]),
                            _i32_as_u32(smem_w[b + Int32(2)]),
                            _i32_as_u32(smem_w[b + Int32(3)]),
                        )
                cute.arch.sync_threads()
                r = r + nprog

        # Step 2: Flat-parallel poll across ALL remote peer rows (eliminates 7-peer serialization)
        sz_t = (s0, s1, s2, s3, s4, s5, s6, s7)
        off_t = (o0, o1, o2, o3, o4, o5, o6, o7)
        total_remote = total_m - my_m
        idx = pid
        while idx < total_remote:
            dst_r = idx + (my_m if idx >= my_o else Int32(0))
            q = Int32(0)
            o_q = Int32(0)
            for k in cutlass.range_constexpr(self.world):
                if dst_r >= off_t[k] and sz_t[k] > Int32(0):
                    q = Int32(k)
                    o_q = off_t[k]
            rr = dst_r - o_q
            uc_row = (
                uc_slot
                + Int64(q) * Int64(self.rank_stride)
                + Int64(rr) * Int64(self.row_bytes)
            )
            dst_xq_row = dst_xq_ptr + Int64(dst_r) * Int64(self.latent)
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    paddr = uc_row + Int64(iv) * Int64(16)
                    p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                    while _clean4_fp8w(p0, p1, p2, p3) == Int32(0):
                        p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                    if iv < self.v4_fp8:
                        _st_u32x4(dst_xq_row + Int64(iv) * Int64(16), p0, p1, p2, p3)
                    else:
                        mb = (iv - self.v4_fp8) * Int32(4)
                        smem_meta[mb] = _u32_as_i32(p0)
                        smem_meta[mb + Int32(1)] = _u32_as_i32(p1)
                        smem_meta[mb + Int32(2)] = _u32_as_i32(p2)
                        smem_meta[mb + Int32(3)] = _u32_as_i32(p3)
            cute.arch.sync_threads()
            if tid < self.nb:
                _st_f32(
                    dst_sx_ptr + (Int64(tid) * tot64 + Int64(dst_r)) * Int64(4),
                    _u32_to_f32(_i32_as_u32(smem_meta[tid])),
                )
            elif tid < self.nb + self.topk:
                k_i = tid - self.nb
                _st_u32(
                    dst_ids_ptr + (Int64(dst_r) * Int64(self.topk) + Int64(k_i)) * Int64(4),
                    _i32_as_u32(smem_meta[tid]),
                )
            elif tid < self.nb + Int32(2) * self.topk:
                k_i = tid - self.nb - self.topk
                _st_u32(
                    dst_w_ptr + (Int64(dst_r) * Int64(self.topk) + Int64(k_i)) * Int64(4),
                    _i32_as_u32(smem_meta[tid]),
                )
            cute.arch.sync_threads()
            idx = idx + nprog

        if pid == Int32(0) and tid == Int32(0):
            for q in cutlass.range_constexpr(self.world):
                if q != rank and sz_t[q] == Int32(0):
                    hb_addr = (
                        uc_slot
                        + Int64(q) * Int64(self.rank_stride)
                        + Int64(self.hb_off)
                    )
                    h0, h1, h2, h3 = _ld_acquire_sys_v4_u32(hb_addr)
                    while _clean4_fp8w(h0, h1, h2, h3) == Int32(0):
                        h0, h1, h2, h3 = _ld_acquire_sys_v4_u32(hb_addr)

        # Step 3: Flat-parallel tail self-clean across all consumed peer rows + heartbeats + release
        idx = pid
        while idx < total_remote:
            dst_r = idx + (my_m if idx >= my_o else Int32(0))
            q = Int32(0)
            o_q = Int32(0)
            for k in cutlass.range_constexpr(self.world):
                if dst_r >= off_t[k] and sz_t[k] > Int32(0):
                    q = Int32(k)
                    o_q = off_t[k]
            rr = dst_r - o_q
            uc_row = (
                uc_slot
                + Int64(q) * Int64(self.rank_stride)
                + Int64(rr) * Int64(self.row_bytes)
            )
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    _st_relaxed_gpu_v4_u32(
                        uc_row + Int64(iv) * Int64(16), sent, sent, sent, sent
                    )
            idx = idx + nprog

        if pid == Int32(0) and tid == Int32(0):
            for q in cutlass.range_constexpr(self.world):
                if q != rank and sz_t[q] == Int32(0):
                    uc_q = uc_slot + Int64(q) * Int64(self.rank_stride)
                    _st_relaxed_gpu_v4_u32(
                        uc_q + Int64(self.hb_off), sent, sent, sent, sent
                    )
        cute.arch.sync_threads()
        if tid == 0:
            old = _atom_add_acq_rel_i32(state_ptr + Int64(4), Int32(1))
            if old == nprog - Int32(1):
                _st_relaxed_gpu_i32(state_ptr + Int64(4), Int32(0))
                _st_release_gpu_i32(state_ptr, step + Int32(1))
                if cutlass.const_expr(self.use_pdl):
                    _gdc_launch_dependents()


class DepNvlsAgRaggedFp8PushSm90Kernel:
    """Phase 1 of split-barrier ragged NVLS DEP FP8 AG: inline 1x128 quant + 1-hop multicast push."""

    def __init__(
        self,
        latent: int,
        topk: int,
        row_stride: int,
        rank_stride: int,
        slot_stride: int,
    ):
        v4_fp8, nb, meta_words, v4_row, row_bytes = _dep_ag_row_layout(latent, topk)
        assert row_stride >= row_bytes and row_stride % 16 == 0
        self.latent = latent
        self.topk = topk
        self.v4_lat_bf16 = latent // 8
        self.l_quads = latent // 4
        self.v4_fp8 = v4_fp8
        self.nb = nb
        self.meta_words = meta_words
        self.v4_row = v4_row
        self.row_bytes = row_stride
        self.used_words = self.l_quads + meta_words
        self.pad_words = v4_row * 4 - self.used_words
        self.rank_stride = rank_stride
        self.slot_stride = slot_stride
        self.threads = 128
        self.iters_bf = (self.v4_lat_bf16 + self.threads - 1) // self.threads
        self.iters_v4 = (self.v4_row + self.threads - 1) // self.threads

    @cute.jit
    def __call__(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_xq_ptr: Int64,
        dst_sx_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        state_ptr: Int64,
        my_m: Int32,
        my_o: Int32,
        total_m: Int32,
        rank: Int32,
        nprog: Int32,
        stream,
    ):
        self.kernel(
            src_lat_ptr, src_ids_ptr, src_w_ptr,
            dst_xq_ptr, dst_sx_ptr, dst_ids_ptr, dst_w_ptr,
            mc_ptr, state_ptr, my_m, my_o, total_m, rank, nprog,
        ).launch(
            grid=(nprog, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=False,
        )

    @cute.kernel
    def kernel(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_xq_ptr: Int64,
        dst_sx_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        state_ptr: Int64,
        my_m: Int32,
        my_o: Int32,
        total_m: Int32,
        rank: Int32,
        nprog: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        smem_w = smem.allocate_tensor(Int32, cute.make_layout(self.v4_row * 4), byte_alignment=16)
        slot_s = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)

        if tid == 0:
            slot_s[0] = _ld_acquire_gpu_i32(state_ptr)
        cute.arch.sync_threads()
        step = slot_s[0]
        slot = step & Int32(_NUM_SLOTS - 1)
        slot_off = Int64(slot) * Int64(self.slot_stride)
        mc_own = mc_ptr + slot_off + Int64(rank) * Int64(self.rank_stride)
        half_lane = tid & Int32(15)
        my_o64 = Int64(my_o)
        tot64 = Int64(total_m)

        r = pid
        while r < my_m:
            r64 = Int64(r)
            dst_r = my_o64 + r64
            src_row = src_lat_ptr + r64 * Int64(self.latent * 2)
            dst_xq_row = dst_xq_ptr + dst_r * Int64(self.latent)
            for it in cutlass.range_constexpr(self.iters_bf):
                v_idx = tid + it * self.threads
                x0 = Float32(0.0)
                x1 = Float32(0.0)
                x2 = Float32(0.0)
                x3 = Float32(0.0)
                x4 = Float32(0.0)
                x5 = Float32(0.0)
                x6 = Float32(0.0)
                x7 = Float32(0.0)
                am = Float32(0.0)
                if v_idx < self.v4_lat_bf16:
                    u0, u1, u2, u3 = _ld_u32x4(src_row + Int64(v_idx) * Int64(16))
                    x0, x1 = _bf16x2_to_f32x2(u0)
                    x2, x3 = _bf16x2_to_f32x2(u1)
                    x4, x5 = _bf16x2_to_f32x2(u2)
                    x6, x7 = _bf16x2_to_f32x2(u3)
                    am = _max_f32(
                        _max_f32(_max_f32(_abs_f32(x0), _abs_f32(x1)), _max_f32(_abs_f32(x2), _abs_f32(x3))),
                        _max_f32(_max_f32(_abs_f32(x4), _abs_f32(x5)), _max_f32(_abs_f32(x6), _abs_f32(x7))),
                    )
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(8)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(4)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(2)))
                am = _max_f32(am, _shfl_bfly_f32(am, Int32(1)))
                if v_idx < self.v4_lat_bf16:
                    amax = _max_f32(am, Float32(1e-12))
                    sc = amax * Float32(1.0 / 448.0)
                    inv_s = _div_rn_f32(Float32(448.0), amax)
                    q0 = _f32x4_to_e4m3x4(x0 * inv_s, x1 * inv_s, x2 * inv_s, x3 * inv_s)
                    q1 = _f32x4_to_e4m3x4(x4 * inv_s, x5 * inv_s, x6 * inv_s, x7 * inv_s)
                    _st_u32x2(dst_xq_row + Int64(v_idx) * Int64(8), q0, q1)
                    smem_w[v_idx * Int32(2)] = _u32_as_i32(_sanitize_fp8w(q0))
                    smem_w[v_idx * Int32(2) + Int32(1)] = _u32_as_i32(_sanitize_fp8w(q1))
                    if half_lane == 0:
                        blk = v_idx >> Int32(4)
                        _st_f32(dst_sx_ptr + (Int64(blk) * tot64 + dst_r) * Int64(4), sc)
                        smem_w[self.l_quads + blk] = _u32_as_i32(_sanitize_fp8w(_f32_to_u32(sc)))
            if tid < self.topk:
                vid = _ld_u32(src_ids_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                vw = _ld_u32(src_w_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                _st_u32(dst_ids_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vid)
                _st_u32(dst_w_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vw)
                smem_w[self.l_quads + self.nb + tid] = _u32_as_i32(_sanitize_fp8w(vid))
                smem_w[self.l_quads + self.nb + self.topk + tid] = _u32_as_i32(_sanitize_fp8w(vw))
            if cutlass.const_expr(self.pad_words > 0):
                if tid < self.pad_words:
                    smem_w[self.used_words + tid] = Int32(0)
            cute.arch.sync_threads()

            mc_row = mc_own + r64 * Int64(self.row_bytes)
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    b = iv * Int32(4)
                    _multimem_st_v4_u32(
                        mc_row + Int64(iv) * Int64(16),
                        _i32_as_u32(smem_w[b]),
                        _i32_as_u32(smem_w[b + Int32(1)]),
                        _i32_as_u32(smem_w[b + Int32(2)]),
                        _i32_as_u32(smem_w[b + Int32(3)]),
                    )
            cute.arch.sync_threads()
            r = r + nprog


class DepNvlsAgRaggedFp8PullSm90Kernel:
    """Phase 3 of split-barrier ragged NVLS DEP FP8 AG: barrier-free unpack + sentinel clean + step advance."""

    def __init__(
        self,
        world: int,
        latent: int,
        topk: int,
        row_stride: int,
        rank_stride: int,
        slot_stride: int,
    ):
        v4_fp8, nb, meta_words, v4_row, row_bytes = _dep_ag_row_layout(latent, topk)
        assert row_stride >= row_bytes and row_stride % 16 == 0
        self.world = world
        self.latent = latent
        self.topk = topk
        self.v4_fp8 = v4_fp8
        self.nb = nb
        self.v4_meta = v4_row - v4_fp8
        self.v4_row = v4_row
        self.row_bytes = row_stride
        self.rank_stride = rank_stride
        self.slot_stride = slot_stride
        self.threads = 128
        self.iters_v4 = (self.v4_row + self.threads - 1) // self.threads

    @cute.jit
    def __call__(
        self,
        dst_xq_ptr: Int64,
        dst_sx_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        s0: Int32, s1: Int32, s2: Int32, s3: Int32, s4: Int32, s5: Int32, s6: Int32, s7: Int32,
        o0: Int32, o1: Int32, o2: Int32, o3: Int32, o4: Int32, o5: Int32, o6: Int32, o7: Int32,
        my_m: Int32,
        my_o: Int32,
        total_m: Int32,
        nprog: Int32,
        stream,
    ):
        self.kernel(
            dst_xq_ptr, dst_sx_ptr, dst_ids_ptr, dst_w_ptr,
            uc_ptr, state_ptr,
            s0, s1, s2, s3, s4, s5, s6, s7,
            o0, o1, o2, o3, o4, o5, o6, o7,
            my_m, my_o, total_m, nprog,
        ).launch(
            grid=(nprog, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=False,
        )

    @cute.kernel
    def kernel(
        self,
        dst_xq_ptr: Int64,
        dst_sx_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        s0: Int32, s1: Int32, s2: Int32, s3: Int32, s4: Int32, s5: Int32, s6: Int32, s7: Int32,
        o0: Int32, o1: Int32, o2: Int32, o3: Int32, o4: Int32, o5: Int32, o6: Int32, o7: Int32,
        my_m: Int32,
        my_o: Int32,
        total_m: Int32,
        nprog: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        smem_meta = smem.allocate_tensor(Int32, cute.make_layout(self.v4_meta * 4), byte_alignment=16)
        slot_s = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)

        if tid == 0:
            slot_s[0] = _ld_acquire_gpu_i32(state_ptr)
        cute.arch.sync_threads()
        step = slot_s[0]
        slot = step & Int32(_NUM_SLOTS - 1)
        uc_slot = uc_ptr + Int64(slot) * Int64(self.slot_stride)
        sent = Uint32(_SENT_FP8W)
        tot64 = Int64(total_m)

        sz_t = (s0, s1, s2, s3, s4, s5, s6, s7)
        off_t = (o0, o1, o2, o3, o4, o5, o6, o7)
        total_remote = total_m - my_m
        idx = pid
        while idx < total_remote:
            dst_r = idx + (my_m if idx >= my_o else Int32(0))
            q = Int32(0)
            o_q = Int32(0)
            for k in cutlass.range_constexpr(self.world):
                if dst_r >= off_t[k] and sz_t[k] > Int32(0):
                    q = Int32(k)
                    o_q = off_t[k]
            rr = dst_r - o_q
            uc_row = (
                uc_slot
                + Int64(q) * Int64(self.rank_stride)
                + Int64(rr) * Int64(self.row_bytes)
            )
            dst_xq_row = dst_xq_ptr + Int64(dst_r) * Int64(self.latent)
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    paddr = uc_row + Int64(iv) * Int64(16)
                    p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                    if iv < self.v4_fp8:
                        _st_u32x4(dst_xq_row + Int64(iv) * Int64(16), p0, p1, p2, p3)
                    else:
                        mb = (iv - self.v4_fp8) * Int32(4)
                        smem_meta[mb] = _u32_as_i32(p0)
                        smem_meta[mb + Int32(1)] = _u32_as_i32(p1)
                        smem_meta[mb + Int32(2)] = _u32_as_i32(p2)
                        smem_meta[mb + Int32(3)] = _u32_as_i32(p3)
                    _st_relaxed_gpu_v4_u32(paddr, sent, sent, sent, sent)
            cute.arch.sync_threads()
            if tid < self.nb:
                _st_f32(
                    dst_sx_ptr + (Int64(tid) * tot64 + Int64(dst_r)) * Int64(4),
                    _u32_to_f32(_i32_as_u32(smem_meta[tid])),
                )
            elif tid < self.nb + self.topk:
                k_i = tid - self.nb
                _st_u32(
                    dst_ids_ptr + (Int64(dst_r) * Int64(self.topk) + Int64(k_i)) * Int64(4),
                    _i32_as_u32(smem_meta[tid]),
                )
            elif tid < self.nb + Int32(2) * self.topk:
                k_i = tid - self.nb - self.topk
                _st_u32(
                    dst_w_ptr + (Int64(dst_r) * Int64(self.topk) + Int64(k_i)) * Int64(4),
                    _i32_as_u32(smem_meta[tid]),
                )
            cute.arch.sync_threads()
            idx = idx + nprog

        if tid == 0:
            old = _atom_add_acq_rel_i32(state_ptr + Int64(4), Int32(1))
            if old == nprog - Int32(1):
                _st_relaxed_gpu_i32(state_ptr + Int64(4), Int32(0))
                _st_release_gpu_i32(state_ptr, step + Int32(1))


class DepNvlsAgBf16Sm90Kernel:
    """Uniform 1-hop NVLS DEP BF16-wire packed AllGather with zero-SMEM data push and tail self-clean."""

    def __init__(
        self,
        world: int,
        latent: int,
        topk: int,
        row_stride: int,
        rank_stride: int,
        slot_stride: int,
        use_pdl: bool,
    ):
        v4_bf16, meta_words, v4_meta, v4_row, row_bytes = _dep_ag_bf16_row_layout(latent, topk)
        assert row_stride >= row_bytes and row_stride % 16 == 0
        self.world = world
        self.latent = latent
        self.topk = topk
        self.v4_bf16 = v4_bf16
        self.meta_words = meta_words
        self.v4_meta = v4_meta
        self.v4_row = v4_row
        self.pad_words = v4_meta * 4 - meta_words
        self.row_bytes = row_stride
        self.rank_stride = rank_stride
        self.slot_stride = slot_stride
        self.use_pdl = use_pdl
        self.threads = 128
        self.iters_bf = (self.v4_bf16 + self.threads - 1) // self.threads
        self.iters_v4 = (self.v4_row + self.threads - 1) // self.threads

    @cute.jit
    def __call__(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_lat_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        rank: Int32,
        nprog: Int32,
        stream,
    ):
        self.kernel(
            src_lat_ptr,
            src_ids_ptr,
            src_w_ptr,
            dst_lat_ptr,
            dst_ids_ptr,
            dst_w_ptr,
            mc_ptr,
            uc_ptr,
            state_ptr,
            m_rows,
            rank,
            nprog,
        ).launch(
            grid=(nprog, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_lat_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        m_rows: Int32,
        rank: Int32,
        nprog: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        smem_meta = smem.allocate_tensor(Int32, cute.make_layout(self.v4_meta * 4), byte_alignment=16)
        slot_s = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()

        if tid == 0:
            slot_s[0] = _ld_acquire_gpu_i32(state_ptr)
        cute.arch.sync_threads()
        step = slot_s[0]
        slot = step & Int32(_NUM_SLOTS - 1)
        slot_off = Int64(slot) * Int64(self.slot_stride)
        mc_own = mc_ptr + slot_off + Int64(rank) * Int64(self.rank_stride)
        uc_slot = uc_ptr + slot_off
        sent = Uint32(_SENT_FP8W)
        my_o64 = Int64(rank) * Int64(m_rows)

        # Step 1: Local copy + zero-SMEM 1-hop NVSwitch3 multicast push of own rows
        r = pid
        while r < m_rows:
            r64 = Int64(r)
            dst_r = my_o64 + r64
            src_row = src_lat_ptr + r64 * Int64(self.latent * 2)
            dst_row = dst_lat_ptr + dst_r * Int64(self.latent * 2)
            mc_row = mc_own + r64 * Int64(self.row_bytes)
            for it in cutlass.range_constexpr(self.iters_bf):
                iv = tid + it * self.threads
                if iv < self.v4_bf16:
                    u0, u1, u2, u3 = _ld_u32x4(src_row + Int64(iv) * Int64(16))
                    _st_u32x4(dst_row + Int64(iv) * Int64(16), u0, u1, u2, u3)
                    _multimem_st_v4_u32(
                        mc_row + Int64(iv) * Int64(16),
                        _sanitize_fp8w(u0),
                        _sanitize_fp8w(u1),
                        _sanitize_fp8w(u2),
                        _sanitize_fp8w(u3),
                    )
            if tid < self.topk:
                vid = _ld_u32(src_ids_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                vw = _ld_u32(src_w_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                _st_u32(dst_ids_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vid)
                _st_u32(dst_w_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vw)
                smem_meta[tid] = _u32_as_i32(_sanitize_fp8w(vid))
                smem_meta[self.topk + tid] = _u32_as_i32(_sanitize_fp8w(vw))
            if cutlass.const_expr(self.pad_words > 0):
                if tid < self.pad_words:
                    smem_meta[self.meta_words + tid] = Int32(0)
            cute.arch.sync_threads()
            if tid < self.v4_meta:
                b = tid * Int32(4)
                _multimem_st_v4_u32(
                    mc_row + Int64(self.v4_bf16 + tid) * Int64(16),
                    _i32_as_u32(smem_meta[b]),
                    _i32_as_u32(smem_meta[b + Int32(1)]),
                    _i32_as_u32(smem_meta[b + Int32(2)]),
                    _i32_as_u32(smem_meta[b + Int32(3)]),
                )
            cute.arch.sync_threads()
            r = r + nprog

        # Step 2: Flat-parallel poll of all remote peer rows
        total_remote = Int32(self.world - 1) * m_rows
        idx = pid
        while idx < total_remote:
            p_idx = idx // m_rows
            rr = idx - p_idx * m_rows
            q = p_idx + (Int32(1) if p_idx >= rank else Int32(0))
            dst_r = Int64(q) * Int64(m_rows) + Int64(rr)
            uc_row = uc_slot + Int64(q) * Int64(self.rank_stride) + Int64(rr) * Int64(self.row_bytes)
            dst_row = dst_lat_ptr + dst_r * Int64(self.latent * 2)
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    paddr = uc_row + Int64(iv) * Int64(16)
                    p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                    while _clean4_fp8w(p0, p1, p2, p3) == Int32(0):
                        p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                    if iv < self.v4_bf16:
                        _st_u32x4(dst_row + Int64(iv) * Int64(16), p0, p1, p2, p3)
                    else:
                        mb = (iv - self.v4_bf16) * Int32(4)
                        smem_meta[mb] = _u32_as_i32(p0)
                        smem_meta[mb + Int32(1)] = _u32_as_i32(p1)
                        smem_meta[mb + Int32(2)] = _u32_as_i32(p2)
                        smem_meta[mb + Int32(3)] = _u32_as_i32(p3)
            cute.arch.sync_threads()
            if tid < self.topk:
                _st_u32(
                    dst_ids_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4),
                    _i32_as_u32(smem_meta[tid]),
                )
                _st_u32(
                    dst_w_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4),
                    _i32_as_u32(smem_meta[self.topk + tid]),
                )
            cute.arch.sync_threads()
            idx = idx + nprog

        # Step 3: Flat-parallel tail self-clean + ring release + PDL
        idx = pid
        while idx < total_remote:
            p_idx = idx // m_rows
            rr = idx - p_idx * m_rows
            q = p_idx + (Int32(1) if p_idx >= rank else Int32(0))
            uc_row = uc_slot + Int64(q) * Int64(self.rank_stride) + Int64(rr) * Int64(self.row_bytes)
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    _st_relaxed_gpu_v4_u32(uc_row + Int64(iv) * Int64(16), sent, sent, sent, sent)
            idx = idx + nprog
        cute.arch.sync_threads()
        if tid == 0:
            old = _atom_add_acq_rel_i32(state_ptr + Int64(4), Int32(1))
            if old == nprog - Int32(1):
                _st_relaxed_gpu_i32(state_ptr + Int64(4), Int32(0))
                _st_release_gpu_i32(state_ptr, step + Int32(1))
                if cutlass.const_expr(self.use_pdl):
                    _gdc_launch_dependents()


class DepNvlsAgRaggedBf16Sm90Kernel:
    """Ragged 1-hop NVLS DEP BF16-wire packed AllGather (with zero-row heartbeat safety)."""

    def __init__(
        self,
        world: int,
        latent: int,
        topk: int,
        max_rows: int,
        row_stride: int,
        rank_stride: int,
        slot_stride: int,
        use_pdl: bool,
    ):
        v4_bf16, meta_words, v4_meta, v4_row, row_bytes = _dep_ag_bf16_row_layout(latent, topk)
        assert row_stride >= row_bytes and row_stride % 16 == 0
        self.world = world
        self.latent = latent
        self.topk = topk
        self.max_rows = max_rows
        self.hb_off = max_rows * row_stride
        self.v4_bf16 = v4_bf16
        self.meta_words = meta_words
        self.v4_meta = v4_meta
        self.v4_row = v4_row
        self.pad_words = v4_meta * 4 - meta_words
        self.row_bytes = row_stride
        self.rank_stride = rank_stride
        self.slot_stride = slot_stride
        self.use_pdl = use_pdl
        self.threads = 128
        self.iters_bf = (self.v4_bf16 + self.threads - 1) // self.threads
        self.iters_v4 = (self.v4_row + self.threads - 1) // self.threads

    @cute.jit
    def __call__(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_lat_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        s0: Int32, s1: Int32, s2: Int32, s3: Int32, s4: Int32, s5: Int32, s6: Int32, s7: Int32,
        o0: Int32, o1: Int32, o2: Int32, o3: Int32, o4: Int32, o5: Int32, o6: Int32, o7: Int32,
        my_m: Int32,
        my_o: Int32,
        total_m: Int32,
        rank: Int32,
        nprog: Int32,
        stream,
    ):
        self.kernel(
            src_lat_ptr, src_ids_ptr, src_w_ptr,
            dst_lat_ptr, dst_ids_ptr, dst_w_ptr,
            mc_ptr, uc_ptr, state_ptr,
            s0, s1, s2, s3, s4, s5, s6, s7,
            o0, o1, o2, o3, o4, o5, o6, o7,
            my_m, my_o, total_m, rank, nprog,
        ).launch(
            grid=(nprog, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        src_lat_ptr: Int64,
        src_ids_ptr: Int64,
        src_w_ptr: Int64,
        dst_lat_ptr: Int64,
        dst_ids_ptr: Int64,
        dst_w_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        s0: Int32, s1: Int32, s2: Int32, s3: Int32, s4: Int32, s5: Int32, s6: Int32, s7: Int32,
        o0: Int32, o1: Int32, o2: Int32, o3: Int32, o4: Int32, o5: Int32, o6: Int32, o7: Int32,
        my_m: Int32,
        my_o: Int32,
        total_m: Int32,
        rank: Int32,
        nprog: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        smem_meta = smem.allocate_tensor(Int32, cute.make_layout(self.v4_meta * 4), byte_alignment=16)
        slot_s = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()

        if tid == 0:
            slot_s[0] = _ld_acquire_gpu_i32(state_ptr)
        cute.arch.sync_threads()
        step = slot_s[0]
        slot = step & Int32(_NUM_SLOTS - 1)
        slot_off = Int64(slot) * Int64(self.slot_stride)
        mc_own = mc_ptr + slot_off + Int64(rank) * Int64(self.rank_stride)
        uc_slot = uc_ptr + slot_off
        sent = Uint32(_SENT_FP8W)
        my_o64 = Int64(my_o)

        # Step 1: Local copy + zero-SMEM 1-hop NVSwitch3 multicast push (or zero-row heartbeat)
        if my_m == Int32(0):
            if pid == Int32(0) and tid == Int32(0):
                _multimem_st_v4_u32(
                    mc_own + Int64(self.hb_off), Uint32(1), Uint32(1), Uint32(1), Uint32(1)
                )
        else:
            r = pid
            while r < my_m:
                r64 = Int64(r)
                dst_r = my_o64 + r64
                src_row = src_lat_ptr + r64 * Int64(self.latent * 2)
                dst_row = dst_lat_ptr + dst_r * Int64(self.latent * 2)
                mc_row = mc_own + r64 * Int64(self.row_bytes)
                for it in cutlass.range_constexpr(self.iters_bf):
                    iv = tid + it * self.threads
                    if iv < self.v4_bf16:
                        u0, u1, u2, u3 = _ld_u32x4(src_row + Int64(iv) * Int64(16))
                        _st_u32x4(dst_row + Int64(iv) * Int64(16), u0, u1, u2, u3)
                        _multimem_st_v4_u32(
                            mc_row + Int64(iv) * Int64(16),
                            _sanitize_fp8w(u0),
                            _sanitize_fp8w(u1),
                            _sanitize_fp8w(u2),
                            _sanitize_fp8w(u3),
                        )
                if tid < self.topk:
                    vid = _ld_u32(src_ids_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                    vw = _ld_u32(src_w_ptr + (r64 * Int64(self.topk) + Int64(tid)) * Int64(4))
                    _st_u32(dst_ids_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vid)
                    _st_u32(dst_w_ptr + (dst_r * Int64(self.topk) + Int64(tid)) * Int64(4), vw)
                    smem_meta[tid] = _u32_as_i32(_sanitize_fp8w(vid))
                    smem_meta[self.topk + tid] = _u32_as_i32(_sanitize_fp8w(vw))
                if cutlass.const_expr(self.pad_words > 0):
                    if tid < self.pad_words:
                        smem_meta[self.meta_words + tid] = Int32(0)
                cute.arch.sync_threads()
                if tid < self.v4_meta:
                    b = tid * Int32(4)
                    _multimem_st_v4_u32(
                        mc_row + Int64(self.v4_bf16 + tid) * Int64(16),
                        _i32_as_u32(smem_meta[b]),
                        _i32_as_u32(smem_meta[b + Int32(1)]),
                        _i32_as_u32(smem_meta[b + Int32(2)]),
                        _i32_as_u32(smem_meta[b + Int32(3)]),
                    )
                cute.arch.sync_threads()
                r = r + nprog

        # Step 2: Flat-parallel poll across ALL remote peer rows
        sz_t = (s0, s1, s2, s3, s4, s5, s6, s7)
        off_t = (o0, o1, o2, o3, o4, o5, o6, o7)
        total_remote = total_m - my_m
        idx = pid
        while idx < total_remote:
            dst_r = idx + (my_m if idx >= my_o else Int32(0))
            q = Int32(0)
            o_q = Int32(0)
            for k in cutlass.range_constexpr(self.world):
                if dst_r >= off_t[k] and sz_t[k] > Int32(0):
                    q = Int32(k)
                    o_q = off_t[k]
            rr = dst_r - o_q
            uc_row = (
                uc_slot
                + Int64(q) * Int64(self.rank_stride)
                + Int64(rr) * Int64(self.row_bytes)
            )
            dst_row = dst_lat_ptr + Int64(dst_r) * Int64(self.latent * 2)
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    paddr = uc_row + Int64(iv) * Int64(16)
                    p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                    while _clean4_fp8w(p0, p1, p2, p3) == Int32(0):
                        p0, p1, p2, p3 = _ld_acquire_sys_v4_u32(paddr)
                    if iv < self.v4_bf16:
                        _st_u32x4(dst_row + Int64(iv) * Int64(16), p0, p1, p2, p3)
                    else:
                        mb = (iv - self.v4_bf16) * Int32(4)
                        smem_meta[mb] = _u32_as_i32(p0)
                        smem_meta[mb + Int32(1)] = _u32_as_i32(p1)
                        smem_meta[mb + Int32(2)] = _u32_as_i32(p2)
                        smem_meta[mb + Int32(3)] = _u32_as_i32(p3)
            cute.arch.sync_threads()
            if tid < self.topk:
                _st_u32(
                    dst_ids_ptr + (Int64(dst_r) * Int64(self.topk) + Int64(tid)) * Int64(4),
                    _i32_as_u32(smem_meta[tid]),
                )
                _st_u32(
                    dst_w_ptr + (Int64(dst_r) * Int64(self.topk) + Int64(tid)) * Int64(4),
                    _i32_as_u32(smem_meta[self.topk + tid]),
                )
            cute.arch.sync_threads()
            idx = idx + nprog

        if pid == Int32(0) and tid == Int32(0):
            for q in cutlass.range_constexpr(self.world):
                if q != rank and sz_t[q] == Int32(0):
                    hb_addr = (
                        uc_slot
                        + Int64(q) * Int64(self.rank_stride)
                        + Int64(self.hb_off)
                    )
                    h0, h1, h2, h3 = _ld_acquire_sys_v4_u32(hb_addr)
                    while _clean4_fp8w(h0, h1, h2, h3) == Int32(0):
                        h0, h1, h2, h3 = _ld_acquire_sys_v4_u32(hb_addr)

        # Step 3: Flat-parallel tail self-clean across all consumed peer rows + heartbeats + release
        idx = pid
        while idx < total_remote:
            dst_r = idx + (my_m if idx >= my_o else Int32(0))
            q = Int32(0)
            o_q = Int32(0)
            for k in cutlass.range_constexpr(self.world):
                if dst_r >= off_t[k] and sz_t[k] > Int32(0):
                    q = Int32(k)
                    o_q = off_t[k]
            rr = dst_r - o_q
            uc_row = (
                uc_slot
                + Int64(q) * Int64(self.rank_stride)
                + Int64(rr) * Int64(self.row_bytes)
            )
            for iv_it in cutlass.range_constexpr(self.iters_v4):
                iv = tid + iv_it * self.threads
                if iv < self.v4_row:
                    _st_relaxed_gpu_v4_u32(
                        uc_row + Int64(iv) * Int64(16), sent, sent, sent, sent
                    )
            idx = idx + nprog

        if pid == Int32(0) and tid == Int32(0):
            for q in cutlass.range_constexpr(self.world):
                if q != rank and sz_t[q] == Int32(0):
                    uc_q = uc_slot + Int64(q) * Int64(self.rank_stride)
                    _st_relaxed_gpu_v4_u32(
                        uc_q + Int64(self.hb_off), sent, sent, sent, sent
                    )
        cute.arch.sync_threads()
        if tid == 0:
            old = _atom_add_acq_rel_i32(state_ptr + Int64(4), Int32(1))
            if old == nprog - Int32(1):
                _st_relaxed_gpu_i32(state_ptr + Int64(4), Int32(0))
                _st_release_gpu_i32(state_ptr, step + Int32(1))
                if cutlass.const_expr(self.use_pdl):
                    _gdc_launch_dependents()


@functools.cache
def _compile_dep_nvls_ag_fp8(
    world: int,
    latent: int,
    topk: int,
    row_stride: int,
    rank_stride: int,
    slot_stride: int,
    use_pdl: bool,
):
    from cuda.bindings import driver as _drv

    ker = DepNvlsAgFp8Sm90Kernel(world, latent, topk, row_stride, rank_stride, slot_stride, use_pdl)
    _set_prefix(ker, DepNvlsAgFp8Sm90Kernel)
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Int32(0), _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 10 + ("i32",) * 4)


@functools.cache
def _compile_dep_nvls_ag_ragged_fp8(
    world: int,
    latent: int,
    topk: int,
    max_rows: int,
    row_stride: int,
    rank_stride: int,
    slot_stride: int,
    use_pdl: bool,
):
    from cuda.bindings import driver as _drv

    ker = DepNvlsAgRaggedFp8Sm90Kernel(
        world, latent, topk, max_rows, row_stride, rank_stride, slot_stride, use_pdl
    )
    _set_prefix(ker, DepNvlsAgRaggedFp8Sm90Kernel)
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 10 + ("i32",) * 21)


@functools.cache
def _compile_dep_nvls_ag_ragged_fp8_push(
    latent: int,
    topk: int,
    row_stride: int,
    rank_stride: int,
    slot_stride: int,
):
    from cuda.bindings import driver as _drv

    ker = DepNvlsAgRaggedFp8PushSm90Kernel(latent, topk, row_stride, rank_stride, slot_stride)
    _set_prefix(ker, DepNvlsAgRaggedFp8PushSm90Kernel)
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 9 + ("i32",) * 5)


@functools.cache
def _compile_dep_nvls_ag_ragged_fp8_pull(
    world: int,
    latent: int,
    topk: int,
    row_stride: int,
    rank_stride: int,
    slot_stride: int,
):
    from cuda.bindings import driver as _drv

    ker = DepNvlsAgRaggedFp8PullSm90Kernel(
        world, latent, topk, row_stride, rank_stride, slot_stride
    )
    _set_prefix(ker, DepNvlsAgRaggedFp8PullSm90Kernel)
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        Int32(0), Int32(0), Int32(0), Int32(0), _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 6 + ("i32",) * 20)


@functools.cache
def _compile_dep_nvls_ag_bf16(
    world: int,
    latent: int,
    topk: int,
    row_stride: int,
    rank_stride: int,
    slot_stride: int,
    use_pdl: bool,
):
    from cuda.bindings import driver as _drv

    ker = DepNvlsAgBf16Sm90Kernel(
        world, latent, topk, row_stride, rank_stride, slot_stride, use_pdl
    )
    _set_prefix(ker, DepNvlsAgBf16Sm90Kernel)
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 9 + ("i32",) * 3)


@functools.cache
def _compile_dep_nvls_ag_ragged_bf16(
    world: int,
    latent: int,
    topk: int,
    max_rows: int,
    row_stride: int,
    rank_stride: int,
    slot_stride: int,
    use_pdl: bool,
):
    from cuda.bindings import driver as _drv

    ker = DepNvlsAgRaggedBf16Sm90Kernel(
        world, latent, topk, max_rows, row_stride, rank_stride, slot_stride, use_pdl
    )
    _set_prefix(ker, DepNvlsAgRaggedBf16Sm90Kernel)
    fn = cute.compile(
        ker,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 9 + ("i32",) * 21)


def build_dep_nvls_ag_sm90(
    mapping,
    latent: int,
    topk: int,
    *,
    max_rows: int = 192,
    device: torch.device | None = None,
) -> DepNvlsAgSm90 | None:
    """Allocate a 4-slot NVSwitch3 McastGPUBuffer for 1-hop DEP FP8/BF16-wire AllGather."""
    if not _NVLS_ENABLED or latent % 128 != 0:
        return None
    if mapping is None or mapping.tp_size <= 1 or mapping.tp_size > 8:
        return None
    if mapping.tp_size > mapping.gpus_per_node or mapping.is_multi_node():
        return None
    try:
        from tensorrt_llm._utils import mpi_comm
        from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer
    except Exception as exc:
        logger.warning("SM90 DEP NVLS import failed: %s", exc)
        return None

    dev = device or torch.device("cuda", torch.cuda.current_device())
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    world = int(mapping.tp_size)
    rank = int(mapping.tp_rank)

    _, _, meta_words, _, fp8_row_bytes = _dep_ag_row_layout(latent, topk)
    _, _, _, _, bf16_row_bytes = _dep_ag_bf16_row_layout(latent, topk)
    if meta_words > 128:
        return None
    row_bytes = max(fp8_row_bytes, bf16_row_bytes)
    rank_stride = (((max_rows + 1) * row_bytes) + 255) & ~255
    slot_stride = world * rank_stride
    bar_off = _NUM_SLOTS * slot_stride
    total_bytes = bar_off + 256
    alloc_bytes = ((total_bytes + (2 << 20) - 1) // (2 << 20)) * (2 << 20)

    try:
        base_comm = mpi_comm()
        if int(mapping.world_size) == world:
            tp_comm = base_comm
        else:
            tp_comm = base_comm.Split(color=int(mapping.tp_group[0]), key=rank)

        mcast = McastGPUBuffer(
            alloc_bytes,
            world,
            rank,
            dev_idx,
            False,
            tp_comm.py2f(),
        )
        uc_tensor = mcast.get_uc_buffer(rank, (alloc_bytes // 4,), torch.uint32, 0)
        mc_tensor = mcast.get_mc_buffer((alloc_bytes // 4,), torch.uint32, 0)
        uc_tensor[: bar_off // 4].fill_(_SENT_FP8W)
        uc_tensor[bar_off // 4 : (bar_off + 256) // 4].zero_()
        torch.cuda.synchronize(dev)
        tp_comm.Barrier()

        state = torch.zeros(2, dtype=torch.int32, device=dev)
        bar_state = torch.zeros(1, dtype=torch.int32, device=dev)
        return DepNvlsAgSm90(
            rank=rank,
            world=world,
            max_rows=max_rows,
            latent=latent,
            topk=topk,
            row_bytes=row_bytes,
            rank_stride=rank_stride,
            slot_stride=slot_stride,
            bar_off=bar_off,
            mcast_buf=mcast,
            uc_tensor=uc_tensor,
            mc_tensor=mc_tensor,
            mc_ptr=int(mc_tensor.data_ptr()),
            uc_ptr=int(uc_tensor.data_ptr()),
            state=state,
            bar_state=bar_state,
        )
    except Exception as exc:
        logger.warning("SM90 DEP NVLS McastGPUBuffer init failed: %s", exc)
        return None


def _dep_nvls_programs(dev: torch.device, max_m: int, world: int, overlapped: bool) -> int:
    if overlapped:
        return min(32 if max_m <= 1024 else 64, max(1, max_m * (world - 1)))
    sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return min(min(sms, 132), max(1, max_m * (world - 1)))


def warmup_dep_nvls_ag_sm90(nvls: DepNvlsAgSm90 | None) -> None:
    """Pre-compile uniform and ragged NVLS DEP FP8/BF16 AG kernels before CUDA Graph capture."""
    if nvls is None:
        return
    _compile_dep_nvls_ag_fp8(
        nvls.world,
        nvls.latent,
        nvls.topk,
        nvls.row_bytes,
        nvls.rank_stride,
        nvls.slot_stride,
        _PDL_ENABLED,
    )
    _compile_dep_nvls_ag_ragged_fp8(
        nvls.world,
        nvls.latent,
        nvls.topk,
        nvls.max_rows,
        nvls.row_bytes,
        nvls.rank_stride,
        nvls.slot_stride,
        _PDL_ENABLED,
    )
    if _NVLS_AG_SPLIT_BAR_ENABLED:
        _compile_dep_nvls_bar(nvls.world, nvls.bar_off)
        _compile_dep_nvls_ag_ragged_fp8_push(
            nvls.latent,
            nvls.topk,
            nvls.row_bytes,
            nvls.rank_stride,
            nvls.slot_stride,
        )
        _compile_dep_nvls_ag_ragged_fp8_pull(
            nvls.world,
            nvls.latent,
            nvls.topk,
            nvls.row_bytes,
            nvls.rank_stride,
            nvls.slot_stride,
        )
    _compile_dep_nvls_ag_bf16(
        nvls.world,
        nvls.latent,
        nvls.topk,
        nvls.row_bytes,
        nvls.rank_stride,
        nvls.slot_stride,
        _PDL_ENABLED,
    )
    _compile_dep_nvls_ag_ragged_bf16(
        nvls.world,
        nvls.latent,
        nvls.topk,
        nvls.max_rows,
        nvls.row_bytes,
        nvls.rank_stride,
        nvls.slot_stride,
        _PDL_ENABLED,
    )


def dep_nvls_allgather_fp8_sm90(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    nvls: DepNvlsAgSm90,
    *,
    overlapped: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor] | None:
    """Uniform 1-hop NVLS DEP FP8-wire AllGather -> ((dst_xq, dst_sx), dst_ids, dst_w)."""
    if (
        not latent.is_cuda
        or latent.dtype != torch.bfloat16
        or latent.ndim != 2
        or latent.shape[1] != nvls.latent
        or ids.shape[1] != nvls.topk
        or weights.shape[1] != nvls.topk
        or ids.element_size() != 4
        or weights.element_size() != 4
    ):
        return None
    m = latent.shape[0]
    if not nvls.fits_rows(m):
        return None
    if not latent.is_contiguous():
        latent = latent.contiguous()
    if not ids.is_contiguous():
        ids = ids.contiguous()
    if not weights.is_contiguous():
        weights = weights.contiguous()

    dev = latent.device
    total_m = nvls.world * m
    nb = nvls.latent // 128
    dst_xq = torch.empty((total_m, nvls.latent), dtype=torch.float8_e4m3fn, device=dev)
    dst_sx = torch.empty((nb, total_m), dtype=torch.float32, device=dev)
    dst_ids = torch.empty((total_m, nvls.topk), dtype=ids.dtype, device=dev)
    dst_w = torch.empty((total_m, nvls.topk), dtype=weights.dtype, device=dev)
    nprog = _dep_nvls_programs(dev, m, nvls.world, overlapped)
    launcher = _compile_dep_nvls_ag_fp8(
        nvls.world,
        nvls.latent,
        nvls.topk,
        nvls.row_bytes,
        nvls.rank_stride,
        nvls.slot_stride,
        _PDL_ENABLED,
    )
    launcher.launch(
        (
            latent.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            dst_xq.data_ptr(),
            dst_sx.data_ptr(),
            dst_ids.data_ptr(),
            dst_w.data_ptr(),
            nvls.mc_ptr,
            nvls.uc_ptr,
            nvls.state.data_ptr(),
            m,
            total_m,
            nvls.rank,
            nprog,
        ),
        torch.cuda.current_stream(dev).cuda_stream,
    )
    return (dst_xq, dst_sx), dst_ids, dst_w


def dep_nvls_allgather_ragged_fp8_sm90(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes,
    nvls: DepNvlsAgSm90,
    *,
    overlapped: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor] | None:
    """Ragged 1-hop NVLS DEP FP8-wire AllGather -> ((dst_xq, dst_sx), dst_ids, dst_w)."""
    if (
        not latent.is_cuda
        or latent.dtype != torch.bfloat16
        or latent.ndim != 2
        or latent.shape[1] != nvls.latent
        or ids.element_size() != 4
        or weights.element_size() != 4
        or not nvls.fits_ragged(sizes)
    ):
        return None
    w = nvls.world
    sz = [int(x) for x in sizes] + [0] * (8 - w)
    offs = []
    cur = 0
    for q in range(w):
        offs.append(cur)
        cur += sz[q]
    total_m = cur
    offs_pad = offs + [0] * (8 - w)
    my_m = sz[nvls.rank]
    my_o = offs_pad[nvls.rank]
    max_m = max(sz[:w])

    dev = latent.device
    nb = nvls.latent // 128
    dst_xq = torch.empty((total_m, nvls.latent), dtype=torch.float8_e4m3fn, device=dev)
    dst_sx = torch.empty((nb, total_m), dtype=torch.float32, device=dev)
    dst_ids = torch.empty((total_m, nvls.topk), dtype=ids.dtype, device=dev)
    dst_w = torch.empty((total_m, nvls.topk), dtype=weights.dtype, device=dev)
    src_lat = latent.contiguous() if my_m > 0 else dst_xq
    src_ids = ids.contiguous() if my_m > 0 else dst_ids
    src_w = weights.contiguous() if my_m > 0 else dst_w
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    if overlapped and _NVLS_AG_SPLIT_BAR_ENABLED:
        if my_m > 0:
            nprog_push = min(my_m, 64)
            push_launcher = _compile_dep_nvls_ag_ragged_fp8_push(
                nvls.latent,
                nvls.topk,
                nvls.row_bytes,
                nvls.rank_stride,
                nvls.slot_stride,
            )
            push_launcher.launch(
                (
                    src_lat.data_ptr(),
                    src_ids.data_ptr(),
                    src_w.data_ptr(),
                    dst_xq.data_ptr(),
                    dst_sx.data_ptr(),
                    dst_ids.data_ptr(),
                    dst_w.data_ptr(),
                    nvls.mc_ptr,
                    nvls.state.data_ptr(),
                    my_m,
                    my_o,
                    total_m,
                    nvls.rank,
                    nprog_push,
                ),
                stream_ptr,
            )
        bar_launcher = _compile_dep_nvls_bar(w, nvls.bar_off)
        bar_launcher.launch(
            (nvls.mc_ptr, nvls.uc_ptr, nvls.bar_state.data_ptr()),
            stream_ptr,
        )
        total_remote = total_m - my_m
        nprog_pull = max(1, min(total_remote, 64))
        pull_launcher = _compile_dep_nvls_ag_ragged_fp8_pull(
            w,
            nvls.latent,
            nvls.topk,
            nvls.row_bytes,
            nvls.rank_stride,
            nvls.slot_stride,
        )
        pull_launcher.launch(
            (
                dst_xq.data_ptr(),
                dst_sx.data_ptr(),
                dst_ids.data_ptr(),
                dst_w.data_ptr(),
                nvls.uc_ptr,
                nvls.state.data_ptr(),
                sz[0], sz[1], sz[2], sz[3],
                sz[4], sz[5], sz[6], sz[7],
                offs_pad[0], offs_pad[1], offs_pad[2], offs_pad[3],
                offs_pad[4], offs_pad[5], offs_pad[6], offs_pad[7],
                my_m,
                my_o,
                total_m,
                nprog_pull,
            ),
            stream_ptr,
        )
    else:
        nprog = _dep_nvls_programs(dev, max_m, w, overlapped)
        launcher = _compile_dep_nvls_ag_ragged_fp8(
            w,
            nvls.latent,
            nvls.topk,
            nvls.max_rows,
            nvls.row_bytes,
            nvls.rank_stride,
            nvls.slot_stride,
            _PDL_ENABLED,
        )
        launcher.launch(
            (
                src_lat.data_ptr(),
                src_ids.data_ptr(),
                src_w.data_ptr(),
                dst_xq.data_ptr(),
                dst_sx.data_ptr(),
                dst_ids.data_ptr(),
                dst_w.data_ptr(),
                nvls.mc_ptr,
                nvls.uc_ptr,
                nvls.state.data_ptr(),
                sz[0], sz[1], sz[2], sz[3],
                sz[4], sz[5], sz[6], sz[7],
                offs_pad[0], offs_pad[1], offs_pad[2], offs_pad[3],
                offs_pad[4], offs_pad[5], offs_pad[6], offs_pad[7],
                my_m,
                my_o,
                total_m,
                nvls.rank,
                nprog,
            ),
            stream_ptr,
        )
    return (dst_xq, dst_sx), dst_ids, dst_w


def dep_nvls_allgather_bf16_sm90(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    nvls: DepNvlsAgSm90,
    *,
    overlapped: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Uniform 1-hop NVLS DEP BF16-wire AllGather -> (dst_lat, dst_ids, dst_w)."""
    if (
        not latent.is_cuda
        or latent.dtype != torch.bfloat16
        or latent.ndim != 2
        or latent.shape[1] != nvls.latent
        or ids.shape[1] != nvls.topk
        or weights.shape[1] != nvls.topk
        or ids.element_size() != 4
        or weights.element_size() != 4
    ):
        return None
    m = latent.shape[0]
    if not nvls.fits_rows(m):
        return None
    if not latent.is_contiguous():
        latent = latent.contiguous()
    if not ids.is_contiguous():
        ids = ids.contiguous()
    if not weights.is_contiguous():
        weights = weights.contiguous()

    dev = latent.device
    total_m = nvls.world * m
    dst_lat = torch.empty((total_m, nvls.latent), dtype=latent.dtype, device=dev)
    dst_ids = torch.empty((total_m, nvls.topk), dtype=ids.dtype, device=dev)
    dst_w = torch.empty((total_m, nvls.topk), dtype=weights.dtype, device=dev)
    nprog = _dep_nvls_programs(dev, m, nvls.world, overlapped)
    launcher = _compile_dep_nvls_ag_bf16(
        nvls.world,
        nvls.latent,
        nvls.topk,
        nvls.row_bytes,
        nvls.rank_stride,
        nvls.slot_stride,
        _PDL_ENABLED,
    )
    launcher.launch(
        (
            latent.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            dst_lat.data_ptr(),
            dst_ids.data_ptr(),
            dst_w.data_ptr(),
            nvls.mc_ptr,
            nvls.uc_ptr,
            nvls.state.data_ptr(),
            m,
            nvls.rank,
            nprog,
        ),
        torch.cuda.current_stream(dev).cuda_stream,
    )
    return dst_lat, dst_ids, dst_w


def dep_nvls_allgather_ragged_bf16_sm90(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes,
    nvls: DepNvlsAgSm90,
    *,
    overlapped: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Ragged 1-hop NVLS DEP BF16-wire AllGather -> (dst_lat, dst_ids, dst_w)."""
    if (
        not latent.is_cuda
        or latent.dtype != torch.bfloat16
        or latent.ndim != 2
        or latent.shape[1] != nvls.latent
        or ids.element_size() != 4
        or weights.element_size() != 4
        or not nvls.fits_ragged(sizes)
    ):
        return None
    w = nvls.world
    sz = [int(x) for x in sizes] + [0] * (8 - w)
    offs = []
    cur = 0
    for q in range(w):
        offs.append(cur)
        cur += sz[q]
    total_m = cur
    offs_pad = offs + [0] * (8 - w)
    my_m = sz[nvls.rank]
    my_o = offs_pad[nvls.rank]
    max_m = max(sz[:w])

    dev = latent.device
    dst_lat = torch.empty((total_m, nvls.latent), dtype=latent.dtype, device=dev)
    dst_ids = torch.empty((total_m, nvls.topk), dtype=ids.dtype, device=dev)
    dst_w = torch.empty((total_m, nvls.topk), dtype=weights.dtype, device=dev)
    src_lat = latent.contiguous() if my_m > 0 else dst_lat
    src_ids = ids.contiguous() if my_m > 0 else dst_ids
    src_w = weights.contiguous() if my_m > 0 else dst_w
    nprog = _dep_nvls_programs(dev, max_m, w, overlapped)
    launcher = _compile_dep_nvls_ag_ragged_bf16(
        w,
        nvls.latent,
        nvls.topk,
        nvls.max_rows,
        nvls.row_bytes,
        nvls.rank_stride,
        nvls.slot_stride,
        _PDL_ENABLED,
    )
    launcher.launch(
        (
            src_lat.data_ptr(),
            src_ids.data_ptr(),
            src_w.data_ptr(),
            dst_lat.data_ptr(),
            dst_ids.data_ptr(),
            dst_w.data_ptr(),
            nvls.mc_ptr,
            nvls.uc_ptr,
            nvls.state.data_ptr(),
            sz[0], sz[1], sz[2], sz[3],
            sz[4], sz[5], sz[6], sz[7],
            offs_pad[0], offs_pad[1], offs_pad[2], offs_pad[3],
            offs_pad[4], offs_pad[5], offs_pad[6], offs_pad[7],
            my_m,
            my_o,
            total_m,
            nvls.rank,
            nprog,
        ),
        torch.cuda.current_stream(dev).cuda_stream,
    )
    return dst_lat, dst_ids, dst_w


# ---------------------------------------------------------------------------
# Zero-Copy NVSwitch3 multimem.ld_reduce DEP ReduceScatter + RMSNorm + FP8/BF16
# ---------------------------------------------------------------------------
@dataclass
class DepNvlsRsSm90:
    """2-slot ping-pong NVSwitch3 McastGPUBuffer for zero-copy DEP ReduceScatter + RMSNorm."""

    rank: int
    world: int
    max_total_rows: int
    latent: int
    slot_stride: int
    bar_off: int
    mcast_buf: Any
    uc_tensor: torch.Tensor
    mc_tensor: torch.Tensor
    uc_slots_bf16: tuple[torch.Tensor, ...]
    mc_ptr: int
    uc_ptr: int
    state: torch.Tensor
    _slot: int = 0

    def fits_total(self, total_rows: int) -> bool:
        return 0 < total_rows <= self.max_total_rows

    def acquire_slot(self, total_rows: int) -> tuple[int, torch.Tensor]:
        slot = self._slot
        self._slot = (slot + 1) & 1
        return slot, self.uc_slots_bf16[slot][:total_rows]


class DepNvlsRsZeroCopySm90Kernel:
    """Zero-copy NVSwitch3 multimem.ld_reduce.add.v4.bf16x2 DEP ReduceScatter + RMSNorm + FP8/BF16."""

    def __init__(
        self,
        world: int,
        latent: int,
        slot_stride: int,
        bar_off: int,
        return_fp8: bool,
        use_pdl: bool,
    ):
        assert latent % 128 == 0
        self.world = world
        self.latent = latent
        self.v4_bf16 = latent // 8
        self.threads = self.v4_bf16
        assert self.threads % 32 == 0 and self.threads <= 1024
        self.warps = self.threads // 32
        self.slot_stride = slot_stride
        self.bar_off = bar_off
        self.return_fp8 = return_fp8
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        norm_w_ptr: Int64,
        dst_out_ptr: Int64,
        dst_sa_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        slot_id: Int32,
        my_off: Int32,
        my_m: Int32,
        m_pad: Int32,
        eps: Float32,
        nprog: Int32,
        stream,
    ):
        self.kernel(
            norm_w_ptr,
            dst_out_ptr,
            dst_sa_ptr,
            mc_ptr,
            uc_ptr,
            state_ptr,
            slot_id,
            my_off,
            my_m,
            m_pad,
            eps,
            nprog,
        ).launch(
            grid=(nprog, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        norm_w_ptr: Int64,
        dst_out_ptr: Int64,
        dst_sa_ptr: Int64,
        mc_ptr: Int64,
        uc_ptr: Int64,
        state_ptr: Int64,
        slot_id: Int32,
        my_off: Int32,
        my_m: Int32,
        m_pad: Int32,
        eps: Float32,
        nprog: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        smem = cutlass.utils.SmemAllocator()
        smem_red = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), 16)

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()

        step = _ld_acquire_gpu_i32(state_ptr)
        exp = Uint32((step + Int32(1)) * Int32(self.world))
        if pid == Int32(0):
            if tid == Int32(0):
                _multimem_red_release_sys_add_u32(mc_ptr + Int64(self.bar_off), Uint32(1))
        if tid == Int32(0):
            exp_i32 = _u32_as_i32(exp)
            cur = _ld_acquire_sys_u32(uc_ptr + Int64(self.bar_off))
            while (_u32_as_i32(cur) - exp_i32) < Int32(0):
                cur = _ld_acquire_sys_u32(uc_ptr + Int64(self.bar_off))
        cute.arch.sync_threads()

        nw0, nw1, nw2, nw3 = _ld_u32x4(norm_w_ptr + Int64(tid) * Int64(16))
        w0, w1 = _bf16x2_to_f32x2(nw0)
        w2, w3 = _bf16x2_to_f32x2(nw1)
        w4, w5 = _bf16x2_to_f32x2(nw2)
        w6, w7 = _bf16x2_to_f32x2(nw3)

        mc_slot = mc_ptr + Int64(slot_id) * Int64(self.slot_stride)
        r = pid
        while r < my_m:
            gr = my_off + r
            p0, p1, p2, p3 = _multimem_ld_reduce_add_v4_bf16x2(
                mc_slot + Int64(gr) * Int64(self.latent * 2) + Int64(tid) * Int64(16)
            )
            x0, x1 = _bf16x2_to_f32x2(p0)
            x2, x3 = _bf16x2_to_f32x2(p1)
            x4, x5 = _bf16x2_to_f32x2(p2)
            x6, x7 = _bf16x2_to_f32x2(p3)

            ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7
            for d in (16, 8, 4, 2, 1):
                ss = ss + _shfl_bfly_f32(ss, Int32(d))
            if lane == Int32(0):
                smem_red[warp] = ss
            cute.arch.sync_threads()
            tot_ss = Float32(0.0)
            for wi in cutlass.range_constexpr(self.warps):
                tot_ss = tot_ss + smem_red[wi]
            inv = _rsqrt_f32_nr(tot_ss * Float32(1.0 / self.latent) + eps)

            if cutlass.const_expr(self.return_fp8):
                y0 = _round_bf16_f32((x0 * inv) * w0)
                y1 = _round_bf16_f32((x1 * inv) * w1)
                y2 = _round_bf16_f32((x2 * inv) * w2)
                y3 = _round_bf16_f32((x3 * inv) * w3)
                y4 = _round_bf16_f32((x4 * inv) * w4)
                y5 = _round_bf16_f32((x5 * inv) * w5)
                y6 = _round_bf16_f32((x6 * inv) * w6)
                y7 = _round_bf16_f32((x7 * inv) * w7)

                am = _max_f32(
                    _max_f32(
                        _max_f32(_abs_f32(y0), _abs_f32(y1)),
                        _max_f32(_abs_f32(y2), _abs_f32(y3)),
                    ),
                    _max_f32(
                        _max_f32(_abs_f32(y4), _abs_f32(y5)),
                        _max_f32(_abs_f32(y6), _abs_f32(y7)),
                    ),
                )
                for d in (8, 4, 2, 1):
                    am = _shfl_bfly_max_f32(am, Int32(d))
                amax = _max_f32(am, Float32(1e-12))
                inv_s = _div_rn_f32(Float32(448.0), amax)
                scale = amax * Float32(1.0 / 448.0)
                q0 = _f32x4_to_e4m3x4(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s)
                q1 = _f32x4_to_e4m3x4(y4 * inv_s, y5 * inv_s, y6 * inv_s, y7 * inv_s)
                _st_u32x2_cs(
                    dst_out_ptr + Int64(r) * Int64(self.latent) + Int64(tid) * Int64(8),
                    q0,
                    q1,
                )
                if (tid & Int32(15)) == Int32(0):
                    blk = tid >> Int32(4)
                    _st_f32(
                        dst_sa_ptr + (Int64(blk) * Int64(m_pad) + Int64(r)) * Int64(4),
                        scale,
                    )
            else:
                b0 = _f32x2_to_bf16x2((x0 * inv) * w0, (x1 * inv) * w1)
                b1 = _f32x2_to_bf16x2((x2 * inv) * w2, (x3 * inv) * w3)
                b2 = _f32x2_to_bf16x2((x4 * inv) * w4, (x5 * inv) * w5)
                b3 = _f32x2_to_bf16x2((x6 * inv) * w6, (x7 * inv) * w7)
                _st_u32x4_cs(
                    dst_out_ptr + Int64(r) * Int64(self.latent * 2) + Int64(tid) * Int64(16),
                    b0,
                    b1,
                    b2,
                    b3,
                )

            cute.arch.sync_threads()
            r = r + nprog

        if tid == Int32(0):
            old = _atom_add_acq_rel_i32(state_ptr + Int64(4), Int32(1))
            if old == nprog - Int32(1):
                _st_relaxed_gpu_i32(state_ptr + Int64(4), Int32(0))
                _st_release_gpu_i32(state_ptr, step + Int32(1))
                if cutlass.const_expr(self.use_pdl):
                    _gdc_launch_dependents()


class DepNvlsBarrierSm90Kernel:
    """1-CTA NVSwitch3 cross-rank arrival barrier leaving 131/132 SMs free during peer skew."""

    def __init__(self, world: int, bar_off: int):
        self.world = world
        self.bar_off = bar_off

    @cute.jit
    def __call__(self, mc_ptr: Int64, uc_ptr: Int64, bar_state_ptr: Int64, stream):
        self.kernel(mc_ptr, uc_ptr, bar_state_ptr).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=False
        )

    @cute.kernel
    def kernel(self, mc_ptr: Int64, uc_ptr: Int64, bar_state_ptr: Int64):
        tid, _, _ = cute.arch.thread_idx()
        if tid == Int32(0):
            step = _ld_acquire_gpu_i32(bar_state_ptr)
            exp = Uint32((step + Int32(1)) * Int32(self.world))
            exp_i32 = _u32_as_i32(exp)
            _multimem_red_release_sys_add_u32(mc_ptr + Int64(self.bar_off), Uint32(1))
            cur = _ld_acquire_sys_u32(uc_ptr + Int64(self.bar_off))
            while (_u32_as_i32(cur) - exp_i32) < Int32(0):
                cur = _ld_acquire_sys_u32(uc_ptr + Int64(self.bar_off))
            _st_release_gpu_i32(bar_state_ptr, step + Int32(1))


class DepNvlsRsZeroCopyNoBarSm90Kernel:
    """Barrier-free NVSwitch3 multimem.ld_reduce DEP RS + RMSNorm + FP8/BF16 (after 1-CTA barrier)."""

    def __init__(self, latent: int, slot_stride: int, return_fp8: bool):
        assert latent % 128 == 0
        self.latent = latent
        self.v4_bf16 = latent // 8
        self.threads = self.v4_bf16
        assert self.threads % 32 == 0 and self.threads <= 1024
        self.warps = self.threads // 32
        self.slot_stride = slot_stride
        self.return_fp8 = return_fp8

    @cute.jit
    def __call__(
        self,
        norm_w_ptr: Int64,
        dst_out_ptr: Int64,
        dst_sa_ptr: Int64,
        mc_ptr: Int64,
        slot_id: Int32,
        my_off: Int32,
        my_m: Int32,
        m_pad: Int32,
        eps: Float32,
        nprog: Int32,
        stream,
    ):
        self.kernel(
            norm_w_ptr,
            dst_out_ptr,
            dst_sa_ptr,
            mc_ptr,
            slot_id,
            my_off,
            my_m,
            m_pad,
            eps,
            nprog,
        ).launch(grid=(nprog, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=False)

    @cute.kernel
    def kernel(
        self,
        norm_w_ptr: Int64,
        dst_out_ptr: Int64,
        dst_sa_ptr: Int64,
        mc_ptr: Int64,
        slot_id: Int32,
        my_off: Int32,
        my_m: Int32,
        m_pad: Int32,
        eps: Float32,
        nprog: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        smem = cutlass.utils.SmemAllocator()
        smem_red = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), 16)

        nw0, nw1, nw2, nw3 = _ld_u32x4(norm_w_ptr + Int64(tid) * Int64(16))
        w0, w1 = _bf16x2_to_f32x2(nw0)
        w2, w3 = _bf16x2_to_f32x2(nw1)
        w4, w5 = _bf16x2_to_f32x2(nw2)
        w6, w7 = _bf16x2_to_f32x2(nw3)

        mc_slot = mc_ptr + Int64(slot_id) * Int64(self.slot_stride)
        r = pid
        while r < my_m:
            gr = my_off + r
            p0, p1, p2, p3 = _multimem_ld_reduce_add_v4_bf16x2(
                mc_slot + Int64(gr) * Int64(self.latent * 2) + Int64(tid) * Int64(16)
            )
            x0, x1 = _bf16x2_to_f32x2(p0)
            x2, x3 = _bf16x2_to_f32x2(p1)
            x4, x5 = _bf16x2_to_f32x2(p2)
            x6, x7 = _bf16x2_to_f32x2(p3)

            ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7
            for d in (16, 8, 4, 2, 1):
                ss = ss + _shfl_bfly_f32(ss, Int32(d))
            if lane == Int32(0):
                smem_red[warp] = ss
            cute.arch.sync_threads()
            tot_ss = Float32(0.0)
            for wi in cutlass.range_constexpr(self.warps):
                tot_ss = tot_ss + smem_red[wi]
            inv = _rsqrt_f32_nr(tot_ss * Float32(1.0 / self.latent) + eps)

            if cutlass.const_expr(self.return_fp8):
                y0 = _round_bf16_f32((x0 * inv) * w0)
                y1 = _round_bf16_f32((x1 * inv) * w1)
                y2 = _round_bf16_f32((x2 * inv) * w2)
                y3 = _round_bf16_f32((x3 * inv) * w3)
                y4 = _round_bf16_f32((x4 * inv) * w4)
                y5 = _round_bf16_f32((x5 * inv) * w5)
                y6 = _round_bf16_f32((x6 * inv) * w6)
                y7 = _round_bf16_f32((x7 * inv) * w7)

                am = _max_f32(
                    _max_f32(
                        _max_f32(_abs_f32(y0), _abs_f32(y1)),
                        _max_f32(_abs_f32(y2), _abs_f32(y3)),
                    ),
                    _max_f32(
                        _max_f32(_abs_f32(y4), _abs_f32(y5)),
                        _max_f32(_abs_f32(y6), _abs_f32(y7)),
                    ),
                )
                for d in (8, 4, 2, 1):
                    am = _shfl_bfly_max_f32(am, Int32(d))
                amax = _max_f32(am, Float32(1e-12))
                inv_s = _div_rn_f32(Float32(448.0), amax)
                scale = amax * Float32(1.0 / 448.0)
                q0 = _f32x4_to_e4m3x4(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s)
                q1 = _f32x4_to_e4m3x4(y4 * inv_s, y5 * inv_s, y6 * inv_s, y7 * inv_s)
                _st_u32x2_cs(
                    dst_out_ptr + Int64(r) * Int64(self.latent) + Int64(tid) * Int64(8),
                    q0,
                    q1,
                )
                if (tid & Int32(15)) == Int32(0):
                    blk = tid >> Int32(4)
                    _st_f32(
                        dst_sa_ptr + (Int64(blk) * Int64(m_pad) + Int64(r)) * Int64(4),
                        scale,
                    )
            else:
                b0 = _f32x2_to_bf16x2((x0 * inv) * w0, (x1 * inv) * w1)
                b1 = _f32x2_to_bf16x2((x2 * inv) * w2, (x3 * inv) * w3)
                b2 = _f32x2_to_bf16x2((x4 * inv) * w4, (x5 * inv) * w5)
                b3 = _f32x2_to_bf16x2((x6 * inv) * w6, (x7 * inv) * w7)
                _st_u32x4_cs(
                    dst_out_ptr + Int64(r) * Int64(self.latent * 2) + Int64(tid) * Int64(16),
                    b0,
                    b1,
                    b2,
                    b3,
                )

            cute.arch.sync_threads()
            r = r + nprog


@functools.cache
def _compile_dep_nvls_bar(world: int, bar_off: int):
    from cuda.bindings import driver as _drv

    ker = DepNvlsBarrierSm90Kernel(world, bar_off)
    _set_prefix(ker, DepNvlsBarrierSm90Kernel)
    fn = cute.compile(ker, Int64(0), Int64(0), Int64(0), _drv.CUstream(0))
    return _FastCuteLauncher(fn, ("i64",) * 3)


@functools.cache
def _compile_dep_nvls_rs_nobar(latent: int, slot_stride: int, return_fp8: bool):
    from cuda.bindings import driver as _drv

    ker = DepNvlsRsZeroCopyNoBarSm90Kernel(latent, slot_stride, return_fp8)
    _set_prefix(ker, DepNvlsRsZeroCopyNoBarSm90Kernel)
    fn = cute.compile(
        ker,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(1e-5),
        Int32(32),
        _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 4 + ("i32",) * 4 + ("f32", "i32"))


@functools.cache
def _compile_dep_nvls_rs_zc(
    world: int,
    latent: int,
    slot_stride: int,
    bar_off: int,
    return_fp8: bool,
    use_pdl: bool,
):
    from cuda.bindings import driver as _drv

    ker = DepNvlsRsZeroCopySm90Kernel(world, latent, slot_stride, bar_off, return_fp8, use_pdl)
    _set_prefix(ker, DepNvlsRsZeroCopySm90Kernel)
    fn = cute.compile(
        ker,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(1e-5),
        Int32(32),
        _drv.CUstream(0),
    )
    return _FastCuteLauncher(fn, ("i64",) * 6 + ("i32",) * 4 + ("f32", "i32"))


def build_dep_nvls_rs_sm90(
    mapping,
    latent: int,
    *,
    max_total_rows: int = 32768,
    device: torch.device | None = None,
) -> DepNvlsRsSm90 | None:
    """Allocate a 2-slot ping-pong NVSwitch3 McastGPUBuffer for zero-copy DEP ReduceScatter."""
    if not _NVLS_ENABLED or latent % 128 != 0 or (latent // 8) % 32 != 0 or (latent // 8) > 1024:
        return None
    if mapping is None or mapping.tp_size <= 1 or mapping.tp_size > 8:
        return None
    if mapping.tp_size > mapping.gpus_per_node or mapping.is_multi_node():
        return None
    try:
        from tensorrt_llm._utils import mpi_comm
        from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer
    except Exception as exc:
        logger.warning("SM90 DEP NVLS-RS import failed: %s", exc)
        return None

    dev = device or torch.device("cuda", torch.cuda.current_device())
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    world = int(mapping.tp_size)
    rank = int(mapping.tp_rank)

    row_bytes = latent * 2
    slot_stride = ((max_total_rows * row_bytes) + 255) & ~255
    bar_off = _RS_NUM_SLOTS * slot_stride
    total_bytes = bar_off + 256
    alloc_bytes = ((total_bytes + (2 << 20) - 1) // (2 << 20)) * (2 << 20)

    try:
        base_comm = mpi_comm()
        if int(mapping.world_size) == world:
            tp_comm = base_comm
        else:
            tp_comm = base_comm.Split(color=int(mapping.tp_group[0]), key=rank)

        mcast = McastGPUBuffer(
            alloc_bytes,
            world,
            rank,
            dev_idx,
            False,
            tp_comm.py2f(),
        )
        uc_tensor = mcast.get_uc_buffer(rank, (alloc_bytes // 4,), torch.uint32, 0)
        mc_tensor = mcast.get_mc_buffer((alloc_bytes // 4,), torch.uint32, 0)
        uc_tensor[bar_off // 4 : (bar_off + 256) // 4].zero_()
        torch.cuda.synchronize(dev)
        tp_comm.Barrier()

        uc_bf16_flat = uc_tensor.view(torch.bfloat16)
        slot_elems = slot_stride // 2
        row_elems = max_total_rows * latent
        uc_slots_bf16 = tuple(
            uc_bf16_flat[s * slot_elems : s * slot_elems + row_elems].view(max_total_rows, latent)
            for s in range(_RS_NUM_SLOTS)
        )
        state = torch.zeros(2, dtype=torch.int32, device=dev)
        return DepNvlsRsSm90(
            rank=rank,
            world=world,
            max_total_rows=max_total_rows,
            latent=latent,
            slot_stride=slot_stride,
            bar_off=bar_off,
            mcast_buf=mcast,
            uc_tensor=uc_tensor,
            mc_tensor=mc_tensor,
            uc_slots_bf16=uc_slots_bf16,
            mc_ptr=int(mc_tensor.data_ptr()),
            uc_ptr=int(uc_tensor.data_ptr()),
            state=state,
        )
    except Exception as exc:
        logger.warning("SM90 DEP NVLS-RS McastGPUBuffer init failed: %s", exc)
        return None


def warmup_dep_nvls_rs_sm90(nvls_rs: DepNvlsRsSm90 | None) -> None:
    """Pre-compile both FP8 and BF16 zero-copy NVLS DEP ReduceScatter kernels before capture."""
    if nvls_rs is None:
        return
    if _NVLS_RS_SPLIT_BAR_ENABLED:
        _compile_dep_nvls_bar(nvls_rs.world, nvls_rs.bar_off)
    for ret_fp8 in (True, False):
        _compile_dep_nvls_rs_zc(
            nvls_rs.world,
            nvls_rs.latent,
            nvls_rs.slot_stride,
            nvls_rs.bar_off,
            ret_fp8,
            _PDL_ENABLED,
        )
        if _NVLS_RS_SPLIT_BAR_ENABLED:
            _compile_dep_nvls_rs_nobar(nvls_rs.latent, nvls_rs.slot_stride, ret_fp8)


def dep_nvls_rs_rmsnorm_sm90(
    norm_w: torch.Tensor,
    eps: float,
    nvls_rs: DepNvlsRsSm90,
    *,
    slot: int,
    my_off: int,
    my_rows: int,
    overlapped: bool = False,
    return_fp8: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy NVSwitch3 multimem.ld_reduce ReduceScatter + RMSNorm + optional 1x128 FP8 quant."""
    dev = norm_w.device
    if not norm_w.is_contiguous():
        norm_w = norm_w.contiguous()
    L = nvls_rs.latent
    use_fp8 = bool(return_fp8 and (L % 128 == 0))
    m_pad = ((max(1, my_rows) + 3) // 4) * 4
    if use_fp8:
        dst_out = torch.empty((max(1, my_rows), L), dtype=torch.float8_e4m3fn, device=dev)
        dst_sa = torch.empty((L // 128, m_pad), dtype=torch.float32, device=dev)
        sa_ptr = dst_sa.data_ptr()
    else:
        dst_out = torch.empty((max(1, my_rows), L), dtype=torch.bfloat16, device=dev)
        dst_sa = None
        sa_ptr = norm_w.data_ptr()

    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    if overlapped and _NVLS_RS_SPLIT_BAR_ENABLED:
        bar_launcher = _compile_dep_nvls_bar(nvls_rs.world, nvls_rs.bar_off)
        bar_launcher.launch(
            (nvls_rs.mc_ptr, nvls_rs.uc_ptr, nvls_rs.state.data_ptr()),
            stream_ptr,
        )
        if my_rows > 0:
            nprog = min(my_rows, 132)
            nobar_launcher = _compile_dep_nvls_rs_nobar(L, nvls_rs.slot_stride, use_fp8)
            nobar_launcher.launch(
                (
                    norm_w.data_ptr(),
                    dst_out.data_ptr(),
                    sa_ptr,
                    nvls_rs.mc_ptr,
                    int(slot),
                    int(my_off),
                    int(my_rows),
                    int(m_pad),
                    float(eps),
                    int(nprog),
                ),
                stream_ptr,
            )
    else:
        if my_rows <= 0:
            nprog = 1
        elif my_rows <= 132:
            nprog = my_rows
        else:
            nprog = min(my_rows, 132 if overlapped else 264)

        launcher = _compile_dep_nvls_rs_zc(
            nvls_rs.world,
            L,
            nvls_rs.slot_stride,
            nvls_rs.bar_off,
            use_fp8,
            _PDL_ENABLED,
        )
        launcher.launch(
            (
                norm_w.data_ptr(),
                dst_out.data_ptr(),
                sa_ptr,
                nvls_rs.mc_ptr,
                nvls_rs.uc_ptr,
                nvls_rs.state.data_ptr(),
                int(slot),
                int(my_off),
                int(my_rows),
                int(m_pad),
                float(eps),
                int(nprog),
            ),
            stream_ptr,
        )
    if use_fp8:
        assert dst_sa is not None
        return (dst_out[:0], dst_sa[:, :0]) if my_rows == 0 else (dst_out[:my_rows], dst_sa)
    return dst_out[:my_rows]
