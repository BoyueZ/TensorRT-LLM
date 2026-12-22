# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Activation quantization in a producer's epilogue, bit for bit as the separate quantizers.

A producer kernel (RMSNorm, wide-residual read, clamped ReLU2) that already holds its BF16
output rows in registers can also write the quantized input of the projection that reads
them, which then skips its own quantize launch:

* FP8 with the consumer's static per-tensor scale ``s``: ``e4m3(x * (1 / s))``, an IEEE
  reciprocal, an FP32 product and a saturating round (``static_quantize_e4m3_per_tensor``).
* NVFP4 with the consumer's global scale ``g`` (``fp4_quantize``): per 16 values, the block's
  absolute maximum ``m``; the E4M3 scale ``e4m3(g * (m * rcp(6)))``; the output scale
  ``rcp(f32(scale) * rcp(g))``, zero when ``m`` is zero; each value times it, rounded to E2M1,
  element 0 in the low nibble. Both reciprocals are ``rcp.approx.ftz``. The scales go to the
  128x4-swizzled buffer the NVFP4 GEMM reads, with zeros in its padding rows.

The producer quantizes only for a ``QuantPlan``: one projection kind and input scale shared by
every projection that reads those rows. The quantized rows ride on the BF16 output tensor
(``attach``), and a projection takes them (``take``) only if it is one of the plan's consumers.
"""

from dataclasses import dataclass
import os
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import Float32, Int8, Int16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

NONE, FP8, NVFP4 = 0, 1, 2
SF_VEC = 16  # NVFP4 values per E4M3 scale
# Row counts at and below which the projections quantize inside their own decode kernels.
NVFP4_IN_GEMM_ROWS = 16
FP8_IN_GEMM_ROWS = 0
_SKIP_DEAD_BF16 = os.environ.get("TLLM_SHORTCUT_SKIP_DEAD_BF16", "1") == "1"
_AUTOTUNER_CLS = None


def _asm(result_types, args, text, constraints, loc, ip):
    return llvm.inline_asm(
        result_types,
        args,
        text,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _f32(values, loc, ip):
    return [Float32(v).ir_value(loc=loc, ip=ip) for v in values]


@dsl_user_op
def rcp_rn(a: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE ``1 / a`` (``div.rn.f32``), as ``1.0f / scale`` in the FP8 quantizer."""
    return Float32(
        _asm(T.f32(), _f32([a], loc, ip), "div.rn.f32 $0, 0f3F800000, $1;", "=f,f", loc, ip)
    )


@dsl_user_op
def rcp_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), _f32([a], loc, ip), "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def abs_max4(v0, v1, v2, v3, *, loc=None, ip=None) -> Float32:
    """``max(|v0|, |v1|, |v2|, |v3|)``; like the quantizer's BF16 maximum, a NaN loses."""
    return Float32(
        _asm(
            T.f32(),
            _f32([v0, v1, v2, v3], loc, ip),
            "{\n\t.reg .f32 a, b, c, d;\n\t"
            "abs.f32 a, $1;\n\tabs.f32 b, $2;\n\tabs.f32 c, $3;\n\tabs.f32 d, $4;\n\t"
            "max.f32 a, a, b;\n\tmax.f32 c, c, d;\n\tmax.f32 $0, a, c;\n\t}",
            "=f,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), _f32([a, b], loc, ip), "max.f32 $0, $1, $2;", "=f,f,f", loc, ip))


@dsl_user_op
def e4m3x4(v0, v1, v2, v3, factor, *, loc=None, ip=None) -> Int32:
    """FP8 codes of four values, element 0 in the low byte: ``e4m3(v * factor)``."""
    return Int32(
        _asm(
            T.i32(),
            _f32([v0, v1, v2, v3, factor], loc, ip),
            "{\n\t.reg .f32 a, b, c, d;\n\t.reg .b16 lo, hi;\n\t"
            "mul.rn.f32 a, $1, $5;\n\tmul.rn.f32 b, $2, $5;\n\t"
            "mul.rn.f32 c, $3, $5;\n\tmul.rn.f32 d, $4, $5;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 lo, b, a;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 hi, d, c;\n\t"
            "mov.b32 $0, {lo, hi};\n\t}",
            "=r,f,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def nvfp4_block_scale(vmax, sf_scale, rcp_sf_scale, rcp_six, *, loc=None, ip=None):
    """(E4M3 scale byte, output scale) of a 16-value block with absolute maximum ``vmax``."""
    out = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        _f32([vmax, sf_scale, rcp_sf_scale, rcp_six], loc, ip),
        "{\n\t.reg .f32 t, sfv, sfb, os;\n\t.reg .b16 sfp, sl, sh;\n\t.reg .b32 sfh;\n\t"
        ".reg .pred pz;\n\t"
        "mul.rn.f32 t, $2, $5;\n\t"
        "mul.rn.f32 sfv, $3, t;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 sfp, 0f00000000, sfv;\n\t"
        "cvt.rn.f16x2.e4m3x2 sfh, sfp;\n\t"
        "mov.b32 {sl, sh}, sfh;\n\t"
        "cvt.f32.f16 sfb, sl;\n\t"
        "mul.rn.f32 t, sfb, $4;\n\t"
        "rcp.approx.ftz.f32 os, t;\n\t"
        "setp.eq.f32 pz, $2, 0f00000000;\n\t"
        "selp.f32 $1, 0f00000000, os, pz;\n\t"
        "cvt.u32.u16 $0, sfp;\n\t"
        "and.b32 $0, $0, 0xFF;\n\t}",
        "=r,=f,f,f,f,f",
        loc,
        ip,
    )
    byte = Int32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip))
    scale = Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip))
    return byte, scale


@dsl_user_op
def e2m1x4(v0, v1, v2, v3, out_scale, *, loc=None, ip=None) -> Int32:
    """NVFP4 codes of four values in the low 16 bits, element 0 in the lowest nibble."""
    return Int32(
        _asm(
            T.i32(),
            _f32([v0, v1, v2, v3, out_scale], loc, ip),
            "{\n\t.reg .f32 a, b, c, d;\n\t.reg .b8 q0, q1;\n\t.reg .b32 w;\n\t"
            "mul.rn.f32 a, $1, $5;\n\tmul.rn.f32 b, $2, $5;\n\t"
            "mul.rn.f32 c, $3, $5;\n\tmul.rn.f32 d, $4, $5;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 q0, b, a;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 q1, d, c;\n\t"
            "mov.b32 w, {q0, q1, q0, q1};\n\t"
            "and.b32 $0, w, 0xFFFF;\n\t}",
            "=r,f,f,f,f,f",
            loc,
            ip,
        )
    )


class QuantConstants:
    """Per-kernel constants of one quantized output, loaded once (they are model parameters)."""

    def __init__(self, kind: int, scale: cute.Tensor):
        self.kind = kind
        if kind == FP8:
            self.factor = rcp_rn(Float32(scale[0]))
        else:
            self.sf_scale = Float32(scale[0])
            self.rcp_sf_scale = rcp_approx_ftz(self.sf_scale)
            self.rcp_six = rcp_approx_ftz(Float32(6.0))


def quantize_vector(q: QuantConstants, values):
    """Codes of a lane's four values (FP32 holding BF16 values) and, for NVFP4, the scale byte.

    NVFP4 takes the block maximum over four consecutive lanes, so all 32 lanes of the warp
    must call this together, lanes past the row's end with zeros.
    """
    v0, v1, v2, v3 = values[0], values[1], values[2], values[3]
    if q.kind == FP8:
        return e4m3x4(v0, v1, v2, v3, q.factor), None
    vmax = abs_max4(v0, v1, v2, v3)
    vmax = max_f32(vmax, cute.arch.shuffle_sync_bfly(vmax, offset=1))
    vmax = max_f32(vmax, cute.arch.shuffle_sync_bfly(vmax, offset=2))
    byte, out_scale = nvfp4_block_scale(vmax, q.sf_scale, q.rcp_sf_scale, q.rcp_six)
    return e2m1x4(v0, v1, v2, v3, out_scale), byte


def store_codes(kind: int, data: cute.Tensor, row, vector, code):
    """Four values' codes: one 32-bit word (FP8) or one 16-bit word (NVFP4) per vector."""
    if kind == FP8:
        data[row, vector] = code
    else:
        data[row, vector] = Int16(code)


def store_scale(scales: cute.Tensor, row, vector, padded_cols: int, byte):
    scales[sf_offset(row, vector // 4, padded_cols)] = Int8(byte)


@dsl_user_op
def _st_global_u32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def zero_scale_pad(
    scales: cute.Tensor,
    rows,
    padded_cols: cutlass.Constexpr[int],
    global_tid,
    total_threads,
):
    """Zero NVFP4 128x4-swizzled scale padding rows >= ``rows`` via coalesced 32-bit stores."""
    rem = Int32(rows) & Int32(127)
    if rem != Int32(0):
        base = Int64(scales.iterator.toint()) + Int64(Int32(rows) >> Int32(7)) * Int64(
            128 * padded_cols
        )
        tile_words = Int32(32 * padded_cols)
        for w in cutlass.range(Int32(global_tid), tile_words, Int32(total_threads), unroll=1):
            r_in_tile = ((w & Int32(3)) << Int32(5)) | ((w >> Int32(2)) & Int32(31))
            if r_in_tile >= rem:
                _st_global_u32(base + Int64(w) * Int64(4), Int32(0))


def sf_offset(row, block, padded_cols: int):
    """Byte offset of scale ``(row, block)`` in the 128x4-swizzled buffer."""
    return (
        block % 4
        + (block // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (row // 128) * (128 * padded_cols)
    )


def padded_scale_cols(k: int) -> int:
    return -(-(k // SF_VEC) // 4) * 4


def padded_rows(rows: int) -> int:
    return -(-rows // 128) * 128


@dataclass(frozen=True, eq=False)
class QuantPlan:
    """Quantize a producer's rows for ``consumers``: projections of one kind and input scale.

    ``scale`` is the FP8 input scale or the NVFP4 global scale (the projection's inverse input
    scale) as a one-element FP32 tensor; ``min_rows`` is the first row count at which the
    consumers run their separate quantizer. ``skip_bf16`` is True when no consumer reads the
    BF16 tensor whenever quantized buffers are attached (and for FP8, above low-M row limits).
    """

    kind: int
    scale: torch.Tensor
    consumers: tuple
    min_rows: int
    skip_bf16: bool = False

    def wants(self, rows: int) -> bool:
        return rows >= self.min_rows


def _is_autotuner_tuning() -> bool:
    global _AUTOTUNER_CLS
    if _AUTOTUNER_CLS is None:
        from tensorrt_llm._torch.autotuner import AutoTuner

        _AUTOTUNER_CLS = AutoTuner
    return bool(_AUTOTUNER_CLS.get().is_tuning_mode)


def can_skip_bf16(plan: Optional[QuantPlan], rows: int) -> bool:
    """Whether every consumer of ``plan`` reads only the quantized buffers at ``rows``."""
    if not _SKIP_DEAD_BF16 or plan is None or not plan.skip_bf16 or not plan.wants(rows):
        return False
    if _is_autotuner_tuning():
        return False
    if plan.kind == NVFP4:
        return True
    if plan.kind == FP8:
        return rows > 32
    return False


@triton.jit
def _copy_nvfp4_tail_kernel(
    src_data,
    src_sf,
    dst_data,
    dst_sf,
    row_offset,
    rows,
    pad_row,
    DATA_I32_COLS: tl.constexpr,
    PADDED_COLS: tl.constexpr,
    BLOCK_DATA: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    dst_r = r + row_offset.to(tl.int64)
    if r < rows:
        for off in tl.static_range(0, DATA_I32_COLS, BLOCK_DATA):
            c = off + tl.arange(0, BLOCK_DATA)
            m = c < DATA_I32_COLS
            v = tl.load(src_data + r * DATA_I32_COLS + c, mask=m)
            tl.store(dst_data + dst_r * DATA_I32_COLS + c, v, mask=m)
        sf_words = PADDED_COLS // 4
        b = tl.arange(0, BLOCK_DATA)
        bm = b < sf_words
        src_off = (
            (r // 128) * (128 * sf_words)
            + b * 128
            + (r % 32) * 4
            + ((r % 128) // 32)
        )
        dst_off = (
            (dst_r // 128) * (128 * sf_words)
            + b * 128
            + (dst_r % 32) * 4
            + ((dst_r % 128) // 32)
        )
        s = tl.load(src_sf + src_off, mask=bm)
        tl.store(dst_sf + dst_off, s, mask=bm)
    elif dst_r >= pad_row.to(tl.int64):
        sf_words = PADDED_COLS // 4
        b = tl.arange(0, BLOCK_DATA)
        bm = b < sf_words
        dst_off = (
            (dst_r // 128) * (128 * sf_words)
            + b * 128
            + (dst_r % 32) * 4
            + ((dst_r % 128) // 32)
        )
        tl.store(dst_sf + dst_off, tl.zeros((BLOCK_DATA,), dtype=tl.int32), mask=bm)


def copy_nvfp4_tail(
    src_data: torch.Tensor,
    src_sf: torch.Tensor,
    dst_data: torch.Tensor,
    dst_sf: torch.Tensor,
    row_offset: int,
    rows: int,
    pad_row: int,
) -> None:
    """Copy ``rows`` NVFP4 packed codes and 128x4-swizzled scales into ``dst`` at ``row_offset``.

    Also zeroes trailing 128-row scale padding rows ``>= pad_row`` in the final scale tile.
    """
    if rows <= 0:
        return
    data_i32_cols = src_data.shape[1] // 4
    padded_cols = padded_scale_cols(src_data.shape[1] * 2)
    tail_end = padded_rows(pad_row)
    grid_rows = max(rows, tail_end - row_offset)
    block_data = max(128, triton.next_power_of_2(padded_cols // 4))
    _copy_nvfp4_tail_kernel[(grid_rows,)](
        src_data.view(torch.int32),
        src_sf.view(torch.int32),
        dst_data.view(torch.int32),
        dst_sf.view(torch.int32),
        int(row_offset),
        int(rows),
        int(pad_row),
        DATA_I32_COLS=data_i32_cols,
        PADDED_COLS=padded_cols,
        BLOCK_DATA=block_data,
        num_warps=4,
    )


@dataclass(eq=False)
class Quantized:
    plan: QuantPlan
    data: torch.Tensor  # FP8 [rows, K] e4m3, or NVFP4 [rows, K / 2] uint8 codes
    scales: Optional[torch.Tensor]  # NVFP4 swizzled E4M3 bytes, 1-D; None for FP8


_ATTR = "_shortcut_quantized"


def code_view(quantized: "Quantized") -> torch.Tensor:
    """The codes as the kernels store them: int32 per four FP8 values, int16 per four NVFP4."""
    if quantized.plan.kind == FP8:
        return quantized.data.view(torch.int32)
    return quantized.data.view(torch.int16)


def scale_view(quantized: "Quantized") -> Optional[torch.Tensor]:
    return None if quantized.scales is None else quantized.scales.view(torch.int8)


def buffers(plan: QuantPlan, rows: int, k: int, device) -> Quantized:
    if plan.kind == FP8:
        return Quantized(
            plan, torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=device), None
        )
    data = torch.empty((rows, k // 2), dtype=torch.uint8, device=device)
    scales = torch.empty(padded_rows(rows) * padded_scale_cols(k), dtype=torch.uint8, device=device)
    return Quantized(plan, data, scales)


def attach(x: torch.Tensor, quantized: Quantized) -> torch.Tensor:
    setattr(x, _ATTR, quantized)
    return x


def take(x: torch.Tensor, consumer) -> Optional[Quantized]:
    """The quantized rows of ``x`` made for ``consumer``, if a producer attached them."""
    quantized = getattr(x, _ATTR, None)
    if quantized is None or not any(c is consumer for c in quantized.plan.consumers):
        return None
    return quantized
