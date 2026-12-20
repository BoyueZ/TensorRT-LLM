# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) fused wide-residual stream update + 1-or-2 reads + RMSNorm in one Triton launch.

Supports in-place stream update when streams are non-broadcast (eliminating ~80+ large temporary
stream allocations per step and keeping residual streams L2-resident on H200/H100).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber


@triton.jit
def _wide_residual_sm90_kernel(
    streams_ptr,
    out_streams_ptr,
    update_ptr,
    update2_ptr,
    write_f_ptr,
    retain_f_ptr,
    r0_f_ptr,
    w0_ptr,
    out0_ptr,
    r1_f_ptr,
    w1_ptr,
    out1_ptr,
    s_stride_row,
    s_stride_stream,
    os_stride_row,
    os_stride_stream,
    u_stride_row,
    u2_stride_row,
    eps,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    HAS_WRITE: tl.constexpr,
    HAS_U2: tl.constexpr,
    STORE_STREAMS: tl.constexpr,
    NUM_READS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """One CTA per token row; handles S=3 FP32 residual streams in registers."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, H_PAD)
    mask = cols < H

    if USE_PDL:
        gdc_wait_with_memory_clobber()

    base = streams_ptr + row * s_stride_row
    s0 = tl.load(base + 0 * s_stride_stream + cols, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(base + 1 * s_stride_stream + cols, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(base + 2 * s_stride_stream + cols, mask=mask, other=0.0).to(tl.float32)

    if HAS_WRITE:
        u = tl.load(update_ptr + row * u_stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_U2:
            u2 = tl.load(update2_ptr + row * u2_stride_row + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            u = (u + u2).to(tl.bfloat16).to(tl.float32)
        rt0 = tl.load(retain_f_ptr + 0)
        rt1 = tl.load(retain_f_ptr + 1)
        rt2 = tl.load(retain_f_ptr + 2)
        wr0 = tl.load(write_f_ptr + 0)
        wr1 = tl.load(write_f_ptr + 1)
        wr2 = tl.load(write_f_ptr + 2)
        s0 = s0 * rt0 + u * wr0
        s1 = s1 * rt1 + u * wr1
        s2 = s2 * rt2 + u * wr2
        if STORE_STREAMS:
            obase = out_streams_ptr + row * os_stride_row
            tl.store(obase + 0 * os_stride_stream + cols, s0, mask=mask)
            tl.store(obase + 1 * os_stride_stream + cols, s1, mask=mask)
            tl.store(obase + 2 * os_stride_stream + cols, s2, mask=mask)

    # Read 0 + RMSNorm
    f00 = tl.load(r0_f_ptr + 0)
    f01 = tl.load(r0_f_ptr + 1)
    f02 = tl.load(r0_f_ptr + 2)
    m0 = (s0 * f00 + s1 * f01 + s2 * f02).to(tl.bfloat16).to(tl.float32)
    m0 = tl.where(mask, m0, 0.0)
    inv0 = tl.math.rsqrt(tl.sum(m0 * m0, axis=0) * (1.0 / H) + eps)
    nw0 = tl.load(w0_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out0_ptr + row * H + cols, ((m0 * inv0) * nw0).to(tl.bfloat16), mask=mask)

    if NUM_READS == 2:
        f10 = tl.load(r1_f_ptr + 0)
        f11 = tl.load(r1_f_ptr + 1)
        f12 = tl.load(r1_f_ptr + 2)
        m1 = (s0 * f10 + s1 * f11 + s2 * f12).to(tl.bfloat16).to(tl.float32)
        m1 = tl.where(mask, m1, 0.0)
        inv1 = tl.math.rsqrt(tl.sum(m1 * m1, axis=0) * (1.0 / H) + eps)
        nw1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out1_ptr + row * H + cols, ((m1 * inv1) * nw1).to(tl.bfloat16), mask=mask)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def wide_residual_norm_reads_sm90(
    streams: torch.Tensor,
    pending: tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]
    | None,
    reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    eps: float,
    *,
    store_streams: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
    """Fused wide-residual update (in-place when non-broadcast) + 1 or 2 RMSNorm reads."""
    if (
        not streams.is_cuda
        or streams.ndim != 3
        or streams.shape[1] != 3
        or streams.dtype != torch.float32
        or streams.stride(2) != 1
        or len(reads) not in (1, 2)
    ):
        return None
    rows, _, H = streams.shape
    if rows == 0 or H > 8192:
        return None
    has_write = pending is not None
    broadcast = streams.stride(1) == 0
    if has_write and store_streams:
        out_streams = (
            torch.empty((rows, 3, H), dtype=torch.float32, device=streams.device)
            if broadcast
            else streams
        )
    else:
        out_streams = streams

    has_u2 = has_write and isinstance(pending[0], tuple)
    if has_u2:
        u, u2 = pending[0]
        if u.stride(1) != 1:
            u = u.contiguous()
        if u2.stride(1) != 1:
            u2 = u2.contiguous()
    else:
        u = pending[0] if has_write else reads[0][1]
        if has_write and u.stride(1) != 1:
            u = u.contiguous()
        u2 = u
    wr = pending[1] if has_write else reads[0][0]
    rt = pending[2] if has_write else reads[0][0]

    r0_f, w0 = reads[0]
    out0 = torch.empty((rows, H), dtype=w0.dtype, device=streams.device)
    if len(reads) == 2:
        r1_f, w1 = reads[1]
        out1 = torch.empty((rows, H), dtype=w1.dtype, device=streams.device)
    else:
        r1_f, w1, out1 = r0_f, w0, out0

    pdl = get_env_enable_pdl()
    _wide_residual_sm90_kernel[(rows,)](
        streams,
        out_streams,
        u,
        u2,
        wr,
        rt,
        r0_f,
        w0,
        out0,
        r1_f,
        w1,
        out1,
        streams.stride(0),
        streams.stride(1),
        out_streams.stride(0),
        out_streams.stride(1),
        u.stride(0) if has_write else 0,
        u2.stride(0) if has_u2 else 0,
        float(eps),
        H=H,
        H_PAD=triton.next_power_of_2(H),
        HAS_WRITE=has_write,
        HAS_U2=has_u2,
        STORE_STREAMS=store_streams and has_write,
        NUM_READS=len(reads),
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    outs = [out0, out1] if len(reads) == 2 else [out0]
    return out_streams, outs


@triton.jit
def _fused_rmsnorm_sm90_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    x_stride,
    eps,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    ROUND_INPUT_BF16: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-launch RMSNorm (optionally rounding FP32 input to BF16 first for exact fc2_norm)."""
    row = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    cols = tl.arange(0, H_PAD)
    mask = cols < H
    xv = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0)
    if ROUND_INPUT_BF16:
        xf = xv.to(tl.bfloat16).to(tl.float32)
    else:
        xf = xv.to(tl.float32)
    xf = tl.where(mask, xf, 0.0)
    inv = tl.math.rsqrt(tl.sum(xf * xf, axis=0) * (1.0 / H) + eps)
    wf = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * H + cols, ((xf * inv) * wf).to(tl.bfloat16), mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _wide_residual_fp8_sm90_kernel(
    streams_ptr,
    out_streams_ptr,
    update_ptr,
    update2_ptr,
    write_f_ptr,
    retain_f_ptr,
    r0_f_ptr,
    w0_ptr,
    out0_ptr,
    aq0_ptr,
    sa0_ptr,
    r1_f_ptr,
    w1_ptr,
    out1_ptr,
    aq1_ptr,
    sa1_ptr,
    s_stride_row,
    s_stride_stream,
    os_stride_row,
    os_stride_stream,
    u_stride_row,
    u2_stride_row,
    m_pad,
    eps,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    HAS_WRITE: tl.constexpr,
    HAS_U2: tl.constexpr,
    STORE_STREAMS: tl.constexpr,
    NUM_READS: tl.constexpr,
    WRITE_BF16_0: tl.constexpr,
    WRITE_FP8_0: tl.constexpr,
    WRITE_BF16_1: tl.constexpr,
    WRITE_FP8_1: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fused wide-residual update + 1-or-2 RMSNorm reads + bit-exact inline 1x128 FP8 quant."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, H_PAD)
    mask = cols < H
    NUM_B: tl.constexpr = H_PAD // 128
    H_BLOCKS: tl.constexpr = H // 128
    kb = tl.arange(0, NUM_B)
    kb_mask = kb < H_BLOCKS

    if USE_PDL:
        gdc_wait_with_memory_clobber()

    base = streams_ptr + row * s_stride_row
    s0 = tl.load(base + 0 * s_stride_stream + cols, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(base + 1 * s_stride_stream + cols, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(base + 2 * s_stride_stream + cols, mask=mask, other=0.0).to(tl.float32)

    if HAS_WRITE:
        u = tl.load(update_ptr + row * u_stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_U2:
            u2 = tl.load(update2_ptr + row * u2_stride_row + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            u = (u + u2).to(tl.bfloat16).to(tl.float32)
        rt0 = tl.load(retain_f_ptr + 0)
        rt1 = tl.load(retain_f_ptr + 1)
        rt2 = tl.load(retain_f_ptr + 2)
        wr0 = tl.load(write_f_ptr + 0)
        wr1 = tl.load(write_f_ptr + 1)
        wr2 = tl.load(write_f_ptr + 2)
        s0 = s0 * rt0 + u * wr0
        s1 = s1 * rt1 + u * wr1
        s2 = s2 * rt2 + u * wr2
        if STORE_STREAMS:
            obase = out_streams_ptr + row * os_stride_row
            tl.store(obase + 0 * os_stride_stream + cols, s0, mask=mask)
            tl.store(obase + 1 * os_stride_stream + cols, s1, mask=mask)
            tl.store(obase + 2 * os_stride_stream + cols, s2, mask=mask)

    # Read 0 + RMSNorm (+ bit-exact inline 1x128 FP8 col-major quant)
    f00 = tl.load(r0_f_ptr + 0)
    f01 = tl.load(r0_f_ptr + 1)
    f02 = tl.load(r0_f_ptr + 2)
    m0 = (s0 * f00 + s1 * f01 + s2 * f02).to(tl.bfloat16).to(tl.float32)
    m0 = tl.where(mask, m0, 0.0)
    inv0 = tl.math.rsqrt(tl.sum(m0 * m0, axis=0) * (1.0 / H) + eps)
    nw0 = tl.load(w0_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y0_bf16 = ((m0 * inv0) * nw0).to(tl.bfloat16)
    if WRITE_BF16_0:
        tl.store(out0_ptr + row * H + cols, y0_bf16, mask=mask)
    if WRITE_FP8_0:
        y0_2d = tl.reshape(y0_bf16.to(tl.float32), (NUM_B, 128))
        amax0 = tl.maximum(tl.max(tl.abs(y0_2d), axis=1), 1e-12)
        sc0 = amax0 * (1.0 / 448.0)
        q0 = tl.reshape((y0_2d * tl.div_rn(448.0, amax0)[:, None]).to(tl.float8e4nv), (H_PAD,))
        tl.store(aq0_ptr + row * H + cols, q0, mask=mask)
        tl.store(sa0_ptr + kb.to(tl.int64) * m_pad + row, sc0, mask=kb_mask)

    if NUM_READS == 2:
        f10 = tl.load(r1_f_ptr + 0)
        f11 = tl.load(r1_f_ptr + 1)
        f12 = tl.load(r1_f_ptr + 2)
        m1 = (s0 * f10 + s1 * f11 + s2 * f12).to(tl.bfloat16).to(tl.float32)
        m1 = tl.where(mask, m1, 0.0)
        inv1 = tl.math.rsqrt(tl.sum(m1 * m1, axis=0) * (1.0 / H) + eps)
        nw1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y1_bf16 = ((m1 * inv1) * nw1).to(tl.bfloat16)
        if WRITE_BF16_1:
            tl.store(out1_ptr + row * H + cols, y1_bf16, mask=mask)
        if WRITE_FP8_1:
            y1_2d = tl.reshape(y1_bf16.to(tl.float32), (NUM_B, 128))
            amax1 = tl.maximum(tl.max(tl.abs(y1_2d), axis=1), 1e-12)
            sc1 = amax1 * (1.0 / 448.0)
            q1 = tl.reshape((y1_2d * tl.div_rn(448.0, amax1)[:, None]).to(tl.float8e4nv), (H_PAD,))
            tl.store(aq1_ptr + row * H + cols, q1, mask=mask)
            tl.store(sa1_ptr + kb.to(tl.int64) * m_pad + row, sc1, mask=kb_mask)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def wide_residual_norm_reads_fp8_sm90(
    streams: torch.Tensor,
    pending: tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]
    | None,
    reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    eps: float,
    *,
    store_streams: bool = True,
    write_bf16: tuple[bool, ...] = (True, True),
    write_fp8: tuple[bool, ...] = (True, True),
) -> tuple[torch.Tensor, list[torch.Tensor | None], list[tuple[torch.Tensor, torch.Tensor] | None]] | None:
    """Fused wide-residual update + 1-or-2 RMSNorm reads with bit-exact inline 1x128 FP8 outputs."""
    if (
        not streams.is_cuda
        or streams.ndim != 3
        or streams.shape[1] != 3
        or streams.dtype != torch.float32
        or streams.stride(2) != 1
        or len(reads) not in (1, 2)
    ):
        return None
    rows, _, H = streams.shape
    if rows == 0 or H > 8192 or (H % 128) != 0:
        return None
    h_pad = triton.next_power_of_2(H)
    has_write = pending is not None
    broadcast = streams.stride(1) == 0
    dev = streams.device
    if has_write and store_streams:
        out_streams = (
            torch.empty((rows, 3, H), dtype=torch.float32, device=dev) if broadcast else streams
        )
    else:
        out_streams = streams

    has_u2 = has_write and isinstance(pending[0], tuple)
    if has_u2:
        u, u2 = pending[0]
        if u.stride(1) != 1:
            u = u.contiguous()
        if u2.stride(1) != 1:
            u2 = u2.contiguous()
    else:
        u = pending[0] if has_write else reads[0][1]
        if has_write and u.stride(1) != 1:
            u = u.contiguous()
        u2 = u
    wr = pending[1] if has_write else reads[0][0]
    rt = pending[2] if has_write else reads[0][0]

    m_pad = ((rows + 3) // 4) * 4
    r0_f, w0 = reads[0]
    wb0 = bool(write_bf16[0])
    wf0 = bool(write_fp8[0])
    out0 = torch.empty((rows, H), dtype=w0.dtype, device=dev) if wb0 else w0
    aq0 = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=dev) if wf0 else w0
    sa0 = torch.empty((H // 128, m_pad), dtype=torch.float32, device=dev) if wf0 else r0_f

    if len(reads) == 2:
        r1_f, w1 = reads[1]
        wb1 = bool(write_bf16[1])
        wf1 = bool(write_fp8[1])
        out1 = torch.empty((rows, H), dtype=w1.dtype, device=dev) if wb1 else w1
        aq1 = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=dev) if wf1 else w1
        sa1 = torch.empty((H // 128, m_pad), dtype=torch.float32, device=dev) if wf1 else r1_f
    else:
        r1_f, w1, out1, aq1, sa1 = r0_f, w0, out0, aq0, sa0
        wb1, wf1 = False, False

    if rows >= 512:
        from .cute_sm90 import wide_residual_cute_sm90

        if wide_residual_cute_sm90(
            streams,
            out_streams,
            u,
            u2,
            wr,
            rt,
            r0_f,
            w0,
            out0,
            aq0,
            sa0,
            r1_f,
            w1,
            out1,
            aq1,
            sa1,
            rows=rows,
            hidden=H,
            m_pad=m_pad,
            eps=float(eps),
            num_reads=len(reads),
            has_write=has_write,
            has_u2=has_u2,
            store_streams=store_streams and has_write,
            wb0=wb0,
            wf0=wf0,
            wb1=wb1,
            wf1=wf1,
        ):
            bf_outs: list[torch.Tensor | None] = [out0 if wb0 else None]
            fp8_outs: list[tuple[torch.Tensor, torch.Tensor] | None] = [
                (aq0, sa0) if wf0 else None
            ]
            if len(reads) == 2:
                bf_outs.append(out1 if wb1 else None)
                fp8_outs.append((aq1, sa1) if wf1 else None)
            return out_streams, bf_outs, fp8_outs

    pdl = get_env_enable_pdl()
    _wide_residual_fp8_sm90_kernel[(rows,)](
        streams,
        out_streams,
        u,
        u2,
        wr,
        rt,
        r0_f,
        w0,
        out0,
        aq0,
        sa0,
        r1_f,
        w1,
        out1,
        aq1,
        sa1,
        streams.stride(0),
        streams.stride(1),
        out_streams.stride(0),
        out_streams.stride(1),
        u.stride(0) if has_write else 0,
        u2.stride(0) if has_u2 else 0,
        m_pad,
        float(eps),
        H=H,
        H_PAD=h_pad,
        HAS_WRITE=has_write,
        HAS_U2=has_u2,
        STORE_STREAMS=store_streams and has_write,
        NUM_READS=len(reads),
        WRITE_BF16_0=wb0,
        WRITE_FP8_0=wf0,
        WRITE_BF16_1=wb1,
        WRITE_FP8_1=wf1,
        USE_PDL=pdl,
        num_warps=(32 if rows <= 64 else 16) if h_pad >= 8192 else 8,
        launch_pdl=pdl,
    )
    bf_outs: list[torch.Tensor | None] = [out0 if wb0 else None]
    fp8_outs: list[tuple[torch.Tensor, torch.Tensor] | None] = [(aq0, sa0) if wf0 else None]
    if len(reads) == 2:
        bf_outs.append(out1 if wb1 else None)
        fp8_outs.append((aq1, sa1) if wf1 else None)
    return out_streams, bf_outs, fp8_outs


@triton.jit
def _fused_rmsnorm_fp8_sm90_kernel(
    x_ptr,
    w_ptr,
    aq_ptr,
    sa_ptr,
    x_stride,
    m_pad,
    eps,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    ROUND_INPUT_BF16: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-launch RMSNorm + bit-exact inline 1x128 col-major FP8 quant (zero BF16 round-trip!)."""
    row = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    cols = tl.arange(0, H_PAD)
    mask = cols < H
    NUM_B: tl.constexpr = H_PAD // 128
    H_BLOCKS: tl.constexpr = H // 128
    kb = tl.arange(0, NUM_B)
    kb_mask = kb < H_BLOCKS

    xv = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0)
    if ROUND_INPUT_BF16:
        xf = xv.to(tl.bfloat16).to(tl.float32)
    else:
        xf = xv.to(tl.float32)
    xf = tl.where(mask, xf, 0.0)
    inv = tl.math.rsqrt(tl.sum(xf * xf, axis=0) * (1.0 / H) + eps)
    wf = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y_bf16 = ((xf * inv) * wf).to(tl.bfloat16)
    y_2d = tl.reshape(y_bf16.to(tl.float32), (NUM_B, 128))
    amax = tl.maximum(tl.max(tl.abs(y_2d), axis=1), 1e-12)
    sc = amax * (1.0 / 448.0)
    q = tl.reshape((y_2d * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv), (H_PAD,))
    tl.store(aq_ptr + row * H + cols, q, mask=mask)
    tl.store(sa_ptr + kb.to(tl.int64) * m_pad + row, sc, mask=kb_mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_rmsnorm_fp8_sm90(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, round_input_bf16: bool = False
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-launch RMSNorm emitting (aq [M, H] e4m3, sa_cm [H//128, M_pad] fp32) for DeepGEMM."""
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.stride(1) != 1
        or weight.dtype != torch.bfloat16
        or x.shape[0] == 0
        or x.shape[1] > 8192
        or (x.shape[1] % 128) != 0
    ):
        return None
    rows, H = x.shape
    m_pad = ((rows + 3) // 4) * 4
    dev = x.device
    aq = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=dev)
    sa = torch.empty((H // 128, m_pad), dtype=torch.float32, device=dev)
    pdl = get_env_enable_pdl()
    _fused_rmsnorm_fp8_sm90_kernel[(rows,)](
        x,
        weight,
        aq,
        sa,
        x.stride(0),
        m_pad,
        float(eps),
        H=H,
        H_PAD=triton.next_power_of_2(H),
        ROUND_INPUT_BF16=round_input_bf16,
        USE_PDL=pdl,
        num_warps=4 if H <= 1024 else 8,
        launch_pdl=pdl,
    )
    return aq, sa


def fused_rmsnorm_sm90(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, round_input_bf16: bool = False
) -> torch.Tensor | None:
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.stride(1) != 1
        or weight.dtype != torch.bfloat16
        or x.shape[0] == 0
        or x.shape[1] > 8192
    ):
        return None
    rows, H = x.shape
    out = torch.empty((rows, H), dtype=torch.bfloat16, device=x.device)
    pdl = get_env_enable_pdl()
    _fused_rmsnorm_sm90_kernel[(rows,)](
        x,
        weight,
        out,
        x.stride(0),
        float(eps),
        H=H,
        H_PAD=triton.next_power_of_2(H),
        ROUND_INPUT_BF16=round_input_bf16,
        USE_PDL=pdl,
        num_warps=4 if H <= 4096 else 8,
        launch_pdl=pdl,
    )
    return out


@triton.jit
def _fused_add_rmsnorm_sm90_kernel(
    x_ptr,
    a_ptr,
    b_ptr,
    w_ptr,
    x_out_ptr,
    norm_out_ptr,
    x_stride,
    a_stride,
    b_stride,
    xo_stride,
    no_stride,
    eps,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    HAS_B: tl.constexpr,
    STORE_X: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-launch fused x + a (+ b) residual add + RMSNorm."""
    row = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    cols = tl.arange(0, H_PAD)
    mask = cols < H
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + row * a_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_B:
        b = tl.load(b_ptr + row * b_stride + cols, mask=mask, other=0.0).to(tl.float32)
        s = (x + (a + b).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    else:
        s = (x + a).to(tl.bfloat16)
    if STORE_X:
        tl.store(x_out_ptr + row * xo_stride + cols, s, mask=mask)
    sf = tl.where(mask, s.to(tl.float32), 0.0)
    wf = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(sf * sf, axis=0) * (1.0 / H) + eps)
    y = ((sf * inv).to(tl.bfloat16).to(tl.float32) * wf).to(tl.bfloat16)
    tl.store(norm_out_ptr + row * no_stride + cols, y, mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_add_rmsnorm_sm90(
    x: torch.Tensor,
    a: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    b: torch.Tensor | None = None,
    store_x: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Single-launch fused residual add (2- or 3-way) + RMSNorm for BF16 hidden states."""
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.shape != a.shape
        or x.stride(1) != 1
        or a.stride(1) != 1
        or x.shape[0] == 0
        or x.shape[1] > 8192
    ):
        return None
    has_b = b is not None
    if has_b:
        if b.dtype != torch.bfloat16 or b.shape != x.shape or b.stride(1) != 1:
            return None
        b_t = b
    else:
        b_t = a
    rows, H = x.shape
    h_pad = triton.next_power_of_2(H)
    dev = x.device
    x_out = torch.empty((rows, H), dtype=torch.bfloat16, device=dev) if store_x else x
    norm_out = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    pdl = get_env_enable_pdl()
    _fused_add_rmsnorm_sm90_kernel[(rows,)](
        x,
        a,
        b_t,
        weight,
        x_out,
        norm_out,
        x.stride(0),
        a.stride(0),
        b_t.stride(0) if has_b else 0,
        x_out.stride(0),
        norm_out.stride(0),
        float(eps),
        H=H,
        H_PAD=h_pad,
        HAS_B=has_b,
        STORE_X=store_x,
        USE_PDL=pdl,
        num_warps=4 if h_pad <= 4096 else 8,
        launch_pdl=pdl,
    )
    return (x_out, norm_out) if store_x else norm_out
