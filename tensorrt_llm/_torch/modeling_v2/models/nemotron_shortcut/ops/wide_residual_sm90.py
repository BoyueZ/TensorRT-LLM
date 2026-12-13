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
    eps,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    HAS_WRITE: tl.constexpr,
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
    pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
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

    u = pending[0] if has_write else reads[0][1]
    wr = pending[1] if has_write else reads[0][0]
    rt = pending[2] if has_write else reads[0][0]
    if has_write and u.stride(1) != 1:
        u = u.contiguous()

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
        float(eps),
        H=H,
        H_PAD=triton.next_power_of_2(H),
        HAS_WRITE=has_write,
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
        num_warps=4 if H <= 1024 else 8,
        launch_pdl=pdl,
    )
    return out
