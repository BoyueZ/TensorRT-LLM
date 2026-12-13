# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-launch Triton clamped ReLU^2 and MTP embed+eh_norm kernels for Hopper (SM90)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    numel,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Match moe.clamped_relu2: (clamp * tanh(x.float() / clamp)).to(bf16).relu().square()
    limited = (CLAMP * libdevice.tanh(v * INV_CLAMP)).to(tl.bfloat16)
    pos = tl.maximum(limited.to(tl.float32), 0.0)
    sq = (pos * pos).to(tl.bfloat16)
    tl.store(out_ptr + offs, sq, mask=mask)


def fused_clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        limited = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)
        return limited.relu().square()
    numel = x.numel()
    out = torch.empty_like(x)
    if numel == 0:
        return out
    block = 1024
    _clamped_relu2_kernel[(triton.cdiv(numel, block),)](
        x,
        out,
        numel,
        CLAMP=float(clamp),
        INV_CLAMP=float(1.0 / clamp),
        BLOCK=block,
        num_warps=4,
    )
    return out


@triton.jit
def _clamped_relu2_scaled_inplace_kernel(
    x_ptr,
    scale_ptr,
    rows,
    cols,
    stride_r,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c0 = tl.program_id(1) * BLOCK_C
    c = c0 + tl.arange(0, BLOCK_C)
    mask = (r < rows) & (c < cols)
    sc = tl.load(scale_ptr + r, mask=r < rows, other=0.0).to(tl.float32)
    off = r * stride_r + c
    v = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    limited = (CLAMP * libdevice.tanh(v * INV_CLAMP)).to(tl.bfloat16)
    pos = tl.maximum(limited.to(tl.float32), 0.0)
    sq = (pos * pos).to(tl.bfloat16).to(tl.float32)
    tl.store(x_ptr + off, (sq * sc).to(tl.bfloat16), mask=mask)


def fused_clamped_relu2_scaled_inplace(x: torch.Tensor, scale: torch.Tensor, clamp: float) -> torch.Tensor:
    """In-place ``(clamped_relu2(x, clamp).float() * scale[:, None]).to(bf16)`` with zero temp HBM."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2 or x.stride(1) != 1:
        limited = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)
        return (limited.relu().square().float() * scale[:, None]).to(x.dtype)
    rows, cols = x.shape
    if rows == 0 or cols == 0:
        return x
    block_c = 512
    _clamped_relu2_scaled_inplace_kernel[(rows, triton.cdiv(cols, block_c))](
        x,
        scale,
        rows,
        cols,
        x.stride(0),
        CLAMP=float(clamp),
        INV_CLAMP=float(1.0 / clamp),
        BLOCK_C=block_c,
        num_warps=4,
    )
    return x


@triton.jit
def _mtp_embed_eh_norm_sm90_kernel(
    ids_ptr,
    embed_ptr,
    hidden_ptr,
    enorm_ptr,
    hnorm_ptr,
    out_ptr,
    vocab,
    h_stride,
    eps,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Grid (rows, 2): half 0 runs enorm(embed[id]), half 1 runs hnorm(hidden[row])."""
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    cols = tl.arange(0, H_PAD)
    col_ok = cols < H
    if half == 0:
        tok = tl.load(ids_ptr + row).to(tl.int64)
        tok = tl.where((tok >= 0) & (tok < vocab), tok, 0)
        x_bf = tl.load(embed_ptr + tok * H + cols, mask=col_ok, other=0.0)
        w_f = tl.load(enorm_ptr + cols, mask=col_ok, other=0.0).to(tl.float32)
    else:
        x_bf = tl.load(hidden_ptr + row * h_stride + cols, mask=col_ok, other=0.0)
        w_f = tl.load(hnorm_ptr + cols, mask=col_ok, other=0.0).to(tl.float32)
    x_f = tl.where(col_ok, x_bf.to(tl.float32), 0.0)
    inv = tl.math.rsqrt(tl.sum(x_f * x_f, axis=0) * (1.0 / H) + eps)
    out_bf = ((x_f * inv) * w_f).to(tl.bfloat16)
    tl.store(out_ptr + row * (2 * H) + half * H + cols, out_bf, mask=col_ok)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def mtp_embed_eh_norm_sm90(
    input_ids: torch.Tensor,
    embed_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    enorm: torch.Tensor,
    hnorm: torch.Tensor,
    eps: float,
) -> torch.Tensor | None:
    rows, h = hidden_states.shape
    if (
        rows <= 0
        or h > 8192
        or hidden_states.dtype != torch.bfloat16
        or embed_tokens.dtype != torch.bfloat16
        or hidden_states.stride(1) != 1
        or not embed_tokens.is_contiguous()
        or not input_ids.is_contiguous()
    ):
        return None
    out = torch.empty((rows, 2 * h), dtype=torch.bfloat16, device=hidden_states.device)
    pdl = get_env_enable_pdl()
    _mtp_embed_eh_norm_sm90_kernel[(rows, 2)](
        input_ids,
        embed_tokens,
        hidden_states,
        enorm,
        hnorm,
        out,
        embed_tokens.shape[0],
        hidden_states.stride(0),
        float(eps),
        H=h,
        H_PAD=triton.next_power_of_2(h),
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return out
