# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP output gate and per-head RMSNorm in one launch, with the bits of the PyTorch tail.

The reference gates the BF16 recurrence output with ``silu`` of the BF16 gate in FP32,
normalizes each head with an FP32 mean of squares and rounds once after the FP32 weight
multiply. ATen sums a head of at most ``MAX_HEAD_DIM`` elements by pairing elements at halving
offsets (one or two warps, no vector loads), so the kernel adds the squares in that butterfly.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

MAX_HEAD_DIM = 64


@triton.jit
def _gated_rmsnorm(
    x,
    z,
    weight,
    out,
    x_stride,
    z_stride,
    HEADS: tl.constexpr,
    DV: tl.constexpr,
    LEVELS: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    col = tl.arange(0, DV)
    channel = head * DV + col
    value = tl.load(x + row * x_stride + channel).to(tl.float32)
    gate = tl.load(z + row * z_stride + channel).to(tl.float32)
    scale = tl.load(weight + channel).to(tl.float32)
    # F.silu on FP32: x / (1 + expf(-x)) with an IEEE division.
    gated = value * tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    squares = gated * gated
    for level in tl.static_range(LEVELS):
        squares += tl.gather(squares, col ^ ((DV // 2) >> level), axis=0)
    # The mean factor 1 / DV is exact for a power of two.
    normalized = gated * libdevice.rsqrt(squares * (1.0 / DV) + EPS)
    tl.store(out + (row * HEADS + head) * DV + col, normalized * scale)


def supports_gated_rmsnorm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (x.is_cuda and x.ndim == 3 and z.ndim == 2):
        return False
    rows, heads, dv = x.shape
    return (
        x.dtype == z.dtype == weight.dtype == torch.bfloat16
        and 2 <= dv <= MAX_HEAD_DIM
        and dv & (dv - 1) == 0
        and x.is_contiguous()
        and z.shape == (rows, heads * dv)
        and z.stride(1) == 1
        and weight.shape == (heads * dv,)
        and weight.is_contiguous()
        and z.device == weight.device == x.device
    )


@triton.jit
def _gated_rmsnorm_fp8_pair(
    x,
    z,
    weight,
    aq_ptr,
    sa_ptr,
    x_stride,
    z_stride,
    m_pad,
    HEADS: tl.constexpr,
    DV: tl.constexpr,
    LEVELS: tl.constexpr,
    EPS: tl.constexpr,
):
    """Fuse 2x DV=64 heads (= 128 cols) of gated RMSNorm + bit-exact 1x128 FP8 col-major quant."""
    row = tl.program_id(0).to(tl.int64)
    pair = tl.program_id(1)
    h0 = pair * 2
    h1 = h0 + 1
    col = tl.arange(0, DV)

    c0 = h0 * DV + col
    v0 = tl.load(x + row * x_stride + c0).to(tl.float32)
    g0 = tl.load(z + row * z_stride + c0).to(tl.float32)
    w0 = tl.load(weight + c0).to(tl.float32)
    gated0 = v0 * tl.div_rn(g0, 1.0 + libdevice.exp(-g0))
    sq0 = gated0 * gated0
    for level in tl.static_range(LEVELS):
        sq0 += tl.gather(sq0, col ^ ((DV // 2) >> level), axis=0)
    y0 = (gated0 * libdevice.rsqrt(sq0 * (1.0 / DV) + EPS) * w0).to(tl.bfloat16).to(tl.float32)

    c1 = h1 * DV + col
    v1 = tl.load(x + row * x_stride + c1).to(tl.float32)
    g1 = tl.load(z + row * z_stride + c1).to(tl.float32)
    w1 = tl.load(weight + c1).to(tl.float32)
    gated1 = v1 * tl.div_rn(g1, 1.0 + libdevice.exp(-g1))
    sq1 = gated1 * gated1
    for level in tl.static_range(LEVELS):
        sq1 += tl.gather(sq1, col ^ ((DV // 2) >> level), axis=0)
    y1 = (gated1 * libdevice.rsqrt(sq1 * (1.0 / DV) + EPS) * w1).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.maximum(tl.max(tl.abs(y0), axis=0), tl.max(tl.abs(y1), axis=0)), 1e-12)
    sc = amax * (1.0 / 448.0)
    inv_sc = tl.div_rn(448.0, amax)
    q0 = (y0 * inv_sc).to(tl.float8e4nv)
    q1 = (y1 * inv_sc).to(tl.float8e4nv)
    base_out = aq_ptr + row * (HEADS * DV)
    tl.store(base_out + c0, q0)
    tl.store(base_out + c1, q1)
    tl.store(sa_ptr + pair.to(tl.int64) * m_pad + row, sc)


@triton.jit
def _gated_rmsnorm_fp8_pair_tiled(
    x,
    z,
    weight,
    aq_ptr,
    sa_ptr,
    M,
    x_stride,
    z_stride,
    m_pad,
    HEADS: tl.constexpr,
    DV: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Tiled BLOCK_R x 2-head gated RMSNorm + 1x128 FP8 quant (reuses weights & coalesces sa writes)."""
    r0 = tl.program_id(0).to(tl.int64) * BLOCK_R
    pair = tl.program_id(1)
    h0 = pair * 2
    h1 = h0 + 1
    rows = r0 + tl.arange(0, BLOCK_R)
    r_mask = rows < M
    col = tl.arange(0, DV)

    c0 = h0 * DV + col
    w0 = tl.load(weight + c0).to(tl.float32)
    v0 = tl.load(x + rows[:, None] * x_stride + c0[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    g0 = tl.load(z + rows[:, None] * z_stride + c0[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    gated0 = v0 * tl.div_rn(g0, 1.0 + libdevice.exp(-g0))
    sq0 = tl.sum(gated0 * gated0, axis=1, keep_dims=True)
    y0 = (gated0 * libdevice.rsqrt(sq0 * (1.0 / DV) + EPS) * w0[None, :]).to(tl.bfloat16).to(tl.float32)

    c1 = h1 * DV + col
    w1 = tl.load(weight + c1).to(tl.float32)
    v1 = tl.load(x + rows[:, None] * x_stride + c1[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    g1 = tl.load(z + rows[:, None] * z_stride + c1[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    gated1 = v1 * tl.div_rn(g1, 1.0 + libdevice.exp(-g1))
    sq1 = tl.sum(gated1 * gated1, axis=1, keep_dims=True)
    y1 = (gated1 * libdevice.rsqrt(sq1 * (1.0 / DV) + EPS) * w1[None, :]).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.maximum(tl.max(tl.abs(y0), axis=1), tl.max(tl.abs(y1), axis=1)), 1e-12)
    sc = amax * (1.0 / 448.0)
    inv_sc = tl.div_rn(448.0, amax)[:, None]
    q0 = (y0 * inv_sc).to(tl.float8e4nv)
    q1 = (y1 * inv_sc).to(tl.float8e4nv)
    base_out = aq_ptr + rows[:, None] * (HEADS * DV)
    tl.store(base_out + c0[None, :], q0, mask=r_mask[:, None])
    tl.store(base_out + c1[None, :], q1, mask=r_mask[:, None])
    tl.store(sa_ptr + pair.to(tl.int64) * m_pad + rows, sc, mask=r_mask)


def gated_rmsnorm_fp8_sm90(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Bit-exact fused gated_rmsnorm -> (aq [rows, H] e4m3, sa_cm [H//128, M_pad] fp32) for DeepGEMM."""
    if not supports_gated_rmsnorm(x, z, weight):
        return None
    rows, heads, dv = x.shape
    if dv != 64 or (heads % 2) != 0 or rows == 0:
        return None
    H = heads * dv
    dev = x.device
    if out_fp8 is not None:
        aq, sa = out_fp8
        m_pad = int(sa.stride(0))
    else:
        m_pad = ((rows + 3) // 4) * 4
        aq = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=dev)
        sa = torch.empty((H // 128, m_pad), dtype=torch.float32, device=dev)
    if rows > 32:
        br = 16 if rows > 1024 else (8 if rows > 128 else 4)
        _gated_rmsnorm_fp8_pair_tiled[(triton.cdiv(rows, br), heads // 2)](
            x,
            z,
            weight,
            aq,
            sa,
            rows,
            x.stride(0),
            z.stride(0),
            m_pad,
            HEADS=heads,
            DV=dv,
            EPS=float(eps),
            BLOCK_R=br,
            num_warps=4,
        )
    else:
        _gated_rmsnorm_fp8_pair[(rows, heads // 2)](
            x,
            z,
            weight,
            aq,
            sa,
            x.stride(0),
            z.stride(0),
            m_pad,
            HEADS=heads,
            DV=dv,
            LEVELS=dv.bit_length() - 1,
            EPS=float(eps),
            num_warps=1,
            enable_fp_fusion=False,
        )
    return aq, sa


@triton.jit
def _gated_rmsnorm_tiled(
    x,
    z,
    weight,
    out,
    M,
    x_stride,
    z_stride,
    HEADS: tl.constexpr,
    DV: tl.constexpr,
    LEVELS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Bit-exact tiled BLOCK_R x 1-head BF16 gated RMSNorm matching ATen butterfly reduction."""
    r0 = tl.program_id(0).to(tl.int64) * BLOCK_R
    head = tl.program_id(1)
    rows = r0 + tl.arange(0, BLOCK_R)
    r_mask = rows < M
    col = tl.arange(0, DV)
    channel = head * DV + col
    scale = tl.load(weight + channel).to(tl.float32)
    value = tl.load(
        x + rows[:, None] * x_stride + channel[None, :],
        mask=r_mask[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    gate = tl.load(
        z + rows[:, None] * z_stride + channel[None, :],
        mask=r_mask[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    gated = value * tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    squares = gated * gated
    for level in tl.static_range(LEVELS):
        idx = col ^ ((DV // 2) >> level)
        squares += tl.gather(squares, tl.broadcast_to(idx[None, :], (BLOCK_R, DV)), axis=1)
    normalized = gated * libdevice.rsqrt(squares * (1.0 / DV) + EPS)
    tl.store(
        out + (rows[:, None] * HEADS + head) * DV + col[None, :],
        normalized * scale[None, :],
        mask=r_mask[:, None],
        cache_modifier=".cs",
    )


@triton.jit
def _gated_rmsnorm_mh(
    x,
    z,
    weight,
    out,
    x_stride,
    z_stride,
    HEADS: tl.constexpr,
    DV: tl.constexpr,
    LEVELS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h0 = tl.program_id(1) * BLOCK_H
    hs = h0 + tl.arange(0, BLOCK_H)
    h_mask = hs < HEADS
    col = tl.arange(0, DV)
    chan = hs[:, None] * DV + col[None, :]
    scale = tl.load(weight + chan, mask=h_mask[:, None], other=0.0).to(tl.float32)
    value = tl.load(x + row * x_stride + chan, mask=h_mask[:, None], other=0.0).to(tl.float32)
    gate = tl.load(z + row * z_stride + chan, mask=h_mask[:, None], other=0.0).to(tl.float32)
    gated = value * tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    squares = gated * gated
    for level in tl.static_range(LEVELS):
        idx = col ^ ((DV // 2) >> level)
        squares += tl.gather(squares, tl.broadcast_to(idx[None, :], (BLOCK_H, DV)), axis=1)
    normalized = gated * libdevice.rsqrt(squares * (1.0 / DV) + EPS)
    tl.store(out + row * (HEADS * DV) + chan, normalized * scale, mask=h_mask[:, None])


def gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
):
    """``[rows, heads * dv]`` BF16 output for ``x`` of ``[rows, heads, dv]`` and gate ``z``."""
    rows, heads, dv = x.shape
    if out is None:
        out = torch.empty((rows, heads * dv), dtype=x.dtype, device=x.device)
    if rows > 128 and dv == 64:
        from .cute_sm90 import gated_rmsnorm_cute_sm90

        if gated_rmsnorm_cute_sm90(x, z, weight, eps, out):
            return out
    if rows >= 512 and dv > 0 and (dv & (dv - 1)) == 0:
        br = 16
        _gated_rmsnorm_tiled[(triton.cdiv(rows, br), heads)](
            x,
            z,
            weight,
            out,
            rows,
            x.stride(0),
            z.stride(0),
            HEADS=heads,
            DV=dv,
            LEVELS=dv.bit_length() - 1,
            EPS=float(eps),
            BLOCK_R=br,
            num_warps=4,
            enable_fp_fusion=False,
        )
    elif rows >= 12 and heads >= 4 and dv > 0 and (dv & (dv - 1)) == 0:
        _gated_rmsnorm_mh[(rows, triton.cdiv(heads, 4))](
            x,
            z,
            weight,
            out,
            x.stride(0),
            z.stride(0),
            HEADS=heads,
            DV=dv,
            LEVELS=dv.bit_length() - 1,
            EPS=float(eps),
            BLOCK_H=4,
            num_warps=4,
            enable_fp_fusion=False,
        )
    elif rows:
        _gated_rmsnorm[(rows, heads)](
            x,
            z,
            weight,
            out,
            x.stride(0),
            z.stride(0),
            HEADS=heads,
            DV=dv,
            LEVELS=dv.bit_length() - 1,
            EPS=float(eps),
            num_warps=1,
            enable_fp_fusion=False,
        )
    return out
