# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coalesced channel-last Triton causal conv1d (width=4, SiLU) + fused conv_state/conv_ring update."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .rubin_tcgen05 import is_sm107

_FAST_CONV_PREFILL = os.environ.get("SHORTCUT_RUBIN_FAST_CONV_PREFILL", "1") == "1"
_FUSED_CONV_QK_L2NORM_ENV = "TLLM_SHORTCUT_SM107_FUSED_CONV_QK_L2NORM"
_SM107_CUTE_CONV_PREFILL = os.environ.get("TLLM_SHORTCUT_SM107_CUTE_CONV_PREFILL", "1") == "1"


@triton.jit
def _qk_l2norm(
    y,
    BLOCK_C: tl.constexpr,
    DK: tl.constexpr,
    L2_EPS: tl.constexpr,
):
    if BLOCK_C == DK:
        inv = tl.math.rsqrt(tl.sum(y * y, axis=0) + L2_EPS)
        return y * inv
    y2 = tl.reshape(y, (BLOCK_C // DK, DK))
    inv = tl.math.rsqrt(tl.sum(y2 * y2, axis=1)[:, None] + L2_EPS)
    return tl.reshape(y2 * inv, (BLOCK_C,))


@triton.jit
def _causal_conv1d_w4_silu_unroll4_kernel(
    x_ptr,
    w_ptr,
    state_ptr,
    offsets_ptr,
    slots_ptr,
    resumed_ptr,
    out_ptr,
    x_stride_t,
    w_stride_c,
    s_stride_slot,
    s_stride_c,
    s_stride_k,
    o_stride_t,
    C,
    n_chunks,
    qk_start,
    T_CHUNK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FUSE_QK_L2NORM: tl.constexpr,
    DK: tl.constexpr,
    L2_EPS: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_rn = tl.program_id(1)
    r = pid_rn // n_chunks
    chunk = pid_rn - r * n_chunks

    t0 = tl.load(offsets_ptr + r)
    t1 = tl.load(offsets_ptr + r + 1)
    seq_len = t1 - t0
    c_start = chunk * T_CHUNK
    if c_start >= seq_len:
        return
    c_end = tl.minimum(c_start + T_CHUNK, seq_len)

    blk_c0 = pid_c * BLOCK_C
    c = blk_c0 + tl.arange(0, BLOCK_C)
    c_ok = c < C
    c64 = c.to(tl.int64)

    w_base = w_ptr + c64 * w_stride_c
    w0 = tl.load(w_base + 0, mask=c_ok, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1, mask=c_ok, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2, mask=c_ok, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3, mask=c_ok, other=0.0).to(tl.float32)

    slot = tl.load(slots_ptr + r).to(tl.int64)
    has_init = (tl.load(resumed_ptr + r) != 0) & (slot >= 0)
    s_base = state_ptr + tl.maximum(slot, 0) * s_stride_slot + c64 * s_stride_c

    p0 = c_start - 3
    if p0 >= 0:
        h0 = tl.load(x_ptr + (t0 + p0).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h0 = tl.load(s_base + (3 + p0) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h0 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p1 = c_start - 2
    if p1 >= 0:
        h1 = tl.load(x_ptr + (t0 + p1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h1 = tl.load(s_base + (3 + p1) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h1 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p2 = c_start - 1
    if p2 >= 0:
        h2 = tl.load(x_ptr + (t0 + p2).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h2 = tl.load(s_base + (3 + p2) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    k_full_end = c_start + ((c_end - c_start) // 4) * 4
    LOG2E: tl.constexpr = 1.4426950408889634
    if FUSE_QK_L2NORM and (blk_c0 + BLOCK_C > qk_start):
        need_mask = blk_c0 < qk_start
        for k in range(c_start, k_full_end, 4):
            tk = (t0 + k).to(tl.int64)
            x0 = tl.load(
                x_ptr + tk * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x1 = tl.load(
                x_ptr + (tk + 1) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x2 = tl.load(
                x_ptr + (tk + 2) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x3 = tl.load(
                x_ptr + (tk + 3) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            a0 = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x0
            s0 = a0 / (1.0 + tl.math.exp2(-a0 * LOG2E))
            n0 = _qk_l2norm(s0, BLOCK_C, DK, L2_EPS)
            y0 = (tl.where(c >= qk_start, n0, s0) if need_mask else n0).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + tk * o_stride_t + c64, y0, mask=c_ok)

            a1 = w0 * h1 + w1 * h2 + w2 * x0 + w3 * x1
            s1 = a1 / (1.0 + tl.math.exp2(-a1 * LOG2E))
            n1 = _qk_l2norm(s1, BLOCK_C, DK, L2_EPS)
            y1 = (tl.where(c >= qk_start, n1, s1) if need_mask else n1).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + (tk + 1) * o_stride_t + c64, y1, mask=c_ok)

            a2 = w0 * h2 + w1 * x0 + w2 * x1 + w3 * x2
            s2 = a2 / (1.0 + tl.math.exp2(-a2 * LOG2E))
            n2 = _qk_l2norm(s2, BLOCK_C, DK, L2_EPS)
            y2 = (tl.where(c >= qk_start, n2, s2) if need_mask else n2).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + (tk + 2) * o_stride_t + c64, y2, mask=c_ok)

            a3 = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
            s3 = a3 / (1.0 + tl.math.exp2(-a3 * LOG2E))
            n3 = _qk_l2norm(s3, BLOCK_C, DK, L2_EPS)
            y3 = (tl.where(c >= qk_start, n3, s3) if need_mask else n3).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + (tk + 3) * o_stride_t + c64, y3, mask=c_ok)
            h0 = x1
            h1 = x2
            h2 = x3

        for k in range(k_full_end, c_end):
            t64 = (t0 + k).to(tl.int64)
            xc = tl.load(
                x_ptr + t64 * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc
            sc = acc / (1.0 + tl.math.exp2(-acc * LOG2E))
            nc = _qk_l2norm(sc, BLOCK_C, DK, L2_EPS)
            y = (tl.where(c >= qk_start, nc, sc) if need_mask else nc).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + t64 * o_stride_t + c64, y, mask=c_ok)
            h0 = h1
            h1 = h2
            h2 = xc
    else:
        for k in range(c_start, k_full_end, 4):
            tk = (t0 + k).to(tl.int64)
            x0 = tl.load(
                x_ptr + tk * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x1 = tl.load(
                x_ptr + (tk + 1) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x2 = tl.load(
                x_ptr + (tk + 2) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x3 = tl.load(
                x_ptr + (tk + 3) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            a0 = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x0
            a1 = w0 * h1 + w1 * h2 + w2 * x0 + w3 * x1
            a2 = w0 * h2 + w1 * x0 + w2 * x1 + w3 * x2
            a3 = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
            y0 = (a0 / (1.0 + tl.math.exp2(-a0 * LOG2E))).to(out_ptr.dtype.element_ty)
            y1 = (a1 / (1.0 + tl.math.exp2(-a1 * LOG2E))).to(out_ptr.dtype.element_ty)
            y2 = (a2 / (1.0 + tl.math.exp2(-a2 * LOG2E))).to(out_ptr.dtype.element_ty)
            y3 = (a3 / (1.0 + tl.math.exp2(-a3 * LOG2E))).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + tk * o_stride_t + c64, y0, mask=c_ok)
            tl.store(out_ptr + (tk + 1) * o_stride_t + c64, y1, mask=c_ok)
            tl.store(out_ptr + (tk + 2) * o_stride_t + c64, y2, mask=c_ok)
            tl.store(out_ptr + (tk + 3) * o_stride_t + c64, y3, mask=c_ok)
            h0 = x1
            h1 = x2
            h2 = x3

        for k in range(k_full_end, c_end):
            t64 = (t0 + k).to(tl.int64)
            xc = tl.load(
                x_ptr + t64 * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc
            y = (acc / (1.0 + tl.math.exp2(-acc * LOG2E))).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + t64 * o_stride_t + c64, y, mask=c_ok)
            h0 = h1
            h1 = h2
            h2 = xc


@triton.jit
def _causal_conv1d_w4_silu_unroll4_compact_kernel(
    x_ptr,
    w_ptr,
    state_ptr,
    offsets_ptr,
    slots_ptr,
    resumed_ptr,
    out_ptr,
    chunk_req_ptr,
    chunk_off_ptr,
    x_stride_t,
    w_stride_c,
    s_stride_slot,
    s_stride_c,
    s_stride_k,
    o_stride_t,
    C,
    qk_start,
    T_CHUNK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FUSE_QK_L2NORM: tl.constexpr,
    DK: tl.constexpr,
    L2_EPS: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_k = tl.program_id(1)
    r = tl.load(chunk_req_ptr + pid_k)
    c_start = tl.load(chunk_off_ptr + pid_k)

    t0 = tl.load(offsets_ptr + r)
    t1 = tl.load(offsets_ptr + r + 1)
    seq_len = t1 - t0
    if c_start >= seq_len:
        return
    c_end = tl.minimum(c_start + T_CHUNK, seq_len)

    blk_c0 = pid_c * BLOCK_C
    c = blk_c0 + tl.arange(0, BLOCK_C)
    c_ok = c < C
    c64 = c.to(tl.int64)

    w_base = w_ptr + c64 * w_stride_c
    w0 = tl.load(w_base + 0, mask=c_ok, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1, mask=c_ok, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2, mask=c_ok, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3, mask=c_ok, other=0.0).to(tl.float32)

    slot = tl.load(slots_ptr + r).to(tl.int64)
    has_init = (tl.load(resumed_ptr + r) != 0) & (slot >= 0)
    s_base = state_ptr + tl.maximum(slot, 0) * s_stride_slot + c64 * s_stride_c

    p0 = c_start - 3
    if p0 >= 0:
        h0 = tl.load(x_ptr + (t0 + p0).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h0 = tl.load(s_base + (3 + p0) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h0 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p1 = c_start - 2
    if p1 >= 0:
        h1 = tl.load(x_ptr + (t0 + p1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h1 = tl.load(s_base + (3 + p1) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h1 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p2 = c_start - 1
    if p2 >= 0:
        h2 = tl.load(x_ptr + (t0 + p2).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h2 = tl.load(s_base + (3 + p2) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    k_full_end = c_start + ((c_end - c_start) // 4) * 4
    LOG2E: tl.constexpr = 1.4426950408889634
    if FUSE_QK_L2NORM and (blk_c0 + BLOCK_C > qk_start):
        need_mask = blk_c0 < qk_start
        for k in range(c_start, k_full_end, 4):
            tk = (t0 + k).to(tl.int64)
            x0 = tl.load(
                x_ptr + tk * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x1 = tl.load(
                x_ptr + (tk + 1) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x2 = tl.load(
                x_ptr + (tk + 2) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x3 = tl.load(
                x_ptr + (tk + 3) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            a0 = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x0
            s0 = a0 / (1.0 + tl.math.exp2(-a0 * LOG2E))
            n0 = _qk_l2norm(s0, BLOCK_C, DK, L2_EPS)
            y0 = (tl.where(c >= qk_start, n0, s0) if need_mask else n0).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + tk * o_stride_t + c64, y0, mask=c_ok)

            a1 = w0 * h1 + w1 * h2 + w2 * x0 + w3 * x1
            s1 = a1 / (1.0 + tl.math.exp2(-a1 * LOG2E))
            n1 = _qk_l2norm(s1, BLOCK_C, DK, L2_EPS)
            y1 = (tl.where(c >= qk_start, n1, s1) if need_mask else n1).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + (tk + 1) * o_stride_t + c64, y1, mask=c_ok)

            a2 = w0 * h2 + w1 * x0 + w2 * x1 + w3 * x2
            s2 = a2 / (1.0 + tl.math.exp2(-a2 * LOG2E))
            n2 = _qk_l2norm(s2, BLOCK_C, DK, L2_EPS)
            y2 = (tl.where(c >= qk_start, n2, s2) if need_mask else n2).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + (tk + 2) * o_stride_t + c64, y2, mask=c_ok)

            a3 = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
            s3 = a3 / (1.0 + tl.math.exp2(-a3 * LOG2E))
            n3 = _qk_l2norm(s3, BLOCK_C, DK, L2_EPS)
            y3 = (tl.where(c >= qk_start, n3, s3) if need_mask else n3).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + (tk + 3) * o_stride_t + c64, y3, mask=c_ok)
            h0 = x1
            h1 = x2
            h2 = x3

        for k in range(k_full_end, c_end):
            t64 = (t0 + k).to(tl.int64)
            xc = tl.load(
                x_ptr + t64 * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc
            sc = acc / (1.0 + tl.math.exp2(-acc * LOG2E))
            nc = _qk_l2norm(sc, BLOCK_C, DK, L2_EPS)
            y = (tl.where(c >= qk_start, nc, sc) if need_mask else nc).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + t64 * o_stride_t + c64, y, mask=c_ok)
            h0 = h1
            h1 = h2
            h2 = xc
    else:
        for k in range(c_start, k_full_end, 4):
            tk = (t0 + k).to(tl.int64)
            x0 = tl.load(
                x_ptr + tk * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x1 = tl.load(
                x_ptr + (tk + 1) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x2 = tl.load(
                x_ptr + (tk + 2) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x3 = tl.load(
                x_ptr + (tk + 3) * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            a0 = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x0
            a1 = w0 * h1 + w1 * h2 + w2 * x0 + w3 * x1
            a2 = w0 * h2 + w1 * x0 + w2 * x1 + w3 * x2
            a3 = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
            y0 = (a0 / (1.0 + tl.math.exp2(-a0 * LOG2E))).to(out_ptr.dtype.element_ty)
            y1 = (a1 / (1.0 + tl.math.exp2(-a1 * LOG2E))).to(out_ptr.dtype.element_ty)
            y2 = (a2 / (1.0 + tl.math.exp2(-a2 * LOG2E))).to(out_ptr.dtype.element_ty)
            y3 = (a3 / (1.0 + tl.math.exp2(-a3 * LOG2E))).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + tk * o_stride_t + c64, y0, mask=c_ok)
            tl.store(out_ptr + (tk + 1) * o_stride_t + c64, y1, mask=c_ok)
            tl.store(out_ptr + (tk + 2) * o_stride_t + c64, y2, mask=c_ok)
            tl.store(out_ptr + (tk + 3) * o_stride_t + c64, y3, mask=c_ok)
            h0 = x1
            h1 = x2
            h2 = x3

        for k in range(k_full_end, c_end):
            t64 = (t0 + k).to(tl.int64)
            xc = tl.load(
                x_ptr + t64 * x_stride_t + c64, mask=c_ok, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc
            y = (acc / (1.0 + tl.math.exp2(-acc * LOG2E))).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + t64 * o_stride_t + c64, y, mask=c_ok)
            h0 = h1
            h1 = h2
            h2 = xc


def build_compact_conv_chunks(
    seq_lens_cpu: torch.Tensor, longest: int, device: torch.device
) -> tuple[int, torch.Tensor, torch.Tensor] | None:
    """Build compact (chunk_req, chunk_off) worklist when padded CTA grid wastes >25% CTAs."""
    n = int(seq_lens_cpu.numel())
    if n <= 1 or not _FAST_CONV_PREFILL or not is_sm107(device):
        return None
    longest_i = max(1, int(longest))
    t_chunk = 32 if longest_i <= 4096 else 64
    dense_chunks = n * triton.cdiv(longest_i, t_chunk)
    lens = seq_lens_cpu.tolist()
    total_chunks = sum((int(rl) + t_chunk - 1) // t_chunk for rl in lens if int(rl) > 0)
    if total_chunks <= 0 or dense_chunks <= total_chunks * 5 // 4:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    creq: list[int] = []
    coff: list[int] = []
    for ri, rl in enumerate(lens):
        rli = int(rl)
        for cs in range(0, rli, t_chunk):
            creq.append(ri)
            coff.append(cs)
    packed = torch.tensor([creq, coff], dtype=torch.int32).to(device=device, non_blocking=True)
    return t_chunk, packed[0], packed[1]


@triton.jit
def _causal_conv1d_w4_silu_kernel(
    x_ptr,
    w_ptr,
    state_ptr,
    offsets_ptr,
    slots_ptr,
    resumed_ptr,
    out_ptr,
    x_stride_t,
    w_stride_c,
    s_stride_slot,
    s_stride_c,
    s_stride_k,
    o_stride_t,
    C,
    n_chunks,
    T_CHUNK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_rn = tl.program_id(1)
    r = pid_rn // n_chunks
    chunk = pid_rn - r * n_chunks

    t0 = tl.load(offsets_ptr + r)
    t1 = tl.load(offsets_ptr + r + 1)
    seq_len = t1 - t0
    c_start = chunk * T_CHUNK
    if c_start >= seq_len:
        return
    c_end = tl.minimum(c_start + T_CHUNK, seq_len)

    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = c < C
    c64 = c.to(tl.int64)

    w_base = w_ptr + c64 * w_stride_c
    w0 = tl.load(w_base + 0, mask=c_ok, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1, mask=c_ok, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2, mask=c_ok, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3, mask=c_ok, other=0.0).to(tl.float32)

    slot = tl.load(slots_ptr + r).to(tl.int64)
    has_init = (tl.load(resumed_ptr + r) != 0) & (slot >= 0)
    s_base = state_ptr + tl.maximum(slot, 0) * s_stride_slot + c64 * s_stride_c

    # Load the 3 taps preceding c_start: pos = c_start - 3, c_start - 2, c_start - 1.
    p0 = c_start - 3
    if p0 >= 0:
        h0 = tl.load(x_ptr + (t0 + p0).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h0 = tl.load(s_base + (3 + p0) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h0 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p1 = c_start - 2
    if p1 >= 0:
        h1 = tl.load(x_ptr + (t0 + p1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h1 = tl.load(s_base + (3 + p1) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h1 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p2 = c_start - 1
    if p2 >= 0:
        h2 = tl.load(x_ptr + (t0 + p2).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0).to(
            tl.float32
        )
    elif has_init:
        h2 = tl.load(s_base + (3 + p2) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for k in range(c_start, c_end):
        t64 = (t0 + k).to(tl.int64)
        xc = tl.load(x_ptr + t64 * x_stride_t + c64, mask=c_ok, other=0.0).to(tl.float32)
        acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc
        y = (acc * tl.sigmoid(acc)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + t64 * o_stride_t + c64, y, mask=c_ok)
        h0 = h1
        h1 = h2
        h2 = xc


@triton.jit
def _update_conv_state_w4_kernel(
    x_ptr,
    state_ptr,
    ring_ptr,
    offsets_ptr,
    slots_ptr,
    resumed_ptr,
    x_stride_t,
    s_stride_slot,
    s_stride_c,
    s_stride_k,
    r_stride_slot,
    r_stride_k,
    r_stride_c,
    C,
    WRITE_RING: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    r = tl.program_id(1)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    if slot < 0:
        return
    t0 = tl.load(offsets_ptr + r)
    t1 = tl.load(offsets_ptr + r + 1)
    seq_len = t1 - t0
    if seq_len <= 0:
        return
    has_init = tl.load(resumed_ptr + r) != 0

    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = c < C
    c64 = c.to(tl.int64)
    s_base = state_ptr + slot * s_stride_slot + c64 * s_stride_c

    # New 3-tap window (oldest -> newest): positions seq_len-3, seq_len-2, seq_len-1.
    # Read any needed old taps BEFORE overwriting conv_state[slot].
    need_old = has_init & (seq_len < 3)
    o0 = tl.load(s_base + 0 * s_stride_k, mask=c_ok & need_old, other=0.0)
    o1 = tl.load(s_base + 1 * s_stride_k, mask=c_ok & need_old, other=0.0)
    o2 = tl.load(s_base + 2 * s_stride_k, mask=c_ok & need_old, other=0.0)

    # k = 0 -> pos = seq_len - 3
    q0 = seq_len - 3
    if q0 >= 0:
        v0 = tl.load(x_ptr + (t0 + q0).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0)
    elif has_init:
        v0 = tl.where(seq_len == 1, o1, o2)
    else:
        v0 = tl.zeros((BLOCK_C,), dtype=state_ptr.dtype.element_ty)

    # k = 1 -> pos = seq_len - 2
    q1 = seq_len - 2
    if q1 >= 0:
        v1 = tl.load(x_ptr + (t0 + q1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0)
    elif has_init:
        v1 = o2
    else:
        v1 = tl.zeros((BLOCK_C,), dtype=state_ptr.dtype.element_ty)

    # k = 2 -> pos = seq_len - 1 (always >= 0 since seq_len >= 1)
    v2 = tl.load(x_ptr + (t1 - 1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0)

    tl.store(s_base + 0 * s_stride_k, v0, mask=c_ok)
    tl.store(s_base + 1 * s_stride_k, v1, mask=c_ok)
    tl.store(s_base + 2 * s_stride_k, v2, mask=c_ok)
    if WRITE_RING:
        r_base = ring_ptr + slot * r_stride_slot + c64 * r_stride_c
        tl.store(r_base + 0 * r_stride_k, v0, mask=c_ok)
        tl.store(r_base + 1 * r_stride_k, v1, mask=c_ok)
        tl.store(r_base + 2 * r_stride_k, v2, mask=c_ok)


def can_fuse_conv_qk_l2norm(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    out: torch.Tensor,
    qk_start: int,
    dk: int,
) -> bool:
    """True when SM107 fast_causal_conv1d_fwd can fuse Q/K head L2-norm into the conv store."""
    if not _FAST_CONV_PREFILL or os.environ.get(_FUSED_CONV_QK_L2NORM_ENV, "1") == "0":
        return False
    if (
        not raw.is_cuda
        or not is_sm107(raw.device)
        or weight.ndim != 2
        or weight.shape[1] != 4
        or raw.stride(1) != 1
        or out.stride(1) != 1
        or conv_state.ndim != 3
        or conv_state.shape[2] != 3
    ):
        return False
    c = raw.shape[1]
    return dk > 0 and 512 % dk == 0 and c > 0 and c % dk == 0 and 0 <= qk_start < c and qk_start % dk == 0


def fast_causal_conv1d_fwd(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    out: torch.Tensor,
    longest: int,
    *,
    conv_ring: torch.Tensor | None = None,
    compact_chunks: tuple[int, torch.Tensor, torch.Tensor] | None = None,
    qk_start: int = -1,
    dk: int = 0,
    l2_eps: float = 1e-6,
) -> bool:
    """Coalesced channel-last causal conv1d (width=4, SiLU) + fused state & conv_ring update.

    Returns True when executed, False if shapes/strides fall outside the fast path.
    """
    if (
        not raw.is_cuda
        or weight.ndim != 2
        or weight.shape[1] != 4
        or raw.stride(1) != 1
        or out.stride(1) != 1
        or conv_state.ndim != 3
        or conv_state.shape[2] != 3
    ):
        return False
    n = slots.numel()
    c = raw.shape[1]
    if n == 0 or c == 0 or raw.shape[0] == 0:
        return True
    if _FAST_CONV_PREFILL and is_sm107(raw.device):
        if _SM107_CUTE_CONV_PREFILL:
            from .rubin_gdp_conv_prefill import rubin_gdp_conv1d_prefill

            fuse_l2_cute = (
                qk_start >= 0
                and dk > 0
                and os.environ.get(_FUSED_CONV_QK_L2NORM_ENV, "1") != "0"
            )
            if rubin_gdp_conv1d_prefill(
                raw,
                weight,
                conv_state,
                offsets,
                slots,
                resumed,
                out,
                longest,
                conv_ring=conv_ring,
                compact_chunks=compact_chunks,
                qk_start=qk_start if fuse_l2_cute else -1,
                dk=dk if fuse_l2_cute else 128,
                l2_eps=l2_eps,
            ):
                return True
        longest_i = max(1, int(longest))
        if longest_i <= 4096:
            t_chunk, block_c, nw = 32, 512, 4
        else:
            t_chunk, block_c, nw = 64, 512, 4
        fuse_l2 = (
            qk_start >= 0
            and dk > 0
            and block_c % dk == 0
            and c % dk == 0
            and qk_start % dk == 0
            and os.environ.get(_FUSED_CONV_QK_L2NORM_ENV, "1") != "0"
        )
        dk_const = dk if fuse_l2 else 128
        qk_start_i = qk_start if fuse_l2 else c
        grid_c = triton.cdiv(c, block_c)
        if (
            compact_chunks is not None
            and compact_chunks[0] == t_chunk
            and compact_chunks[1].numel() > 0
            and compact_chunks[1].device == raw.device
        ):
            _, chunk_req, chunk_off = compact_chunks
            _causal_conv1d_w4_silu_unroll4_compact_kernel[(grid_c, int(chunk_req.numel()))](
                raw,
                weight,
                conv_state,
                offsets,
                slots,
                resumed,
                out,
                chunk_req,
                chunk_off,
                raw.stride(0),
                weight.stride(0),
                conv_state.stride(0),
                conv_state.stride(1),
                conv_state.stride(2),
                out.stride(0),
                c,
                qk_start_i,
                T_CHUNK=t_chunk,
                BLOCK_C=block_c,
                FUSE_QK_L2NORM=fuse_l2,
                DK=dk_const,
                L2_EPS=l2_eps,
                num_warps=nw,
            )
        else:
            n_chunks = max(1, triton.cdiv(longest_i, t_chunk))
            _causal_conv1d_w4_silu_unroll4_kernel[(grid_c, n * n_chunks)](
                raw,
                weight,
                conv_state,
                offsets,
                slots,
                resumed,
                out,
                raw.stride(0),
                weight.stride(0),
                conv_state.stride(0),
                conv_state.stride(1),
                conv_state.stride(2),
                out.stride(0),
                c,
                n_chunks,
                qk_start_i,
                T_CHUNK=t_chunk,
                BLOCK_C=block_c,
                FUSE_QK_L2NORM=fuse_l2,
                DK=dk_const,
                L2_EPS=l2_eps,
                num_warps=nw,
            )
    else:
        t_chunk = 64
        n_chunks = max(1, triton.cdiv(max(1, int(longest)), t_chunk))
        block_c = 512
        grid_c = triton.cdiv(c, block_c)
        _causal_conv1d_w4_silu_kernel[(grid_c, n * n_chunks)](
            raw,
            weight,
            conv_state,
            offsets,
            slots,
            resumed,
            out,
            raw.stride(0),
            weight.stride(0),
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            out.stride(0),
            c,
            n_chunks,
            T_CHUNK=t_chunk,
            BLOCK_C=block_c,
            num_warps=4,
        )
    write_ring = conv_ring is not None and conv_ring.ndim == 3 and conv_ring.shape[2] == c
    ring_t = conv_ring if write_ring else conv_state
    upd_block_c = 256
    _update_conv_state_w4_kernel[(triton.cdiv(c, upd_block_c), n)](
        raw,
        conv_state,
        ring_t,
        offsets,
        slots,
        resumed,
        raw.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        ring_t.stride(0),
        ring_t.stride(1),
        ring_t.stride(2),
        c,
        WRITE_RING=write_ring,
        BLOCK_C=upd_block_c,
        num_warps=4,
    )
    return True
