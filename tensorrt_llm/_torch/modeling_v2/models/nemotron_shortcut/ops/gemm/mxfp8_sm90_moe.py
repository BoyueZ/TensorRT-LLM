# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) fused active-expert MXFP8 routed MoE (zero HBM BF16 weight dequantization).

Replaces chunked HBM BF16 dequant + grouped_mm + separate activation/scale/index_copy with 3 launches:
  1. Single-CTA GPU token-to-expert block binning (CUDA-graph safe, zero sort, zero host sync).
  2. Fused FC1 + clamped ReLU^2 + router-weight scaling (streams E4M3 + UE8M0 directly from HBM).
  3. Fused FC2 + FP32 finalize (atomic on fast path, deterministic slot-sum when FORCE_DETERMINISTIC=1).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .mxfp8_sm90 import _load_dequant_mxfp8_f32, _ue8m0_to_f32, quantize_mxfp8_linear

_MOE_W8A8_MIN_AVG = float(os.environ.get("TLLM_SHORTCUT_SM90_MOE_W8A8_MIN_AVG", "24.0"))
_MOE_SCRATCH: dict[tuple, dict[str, torch.Tensor]] = {}


@triton.jit
def _load_dequant_128x128_f32(
    w_e_ptr,
    s128_e_ptr,
    n_offs,
    n_mask,
    k0,
    K,
    w_stride_n,
    s_stride_nb,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Dequantize [BLOCK_N, BLOCK_K] E4M3 tile using 128x128 FP32 scales (zero UE8M0 ALU)."""
    k_offs = k0 + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    w_f32 = tl.load(
        w_e_ptr + n_offs[:, None].to(tl.int64) * w_stride_n + k_offs[None, :],
        mask=n_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    nb = n_offs // 128
    NK: tl.constexpr = BLOCK_K // 128
    kb = (k0 // 128) + tl.arange(0, NK)
    s_f32 = tl.load(
        s128_e_ptr + nb[:, None].to(tl.int64) * s_stride_nb + kb[None, :],
        mask=n_mask[:, None],
        other=1.0,
    )
    return tl.reshape(tl.reshape(w_f32, (BLOCK_N, NK, 128)) * s_f32[:, :, None], (BLOCK_N, BLOCK_K))


def _get_moe_scratch(
    dev: torch.device,
    n_pairs: int,
    num_local: int,
    max_blocks: int,
    inter_dim: int,
    dtype: torch.dtype,
    scores_dtype: torch.dtype,
    use_w8a8: bool = False,
) -> dict[str, torch.Tensor]:
    """Reusable per-shape scratch buffers for decode (n_pairs <= 4096); eager alloc for huge prefill."""
    if n_pairs > 4096:
        bufs = dict(
            counts=torch.zeros((num_local,), dtype=torch.int32, device=dev),
            blk_offsets=torch.empty((num_local,), dtype=torch.int32, device=dev),
            tok_offsets=torch.empty((num_local,), dtype=torch.int32, device=dev),
            cursor=torch.empty((num_local,), dtype=torch.int32, device=dev),
            num_blks=torch.empty((1,), dtype=torch.int32, device=dev),
            blk_expert=torch.empty((max_blocks,), dtype=torch.int32, device=dev),
            blk_tok_start=torch.empty((max_blocks,), dtype=torch.int32, device=dev),
            blk_tok_end=torch.empty((max_blocks,), dtype=torch.int32, device=dev),
            sorted_pair=torch.empty((n_pairs,), dtype=torch.int32, device=dev),
            sorted_tok=torch.empty((n_pairs,), dtype=torch.int32, device=dev),
            sorted_score=torch.empty((n_pairs,), dtype=scores_dtype, device=dev),
        )
        if use_w8a8:
            bufs["inter_q"] = torch.empty((n_pairs, inter_dim), dtype=torch.float8_e4m3fn, device=dev)
            bufs["inter_s"] = torch.empty((n_pairs, inter_dim // 32), dtype=torch.uint8, device=dev)
        else:
            bufs["inter"] = torch.empty((n_pairs, inter_dim), dtype=dtype, device=dev)
        return bufs
    key = (dev, n_pairs, num_local, max_blocks, inter_dim, dtype, scores_dtype, use_w8a8)
    bufs = _MOE_SCRATCH.get(key)
    if bufs is None:
        bufs = dict(
            counts=torch.zeros((num_local,), dtype=torch.int32, device=dev),
            blk_offsets=torch.empty((num_local,), dtype=torch.int32, device=dev),
            tok_offsets=torch.empty((num_local,), dtype=torch.int32, device=dev),
            cursor=torch.empty((num_local,), dtype=torch.int32, device=dev),
            num_blks=torch.empty((1,), dtype=torch.int32, device=dev),
            blk_expert=torch.empty((max_blocks,), dtype=torch.int32, device=dev),
            blk_tok_start=torch.empty((max_blocks,), dtype=torch.int32, device=dev),
            blk_tok_end=torch.empty((max_blocks,), dtype=torch.int32, device=dev),
            sorted_pair=torch.empty((n_pairs,), dtype=torch.int32, device=dev),
            sorted_tok=torch.empty((n_pairs,), dtype=torch.int32, device=dev),
            sorted_score=torch.empty((n_pairs,), dtype=scores_dtype, device=dev),
        )
        if use_w8a8:
            bufs["inter_q"] = torch.empty((n_pairs, inter_dim), dtype=torch.float8_e4m3fn, device=dev)
            bufs["inter_s"] = torch.empty((n_pairs, inter_dim // 32), dtype=torch.uint8, device=dev)
        else:
            bufs["inter"] = torch.empty((n_pairs, inter_dim), dtype=dtype, device=dev)
        _MOE_SCRATCH[key] = bufs
    return bufs


# ---------------------------------------------------------------------------
# 0. Pair-grid zero-binning GEMV MoE for ultra-low-M decode (T <= 6)
#    Launches grid=(n_pairs, cdiv(N, BLOCK_N)) -> 85x fewer CTAs than num_local!
# ---------------------------------------------------------------------------
@triton.jit
def _tanh_approx_sm90(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _mxfp8_moe_fc1_pair_gemv_kernel(
    x_ptr,
    expert_ids_ptr,
    scores_ptr,
    w_ptr,
    s_ptr,
    inter_ptr,
    ep_start,
    num_local,
    N,
    K,
    x_stride_t,
    w_stride_e,
    w_stride_n,
    s_stride_e,
    s_stride_n,
    inter_stride_p,
    TOPK: tl.constexpr,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    USE_128: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    p = tl.program_id(0)
    e = tl.load(expert_ids_ptr + p) - ep_start
    if (e < 0) | (e >= num_local):
        return
    pid_n = tl.program_id(1)
    tok = (p // TOPK).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k_rel = tl.arange(0, BLOCK_K)
    w_e_ptr = w_ptr + e.to(tl.int64) * w_stride_e
    s_e_ptr = s_ptr + e.to(tl.int64) * s_stride_e

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + k_rel
        k_mask = k_offs < K
        x_vec = tl.load(x_ptr + tok * x_stride_t + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        if USE_128:
            w_f32 = _load_dequant_128x128_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            )
        else:
            w_f32 = _load_dequant_mxfp8_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            )
        acc += tl.sum(w_f32 * x_vec[None, :], axis=1)

    sc = tl.load(scores_ptr + p).to(tl.float32)
    h_bf = acc.to(tl.bfloat16).to(tl.float32)
    lim = (CLAMP * _tanh_approx_sm90(h_bf * INV_CLAMP)).to(tl.bfloat16)
    pos = tl.maximum(lim.to(tl.float32), 0.0)
    sq = (pos * pos).to(tl.bfloat16).to(tl.float32)
    tl.store(
        inter_ptr + p.to(tl.int64) * inter_stride_p + n_offs,
        (sq * sc).to(tl.bfloat16),
        mask=n_mask,
    )


@triton.jit
def _mxfp8_moe_fc2_pair_gemv_kernel(
    inter_ptr,
    expert_ids_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ep_start,
    num_local,
    N,
    K,
    inter_stride_p,
    w_stride_e,
    w_stride_n,
    s_stride_e,
    s_stride_n,
    out_stride_t,
    TOPK: tl.constexpr,
    ATOMIC_FINALIZE: tl.constexpr,
    USE_128: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    p = tl.program_id(0)
    e = tl.load(expert_ids_ptr + p) - ep_start
    if (e < 0) | (e >= num_local):
        return
    pid_n = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k_rel = tl.arange(0, BLOCK_K)
    w_e_ptr = w_ptr + e.to(tl.int64) * w_stride_e
    s_e_ptr = s_ptr + e.to(tl.int64) * s_stride_e

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + k_rel
        k_mask = k_offs < K
        a_vec = tl.load(inter_ptr + p.to(tl.int64) * inter_stride_p + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        if USE_128:
            w_f32 = _load_dequant_128x128_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            )
        else:
            w_f32 = _load_dequant_mxfp8_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            )
        acc += tl.sum(w_f32 * a_vec[None, :], axis=1)

    res_f32 = acc.to(tl.bfloat16).to(tl.float32)
    if ATOMIC_FINALIZE:
        tl.atomic_add(out_ptr + (p // TOPK).to(tl.int64) * out_stride_t + n_offs, res_f32, mask=n_mask)
    else:
        tl.store(out_ptr + p.to(tl.int64) * out_stride_t + n_offs, res_f32, mask=n_mask)


# Legacy expert-grid direct GEMV kept for reference
@triton.jit
def _mxfp8_moe_fc1_direct_gemv_kernel(
    x_ptr,
    expert_ids_ptr,
    scores_ptr,
    w_ptr,
    s_ptr,
    inter_ptr,
    n_pairs,
    ep_start,
    N,
    K,
    x_stride_t,
    w_stride_e,
    w_stride_n,
    s_stride_e,
    s_stride_n,
    inter_stride_p,
    TOPK: tl.constexpr,
    P_PAD: tl.constexpr,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Zero-binning FC1+ClampedReLU2+score for n_pairs <= 128 (inactive experts exit in 1 load)."""
    e = tl.program_id(0)
    pid_n = tl.program_id(1)
    p_idx = tl.arange(0, P_PAD)
    p_mask = p_idx < n_pairs
    eids = tl.load(expert_ids_ptr + p_idx, mask=p_mask, other=-1)
    match = p_mask & (eids == (ep_start + e))
    cnt = tl.sum(match.to(tl.int32), axis=0)
    if cnt == 0:
        return

    # Extract up to 4 matching pair indices directly in registers (if >4, loop handles rest!)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k_rel = tl.arange(0, BLOCK_K)
    w_e_ptr = w_ptr + e.to(tl.int64) * w_stride_e
    s_e_ptr = s_ptr + e.to(tl.int64) * s_stride_e

    rem = match
    while tl.sum(rem.to(tl.int32), axis=0) > 0:
        p0 = tl.min(tl.where(rem, p_idx, P_PAD), axis=0)
        rem = rem & (p_idx != p0)
        has1 = tl.sum(rem.to(tl.int32), axis=0) > 0
        p1 = tl.min(tl.where(rem, p_idx, P_PAD), axis=0) if has1 else p0
        rem = rem & (p_idx != p1)
        has2 = tl.sum(rem.to(tl.int32), axis=0) > 0
        p2 = tl.min(tl.where(rem, p_idx, P_PAD), axis=0) if has2 else p0
        rem = rem & (p_idx != p2)
        has3 = tl.sum(rem.to(tl.int32), axis=0) > 0
        p3 = tl.min(tl.where(rem, p_idx, P_PAD), axis=0) if has3 else p0
        rem = rem & (p_idx != p3)

        t0 = (p0 // TOPK).to(tl.int64)
        t1 = (p1 // TOPK).to(tl.int64)
        t2 = (p2 // TOPK).to(tl.int64)
        t3 = (p3 // TOPK).to(tl.int64)

        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + k_rel
            k_mask = k_offs < K
            w_f32 = _load_dequant_mxfp8_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            )
            x0 = tl.load(x_ptr + t0 * x_stride_t + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            acc0 += tl.sum(w_f32 * x0[None, :], axis=1)
            if has1:
                x1 = tl.load(x_ptr + t1 * x_stride_t + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                acc1 += tl.sum(w_f32 * x1[None, :], axis=1)
            if has2:
                x2 = tl.load(x_ptr + t2 * x_stride_t + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                acc2 += tl.sum(w_f32 * x2[None, :], axis=1)
            if has3:
                x3 = tl.load(x_ptr + t3 * x_stride_t + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                acc3 += tl.sum(w_f32 * x3[None, :], axis=1)

        # Store up to 4 activated & scaled outputs directly at pair index p_i
        sc0 = tl.load(scores_ptr + p0).to(tl.float32)
        h0 = (CLAMP * _tanh_approx_sm90(acc0.to(tl.bfloat16).to(tl.float32) * INV_CLAMP)).to(tl.bfloat16)
        q0 = tl.maximum(h0.to(tl.float32), 0.0)
        tl.store(inter_ptr + p0.to(tl.int64) * inter_stride_p + n_offs, ((q0 * q0).to(tl.bfloat16).to(tl.float32) * sc0).to(tl.bfloat16), mask=n_mask)
        if has1:
            sc1 = tl.load(scores_ptr + p1).to(tl.float32)
            h1 = (CLAMP * _tanh_approx_sm90(acc1.to(tl.bfloat16).to(tl.float32) * INV_CLAMP)).to(tl.bfloat16)
            q1 = tl.maximum(h1.to(tl.float32), 0.0)
            tl.store(inter_ptr + p1.to(tl.int64) * inter_stride_p + n_offs, ((q1 * q1).to(tl.bfloat16).to(tl.float32) * sc1).to(tl.bfloat16), mask=n_mask)
        if has2:
            sc2 = tl.load(scores_ptr + p2).to(tl.float32)
            h2 = (CLAMP * _tanh_approx_sm90(acc2.to(tl.bfloat16).to(tl.float32) * INV_CLAMP)).to(tl.bfloat16)
            q2 = tl.maximum(h2.to(tl.float32), 0.0)
            tl.store(inter_ptr + p2.to(tl.int64) * inter_stride_p + n_offs, ((q2 * q2).to(tl.bfloat16).to(tl.float32) * sc2).to(tl.bfloat16), mask=n_mask)
        if has3:
            sc3 = tl.load(scores_ptr + p3).to(tl.float32)
            h3 = (CLAMP * _tanh_approx_sm90(acc3.to(tl.bfloat16).to(tl.float32) * INV_CLAMP)).to(tl.bfloat16)
            q3 = tl.maximum(h3.to(tl.float32), 0.0)
            tl.store(inter_ptr + p3.to(tl.int64) * inter_stride_p + n_offs, ((q3 * q3).to(tl.bfloat16).to(tl.float32) * sc3).to(tl.bfloat16), mask=n_mask)


@triton.jit
def _mxfp8_moe_fc2_direct_gemv_kernel(
    inter_ptr,
    expert_ids_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    n_pairs,
    ep_start,
    N,
    K,
    inter_stride_p,
    w_stride_e,
    w_stride_n,
    s_stride_e,
    s_stride_n,
    out_stride_t,
    TOPK: tl.constexpr,
    P_PAD: tl.constexpr,
    ATOMIC_FINALIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Zero-binning FC2 + FP32 finalize for n_pairs <= 128."""
    e = tl.program_id(0)
    pid_n = tl.program_id(1)
    p_idx = tl.arange(0, P_PAD)
    p_mask = p_idx < n_pairs
    eids = tl.load(expert_ids_ptr + p_idx, mask=p_mask, other=-1)
    match = p_mask & (eids == (ep_start + e))
    if tl.sum(match.to(tl.int32), axis=0) == 0:
        return

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k_rel = tl.arange(0, BLOCK_K)
    w_e_ptr = w_ptr + e.to(tl.int64) * w_stride_e
    s_e_ptr = s_ptr + e.to(tl.int64) * s_stride_e

    rem = match
    while tl.sum(rem.to(tl.int32), axis=0) > 0:
        p0 = tl.min(tl.where(rem, p_idx, P_PAD), axis=0)
        rem = rem & (p_idx != p0)
        has1 = tl.sum(rem.to(tl.int32), axis=0) > 0
        p1 = tl.min(tl.where(rem, p_idx, P_PAD), axis=0) if has1 else p0
        rem = rem & (p_idx != p1)
        has2 = tl.sum(rem.to(tl.int32), axis=0) > 0
        p2 = tl.min(tl.where(rem, p_idx, P_PAD), axis=0) if has2 else p0
        rem = rem & (p_idx != p2)
        has3 = tl.sum(rem.to(tl.int32), axis=0) > 0
        p3 = tl.min(tl.where(rem, p_idx, P_PAD), axis=0) if has3 else p0
        rem = rem & (p_idx != p3)

        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + k_rel
            k_mask = k_offs < K
            w_f32 = _load_dequant_mxfp8_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            )
            a0 = tl.load(inter_ptr + p0.to(tl.int64) * inter_stride_p + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            acc0 += tl.sum(w_f32 * a0[None, :], axis=1)
            if has1:
                a1 = tl.load(inter_ptr + p1.to(tl.int64) * inter_stride_p + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                acc1 += tl.sum(w_f32 * a1[None, :], axis=1)
            if has2:
                a2 = tl.load(inter_ptr + p2.to(tl.int64) * inter_stride_p + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                acc2 += tl.sum(w_f32 * a2[None, :], axis=1)
            if has3:
                a3 = tl.load(inter_ptr + p3.to(tl.int64) * inter_stride_p + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                acc3 += tl.sum(w_f32 * a3[None, :], axis=1)

        r0 = acc0.to(tl.bfloat16).to(tl.float32)
        if ATOMIC_FINALIZE:
            tl.atomic_add(out_ptr + (p0 // TOPK).to(tl.int64) * out_stride_t + n_offs, r0, mask=n_mask)
            if has1:
                tl.atomic_add(out_ptr + (p1 // TOPK).to(tl.int64) * out_stride_t + n_offs, acc1.to(tl.bfloat16).to(tl.float32), mask=n_mask)
            if has2:
                tl.atomic_add(out_ptr + (p2 // TOPK).to(tl.int64) * out_stride_t + n_offs, acc2.to(tl.bfloat16).to(tl.float32), mask=n_mask)
            if has3:
                tl.atomic_add(out_ptr + (p3 // TOPK).to(tl.int64) * out_stride_t + n_offs, acc3.to(tl.bfloat16).to(tl.float32), mask=n_mask)
        else:
            tl.store(out_ptr + p0.to(tl.int64) * out_stride_t + n_offs, r0, mask=n_mask)
            if has1:
                tl.store(out_ptr + p1.to(tl.int64) * out_stride_t + n_offs, acc1.to(tl.bfloat16).to(tl.float32), mask=n_mask)
            if has2:
                tl.store(out_ptr + p2.to(tl.int64) * out_stride_t + n_offs, acc2.to(tl.bfloat16).to(tl.float32), mask=n_mask)
            if has3:
                tl.store(out_ptr + p3.to(tl.int64) * out_stride_t + n_offs, acc3.to(tl.bfloat16).to(tl.float32), mask=n_mask)


# ---------------------------------------------------------------------------
# 1. Single-launch GPU token-to-expert block binner (CUDA-graph safe)
# ---------------------------------------------------------------------------
@triton.jit
def _moe_count_and_bin_stage1_kernel(
    expert_ids_ptr,
    counts_ptr,
    n_pairs,
    ep_start,
    num_local,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    eid = tl.load(expert_ids_ptr + offs, mask=mask, other=-1)
    loc = eid - ep_start
    valid = mask & (loc >= 0) & (loc < num_local)
    tl.atomic_add(counts_ptr + tl.where(valid, loc, 0), valid.to(tl.int32), mask=valid)


@triton.jit
def _moe_prefix_blocks_kernel(
    counts_ptr,
    cursor_ptr,
    blk_offsets_ptr,
    tok_offsets_ptr,
    blk_expert_ptr,
    blk_start_ptr,
    num_blks_out_ptr,
    num_local,
    BLOCK_M: tl.constexpr,
    E_PAD: tl.constexpr,
):
    """Single-CTA prefix sum over local experts -> active block schedule (+ inline cursor zero)."""
    e = tl.arange(0, E_PAD)
    mask = e < num_local
    cnt = tl.load(counts_ptr + e, mask=mask, other=0)
    tl.store(cursor_ptr + e, 0, mask=mask)
    blks = tl.where(cnt > 0, (cnt + BLOCK_M - 1) // BLOCK_M, 0)
    blk_end = tl.cumsum(blks, axis=0)
    blk_start = blk_end - blks
    tok_end = tl.cumsum(cnt, axis=0)
    tok_start = tok_end - cnt
    tl.store(blk_offsets_ptr + e, blk_start, mask=mask)
    tl.store(tok_offsets_ptr + e, tok_start, mask=mask)
    total_blks = tl.sum(blks, axis=0)
    if tl.program_id(0) == 0:
        tl.store(num_blks_out_ptr, total_blks)


@triton.jit
def _moe_fill_blocks_kernel(
    counts_ptr,
    blk_offsets_ptr,
    tok_offsets_ptr,
    blk_expert_ptr,
    blk_tok_start_ptr,
    blk_tok_end_ptr,
    num_local,
    BLOCK_M: tl.constexpr,
):
    e = tl.program_id(0)
    if e >= num_local:
        return
    cnt = tl.load(counts_ptr + e)
    if cnt == 0:
        return
    tl.store(counts_ptr + e, 0)
    b0 = tl.load(blk_offsets_ptr + e)
    t0 = tl.load(tok_offsets_ptr + e)
    n_b = (cnt + BLOCK_M - 1) // BLOCK_M
    for b in range(0, n_b):
        ts = t0 + b * BLOCK_M
        te = tl.minimum(ts + BLOCK_M, t0 + cnt)
        tl.store(blk_expert_ptr + b0 + b, e)
        tl.store(blk_tok_start_ptr + b0 + b, ts)
        tl.store(blk_tok_end_ptr + b0 + b, te)


@triton.jit
def _moe_scatter_pairs_kernel(
    expert_ids_ptr,
    scores_ptr,
    tok_offsets_ptr,
    cursor_ptr,
    sorted_pair_ptr,
    sorted_tok_ptr,
    sorted_score_ptr,
    n_pairs,
    ep_start,
    num_local,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    eid = tl.load(expert_ids_ptr + offs, mask=mask, other=-1)
    loc = eid - ep_start
    valid = mask & (loc >= 0) & (loc < num_local)
    safe_loc = tl.where(valid, loc, 0)
    pos = tl.atomic_add(cursor_ptr + safe_loc, valid.to(tl.int32), mask=valid)
    base = tl.load(tok_offsets_ptr + safe_loc, mask=valid, other=0)
    dst = base + pos
    sc = tl.load(scores_ptr + offs, mask=valid, other=0.0)
    tl.store(sorted_pair_ptr + dst, offs.to(tl.int32), mask=valid)
    tl.store(sorted_tok_ptr + dst, (offs // TOPK).to(tl.int32), mask=valid)
    tl.store(sorted_score_ptr + dst, sc, mask=valid)


# ---------------------------------------------------------------------------
# 2. Fused FC1 + ClampedReLU^2 + Router-Weight Scaling (In-Register MXFP8)
# ---------------------------------------------------------------------------
@triton.jit
def _mxfp8_moe_fc1_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    inter_ptr,
    blk_expert_ptr,
    blk_tok_start_ptr,
    blk_tok_end_ptr,
    num_blks_ptr,
    sorted_tok_ptr,
    sorted_score_ptr,
    N,
    K,
    x_stride_t,
    w_stride_e,
    w_stride_n,
    s_stride_e,
    s_stride_n,
    inter_stride_p,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    USE_128: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    if pid_b >= tl.load(num_blks_ptr):
        return
    pid_n = tl.program_id(1)
    e = tl.load(blk_expert_ptr + pid_b).to(tl.int64)
    ts = tl.load(blk_tok_start_ptr + pid_b)
    te = tl.load(blk_tok_end_ptr + pid_b)

    m_rel = tl.arange(0, BLOCK_M)
    p_offs = ts + m_rel
    m_mask = p_offs < te
    tok_ids = tl.load(sorted_tok_ptr + p_offs, mask=m_mask, other=0).to(tl.int64)
    scores = tl.load(sorted_score_ptr + p_offs, mask=m_mask, other=0.0).to(tl.float32)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k_rel = tl.arange(0, BLOCK_K)

    w_e_ptr = w_ptr + e * w_stride_e
    s_e_ptr = s_ptr + e * s_stride_e

    SCALAR_128: tl.constexpr = USE_128 and (BLOCK_N <= 128) and (BLOCK_K == 128)
    nb_scalar = ((pid_n * BLOCK_N) // 128).to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + k_rel
        k_mask = k_offs < K
        x_tile = tl.load(
            x_ptr + tok_ids[:, None] * x_stride_t + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        if SCALAR_128:
            w_bf16 = tl.load(
                w_e_ptr + n_offs[:, None].to(tl.int64) * w_stride_n + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            s_val = tl.load(s_e_ptr + nb_scalar * s_stride_n + (k0 // 128))
            acc += tl.dot(x_tile, tl.trans(w_bf16), out_dtype=tl.float32) * s_val
        elif USE_128:
            w_bf16 = _load_dequant_128x128_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            ).to(tl.bfloat16)
            acc = tl.dot(x_tile, tl.trans(w_bf16), acc, out_dtype=tl.float32)
        else:
            w_bf16 = _load_dequant_mxfp8_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            ).to(tl.bfloat16)
            acc = tl.dot(x_tile, tl.trans(w_bf16), acc, out_dtype=tl.float32)

    # Exact clamped_relu2(acc.to(bf16), clamp) * score -> bf16 (matches moe.py)
    h_bf16 = acc.to(tl.bfloat16).to(tl.float32)
    limited = (CLAMP * _tanh_approx_sm90(h_bf16 * INV_CLAMP)).to(tl.bfloat16)
    pos = tl.maximum(limited.to(tl.float32), 0.0)
    sq = (pos * pos).to(tl.bfloat16).to(tl.float32)
    out_val = (sq * scores[:, None]).to(tl.bfloat16)

    tl.store(
        inter_ptr + p_offs[:, None].to(tl.int64) * inter_stride_p + n_offs[None, :],
        out_val,
        mask=m_mask[:, None] & n_mask[None, :],
    )


# ---------------------------------------------------------------------------
# 3. Fused FC2 + FP32 Finalize (In-Register MXFP8)
# ---------------------------------------------------------------------------
@triton.jit
def _mxfp8_moe_fc2_kernel(
    inter_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    blk_expert_ptr,
    blk_tok_start_ptr,
    blk_tok_end_ptr,
    num_blks_ptr,
    sorted_tok_ptr,
    sorted_pair_ptr,
    N,
    K,
    inter_stride_p,
    w_stride_e,
    w_stride_n,
    s_stride_e,
    s_stride_n,
    out_stride_t,
    ATOMIC_FINALIZE: tl.constexpr,
    USE_128: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    if pid_b >= tl.load(num_blks_ptr):
        return
    pid_n = tl.program_id(1)
    e = tl.load(blk_expert_ptr + pid_b).to(tl.int64)
    ts = tl.load(blk_tok_start_ptr + pid_b)
    te = tl.load(blk_tok_end_ptr + pid_b)

    m_rel = tl.arange(0, BLOCK_M)
    p_offs = ts + m_rel
    m_mask = p_offs < te

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k_rel = tl.arange(0, BLOCK_K)

    w_e_ptr = w_ptr + e * w_stride_e
    s_e_ptr = s_ptr + e * s_stride_e

    SCALAR_128: tl.constexpr = USE_128 and (BLOCK_N <= 128) and (BLOCK_K == 128)
    nb_scalar = ((pid_n * BLOCK_N) // 128).to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + k_rel
        k_mask = k_offs < K
        a_tile = tl.load(
            inter_ptr + p_offs[:, None].to(tl.int64) * inter_stride_p + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        if SCALAR_128:
            w_bf16 = tl.load(
                w_e_ptr + n_offs[:, None].to(tl.int64) * w_stride_n + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            s_val = tl.load(s_e_ptr + nb_scalar * s_stride_n + (k0 // 128))
            acc += tl.dot(a_tile, tl.trans(w_bf16), out_dtype=tl.float32) * s_val
        elif USE_128:
            w_bf16 = _load_dequant_128x128_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            ).to(tl.bfloat16)
            acc = tl.dot(a_tile, tl.trans(w_bf16), acc, out_dtype=tl.float32)
        else:
            w_bf16 = _load_dequant_mxfp8_f32(
                w_e_ptr, s_e_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            ).to(tl.bfloat16)
            acc = tl.dot(a_tile, tl.trans(w_bf16), acc, out_dtype=tl.float32)

    # Round down-projection result to BF16 then accumulate in FP32 (matches grouped_experts)
    res_f32 = acc.to(tl.bfloat16).to(tl.float32)
    if ATOMIC_FINALIZE:
        tok_ids = tl.load(sorted_tok_ptr + p_offs, mask=m_mask, other=0).to(tl.int64)
        tl.atomic_add(
            out_ptr + tok_ids[:, None] * out_stride_t + n_offs[None, :],
            res_f32,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        pair_ids = tl.load(sorted_pair_ptr + p_offs, mask=m_mask, other=0).to(tl.int64)
        tl.store(
            out_ptr + pair_ids[:, None] * out_stride_t + n_offs[None, :],
            res_f32,
            mask=m_mask[:, None] & n_mask[None, :],
        )


# ---------------------------------------------------------------------------
# 4. Large-M / Prefill: Hopper W8A8 K=32 FP8 WGMMA FC1 (inline MXFP8 quant) + FC2
# ---------------------------------------------------------------------------
@triton.jit
def _mxfp8_moe_fc1_w8a8_kernel(
    a_ptr,
    sa_ptr,
    w_ptr,
    sw_ptr,
    inter_q_ptr,
    inter_s_ptr,
    blk_expert_ptr,
    blk_tok_start_ptr,
    blk_tok_end_ptr,
    num_blks_ptr,
    sorted_tok_ptr,
    sorted_score_ptr,
    N,
    K,
    a_stride_t,
    sa_stride_t,
    w_stride_e,
    w_stride_n,
    sw_stride_e,
    sw_stride_n,
    iq_stride_p,
    is_stride_p,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Exact K=32 FP8 WGMMA FC1 + clamped ReLU^2 + score + inline 1x32 MXFP8 quant epilogue."""
    pid_b = tl.program_id(0)
    if pid_b >= tl.load(num_blks_ptr):
        return
    pid_n = tl.program_id(1)
    e = tl.load(blk_expert_ptr + pid_b).to(tl.int64)
    ts = tl.load(blk_tok_start_ptr + pid_b)
    te = tl.load(blk_tok_end_ptr + pid_b)

    m_rel = tl.arange(0, BLOCK_M)
    p_offs = ts + m_rel
    m_mask = p_offs < te
    tok_ids = tl.load(sorted_tok_ptr + p_offs, mask=m_mask, other=0).to(tl.int64)
    scores = tl.load(sorted_score_ptr + p_offs, mask=m_mask, other=0.0).to(tl.float32)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k_rel = tl.arange(0, 32)

    w_base = w_ptr + e * w_stride_e + n_offs[:, None].to(tl.int64) * w_stride_n
    sw_base = sw_ptr + e * sw_stride_e + n_offs.to(tl.int64) * sw_stride_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_kb = K // 32
    for kb in range(0, n_kb):
        k_offs = kb * 32 + k_rel
        a_tile = tl.load(
            a_ptr + tok_ids[:, None] * a_stride_t + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w_tile = tl.load(w_base + k_offs[None, :], mask=n_mask[:, None], other=0.0)
        sa = _ue8m0_to_f32(
            tl.load(sa_ptr + tok_ids * sa_stride_t + kb, mask=m_mask, other=127)
        )
        sw = _ue8m0_to_f32(tl.load(sw_base + kb, mask=n_mask, other=127))
        dot_k = tl.dot(a_tile, tl.trans(w_tile), out_dtype=tl.float32)
        acc += (dot_k * sw[None, :]) * sa[:, None]

    # Exact clamped ReLU^2 * score
    h_bf16 = acc.to(tl.bfloat16).to(tl.float32)
    limited = (CLAMP * _tanh_approx_sm90(h_bf16 * INV_CLAMP)).to(tl.bfloat16)
    pos = tl.maximum(limited.to(tl.float32), 0.0)
    sq = (pos * pos).to(tl.bfloat16).to(tl.float32)
    val = (sq * scores[:, None]).to(tl.bfloat16).to(tl.float32)

    # Inline 1x32 MXFP8 quantization across BLOCK_N (multiple of 32)
    NB: tl.constexpr = BLOCK_N // 32
    val_3d = tl.reshape(val, (BLOCK_M, NB, 32))
    amax = tl.max(tl.abs(val_3d), axis=2)  # [BLOCK_M, NB]
    sbits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exp = ((sbits >> 23) & 0xFF) + ((sbits & 0x7FFFFF) > 0).to(tl.int32)
    exp = tl.minimum(tl.maximum(exp, 0), 254)
    inv_bits = tl.where(exp == 0, 0x7F000000, (254 - exp) << 23)
    inv_scale = inv_bits.to(tl.float32, bitcast=True)
    q_3d = (val_3d * inv_scale[:, :, None]).to(tl.float8e4nv)
    q_2d = tl.reshape(q_3d, (BLOCK_M, BLOCK_N))

    tl.store(
        inter_q_ptr + p_offs[:, None].to(tl.int64) * iq_stride_p + n_offs[None, :],
        q_2d,
        mask=m_mask[:, None] & n_mask[None, :],
    )
    sb_offs = pid_n * NB + tl.arange(0, NB)
    sb_mask = sb_offs < (N // 32)
    tl.store(
        inter_s_ptr + p_offs[:, None].to(tl.int64) * is_stride_p + sb_offs[None, :],
        exp.to(tl.uint8),
        mask=m_mask[:, None] & sb_mask[None, :],
    )


@triton.jit
def _mxfp8_moe_fc2_w8a8_kernel(
    iq_ptr,
    is_ptr,
    w_ptr,
    sw_ptr,
    out_ptr,
    blk_expert_ptr,
    blk_tok_start_ptr,
    blk_tok_end_ptr,
    num_blks_ptr,
    sorted_tok_ptr,
    sorted_pair_ptr,
    N,
    K,
    iq_stride_p,
    is_stride_p,
    w_stride_e,
    w_stride_n,
    sw_stride_e,
    sw_stride_n,
    out_stride_t,
    ATOMIC_FINALIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Exact K=32 FP8 WGMMA FC2 reading inline-quantized MXFP8 intermediate."""
    pid_b = tl.program_id(0)
    if pid_b >= tl.load(num_blks_ptr):
        return
    pid_n = tl.program_id(1)
    e = tl.load(blk_expert_ptr + pid_b).to(tl.int64)
    ts = tl.load(blk_tok_start_ptr + pid_b)
    te = tl.load(blk_tok_end_ptr + pid_b)

    m_rel = tl.arange(0, BLOCK_M)
    p_offs = ts + m_rel
    m_mask = p_offs < te

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k_rel = tl.arange(0, 32)

    w_base = w_ptr + e * w_stride_e + n_offs[:, None].to(tl.int64) * w_stride_n
    sw_base = sw_ptr + e * sw_stride_e + n_offs.to(tl.int64) * sw_stride_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_kb = K // 32
    for kb in range(0, n_kb):
        k_offs = kb * 32 + k_rel
        a_tile = tl.load(
            iq_ptr + p_offs[:, None].to(tl.int64) * iq_stride_p + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w_tile = tl.load(w_base + k_offs[None, :], mask=n_mask[:, None], other=0.0)
        sa = _ue8m0_to_f32(
            tl.load(is_ptr + p_offs.to(tl.int64) * is_stride_p + kb, mask=m_mask, other=127)
        )
        sw = _ue8m0_to_f32(tl.load(sw_base + kb, mask=n_mask, other=127))
        dot_k = tl.dot(a_tile, tl.trans(w_tile), out_dtype=tl.float32)
        acc += (dot_k * sw[None, :]) * sa[:, None]

    res_f32 = acc.to(tl.bfloat16).to(tl.float32)
    if ATOMIC_FINALIZE:
        tok_ids = tl.load(sorted_tok_ptr + p_offs, mask=m_mask, other=0).to(tl.int64)
        tl.atomic_add(
            out_ptr + tok_ids[:, None] * out_stride_t + n_offs[None, :],
            res_f32,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        pair_ids = tl.load(sorted_pair_ptr + p_offs, mask=m_mask, other=0).to(tl.int64)
        tl.store(
            out_ptr + pair_ids[:, None] * out_stride_t + n_offs[None, :],
            res_f32,
            mask=m_mask[:, None] & n_mask[None, :],
        )


_USE_SM90_CUTE_MOE = os.environ.get("TLLM_SHORTCUT_SM90_CUTE_MOE", "1") != "0"
_PAIR128_INTER_SCRATCH: dict[tuple, torch.Tensor] = {}
_CUTE_MOE_PAIR128_FN = None


def _get_pair128_inter(dev: torch.device, n_pairs: int, inter_dim: int, dtype: torch.dtype) -> torch.Tensor:
    key = (dev, inter_dim, dtype)
    buf = _PAIR128_INTER_SCRATCH.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing() or n_pairs > 640:
            return torch.empty((n_pairs, inter_dim), dtype=dtype, device=dev)
        buf = torch.empty((640, inter_dim), dtype=dtype, device=dev)
        _PAIR128_INTER_SCRATCH[key] = buf
    if n_pairs > buf.shape[0]:
        return torch.empty((n_pairs, inter_dim), dtype=dtype, device=dev)
    return buf[:n_pairs]


def mxfp8_sm90_fused_experts(
    x: torch.Tensor | None,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    ep_rank: int,
    clamp: float,
    *,
    deterministic: bool = False,
    force_mode: str | None = None,
    x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    w8a16_bn: int | None = None,
    out_dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
    precount: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Fused SM90 active-expert MXFP8 routed MoE with zero HBM weight dequantization."""
    ref = x_fp8[0] if x_fp8 is not None else x
    assert ref is not None
    T, latent = ref.shape
    if T == 0:
        return out if (out is not None and out.shape == (0, latent)) else ref.new_empty((0, latent), dtype=out_dtype)
    if x is not None and not x.is_contiguous():
        x = x.contiguous()
    if not expert_ids.is_contiguous():
        expert_ids = expert_ids.contiguous()
    if not scores.is_contiguous():
        scores = scores.contiguous()

    topk = expert_ids.shape[1]
    n_pairs = T * topk
    num_local, inter_dim, _ = up_weight.shape
    ep_start = ep_rank * num_local
    dev = ref.device
    use_atomic = not deterministic and os.getenv("FORCE_DETERMINISTIC", "0") != "1"
    use_128 = up_scale.dtype == torch.float32

    # Infer total experts and EP degree from standard 512-expert EP sharding when E_loc divides 512
    e_tot = 512 if (512 % num_local == 0 and num_local <= 512) else num_local
    ep_size = max(1, e_tot // num_local)
    exp_local_pairs = n_pairs / ep_size

    # Pair-grid zero-binning CuTe DSL fast path bounded by verified H200 CUDA-Graph E2E Pareto:
    #   cap=131_072 keeps TP4 c1 (T=3) on Pair128 while routing TP4 c4 (T=12) to grouped W8A16;
    #   DEP4/DEP8 (I>=2048): T<=16 (T=17..512 -> DG_Masked with pre-quantized FP8 AG).
    pair128_max_t = 16 if inter_dim >= 2048 else 36
    pair128_cap = 131_072
    if (
        x is not None
        and force_mode is None
        and exp_local_pairs * inter_dim <= pair128_cap
        and T <= pair128_max_t
    ):
        if (
            _USE_SM90_CUTE_MOE
            and use_128
            and use_atomic
            and latent % 512 == 0
            and inter_dim % 512 == 0
            and x.dtype == torch.bfloat16
        ):
            global _CUTE_MOE_PAIR128_FN
            if _CUTE_MOE_PAIR128_FN is None:
                from .mxfp8_cute_sm90 import mxfp8_cute_moe_pair128_sm90

                _CUTE_MOE_PAIR128_FN = mxfp8_cute_moe_pair128_sm90
            inter = _get_pair128_inter(dev, n_pairs, inter_dim, x.dtype)
            res = _CUTE_MOE_PAIR128_FN(
                x, expert_ids, scores, up_weight, up_scale, down_weight, down_scale, ep_rank, clamp, inter
            )
            if out is not None and out.shape == (T, latent):
                out.copy_(res)
                return out
            return res.to(out_dtype) if res.dtype != out_dtype else res
        if T <= 6 and n_pairs <= 64:
            bufs = _get_moe_scratch(dev, n_pairs, num_local, 1, inter_dim, x.dtype, scores.dtype, use_w8a8=False)
            inter = bufs["inter"]
            bn1, bn2 = 16, 16
            bk = 512 if (T <= 1 and latent >= 512 and inter_dim >= 512) else (256 if (latent >= 256 and inter_dim >= 256) else 128)
            _mxfp8_moe_fc1_pair_gemv_kernel[(n_pairs, triton.cdiv(inter_dim, bn1))](
                x,
                expert_ids,
                scores,
                up_weight,
                up_scale,
                inter,
                ep_start,
                num_local,
                inter_dim,
                latent,
                x.stride(0),
                up_weight.stride(0),
                up_weight.stride(1),
                up_scale.stride(0),
                up_scale.stride(1),
                inter.stride(0),
                TOPK=topk,
                CLAMP=float(clamp),
                INV_CLAMP=float(1.0 / clamp),
                USE_128=use_128,
                BLOCK_N=bn1,
                BLOCK_K=bk,
                num_warps=4,
                num_stages=2,
            )
            out_buf = torch.zeros((T if use_atomic else n_pairs, latent), dtype=torch.float32, device=dev)
            _mxfp8_moe_fc2_pair_gemv_kernel[(n_pairs, triton.cdiv(latent, bn2))](
                inter,
                expert_ids,
                down_weight,
                down_scale,
                out_buf,
                ep_start,
                num_local,
                latent,
                inter_dim,
                inter.stride(0),
                down_weight.stride(0),
                down_weight.stride(1),
                down_scale.stride(0),
                down_scale.stride(1),
                out_buf.stride(0),
                TOPK=topk,
                ATOMIC_FINALIZE=use_atomic,
                USE_128=use_128,
                BLOCK_N=bn2,
                BLOCK_K=bk,
                num_warps=4,
                num_stages=2,
            )
            res = out_buf if use_atomic else out_buf.view(T, topk, latent).sum(1)
            if out is not None and out.shape == (T, latent):
                out.copy_(res)
                return out
            return res.to(out_dtype) if res.dtype != out_dtype else res

    # DeepGEMM SM90 grouped FP8 MoE fast path when weights are 128x128 aligned.
    # Verified 4x H200 E2E Pareto (TP4/DEP4/DEP8):
    #   small-T: Pair128; DEP4/DEP8 32..512 (and TP4 384..512): overflow-free DG_Masked (max_m=align64(T));
    #   TP4 mid-T (49..383): Triton; prefill T > 512: DG_Contig (zero-sync when capturing via m_ind=-1).
    if use_128 and use_atomic and force_mode is None and inter_dim % 128 == 0 and latent % 128 == 0:
        masked_max_t = 1024 if num_local <= 64 else 512
        if T > masked_max_t:
            from .mxfp8_deepgemm_moe_sm90 import (
                _supports_contig_neg1,
                deepgemm_moe_contiguous_sm90,
                is_in_bcg_eager_moe,
            )

            from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
                is_in_breakable_cuda_graph,
            )

            in_graph = torch.cuda.is_current_stream_capturing() or (
                is_in_breakable_cuda_graph() and not is_in_bcg_eager_moe()
            )
            if not in_graph or _supports_contig_neg1(dev):
                return deepgemm_moe_contiguous_sm90(
                    x,
                    expert_ids,
                    scores,
                    up_weight,
                    up_scale,
                    down_weight,
                    down_scale,
                    ep_rank,
                    clamp,
                    x_fp8=x_fp8,
                    out_dtype=out_dtype,
                    out=out,
                    precount=precount,
                )
        else:
            masked_min_t = 17 if inter_dim >= 2048 else 288
            if masked_min_t <= T <= masked_max_t:
                from .mxfp8_deepgemm_moe_sm90 import deepgemm_moe_masked_sm90

                return deepgemm_moe_masked_sm90(
                    x,
                    expert_ids,
                    scores,
                    up_weight,
                    up_scale,
                    down_weight,
                    down_scale,
                    ep_rank,
                    clamp,
                    num_experts=e_tot,
                    x_fp8=x_fp8,
                    out_dtype=out_dtype,
                    out=out,
                )

    if x is None:
        assert x_fp8 is not None
        xq, sx = x_fp8
        x = (xq.float() * sx.t().repeat_interleave(128, dim=1)).to(torch.bfloat16).contiguous()

    avg_per_e = n_pairs / max(num_local, 1)
    use_w8a8 = (
        not use_128
        and (
            force_mode == "w8a8"
            or (force_mode is None and _MOE_W8A8_MIN_AVG > 0 and avg_per_e >= _MOE_W8A8_MIN_AVG and inter_dim % 32 == 0)
        )
    )
    if use_w8a8:
        block_m = 64 if avg_per_e >= 48.0 else 32
        block_n1, block_n2, warps = 128, 128, 4
    elif avg_per_e <= 12.0:
        block_m, block_n1, block_n2, warps = 16, 64, 64, 4
    elif avg_per_e <= 36.0:
        block_m, block_n1, block_n2, warps = 32, 64, 64, 4
    else:
        block_m, block_n1, block_n2, warps = 64, 128, 128, 8
    if w8a16_bn is not None and not use_w8a8:
        block_n1 = block_n2 = int(w8a16_bn)
    block_k = 128

    max_blocks = min(n_pairs, (n_pairs // block_m) + num_local)
    e_pad = triton.next_power_of_2(max(num_local, 16))

    bufs = _get_moe_scratch(dev, n_pairs, num_local, max_blocks, inter_dim, x.dtype, scores.dtype, use_w8a8=use_w8a8)
    counts = bufs["counts"]
    blk_offsets = bufs["blk_offsets"]
    tok_offsets = bufs["tok_offsets"]
    cursor = bufs["cursor"]
    num_blks = bufs["num_blks"]
    blk_expert = bufs["blk_expert"]
    blk_tok_start = bufs["blk_tok_start"]
    blk_tok_end = bufs["blk_tok_end"]
    sorted_pair = bufs["sorted_pair"]
    sorted_tok = bufs["sorted_tok"]
    sorted_score = bufs["sorted_score"]

    bin_blk = 256
    _moe_count_and_bin_stage1_kernel[(triton.cdiv(n_pairs, bin_blk),)](
        expert_ids, counts, n_pairs, ep_start, num_local, BLOCK=bin_blk, num_warps=4
    )
    _moe_prefix_blocks_kernel[(1,)](
        counts,
        cursor,
        blk_offsets,
        tok_offsets,
        blk_expert,
        blk_tok_start,
        num_blks,
        num_local,
        BLOCK_M=block_m,
        E_PAD=e_pad,
        num_warps=4,
    )
    _moe_fill_blocks_kernel[(num_local,)](
        counts,
        blk_offsets,
        tok_offsets,
        blk_expert,
        blk_tok_start,
        blk_tok_end,
        num_local,
        BLOCK_M=block_m,
        num_warps=1,
    )
    _moe_scatter_pairs_kernel[(triton.cdiv(n_pairs, bin_blk),)](
        expert_ids,
        scores,
        tok_offsets,
        cursor,
        sorted_pair,
        sorted_tok,
        sorted_score,
        n_pairs,
        ep_start,
        num_local,
        TOPK=topk,
        BLOCK=bin_blk,
        num_warps=4,
    )

    if use_w8a8:
        a_fp8, sa = quantize_mxfp8_linear(x)
        inter_q = bufs["inter_q"]
        inter_s = bufs["inter_s"]
        _mxfp8_moe_fc1_w8a8_kernel[(max_blocks, triton.cdiv(inter_dim, block_n1))](
            a_fp8,
            sa,
            up_weight,
            up_scale,
            inter_q,
            inter_s,
            blk_expert,
            blk_tok_start,
            blk_tok_end,
            num_blks,
            sorted_tok,
            sorted_score,
            inter_dim,
            latent,
            a_fp8.stride(0),
            sa.stride(0),
            up_weight.stride(0),
            up_weight.stride(1),
            up_scale.stride(0),
            up_scale.stride(1),
            inter_q.stride(0),
            inter_s.stride(0),
            CLAMP=float(clamp),
            INV_CLAMP=float(1.0 / clamp),
            BLOCK_M=block_m,
            BLOCK_N=block_n1,
            num_warps=warps,
            num_stages=4,
        )
        out_buf = torch.zeros((T if use_atomic else n_pairs, latent), dtype=torch.float32, device=dev)
        _mxfp8_moe_fc2_w8a8_kernel[(max_blocks, triton.cdiv(latent, block_n2))](
            inter_q,
            inter_s,
            down_weight,
            down_scale,
            out_buf,
            blk_expert,
            blk_tok_start,
            blk_tok_end,
            num_blks,
            sorted_tok,
            sorted_pair,
            latent,
            inter_dim,
            inter_q.stride(0),
            inter_s.stride(0),
            down_weight.stride(0),
            down_weight.stride(1),
            down_scale.stride(0),
            down_scale.stride(1),
            out_buf.stride(0),
            ATOMIC_FINALIZE=use_atomic,
            BLOCK_M=block_m,
            BLOCK_N=block_n2,
            num_warps=warps,
            num_stages=4,
        )
        res = out_buf if use_atomic else out_buf.view(T, topk, latent).sum(1)
        if out is not None and out.shape == (T, latent):
            out.copy_(res)
            return out
        return res.to(out_dtype) if res.dtype != out_dtype else res

    inter = bufs["inter"]
    _mxfp8_moe_fc1_kernel[(max_blocks, triton.cdiv(inter_dim, block_n1))](
        x,
        up_weight,
        up_scale,
        inter,
        blk_expert,
        blk_tok_start,
        blk_tok_end,
        num_blks,
        sorted_tok,
        sorted_score,
        inter_dim,
        latent,
        x.stride(0),
        up_weight.stride(0),
        up_weight.stride(1),
        up_scale.stride(0),
        up_scale.stride(1),
        inter.stride(0),
        CLAMP=float(clamp),
        INV_CLAMP=float(1.0 / clamp),
        USE_128=use_128,
        BLOCK_M=block_m,
        BLOCK_N=block_n1,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=3,
    )

    out_buf = torch.zeros((T if use_atomic else n_pairs, latent), dtype=torch.float32, device=dev)
    _mxfp8_moe_fc2_kernel[(max_blocks, triton.cdiv(latent, block_n2))](
        inter,
        down_weight,
        down_scale,
        out_buf,
        blk_expert,
        blk_tok_start,
        blk_tok_end,
        num_blks,
        sorted_tok,
        sorted_pair,
        latent,
        inter_dim,
        inter.stride(0),
        down_weight.stride(0),
        down_weight.stride(1),
        down_scale.stride(0),
        down_scale.stride(1),
        out_buf.stride(0),
        ATOMIC_FINALIZE=use_atomic,
        USE_128=use_128,
        BLOCK_M=block_m,
        BLOCK_N=block_n2,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=3,
    )
    res = out_buf if use_atomic else out_buf.view(T, topk, latent).sum(1)
    if out is not None and out.shape == (T, latent):
        out.copy_(res)
        return out
    return res.to(out_dtype) if res.dtype != out_dtype else res
