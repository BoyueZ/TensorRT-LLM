# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) DeepGEMM FP8 grouped MoE kernels (masked decode + zero-sync contiguous prefill).

Zero torch.argsort, zero atomic contention on unpermute, single-pass x pre-quantization, linear
coalesced activation+quantization, and deterministic zero-sync contiguous dispatch when DeepGEMM
supports m_indices == -1 skip.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from typing import Iterator

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .mxfp8_sm90 import _align_mxfp8_1x32_to_128x128_kernel

_DG_MASKED_SCRATCH: dict[tuple, dict[str, torch.Tensor]] = {}
_CONTIG_NEG1_SUPPORT: dict[int, bool] = {}
_USE_CONTIG_ZERO_SYNC = os.environ.get("TLLM_SHORTCUT_SM90_CONTIG_ZERO_SYNC", "1") != "0"
_USE_MASKED_V2 = os.environ.get("TLLM_SHORTCUT_SM90_MASKED_MOE_V2", "1") != "0"
_USE_MASKED_BALANCED = os.environ.get("TLLM_SHORTCUT_SM90_MASKED_BALANCED", "1") != "0"
_USE_DG_BSM128 = os.environ.get("TLLM_SHORTCUT_SM90_DG_BSM128", "1") != "0"
_CONTIG_MAX_ALLOC_ROWS = int(os.environ.get("TLLM_SHORTCUT_SM90_CONTIG_MAX_ALLOC_ROWS", "98304"))
_IN_BCG_EAGER_MOE: ContextVar[bool] = ContextVar("sm90_in_bcg_eager_moe", default=False)
_TAIL_ZERO_SYNC_MOE: ContextVar[bool] = ContextVar("sm90_tail_zero_sync_moe", default=False)


def _dg_grouped_masked(deep_gemm, a, b, out, masked_m, exp_m, *, use_pdl: bool = False) -> None:
    """Invoke DeepGEMM masked FP8 grouped GEMM with BLOCK_N%128==0 to avoid SM90 BN=192 register spills."""
    bsm_set = _USE_DG_BSM128 and hasattr(deep_gemm, "set_block_size_multiple_of")
    pdl_set = use_pdl and _USE_DG_BSM128 and hasattr(deep_gemm, "set_pdl")
    if bsm_set:
        deep_gemm.set_block_size_multiple_of((1, 128))
    if pdl_set:
        deep_gemm.set_pdl(True)
    try:
        deep_gemm.m_grouped_fp8_gemm_nt_masked(a, b, out, masked_m, exp_m, disable_ue8m0_cast=True)
    finally:
        if pdl_set:
            deep_gemm.set_pdl(False)
        if bsm_set:
            deep_gemm.set_block_size_multiple_of((1, 1))


def _dg_grouped_contig(deep_gemm, a, b, out, m_ind, m_alloc: int) -> None:
    """Invoke DeepGEMM contiguous FP8 grouped GEMM with BLOCK_N%128==0 + PDL to eliminate SM90 BN=192 spills."""
    bsm_set = _USE_DG_BSM128 and hasattr(deep_gemm, "set_block_size_multiple_of")
    pdl_set = _USE_DG_BSM128 and hasattr(deep_gemm, "set_pdl")
    if bsm_set:
        deep_gemm.set_block_size_multiple_of((1, 128))
    if pdl_set:
        deep_gemm.set_pdl(True)
    try:
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(a, b, out, m_ind, disable_ue8m0_cast=True)
    finally:
        if pdl_set:
            deep_gemm.set_pdl(False)
        if bsm_set:
            deep_gemm.set_block_size_multiple_of((1, 1))


def is_in_bcg_eager_moe() -> bool:
    return _IN_BCG_EAGER_MOE.get()


@contextmanager
def bcg_eager_moe_scope() -> Iterator[None]:
    """Run contiguous MoE eagerly with exact total_pad inside a BCG @eager_on_graph break."""
    tok = _IN_BCG_EAGER_MOE.set(True)
    try:
        yield
    finally:
        _IN_BCG_EAGER_MOE.reset(tok)


@contextmanager
def tail_zero_sync_moe_scope() -> Iterator[None]:
    """Run tail contiguous MoE layers zero-sync to hide post-step host sync bubbles."""
    tok = _TAIL_ZERO_SYNC_MOE.set(True)
    try:
        yield
    finally:
        _TAIL_ZERO_SYNC_MOE.reset(tok)


def align_experts_1x32_to_128x128_inplace(
    w3: torch.Tensor, s3: torch.Tensor, chunk_e: int = 32
) -> torch.Tensor:
    """In-place align ``[E, N, K]`` MXFP8 (1x32 UE8M0) -> 128x128 E4M3, returning ``[E, N//128, K//128]`` fp32 scales.

    Processes ``chunk_e`` experts at a time so peak temporary HBM is ~80 MiB (safe on 4x H200 DEP4).
    """
    E, N, K = w3.shape
    assert N % 128 == 0 and K % 128 == 0
    s_out = torch.empty((E, N // 128, K // 128), dtype=torch.float32, device=w3.device)
    tmp_w = torch.empty((min(chunk_e, E), N, K), dtype=torch.float8_e4m3fn, device=w3.device)
    for e0 in range(0, E, chunk_e):
        e1 = min(e0 + chunk_e, E)
        ce = e1 - e0
        w_buf = tmp_w[:ce]
        _align_mxfp8_1x32_to_128x128_kernel[(ce * (N // 128), K // 128)](
            w3[e0:e1].view(ce * N, K),
            s3[e0:e1].view(ce * N, K // 32),
            w_buf.view(ce * N, K),
            s_out[e0:e1].view(ce * (N // 128), K // 128),
            ce * N,
            K,
            K,
            K // 32,
            K,
            K // 128,
            num_warps=8,
        )
        w3[e0:e1].copy_(w_buf)
    return s_out


def align_experts_1x32_to_128x128(
    w3: torch.Tensor, s3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align ``[E, N, K]`` MXFP8 (1x32 UE8M0) -> ``(w_128 [E, N, K] e4m3, s_128 [E, N//128, K//128] fp32)``."""
    E, N, K = w3.shape
    assert N % 128 == 0 and K % 128 == 0
    w_out = torch.empty_like(w3)
    s_out = torch.empty((E, N // 128, K // 128), dtype=torch.float32, device=w3.device)
    _align_mxfp8_1x32_to_128x128_kernel[(E * (N // 128), K // 128)](
        w3.view(E * N, K),
        s3.view(E * N, K // 32),
        w_out.view(E * N, K),
        s_out.view(E * (N // 128), K // 128),
        E * N,
        K,
        K,
        K // 32,
        K,
        K // 128,
        num_warps=8,
    )
    return w_out, s_out


# ---------------------------------------------------------------------------
# 0. Shared single-pass 1x128 quantization of input tokens x [T, K]
# ---------------------------------------------------------------------------
@triton.jit
def _quant_x_1x128_kernel(
    x_ptr,
    xq_ptr,
    sx_ptr,
    T,
    x_stride_t,
    xq_stride_t,
    sx_stride_k,
    BLOCK_T: tl.constexpr,
):
    """Quantize each token once into FP8 [T, K] + column-major scales [K//128, T]."""
    t0 = tl.program_id(0) * BLOCK_T
    kb = tl.program_id(1)
    t_offs = t0 + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    k_offs = kb * 128 + tl.arange(0, 128)
    x = tl.load(
        x_ptr + t_offs[:, None].to(tl.int64) * x_stride_t + k_offs[None, :],
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
    scale = amax * (1.0 / 448.0)
    q = (x * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv)
    tl.store(
        xq_ptr + t_offs[:, None].to(tl.int64) * xq_stride_t + k_offs[None, :],
        q,
        mask=t_mask[:, None],
    )
    tl.store(sx_ptr + kb.to(tl.int64) * sx_stride_k + t_offs.to(tl.int64), scale, mask=t_mask)


# ---------------------------------------------------------------------------
# 1. Masked DeepGEMM MoE (T = 32..512 / graph capture, 100% CUDA-graph safe, zero atomic!)
# ---------------------------------------------------------------------------
@triton.jit
def _masked_clamp_m_kernel(masked_m_ptr, num_local, max_m, E_PAD: tl.constexpr):
    e = tl.arange(0, E_PAD)
    mask = e < num_local
    c = tl.load(masked_m_ptr + e, mask=mask, other=0)
    tl.store(masked_m_ptr + e, tl.minimum(c, max_m), mask=mask)


@triton.jit
def _masked_assign_slots_kernel(
    expert_ids_ptr,
    masked_m_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    n_pairs,
    ep_start,
    num_local,
    max_m,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    e = tl.load(expert_ids_ptr + offs, mask=mask, other=-1) - ep_start
    valid = mask & (e >= 0) & (e < num_local)
    slot = tl.atomic_add(masked_m_ptr + tl.where(valid, e, 0), tl.where(valid, 1, 0), mask=valid)
    ok = valid & (slot < max_m)
    tl.store(pair_e_ptr + offs, tl.where(ok, e, -1), mask=mask)
    tl.store(pair_slot_ptr + offs, tl.where(ok, slot, -1), mask=mask)


@triton.jit
def _masked_scatter_fp8_kernel(
    xq_ptr,
    sx_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    a_out_ptr,
    sa_out_ptr,
    n_pairs,
    xq_stride_t,
    sx_stride_k,
    a_stride_e,
    a_stride_m,
    sa_stride_e,
    sa_stride_k,
    TOPK: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Copy pre-quantized FP8 x[tok] and scale into MN-major masked DeepGEMM buffers."""
    p0 = tl.program_id(0) * BLOCK_P
    kb = tl.program_id(1)
    k_offs = kb * 128 + tl.arange(0, 128)
    kb64 = kb.to(tl.int64)
    sx_base = sx_ptr + kb64 * sx_stride_k
    for dp in tl.static_range(0, BLOCK_P):
        p = p0 + dp
        if p < n_pairs:
            e = tl.load(pair_e_ptr + p)
            if e >= 0:
                slot = tl.load(pair_slot_ptr + p).to(tl.int64)
                tok = (p // TOPK).to(tl.int64)
                q = tl.load(xq_ptr + tok * xq_stride_t + k_offs)
                s = tl.load(sx_base + tok)
                e64 = e.to(tl.int64)
                tl.store(a_out_ptr + e64 * a_stride_e + slot * a_stride_m + k_offs, q)
                tl.store(sa_out_ptr + e64 * sa_stride_e + kb64 * sa_stride_k + slot, s)


@triton.jit
def _tanh_approx_sm90(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _masked_act_quant_1x128_kernel(
    h_ptr,
    scores_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    a2_out_ptr,
    sa2_out_ptr,
    n_pairs,
    h_stride_e,
    h_stride_m,
    a2_stride_e,
    a2_stride_m,
    sa2_stride_e,
    sa2_stride_k,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    p0 = tl.program_id(0) * BLOCK_P
    kb = tl.program_id(1)
    k_offs = kb * 128 + tl.arange(0, 128)
    for dp in tl.static_range(0, BLOCK_P):
        p = p0 + dp
        if p < n_pairs:
            e = tl.load(pair_e_ptr + p)
            if e >= 0:
                slot = tl.load(pair_slot_ptr + p).to(tl.int64)
                sc = tl.load(scores_ptr + p).to(tl.float32)
                e64 = e.to(tl.int64)
                v = tl.load(h_ptr + e64 * h_stride_e + slot * h_stride_m + k_offs).to(tl.float32)
                pos_v = tl.maximum(v, 0.0)
                lim = tl.where(v > 0.0, (CLAMP * _tanh_approx_sm90(pos_v * INV_CLAMP)).to(tl.bfloat16).to(tl.float32), 0.0)
                sq = (lim * lim).to(tl.bfloat16).to(tl.float32) * sc
                amax = tl.maximum(tl.max(tl.abs(sq), axis=0), 1e-12)
                scale = amax * (1.0 / 448.0)
                q = (sq * tl.div_rn(448.0, amax)).to(tl.float8e4nv)
                tl.store(a2_out_ptr + e64 * a2_stride_e + slot * a2_stride_m + k_offs, q)
                tl.store(sa2_out_ptr + e64 * sa2_stride_e + kb.to(tl.int64) * sa2_stride_k + slot, scale)


@triton.jit
def _masked_gather_sum_kernel(
    y_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    out_ptr,
    T,
    N,
    y_stride_e,
    y_stride_m,
    out_stride_t,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_BF16: tl.constexpr = False,
):
    """Zero-atomic, zero-memset token-centric unpermute + sum across TOPK local experts."""
    tok = tl.program_id(0)
    if tok >= T:
        return
    n_offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offs < N
    base_p = tok.to(tl.int64) * TOPK
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        e = tl.load(pair_e_ptr + base_p + k)
        if e >= 0:
            slot = tl.load(pair_slot_ptr + base_p + k).to(tl.int64)
            val = tl.load(
                y_ptr + e.to(tl.int64) * y_stride_e + slot * y_stride_m + n_offs,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            acc += val
    out_v = acc.to(tl.bfloat16) if OUT_BF16 else acc
    tl.store(out_ptr + tok.to(tl.int64) * out_stride_t + n_offs, out_v, mask=mask)


@triton.jit
def _masked_assign_slots_v2_kernel(
    expert_ids_ptr,
    scores_ptr,
    masked_m_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    slot_tok_ptr,
    slot_score_ptr,
    n_pairs,
    ep_start,
    num_local,
    max_m,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Assign per-expert slots while recording (e, slot) -> (tok, score) for coalesced expert-centric tiles."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    e = tl.load(expert_ids_ptr + offs, mask=mask, other=-1) - ep_start
    valid = mask & (e >= 0) & (e < num_local)
    slot = tl.atomic_add(masked_m_ptr + tl.where(valid, e, 0), tl.where(valid, 1, 0), mask=valid)
    ok = valid & (slot < max_m)
    tl.store(pair_e_ptr + offs, tl.where(ok, e, -1), mask=mask)
    tl.store(pair_slot_ptr + offs, tl.where(ok, slot, -1), mask=mask)
    sc = tl.load(scores_ptr + offs, mask=ok, other=0.0).to(tl.float32)
    dst = e.to(tl.int64) * max_m + slot.to(tl.int64)
    tl.store(slot_tok_ptr + tl.where(ok, dst, 0), (offs // TOPK).to(tl.int32), mask=ok)
    tl.store(slot_score_ptr + tl.where(ok, dst, 0), sc, mask=ok)


@triton.jit
def _masked_scatter_fp8_expert_tile_kernel(
    xq_ptr,
    sx_ptr,
    masked_m_ptr,
    slot_tok_ptr,
    a_out_ptr,
    sa_out_ptr,
    max_m,
    xq_stride_t,
    sx_stride_k,
    a_stride_e,
    a_stride_m,
    sa_stride_e,
    sa_stride_k,
    BM: tl.constexpr,
):
    e = tl.program_id(0)
    m_tile = tl.program_id(1)
    kb = tl.program_id(2)
    m_e = tl.load(masked_m_ptr + e)
    s0 = m_tile * BM
    if s0 >= m_e:
        return
    s_offs = s0 + tl.arange(0, BM)
    s_mask = s_offs < m_e
    e64 = e.to(tl.int64)
    kb64 = kb.to(tl.int64)
    toks = tl.load(slot_tok_ptr + e64 * max_m + s_offs, mask=s_mask, other=0).to(tl.int64)
    k_offs = kb * 128 + tl.arange(0, 128)
    q = tl.load(xq_ptr + toks[:, None] * xq_stride_t + k_offs[None, :], mask=s_mask[:, None])
    s = tl.load(sx_ptr + kb64 * sx_stride_k + toks, mask=s_mask, other=0.0)
    tl.store(
        a_out_ptr + e64 * a_stride_e + s_offs[:, None].to(tl.int64) * a_stride_m + k_offs[None, :],
        q,
        mask=s_mask[:, None],
    )
    tl.store(sa_out_ptr + e64 * sa_stride_e + kb64 * sa_stride_k + s_offs.to(tl.int64), s, mask=s_mask)


@triton.jit
def _masked_act_quant_expert_tile_kernel(
    h_ptr,
    masked_m_ptr,
    slot_score_ptr,
    a2_out_ptr,
    sa2_out_ptr,
    max_m,
    h_stride_e,
    h_stride_m,
    a2_stride_e,
    a2_stride_m,
    sa2_stride_e,
    sa2_stride_k,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BM: tl.constexpr,
):
    e = tl.program_id(0)
    m_tile = tl.program_id(1)
    kb = tl.program_id(2)
    m_e = tl.load(masked_m_ptr + e)
    s0 = m_tile * BM
    if s0 >= m_e:
        return
    s_offs = s0 + tl.arange(0, BM)
    s_mask = s_offs < m_e
    e64 = e.to(tl.int64)
    kb64 = kb.to(tl.int64)
    k_offs = kb * 128 + tl.arange(0, 128)
    sc = tl.load(slot_score_ptr + e64 * max_m + s_offs, mask=s_mask, other=0.0).to(tl.float32)
    v = tl.load(
        h_ptr + e64 * h_stride_e + s_offs[:, None].to(tl.int64) * h_stride_m + k_offs[None, :],
        mask=s_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    pos_v = tl.maximum(v, 0.0)
    lim = tl.where(
        v > 0.0,
        (CLAMP * _tanh_approx_sm90(pos_v * INV_CLAMP)).to(tl.bfloat16).to(tl.float32),
        0.0,
    )
    sq = (lim * lim).to(tl.bfloat16).to(tl.float32) * sc[:, None]
    amax = tl.maximum(tl.max(tl.abs(sq), axis=1), 1e-12)
    scale = amax * (1.0 / 448.0)
    q = (sq * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv)
    tl.store(
        a2_out_ptr + e64 * a2_stride_e + s_offs[:, None].to(tl.int64) * a2_stride_m + k_offs[None, :],
        q,
        mask=s_mask[:, None],
    )
    tl.store(sa2_out_ptr + e64 * sa2_stride_e + kb64 * sa2_stride_k + s_offs.to(tl.int64), scale, mask=s_mask)


@triton.jit
def _masked_scatter_balanced_kernel(
    xq_ptr,
    sx_ptr,
    masked_m_ptr,
    slot_tok_ptr,
    a_out_ptr,
    sa_out_ptr,
    max_m,
    xq_stride_t,
    sx_stride_k,
    a_stride_e,
    a_stride_m,
    sa_stride_e,
    sa_stride_k,
    E_LOC: tl.constexpr,
    E_PAD: tl.constexpr,
    BM: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
):
    """Work-balanced persistent scatter over valid expert tiles via in-register prefix sum of masked_m."""
    wid = tl.program_id(0)
    kb = tl.program_id(1)
    e_idx = tl.arange(0, E_PAD)
    e_mask = e_idx < E_LOC
    cnts = tl.load(masked_m_ptr + e_idx, mask=e_mask, other=0)
    n_tiles = (cnts + (BM - 1)) // BM
    ends = tl.cumsum(n_tiles, axis=0)
    starts = ends - n_tiles
    total_tiles = tl.sum(n_tiles, axis=0)
    if wid >= total_tiles:
        return
    kb64 = kb.to(tl.int64)
    k_offs = kb * 128 + tl.arange(0, 128)
    s_base = tl.arange(0, BM)
    sx_k = sx_ptr + kb64 * sx_stride_k
    t = wid
    while t < total_tiles:
        e = tl.sum((ends <= t).to(tl.int32), axis=0)
        is_e = e_idx == e
        t_local = t - tl.sum(tl.where(is_e, starts, 0), axis=0)
        m_e = tl.sum(tl.where(is_e, cnts, 0), axis=0)
        s_offs = t_local * BM + s_base
        s_mask = s_offs < m_e
        e64 = e.to(tl.int64)
        toks = tl.load(slot_tok_ptr + e64 * max_m + s_offs, mask=s_mask, other=0).to(tl.int64)
        q = tl.load(xq_ptr + toks[:, None] * xq_stride_t + k_offs[None, :], mask=s_mask[:, None])
        s = tl.load(sx_k + toks, mask=s_mask, other=0.0)
        tl.store(
            a_out_ptr + e64 * a_stride_e + s_offs[:, None].to(tl.int64) * a_stride_m + k_offs[None, :],
            q,
            mask=s_mask[:, None],
        )
        tl.store(
            sa_out_ptr + e64 * sa_stride_e + kb64 * sa_stride_k + s_offs.to(tl.int64),
            s,
            mask=s_mask,
        )
        t += NUM_WORKERS


@triton.jit
def _masked_act_quant_balanced_kernel(
    h_ptr,
    masked_m_ptr,
    slot_score_ptr,
    a2_out_ptr,
    sa2_out_ptr,
    max_m,
    h_stride_e,
    h_stride_m,
    a2_stride_e,
    a2_stride_m,
    sa2_stride_e,
    sa2_stride_k,
    E_LOC: tl.constexpr,
    E_PAD: tl.constexpr,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BM: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
):
    """Work-balanced persistent clamped-ReLU^2 * score + 1x128 FP8 quant over valid expert tiles."""
    wid = tl.program_id(0)
    kb = tl.program_id(1)
    e_idx = tl.arange(0, E_PAD)
    e_mask = e_idx < E_LOC
    cnts = tl.load(masked_m_ptr + e_idx, mask=e_mask, other=0)
    n_tiles = (cnts + (BM - 1)) // BM
    ends = tl.cumsum(n_tiles, axis=0)
    starts = ends - n_tiles
    total_tiles = tl.sum(n_tiles, axis=0)
    if wid >= total_tiles:
        return
    kb64 = kb.to(tl.int64)
    k_offs = kb * 128 + tl.arange(0, 128)
    s_base = tl.arange(0, BM)
    t = wid
    while t < total_tiles:
        e = tl.sum((ends <= t).to(tl.int32), axis=0)
        is_e = e_idx == e
        t_local = t - tl.sum(tl.where(is_e, starts, 0), axis=0)
        m_e = tl.sum(tl.where(is_e, cnts, 0), axis=0)
        s_offs = t_local * BM + s_base
        s_mask = s_offs < m_e
        e64 = e.to(tl.int64)
        sc = tl.load(slot_score_ptr + e64 * max_m + s_offs, mask=s_mask, other=0.0).to(tl.float32)
        v = tl.load(
            h_ptr + e64 * h_stride_e + s_offs[:, None].to(tl.int64) * h_stride_m + k_offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        pos_v = tl.maximum(v, 0.0)
        lim = (CLAMP * _tanh_approx_sm90(pos_v * INV_CLAMP)).to(tl.bfloat16).to(tl.float32)
        sq = (lim * lim).to(tl.bfloat16).to(tl.float32) * sc[:, None]
        amax = tl.maximum(tl.max(tl.abs(sq), axis=1), 1e-12)
        scale = amax * (1.0 / 448.0)
        q = (sq * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv)
        tl.store(
            a2_out_ptr + e64 * a2_stride_e + s_offs[:, None].to(tl.int64) * a2_stride_m + k_offs[None, :],
            q,
            mask=s_mask[:, None],
        )
        tl.store(
            sa2_out_ptr + e64 * sa2_stride_e + kb64 * sa2_stride_k + s_offs.to(tl.int64),
            scale,
            mask=s_mask,
        )
        t += NUM_WORKERS


@triton.jit
def _masked_gather_sum_reset_kernel(
    y_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    masked_m_ptr,
    out_ptr,
    T,
    N,
    E_loc,
    y_stride_e,
    y_stride_m,
    out_stride_t,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    E_PAD: tl.constexpr,
    OUT_BF16: tl.constexpr = False,
):
    """Token-centric unpermute + sum across TOPK local experts with inline masked_m zero-reset."""
    tok = tl.program_id(0)
    nb = tl.program_id(1)
    if tok == 0 and nb == 0:
        eo = tl.arange(0, E_PAD)
        tl.store(masked_m_ptr + eo, 0, mask=eo < E_loc)
    if tok >= T:
        return
    n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offs < N
    base_p = tok.to(tl.int64) * TOPK
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        e = tl.load(pair_e_ptr + base_p + k)
        if e >= 0:
            slot = tl.load(pair_slot_ptr + base_p + k).to(tl.int64)
            val = tl.load(
                y_ptr + e.to(tl.int64) * y_stride_e + slot * y_stride_m + n_offs,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            acc += val
    out_v = acc.to(tl.bfloat16) if OUT_BF16 else acc
    tl.store(out_ptr + tok.to(tl.int64) * out_stride_t + n_offs, out_v, mask=mask)


def _alloc_masked_entry(dev, E_loc, cap_m, latent, inter, cap_p, cap_t):
    # Strict sequential liveness across both FP8 and BF16 masked MoE:
    #   FP8 : a1 (main[0:a1]) -> h1 (main[h1_off:]) -> a2 (aux) -> y2 (main[0:y2])
    #   BF16: a1 (main[0:y2]) -> a2 (aux) -> y2 (main[0:y2])
    a1_bytes = E_loc * cap_m * latent
    h1_off = ((a1_bytes + 255) // 256) * 256
    h1_bytes = E_loc * cap_m * inter * 2
    y2_bytes = E_loc * cap_m * latent * 2
    main_pool = torch.empty((max(y2_bytes, h1_off + h1_bytes),), dtype=torch.uint8, device=dev)
    aux_pool = torch.empty((max(E_loc * cap_m * inter * 2, 256),), dtype=torch.uint8, device=dev)
    return dict(
        cap_m=cap_m,
        cap_p=cap_p,
        cap_t=cap_t,
        pinned_by_graph=False,
        h1_off=h1_off,
        masked_m=torch.zeros((E_loc,), dtype=torch.int32, device=dev),
        masked_m_bf16=torch.zeros((E_loc,), dtype=torch.int32, device=dev),
        pair_e=torch.empty((cap_p,), dtype=torch.int32, device=dev),
        pair_slot=torch.empty((cap_p,), dtype=torch.int32, device=dev),
        slot_tok=torch.empty((E_loc * cap_m,), dtype=torch.int32, device=dev),
        slot_score=torch.empty((E_loc * cap_m,), dtype=torch.float32, device=dev),
        xq_flat=torch.empty((cap_t * latent,), dtype=torch.float8_e4m3fn, device=dev),
        sx_flat=torch.empty(((latent // 128) * cap_t,), dtype=torch.float32, device=dev),
        main_pool=main_pool,
        aux_pool=aux_pool,
        sa1_flat=torch.empty((E_loc * (latent // 128) * cap_m,), dtype=torch.float32, device=dev),
        sa2_flat=torch.empty((E_loc * (inter // 128) * cap_m,), dtype=torch.float32, device=dev),
    )


def _get_shared_masked_entry(dev, E_loc, max_m, latent, inter, n_pairs, T):
    """Unified CUDA-graph-reusable scratch arena shared by FP8 and BF16 masked MoE."""
    key = (dev, E_loc, latent, inter)
    b = _DG_MASKED_SCRATCH.get(key)
    fits = b is not None and b["cap_m"] >= max_m and b["cap_p"] >= n_pairs and b["cap_t"] >= T
    if torch.cuda.is_current_stream_capturing():
        if fits:
            b["pinned_by_graph"] = True
            return b
        return _alloc_masked_entry(dev, E_loc, max_m, latent, inter, n_pairs, T)
    if fits:
        return b
    if b is None or not b["pinned_by_graph"]:
        default_cap_m = 640 if E_loc <= 64 else (384 if E_loc <= 128 else 256)
        if max_m > default_cap_m:
            return _alloc_masked_entry(dev, E_loc, max_m, latent, inter, n_pairs, T)
        cap_m = max(max_m, default_cap_m, b["cap_m"] if b is not None else 0)
        cap_p = max(n_pairs, cap_m * 10, b["cap_p"] if b is not None else 0)
        cap_t = max(T, cap_m, b["cap_t"] if b is not None else 0)
        if b is not None:
            _DG_MASKED_SCRATCH.pop(key, None)
            del b
        b = _alloc_masked_entry(dev, E_loc, cap_m, latent, inter, cap_p, cap_t)
        _DG_MASKED_SCRATCH[key] = b
        return b
    return _alloc_masked_entry(dev, E_loc, max_m, latent, inter, n_pairs, T)


def _get_masked_scratch(dev, E_loc, max_m, latent, inter, n_pairs, T):
    """CUDA-graph-safe contiguous scratch per (dev, E_loc, latent, inter) — never drops live graph pointers."""
    b = _get_shared_masked_entry(dev, E_loc, max_m, latent, inter, n_pairs, T)
    mp = b["main_pool"]
    ap = b["aux_pool"]
    h1_off = b["h1_off"]
    a1_n = E_loc * max_m * latent
    h1_n = E_loc * max_m * inter * 2
    a2_n = E_loc * max_m * inter
    y2_n = E_loc * max_m * latent * 2
    return dict(
        masked_m=b["masked_m"],
        pair_e=b["pair_e"][:n_pairs],
        pair_slot=b["pair_slot"][:n_pairs],
        slot_tok=b["slot_tok"][: E_loc * max_m],
        slot_score=b["slot_score"][: E_loc * max_m],
        xq=b["xq_flat"][: T * latent].view(T, latent),
        sx=b["sx_flat"][: (latent // 128) * T].view(latent // 128, T),
        a1=mp[:a1_n].view(torch.float8_e4m3fn).view(E_loc, max_m, latent),
        sa1_cm=b["sa1_flat"][: E_loc * (latent // 128) * max_m].view(E_loc, latent // 128, max_m),
        h1=mp[h1_off : h1_off + h1_n].view(torch.bfloat16).view(E_loc, max_m, inter),
        a2=ap[:a2_n].view(torch.float8_e4m3fn).view(E_loc, max_m, inter),
        sa2_cm=b["sa2_flat"][: E_loc * (inter // 128) * max_m].view(E_loc, inter // 128, max_m),
        y2=mp[:y2_n].view(torch.bfloat16).view(E_loc, max_m, latent),
    )


def _get_bf16_shared_masked_scratch(dev, E_loc, max_m, K, N, n_pairs, T):
    """Slice BF16 masked MoE buffers from the unified shared masked arena."""
    b = _get_shared_masked_entry(dev, E_loc, max_m, K, N, n_pairs, T)
    ky = b["main_pool"][: E_loc * max_m * K * 2].view(torch.bfloat16).view(E_loc, max_m, K)
    return dict(
        masked_m=b["masked_m_bf16"],
        pair_e=b["pair_e"][:n_pairs],
        pair_slot=b["pair_slot"][:n_pairs],
        slot_tok=b["slot_tok"][: E_loc * max_m],
        slot_score=b["slot_score"][: E_loc * max_m],
        a1=ky,
        a2=b["aux_pool"][: E_loc * max_m * N * 2].view(torch.bfloat16).view(E_loc, max_m, N),
        y2=ky,
    )


def deepgemm_moe_masked_sm90(
    x: torch.Tensor | None,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_w_128: torch.Tensor,
    up_s_128: torch.Tensor,
    dn_w_128: torch.Tensor,
    dn_s_128: torch.Tensor,
    ep_rank: int,
    clamp: float,
    num_experts: int | None = None,
    *,
    x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """100% CUDA-graph-safe masked DeepGEMM MoE (expert-centric v2 for DEP4/DEP8 E_loc<=64, v1 for E_loc>64)."""
    from tensorrt_llm import deep_gemm

    ref = x_fp8[0] if x_fp8 is not None else x
    assert ref is not None
    T, latent = ref.shape
    dev = ref.device
    if T == 0:
        return out if (out is not None and out.shape == (0, latent)) else torch.empty((0, latent), dtype=out_dtype, device=dev)
    topk = expert_ids.shape[1]
    n_pairs = T * topk
    E_loc, inter, _ = up_w_128.shape
    E_tot = int(num_experts) if num_experts is not None and num_experts >= E_loc else E_loc
    ep_start = ep_rank * E_loc

    exp_m = min(64, max(1, (n_pairs + E_tot - 1) // E_tot))
    if E_loc <= 64 and T <= 640:
        exp_m = min(exp_m, 8 if T >= 384 else 2)
    # Top-k experts per token are distinct, so no local expert can ever receive more than T tokens.
    # Sizing max_m = align64(T) up to 1024 (E_loc<=64) / 512 (E_loc>64) guarantees zero overflow.
    max_t_cap = 1024 if E_loc <= 64 else 512
    max_m = max(64, ((min(T, max_t_cap) + 63) // 64) * 64)
    b = _get_masked_scratch(dev, E_loc, max_m, latent, inter, n_pairs, T)
    masked_m = b["masked_m"]
    pair_e, pair_slot = b["pair_e"], b["pair_slot"]
    a1, sa1_cm, h1 = b["a1"], b["sa1_cm"], b["h1"]
    a2, sa2_cm, y2 = b["a2"], b["sa2_cm"], b["y2"]

    if x_fp8 is not None:
        xq, sx = x_fp8
    else:
        assert x is not None
        xq, sx = b["xq"], b["sx"]
        bt = 8 if T >= 64 else 4
        _quant_x_1x128_kernel[(triton.cdiv(T, bt), latent // 128)](
            x, xq, sx, T, x.stride(0), xq.stride(0), sx.stride(0), BLOCK_T=bt, num_warps=4
        )

    use_v2 = _USE_MASKED_V2 and E_loc <= 64
    if use_v2:
        slot_tok, slot_score = b["slot_tok"], b["slot_score"]
        bm = 8 if T <= 96 else 16
        m_tiles = triton.cdiv(max_m, bm)
        _masked_assign_slots_v2_kernel[(triton.cdiv(n_pairs, 256),)](
            expert_ids,
            scores,
            masked_m,
            pair_e,
            pair_slot,
            slot_tok,
            slot_score,
            n_pairs,
            ep_start,
            E_loc,
            max_m,
            TOPK=topk,
            BLOCK=256,
            num_warps=4,
        )
        if T > max_m:
            _masked_clamp_m_kernel[(1,)](
                masked_m, E_loc, max_m, E_PAD=triton.next_power_of_2(max(E_loc, 16)), num_warps=4
            )
        e_pad = triton.next_power_of_2(max(E_loc, 16))
        if _USE_MASKED_BALANCED:
            if T >= 256:
                nw_sc, bm_sc, sc_warps = 256, 8, 2
            elif T > 48:
                nw_sc, bm_sc, sc_warps = 128, 16, 4
            else:
                nw_sc, bm_sc, sc_warps = 32, 4, 4
            _masked_scatter_balanced_kernel[(nw_sc, latent // 128)](
                xq,
                sx,
                masked_m,
                slot_tok,
                a1,
                sa1_cm,
                max_m,
                xq.stride(0),
                sx.stride(0),
                a1.stride(0),
                a1.stride(1),
                sa1_cm.stride(0),
                sa1_cm.stride(1),
                E_LOC=E_loc,
                E_PAD=e_pad,
                BM=bm_sc,
                NUM_WORKERS=nw_sc,
                num_warps=sc_warps,
            )
        else:
            _masked_scatter_fp8_expert_tile_kernel[(E_loc, m_tiles, latent // 128)](
                xq,
                sx,
                masked_m,
                slot_tok,
                a1,
                sa1_cm,
                max_m,
                xq.stride(0),
                sx.stride(0),
                a1.stride(0),
                a1.stride(1),
                sa1_cm.stride(0),
                sa1_cm.stride(1),
                BM=bm,
                num_warps=4,
            )
        sa1 = sa1_cm.transpose(1, 2)
        dg_pdl = T <= 640
        _dg_grouped_masked(deep_gemm, (a1, sa1), (up_w_128, up_s_128), h1, masked_m, exp_m, use_pdl=dg_pdl)
        if _USE_MASKED_BALANCED:
            from ..cute_sm90 import masked_act_quant_cute_sm90

            if not masked_act_quant_cute_sm90(
                h1,
                masked_m,
                slot_score,
                a2,
                sa2_cm,
                T=T,
                e_loc=E_loc,
                max_m=max_m,
                inter=inter,
                clamp=float(clamp),
            ):
                if T >= 256:
                    nw_aq, bm_aq, aq_warps = 256, 8, 2
                elif T > 96:
                    nw_aq, bm_aq, aq_warps = 128, 16, 4
                else:
                    nw_aq, bm_aq, aq_warps = 16, 4, 4
                _masked_act_quant_balanced_kernel[(nw_aq, inter // 128)](
                    h1,
                    masked_m,
                    slot_score,
                    a2,
                    sa2_cm,
                    max_m,
                    h1.stride(0),
                    h1.stride(1),
                    a2.stride(0),
                    a2.stride(1),
                    sa2_cm.stride(0),
                    sa2_cm.stride(1),
                    E_LOC=E_loc,
                    E_PAD=e_pad,
                    CLAMP=float(clamp),
                    INV_CLAMP=float(1.0 / clamp),
                    BM=bm_aq,
                    NUM_WORKERS=nw_aq,
                    num_warps=aq_warps,
                )
        else:
            _masked_act_quant_expert_tile_kernel[(E_loc, m_tiles, inter // 128)](
                h1,
                masked_m,
                slot_score,
                a2,
                sa2_cm,
                max_m,
                h1.stride(0),
                h1.stride(1),
                a2.stride(0),
                a2.stride(1),
                sa2_cm.stride(0),
                sa2_cm.stride(1),
                CLAMP=float(clamp),
                INV_CLAMP=float(1.0 / clamp),
                BM=bm,
                num_warps=4,
            )
        sa2 = sa2_cm.transpose(1, 2)
        _dg_grouped_masked(deep_gemm, (a2, sa2), (dn_w_128, dn_s_128), y2, masked_m, exp_m, use_pdl=dg_pdl)
        out_bf16 = out_dtype == torch.bfloat16
        exp_dt = torch.bfloat16 if out_bf16 else torch.float32
        out_buf = (
            out
            if (out is not None and out.dtype == exp_dt and out.shape == (T, latent) and out.is_contiguous())
            else torch.empty((T, latent), dtype=exp_dt, device=dev)
        )
        if T > 320 and latent % 1024 == 0:
            bn_g, g_warps = 1024, 8
        elif latent % 512 == 0:
            bn_g, g_warps = 512, 4
        else:
            bn_g, g_warps = 256, 4
        _masked_gather_sum_reset_kernel[(T, triton.cdiv(latent, bn_g))](
            y2,
            pair_e,
            pair_slot,
            masked_m,
            out_buf,
            T,
            latent,
            E_loc,
            y2.stride(0),
            y2.stride(1),
            out_buf.stride(0),
            TOPK=topk,
            BLOCK_N=bn_g,
            E_PAD=triton.next_power_of_2(max(E_loc, 16)),
            OUT_BF16=out_bf16,
            num_warps=g_warps,
        )
        return out_buf

    masked_m.zero_()
    _masked_assign_slots_kernel[(triton.cdiv(n_pairs, 256),)](
        expert_ids, masked_m, pair_e, pair_slot, n_pairs, ep_start, E_loc, max_m, BLOCK=256, num_warps=4
    )
    if T > max_m:
        _masked_clamp_m_kernel[(1,)](
            masked_m, E_loc, max_m, E_PAD=triton.next_power_of_2(max(E_loc, 16)), num_warps=4
        )
    bp = 8
    _masked_scatter_fp8_kernel[(triton.cdiv(n_pairs, bp), latent // 128)](
        xq, sx, pair_e, pair_slot, a1, sa1_cm, n_pairs,
        xq.stride(0), sx.stride(0), a1.stride(0), a1.stride(1), sa1_cm.stride(0), sa1_cm.stride(1),
        TOPK=topk, BLOCK_P=bp, num_warps=4,
    )
    sa1 = sa1_cm.transpose(1, 2)
    _dg_grouped_masked(deep_gemm, (a1, sa1), (up_w_128, up_s_128), h1, masked_m, exp_m)

    _masked_act_quant_1x128_kernel[(triton.cdiv(n_pairs, bp), inter // 128)](
        h1, scores, pair_e, pair_slot, a2, sa2_cm, n_pairs,
        h1.stride(0), h1.stride(1), a2.stride(0), a2.stride(1), sa2_cm.stride(0), sa2_cm.stride(1),
        CLAMP=float(clamp), INV_CLAMP=float(1.0 / clamp), BLOCK_P=bp, num_warps=4,
    )
    sa2 = sa2_cm.transpose(1, 2)
    _dg_grouped_masked(deep_gemm, (a2, sa2), (dn_w_128, dn_s_128), y2, masked_m, exp_m)

    out_bf16 = out_dtype == torch.bfloat16
    exp_dt = torch.bfloat16 if out_bf16 else torch.float32
    out_buf = (
        out
        if (out is not None and out.dtype == exp_dt and out.shape == (T, latent) and out.is_contiguous())
        else torch.empty((T, latent), dtype=exp_dt, device=dev)
    )
    _masked_gather_sum_kernel[(T, triton.cdiv(latent, 256))](
        y2, pair_e, pair_slot, out_buf, T, latent, y2.stride(0), y2.stride(1), out_buf.stride(0),
        TOPK=topk, BLOCK_N=256, OUT_BF16=out_bf16, num_warps=4,
    )
    return out_buf


# ---------------------------------------------------------------------------
# 2. Contiguous DeepGEMM MoE (Prefill T > 512: zero-sync when supported, linear act_quant, zero-atomic!)
# ---------------------------------------------------------------------------
@triton.jit
def _contig_count_kernel(expert_ids_ptr, counts_ptr, n_pairs, ep_start, num_local, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    e = tl.load(expert_ids_ptr + offs, mask=mask, other=-1) - ep_start
    valid = mask & (e >= 0) & (e < num_local)
    tl.atomic_add(counts_ptr + tl.where(valid, e, 0), 1, mask=valid)


@triton.jit
def _contig_prefix_128_kernel(counts_ptr, offsets_ptr, total_pad_ptr, num_local, E_PAD: tl.constexpr):
    e = tl.arange(0, E_PAD)
    mask = e < num_local
    c = tl.load(counts_ptr + e, mask=mask, other=0)
    pad_c = tl.where(c > 0, ((c + 127) // 128) * 128, 0)
    off = tl.cumsum(pad_c, axis=0) - pad_c
    tl.store(offsets_ptr + e, off, mask=mask)
    tl.store(total_pad_ptr, tl.sum(pad_c, axis=0))


@triton.jit
def _contig_fill_mind_kernel(
    counts_ptr, offsets_ptr, m_ind_ptr, slot_tok_ptr, slot_score_ptr, num_local
):
    e = tl.program_id(0)
    c = tl.load(counts_ptr + e)
    if c == 0:
        return
    off = tl.load(offsets_ptr + e)
    pad_c = ((c + 127) // 128) * 128
    r = tl.arange(0, 128)
    for b in range(0, pad_c, 128):
        tl.store(m_ind_ptr + off + b + r, e)
    tail_pos = c + r
    tail_mask = tail_pos < pad_c
    tl.store(slot_tok_ptr + off + tail_pos, -1, mask=tail_mask)
    tl.store(slot_score_ptr + off + tail_pos, 0.0, mask=tail_mask)


@triton.jit
def _contig_scatter_slots_kernel(
    expert_ids_ptr, scores_ptr, offsets_ptr, cursor_ptr, pair_dst_ptr, slot_tok_ptr, slot_score_ptr,
    n_pairs, ep_start, num_local, TOPK: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    e = tl.load(expert_ids_ptr + offs, mask=mask, other=-1) - ep_start
    valid = mask & (e >= 0) & (e < num_local)
    e_safe = tl.where(valid, e, 0)
    local_pos = tl.atomic_add(cursor_ptr + e_safe, 1, mask=valid)
    base = tl.load(offsets_ptr + e_safe, mask=valid, other=0)
    dst = base + local_pos
    dst_safe = tl.where(valid, dst, 0)
    tl.store(pair_dst_ptr + offs, tl.where(valid, dst, -1), mask=mask)
    tl.store(slot_tok_ptr + dst_safe, offs // TOPK, mask=valid)
    sc = tl.load(scores_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    tl.store(slot_score_ptr + dst_safe, sc, mask=valid)


@triton.jit
def _contig_cta_hist_kernel(
    expert_ids_ptr, cta_hist_ptr, n_pairs, ep_start, num_local,
    BLOCK: tl.constexpr, E_PAD: tl.constexpr,
):
    cid = tl.program_id(0)
    offs = cid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    e = tl.load(expert_ids_ptr + offs, mask=mask, other=-1) - ep_start
    valid = mask & (e >= 0) & (e < num_local)
    h = tl.histogram(tl.where(valid, e, 0), E_PAD, mask=valid)
    bins = tl.arange(0, E_PAD)
    tl.store(cta_hist_ptr + cid * num_local + bins, h, mask=bins < num_local)


@triton.jit
def _contig_cta_prefix_kernel(
    cta_hist_ptr, counts_ptr, offsets_ptr, total_pad_ptr, cta_base_ptr,
    n_ctas, num_local, E_PAD: tl.constexpr,
):
    bins = tl.arange(0, E_PAD)
    bmask = bins < num_local
    acc = tl.zeros((E_PAD,), dtype=tl.int32)
    for c in range(0, n_ctas):
        h = tl.load(cta_hist_ptr + c * num_local + bins, mask=bmask, other=0)
        tl.store(cta_base_ptr + c * num_local + bins, acc, mask=bmask)
        acc += h
    tl.store(counts_ptr + bins, acc, mask=bmask)
    pad_c = tl.where(acc > 0, ((acc + 127) // 128) * 128, 0)
    off = tl.cumsum(pad_c, axis=0) - pad_c
    tl.store(offsets_ptr + bins, off, mask=bmask)
    tl.store(total_pad_ptr, tl.sum(pad_c, axis=0))


@triton.jit
def _contig_max_op(a, b):
    return tl.maximum(a, b)


@triton.jit
def _contig_scatter_slots_noatomic_kernel(
    expert_ids_ptr, scores_ptr, offsets_ptr, cta_base_ptr,
    pair_dst_ptr, slot_tok_ptr, slot_score_ptr,
    n_pairs, ep_start, num_local,
    TOPK: tl.constexpr, BLOCK: tl.constexpr,
):
    """Zero-atomic contiguous slot assignment using in-register bitonic sort and segmented scan."""
    cid = tl.program_id(0)
    local_idx = tl.arange(0, BLOCK)
    offs = cid * BLOCK + local_idx
    mask = offs < n_pairs
    e = tl.load(expert_ids_ptr + offs, mask=mask, other=-1) - ep_start
    valid = mask & (e >= 0) & (e < num_local)
    tl.store(pair_dst_ptr + offs, -1, mask=mask & (~valid))
    if tl.sum(valid.to(tl.int32)) == 0:
        return
    e_key = tl.where(valid, e, num_local)
    packed = (e_key << 12) | local_idx
    s_packed = tl.sort(packed)
    s_e = s_packed >> 12
    s_idx = s_packed & 0xFFF
    s_valid = s_e < num_local

    key_first = (s_e << 12) | (0xFFF - local_idx)
    scan_max = tl.associative_scan(key_first, axis=0, combine_fn=_contig_max_op)
    first_pos = 0xFFF - (scan_max & 0xFFF)
    local_rank = local_idx - first_pos

    s_e_safe = tl.where(s_valid, s_e, 0)
    off_e = tl.load(offsets_ptr + s_e_safe, mask=s_valid, other=0)
    cbase_e = tl.load(cta_base_ptr + cid * num_local + s_e_safe, mask=s_valid, other=0)
    dst = off_e + cbase_e + local_rank
    orig_offs = cid * BLOCK + s_idx
    tl.store(pair_dst_ptr + orig_offs, dst, mask=s_valid)
    dst_safe = tl.where(s_valid, dst, 0)
    tl.store(slot_tok_ptr + dst_safe, orig_offs // TOPK, mask=s_valid)
    sc = tl.load(scores_ptr + orig_offs, mask=s_valid, other=0.0).to(tl.float32)
    tl.store(slot_score_ptr + dst_safe, sc, mask=s_valid)


@triton.jit
def _contig_fill_mind_par_kernel(
    counts_ptr, offsets_ptr, m_ind_ptr, slot_tok_ptr, slot_score_ptr,
    num_local, CHUNKS: tl.constexpr,
):
    e = tl.program_id(0)
    cid = tl.program_id(1)
    c = tl.load(counts_ptr + e)
    if c == 0:
        return
    off = tl.load(offsets_ptr + e)
    pad_c = ((c + 127) // 128) * 128
    n_blk = pad_c // 128
    r = tl.arange(0, 128)
    for blk in range(cid, n_blk, CHUNKS):
        tl.store(m_ind_ptr + off + blk * 128 + r, e, cache_modifier=".cs")
    if cid == 0:
        tail_pos = c + r
        tail_mask = tail_pos < pad_c
        tl.store(slot_tok_ptr + off + tail_pos, -1, mask=tail_mask)
        tl.store(slot_score_ptr + off + tail_pos, 0.0, mask=tail_mask)


@triton.jit
def _contig_scatter_fp8_v2_kernel(
    xq_ptr, sx_ptr, slot_tok_ptr, m_ind_ptr, a_out_ptr, sa_out_ptr,
    M_alloc, xq_stride_t, sx_stride_k, a_stride_m, sa_stride_k,
    BLOCK_M: tl.constexpr, K_UNROLL: tl.constexpr, TOTAL_KB: tl.constexpr,
):
    """Streaming coalesced scatter of pre-quantized FP8 x[tok] into contiguous DeepGEMM rows."""
    m0 = tl.program_id(0) * BLOCK_M
    kb0 = tl.program_id(1) * K_UNROLL
    if tl.load(m_ind_ptr + m0) < 0:
        return
    m_offs = m0 + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_alloc
    tok = tl.load(slot_tok_ptr + m_offs, mask=m_mask, other=-1)
    valid = m_mask & (tok >= 0)
    tok64 = tl.where(valid, tok, 0).to(tl.int64)
    m64 = m_offs.to(tl.int64)
    for u in tl.static_range(K_UNROLL):
        kb = kb0 + u
        if kb < TOTAL_KB:
            k_offs = kb * 128 + tl.arange(0, 128)
            kb64 = tl.full((), kb, tl.int64)
            q = tl.load(
                xq_ptr + tok64[:, None] * xq_stride_t + k_offs[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            s = tl.load(
                sx_ptr + kb64 * sx_stride_k + tok64,
                mask=valid,
                other=0.0,
                eviction_policy="evict_last",
            )
            tl.store(
                a_out_ptr + m64[:, None] * a_stride_m + k_offs[None, :],
                q,
                mask=m_mask[:, None],
                cache_modifier=".cs",
            )
            tl.store(
                sa_out_ptr + kb64 * sa_stride_k + m64,
                s,
                mask=m_mask,
                cache_modifier=".cs",
            )


@triton.jit
def _contig_scatter_fp8_linear_kernel(
    xq_ptr, sx_ptr, slot_tok_ptr, m_ind_ptr, a_out_ptr, sa_out_ptr,
    M_alloc, xq_stride_t, sx_stride_k, a_stride_m, sa_stride_k,
    BLOCK_M: tl.constexpr,
):
    """Linear coalesced scatter of pre-quantized FP8 x[tok] into contiguous DeepGEMM rows (skips m_ind < 0)."""
    m0 = tl.program_id(0) * BLOCK_M
    kb = tl.program_id(1)
    if tl.load(m_ind_ptr + m0) < 0:
        return
    m_offs = m0 + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_alloc
    tok = tl.load(slot_tok_ptr + m_offs, mask=m_mask, other=-1)
    valid = m_mask & (tok >= 0)
    tok64 = tl.where(valid, tok, 0).to(tl.int64)
    k_offs = kb * 128 + tl.arange(0, 128)
    kb64 = kb.to(tl.int64)
    q = tl.load(
        xq_ptr + tok64[:, None] * xq_stride_t + k_offs[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    s = tl.load(sx_ptr + kb64 * sx_stride_k + tok64, mask=valid, other=0.0)
    tl.store(
        a_out_ptr + m_offs[:, None].to(tl.int64) * a_stride_m + k_offs[None, :],
        q,
        mask=m_mask[:, None],
    )
    tl.store(
        sa_out_ptr + kb64 * sa_stride_k + m_offs.to(tl.int64),
        s,
        mask=m_mask,
    )


@triton.jit
def _contig_act_quant_linear_1x128_kernel(
    h_ptr, slot_score_ptr, m_ind_ptr, a2_out_ptr, sa2_out_ptr,
    M_alloc, h_stride_m, a2_stride_m, sa2_stride_k,
    CLAMP: tl.constexpr, INV_CLAMP: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """Linear coalesced clamped-ReLU^2 * score + 1x128 FP8 quant over contiguous DeepGEMM rows."""
    m0 = tl.program_id(0) * BLOCK_M
    kb = tl.program_id(1)
    # 128-row DeepGEMM blocks share uniform m_ind; BLOCK_M divides 128 so one check skips empty tail.
    if tl.load(m_ind_ptr + m0) < 0:
        return
    m_offs = m0 + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_alloc
    k_offs = kb * 128 + tl.arange(0, 128)
    sc = tl.load(slot_score_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
    v = tl.load(
        h_ptr + m_offs[:, None].to(tl.int64) * h_stride_m + k_offs[None, :],
        mask=m_mask[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    pos_v = tl.maximum(v, 0.0)
    lim = (CLAMP * _tanh_approx_sm90(pos_v * INV_CLAMP)).to(tl.bfloat16).to(tl.float32)
    sq = (lim * lim).to(tl.bfloat16).to(tl.float32) * sc[:, None]
    amax = tl.maximum(tl.max(tl.abs(sq), axis=1), 1e-12)
    scale = amax * (1.0 / 448.0)
    q = (sq * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv)
    tl.store(
        a2_out_ptr + m_offs[:, None].to(tl.int64) * a2_stride_m + k_offs[None, :],
        q,
        mask=m_mask[:, None],
        cache_modifier=".cs",
    )
    tl.store(
        sa2_out_ptr + kb.to(tl.int64) * sa2_stride_k + m_offs.to(tl.int64),
        scale,
        mask=m_mask,
    )


@triton.jit
def _contig_fill_mind_zs_kernel(
    counts_ptr,
    offsets_ptr,
    total_pad_ptr,
    m_ind_ptr,
    slot_tok_ptr,
    slot_score_ptr,
    M_cap,
    E_loc,
    CHUNKS: tl.constexpr,
    TAIL_BLK: tl.constexpr,
):
    """Fused valid expert-index fill + tail [-1] fill for zero-sync contiguous MoE."""
    pid = tl.program_id(0)
    if pid < E_loc * CHUNKS:
        e = pid // CHUNKS
        c = pid % CHUNKS
        cnt = tl.load(counts_ptr + e)
        if cnt == 0:
            return
        off = tl.load(offsets_ptr + e)
        pad = ((cnt + 127) // 128) * 128
        per = (pad + CHUNKS - 1) // CHUNKS
        per = ((per + 31) // 32) * 32
        s = c * per
        if s >= pad:
            return
        end = tl.minimum(s + per, pad)
        for i in range(s, end, 128):
            offs = i + tl.arange(0, 128)
            m = offs < end
            is_valid = offs < cnt
            tl.store(m_ind_ptr + off + offs, e, mask=m)
            if tl.min(is_valid.to(tl.int32), axis=0) == 0:
                pad_m = m & (~is_valid)
                tl.store(slot_tok_ptr + off + offs, -1, mask=pad_m)
                tl.store(slot_score_ptr + off + offs, 0.0, mask=pad_m)
    else:
        tp = tl.load(total_pad_ptr)
        tail_idx = pid - E_loc * CHUNKS
        n_tail = tl.num_programs(0) - E_loc * CHUNKS
        base = tp + tail_idx * TAIL_BLK
        stride = n_tail * TAIL_BLK
        while base < M_cap:
            offs = base + tl.arange(0, TAIL_BLK)
            m = offs < M_cap
            tl.store(m_ind_ptr + offs, -1, mask=m)
            base += stride


@triton.jit
def _contig_scatter_fp8_v2_zs_kernel(
    xq_ptr,
    sx_ptr,
    slot_tok_ptr,
    m_ind_ptr,
    total_pad_ptr,
    a_out_ptr,
    sa_out_ptr,
    M_cap,
    xq_stride_t,
    sx_stride_k,
    a_stride_m,
    sa_stride_k,
    BLOCK_M: tl.constexpr,
    K_UNROLL: tl.constexpr,
    TOTAL_KB: tl.constexpr,
):
    """Zero-sync FP8 scatter with GPU early-exit once m0 >= total_pad."""
    m0 = tl.program_id(0) * BLOCK_M
    tp = tl.load(total_pad_ptr)
    if m0 >= tp:
        return
    kb0 = tl.program_id(1) * K_UNROLL
    m_offs = m0 + tl.arange(0, BLOCK_M)
    m_mask = m_offs < tp
    tok = tl.load(slot_tok_ptr + m_offs, mask=m_mask, other=-1)
    valid = m_mask & (tok >= 0)
    tok64 = tl.where(valid, tok, 0).to(tl.int64)
    m64 = m_offs.to(tl.int64)
    k_rel = tl.arange(0, 128)
    for u in tl.static_range(K_UNROLL):
        kb = kb0 + u
        if kb < TOTAL_KB:
            kb64 = tl.full((), kb, tl.int64)
            x = tl.load(
                xq_ptr + tok64[:, None] * xq_stride_t + (kb * 128 + k_rel)[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            s = tl.load(sx_ptr + kb64 * sx_stride_k + tok64, mask=valid, other=0.0)
            tl.store(
                a_out_ptr + m64[:, None] * a_stride_m + (kb * 128 + k_rel)[None, :],
                x,
                mask=m_mask[:, None],
                cache_modifier=".cs",
            )
            tl.store(sa_out_ptr + kb64 * sa_stride_k + m64, s, mask=m_mask)


@triton.jit
def _contig_act_quant_linear_1x128_zs_kernel(
    h_ptr,
    slot_score_ptr,
    m_ind_ptr,
    total_pad_ptr,
    a2_out_ptr,
    sa2_out_ptr,
    M_cap,
    h_stride_m,
    a2_stride_m,
    sa2_stride_k,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Zero-sync linear clamped-ReLU^2 * score + 1x128 FP8 quant with GPU early-exit on total_pad."""
    m0 = tl.program_id(0) * BLOCK_M
    tp = tl.load(total_pad_ptr)
    if m0 >= tp:
        return
    kb = tl.program_id(1)
    m_offs = m0 + tl.arange(0, BLOCK_M)
    m_mask = m_offs < tp
    mi = tl.load(m_ind_ptr + m_offs, mask=m_mask, other=-1)
    valid = m_mask & (mi >= 0)
    k_offs = kb * 128 + tl.arange(0, 128)
    sc = tl.load(slot_score_ptr + m_offs, mask=valid, other=0.0)
    v = tl.load(
        h_ptr + m_offs[:, None].to(tl.int64) * h_stride_m + k_offs[None, :],
        mask=valid[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    pos_v = tl.maximum(v, 0.0)
    lim = (CLAMP * _tanh_approx_sm90(pos_v * INV_CLAMP)).to(tl.bfloat16).to(tl.float32)
    sq = (lim * lim).to(tl.bfloat16).to(tl.float32) * sc[:, None]
    sq = tl.where(valid[:, None], sq, 0.0)
    amax = tl.maximum(tl.max(tl.abs(sq), axis=1), 1e-12)
    scale = amax * (1.0 / 448.0)
    q = (sq * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv)
    tl.store(
        a2_out_ptr + m_offs[:, None].to(tl.int64) * a2_stride_m + k_offs[None, :],
        q,
        mask=m_mask[:, None],
        cache_modifier=".cs",
    )
    tl.store(
        sa2_out_ptr + kb.to(tl.int64) * sa2_stride_k + m_offs.to(tl.int64),
        scale,
        mask=m_mask,
    )


@triton.jit
def _contig_gather_sum_kernel(
    y_ptr, pair_dst_ptr, out_ptr, T, N, y_stride_m, out_stride_t,
    TOPK: tl.constexpr, BLOCK_N: tl.constexpr, OUT_BF16: tl.constexpr = False,
):
    """Zero-atomic, zero-memset token-centric gather + sum across TOPK routed experts."""
    tok = tl.program_id(0)
    if tok >= T:
        return
    n_offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offs < N
    base_p = tok.to(tl.int64) * TOPK
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        dst = tl.load(pair_dst_ptr + base_p + k)
        if dst >= 0:
            val = tl.load(
                y_ptr + dst.to(tl.int64) * y_stride_m + n_offs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc += val
    out_v = acc.to(tl.bfloat16) if OUT_BF16 else acc
    tl.store(out_ptr + tok.to(tl.int64) * out_stride_t + n_offs, out_v, mask=mask)


def _supports_contig_neg1(dev: torch.device) -> bool:
    """Probe once per device whether DeepGEMM contiguous grouped GEMM skips m_indices == -1."""
    if not _USE_CONTIG_ZERO_SYNC:
        return False
    idx = dev.index or 0
    cached = _CONTIG_NEG1_SUPPORT.get(idx)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        from tensorrt_llm import deep_gemm

        a = torch.ones((256, 128), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
        sa = torch.ones((1, 256), dtype=torch.float32, device=dev).t()
        b = torch.ones((2, 128, 128), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
        sb = torch.ones((2, 1, 1), dtype=torch.float32, device=dev)
        out = torch.zeros((256, 128), dtype=torch.bfloat16, device=dev)
        m_ind = torch.full((256,), -1, dtype=torch.int32, device=dev)
        m_ind[:128] = 0
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (a, sa), (b, sb), out, m_ind, disable_ue8m0_cast=True
        )
        torch.cuda.synchronize(dev)
        ok = bool(torch.allclose(out[:128].float(), torch.full((128, 128), 128.0, device=dev))) and bool(
            (out[128:] == 0).all().item()
        )
    except Exception:
        ok = False
    _CONTIG_NEG1_SUPPORT[idx] = ok
    return ok


def precount_contig_sm90(
    expert_ids: torch.Tensor, E_loc: int, ep_rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch async GPU count + 128-aligned prefix sum for contiguous MoE (zero host sync)."""
    if not expert_ids.is_contiguous():
        expert_ids = expert_ids.contiguous()
    n_pairs = expert_ids.numel()
    ep_start = ep_rank * E_loc
    dev = expert_ids.device
    e_pad = triton.next_power_of_2(max(E_loc, 16))
    offsets = torch.empty((E_loc,), dtype=torch.int32, device=dev)
    total_pad = torch.empty((1,), dtype=torch.int32, device=dev)
    pair_dst = torch.empty((n_pairs,), dtype=torch.int32, device=dev)
    if E_loc <= 128 and n_pairs >= 8192:
        blk = 2048 if n_pairs >= 65536 else 1024
        n_ctas = triton.cdiv(n_pairs, blk)
        cta_hist = torch.empty((n_ctas, E_loc), dtype=torch.int32, device=dev)
        cta_base = torch.empty((n_ctas, E_loc), dtype=torch.int32, device=dev)
        counts = torch.empty((E_loc,), dtype=torch.int32, device=dev)
        _contig_cta_hist_kernel[(n_ctas,)](
            expert_ids, cta_hist, n_pairs, ep_start, E_loc, BLOCK=blk, E_PAD=e_pad, num_warps=8
        )
        _contig_cta_prefix_kernel[(1,)](
            cta_hist, counts, offsets, total_pad, cta_base, n_ctas, E_loc, E_PAD=e_pad, num_warps=4
        )
        return cta_hist, counts, cta_base, offsets, total_pad, pair_dst
    cc = torch.zeros((2, E_loc), dtype=torch.int32, device=dev)
    counts = cc[0]
    cursor = cc[1]
    _contig_count_kernel[(triton.cdiv(n_pairs, 256),)](
        expert_ids, counts, n_pairs, ep_start, E_loc, BLOCK=256, num_warps=4
    )
    _contig_prefix_128_kernel[(1,)](
        counts, offsets, total_pad, E_loc, E_PAD=e_pad, num_warps=4
    )
    return cc, counts, cursor, offsets, total_pad, pair_dst


def _deepgemm_moe_contiguous_chunk(
    x: torch.Tensor | None,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_w_128: torch.Tensor,
    up_s_128: torch.Tensor,
    dn_w_128: torch.Tensor,
    dn_s_128: torch.Tensor,
    ep_rank: int,
    clamp: float,
    *,
    x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
    precount: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    from tensorrt_llm import deep_gemm

    ref = x_fp8[0] if x_fp8 is not None else x
    assert ref is not None
    T, latent = ref.shape
    topk = expert_ids.shape[1]
    n_pairs = T * topk
    E_loc, inter, _ = up_w_128.shape
    ep_start = ep_rank * E_loc
    dev = ref.device

    if precount is not None:
        cc, counts, cursor, offsets, total_pad, pair_dst = precount
    else:
        cc, counts, cursor, offsets, total_pad, pair_dst = precount_contig_sm90(
            expert_ids, E_loc, ep_rank
        )

    # Zero-sync path when DeepGEMM skips m_ind == -1: eliminates all 70+ total_pad.item() stalls/step
    # and is 100% CUDA-graph-safe with zero overflow risk for any routing skew (even 100% to 1 expert).
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph

    e_tot = 512 if (512 % E_loc == 0 and E_loc <= 512) else E_loc
    ep_size = max(1, e_tot // E_loc)
    m_cap = ((n_pairs + min(n_pairs, E_loc) * 127 + 127) // 128) * 128
    in_graph = torch.cuda.is_current_stream_capturing() or (
        is_in_breakable_cuda_graph() and not _IN_BCG_EAGER_MOE.get()
    )
    tail_zs = _TAIL_ZERO_SYNC_MOE.get()
    zero_sync = _supports_contig_neg1(dev) and (
        (in_graph and m_cap <= 220_000)
        or (ep_size <= 2 and T <= 1024 and m_cap <= 220_000)
        or (E_loc <= 64 and T <= 2560 and m_cap <= 40_960)
        or (tail_zs and E_loc <= 64 and m_cap <= 40_960)
    )
    use_fused_zs = zero_sync and cursor.ndim == 2
    if zero_sync:
        M_alloc = m_cap
        m_ind = (
            torch.empty((M_alloc,), dtype=torch.int32, device=dev)
            if use_fused_zs
            else torch.full((M_alloc,), -1, dtype=torch.int32, device=dev)
        )
    else:
        M_alloc = int(total_pad.item())
        if M_alloc == 0:
            exp_dt = torch.bfloat16 if out_dtype == torch.bfloat16 else torch.float32
            if out is not None and out.dtype == exp_dt and out.shape == (T, latent) and out.is_contiguous():
                out.zero_()
                return out
            return torch.zeros((T, latent), dtype=exp_dt, device=dev)
        if M_alloc > _CONTIG_MAX_ALLOC_ROWS and T > 512:
            n_sub = max(2, (M_alloc + _CONTIG_MAX_ALLOC_ROWS - 1) // _CONTIG_MAX_ALLOC_ROWS)
            sub_t = ((max(512, (T + n_sub - 1) // n_sub) + 3) // 4) * 4
            del cc, counts, cursor, offsets, total_pad, pair_dst
            out_bf16 = out_dtype == torch.bfloat16
            out = torch.empty(
                (T, latent), dtype=torch.bfloat16 if out_bf16 else torch.float32, device=dev
            )
            for t0 in range(0, T, sub_t):
                t1 = min(T, t0 + sub_t)
                x_sub = x[t0:t1] if x is not None else None
                xf_sub = (x_fp8[0][t0:t1], x_fp8[1][:, t0:t1]) if x_fp8 is not None else None
                out[t0:t1] = _deepgemm_moe_contiguous_chunk(
                    x_sub,
                    expert_ids[t0:t1],
                    scores[t0:t1],
                    up_w_128,
                    up_s_128,
                    dn_w_128,
                    dn_s_128,
                    ep_rank,
                    clamp,
                    x_fp8=xf_sub,
                    out_dtype=out_dtype,
                )
            return out
        m_ind = torch.empty((M_alloc,), dtype=torch.int32, device=dev)
    # Reuse the persistent shared masked arena during eager MIXED_CTX whenever M_alloc fits,
    # avoiding dynamic peak bloat during memory profiling and caching-allocator churn.
    arena = None if in_graph else _DG_MASKED_SCRATCH.get((dev, E_loc, latent, inter))
    use_arena = arena is not None and M_alloc <= arena["cap_m"] * E_loc
    if use_arena:
        slot_tok = arena["slot_tok"][:M_alloc]
        slot_score = arena["slot_score"][:M_alloc]
    else:
        slot_tok = torch.empty((M_alloc,), dtype=torch.int32, device=dev)
        slot_score = torch.empty((M_alloc,), dtype=torch.float32, device=dev)
    if cursor.ndim == 2:
        blk_s = 2048 if n_pairs >= 65536 else 1024
        _contig_scatter_slots_noatomic_kernel[(cursor.shape[0],)](
            expert_ids, scores, offsets, cursor, pair_dst, slot_tok, slot_score,
            n_pairs, ep_start, E_loc, TOPK=topk, BLOCK=blk_s, num_warps=8,
        )
        if use_fused_zs:
            chunks_m = 4
            _contig_fill_mind_zs_kernel[(E_loc * chunks_m + 64,)](
                counts,
                offsets,
                total_pad,
                m_ind,
                slot_tok,
                slot_score,
                M_alloc,
                E_loc,
                CHUNKS=chunks_m,
                TAIL_BLK=256,
                num_warps=4,
            )
        else:
            chunks_m = 16 if M_alloc >= 8192 else 4
            _contig_fill_mind_par_kernel[(E_loc, chunks_m)](
                counts, offsets, m_ind, slot_tok, slot_score, E_loc, CHUNKS=chunks_m, num_warps=4
            )
    else:
        _contig_scatter_slots_kernel[(triton.cdiv(n_pairs, 256),)](
            expert_ids, scores, offsets, cursor, pair_dst, slot_tok, slot_score,
            n_pairs, ep_start, E_loc, TOPK=topk, BLOCK=256, num_warps=4,
        )
        _contig_fill_mind_kernel[(E_loc,)](
            counts, offsets, m_ind, slot_tok, slot_score, E_loc, num_warps=4
        )

    # 1. Use pre-quantized (xq, sx) if provided, else quantize x once (T rows instead of 10*T rows)
    if x_fp8 is not None:
        xq, sx = x_fp8
    else:
        assert x is not None
        xq = torch.empty((T, latent), dtype=torch.float8_e4m3fn, device=dev)
        sx = torch.empty((latent // 128, T), dtype=torch.float32, device=dev)
        bt = 8 if T >= 64 else 4
        _quant_x_1x128_kernel[(triton.cdiv(T, bt), latent // 128)](
            x, xq, sx, T, x.stride(0), xq.stride(0), sx.stride(0), BLOCK_T=bt, num_warps=4
        )

    if use_arena:
        mp = arena["main_pool"]
        ap = arena["aux_pool"]
        h1_off = arena["h1_off"]
        a1 = mp[: M_alloc * latent].view(torch.float8_e4m3fn).view(M_alloc, latent)
        sa1_cm = arena["sa1_flat"][: (latent // 128) * M_alloc].view(latent // 128, M_alloc)
    else:
        a1 = torch.empty((M_alloc, latent), dtype=torch.float8_e4m3fn, device=dev)
        sa1_cm = torch.empty((latent // 128, M_alloc), dtype=torch.float32, device=dev)
    total_kb = latent // 128
    if zero_sync and total_kb >= 2 and (total_kb % 2 == 0):
        _contig_scatter_fp8_v2_zs_kernel[(triton.cdiv(M_alloc, 64), total_kb // 2)](
            xq, sx, slot_tok, m_ind, total_pad, a1, sa1_cm, M_alloc,
            xq.stride(0), sx.stride(0), a1.stride(0), sa1_cm.stride(0),
            BLOCK_M=64, K_UNROLL=2, TOTAL_KB=total_kb, num_warps=8,
        )
    elif M_alloc >= 4096 and total_kb >= 2 and (total_kb % 2 == 0):
        _contig_scatter_fp8_v2_kernel[(triton.cdiv(M_alloc, 64), total_kb // 2)](
            xq, sx, slot_tok, m_ind, a1, sa1_cm, M_alloc,
            xq.stride(0), sx.stride(0), a1.stride(0), sa1_cm.stride(0),
            BLOCK_M=64, K_UNROLL=2, TOTAL_KB=total_kb, num_warps=8,
        )
    else:
        bm_scat = 32
        _contig_scatter_fp8_linear_kernel[(triton.cdiv(M_alloc, bm_scat), total_kb)](
            xq, sx, slot_tok, m_ind, a1, sa1_cm, M_alloc,
            xq.stride(0), sx.stride(0), a1.stride(0), sa1_cm.stride(0),
            BLOCK_M=bm_scat, num_warps=4,
        )
    del slot_tok
    if x_fp8 is None:
        del xq, sx
    if use_arena:
        h1 = mp[h1_off : h1_off + M_alloc * inter * 2].view(torch.bfloat16).view(M_alloc, inter)
    else:
        h1 = torch.empty((M_alloc, inter), dtype=torch.bfloat16, device=dev)
    _dg_grouped_contig(deep_gemm, (a1, sa1_cm.t()), (up_w_128, up_s_128), h1, m_ind, M_alloc)
    del a1, sa1_cm

    # 2. Linear coalesced clamped-ReLU^2 * score + 1x128 quant (skips m_ind < 0 blocks & negative tanh)
    if use_arena:
        a2 = ap[: M_alloc * inter].view(torch.float8_e4m3fn).view(M_alloc, inter)
        sa2_cm = arena["sa2_flat"][: (inter // 128) * M_alloc].view(inter // 128, M_alloc)
    else:
        a2 = torch.empty((M_alloc, inter), dtype=torch.float8_e4m3fn, device=dev)
        sa2_cm = torch.empty((inter // 128, M_alloc), dtype=torch.float32, device=dev)
    bm = 32
    if zero_sync:
        _contig_act_quant_linear_1x128_zs_kernel[(triton.cdiv(M_alloc, bm), inter // 128)](
            h1, slot_score, m_ind, total_pad, a2, sa2_cm, M_alloc,
            h1.stride(0), a2.stride(0), sa2_cm.stride(0),
            CLAMP=float(clamp), INV_CLAMP=float(1.0 / clamp), BLOCK_M=bm, num_warps=4,
        )
    else:
        _contig_act_quant_linear_1x128_kernel[(triton.cdiv(M_alloc, bm), inter // 128)](
            h1, slot_score, m_ind, a2, sa2_cm, M_alloc,
            h1.stride(0), a2.stride(0), sa2_cm.stride(0),
            CLAMP=float(clamp), INV_CLAMP=float(1.0 / clamp), BLOCK_M=bm, num_warps=4,
        )
    del h1, slot_score
    if use_arena:
        y2 = mp[: M_alloc * latent * 2].view(torch.bfloat16).view(M_alloc, latent)
    else:
        y2 = torch.empty((M_alloc, latent), dtype=torch.bfloat16, device=dev)
    _dg_grouped_contig(deep_gemm, (a2, sa2_cm.t()), (dn_w_128, dn_s_128), y2, m_ind, M_alloc)
    del a2, sa2_cm, m_ind

    # 3. Zero-atomic, zero-memset token-centric gather + sum (direct BF16 avoids extra cast + HBM round-trip)
    out_bf16 = out_dtype == torch.bfloat16
    exp_dt = torch.bfloat16 if out_bf16 else torch.float32
    out_buf = (
        out
        if (out is not None and out.dtype == exp_dt and out.shape == (T, latent) and out.is_contiguous())
        else torch.empty((T, latent), dtype=exp_dt, device=dev)
    )
    bn_g = 512 if (latent % 512 == 0) else 256
    nw_g = 2
    _contig_gather_sum_kernel[(T, triton.cdiv(latent, bn_g))](
        y2, pair_dst, out_buf, T, latent, y2.stride(0), out_buf.stride(0),
        TOPK=topk, BLOCK_N=bn_g, OUT_BF16=out_bf16, num_warps=nw_g,
    )
    return out_buf


def deepgemm_moe_contiguous_sm90(
    x: torch.Tensor | None,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_w_128: torch.Tensor,
    up_s_128: torch.Tensor,
    dn_w_128: torch.Tensor,
    dn_s_128: torch.Tensor,
    ep_rank: int,
    clamp: float,
    *,
    x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
    precount: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Zero-argsort contiguous DeepGEMM MoE for prefill; sub-chunks large T to bound peak HBM."""
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph

    ref = x_fp8[0] if x_fp8 is not None else x
    assert ref is not None
    T, latent = ref.shape
    E_loc = up_w_128.shape[0]
    e_tot = 512 if (512 % E_loc == 0 and E_loc <= 512) else E_loc
    ep_size = max(1, e_tot // E_loc)
    in_graph = torch.cuda.is_current_stream_capturing() or (
        is_in_breakable_cuda_graph() and not _IN_BCG_EAGER_MOE.get()
    )
    # Inside CUDA/breakable graphs, M_alloc uses worst-case m_cap in the private graph pool, so cap
    # chunk=4096 for ep_size>=4 to avoid OOM on tight KV budgets (1M TB4.1).
    # In eager mode, M_alloc uses exact total_pad (~300 MB for T=32768 on EP8), so full-batch
    # chunk=32768 (EP8) / 16384 (EP4) avoids 8x redundant weight reads (3.46x faster on H200 SXM).
    if in_graph:
        chunk = 4096 if ep_size >= 4 else 16384
    elif ep_size >= 8:
        chunk = 65536
    else:
        chunk = 16384
    if T <= chunk:
        return _deepgemm_moe_contiguous_chunk(
            x,
            expert_ids,
            scores,
            up_w_128,
            up_s_128,
            dn_w_128,
            dn_s_128,
            ep_rank,
            clamp,
            x_fp8=x_fp8,
            out_dtype=out_dtype,
            out=out,
            precount=precount,
        )
    out_buf = (
        out
        if (out is not None and out.dtype == out_dtype and out.shape == (T, latent) and out.is_contiguous())
        else torch.empty((T, latent), dtype=out_dtype, device=ref.device)
    )
    for t0 in range(0, T, chunk):
        t1 = min(t0 + chunk, T)
        chunk_fp8 = (x_fp8[0][t0:t1], x_fp8[1][:, t0:t1]) if x_fp8 is not None else None
        _deepgemm_moe_contiguous_chunk(
            None if x is None else x[t0:t1],
            expert_ids[t0:t1],
            scores[t0:t1],
            up_w_128,
            up_s_128,
            dn_w_128,
            dn_s_128,
            ep_rank,
            clamp,
            x_fp8=chunk_fp8,
            out_dtype=out_dtype,
            out=out_buf[t0:t1],
        )
    return out_buf


# ---------------------------------------------------------------------------
# 3. Single-collective FP8-wire packed NCCL AllGather for DEP4/DEP8 prefill/BCG
# ---------------------------------------------------------------------------
@triton.jit
def _pack_routed_ag_fp8_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    packed_fp8_ptr,
    packed_f32_ptr,
    packed_i32_ptr,
    packed_w_ptr,
    T,
    x_stride_t,
    ids_stride_t,
    w_stride_t,
    row_bytes: tl.constexpr,
    off_sx_f32: tl.constexpr,
    off_ids_i32: tl.constexpr,
    off_w_elem: tl.constexpr,
    w_stride_row: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Quantize local latent rows to 1x128 FP8 and pack (xq, sx, ids, weights) into 16B-aligned rows."""
    t0 = tl.program_id(0) * BLOCK_T
    kb = tl.program_id(1)
    t_offs = t0 + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    t64 = t_offs.to(tl.int64)
    k_offs = kb * 128 + tl.arange(0, 128)
    x = tl.load(
        x_ptr + t64[:, None] * x_stride_t + k_offs[None, :],
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
    sc = amax * (1.0 / 448.0)
    q = (x * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv)
    tl.store(
        packed_fp8_ptr + t64[:, None] * row_bytes + k_offs[None, :],
        q,
        mask=t_mask[:, None],
    )
    tl.store(
        packed_f32_ptr + t64 * (row_bytes // 4) + (off_sx_f32 + kb),
        sc,
        mask=t_mask,
    )
    if kb == 0:
        tk = tl.arange(0, TOPK_PAD)
        tk_m = t_mask[:, None] & (tk[None, :] < TOPK)
        ids = tl.load(ids_ptr + t64[:, None] * ids_stride_t + tk[None, :], mask=tk_m, other=0)
        tl.store(
            packed_i32_ptr + t64[:, None] * (row_bytes // 4) + (off_ids_i32 + tk[None, :]),
            ids,
            mask=tk_m,
        )
        wv = tl.load(w_ptr + t64[:, None] * w_stride_t + tk[None, :], mask=tk_m, other=0)
        tl.store(
            packed_w_ptr + t64[:, None] * w_stride_row + (off_w_elem + tk[None, :]),
            wv,
            mask=tk_m,
        )


@triton.jit
def _unpack_routed_ag_meta_kernel(
    packed_f32_ptr,
    packed_i32_ptr,
    packed_w_ptr,
    sx_cm_ptr,
    ids_out_ptr,
    w_out_ptr,
    T,
    row_bytes: tl.constexpr,
    off_sx_f32: tl.constexpr,
    off_ids_i32: tl.constexpr,
    off_w_elem: tl.constexpr,
    w_stride_row: tl.constexpr,
    N_KB: tl.constexpr,
    N_KB_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Unpack column-major sx, ids, and weights from gathered 16B-aligned rows (xq stays zero-copy)."""
    t0 = tl.program_id(0) * BLOCK_T
    t_offs = t0 + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    t64 = t_offs.to(tl.int64)

    kb = tl.arange(0, N_KB_PAD)
    kb_m = t_mask[:, None] & (kb[None, :] < N_KB)
    sc = tl.load(
        packed_f32_ptr + t64[:, None] * (row_bytes // 4) + (off_sx_f32 + kb[None, :]),
        mask=kb_m,
        other=0.0,
    )
    tl.store(sx_cm_ptr + kb[None, :].to(tl.int64) * T + t64[:, None], sc, mask=kb_m)

    tk = tl.arange(0, TOPK_PAD)
    tk_m = t_mask[:, None] & (tk[None, :] < TOPK)
    ids = tl.load(
        packed_i32_ptr + t64[:, None] * (row_bytes // 4) + (off_ids_i32 + tk[None, :]),
        mask=tk_m,
        other=0,
    )
    tl.store(ids_out_ptr + t64[:, None] * TOPK + tk[None, :], ids, mask=tk_m)

    wv = tl.load(
        packed_w_ptr + t64[:, None] * w_stride_row + (off_w_elem + tk[None, :]),
        mask=tk_m,
        other=0,
    )
    tl.store(w_out_ptr + t64[:, None] * TOPK + tk[None, :], wv, mask=tk_m)


def _routed_ag_layout(K: int, topk: int, w_dtype: torch.dtype) -> tuple[int, int, int, int, int]:
    w_eb = 2 if w_dtype == torch.bfloat16 else 4
    n_kb = K // 128
    off_sx = K
    off_ids = off_sx + n_kb * 4
    off_w = off_ids + topk * 4
    row_bytes = ((off_w + topk * w_eb + 15) // 16) * 16
    return row_bytes, off_sx // 4, off_ids // 4, off_w // w_eb, row_bytes // w_eb


def pack_routed_ag_fp8_sm90(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Quantize local latent [T, K] to 1x128 FP8 and pack with (ids, weights) into [T, row_bytes] uint8."""
    T, K = latent.shape
    topk = ids.shape[1]
    row_bytes, off_sx_f32, off_ids_i32, off_w_elem, w_stride_row = _routed_ag_layout(
        K, topk, weights.dtype
    )
    packed = torch.empty((T, row_bytes), dtype=torch.uint8, device=latent.device)
    if T == 0:
        return packed
    bt = 8 if T >= 64 else 4
    _pack_routed_ag_fp8_kernel[(triton.cdiv(T, bt), K // 128)](
        latent,
        ids,
        weights,
        packed.view(torch.float8_e4m3fn),
        packed.view(torch.float32),
        packed.view(torch.int32),
        packed.view(weights.dtype),
        T,
        latent.stride(0),
        ids.stride(0),
        weights.stride(0),
        row_bytes=row_bytes,
        off_sx_f32=off_sx_f32,
        off_ids_i32=off_ids_i32,
        off_w_elem=off_w_elem,
        w_stride_row=w_stride_row,
        TOPK=topk,
        TOPK_PAD=triton.next_power_of_2(max(topk, 1)),
        BLOCK_T=bt,
        num_warps=4,
    )
    return packed


def unpack_routed_ag_fp8_sm90(
    packed_ag: torch.Tensor,
    K: int,
    topk: int,
    w_dtype: torch.dtype,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Zero-copy xq view + coalesced meta unpack from gathered [T_ag, row_bytes] uint8 buffer."""
    if not packed_ag.is_contiguous():
        packed_ag = packed_ag.contiguous()
    T_ag = packed_ag.shape[0]
    dev = packed_ag.device
    n_kb = K // 128
    row_bytes, off_sx_f32, off_ids_i32, off_w_elem, w_stride_row = _routed_ag_layout(
        K, topk, w_dtype
    )
    xq_ag = packed_ag[:, :K].view(torch.float8_e4m3fn)
    sx_cm = torch.empty((n_kb, T_ag), dtype=torch.float32, device=dev)
    ids_ag = torch.empty((T_ag, topk), dtype=torch.int32, device=dev)
    w_ag = torch.empty((T_ag, topk), dtype=w_dtype, device=dev)
    if T_ag == 0:
        return (xq_ag, sx_cm), ids_ag, w_ag
    bt = 32 if T_ag >= 128 else 8
    _unpack_routed_ag_meta_kernel[(triton.cdiv(T_ag, bt),)](
        packed_ag.view(torch.float32),
        packed_ag.view(torch.int32),
        packed_ag.view(w_dtype),
        sx_cm,
        ids_ag,
        w_ag,
        T_ag,
        row_bytes=row_bytes,
        off_sx_f32=off_sx_f32,
        off_ids_i32=off_ids_i32,
        off_w_elem=off_w_elem,
        w_stride_row=w_stride_row,
        N_KB=n_kb,
        N_KB_PAD=triton.next_power_of_2(max(n_kb, 1)),
        TOPK=topk,
        TOPK_PAD=triton.next_power_of_2(max(topk, 1)),
        BLOCK_T=bt,
        num_warps=4,
    )
    return (xq_ag, sx_cm), ids_ag, w_ag
