# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) active-expert BF16 grouped MoE kernel with fused clamped-ReLU^2 scaling.

Eliminates sort, searchsorted, F.pad, index_copy_, and separate activation launches for
BF16 routed experts (e.g. MTP draft layers) on decode and moderate-batch regimes (T <= 1024
on E_loc <= 64, T <= 512 on E_loc <= 128). Uses a 3D M-parallel active-expert Triton WGMMA
kernel for small batches / large E_loc and DeepGEMM masked BF16 grouped GEMM for larger
batches on E_loc <= 64 so both uniform and heavily Zipf-skewed routing avoid single-CTA
straggler cliffs, with bit-exact BF16 parity against ``moe.grouped_experts`` and optional
direct BF16 output for zero-copy DEP Lamport/NCCL ReduceScatter.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from ...moe import grouped_experts
from .mxfp8_deepgemm_moe_sm90 import (
    _IN_BCG_EAGER_MOE,
    _contig_fill_mind_kernel,
    _contig_fill_mind_par_kernel,
    _contig_gather_sum_kernel,
    _contig_scatter_slots_kernel,
    _contig_scatter_slots_noatomic_kernel,
    _get_bf16_shared_masked_scratch,
    _masked_assign_slots_v2_kernel,
    _masked_gather_sum_reset_kernel,
    _tanh_approx_sm90,
    precount_contig_sm90,
)

_USE_SM90_BF16_MOE = os.environ.get("NEMOTRON_SHORTCUT_SM90_BF16_MOE", "1") != "0"
_USE_SM90_BF16_MOE_CONTIG = os.environ.get("NEMOTRON_SHORTCUT_SM90_BF16_MOE_CONTIG", "1") != "0"
_BF16_MASKED_SCRATCH: dict[tuple[torch.device, int, int, int], dict[str, torch.Tensor | int]] = {}
_HAS_DG_BF16_MASKED: bool | None = None
_HAS_DG_BF16_CONTIG: bool | None = None


def _has_dg_bf16_masked() -> bool:
    global _HAS_DG_BF16_MASKED
    if _HAS_DG_BF16_MASKED is None:
        try:
            from tensorrt_llm import deep_gemm

            _HAS_DG_BF16_MASKED = hasattr(deep_gemm, "m_grouped_bf16_gemm_nt_masked")
        except Exception:
            _HAS_DG_BF16_MASKED = False
    return _HAS_DG_BF16_MASKED


def _has_dg_bf16_contig() -> bool:
    global _HAS_DG_BF16_CONTIG
    if _HAS_DG_BF16_CONTIG is None:
        try:
            from tensorrt_llm import deep_gemm

            _HAS_DG_BF16_CONTIG = hasattr(deep_gemm, "m_grouped_bf16_gemm_nt_contiguous")
        except Exception:
            _HAS_DG_BF16_CONTIG = False
    return _HAS_DG_BF16_CONTIG


@triton.jit
def _bf16_moe_fc1_act_3d_wgmma_kernel(
    x_ptr,
    w_ptr,
    masked_m_ptr,
    slot_tok_ptr,
    slot_score_ptr,
    a2_ptr,
    max_m,
    N,
    K,
    x_st,
    w_se,
    w_sn,
    a2_se,
    a2_sm,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """M-parallel active-expert BF16 FC1 WGMMA fused with clamped-ReLU^2 * routing score."""
    e = tl.program_id(0)
    cnt = tl.load(masked_m_ptr + e)
    m0 = tl.program_id(2) * BM
    if m0 >= cnt:
        return
    pid_n = tl.program_id(1)
    n_offs = pid_n * BN + tl.arange(0, BN)
    n_mask = n_offs < N
    m_offs = m0 + tl.arange(0, BM)
    m_mask = m_offs < cnt
    w_e = w_ptr + e.to(tl.int64) * w_se
    st_e = slot_tok_ptr + e.to(tl.int64) * max_m
    ss_e = slot_score_ptr + e.to(tl.int64) * max_m
    a2_e = a2_ptr + e.to(tl.int64) * a2_se
    toks = tl.load(st_e + m_offs, mask=m_mask, other=0).to(tl.int64)
    k_rel = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_offs = k0 + k_rel
        a = tl.load(
            x_ptr + toks[:, None] * x_st + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w = tl.load(
            w_e + n_offs[:, None].to(tl.int64) * w_sn + k_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.float32)
    sc = tl.load(ss_e + m_offs, mask=m_mask, other=0.0).to(tl.float32)
    pos = tl.maximum(acc.to(tl.bfloat16).to(tl.float32), 0.0)
    lim = (CLAMP * _tanh_approx_sm90(pos * INV_CLAMP)).to(tl.bfloat16).to(tl.float32)
    sq = (lim * lim).to(tl.bfloat16).to(tl.float32) * sc[:, None]
    tl.store(
        a2_e + m_offs[:, None].to(tl.int64) * a2_sm + n_offs[None, :],
        sq.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
        cache_modifier=".cs",
    )


@triton.jit
def _bf16_moe_fc2_3d_wgmma_kernel(
    a2_ptr,
    w_ptr,
    masked_m_ptr,
    y2_ptr,
    N,
    K,
    a2_se,
    a2_sm,
    w_se,
    w_sn,
    y2_se,
    y2_sm,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """M-parallel active-expert BF16 FC2 WGMMA writing per-(expert, slot) BF16 outputs."""
    e = tl.program_id(0)
    cnt = tl.load(masked_m_ptr + e)
    m0 = tl.program_id(2) * BM
    if m0 >= cnt:
        return
    pid_n = tl.program_id(1)
    n_offs = pid_n * BN + tl.arange(0, BN)
    n_mask = n_offs < N
    m_offs = m0 + tl.arange(0, BM)
    m_mask = m_offs < cnt
    w_e = w_ptr + e.to(tl.int64) * w_se
    a2_e = a2_ptr + e.to(tl.int64) * a2_se
    y2_e = y2_ptr + e.to(tl.int64) * y2_se
    k_rel = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_offs = k0 + k_rel
        a = tl.load(
            a2_e + m_offs[:, None].to(tl.int64) * a2_sm + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w = tl.load(
            w_e + n_offs[:, None].to(tl.int64) * w_sn + k_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.float32)
    tl.store(
        y2_e + m_offs[:, None].to(tl.int64) * y2_sm + n_offs[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
        cache_modifier=".cs",
    )


@triton.jit
def _bf16_scatter_in_tok_kernel(
    x_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    a1_ptr,
    T,
    K,
    x_st,
    a1_se,
    a1_sm,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
):
    """Token-centric scatter from [T, K] tokens into [E_loc, max_m, K] masked BF16 input."""
    tok = tl.program_id(0)
    if tok >= T:
        return
    k_offs = tl.program_id(1) * BK + tl.arange(0, BK)
    k_mask = k_offs < K
    v = tl.load(x_ptr + tok.to(tl.int64) * x_st + k_offs, mask=k_mask, other=0.0)
    base_p = tok.to(tl.int64) * TOPK
    for j in tl.static_range(TOPK):
        e = tl.load(pair_e_ptr + base_p + j)
        if e >= 0:
            sl = tl.load(pair_slot_ptr + base_p + j).to(tl.int64)
            tl.store(
                a1_ptr + e.to(tl.int64) * a1_se + sl * a1_sm + k_offs,
                v,
                mask=k_mask,
                cache_modifier=".cs",
            )


@triton.jit
def _bf16_act_inplace_tok_kernel(
    h_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    scores_ptr,
    T,
    N,
    h_se,
    h_sm,
    sc_st,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    TOPK: tl.constexpr,
    BN: tl.constexpr,
):
    """Token-centric in-place clamped-ReLU^2 * routing score on active local [E_loc, max_m, N] BF16 rows."""
    tok = tl.program_id(0)
    if tok >= T:
        return
    n_offs = tl.program_id(1) * BN + tl.arange(0, BN)
    n_mask = n_offs < N
    base_p = tok.to(tl.int64) * TOPK
    sc_base = tok.to(tl.int64) * sc_st
    for j in tl.static_range(TOPK):
        e = tl.load(pair_e_ptr + base_p + j)
        if e >= 0:
            sl = tl.load(pair_slot_ptr + base_p + j).to(tl.int64)
            sc = tl.load(scores_ptr + sc_base + j).to(tl.float32)
            ptrs = h_ptr + e.to(tl.int64) * h_se + sl * h_sm + n_offs
            v = tl.load(
                ptrs, mask=n_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            pos = tl.maximum(v, 0.0)
            lim = (CLAMP * _tanh_approx_sm90(pos * INV_CLAMP)).to(tl.bfloat16).to(tl.float32)
            sq = (lim * lim).to(tl.bfloat16).to(tl.float32) * sc
            tl.store(ptrs, sq.to(tl.bfloat16), mask=n_mask, cache_modifier=".cs")


def _alloc_bf16_entry(
    dev: torch.device, E_loc: int, cap_m: int, K: int, N: int, cap_p: int
) -> dict[str, torch.Tensor | int]:
    # a1 (FC1 input) and y2 (FC2 output) have disjoint lifetimes and share one [E_loc, cap_m, K] pool.
    ky_flat = torch.empty((E_loc * cap_m * K,), dtype=torch.bfloat16, device=dev)
    return dict(
        cap_m=cap_m,
        cap_p=cap_p,
        masked_m=torch.zeros((E_loc,), dtype=torch.int32, device=dev),
        pair_e=torch.empty((cap_p,), dtype=torch.int32, device=dev),
        pair_slot=torch.empty((cap_p,), dtype=torch.int32, device=dev),
        slot_tok=torch.empty((E_loc * cap_m,), dtype=torch.int32, device=dev),
        slot_score=torch.empty((E_loc * cap_m,), dtype=torch.float32, device=dev),
        a2_flat=torch.empty((E_loc * cap_m * N,), dtype=torch.bfloat16, device=dev),
        ky_flat=ky_flat,
    )


def _get_bf16_masked_scratch(
    dev: torch.device, E_loc: int, max_m: int, K: int, N: int, n_pairs: int, T: int = 1
) -> dict[str, torch.Tensor]:
    if K % 128 == 0 and N % 128 == 0:
        return _get_bf16_shared_masked_scratch(dev, E_loc, max_m, K, N, n_pairs, T)
    if torch.cuda.is_current_stream_capturing():
        b = _alloc_bf16_entry(dev, E_loc, max_m, K, N, n_pairs)
    else:
        key = (dev, E_loc, K, N)
        b = _BF16_MASKED_SCRATCH.get(key)
        if b is None and max_m <= 128:
            cap_m = max(max_m, 64)
            cap_p = max(n_pairs, 64 * 10)
            b = _alloc_bf16_entry(dev, E_loc, cap_m, K, N, cap_p)
            _BF16_MASKED_SCRATCH[key] = b
        elif b is None or b["cap_m"] < max_m or b["cap_p"] < n_pairs:
            b = _alloc_bf16_entry(dev, E_loc, max_m, K, N, n_pairs)
    ky = b["ky_flat"][: E_loc * max_m * K].view(E_loc, max_m, K)
    return dict(
        masked_m=b["masked_m"],
        pair_e=b["pair_e"][:n_pairs],
        pair_slot=b["pair_slot"][:n_pairs],
        slot_tok=b["slot_tok"][: E_loc * max_m],
        slot_score=b["slot_score"][: E_loc * max_m],
        a1=ky,
        a2=b["a2_flat"][: E_loc * max_m * N].view(E_loc, max_m, N),
        y2=ky,
    )


@triton.jit
def _bf16_contig_scatter_linear_kernel(
    x_ptr,
    slot_tok_ptr,
    m_ind_ptr,
    a1_ptr,
    M_alloc,
    K,
    x_st,
    a1_sm,
    BLOCK_M: tl.constexpr,
    BK: tl.constexpr,
):
    """Gather BF16 x[slot_tok[m], k] into contiguous DeepGEMM BF16 buffer, zeroing padding rows."""
    m0 = tl.program_id(0) * BLOCK_M
    m_offs = m0 + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_alloc
    ei = tl.load(m_ind_ptr + m_offs, mask=m_mask, other=-1)
    if tl.max((m_mask & (ei >= 0)).to(tl.int32), axis=0) == 0:
        return
    toks = tl.load(slot_tok_ptr + m_offs, mask=m_mask, other=-1)
    active = m_mask & (ei >= 0) & (toks >= 0)
    toks_safe = tl.where(active, toks, 0).to(tl.int64)
    k_offs = tl.program_id(1) * BK + tl.arange(0, BK)
    k_mask = k_offs < K
    vals = tl.load(
        x_ptr + toks_safe[:, None] * x_st + k_offs[None, :],
        mask=active[:, None] & k_mask[None, :],
        other=0.0,
    )
    tl.store(
        a1_ptr + m_offs[:, None].to(tl.int64) * a1_sm + k_offs[None, :],
        vals,
        mask=(m_mask & (ei >= 0))[:, None] & k_mask[None, :],
        cache_modifier=".cs",
    )


@triton.jit
def _bf16_contig_act_inplace_linear_kernel(
    h_ptr,
    slot_score_ptr,
    m_ind_ptr,
    M_alloc,
    N,
    h_sm,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BN: tl.constexpr,
):
    """In-place clamped-ReLU^2 * score on contiguous BF16 FC1 output, skipping m_ind < 0."""
    m0 = tl.program_id(0) * BLOCK_M
    m_offs = m0 + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_alloc
    ei = tl.load(m_ind_ptr + m_offs, mask=m_mask, other=-1)
    active = m_mask & (ei >= 0)
    if tl.max(active.to(tl.int32), axis=0) == 0:
        return
    sc = tl.load(slot_score_ptr + m_offs, mask=active, other=0.0).to(tl.float32)
    n_offs = tl.program_id(1) * BN + tl.arange(0, BN)
    n_mask = n_offs < N
    ptrs = h_ptr + m_offs[:, None].to(tl.int64) * h_sm + n_offs[None, :]
    m2 = active[:, None] & n_mask[None, :]
    v = tl.load(ptrs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
    pos = tl.maximum(v, 0.0)
    lim = tl.where(
        v > 0.0,
        (CLAMP * _tanh_approx_sm90(pos * INV_CLAMP)).to(tl.bfloat16).to(tl.float32),
        0.0,
    )
    sq = (lim * lim).to(tl.bfloat16).to(tl.float32) * sc[:, None]
    tl.store(ptrs, sq.to(tl.bfloat16), mask=m2, cache_modifier=".cs")


def _bf16_grouped_experts_contig_chunk(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ep_rank: int,
    clamp: float,
    *,
    out_dtype: torch.dtype,
    out: torch.Tensor | None,
) -> torch.Tensor:
    from tensorrt_llm import deep_gemm

    T, K = x.shape
    E_loc, N, _ = up.shape
    topk = expert_ids.shape[1]
    n_pairs = T * topk
    ep_start = ep_rank * E_loc
    dev = x.device
    out_bf16 = out_dtype == torch.bfloat16
    exp_dt = torch.bfloat16 if out_bf16 else torch.float32
    out_buf = (
        out
        if (out is not None and out.dtype == exp_dt and out.shape == (T, K) and out.is_contiguous())
        else torch.empty((T, K), dtype=exp_dt, device=dev)
    )
    if T == 0:
        return out_buf

    _, counts, cursor, offsets, total_pad, pair_dst = precount_contig_sm90(
        expert_ids, E_loc, ep_rank
    )
    M_alloc = int(total_pad.item())
    if M_alloc == 0:
        out_buf.zero_()
        return out_buf

    m_ind = torch.empty((M_alloc,), dtype=torch.int32, device=dev)
    slot_tok = torch.empty((M_alloc,), dtype=torch.int32, device=dev)
    slot_score = torch.empty((M_alloc,), dtype=torch.float32, device=dev)
    if cursor.ndim == 2:
        blk_s = 2048 if n_pairs >= 65536 else 1024
        _contig_scatter_slots_noatomic_kernel[(cursor.shape[0],)](
            expert_ids,
            scores,
            offsets,
            cursor,
            pair_dst,
            slot_tok,
            slot_score,
            n_pairs,
            ep_start,
            E_loc,
            TOPK=topk,
            BLOCK=blk_s,
            num_warps=8,
        )
        chunks_m = 16 if M_alloc >= 8192 else 4
        _contig_fill_mind_par_kernel[(E_loc, chunks_m)](
            counts, offsets, m_ind, slot_tok, slot_score, E_loc, CHUNKS=chunks_m, num_warps=4
        )
    else:
        _contig_scatter_slots_kernel[(triton.cdiv(n_pairs, 256),)](
            expert_ids,
            scores,
            offsets,
            cursor,
            pair_dst,
            slot_tok,
            slot_score,
            n_pairs,
            ep_start,
            E_loc,
            TOPK=topk,
            BLOCK=256,
            num_warps=4,
        )
        _contig_fill_mind_kernel[(E_loc,)](
            counts, offsets, m_ind, slot_tok, slot_score, E_loc, num_warps=4
        )

    # Reuse a1 ([M_alloc, K] BF16) as y2 after FC1 finishes to cap peak scratch <= ~0.73 GiB.
    a1_y2 = torch.empty((M_alloc, K), dtype=torch.bfloat16, device=dev)
    _bf16_contig_scatter_linear_kernel[(triton.cdiv(M_alloc, 32), triton.cdiv(K, 512))](
        x,
        slot_tok,
        m_ind,
        a1_y2,
        M_alloc,
        K,
        x.stride(0),
        a1_y2.stride(0),
        BLOCK_M=32,
        BK=512,
        num_warps=4,
    )
    del slot_tok

    h1 = torch.empty((M_alloc, N), dtype=torch.bfloat16, device=dev)
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a1_y2, up, h1, m_ind)
    _bf16_contig_act_inplace_linear_kernel[(triton.cdiv(M_alloc, 32), triton.cdiv(N, 512))](
        h1,
        slot_score,
        m_ind,
        M_alloc,
        N,
        h1.stride(0),
        CLAMP=float(clamp),
        INV_CLAMP=1.0 / float(clamp),
        BLOCK_M=32,
        BN=512,
        num_warps=4,
    )
    del slot_score
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(h1, down, a1_y2, m_ind)
    del h1, m_ind

    bn_g = 512 if (K % 512 == 0) else 256
    _contig_gather_sum_kernel[(T, triton.cdiv(K, bn_g))](
        a1_y2,
        pair_dst,
        out_buf,
        T,
        K,
        a1_y2.stride(0),
        out_buf.stride(0),
        TOPK=topk,
        BLOCK_N=bn_g,
        OUT_BF16=out_bf16,
        num_warps=2,
    )
    return out_buf


def _bf16_grouped_experts_contig_sm90(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ep_rank: int,
    clamp: float,
    *,
    out_dtype: torch.dtype,
    out: torch.Tensor | None,
) -> torch.Tensor:
    T, K = x.shape
    out_bf16 = out_dtype == torch.bfloat16
    exp_dt = torch.bfloat16 if out_bf16 else torch.float32
    out_buf = (
        out
        if (out is not None and out.dtype == exp_dt and out.shape == (T, K) and out.is_contiguous())
        else torch.empty((T, K), dtype=exp_dt, device=x.device)
    )
    # Chunk at 4096 rows: matches/beats unchunked throughput via L2 locality while bounding
    # peak scratch HBM to ~0.73 GiB even at T=32768 under tight KV budgets (FRAC=0.93).
    chunk = 4096
    if T <= chunk:
        return _bf16_grouped_experts_contig_chunk(
            x,
            expert_ids,
            scores,
            up,
            down,
            ep_rank,
            clamp,
            out_dtype=out_dtype,
            out=out_buf,
        )
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        _bf16_grouped_experts_contig_chunk(
            x[t0:t1],
            expert_ids[t0:t1],
            scores[t0:t1],
            up,
            down,
            ep_rank,
            clamp,
            out_dtype=out_dtype,
            out=out_buf[t0:t1],
        )
    return out_buf


def bf16_grouped_experts_sm90(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ep_rank: int,
    clamp: float,
    *,
    out_dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Active-expert SM90 BF16 grouped MoE with fused clamped-ReLU^2 scaling."""
    T, K = x.shape
    dev = x.device
    if T == 0:
        if out is not None:
            return out[:0]
        return torch.empty((0, K), dtype=out_dtype, device=dev)
    E_loc, N, up_k = up.shape
    max_t = 1024 if E_loc <= 64 else 512
    base_ok = (
        _USE_SM90_BF16_MOE
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and up.dtype == torch.bfloat16
        and down.dtype == torch.bfloat16
        and up_k == K
        and (K % 128) == 0
        and (N % 128) == 0
        and up.is_contiguous()
        and down.is_contiguous()
        and x.stride(1) == 1
    )
    if base_ok and T > max_t and _USE_SM90_BF16_MOE_CONTIG and _has_dg_bf16_contig():
        from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph

        in_graph = torch.cuda.is_current_stream_capturing() or (
            is_in_breakable_cuda_graph() and not _IN_BCG_EAGER_MOE.get()
        )
        if not in_graph:
            if not expert_ids.is_contiguous():
                expert_ids = expert_ids.contiguous()
            if not scores.is_contiguous():
                scores = scores.contiguous()
            return _bf16_grouped_experts_contig_sm90(
                x,
                expert_ids,
                scores,
                up,
                down,
                ep_rank,
                clamp,
                out_dtype=out_dtype,
                out=out,
            )
    if not base_ok or T > max_t:
        res = grouped_experts(x, expert_ids, scores, up, down, ep_rank, clamp)
        if out is not None:
            out.copy_(res)
            return out
        return res.to(out_dtype) if out_dtype != res.dtype else res

    if not expert_ids.is_contiguous():
        expert_ids = expert_ids.contiguous()
    if not scores.is_contiguous():
        scores = scores.contiguous()
    topk = expert_ids.shape[1]
    n_pairs = T * topk
    use_dg = T >= 176 and _has_dg_bf16_masked()
    # Top-k experts per token are distinct, so cnt_e <= T <= max_m holds for all routing distributions.
    # DeepGEMM masked BF16 TMA requires max_m aligned to 128; Triton 3D path only needs 16.
    align_m = 128 if use_dg else 16
    max_m = max(align_m, ((T + align_m - 1) // align_m) * align_m)
    b = _get_bf16_masked_scratch(dev, E_loc, max_m, K, N, n_pairs, T)
    masked_m = b["masked_m"]
    pair_e, pair_slot = b["pair_e"], b["pair_slot"]
    slot_tok, slot_score = b["slot_tok"], b["slot_score"]
    a1, a2, y2 = b["a1"], b["a2"], b["y2"]
    if out is None:
        out = torch.empty((T, K), dtype=out_dtype, device=dev)
    else:
        assert out.shape == (T, K) and out.dtype == out_dtype and out.is_contiguous()

    _masked_assign_slots_v2_kernel[(triton.cdiv(n_pairs, 256),)](
        expert_ids,
        scores,
        masked_m,
        pair_e,
        pair_slot,
        slot_tok,
        slot_score,
        n_pairs,
        ep_rank * E_loc,
        E_loc,
        max_m,
        TOPK=topk,
        BLOCK=256,
        num_warps=4,
    )

    if use_dg:
        from tensorrt_llm import deep_gemm

        exp_m = max(1, (T + 63) // 64)
        _bf16_scatter_in_tok_kernel[(T, triton.cdiv(K, 512))](
            x,
            pair_e,
            pair_slot,
            a1,
            T,
            K,
            x.stride(0),
            a1.stride(0),
            a1.stride(1),
            TOPK=topk,
            BK=512,
            num_warps=4,
        )
        deep_gemm.m_grouped_bf16_gemm_nt_masked(a1, up, a2, masked_m, exp_m)
        _bf16_act_inplace_tok_kernel[(T, triton.cdiv(N, 512))](
            a2,
            pair_e,
            pair_slot,
            scores,
            T,
            N,
            a2.stride(0),
            a2.stride(1),
            scores.stride(0),
            CLAMP=float(clamp),
            INV_CLAMP=1.0 / float(clamp),
            TOPK=topk,
            BN=512,
            num_warps=4,
        )
        deep_gemm.m_grouped_bf16_gemm_nt_masked(a2, down, y2, masked_m, exp_m)
    else:
        if T <= 32:
            bm, bn, bk, nw = 16, 64, 128, 4
        elif T <= 64:
            bm, bn, bk, nw = 32, 64, 128, 4
        elif T <= 175:
            bm, bn, bk, nw = 32, 128, 128, 4
        else:
            bm, bn, bk, nw = 64, 128, 64, 8
        n_mt = triton.cdiv(max_m, bm)
        ns = 4 if T <= 64 else 3
        _bf16_moe_fc1_act_3d_wgmma_kernel[(E_loc, triton.cdiv(N, bn), n_mt)](
            x,
            up,
            masked_m,
            slot_tok,
            slot_score,
            a2,
            max_m,
            N,
            K,
            x.stride(0),
            up.stride(0),
            up.stride(1),
            a2.stride(0),
            a2.stride(1),
            CLAMP=float(clamp),
            INV_CLAMP=1.0 / float(clamp),
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=nw,
            num_stages=ns,
        )
        _bf16_moe_fc2_3d_wgmma_kernel[(E_loc, triton.cdiv(K, bn), n_mt)](
            a2,
            down,
            masked_m,
            y2,
            K,
            N,
            a2.stride(0),
            a2.stride(1),
            down.stride(0),
            down.stride(1),
            y2.stride(0),
            y2.stride(1),
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=nw,
            num_stages=ns,
        )

    e_pad = triton.next_power_of_2(max(E_loc, 16))
    _masked_gather_sum_reset_kernel[(T, triton.cdiv(K, 512))](
        y2,
        pair_e,
        pair_slot,
        masked_m,
        out,
        T,
        K,
        E_loc,
        y2.stride(0),
        y2.stride(1),
        out.stride(0),
        TOPK=topk,
        BLOCK_N=512,
        E_PAD=e_pad,
        OUT_BF16=(out_dtype == torch.bfloat16),
        num_warps=4,
    )
    return out


bf16_grouped_experts_sm90._accepts_out_dtype = True
bf16_grouped_experts_sm90._accepts_out = True
