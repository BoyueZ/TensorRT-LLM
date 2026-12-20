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
    _masked_assign_slots_v2_kernel,
    _masked_gather_sum_reset_kernel,
    _tanh_approx_sm90,
)

_USE_SM90_BF16_MOE = os.environ.get("NEMOTRON_SHORTCUT_SM90_BF16_MOE", "1") != "0"
_BF16_MASKED_SCRATCH: dict[tuple[torch.device, int, int, int], dict[str, torch.Tensor | int]] = {}
_HAS_DG_BF16_MASKED: bool | None = None


def _has_dg_bf16_masked() -> bool:
    global _HAS_DG_BF16_MASKED
    if _HAS_DG_BF16_MASKED is None:
        try:
            from tensorrt_llm import deep_gemm

            _HAS_DG_BF16_MASKED = hasattr(deep_gemm, "m_grouped_bf16_gemm_nt_masked")
        except Exception:
            _HAS_DG_BF16_MASKED = False
    return _HAS_DG_BF16_MASKED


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
def _bf16_gather_in_kernel(
    x_ptr,
    masked_m_ptr,
    slot_tok_ptr,
    a1_ptr,
    max_m,
    K,
    x_st,
    a1_se,
    a1_sm,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """Active-expert gather from [T, K] tokens into [E_loc, max_m, K] masked BF16 input."""
    e = tl.program_id(0)
    cnt = tl.load(masked_m_ptr + e)
    m0 = tl.program_id(1) * BM
    if m0 >= cnt:
        return
    m_offs = m0 + tl.arange(0, BM)
    m_mask = m_offs < cnt
    toks = tl.load(slot_tok_ptr + e.to(tl.int64) * max_m + m_offs, mask=m_mask, other=0).to(tl.int64)
    k_offs = tl.program_id(2) * BK + tl.arange(0, BK)
    k_mask = k_offs < K
    v = tl.load(
        x_ptr + toks[:, None] * x_st + k_offs[None, :],
        mask=m_mask[:, None] & k_mask[None, :],
        other=0.0,
    )
    tl.store(
        a1_ptr + e.to(tl.int64) * a1_se + m_offs[:, None].to(tl.int64) * a1_sm + k_offs[None, :],
        v,
        mask=m_mask[:, None] & k_mask[None, :],
        cache_modifier=".cs",
    )


@triton.jit
def _bf16_act_inplace_kernel(
    h_ptr,
    masked_m_ptr,
    slot_score_ptr,
    max_m,
    N,
    h_se,
    h_sm,
    CLAMP: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Active-expert in-place clamped-ReLU^2 * routing score on [E_loc, max_m, N] BF16."""
    e = tl.program_id(0)
    cnt = tl.load(masked_m_ptr + e)
    m0 = tl.program_id(1) * BM
    if m0 >= cnt:
        return
    m_offs = m0 + tl.arange(0, BM)
    m_mask = m_offs < cnt
    n_offs = tl.program_id(2) * BN + tl.arange(0, BN)
    n_mask = n_offs < N
    sc = tl.load(slot_score_ptr + e.to(tl.int64) * max_m + m_offs, mask=m_mask, other=0.0).to(tl.float32)
    ptrs = h_ptr + e.to(tl.int64) * h_se + m_offs[:, None].to(tl.int64) * h_sm + n_offs[None, :]
    v = tl.load(ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    pos = tl.maximum(v, 0.0)
    lim = (CLAMP * _tanh_approx_sm90(pos * INV_CLAMP)).to(tl.bfloat16).to(tl.float32)
    sq = (lim * lim).to(tl.bfloat16).to(tl.float32) * sc[:, None]
    tl.store(
        ptrs,
        sq.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
        cache_modifier=".cs",
    )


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
    dev: torch.device, E_loc: int, max_m: int, K: int, N: int, n_pairs: int
) -> dict[str, torch.Tensor]:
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
    if (
        not _USE_SM90_BF16_MOE
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or up.dtype != torch.bfloat16
        or down.dtype != torch.bfloat16
        or T > max_t
        or up_k != K
        or (K % 128) != 0
        or (N % 128) != 0
        or not up.is_contiguous()
        or not down.is_contiguous()
        or x.stride(1) != 1
    ):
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
    use_dg = T >= 80 and _has_dg_bf16_masked()
    # Top-k experts per token are distinct, so cnt_e <= T <= max_m holds for all routing distributions.
    # DeepGEMM masked BF16 TMA requires max_m aligned to 128; Triton 3D path only needs 16.
    align_m = 128 if use_dg else 16
    max_m = max(align_m, ((T + align_m - 1) // align_m) * align_m)
    b = _get_bf16_masked_scratch(dev, E_loc, max_m, K, N, n_pairs)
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
        _bf16_gather_in_kernel[(E_loc, triton.cdiv(max_m, 16), triton.cdiv(K, 256))](
            x,
            masked_m,
            slot_tok,
            a1,
            max_m,
            K,
            x.stride(0),
            a1.stride(0),
            a1.stride(1),
            BM=16,
            BK=256,
            num_warps=4,
        )
        deep_gemm.m_grouped_bf16_gemm_nt_masked(a1, up, a2, masked_m, exp_m)
        _bf16_act_inplace_kernel[(E_loc, triton.cdiv(max_m, 16), triton.cdiv(N, 256))](
            a2,
            masked_m,
            slot_score,
            max_m,
            N,
            a2.stride(0),
            a2.stride(1),
            CLAMP=float(clamp),
            INV_CLAMP=1.0 / float(clamp),
            BM=16,
            BN=256,
            num_warps=4,
        )
        deep_gemm.m_grouped_bf16_gemm_nt_masked(a2, down, y2, masked_m, exp_m)
    else:
        if T <= 32:
            bm, bn, bk, nw = 16, 64, 128, 4
        elif T <= 128:
            bm, bn, bk, nw = 32, 64, 128, 4
        else:
            bm, bn, bk, nw = 64, 128, 64, 8
        n_mt = triton.cdiv(max_m, bm)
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
            num_stages=3,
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
            num_stages=3,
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
