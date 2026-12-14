# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) DeepGEMM FP8 grouped MoE kernels (masked decode T=32..512 + contiguous prefill T>=1024).

Zero torch.argsort, zero host sync on decode (100% CUDA-graph safe for m_grouped_fp8_gemm_nt_masked),
reusing pre-aligned 128x128 FP8 expert weights (cos=1.000000 on real checkpoint routed experts).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .mxfp8_sm90 import _align_mxfp8_1x32_to_128x128_kernel

_DG_MASKED_SCRATCH: dict[tuple, dict[str, torch.Tensor]] = {}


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
# 1. Masked DeepGEMM MoE (T = 32..512, 100% CUDA-graph safe, zero host sync!)
# ---------------------------------------------------------------------------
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
def _masked_gather_quant_1x128_kernel(
    x_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    a_out_ptr,
    sa_out_ptr,
    n_pairs,
    x_stride_t,
    a_stride_e,
    a_stride_m,
    sa_stride_e,
    sa_stride_k,
    TOPK: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Gather x[p // TOPK] and quantize 1x128 into MN-major TMA-aligned [E, max_m, K] / [E, K//128, max_m]."""
    p0 = tl.program_id(0) * BLOCK_P
    kb = tl.program_id(1)
    k_offs = kb * 128 + tl.arange(0, 128)
    for dp in tl.static_range(0, BLOCK_P):
        p = p0 + dp
        if p < n_pairs:
            e = tl.load(pair_e_ptr + p)
            if e >= 0:
                slot = tl.load(pair_slot_ptr + p).to(tl.int64)
                tok = (p // TOPK).to(tl.int64)
                x = tl.load(x_ptr + tok * x_stride_t + k_offs).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
                scale = amax * (1.0 / 448.0)
                q = (x * (448.0 / amax)).to(tl.float8e4nv)
                e64 = e.to(tl.int64)
                tl.store(a_out_ptr + e64 * a_stride_e + slot * a_stride_m + k_offs, q)
                tl.store(sa_out_ptr + e64 * sa_stride_e + kb.to(tl.int64) * sa_stride_k + slot, scale)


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
                lim = (CLAMP * libdevice.tanh(v * INV_CLAMP)).to(tl.bfloat16)
                pos = tl.maximum(lim.to(tl.float32), 0.0)
                sq = (pos * pos).to(tl.bfloat16).to(tl.float32) * sc
                amax = tl.maximum(tl.max(tl.abs(sq), axis=0), 1e-12)
                scale = amax * (1.0 / 448.0)
                q = (sq * (448.0 / amax)).to(tl.float8e4nv)
                tl.store(a2_out_ptr + e64 * a2_stride_e + slot * a2_stride_m + k_offs, q)
                tl.store(sa2_out_ptr + e64 * sa2_stride_e + kb.to(tl.int64) * sa2_stride_k + slot, scale)


@triton.jit
def _masked_unpermute_sum_kernel(
    y_ptr,
    pair_e_ptr,
    pair_slot_ptr,
    out_ptr,
    n_pairs,
    N,
    y_stride_e,
    y_stride_m,
    out_stride_t,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    p0 = tl.program_id(0) * BLOCK_P
    n_offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offs < N
    for dp in tl.static_range(0, BLOCK_P):
        p = p0 + dp
        if p < n_pairs:
            e = tl.load(pair_e_ptr + p)
            if e >= 0:
                slot = tl.load(pair_slot_ptr + p).to(tl.int64)
                tok = (p // TOPK).to(tl.int64)
                val = tl.load(y_ptr + e.to(tl.int64) * y_stride_e + slot * y_stride_m + n_offs, mask=mask, other=0.0).to(tl.float32)
                tl.atomic_add(out_ptr + tok * out_stride_t + n_offs, val, mask=mask)


def _get_masked_scratch(dev, E_loc, max_m, latent, inter, n_pairs):
    """Single grow-only contiguous scratch per (dev, E_loc, latent, inter) — satisfies DeepGEMM stride(0)==M*K."""
    key = (dev, E_loc, latent, inter)
    b = _DG_MASKED_SCRATCH.get(key)
    if b is None or b["cap_m"] < max_m or b["cap_p"] < n_pairs:
        cap_m = max(max_m, b["cap_m"] if b is not None else 0)
        cap_p = max(n_pairs, b["cap_p"] if b is not None else 0)
        b = dict(
            cap_m=cap_m,
            cap_p=cap_p,
            masked_m=torch.empty((E_loc,), dtype=torch.int32, device=dev),
            pair_e=torch.empty((cap_p,), dtype=torch.int32, device=dev),
            pair_slot=torch.empty((cap_p,), dtype=torch.int32, device=dev),
            a1_flat=torch.empty((E_loc * cap_m * latent,), dtype=torch.float8_e4m3fn, device=dev),
            sa1_flat=torch.empty((E_loc * (latent // 128) * cap_m,), dtype=torch.float32, device=dev),
            h1_flat=torch.empty((E_loc * cap_m * inter,), dtype=torch.bfloat16, device=dev),
            a2_flat=torch.empty((E_loc * cap_m * inter,), dtype=torch.float8_e4m3fn, device=dev),
            sa2_flat=torch.empty((E_loc * (inter // 128) * cap_m,), dtype=torch.float32, device=dev),
            y2_flat=torch.empty((E_loc * cap_m * latent,), dtype=torch.bfloat16, device=dev),
        )
        _DG_MASKED_SCRATCH[key] = b
    return dict(
        masked_m=b["masked_m"],
        pair_e=b["pair_e"][:n_pairs],
        pair_slot=b["pair_slot"][:n_pairs],
        a1=b["a1_flat"][: E_loc * max_m * latent].view(E_loc, max_m, latent),
        sa1_cm=b["sa1_flat"][: E_loc * (latent // 128) * max_m].view(E_loc, latent // 128, max_m),
        h1=b["h1_flat"][: E_loc * max_m * inter].view(E_loc, max_m, inter),
        a2=b["a2_flat"][: E_loc * max_m * inter].view(E_loc, max_m, inter),
        sa2_cm=b["sa2_flat"][: E_loc * (inter // 128) * max_m].view(E_loc, inter // 128, max_m),
        y2=b["y2_flat"][: E_loc * max_m * latent].view(E_loc, max_m, latent),
    )


def deepgemm_moe_masked_sm90(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_w_128: torch.Tensor,
    up_s_128: torch.Tensor,
    dn_w_128: torch.Tensor,
    dn_s_128: torch.Tensor,
    ep_rank: int,
    clamp: float,
    num_experts: int | None = None,
) -> torch.Tensor:
    """100% CUDA-graph-safe masked DeepGEMM MoE (uses exact total num_experts for exp_m & BLOCK_P=8 coalescing!)."""
    from tensorrt_llm import deep_gemm

    T, latent = x.shape
    topk = expert_ids.shape[1]
    n_pairs = T * topk
    E_loc, inter, _ = up_w_128.shape
    E_tot = int(num_experts) if num_experts is not None and num_experts >= E_loc else E_loc
    ep_start = ep_rank * E_loc
    dev = x.device

    # True expected tokens per local expert divides by total experts E_tot (NOT E_loc -> fixes 8x DEP8 / 4x DEP4 over-padding!)
    exp_m = max(1, (n_pairs + E_tot - 1) // E_tot)
    # 6x skew headroom, >= 64 and multiple of 64 for Hopper SM90 WGMMA masked TMA layout
    max_m = max(64, ((exp_m * 6 + 63) // 64) * 64)
    b = _get_masked_scratch(dev, E_loc, max_m, latent, inter, n_pairs)
    masked_m = b["masked_m"]
    masked_m.zero_()
    pair_e, pair_slot = b["pair_e"], b["pair_slot"]

    _masked_assign_slots_kernel[(triton.cdiv(n_pairs, 256),)](
        expert_ids, masked_m, pair_e, pair_slot, n_pairs, ep_start, E_loc, max_m, BLOCK=256, num_warps=4
    )
    bp = 8
    a1, sa1_cm, h1 = b["a1"], b["sa1_cm"], b["h1"]
    _masked_gather_quant_1x128_kernel[(triton.cdiv(n_pairs, bp), latent // 128)](
        x, pair_e, pair_slot, a1, sa1_cm, n_pairs,
        x.stride(0), a1.stride(0), a1.stride(1), sa1_cm.stride(0), sa1_cm.stride(1),
        TOPK=topk, BLOCK_P=bp, num_warps=4,
    )
    sa1 = sa1_cm.transpose(1, 2)
    deep_gemm.m_grouped_fp8_gemm_nt_masked(
        (a1, sa1), (up_w_128, up_s_128), h1, masked_m, exp_m, disable_ue8m0_cast=True
    )

    a2, sa2_cm, y2 = b["a2"], b["sa2_cm"], b["y2"]
    _masked_act_quant_1x128_kernel[(triton.cdiv(n_pairs, bp), inter // 128)](
        h1, scores, pair_e, pair_slot, a2, sa2_cm, n_pairs,
        h1.stride(0), h1.stride(1), a2.stride(0), a2.stride(1), sa2_cm.stride(0), sa2_cm.stride(1),
        CLAMP=float(clamp), INV_CLAMP=float(1.0 / clamp), BLOCK_P=bp, num_warps=4,
    )
    sa2 = sa2_cm.transpose(1, 2)
    deep_gemm.m_grouped_fp8_gemm_nt_masked(
        (a2, sa2), (dn_w_128, dn_s_128), y2, masked_m, exp_m, disable_ue8m0_cast=True
    )

    out = torch.zeros((T, latent), dtype=torch.float32, device=dev)
    _masked_unpermute_sum_kernel[(triton.cdiv(n_pairs, bp), triton.cdiv(latent, 256))](
        y2, pair_e, pair_slot, out, n_pairs, latent, y2.stride(0), y2.stride(1), out.stride(0),
        TOPK=topk, BLOCK_N=256, BLOCK_P=bp, num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Contiguous DeepGEMM MoE (Prefill T >= 1024, zero argsort!)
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
def _contig_fill_mind_kernel(counts_ptr, offsets_ptr, m_ind_ptr, num_local):
    e = tl.program_id(0)
    c = tl.load(counts_ptr + e)
    if c == 0:
        return
    off = tl.load(offsets_ptr + e)
    pad_c = ((c + 127) // 128) * 128
    r = tl.arange(0, 128)
    for b in range(0, pad_c, 128):
        tl.store(m_ind_ptr + off + b + r, e)


@triton.jit
def _contig_scatter_slots_kernel(
    expert_ids_ptr, offsets_ptr, cursor_ptr, pair_dst_ptr,
    n_pairs, ep_start, num_local, BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    e = tl.load(expert_ids_ptr + offs, mask=mask, other=-1) - ep_start
    valid = mask & (e >= 0) & (e < num_local)
    e_safe = tl.where(valid, e, 0)
    local_pos = tl.atomic_add(cursor_ptr + e_safe, 1, mask=valid)
    base = tl.load(offsets_ptr + e_safe, mask=valid, other=0)
    tl.store(pair_dst_ptr + offs, tl.where(valid, base + local_pos, -1), mask=mask)


@triton.jit
def _contig_gather_quant_1x128_kernel(
    x_ptr, pair_dst_ptr, a_out_ptr, sa_out_ptr,
    n_pairs, x_stride_t, a_stride_m, sa_stride_k,
    TOPK: tl.constexpr, BLOCK_P: tl.constexpr,
):
    p0 = tl.program_id(0) * BLOCK_P
    kb = tl.program_id(1)
    k_offs = kb * 128 + tl.arange(0, 128)
    kb64 = kb.to(tl.int64) * sa_stride_k
    for i in range(BLOCK_P):
        p = p0 + i
        if p < n_pairs:
            dst = tl.load(pair_dst_ptr + p)
            if dst >= 0:
                tok = (p // TOPK).to(tl.int64)
                x = tl.load(x_ptr + tok * x_stride_t + k_offs).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
                scale = amax * (1.0 / 448.0)
                q = (x * (448.0 / amax)).to(tl.float8e4nv)
                dst64 = dst.to(tl.int64)
                tl.store(a_out_ptr + dst64 * a_stride_m + k_offs, q)
                tl.store(sa_out_ptr + kb64 + dst64, scale)


@triton.jit
def _contig_act_quant_1x128_kernel(
    h_ptr, scores_ptr, pair_dst_ptr, a2_out_ptr, sa2_out_ptr,
    n_pairs, h_stride_m, a2_stride_m, sa2_stride_k,
    CLAMP: tl.constexpr, INV_CLAMP: tl.constexpr, BLOCK_P: tl.constexpr,
):
    p0 = tl.program_id(0) * BLOCK_P
    kb = tl.program_id(1)
    k_offs = kb * 128 + tl.arange(0, 128)
    kb64 = kb.to(tl.int64) * sa2_stride_k
    for i in range(BLOCK_P):
        p = p0 + i
        if p < n_pairs:
            dst = tl.load(pair_dst_ptr + p)
            if dst >= 0:
                sc = tl.load(scores_ptr + p).to(tl.float32)
                dst64 = dst.to(tl.int64)
                v = tl.load(h_ptr + dst64 * h_stride_m + k_offs).to(tl.float32)
                lim = (CLAMP * libdevice.tanh(v * INV_CLAMP)).to(tl.bfloat16)
                pos = tl.maximum(lim.to(tl.float32), 0.0)
                sq = (pos * pos).to(tl.bfloat16).to(tl.float32) * sc
                amax = tl.maximum(tl.max(tl.abs(sq), axis=0), 1e-12)
                scale = amax * (1.0 / 448.0)
                q = (sq * (448.0 / amax)).to(tl.float8e4nv)
                tl.store(a2_out_ptr + dst64 * a2_stride_m + k_offs, q)
                tl.store(sa2_out_ptr + kb64 + dst64, scale)


@triton.jit
def _contig_unpermute_sum_kernel(
    y_ptr, pair_dst_ptr, out_ptr, n_pairs, N, y_stride_m, out_stride_t,
    TOPK: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
):
    p0 = tl.program_id(0) * BLOCK_P
    n_offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offs < N
    for i in range(BLOCK_P):
        p = p0 + i
        if p < n_pairs:
            dst = tl.load(pair_dst_ptr + p)
            if dst >= 0:
                tok = (p // TOPK).to(tl.int64)
                val = tl.load(y_ptr + dst.to(tl.int64) * y_stride_m + n_offs, mask=mask, other=0.0).to(tl.float32)
                tl.atomic_add(out_ptr + tok * out_stride_t + n_offs, val, mask=mask)


def _deepgemm_moe_contiguous_chunk(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_w_128: torch.Tensor,
    up_s_128: torch.Tensor,
    dn_w_128: torch.Tensor,
    dn_s_128: torch.Tensor,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    from tensorrt_llm import deep_gemm

    T, latent = x.shape
    topk = expert_ids.shape[1]
    n_pairs = T * topk
    E_loc, inter, _ = up_w_128.shape
    ep_start = ep_rank * E_loc
    dev = x.device

    counts = torch.zeros((E_loc,), dtype=torch.int32, device=dev)
    offsets = torch.empty((E_loc,), dtype=torch.int32, device=dev)
    cursor = torch.zeros((E_loc,), dtype=torch.int32, device=dev)
    total_pad = torch.empty((1,), dtype=torch.int32, device=dev)
    pair_dst = torch.empty((n_pairs,), dtype=torch.int32, device=dev)

    _contig_count_kernel[(triton.cdiv(n_pairs, 256),)](
        expert_ids, counts, n_pairs, ep_start, E_loc, BLOCK=256, num_warps=4
    )
    _contig_prefix_128_kernel[(1,)](
        counts, offsets, total_pad, E_loc, E_PAD=triton.next_power_of_2(max(E_loc, 16)), num_warps=4
    )
    _contig_scatter_slots_kernel[(triton.cdiv(n_pairs, 256),)](
        expert_ids, offsets, cursor, pair_dst, n_pairs, ep_start, E_loc, BLOCK=256, num_warps=4
    )
    M_pad = int(total_pad.item())
    if M_pad == 0:
        return torch.zeros((T, latent), dtype=torch.float32, device=dev)

    m_ind = torch.empty((M_pad,), dtype=torch.int32, device=dev)
    _contig_fill_mind_kernel[(E_loc,)](counts, offsets, m_ind, E_loc, num_warps=4)

    bp = 8
    a1 = torch.empty((M_pad, latent), dtype=torch.float8_e4m3fn, device=dev)
    sa1_cm = torch.empty((latent // 128, M_pad), dtype=torch.float32, device=dev)
    _contig_gather_quant_1x128_kernel[(triton.cdiv(n_pairs, bp), latent // 128)](
        x, pair_dst, a1, sa1_cm, n_pairs, x.stride(0), a1.stride(0), sa1_cm.stride(0),
        TOPK=topk, BLOCK_P=bp, num_warps=4,
    )
    h1 = torch.empty((M_pad, inter), dtype=torch.bfloat16, device=dev)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (a1, sa1_cm.t()), (up_w_128, up_s_128), h1, m_ind, disable_ue8m0_cast=True
    )
    del a1, sa1_cm

    a2 = torch.empty((M_pad, inter), dtype=torch.float8_e4m3fn, device=dev)
    sa2_cm = torch.empty((inter // 128, M_pad), dtype=torch.float32, device=dev)
    _contig_act_quant_1x128_kernel[(triton.cdiv(n_pairs, bp), inter // 128)](
        h1, scores, pair_dst, a2, sa2_cm, n_pairs,
        h1.stride(0), a2.stride(0), sa2_cm.stride(0),
        CLAMP=float(clamp), INV_CLAMP=float(1.0 / clamp), BLOCK_P=bp, num_warps=4,
    )
    del h1
    y2 = torch.empty((M_pad, latent), dtype=torch.bfloat16, device=dev)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (a2, sa2_cm.t()), (dn_w_128, dn_s_128), y2, m_ind, disable_ue8m0_cast=True
    )
    del a2, sa2_cm

    out = torch.zeros((T, latent), dtype=torch.float32, device=dev)
    _contig_unpermute_sum_kernel[(triton.cdiv(n_pairs, bp), triton.cdiv(latent, 256))](
        y2, pair_dst, out, n_pairs, latent, y2.stride(0), out.stride(0),
        TOPK=topk, BLOCK_N=256, BLOCK_P=bp, num_warps=4,
    )
    return out


def deepgemm_moe_contiguous_sm90(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_w_128: torch.Tensor,
    up_s_128: torch.Tensor,
    dn_w_128: torch.Tensor,
    dn_s_128: torch.Tensor,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    """Zero-argsort contiguous DeepGEMM MoE for prefill; sub-chunks huge T > 8192 (DEP allgather) to bound peak HBM."""
    T = x.shape[0]
    if T <= 8192:
        return _deepgemm_moe_contiguous_chunk(
            x, expert_ids, scores, up_w_128, up_s_128, dn_w_128, dn_s_128, ep_rank, clamp
        )
    out = torch.empty((T, x.shape[1]), dtype=torch.float32, device=x.device)
    for t0 in range(0, T, 8192):
        t1 = min(t0 + 8192, T)
        out[t0:t1] = _deepgemm_moe_contiguous_chunk(
            x[t0:t1], expert_ids[t0:t1], scores[t0:t1],
            up_w_128, up_s_128, dn_w_128, dn_s_128, ep_rank, clamp,
        )
    return out
