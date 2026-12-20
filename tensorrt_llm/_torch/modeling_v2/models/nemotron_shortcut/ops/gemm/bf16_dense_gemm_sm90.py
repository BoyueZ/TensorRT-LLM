# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) Flipped-WGMMA BF16 low-M dense GEMM (1 <= M <= 64).

Computes ``out = x @ weight_nk.T`` via flipped WGMMA ``tl.dot(W[BN, BK], X^T[BK, BM])`` so the
M-dimension uses Hopper's 16-row N-tile granularity (BM=16/32/64) instead of padding M up to 64
for standard ``tl.dot(X, W^T)``. Eliminates ~75% wasted tensor-core math at decode batch sizes
while achieving near-peak HBM3e weight streaming bandwidth (3.2–3.45 TB/s on H200 SXM) with
zero-scratch SK=1 for wide projections (N >= 4096) and a self-resetting deterministic Split-K
kernel for narrow projections (N <= 2048, K >= 4096).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_USE_SM90_BF16_DENSE_GEMM = os.environ.get("TLLM_SHORTCUT_SM90_BF16_DENSE_GEMM", "1") != "0"
_USE_SM90_BF16_DENSE_FSK = os.environ.get("TLLM_SHORTCUT_SM90_BF16_DENSE_FSK", "1") != "0"
_FSK_SCRATCH: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}


@triton.jit
def _bf16_gemm_flipped_sk1_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    xs0,
    ws0,
    os0,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    n_mask = offs_n < N
    m_mask = offs_m < M
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        w = tl.load(
            w_ptr + offs_n[:, None].to(tl.int64) * ws0 + offs_k[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        x = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * xs0 + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(w, tl.trans(x), acc=acc, out_dtype=tl.float32)
    tl.store(
        out_ptr + offs_m[:, None].to(tl.int64) * os0 + offs_n[None, :],
        tl.trans(acc).to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _bf16_gemm_flipped_sk_fused_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    flag_ptr,
    out_ptr,
    M,
    N,
    K,
    xs0,
    ws0,
    ps_sk,
    ps_m,
    os0,
    num_n_tiles,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    """Single-kernel deterministic Split-K Flipped-WGMMA with L1-coherent last-CTA reduce."""
    pid_n = tl.program_id(0)
    pid_sk = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    n_mask = offs_n < N
    m_mask = offs_m < M

    k_tiles = tl.cdiv(K, BK)
    t_per_sk = tl.cdiv(k_tiles, SK)
    t_start = pid_sk * t_per_sk
    t_end = tl.minimum(t_start + t_per_sk, k_tiles)

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for t in range(t_start, t_end):
        offs_k = t * BK + tl.arange(0, BK)
        k_mask = offs_k < K
        w = tl.load(
            w_ptr + offs_n[:, None].to(tl.int64) * ws0 + offs_k[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        x = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * xs0 + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(w, tl.trans(x), acc=acc, out_dtype=tl.float32)

    tile_base = offs_m[:, None].to(tl.int64) * ps_m + offs_n[None, :]
    # Bypass per-SM L1 cache so cross-CTA partials are globally visible in L2 before signaling.
    tl.store(
        part_ptr + pid_sk.to(tl.int64) * ps_sk + tile_base,
        tl.trans(acc),
        mask=m_mask[:, None] & n_mask[None, :],
        cache_modifier=".cg",
    )
    tl.debug_barrier()
    tile_id = pid_m * num_n_tiles + pid_n
    old = tl.atomic_add(flag_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
    # Ensure all warps in the reducing CTA observe the acquire fence before loading partials.
    tl.debug_barrier()
    if old == SK - 1:
        tl.store(flag_ptr + tile_id, 0, cache_modifier=".cg")
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for s in tl.static_range(SK):
            total += tl.load(
                part_ptr + s * ps_sk + tile_base,
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
                volatile=True,
            )
        tl.store(
            out_ptr + offs_m[:, None].to(tl.int64) * os0 + offs_n[None, :],
            total.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def _get_fsk_scratch(
    dev: torch.device, sk: int, max_m: int, max_n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # Always allocate fixed graph-safe capacity sized for N<=2048, M<=64, SK<=6 (~3 MB total).
    cap_m = max(64, max_m)
    cap_n = max(2048, max_n)
    cap_tiles = ((cap_m + 15) // 16) * ((cap_n + 63) // 64)
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty((sk, cap_m, cap_n), dtype=torch.float32, device=dev),
            torch.zeros((cap_tiles,), dtype=torch.int32, device=dev),
        )
    key = (dev, sk)
    entry = _FSK_SCRATCH.get(key)
    if entry is None or entry[0].shape[1] < cap_m or entry[0].shape[2] < cap_n:
        part = torch.empty((sk, cap_m, cap_n), dtype=torch.float32, device=dev)
        flag = torch.zeros((cap_tiles,), dtype=torch.int32, device=dev)
        if entry is None:
            _FSK_SCRATCH[key] = (part, flag)
        return part, flag
    return entry


def bf16_dense_gemm_sm90(x: torch.Tensor, weight_nk: torch.Tensor) -> torch.Tensor:
    """Flipped-WGMMA BF16 dense GEMM for 1 <= M <= 64 on Hopper SM90."""
    if x.stride(1) != 1:
        x = x.contiguous()
    M, K = x.shape
    N = weight_nk.shape[0]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out

    bm = 16 if M <= 16 else (32 if M <= 32 else 64)
    if _USE_SM90_BF16_DENSE_FSK and N <= 2048 and K >= 4096 and (N % 64) == 0:
        bn, bk, sk = 64, 128, 6
        part, flag = _get_fsk_scratch(x.device, sk, M, N)
        n_tiles = triton.cdiv(N, bn)
        _bf16_gemm_flipped_sk_fused_kernel[(n_tiles, sk, triton.cdiv(M, bm))](
            x,
            weight_nk,
            part,
            flag,
            out,
            M,
            N,
            K,
            x.stride(0),
            weight_nk.stride(0),
            part.stride(0),
            part.stride(1),
            out.stride(0),
            n_tiles,
            BM=bm,
            BN=bn,
            BK=bk,
            SK=sk,
            num_warps=4,
            num_stages=4,
        )
        return out

    bn = 128 if (N >= 11264 and K >= 4096) else 64
    bk = 128
    _bf16_gemm_flipped_sk1_kernel[(triton.cdiv(N, bn), triton.cdiv(M, bm))](
        x,
        weight_nk,
        out,
        M,
        N,
        K,
        x.stride(0),
        weight_nk.stride(0),
        out.stride(0),
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=4,
        num_stages=4,
    )
    return out
