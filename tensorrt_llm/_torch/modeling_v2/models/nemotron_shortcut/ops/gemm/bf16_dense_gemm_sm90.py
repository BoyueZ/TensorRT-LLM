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
_FSK_POOL: dict[tuple[torch.device, int], tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = {}
_FSK_SIDE_STREAMS: set[int] = set()


def register_bf16_fsk_side_stream(stream: torch.cuda.Stream) -> None:
    """Register a concurrent side stream so FSK uses a dedicated scratch slot without races."""
    _FSK_SIDE_STREAMS.add(int(stream.cuda_stream))
    _ensure_fsk_pool(stream.device, 6, 64, 2048)


def can_use_bf16_dense_gemm_sm90(M: int, N: int, K: int) -> bool:
    """Return True iff Flipped-WGMMA SM90 beats cuBLASLt under H200 CUDAGraph."""
    if not _USE_SM90_BF16_DENSE_GEMM or M <= 0 or K < 1024 or (K % 128) != 0:
        return False
    if N >= 16384:
        return M <= 80 and K >= 4096
    if M > 64:
        return M <= 80 and N >= 6144 and 4096 <= K <= 8192
    if N > 8448:
        return K >= 3072
    if N >= 5632:
        return M <= 32 if K >= 12288 else True
    if N >= 4096:
        return K >= 4096 and (M <= 32 or M >= 48)
    if _USE_SM90_BF16_DENSE_FSK and 1024 <= N <= 2048 and K >= 4096 and (N % 64) == 0:
        return M <= 48 if N == 1024 else M <= 32
    return False


@triton.jit
def _bf16_gemm_dual80_sk1_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    xs0,
    ws0,
    os0,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BM1: tl.constexpr,
):
    """Single-weight-read flipped WGMMA for 64 < M <= 80 (tiles 64 + BM1 rows per CTA)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    offs_m0 = tl.arange(0, 64)
    offs_m1 = 64 + tl.arange(0, BM1)
    m0_mask = offs_m0 < M
    m1_mask = offs_m1 < M
    acc0 = tl.zeros((BN, 64), dtype=tl.float32)
    acc1 = tl.zeros((BN, BM1), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        w = tl.load(
            w_ptr + offs_n[:, None].to(tl.int64) * ws0 + offs_k[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        x0 = tl.load(
            x_ptr + offs_m0[:, None].to(tl.int64) * xs0 + offs_k[None, :],
            mask=m0_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        x1 = tl.load(
            x_ptr + offs_m1[:, None].to(tl.int64) * xs0 + offs_k[None, :],
            mask=m1_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc0 = tl.dot(w, tl.trans(x0), acc=acc0, out_dtype=tl.float32)
        acc1 = tl.dot(w, tl.trans(x1), acc=acc1, out_dtype=tl.float32)
    tl.store(
        out_ptr + offs_m0[:, None].to(tl.int64) * os0 + offs_n[None, :],
        tl.trans(acc0).to(tl.bfloat16),
        mask=m0_mask[:, None] & n_mask[None, :],
    )
    tl.store(
        out_ptr + offs_m1[:, None].to(tl.int64) * os0 + offs_n[None, :],
        tl.trans(acc1).to(tl.bfloat16),
        mask=m1_mask[:, None] & n_mask[None, :],
    )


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


def _ensure_fsk_pool(
    dev: torch.device, sk: int, cap_m: int, cap_n: int
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None:
    key = (dev, sk)
    pool = _FSK_POOL.get(key)
    if pool is not None and pool[0][0].shape[1] >= cap_m and pool[0][0].shape[2] >= cap_n:
        return pool
    if torch.cuda.is_current_stream_capturing():
        return None
    cap_tiles = ((cap_m + 15) // 16) * ((cap_n + 63) // 64)
    new_pool = (
        (
            torch.empty((sk, cap_m, cap_n), dtype=torch.float32, device=dev),
            torch.zeros((cap_tiles,), dtype=torch.int32, device=dev),
        ),
        (
            torch.empty((sk, cap_m, cap_n), dtype=torch.float32, device=dev),
            torch.zeros((cap_tiles,), dtype=torch.int32, device=dev),
        ),
    )
    _FSK_POOL[key] = new_pool
    return new_pool


def _get_fsk_scratch(
    dev: torch.device, sk: int, max_m: int, max_n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # Reuse pre-zeroed persistent main/side scratch slots (zero torch.zeros nodes in CUDA Graph!).
    cap_m = max(64, max_m)
    cap_n = max(2048, max_n)
    pool = _ensure_fsk_pool(dev, sk, cap_m, cap_n)
    if pool is None:
        cap_tiles = ((cap_m + 15) // 16) * ((cap_n + 63) // 64)
        return (
            torch.empty((sk, cap_m, cap_n), dtype=torch.float32, device=dev),
            torch.zeros((cap_tiles,), dtype=torch.int32, device=dev),
        )
    sid = int(torch.cuda.current_stream(dev).cuda_stream)
    return pool[1 if sid in _FSK_SIDE_STREAMS else 0]


def bf16_dense_gemm_sm90(x: torch.Tensor, weight_nk: torch.Tensor) -> torch.Tensor:
    """Flipped-WGMMA BF16 dense GEMM for 1 <= M <= 80 on Hopper SM90."""
    if x.stride(1) != 1:
        x = x.contiguous()
    M, K = x.shape
    N = weight_nk.shape[0]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out

    if _USE_SM90_BF16_DENSE_FSK and N <= 2048 and K >= 4096 and (N % 64) == 0:
        bm = 16 if M <= 16 else (32 if M <= 32 else 64)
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

    if 64 < M <= 80 and N >= 6144 and 4096 <= K <= 8192:
        bn, nw = (128, 8) if N > 8448 else (64, 4)
        _bf16_gemm_dual80_sk1_kernel[(triton.cdiv(N, bn),)](
            x,
            weight_nk,
            out,
            M,
            N,
            K,
            x.stride(0),
            weight_nk.stride(0),
            out.stride(0),
            BN=bn,
            BK=128,
            BM1=16,
            num_warps=nw,
            num_stages=4,
        )
        return out

    if N >= 16384:
        if M <= 16:
            bm, bn, nw, ns = 16, 128, 4, 4
        elif M <= 32:
            bm, bn, nw, ns = 32, 128, 4, 4
        elif M <= 64:
            bm, bn, nw, ns = 64, 128, 8, 4
        else:
            bm, bn, nw, ns = 128, 128, 8, 3
    else:
        bm = 16 if M <= 16 else (32 if M <= 32 else 64)
        # Keep <= 132 CTAs on H200 (132*64 = 8448) to avoid the 2-wave occupancy cliff.
        bn = 128 if N > 8448 else 64
        nw, ns = 4, 4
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
        num_warps=nw,
        num_stages=ns,
    )
    return out
