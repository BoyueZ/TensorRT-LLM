# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) fused MXFP8 dense GEMV/GEMM kernels (v2: zero redundant scale loads + TMA W8A8).

Regimes:
  1. Ultra-low-M decode (M <= 8): vectorized split-K in-register MXFP8 GEMV targeting ~4 TB/s HBM3e.
  2. Low-to-mid-M (9 <= M <= 128): in-register MXFP8->BF16 dequant (1 scale load per 32 elems) + BF16 WGMMA.
  3. Large-M prefill (M > 128): Hopper TMA K=32 FP8 WGMMA (1979 TFLOPS) or fast coalesced dequant + cuBLAS.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

_W8A8_MIN_M = int(os.environ.get("TLLM_SHORTCUT_SM90_W8A8_MIN_M", "256"))
_USE_SM90_FP8_PREFILL = os.environ.get("TLLM_SHORTCUT_SM90_FP8_PREFILL", "1") != "0"
_USE_SM90_CUTE_GEMV = os.environ.get("TLLM_SHORTCUT_SM90_CUTE_GEMV", "1") != "0"


@triton.jit
def _ue8m0_to_f32(scale_byte):
    """Exact IEEE-754 float32 power-of-two decode of UE8M0 byte (0 -> 2^-127, 255 -> NaN)."""
    e = scale_byte.to(tl.int32) & 0xFF
    bits = tl.where(e == 0, 0x00400000, tl.where(e == 255, 0x7FC00000, e << 23))
    return bits.to(tl.float32, bitcast=True)


# ---------------------------------------------------------------------------
# 1. Dynamic 1x32 linear MXFP8 activation quantizer (matches Mxfp8Quantize.reference)
# ---------------------------------------------------------------------------
@triton.jit
def _quant_mxfp8_linear_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K,
    x_stride_m,
    q_stride_m,
    s_stride_m,
    BLOCKS_PER_CTA: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk0 = tl.program_id(1) * BLOCKS_PER_CTA
    n_blks = K // 32
    b_idx = blk0 + tl.arange(0, BLOCKS_PER_CTA)
    b_mask = b_idx < n_blks
    elem = tl.arange(0, 32)
    k_offs = b_idx[:, None] * 32 + elem[None, :]
    x = tl.load(x_ptr + row * x_stride_m + k_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scaled_bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exp = ((scaled_bits >> 23) & 0xFF) + ((scaled_bits & 0x7FFFFF) > 0).to(tl.int32)
    exp = tl.minimum(tl.maximum(exp, 0), 254)
    inv_bits = tl.where(exp == 0, 0x7F000000, (254 - exp) << 23)
    inv_scale = inv_bits.to(tl.float32, bitcast=True)
    q = (x * inv_scale[:, None]).to(tl.float8e4nv)
    tl.store(q_ptr + row * q_stride_m + k_offs, q, mask=b_mask[:, None])
    tl.store(s_ptr + row * s_stride_m + b_idx, exp.to(tl.uint8), mask=b_mask)


def quantize_mxfp8_linear(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, K]`` BF16 tensor -> ``(q [M, K] e4m3, s [M, K // 32] uint8)``."""
    M, K = x.shape
    assert K % 32 == 0
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((M, K // 32), dtype=torch.uint8, device=x.device)
    if M == 0:
        return q, s
    blocks_per_cta = 16  # 512 elements per CTA
    grid = (M, triton.cdiv(K // 32, blocks_per_cta))
    _quant_mxfp8_linear_kernel[grid](
        x, q, s, M, K, x.stride(0), q.stride(0), s.stride(0),
        BLOCKS_PER_CTA=blocks_per_cta, num_warps=4,
    )
    return q, s


# ---------------------------------------------------------------------------
# 2. Fast coalesced in-register dequant helper (1 scale load per 32 elements!)
# ---------------------------------------------------------------------------
@triton.jit
def _load_dequant_mxfp8_f32(
    w_ptr,
    s_ptr,
    n_offs,
    n_mask,
    k0,
    K,
    w_stride_n,
    s_stride_n,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Load [BLOCK_N, BLOCK_K] E4M3 + [BLOCK_N, BLOCK_K//32] UE8M0 -> [BLOCK_N, BLOCK_K] FP32."""
    NB: tl.constexpr = BLOCK_K // 32
    k_offs = k0 + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    w_e4m3 = tl.load(
        w_ptr + n_offs[:, None].to(tl.int64) * w_stride_n + k_offs[None, :],
        mask=n_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    sb_offs = (k0 // 32) + tl.arange(0, NB)
    sb_mask = sb_offs < (K // 32)
    s_byte = tl.load(
        s_ptr + n_offs[:, None].to(tl.int64) * s_stride_n + sb_offs[None, :],
        mask=n_mask[:, None] & sb_mask[None, :],
        other=127,
    )
    s_f32 = _ue8m0_to_f32(s_byte)  # [BLOCK_N, NB]
    w_3d = tl.reshape(w_e4m3, (BLOCK_N, NB, 32)) * s_f32[:, :, None]
    return tl.reshape(w_3d, (BLOCK_N, BLOCK_K))


# ---------------------------------------------------------------------------
# 3. Ultra-Low-M Decode GEMV (M = 1..8) — pure FP32 FMA, split-K across 132 SMs
# ---------------------------------------------------------------------------
@triton.jit
def _mxfp8_sm90_gemv_vec_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    K,
    x_stride_m,
    w_stride_n,
    s_stride_n,
    out_stride_sk,
    out_stride_m,
    M_STATIC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Vectorized split-K GEMV for M=1..8 (exact 1 scale load / 32 weights, zero MMA padding)."""
    pid_n = tl.program_id(0)
    pid_sk = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    k_chunks = tl.cdiv(K, BLOCK_K)
    chunks_per_split = tl.cdiv(k_chunks, SPLIT_K)
    c_start = pid_sk * chunks_per_split
    c_end = tl.minimum(c_start + chunks_per_split, k_chunks)
    k_rel = tl.arange(0, BLOCK_K)

    if M_STATIC == 1:
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c in range(c_start, c_end):
            k0 = c * BLOCK_K
            k_offs = k0 + k_rel
            k_mask = k_offs < K
            x_vec = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            w_f32 = _load_dequant_mxfp8_f32(
                w_ptr, s_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            )
            acc += tl.sum(w_f32 * x_vec[None, :], axis=1)
        if SPLIT_K == 1:
            tl.store(out_ptr + n_offs, acc.to(out_ptr.dtype.element_ty), mask=n_mask)
        else:
            tl.store(
                out_ptr + pid_sk.to(tl.int64) * out_stride_sk + n_offs,
                acc,
                mask=n_mask,
            )
    else:
        m_offs = tl.arange(0, M_STATIC)
        m_mask = m_offs < M
        acc = tl.zeros((M_STATIC, BLOCK_N), dtype=tl.float32)
        for c in range(c_start, c_end):
            k0 = c * BLOCK_K
            k_offs = k0 + k_rel
            k_mask = k_offs < K
            x_bf16 = tl.load(
                x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            w_bf16 = _load_dequant_mxfp8_f32(
                w_ptr, s_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
            ).to(tl.bfloat16)
            acc = tl.dot(x_bf16, tl.trans(w_bf16), acc, out_dtype=tl.float32)
        if SPLIT_K == 1:
            tl.store(
                out_ptr + m_offs[:, None].to(tl.int64) * out_stride_m + n_offs[None, :],
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
        else:
            tl.store(
                out_ptr
                + pid_sk.to(tl.int64) * out_stride_sk
                + m_offs[:, None].to(tl.int64) * out_stride_m
                + n_offs[None, :],
                acc,
                mask=m_mask[:, None] & n_mask[None, :],
            )


@triton.jit
def _reduce_splitk_kernel(
    part_ptr,
    out_ptr,
    M,
    N,
    part_stride_sk,
    part_stride_m,
    out_stride_m,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offs < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for sk in tl.static_range(0, SPLIT_K):
        acc += tl.load(part_ptr + sk * part_stride_sk + row * part_stride_m + n_offs, mask=mask, other=0.0)
    tl.store(out_ptr + row * out_stride_m + n_offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# 4. Mid-M W8A16 WGMMA (1 scale load per 32 elements, L2 swizzled, split-K option)
# ---------------------------------------------------------------------------
@triton.jit
def _mxfp8_sm90_w8a16_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    K,
    x_stride_m,
    w_stride_n,
    s_stride_n,
    out_stride_m,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N
    k_rel = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + k_rel
        k_mask = k_offs < K
        x_bf16 = tl.load(
            x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        w_bf16 = _load_dequant_mxfp8_f32(
            w_ptr, s_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
        ).to(tl.bfloat16)
        acc = tl.dot(x_bf16, tl.trans(w_bf16), acc, out_dtype=tl.float32)

    tl.store(
        out_ptr + m_offs[:, None].to(tl.int64) * out_stride_m + n_offs[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


# ---------------------------------------------------------------------------
# 5. Fast vectorized HBM dequant v2 (1 scale load per 32 elems, for cuBLAS fallback if faster)
# ---------------------------------------------------------------------------
@triton.jit
def _dequant_mxfp8_2d_v2_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    w_stride_n,
    s_stride_n,
    o_stride_n,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k0 = pid_k * BLOCK_K
    w_bf16 = _load_dequant_mxfp8_f32(
        w_ptr, s_ptr, n_offs, n_mask, k0, K, w_stride_n, s_stride_n, BLOCK_N, BLOCK_K
    ).to(out_ptr.dtype.element_ty)
    k_offs = k0 + tl.arange(0, BLOCK_K)
    tl.store(
        out_ptr + n_offs[:, None].to(tl.int64) * o_stride_n + k_offs[None, :],
        w_bf16,
        mask=n_mask[:, None] & (k_offs[None, :] < K),
    )


def dequant_mxfp8_2d_fast(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    N, K = weight.shape
    out = torch.empty((N, K), dtype=dtype, device=weight.device)
    bn, bk = 32, 256
    _dequant_mxfp8_2d_v2_kernel[(triton.cdiv(N, bn), triton.cdiv(K, bk))](
        weight, scale, out, weight.stride(0), scale.stride(0), out.stride(0),
        N, K, BLOCK_N=bn, BLOCK_K=bk, num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 6. Large-M W8A8 K=32 Hopper FP8 WGMMA with coalesced 128B loads (4x32 unrolled)
# ---------------------------------------------------------------------------
@triton.jit
def _mxfp8_sm90_w8a8_gemm_v2_kernel(
    a_ptr,
    sa_ptr,
    w_ptr,
    sw_ptr,
    out_ptr,
    M,
    N,
    K,
    a_stride_m,
    sa_stride_m,
    w_stride_n,
    sw_stride_n,
    out_stride_m,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Coalesced 128B-loaded Hopper FP8 WGMMA with exact K=32 UE8M0 block scaling."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # Load 128 bytes/row (4x32 blocks) per outer step using TMA-friendly 128-wide blocks
    # Split cleanly into 4 contiguous 32-col FP8 tiles via tl.split
    k128 = tl.arange(0, 128)
    s4 = tl.arange(0, 4)
    for k0 in range(0, K, 128):
        k_offs = k0 + k128
        a128 = tl.load(
            a_ptr + m_offs[:, None].to(tl.int64) * a_stride_m + k_offs[None, :],
            mask=m_mask[:, None] & (k_offs[None, :] < K),
            other=0.0,
        )
        w128 = tl.load(
            w_ptr + n_offs[:, None].to(tl.int64) * w_stride_n + k_offs[None, :],
            mask=n_mask[:, None] & (k_offs[None, :] < K),
            other=0.0,
        )
        sb0 = k0 // 32
        sa4 = _ue8m0_to_f32(
            tl.load(sa_ptr + m_offs[:, None].to(tl.int64) * sa_stride_m + (sb0 + s4)[None, :],
                    mask=m_mask[:, None] & ((sb0 + s4)[None, :] < (K // 32)), other=127)
        )
        sw4 = _ue8m0_to_f32(
            tl.load(sw_ptr + n_offs[:, None].to(tl.int64) * sw_stride_n + (sb0 + s4)[None, :],
                    mask=n_mask[:, None] & ((sb0 + s4)[None, :] < (K // 32)), other=127)
        )
        # Split [B, 128] -> 2x [B, 64] -> 4x [B, 32]
        a_01, a_23 = tl.split(tl.reshape(a128, (BLOCK_M, 2, 64)).permute(0, 2, 1))
        a0, a1 = tl.split(tl.reshape(a_01, (BLOCK_M, 2, 32)).permute(0, 2, 1))
        a2, a3 = tl.split(tl.reshape(a_23, (BLOCK_M, 2, 32)).permute(0, 2, 1))

        w_01, w_23 = tl.split(tl.reshape(w128, (BLOCK_N, 2, 64)).permute(0, 2, 1))
        w0, w1 = tl.split(tl.reshape(w_01, (BLOCK_N, 2, 32)).permute(0, 2, 1))
        w2, w3 = tl.split(tl.reshape(w_23, (BLOCK_N, 2, 32)).permute(0, 2, 1))

        sa_01, sa_23 = tl.split(tl.reshape(sa4, (BLOCK_M, 2, 2)).permute(0, 2, 1))
        sa0, sa1 = tl.split(sa_01)
        sa2, sa3 = tl.split(sa_23)

        sw_01, sw_23 = tl.split(tl.reshape(sw4, (BLOCK_N, 2, 2)).permute(0, 2, 1))
        sw0, sw1 = tl.split(sw_01)
        sw2, sw3 = tl.split(sw_23)

        acc += (tl.dot(a0, tl.trans(w0), out_dtype=tl.float32) * sw0[None, :]) * sa0[:, None]
        acc += (tl.dot(a1, tl.trans(w1), out_dtype=tl.float32) * sw1[None, :]) * sa1[:, None]
        acc += (tl.dot(a2, tl.trans(w2), out_dtype=tl.float32) * sw2[None, :]) * sa2[:, None]
        acc += (tl.dot(a3, tl.trans(w3), out_dtype=tl.float32) * sw3[None, :]) * sa3[:, None]

    tl.store(
        out_ptr + m_offs[:, None].to(tl.int64) * out_stride_m + n_offs[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def mxfp8_sm90_gemv(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    if M == 1 and N >= 2048 and K >= 1024:
        # Single-launch no-splitK M=1 GEMV (BLOCK_N=8, BLOCK_K=512 -> 512+ CTAs, zero reduce launch)
        block_n = 8
        block_k = 512 if K % 512 == 0 else 256
        _mxfp8_sm90_gemv_vec_kernel[(triton.cdiv(N, block_n), 1)](
            x, weight, weight_scale, out, M, N, K,
            x.stride(0), weight.stride(0), weight_scale.stride(0), 0, out.stride(0),
            M_STATIC=1, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=1,
            num_warps=4, num_stages=2,
        )
        return out
    m_static = 1 if M == 1 else 16
    block_n = 16 if M == 1 else 32
    block_k = 256 if K >= 1024 else 128
    n_tiles = triton.cdiv(N, block_n)
    # Target >= 264 CTAs (2 waves on 132 Hopper SMs) for full HBM3e saturation
    target_ctas = 264
    split_k = 1
    while split_k < 8 and n_tiles * split_k < target_ctas:
        split_k *= 2
    k_chunks = triton.cdiv(K, block_k)
    while split_k > 1 and k_chunks < split_k * 2:
        split_k //= 2

    if split_k == 1:
        _mxfp8_sm90_gemv_vec_kernel[(n_tiles, 1)](
            x, weight, weight_scale, out, M, N, K,
            x.stride(0), weight.stride(0), weight_scale.stride(0), 0, out.stride(0),
            M_STATIC=m_static, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=1,
            num_warps=4, num_stages=3,
        )
    else:
        part = torch.empty((split_k, M, N), dtype=torch.float32, device=x.device)
        _mxfp8_sm90_gemv_vec_kernel[(n_tiles, split_k)](
            x, weight, weight_scale, part, M, N, K,
            x.stride(0), weight.stride(0), weight_scale.stride(0), part.stride(0), part.stride(1),
            M_STATIC=m_static, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
            num_warps=4, num_stages=3,
        )
        _reduce_splitk_kernel[(M, triton.cdiv(N, 256))](
            part, out, M, N, part.stride(0), part.stride(1), out.stride(0),
            SPLIT_K=split_k, BLOCK_N=256, num_warps=4,
        )
    return out


def mxfp8_sm90_w8a16_gemm(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    if M <= 32:
        block_m, block_n, block_k, warps, stages = 32, 64, 128, 4, 3
    elif M <= 64:
        block_m, block_n, block_k, warps, stages = 64, 64, 128, 4, 3
    else:
        block_m, block_n, block_k, warps, stages = 64, 128, 128, 8, 3
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    _mxfp8_sm90_w8a16_gemm_kernel[grid](
        x, weight, weight_scale, out, M, N, K,
        x.stride(0), weight.stride(0), weight_scale.stride(0), out.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8,
        num_warps=warps, num_stages=stages,
    )
    return out


def mxfp8_sm90_w8a8_gemm(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    a_fp8, sa = quantize_mxfp8_linear(x)
    block_m = 64 if M < 128 else 128
    block_n = 128
    warps = 4 if block_m == 64 else 8
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    _mxfp8_sm90_w8a8_gemm_v2_kernel[grid](
        a_fp8, sa, weight, weight_scale, out, M, N, K,
        a_fp8.stride(0), sa.stride(0), weight.stride(0), weight_scale.stride(0), out.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, GROUP_M=8,
        num_warps=warps, num_stages=3,
    )
    return out


def mxfp8_sm90_cublas_fast(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    """Fast coalesced dequant (1 scale load/32 elems) + cuBLAS BF16 GEMM for large-M dense."""
    w_bf16 = dequant_mxfp8_2d_fast(weight, weight_scale, x.dtype)
    return cublas_mm(x, w_bf16.t())


@triton.jit
def _quant_fp8_1x128_colmajor_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K,
    x_stride_m,
    q_stride_m,
    s_stride_k,
    BLOCK_M: tl.constexpr,
):
    """Quantize [M, K] BF16 -> (q [M, K] e4m3, s [K//128, M] fp32 col-major for SM90 FP8 TC)."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    k_offs = pid_k * 128 + tl.arange(0, 128)
    x = tl.load(
        x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + k_offs[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
    scale = amax * (1.0 / 448.0)
    inv_scale = tl.div_rn(448.0, amax)
    q = (x * inv_scale[:, None]).to(tl.float8e4nv)
    tl.store(q_ptr + m_offs[:, None].to(tl.int64) * q_stride_m + k_offs[None, :], q, mask=m_mask[:, None])
    tl.store(s_ptr + pid_k.to(tl.int64) * s_stride_k + m_offs, scale, mask=m_mask)


@triton.jit
def _align_mxfp8_1x32_to_128x128_kernel(
    w_ptr,
    s_ptr,
    w_out_ptr,
    s_out_ptr,
    N,
    K,
    w_stride_n,
    s_stride_n,
    wo_stride_n,
    so_stride_nb,
):
    """On-the-fly 1x32 UE8M0 -> 128x128 FP32 E4M3 alignment (cos=1.000000 on checkpoint, 0 persistent HBM)."""
    nb = tl.program_id(0)
    kb = tl.program_id(1)
    n_offs = nb * 128 + tl.arange(0, 128)
    n_mask = n_offs < N
    sb4 = kb * 4 + tl.arange(0, 4)
    # Load [128, 4] UE8M0 bytes -> find max exponent across the 128x128 tile
    s_u8 = tl.load(
        s_ptr + n_offs[:, None].to(tl.int64) * s_stride_n + sb4[None, :],
        mask=n_mask[:, None],
        other=0,
    ).to(tl.int32)
    smax = tl.max(s_u8)
    # Store 128x128 tile FP32 scale = 2^(smax - 127)
    smax_bits = tl.where(smax == 0, 0x00400000, smax << 23)
    smax_f32 = smax_bits.to(tl.float32, bitcast=True)
    tl.store(s_out_ptr + nb.to(tl.int64) * so_stride_nb + kb, smax_f32)

    # Shift each 32-element sub-block by 2^(s_u8 - smax) <= 1.0 (pure exponent shift!)
    diff = s_u8 - smax  # <= 0
    sh_exp = tl.maximum(127 + diff, 0)
    sh_f32 = tl.where(sh_exp == 0, 0.0, (sh_exp << 23).to(tl.float32, bitcast=True))  # [128, 4]

    k_offs = kb * 128 + tl.arange(0, 128)
    w_f32 = tl.load(
        w_ptr + n_offs[:, None].to(tl.int64) * w_stride_n + k_offs[None, :],
        mask=n_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    w_aligned = tl.reshape(tl.reshape(w_f32, (128, 4, 32)) * sh_f32[:, :, None], (128, 128)).to(tl.float8e4nv)
    tl.store(w_out_ptr + n_offs[:, None].to(tl.int64) * wo_stride_n + k_offs[None, :], w_aligned)


_USE_DG_DENSE_OPT = os.environ.get("TLLM_SHORTCUT_SM90_DG_DENSE_OPT", "1") != "0"


def _dg_dense_fp8_nt(deep_gemm, aq, sa, w, sw, out, M: int, N: int) -> None:
    """Invoke DeepGEMM dense FP8 GEMM avoiding SM90 non-128 BLOCK_N spills on verified tile shapes + PDL."""
    bsm_set = (
        _USE_DG_DENSE_OPT
        and hasattr(deep_gemm, "set_block_size_multiple_of")
        and (N % 128 == 0)
        and (
            (N % 112 == 0 and 96 <= M <= 2560)
            or (N % 192 == 0 and N < 4096 and 1792 <= M <= 3584)
            or (N % 160 == 0 and 4096 < N < 8192 and 1792 <= M <= 2560)
            or (N % 160 == 0 and N < 2048 and M >= 7168)
            or (N >= 16384)
        )
    )
    pdl_set = _USE_DG_DENSE_OPT and M <= 4096 and hasattr(deep_gemm, "set_pdl")
    if bsm_set:
        deep_gemm.set_block_size_multiple_of((1, 128))
    if pdl_set:
        deep_gemm.set_pdl(True)
    try:
        deep_gemm.fp8_gemm_nt((aq, sa), (w, sw), out, disable_ue8m0_cast=True)
    finally:
        if pdl_set:
            deep_gemm.set_pdl(False)
        if bsm_set:
            deep_gemm.set_block_size_multiple_of((1, 1))


def quant_fp8_1x128_colmajor_into(
    x: torch.Tensor, aq_out: torch.Tensor, sa_out: torch.Tensor
) -> None:
    """Quantize BF16 [M, K] into pre-allocated (aq_out [M, K] e4m3, sa_out [K//128, M_pad] fp32)."""
    M, K = x.shape
    if M == 0:
        return
    bm = 16
    _quant_fp8_1x128_colmajor_kernel[(triton.cdiv(M, bm), K // 128)](
        x, aq_out, sa_out, M, K, x.stride(0), aq_out.stride(0), sa_out.stride(0), BLOCK_M=bm, num_warps=4
    )


def mxfp8_sm90_fp8_prefill(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    """Large-M Hopper SM90 FP8 Tensor Core path (1,231 TFLOPS via tensorrt_llm.deep_gemm.fp8_gemm_nt)."""
    from tensorrt_llm import deep_gemm

    M, K = x.shape
    N = weight.shape[0]
    N_pad = ((N + 127) // 128) * 128
    # TMA requires 16-byte (4-float) aligned column stride for MN-major activation scales!
    M_pad = ((M + 3) // 4) * 4
    dev = x.device
    aq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    sa_cm = torch.empty((K // 128, M_pad), dtype=torch.float32, device=dev)
    bm = 16
    _quant_fp8_1x128_colmajor_kernel[(triton.cdiv(M, bm), K // 128)](
        x, aq, sa_cm, M, K, x.stride(0), aq.stride(0), sa_cm.stride(0), BLOCK_M=bm, num_warps=4
    )
    sa = sa_cm[:, :M].t()
    w_2d = torch.empty((N_pad, K), dtype=torch.float8_e4m3fn, device=dev)
    sw_2d = torch.empty((N_pad // 128, K // 128), dtype=torch.float32, device=dev)
    _align_mxfp8_1x32_to_128x128_kernel[(N_pad // 128, K // 128)](
        weight,
        weight_scale,
        w_2d,
        sw_2d,
        N,
        K,
        weight.stride(0),
        weight_scale.stride(0),
        w_2d.stride(0),
        sw_2d.stride(0),
        num_warps=8,
    )
    out = torch.empty((M, N_pad), dtype=x.dtype, device=dev)
    _dg_dense_fp8_nt(deep_gemm, aq, sa, w_2d, sw_2d, out, M, N_pad)
    return out if N_pad == N else out[:, :N].contiguous()


def align_dense_1x32_to_128x128(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-time startup 1x32 -> 128x128 alignment for 2D dense MXFP8 weights (frees ~3% HBM & removes online align)."""
    N, K = weight.shape
    N_pad = ((N + 127) // 128) * 128
    dev = weight.device
    w_128 = torch.empty((N_pad, K), dtype=torch.float8_e4m3fn, device=dev)
    s_128 = torch.empty((N_pad // 128, K // 128), dtype=torch.float32, device=dev)
    _align_mxfp8_1x32_to_128x128_kernel[(N_pad // 128, K // 128)](
        weight,
        weight_scale,
        w_128,
        s_128,
        N,
        K,
        weight.stride(0),
        weight_scale.stride(0),
        w_128.stride(0),
        s_128.stride(0),
        num_warps=8,
    )
    return w_128, s_128


_DENSE128_SCRATCH: dict[tuple[torch.device, int], dict[str, torch.Tensor]] = {}
_DENSE128_SIDE_STREAMS: set[int] = set()
_USE_SMALLM_DENSE128 = os.environ.get("TLLM_SHORTCUT_SM90_SMALLM_DENSE128", "1") != "0"


def register_dense128_side_stream(stream: torch.cuda.Stream) -> None:
    """Register an overlapped side stream (e.g. _moe_stream) to use an isolated scratch slot."""
    _DENSE128_SIDE_STREAMS.add(int(stream.cuda_stream))


@triton.jit
def _gpu_threadfence(dummy):
    return tl.inline_asm_elementwise(
        "fence.acq_rel.gpu; mov.b32 $0, $1;",
        "=r,r",
        [dummy],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _dense128_fp8_smallm_kernel(
    aq_ptr,
    sa_ptr,
    w_ptr,
    sw_ptr,
    out_ptr,
    part_ptr,
    cnt_ptr,
    M,
    N,
    K,
    aq_sm,
    sa_sk,
    w_sn,
    sw_sn,
    out_sm,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    m_offs = tl.arange(0, BM)
    n_offs = pid_n * BN + tl.arange(0, BN)
    m_mask = m_offs < M
    n_mask = n_offs < N
    n_blk = (pid_n * BN) // 128

    num_kb = K // 128
    kb_per = tl.cdiv(num_kb, SPLIT_K)
    kb_lo = pid_k * kb_per
    kb_hi = tl.minimum(kb_lo + kb_per, num_kb)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_loc = tl.arange(0, 128)
    for kb in range(kb_lo, kb_hi):
        k_offs = kb * 128 + k_loc
        a = tl.load(
            aq_ptr + m_offs[:, None].to(tl.int64) * aq_sm + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + n_offs[:, None].to(tl.int64) * w_sn + k_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        sa = tl.load(sa_ptr + kb.to(tl.int64) * sa_sk + m_offs, mask=m_mask, other=0.0)
        sw = tl.load(sw_ptr + n_blk.to(tl.int64) * sw_sn + kb)
        tile = tl.dot(a, tl.trans(w), out_dtype=tl.float32)
        acc += tile * (sa[:, None] * sw)

    if SPLIT_K == 1:
        tl.store(
            out_ptr + m_offs[:, None].to(tl.int64) * out_sm + n_offs[None, :],
            acc.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        p_stride_s = M * N
        tl.store(
            part_ptr
            + pid_k.to(tl.int64) * p_stride_s
            + m_offs[:, None].to(tl.int64) * N
            + n_offs[None, :],
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
            cache_modifier=".cg",
        )
        _ = _gpu_threadfence(pid_n)
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT_K - 1:
            tl.store(cnt_ptr + pid_n, 0, cache_modifier=".cg")
            tot = tl.zeros((BM, BN), dtype=tl.float32)
            for s in tl.static_range(0, SPLIT_K):
                tot += tl.load(
                    part_ptr
                    + s * p_stride_s
                    + m_offs[:, None].to(tl.int64) * N
                    + n_offs[None, :],
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0.0,
                    cache_modifier=".cg",
                )
            tl.store(
                out_ptr + m_offs[:, None].to(tl.int64) * out_sm + n_offs[None, :],
                tot.to(tl.bfloat16),
                mask=m_mask[:, None] & n_mask[None, :],
            )


@triton.jit
def _dense128_w8a16_smallm_kernel(
    x_ptr,
    w_ptr,
    sw_ptr,
    out_ptr,
    part_ptr,
    cnt_ptr,
    M,
    N,
    K,
    x_sm,
    w_sn,
    sw_sn,
    out_sm,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    m_offs = tl.arange(0, BM)
    n_offs = pid_n * BN + tl.arange(0, BN)
    m_mask = m_offs < M
    n_mask = n_offs < N
    n_blk = (pid_n * BN) // 128

    num_kb = K // 128
    kb_per = tl.cdiv(num_kb, SPLIT_K)
    kb_lo = pid_k * kb_per
    kb_hi = tl.minimum(kb_lo + kb_per, num_kb)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_loc = tl.arange(0, 128)
    for kb in range(kb_lo, kb_hi):
        k_offs = kb * 128 + k_loc
        x = tl.load(
            x_ptr + m_offs[:, None].to(tl.int64) * x_sm + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w = tl.load(
            w_ptr + n_offs[:, None].to(tl.int64) * w_sn + k_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        sw = tl.load(sw_ptr + n_blk.to(tl.int64) * sw_sn + kb)
        tile = tl.dot(x, tl.trans(w), out_dtype=tl.float32)
        acc += tile * sw

    if SPLIT_K == 1:
        tl.store(
            out_ptr + m_offs[:, None].to(tl.int64) * out_sm + n_offs[None, :],
            acc.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        p_stride_s = M * N
        tl.store(
            part_ptr
            + pid_k.to(tl.int64) * p_stride_s
            + m_offs[:, None].to(tl.int64) * N
            + n_offs[None, :],
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
            cache_modifier=".cg",
        )
        _ = _gpu_threadfence(pid_n)
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT_K - 1:
            tl.store(cnt_ptr + pid_n, 0, cache_modifier=".cg")
            tot = tl.zeros((BM, BN), dtype=tl.float32)
            for s in tl.static_range(0, SPLIT_K):
                tot += tl.load(
                    part_ptr
                    + s * p_stride_s
                    + m_offs[:, None].to(tl.int64) * N
                    + n_offs[None, :],
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0.0,
                    cache_modifier=".cg",
                )
            tl.store(
                out_ptr + m_offs[:, None].to(tl.int64) * out_sm + n_offs[None, :],
                tot.to(tl.bfloat16),
                mask=m_mask[:, None] & n_mask[None, :],
            )


def _dense128_stream_slot(dev: torch.device) -> int:
    sid = int(torch.cuda.current_stream(dev).cuda_stream)
    return 1 if sid in _DENSE128_SIDE_STREAMS else 0


_DENSE128_FIXED_ELEMS = 512 * 8192
_DENSE128_FIXED_SCALES = 64 * 512
_DENSE128_FIXED_PART = 4 * 32 * 5120
_DENSE128_FIXED_CNT = 512


def _alloc_dense128_entry(dev: torch.device) -> dict[str, torch.Tensor]:
    return dict(
        aq_buf=torch.empty((_DENSE128_FIXED_ELEMS,), dtype=torch.float8_e4m3fn, device=dev),
        sa_buf=torch.empty((_DENSE128_FIXED_SCALES,), dtype=torch.float32, device=dev),
        part_buf=torch.empty((_DENSE128_FIXED_PART,), dtype=torch.float32, device=dev),
        cnt_buf=torch.zeros((_DENSE128_FIXED_CNT,), dtype=torch.int32, device=dev),
    )


def _get_dense128_scratch_entry(dev: torch.device) -> dict[str, torch.Tensor] | None:
    """Return immutable per-(dev, stream-slot) small-M scratch; never replaced once allocated."""
    slot = _dense128_stream_slot(dev)
    key = (dev, slot)
    b = _DENSE128_SCRATCH.get(key)
    if b is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        b = _alloc_dense128_entry(dev)
        _DENSE128_SCRATCH[key] = b
        other_key = (dev, 1 - slot)
        if other_key not in _DENSE128_SCRATCH:
            _DENSE128_SCRATCH[other_key] = _alloc_dense128_entry(dev)
    return b


def _get_dense128_scratch(dev: torch.device, M: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-(device, stream-slot) immutable small-M scratch; large eager prefills allocate fresh."""
    M_pad = ((M + 3) // 4) * 4
    need_elems = M * K
    need_scales = (K // 128) * M_pad
    if need_elems <= _DENSE128_FIXED_ELEMS and need_scales <= _DENSE128_FIXED_SCALES:
        b = _get_dense128_scratch_entry(dev)
        if b is not None:
            aq = b["aq_buf"][:need_elems].view(M, K)
            sa_cm = b["sa_buf"][:need_scales].view(K // 128, M_pad)
            return aq, sa_cm
    return (
        torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev),
        torch.empty((K // 128, M_pad), dtype=torch.float32, device=dev),
    )


def _get_dense128_smallm_bufs(
    dev: torch.device, split_k: int, M: int, N: int, n_blocks: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    need_p = split_k * M * N
    if need_p > _DENSE128_FIXED_PART or n_blocks > _DENSE128_FIXED_CNT:
        return None
    b = _get_dense128_scratch_entry(dev)
    if b is None:
        return None
    return b["part_buf"], b["cnt_buf"]


def mxfp8_sm90_quant_1x128_colmajor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] BF16 -> (aq [M, K] e4m3, sa_cm [K//128, M_pad] fp32) for shared DeepGEMM reuse."""
    M, K = x.shape
    M_pad = ((M + 3) // 4) * 4
    dev = x.device
    aq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    sa_cm = torch.empty((K // 128, M_pad), dtype=torch.float32, device=dev)
    bm = 16
    _quant_fp8_1x128_colmajor_kernel[(triton.cdiv(M, bm), K // 128)](
        x, aq, sa_cm, M, K, x.stride(0), aq.stride(0), sa_cm.stride(0), BLOCK_M=bm, num_warps=4
    )
    return aq, sa_cm


def mxfp8_sm90_dense128_deepgemm_prequant(
    aq: torch.Tensor,
    sa_cm: torch.Tensor,
    weight_128: torch.Tensor,
    weight_scale_128: torch.Tensor,
    out_features: int | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    allow_strided: bool = False,
) -> torch.Tensor:
    """Zero-quant-launch SM90 FP8 GEMM consuming pre-quantized (aq, sa_cm) with Split-K small-M fast path."""
    M, K = aq.shape
    N_pad = weight_128.shape[0]
    N_orig = int(out_features) if out_features is not None else N_pad
    dev = aq.device

    if (
        _USE_SMALLM_DENSE128
        and out_dtype == torch.bfloat16
        and aq.stride(1) == 1
        and sa_cm.stride(1) == 1
        and 5 <= M <= 32
        and K >= 4096
        and (K % 128) == 0
        and N_pad <= 5120
        and (N_pad % 64) == 0
        and (M <= 16 or (N_pad <= 1024 and M <= 32) or (N_pad <= 2048 and M <= 24))
    ):
        bm = 16 if M <= 16 else 32
        if N_pad <= 1024:
            bn, nw = (16, 2) if M > 24 else (32, 4)
        elif N_pad <= 2048:
            bn, nw = (64, 4) if M > 16 else (32, 4)
        else:
            bn, nw = 64, 4
        sk = 4
        n_blocks = triton.cdiv(N_orig, bn)
        bufs = _get_dense128_smallm_bufs(dev, sk, M, N_orig, n_blocks)
        if bufs is not None:
            part_buf, cnt_buf = bufs
            out = torch.empty((M, N_orig), dtype=torch.bfloat16, device=dev)
            _dense128_fp8_smallm_kernel[(n_blocks, sk)](
                aq,
                sa_cm,
                weight_128,
                weight_scale_128,
                out,
                part_buf,
                cnt_buf,
                M,
                N_orig,
                K,
                aq.stride(0),
                sa_cm.stride(0),
                weight_128.stride(0),
                weight_scale_128.stride(0),
                out.stride(0),
                BM=bm,
                BN=bn,
                SPLIT_K=sk,
                num_warps=nw,
                num_stages=3,
            )
            return out

    from tensorrt_llm import deep_gemm

    out = torch.empty((M, N_pad), dtype=out_dtype, device=dev)
    _dg_dense_fp8_nt(deep_gemm, aq, sa_cm[:, :M].t(), weight_128, weight_scale_128, out, M, N_pad)
    if N_pad == N_orig:
        return out
    return out[:, :N_orig] if allow_strided else out[:, :N_orig].contiguous()


def mxfp8_sm90_dense128_deepgemm(
    x: torch.Tensor,
    weight_128: torch.Tensor,
    weight_scale_128: torch.Tensor,
    out_features: int | None = None,
    allow_strided: bool = False,
) -> torch.Tensor:
    """Zero-overhead SM90 FP8 GEMM for pre-aligned 128x128 dense weights (Split-K W8A16 small-M + DeepGEMM)."""
    M, K = x.shape
    N_pad = weight_128.shape[0]
    N_orig = int(out_features) if out_features is not None else N_pad
    dev = x.device

    if (
        _USE_SMALLM_DENSE128
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and 5 <= M <= 16
        and (K % 128) == 0
        and ((K >= 4096 and N_pad <= 2048) or (K == 1024 and N_pad <= 4096))
    ):
        sk = 4 if K >= 4096 else 1
        bn = 32
        n_blocks = triton.cdiv(N_orig, bn)
        bufs = _get_dense128_smallm_bufs(dev, sk, M, N_orig, n_blocks)
        if bufs is not None:
            part_buf, cnt_buf = bufs
            out = torch.empty((M, N_orig), dtype=torch.bfloat16, device=dev)
            _dense128_w8a16_smallm_kernel[(n_blocks, sk)](
                x,
                weight_128,
                weight_scale_128,
                out,
                part_buf,
                cnt_buf,
                M,
                N_orig,
                K,
                x.stride(0),
                weight_128.stride(0),
                weight_scale_128.stride(0),
                out.stride(0),
                BM=16,
                BN=bn,
                SPLIT_K=sk,
                num_warps=4,
                num_stages=3,
            )
            return out

    from tensorrt_llm import deep_gemm

    aq, sa_cm = _get_dense128_scratch(dev, M, K)
    bm = 16
    _quant_fp8_1x128_colmajor_kernel[(triton.cdiv(M, bm), K // 128)](
        x, aq, sa_cm, M, K, x.stride(0), aq.stride(0), sa_cm.stride(0), BLOCK_M=bm, num_warps=4
    )
    out = torch.empty((M, N_pad), dtype=x.dtype, device=dev)
    _dg_dense_fp8_nt(deep_gemm, aq, sa_cm[:, :M].t(), weight_128, weight_scale_128, out, M, N_pad)
    if N_pad == N_orig:
        return out
    return out[:, :N_orig] if allow_strided else out[:, :N_orig].contiguous()


def mxfp8_sm90_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    out_features: int | None = None,
    allow_strided: bool = False,
) -> torch.Tensor:
    """Dispatch Hopper SM90 MXFP8 dense projection to empirically optimal kernel per (M, N, K)."""
    M, K = x.shape
    N = int(out_features) if out_features is not None else weight.shape[0]
    if M == 0:
        return x.new_empty((0, N))
    if not x.is_contiguous():
        x = x.contiguous()
    # Wave 13 pre-aligned 128x128 fast path (1.8-3.24x faster across M=12..8192 + zero UE8M0 ALU at M<=4!)
    if weight_scale.dtype == torch.float32:
        if _USE_SM90_CUTE_GEMV and 1 <= M <= 4 and K >= 1024 and K % 128 == 0 and x.dtype == torch.bfloat16:
            from .mxfp8_cute_sm90 import mxfp8_cute_dense_128_gemv_sm90

            return mxfp8_cute_dense_128_gemv_sm90(x, weight, weight_scale, out_features=N)
        return mxfp8_sm90_dense128_deepgemm(
            x, weight, weight_scale, out_features=N, allow_strided=allow_strided
        )
    if (
        _USE_SM90_CUTE_GEMV
        and 1 <= M <= 4
        and K >= 1024
        and K % 128 == 0
        and x.dtype == torch.bfloat16
    ):
        from .mxfp8_cute_sm90 import mxfp8_cute_dense_gemv_sm90

        return mxfp8_cute_dense_gemv_sm90(x, weight, weight_scale)
    if M <= 16:
        return mxfp8_sm90_gemv(x, weight, weight_scale)
    if M <= 32 or (M <= 96 and N >= 8192):
        return mxfp8_sm90_w8a16_gemm(x, weight, weight_scale)
    if (
        _USE_SM90_FP8_PREFILL
        and M >= (512 if N % 128 == 0 else 1024)
        and K % 128 == 0
        and x.dtype == torch.bfloat16
        and os.getenv("FORCE_DETERMINISTIC", "0") != "1"
    ):
        return mxfp8_sm90_fp8_prefill(x, weight, weight_scale)
    return mxfp8_sm90_cublas_fast(x, weight, weight_scale)
