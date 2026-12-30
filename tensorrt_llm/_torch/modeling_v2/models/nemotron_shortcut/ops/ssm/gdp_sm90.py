# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) fused GDP kernels: FLA chunked prefill, 1-launch verify conv, decay/beta & zero-copy decode."""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tensorrt_llm.logger import logger

_CHUNKED_MIN_TOKENS = int(os.environ.get("TLLM_SHORTCUT_SM90_GDP_CHUNK_MIN", "128"))
_USE_FUSED_SOLVE_WY = os.environ.get("TLLM_SHORTCUT_SM90_GDP_FUSED_SOLVE_WY", "1") != "0"


# ---------------------------------------------------------------------------
# 1. Single-launch fused log_decay + exp(log_decay) + sigmoid(beta)
# ---------------------------------------------------------------------------
@triton.jit
def _gdp_decay_beta_kernel(
    time_ptr,
    beta_ptr,
    a_log_ptr,
    dt_bias_ptr,
    log_decay_ptr,
    g_lin_ptr,
    beta_out_ptr,
    T,
    time_stride,
    beta_stride,
    g_clamp,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_T: tl.constexpr,
    H_PAD: tl.constexpr,
    MH_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < T
    h = tl.arange(0, H_PAD)
    h_mask = h < H
    a = tl.exp(tl.load(a_log_ptr + h, mask=h_mask, other=0.0).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + h, mask=h_mask, other=0.0).to(tl.float32)
    tm = tl.load(
        time_ptr + t[:, None].to(tl.int64) * time_stride + h[None, :],
        mask=t_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    z = tm + dt_b[None, :]
    sp = tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))
    ld = tl.maximum(-a[None, :] * sp, -g_clamp)
    gl = tl.exp(ld)
    out_off = t[:, None].to(tl.int64) * H + h[None, :]
    tl.store(log_decay_ptr + out_off, ld, mask=t_mask[:, None] & h_mask[None, :])
    tl.store(g_lin_ptr + out_off, gl, mask=t_mask[:, None] & h_mask[None, :])

    mh = tl.arange(0, MH_PAD)
    mh_mask = mh < (M * H)
    bv = tl.load(
        beta_ptr + t[:, None].to(tl.int64) * beta_stride + mh[None, :],
        mask=t_mask[:, None] & mh_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    bs = tl.div_rn(1.0, 1.0 + libdevice.exp(-bv))
    tl.store(
        beta_out_ptr + t[:, None].to(tl.int64) * (M * H) + mh[None, :],
        bs,
        mask=t_mask[:, None] & mh_mask[None, :],
    )


def fused_decay_beta(
    time: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    g_clamp: float,
    m: int,
    h: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(log_decay [T,H] fp32, exp(log_decay) [T,H] fp32, sigmoid(beta) [T,M,H] bf16)``."""
    T = time.shape[0]
    dev = time.device
    log_decay = torch.empty((T, h), dtype=torch.float32, device=dev)
    g_lin = torch.empty((T, h), dtype=torch.float32, device=dev)
    beta_out = torch.empty((T, m * h), dtype=beta.dtype, device=dev)
    block_t = 16
    _gdp_decay_beta_kernel[(triton.cdiv(T, block_t),)](
        time,
        beta,
        a_log,
        dt_bias,
        log_decay,
        g_lin,
        beta_out,
        T,
        time.stride(0),
        beta.stride(0),
        float(g_clamp),
        H=h,
        M=m,
        BLOCK_T=block_t,
        H_PAD=triton.next_power_of_2(h),
        MH_PAD=triton.next_power_of_2(m * h),
        num_warps=4,
    )
    return log_decay, g_lin, beta_out.view(T, m, h)


# ---------------------------------------------------------------------------
# 2. Single-launch fused multi-token MTP verify causal_conv1d (replaces 12 launches!)
# ---------------------------------------------------------------------------
@triton.jit
def _fused_verify_conv_kernel(
    raw_ptr,
    weight_ptr,
    conv_pool_ptr,
    inter_conv_ptr,
    slots_ptr,
    inter_rows_ptr,
    out_ptr,
    B,
    C,
    raw_stride_r,
    w_stride_c,
    pool_stride_s,
    pool_stride_c,
    inter_stride_r,
    inter_stride_w,
    inter_stride_c,
    out_stride_r,
    WIDTH: tl.constexpr,
    K_CONV: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Convolve WIDTH speculative tokens per request in registers and write intermediate windows."""
    b = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    slot = tl.load(slots_ptr + b).to(tl.int64)
    active = slot >= 0
    inter_row = tl.load(inter_rows_ptr + b).to(tl.int64)

    # Load conv weights [BLOCK_C, K_CONV] (K_CONV in {2, 3, 4})
    w0 = tl.load(weight_ptr + c_offs * w_stride_c + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(weight_ptr + c_offs * w_stride_c + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = (
        tl.load(weight_ptr + c_offs * w_stride_c + 2, mask=c_mask, other=0.0).to(tl.float32)
        if K_CONV >= 3
        else tl.zeros((BLOCK_C,), dtype=tl.float32)
    )
    w3 = (
        tl.load(weight_ptr + c_offs * w_stride_c + 3, mask=c_mask, other=0.0).to(tl.float32)
        if K_CONV >= 4
        else tl.zeros((BLOCK_C,), dtype=tl.float32)
    )

    # Load committed history taps [0 .. K_CONV - 2] into registers
    pool_base = conv_pool_ptr + slot * pool_stride_s + c_offs.to(tl.int64) * pool_stride_c
    h_mask = c_mask & active
    h0 = tl.load(pool_base + 0, mask=h_mask, other=0.0).to(tl.float32)
    h1 = (
        tl.load(pool_base + 1, mask=h_mask, other=0.0).to(tl.float32)
        if K_CONV >= 3
        else tl.zeros((BLOCK_C,), dtype=tl.float32)
    )
    h2 = (
        tl.load(pool_base + 2, mask=h_mask, other=0.0).to(tl.float32)
        if K_CONV >= 4
        else tl.zeros((BLOCK_C,), dtype=tl.float32)
    )

    inter_base = inter_conv_ptr + inter_row * inter_stride_r + c_offs.to(tl.int64) * inter_stride_c
    for step in tl.static_range(0, WIDTH):
        row_idx = (b * WIDTH + step).to(tl.int64)
        x_in = tl.load(raw_ptr + row_idx * raw_stride_r + c_offs, mask=c_mask, other=0.0)
        x_f = x_in.to(tl.float32)
        if K_CONV == 2:
            acc = w0 * h0 + w1 * x_f
            h0 = x_f
            tl.store(inter_base + step * inter_stride_w + 0, x_in, mask=h_mask)
        elif K_CONV == 3:
            acc = w0 * h0 + w1 * h1 + w2 * x_f
            h0 = h1
            h1 = x_f
            tl.store(inter_base + step * inter_stride_w + 0, h0.to(x_in.dtype), mask=h_mask)
            tl.store(inter_base + step * inter_stride_w + 1, x_in, mask=h_mask)
        else:
            acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_f
            h0 = h1
            h1 = h2
            h2 = x_f
            tl.store(inter_base + step * inter_stride_w + 0, h0.to(x_in.dtype), mask=h_mask)
            tl.store(inter_base + step * inter_stride_w + 1, h1.to(x_in.dtype), mask=h_mask)
            tl.store(inter_base + step * inter_stride_w + 2, x_in, mask=h_mask)
        # SiLU activation: acc / (1 + exp(-acc))
        silu = tl.div_rn(acc, 1.0 + libdevice.exp(-acc))
        out_val = tl.where(active, silu.to(x_in.dtype), x_in)
        tl.store(out_ptr + row_idx * out_stride_r + c_offs, out_val, mask=c_mask)


def fused_verify_conv_sm90(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_pool: torch.Tensor,
    inter_conv: torch.Tensor,
    slots: torch.Tensor,
    inter_rows: torch.Tensor,
    width: int,
) -> torch.Tensor | None:
    """Single-launch MTP verify causal_conv1d (exact match to _verify_conv)."""
    from .gdp_cute_sm90 import fused_verify_conv_cute_sm90

    cute_out = fused_verify_conv_cute_sm90(
        raw, weight, conv_pool, inter_conv, slots, inter_rows, width
    )
    if cute_out is not None:
        return cute_out
    k_conv = weight.shape[-1]
    if (
        not raw.is_cuda
        or k_conv not in (2, 3, 4)
        or width < 2
        or width > 8
        or raw.stride(-1) != 1
        or weight.stride(-1) != 1
        or conv_pool.stride(-1) != 1
        or inter_conv.stride(-1) != 1
    ):
        return None
    B = slots.numel()
    C = raw.shape[-1]
    out = torch.empty((B * width, C), dtype=raw.dtype, device=raw.device)
    block_c = 256
    _fused_verify_conv_kernel[(B, triton.cdiv(C, block_c))](
        raw,
        weight,
        conv_pool,
        inter_conv,
        slots,
        inter_rows,
        out,
        B,
        C,
        raw.stride(0),
        weight.stride(0),
        conv_pool.stride(0),
        conv_pool.stride(1),
        inter_conv.stride(0),
        inter_conv.stride(1),
        inter_conv.stride(2),
        out.stride(0),
        WIDTH=width,
        K_CONV=k_conv,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Zero-copy strided GDP decode update (eliminates 3 .contiguous() copies/layer!)
# ---------------------------------------------------------------------------
@triton.jit
def _decode_update_strided_kernel(
    Q,
    K,
    V,
    DECAY,
    BETA,
    POOL,
    SLOTS,
    OUT,
    INTERMEDIATE,
    ROWS,
    Q_ROW_STRIDE,
    K_ROW_STRIDE,
    V_ROW_STRIDE,
    SLOT_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    INTER_ROW_STRIDE: tl.constexpr,
    INTER_TOKEN_STRIDE: tl.constexpr,
    TOKENS: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    seq, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(SLOTS + seq).to(tl.int64)
    k_col = tl.arange(0, DK)
    v_row = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    address = POOL + slot * SLOT_STRIDE + head * HEAD_STRIDE + v_row[:, None] * DK + k_col[None, :]
    live = (slot >= 0) & (v_row < DV)
    state = tl.load(
        address, mask=live[:, None], other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    if TOKENS > 1:
        row = tl.load(ROWS + seq).to(tl.int64)
        scratch = INTERMEDIATE + row * INTER_ROW_STRIDE + head * DV * DK
        scratch += v_row[:, None] * DK + k_col[None, :]
    for t in tl.static_range(TOKENS):
        tok_idx = (seq * TOKENS + t).to(tl.int64)
        token_head = tok_idx * H + head
        state *= tl.load(DECAY + token_head)
        k_tok_ptr = K + tok_idx * K_ROW_STRIDE
        v_tok_ptr = V + tok_idx * V_ROW_STRIDE
        for j in tl.static_range(M):
            b_off = (tok_idx * M + j) * H + head
            key = tl.load(k_tok_ptr + (j * H + head) * DK + k_col).to(tl.float32)
            key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)
            value = tl.load(v_tok_ptr + (j * H + head) * DV + v_row, mask=v_row < DV, other=0.0).to(tl.float32)
            beta = tl.load(BETA + b_off).to(tl.float32)
            delta = (value - tl.sum(state * key[None, :], axis=1)) * beta
            state += delta[:, None] * key[None, :]
        if TOKENS > 1:
            tl.store(
                scratch + t * INTER_TOKEN_STRIDE,
                state.to(INTERMEDIATE.dtype.element_ty),
                mask=live[:, None],
                eviction_policy="evict_first",
            )
        else:
            tl.store(address, state.to(POOL.dtype.element_ty), mask=live[:, None])
        query = tl.load(Q + tok_idx * Q_ROW_STRIDE + head * DK + k_col).to(tl.float32)
        query *= tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6) * (DK**-0.5)
        value = tl.sum(state * query[None, :], axis=1)
        tl.store(OUT + token_head * DV + v_row, value, mask=v_row < DV)


def gdp_decode_strided(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
    intermediate: torch.Tensor | None,
    intermediate_rows: torch.Tensor | None,
    tokens_per_decode: int,
) -> None:
    """Run indexed GDP decode directly on strided conv views with zero .contiguous() copies."""
    decodes = slots.numel()
    _, m, h, dk = k.shape
    dv = v.shape[-1]
    block_v = 32 if (decodes * h >= 256 and dv >= 32) else (16 if decodes * h >= 64 else 8)
    _decode_update_strided_kernel[(decodes, h, triton.cdiv(dv, block_v))](
        q,
        k,
        v,
        decay,
        beta,
        state,
        slots,
        out,
        intermediate if intermediate is not None else state,
        intermediate_rows if intermediate_rows is not None else slots,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        state.stride(0),
        state.stride(1),
        intermediate.stride(0) if intermediate is not None else 0,
        intermediate.stride(1) if intermediate is not None else 0,
        TOKENS=tokens_per_decode,
        M=m,
        H=h,
        DK=dk,
        DV=dv,
        BLOCK_V=block_v,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 3b. Fused inline decay/beta + strided GDP decode (eliminates fused_decay_beta launch + 2 HBM buffers)
# ---------------------------------------------------------------------------
@triton.jit
def _decode_update_strided_inline_db_kernel(
    Q,
    K,
    V,
    RAW_TIME,
    RAW_BETA,
    A_LOG,
    DT_BIAS,
    POOL,
    SLOTS,
    OUT,
    INTERMEDIATE,
    ROWS,
    Q_ROW_STRIDE,
    K_ROW_STRIDE,
    V_ROW_STRIDE,
    TIME_ROW_STRIDE,
    BETA_ROW_STRIDE,
    G_CLAMP,
    SLOT_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    INTER_ROW_STRIDE: tl.constexpr,
    INTER_TOKEN_STRIDE: tl.constexpr,
    TOKENS: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_V: tl.constexpr,
    EVICT_FIRST: tl.constexpr = True,
):
    seq, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(SLOTS + seq).to(tl.int64)
    k_col = tl.arange(0, DK)
    v_row = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    address = POOL + slot * SLOT_STRIDE + head * HEAD_STRIDE + v_row[:, None] * DK + k_col[None, :]
    live = (slot >= 0) & (v_row < DV)
    if EVICT_FIRST:
        state = tl.load(
            address, mask=live[:, None], other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
    else:
        state = tl.load(address, mask=live[:, None], other=0.0).to(tl.float32)
    neg_exp_a = -libdevice.exp(tl.load(A_LOG + head).to(tl.float32))
    dt_b = tl.load(DT_BIAS + head).to(tl.float32)
    if TOKENS > 1:
        row = tl.load(ROWS + seq).to(tl.int64)
        scratch = INTERMEDIATE + row * INTER_ROW_STRIDE + head * DV * DK
        scratch += v_row[:, None] * DK + k_col[None, :]
    for t in tl.static_range(TOKENS):
        tok_idx = (seq * TOKENS + t).to(tl.int64)
        token_head = tok_idx * H + head
        tv = tl.load(RAW_TIME + tok_idx * TIME_ROW_STRIDE + head).to(tl.float32) + dt_b
        sp = tl.where(tv > 20.0, tv, libdevice.log1p(libdevice.exp(tv)))
        g_lin = libdevice.exp(tl.maximum(neg_exp_a * sp, -G_CLAMP))
        state *= g_lin
        k_tok_ptr = K + tok_idx * K_ROW_STRIDE
        v_tok_ptr = V + tok_idx * V_ROW_STRIDE
        b_tok_ptr = RAW_BETA + tok_idx * BETA_ROW_STRIDE
        for j in tl.static_range(M):
            key = tl.load(k_tok_ptr + (j * H + head) * DK + k_col).to(tl.float32)
            key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)
            value = tl.load(v_tok_ptr + (j * H + head) * DV + v_row, mask=v_row < DV, other=0.0).to(tl.float32)
            bv = tl.load(b_tok_ptr + j * H + head).to(tl.float32)
            beta = tl.div_rn(1.0, 1.0 + libdevice.exp(-bv)).to(tl.bfloat16).to(tl.float32)
            delta = (value - tl.sum(state * key[None, :], axis=1)) * beta
            state += delta[:, None] * key[None, :]
        if TOKENS > 1:
            if EVICT_FIRST:
                tl.store(
                    scratch + t * INTER_TOKEN_STRIDE,
                    state.to(INTERMEDIATE.dtype.element_ty),
                    mask=live[:, None],
                    eviction_policy="evict_first",
                )
            else:
                tl.store(
                    scratch + t * INTER_TOKEN_STRIDE,
                    state.to(INTERMEDIATE.dtype.element_ty),
                    mask=live[:, None],
                )
        else:
            tl.store(address, state.to(POOL.dtype.element_ty), mask=live[:, None])
        query = tl.load(Q + tok_idx * Q_ROW_STRIDE + head * DK + k_col).to(tl.float32)
        query *= tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6) * (DK**-0.5)
        value = tl.sum(state * query[None, :], axis=1)
        tl.store(OUT + token_head * DV + v_row, value, mask=v_row < DV)


def gdp_decode_strided_inline_db_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_time: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    g_clamp: float,
    state: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
    intermediate: torch.Tensor | None,
    intermediate_rows: torch.Tensor | None,
    tokens_per_decode: int,
) -> None:
    """Run indexed GDP decode directly on strided conv views with inline decay/beta fusion."""
    from .gdp_cute_sm90 import gdp_decode_cute_sm90

    if gdp_decode_cute_sm90(
        q,
        k,
        v,
        raw_time,
        raw_beta,
        a_log,
        dt_bias,
        g_clamp,
        state,
        slots,
        out,
        intermediate,
        intermediate_rows,
        tokens_per_decode,
    ):
        return
    decodes = slots.numel()
    _, m, h, dk = k.shape
    dv = v.shape[-1]
    evict_first = True
    nw = 4
    if tokens_per_decode >= 4 and dv >= 16:
        if decodes * h >= 512:
            block_v, nw, evict_first = 16, 2, True
        elif decodes * h >= 256 and dv >= 32:
            block_v, nw, evict_first = 32, 4, False
        else:
            block_v, nw, evict_first = 8, 2, False
    elif decodes * h >= 256 and dv >= 32:
        block_v = 32
    elif decodes * h >= 64:
        block_v, nw, evict_first = (8, 2, False) if decodes * h <= 160 else (16, 4, True)
    else:
        block_v = 8
    _decode_update_strided_inline_db_kernel[(decodes, h, triton.cdiv(dv, block_v))](
        q,
        k,
        v,
        raw_time,
        raw_beta,
        a_log,
        dt_bias,
        state,
        slots,
        out,
        intermediate if intermediate is not None else state,
        intermediate_rows if intermediate_rows is not None else slots,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        raw_time.stride(0),
        raw_beta.stride(0),
        float(g_clamp),
        SLOT_STRIDE=state.stride(0),
        HEAD_STRIDE=state.stride(1),
        INTER_ROW_STRIDE=intermediate.stride(0) if intermediate is not None else 0,
        INTER_TOKEN_STRIDE=intermediate.stride(1) if intermediate is not None else 0,
        TOKENS=tokens_per_decode,
        M=m,
        H=h,
        DK=dk,
        DV=dv,
        BLOCK_V=block_v,
        EVICT_FIRST=evict_first,
        num_warps=nw,
    )


# ---------------------------------------------------------------------------
# 4. Hopper SM90 Chunked GDP Prefill via vendored FLA chunk_gated_delta_rule
# ---------------------------------------------------------------------------
_FLA_STATE: dict[str, object] = {"disabled": False, "warmed": set()}


@functools.cache
def _fla_chunk_ops():
    if os.environ.get("TRTLLM_NEMOTRON_SHORTCUT_GDP_CHUNKED_PREFILL", "1") == "0":
        return None
    try:
        from tensorrt_llm._torch.modules.fla.chunk_delta_h import (
            chunk_gated_delta_rule_fwd_h,
            chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
        )
        from tensorrt_llm._torch.modules.fla.chunk_o import chunk_fwd_o
        from tensorrt_llm._torch.modules.fla.chunk_scaled_dot_kkt import (
            chunk_scaled_dot_kkt_fwd,
            chunk_scaled_dot_kkt_fwd_kernel,
        )
        from tensorrt_llm._torch.modules.fla.index import prepare_chunk_indices
        from tensorrt_llm._torch.modules.fla.solve_tril import (
            merge_16x16_to_64x64_inverse_kernel,
            solve_tril,
            solve_tril_16x16_kernel,
        )
        from tensorrt_llm._torch.modules.fla.wy_fast import (
            recompute_w_u_fwd,
            recompute_w_u_fwd_kernel,
        )

        return (
            prepare_chunk_indices,
            chunk_scaled_dot_kkt_fwd,
            solve_tril,
            recompute_w_u_fwd,
            chunk_gated_delta_rule_fwd_h,
            chunk_fwd_o,
            chunk_scaled_dot_kkt_fwd_kernel,
            solve_tril_16x16_kernel,
            merge_16x16_to_64x64_inverse_kernel,
            recompute_w_u_fwd_kernel,
            chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
        )
    except ImportError as err:
        logger.info(f"FLA chunked GDR stages unavailable: {err}")
        return None


@triton.jit
def _inv16_sq_sm90(A_pp, I16, PREC: tl.constexpr):
    """Exact 16x16 unit lower-triangular inverse (I + A_pp)^{-1} via 3 repeated squarings."""
    L = -A_pp
    M = I16 + L
    L2 = tl.dot(L, L, input_precision=PREC)
    M = M + tl.dot(M, L2, input_precision=PREC)
    L4 = tl.dot(L2, L2, input_precision=PREC)
    M = M + tl.dot(M, L4, input_precision=PREC)
    L8 = tl.dot(L4, L4, input_precision=PREC)
    M = M + tl.dot(M, L8, input_precision=PREC)
    return M


@triton.jit
def _join_4x16_cols_sm90(c0, c1, c2, c3, R: tl.constexpr):
    l32 = tl.reshape(tl.permute(tl.join(c0, c1), (0, 2, 1)), (R, 32))
    r32 = tl.reshape(tl.permute(tl.join(c2, c3), (0, 2, 1)), (R, 32))
    return tl.reshape(tl.permute(tl.join(l32, r32), (0, 2, 1)), (R, 64))


@triton.jit
def _join_lower10_to_64x64_sm90(B11, B21, B22, B31, B32, B33, B41, B42, B43, B44, Z16):
    r0 = _join_4x16_cols_sm90(B11, Z16, Z16, Z16, 16)
    r1 = _join_4x16_cols_sm90(B21, B22, Z16, Z16, 16)
    r2 = _join_4x16_cols_sm90(B31, B32, B33, Z16, 16)
    r3 = _join_4x16_cols_sm90(B41, B42, B43, B44, 16)
    top32 = tl.reshape(tl.permute(tl.join(r0, r1), (2, 0, 1)), (32, 64))
    bot32 = tl.reshape(tl.permute(tl.join(r2, r3), (2, 0, 1)), (32, 64))
    return tl.reshape(tl.permute(tl.join(top32, bot32), (2, 0, 1)), (64, 64))


@triton.jit(do_not_specialize=["T"])
def _solve64_wy_fused_wgmma_sm90_kernel(
    A_ptr,
    k_ptr,
    v_ptr,
    beta_ptr,
    g_ptr,
    w_ptr,
    u_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    PREC_DIAG: tl.constexpr,
    PREC_SCHUR: tl.constexpr,
):
    """Fused 64x64 lower-triangular inverse + WY (w, u) without materializing Ad or Ai to HBM."""
    i_t = tl.program_id(0)
    i_h = tl.program_id(1)
    i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int32)
    c_t = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    seq_len = eos - bos
    c0 = c_t.to(tl.int64) * 64

    o16 = tl.arange(0, 16)
    o64 = tl.arange(0, 64)
    I16 = tl.where(o16[:, None] == o16[None, :], 1.0, 0.0)
    tril_strict = o16[:, None] > o16[None, :]
    stride = H * 64
    a_base = A_ptr + (bos * H + i_h) * 64

    t0, t1, t2, t3 = c0 + o16, c0 + 16 + o16, c0 + 32 + o16, c0 + 48 + o16
    m0, m1, m2, m3 = t0 < seq_len, t1 < seq_len, t2 < seq_len, t3 < seq_len

    A11 = tl.where(
        tril_strict, tl.load(a_base + t0[:, None] * stride + o16[None, :], mask=m0[:, None], other=0.0), 0.0
    )
    A22 = tl.where(
        tril_strict,
        tl.load(a_base + t1[:, None] * stride + (16 + o16)[None, :], mask=m1[:, None], other=0.0),
        0.0,
    )
    A33 = tl.where(
        tril_strict,
        tl.load(a_base + t2[:, None] * stride + (32 + o16)[None, :], mask=m2[:, None], other=0.0),
        0.0,
    )
    A44 = tl.where(
        tril_strict,
        tl.load(a_base + t3[:, None] * stride + (48 + o16)[None, :], mask=m3[:, None], other=0.0),
        0.0,
    )

    Ai11 = _inv16_sq_sm90(A11, I16, PREC_DIAG)
    Ai22 = _inv16_sq_sm90(A22, I16, PREC_DIAG)
    Ai33 = _inv16_sq_sm90(A33, I16, PREC_DIAG)
    Ai44 = _inv16_sq_sm90(A44, I16, PREC_DIAG)

    A21 = tl.load(a_base + t1[:, None] * stride + o16[None, :], mask=m1[:, None], other=0.0)
    A31 = tl.load(a_base + t2[:, None] * stride + o16[None, :], mask=m2[:, None], other=0.0)
    A32 = tl.load(a_base + t2[:, None] * stride + (16 + o16)[None, :], mask=m2[:, None], other=0.0)
    A41 = tl.load(a_base + t3[:, None] * stride + o16[None, :], mask=m3[:, None], other=0.0)
    A42 = tl.load(a_base + t3[:, None] * stride + (16 + o16)[None, :], mask=m3[:, None], other=0.0)
    A43 = tl.load(a_base + t3[:, None] * stride + (32 + o16)[None, :], mask=m3[:, None], other=0.0)

    Ai21 = -tl.dot(tl.dot(Ai22, A21, input_precision=PREC_SCHUR), Ai11, input_precision=PREC_SCHUR)
    Ai32 = -tl.dot(tl.dot(Ai33, A32, input_precision=PREC_SCHUR), Ai22, input_precision=PREC_SCHUR)
    Ai43 = -tl.dot(tl.dot(Ai44, A43, input_precision=PREC_SCHUR), Ai33, input_precision=PREC_SCHUR)
    Ai31 = -tl.dot(
        Ai33,
        tl.dot(A31, Ai11, input_precision=PREC_SCHUR)
        + tl.dot(A32, Ai21, input_precision=PREC_SCHUR),
        input_precision=PREC_SCHUR,
    )
    Ai42 = -tl.dot(
        Ai44,
        tl.dot(A42, Ai22, input_precision=PREC_SCHUR)
        + tl.dot(A43, Ai32, input_precision=PREC_SCHUR),
        input_precision=PREC_SCHUR,
    )
    Ai41 = -tl.dot(
        Ai44,
        tl.dot(A41, Ai11, input_precision=PREC_SCHUR)
        + tl.dot(A42, Ai21, input_precision=PREC_SCHUR)
        + tl.dot(A43, Ai31, input_precision=PREC_SCHUR),
        input_precision=PREC_SCHUR,
    )

    dt = k_ptr.dtype.element_ty
    Z16 = tl.zeros([16, 16], dtype=dt)
    Ai64 = _join_lower10_to_64x64_sm90(
        Ai11.to(dt, fp_downcast_rounding="rtne"),
        Ai21.to(dt, fp_downcast_rounding="rtne"),
        Ai22.to(dt, fp_downcast_rounding="rtne"),
        Ai31.to(dt, fp_downcast_rounding="rtne"),
        Ai32.to(dt, fp_downcast_rounding="rtne"),
        Ai33.to(dt, fp_downcast_rounding="rtne"),
        Ai41.to(dt, fp_downcast_rounding="rtne"),
        Ai42.to(dt, fp_downcast_rounding="rtne"),
        Ai43.to(dt, fp_downcast_rounding="rtne"),
        Ai44.to(dt, fp_downcast_rounding="rtne"),
        Z16,
    )

    t64 = c0 + o64
    m64 = t64 < seq_len
    gb_base = bos * H + i_h
    b_beta = tl.load(beta_ptr + gb_base + t64 * H, mask=m64, other=0.0).to(tl.float32)
    b_g = tl.load(g_ptr + gb_base + t64 * H, mask=m64, other=0.0).to(tl.float32)
    b_bg = b_beta * tl.exp(tl.minimum(b_g, 0.0))

    k_base = k_ptr + (bos * H + i_h) * K
    w_base = w_ptr + (bos * H + i_h) * K
    stride_hk = H * K
    for k0 in tl.static_range(0, K, BK):
        ok = k0 + tl.arange(0, BK)
        mk = m64[:, None] & (ok[None, :] < K)
        bk = tl.load(k_base + t64[:, None] * stride_hk + ok[None, :], mask=mk, other=0.0)
        b_ks = (bk * b_bg[:, None]).to(dt)
        b_w = tl.dot(Ai64, b_ks, out_dtype=tl.float32)
        tl.store(w_base + t64[:, None] * stride_hk + ok[None, :], b_w.to(dt), mask=mk)

    v_base = v_ptr + (bos * H + i_h) * V
    u_base = u_ptr + (bos * H + i_h) * V
    stride_hv = H * V
    for v0 in tl.static_range(0, V, BV):
        ov = v0 + tl.arange(0, BV)
        mv = m64[:, None] & (ov[None, :] < V)
        bv = tl.load(v_base + t64[:, None] * stride_hv + ov[None, :], mask=mv, other=0.0)
        b_vs = (bv * b_beta[:, None]).to(dt)
        b_u = tl.dot(Ai64, b_vs, out_dtype=tl.float32)
        tl.store(u_base + t64[:, None] * stride_hv + ov[None, :], b_u.to(dt), mask=mv)


@triton.jit
def _chunk_fwd_h_sm90_fullk_kernel(
    k_ptr,
    u_ptr,
    w_ptr,
    v_new_ptr,
    g_ptr,
    h_ptr,
    pool_ptr,
    slots_ptr,
    cu_seqlens_ptr,
    chunk_offsets_ptr,
    stride_h0,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    """Bit-exact SM90 full-K chunk_fwd_h with wave-aligned BV occupancy and streaming loads."""
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // H
    i_h = i_nh % H

    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    seq_v = eos - bos
    nt = tl.cdiv(seq_v, BT)
    boh = tl.load(chunk_offsets_ptr + i_n).to(tl.int64)

    slot = tl.load(slots_ptr + i_n).to(tl.int64)
    slot_ok = slot >= 0
    h0_base = pool_ptr + tl.where(slot_ok, slot, 0) * stride_h0 + i_h.to(tl.int64) * (K * V)

    k_offs = tl.arange(0, K)
    v_offs = i_v * BV + tl.arange(0, BV)
    v_mask = v_offs < V
    t_offs = tl.arange(0, BT)

    b_h = tl.load(
        h0_base + k_offs[:, None].to(tl.int64) + v_offs[None, :].to(tl.int64) * K,
        mask=v_mask[None, :] & slot_ok,
        other=0.0,
    ).to(tl.float32)

    k_base = k_ptr + (bos * H + i_h) * K
    w_base = w_ptr + (bos * H + i_h) * K
    u_base = u_ptr + (bos * H + i_h) * V
    vnew_base = v_new_ptr + (bos * H + i_h) * V
    g_base = g_ptr + bos * H + i_h
    h_base = h_ptr + (boh * H + i_h) * (K * V)
    stride_h = H * K * V
    stride_k = H * K
    stride_v = H * V
    in_dt = k_ptr.dtype.element_ty

    for i_t in range(nt):
        b_h_bf = b_h.to(in_dt)
        h_dst = (
            h_base
            + i_t.to(tl.int64) * stride_h
            + k_offs[:, None].to(tl.int64) * V
            + v_offs[None, :].to(tl.int64)
        )
        tl.store(h_dst, b_h_bf, mask=v_mask[None, :])

        c0 = i_t.to(tl.int64) * BT
        vt = c0 + t_offs
        t_mask = vt < seq_v

        b_w = tl.load(
            w_base + vt[:, None] * stride_k + k_offs[None, :],
            mask=t_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        b_u = tl.load(
            u_base + vt[:, None] * stride_v + v_offs[None, :],
            mask=t_mask[:, None] & v_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        b_v_new = b_u - tl.dot(b_w, b_h_bf)
        tl.store(
            vnew_base + vt[:, None] * stride_v + v_offs[None, :],
            b_v_new.to(in_dt),
            mask=t_mask[:, None] & v_mask[None, :],
        )

        last_idx = tl.minimum(c0 + BT, seq_v) - 1
        b_g_last = tl.load(g_base + last_idx * H).to(tl.float32)
        b_g = tl.load(g_base + vt * H, mask=t_mask, other=0.0).to(tl.float32)
        g_dec = tl.where(t_mask & (b_g_last - b_g <= 0.0), tl.exp(tl.minimum(b_g_last - b_g, 0.0)), 0.0)
        b_v_dec = (b_v_new * g_dec[:, None]).to(in_dt)

        b_k = tl.load(
            k_base + k_offs[:, None] + vt[None, :] * stride_k,
            mask=t_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        b_h = b_h * tl.exp(b_g_last) + tl.dot(b_k, b_v_dec)

    tl.store(
        h0_base + k_offs[:, None].to(tl.int64) + v_offs[None, :].to(tl.int64) * K,
        b_h.to(pool_ptr.dtype.element_ty),
        mask=v_mask[None, :] & slot_ok,
    )


@triton.jit
def _monotonic_chunk_cumsum_sm90_kernel(
    g_in_ptr,
    g_out_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    BT: tl.constexpr,
):
    """Exact sequential per-chunk cumsum over non-positive gates, coalesced across H."""
    pid = tl.program_id(0)
    i_n = tl.load(chunk_indices_ptr + pid * 2).to(tl.int32)
    i_t = tl.load(chunk_indices_ptr + pid * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    t_start = bos + i_t.to(tl.int64) * BT
    t_len = tl.minimum(BT, eos - t_start)
    h_offs = tl.arange(0, H_PAD)
    h_mask = h_offs < H
    acc = tl.zeros((H_PAD,), dtype=tl.float32)
    for k in range(0, t_len):
        row = (t_start + k) * H + h_offs
        val = tl.load(g_in_ptr + row, mask=h_mask, other=0.0).to(tl.float32)
        acc = acc + tl.minimum(val, 0.0)
        tl.store(g_out_ptr + row, acc, mask=h_mask)


@triton.jit
def _pack_gdp_kv_v2_sm90_kernel(
    k_in_ptr,
    v_in_ptr,
    k_out_ptr,
    v_out_ptr,
    T,
    k_stride_t,
    v_stride_t,
    H: tl.constexpr,
    M: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BH: tl.constexpr,
):
    """Coalesced head-strip pack of K (with L2-norm) and V into [1, T*M, H, D] with streaming loads."""
    tm = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    t = tm // M
    j = tm % M
    h_offs = hb * BH + tl.arange(0, BH)
    h_mask = h_offs < H
    k_offs = tl.arange(0, DK)
    v_offs = tl.arange(0, DV)

    k_in_base = k_in_ptr + t * k_stride_t + j * (H * DK)
    k_val = tl.load(
        k_in_base + h_offs[:, None].to(tl.int64) * DK + k_offs[None, :],
        mask=h_mask[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    k_norm = (k_val * tl.rsqrt(tl.sum(k_val * k_val, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
    k_out_base = k_out_ptr + tm * (H * DK)
    tl.store(
        k_out_base + h_offs[:, None].to(tl.int64) * DK + k_offs[None, :],
        k_norm,
        mask=h_mask[:, None],
    )

    v_in_base = v_in_ptr + t * v_stride_t + j * (H * DV)
    v_val = tl.load(
        v_in_base + h_offs[:, None].to(tl.int64) * DV + v_offs[None, :],
        mask=h_mask[:, None],
        other=0.0,
        eviction_policy="evict_first",
    )
    v_out_base = v_out_ptr + tm * (H * DV)
    tl.store(
        v_out_base + h_offs[:, None].to(tl.int64) * DV + v_offs[None, :],
        v_val,
        mask=h_mask[:, None],
    )


@triton.jit
def _pack_gdp_kv_sm90_kernel(
    k_in_ptr,
    v_in_ptr,
    k_out_ptr,
    v_out_ptr,
    T,
    k_stride_t,
    v_stride_t,
    H: tl.constexpr,
    M: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Coalesced 2D pack of K (with L2-norm) and V into [1, T*M, H, D] for FLA chunked GDR."""
    t_offs = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    j = tl.program_id(1)
    h = tl.program_id(2)
    t_mask = t_offs < T
    k_offs = tl.arange(0, DK)
    v_offs = tl.arange(0, DV)
    vt_h = (t_offs * M + j) * H + h

    k_val = tl.load(
        k_in_ptr + t_offs[:, None] * k_stride_t + (j * H + h) * DK + k_offs[None, :],
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    k_norm = (k_val * tl.rsqrt(tl.sum(k_val * k_val, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
    tl.store(
        k_out_ptr + vt_h[:, None] * DK + k_offs[None, :],
        k_norm,
        mask=t_mask[:, None],
    )

    v_val = tl.load(
        v_in_ptr + t_offs[:, None] * v_stride_t + (j * H + h) * DV + v_offs[None, :],
        mask=t_mask[:, None],
        other=0.0,
    )
    tl.store(
        v_out_ptr + vt_h[:, None] * DV + v_offs[None, :],
        v_val,
        mask=t_mask[:, None],
    )


@triton.jit
def _pack_gdp_gb_sm90_kernel(
    ld_in_ptr,
    beta_in_ptr,
    g_out_ptr,
    b_out_ptr,
    T,
    ld_stride_t,
    b_stride_t,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_T: tl.constexpr,
    H_PAD: tl.constexpr,
):
    """Coalesced across-H pack of log_decay and beta into [1, T*M, H] fp32."""
    t_offs = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    h_offs = tl.arange(0, H_PAD)
    h_mask = h_offs < H
    mask = t_mask[:, None] & h_mask[None, :]

    ld_val = tl.load(
        ld_in_ptr + t_offs[:, None] * ld_stride_t + h_offs[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    zeros = tl.zeros((BLOCK_T, H_PAD), dtype=tl.float32)
    for j in tl.static_range(0, M):
        out_off = (t_offs[:, None] * M + j) * H + h_offs[None, :]
        tl.store(g_out_ptr + out_off, ld_val if j == 0 else zeros, mask=mask)
        bv = tl.load(
            beta_in_ptr + t_offs[:, None] * b_stride_t + j * H + h_offs[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(b_out_ptr + out_off, bv, mask=mask)


@triton.jit
def _chunk_fwd_o_last_m_sm90_kernel(
    q_in_ptr,
    k_pack_ptr,
    v_new_ptr,
    h_ptr,
    g_cumsum_ptr,
    out_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    q_stride_t,
    out_stride_t,
    scale,
    H: tl.constexpr,
    M: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
):
    """Compute FLA chunk_fwd_o directly for last Householder sub-step m=M-1 with inline Q L2-norm."""
    i_tg = tl.program_id(0)
    i_h = tl.program_id(1)

    i_n = tl.load(chunk_indices_ptr + i_tg * 2).to(tl.int32)
    i_t = tl.load(chunk_indices_ptr + i_tg * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    seq_v = eos - bos
    c0 = i_t.to(tl.int64) * BT
    c1 = tl.minimum(c0 + BT, seq_v)

    # Real tokens r with virtual index vt = r * M + (M - 1) in [c0, c1) start at r0 = c0 // M.
    bos_r = bos // M
    r0 = c0 // M
    r_offs = r0 + tl.arange(0, BQ)
    vt_q = r_offs * M + (M - 1)
    q_mask = (vt_q >= c0) & (vt_q < c1)

    vt_k = c0 + tl.arange(0, BT)
    k_mask = vt_k < seq_v

    k_offs = tl.arange(0, DK)
    v_offs = tl.arange(0, DV)

    q_raw = tl.load(
        q_in_ptr + (bos_r + r_offs)[:, None] * q_stride_t + i_h * DK + k_offs[None, :],
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    q_norm = (q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
    b_q = tl.where(q_mask[:, None], q_norm, 0.0).to(tl.bfloat16)

    h_base = h_ptr + (i_tg.to(tl.int64) * H + i_h) * (DK * DV)
    b_h = tl.load(h_base + k_offs[:, None] * DV + v_offs[None, :]).to(tl.bfloat16)

    k_base = k_pack_ptr + (bos * H + i_h) * DK
    b_k = tl.load(
        k_base + k_offs[:, None] + vt_k[None, :] * (H * DK),
        mask=k_mask[None, :],
        other=0.0,
    ).to(tl.bfloat16)

    b_o = tl.dot(b_q, b_h)
    b_A = tl.dot(b_q, b_k)

    g_base = g_cumsum_ptr + bos * H + i_h
    b_gq = tl.load(g_base + vt_q * H, mask=q_mask, other=0.0).to(tl.float32)
    b_gk = tl.load(g_base + vt_k * H, mask=k_mask, other=0.0).to(tl.float32)
    b_o = b_o * tl.exp(b_gq)[:, None]

    m_A = (vt_q[:, None] >= vt_k[None, :]) & q_mask[:, None] & k_mask[None, :]
    g_diff = b_gq[:, None] - b_gk[None, :]
    b_A = tl.where(m_A, b_A * tl.where(g_diff <= 0.0, tl.exp(tl.minimum(g_diff, 0.0)), 0.0), 0.0)

    v_base = v_new_ptr + (bos * H + i_h) * DV
    b_v = tl.load(
        v_base + vt_k[:, None] * (H * DV) + v_offs[None, :],
        mask=k_mask[:, None],
        other=0.0,
    )
    b_o = (b_o + tl.dot(b_A.to(b_v.dtype), b_v)) * scale
    tl.store(
        out_ptr + (bos_r + r_offs)[:, None] * out_stride_t + i_h * DV + v_offs[None, :],
        b_o.to(out_ptr.dtype.element_ty),
        mask=q_mask[:, None],
    )


@triton.jit
def _chunk_cumsum_gb_raw_sm90_kernel(
    time_ptr,
    beta_ptr,
    a_log_ptr,
    dt_bias_ptr,
    g_cumsum_ptr,
    b_out_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    time_stride,
    beta_stride,
    g_clamp,
    H: tl.constexpr,
    M: tl.constexpr,
    H_PAD: tl.constexpr,
    BT: tl.constexpr,
):
    """Single-launch fused decay/beta + monotonic chunk cumsum directly from raw time/beta projections."""
    i_tg = tl.program_id(0)
    i_n = tl.load(chunk_indices_ptr + i_tg * 2).to(tl.int32)
    i_t = tl.load(chunk_indices_ptr + i_tg * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    c0 = bos + i_t.to(tl.int64) * BT

    vt = c0 + tl.arange(0, BT)
    vt_mask = vt < eos
    tok = vt // M
    sub = vt % M
    h = tl.arange(0, H_PAD)
    h_mask = h < H
    mask = vt_mask[:, None] & h_mask[None, :]

    a = tl.exp(tl.load(a_log_ptr + h, mask=h_mask, other=0.0).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + h, mask=h_mask, other=0.0).to(tl.float32)

    is_first = (sub == 0) & vt_mask
    tm = tl.load(
        time_ptr + tok[:, None] * time_stride + h[None, :],
        mask=is_first[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    z = tm + dt_b[None, :]
    sp = tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))
    ld = tl.maximum(-a[None, :] * sp, -g_clamp)
    g_val = tl.where(is_first[:, None] & h_mask[None, :], ld, 0.0)
    g_cs = tl.cumsum(g_val, axis=0)
    tl.store(g_cumsum_ptr + vt[:, None] * H + h[None, :], g_cs, mask=mask)

    bv = tl.load(
        beta_ptr + tok[:, None] * beta_stride + sub[:, None] * H + h[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    bs = tl.div_rn(1.0, 1.0 + libdevice.exp(-bv)).to(tl.bfloat16).to(tl.float32)
    tl.store(b_out_ptr + vt[:, None] * H + h[None, :], bs, mask=mask)


def _run_fla_chunked_gdr_monotonic(
    ops,
    q_in: torch.Tensor,
    k_pack: torch.Tensor,
    v_pack: torch.Tensor,
    g_pack: torch.Tensor | None,
    b_pack: torch.Tensor,
    scale: float,
    pool: torch.Tensor,
    slots: torch.Tensor,
    cu: torch.Tensor,
    out_buf: torch.Tensor,
    M: int,
    *,
    g_cumsum: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_indices_16: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    active_long_seqs: int = 0,
) -> torch.Tensor:
    (
        prepare_chunk_indices,
        chunk_scaled_dot_kkt_fwd,
        solve_tril,
        recompute_w_u_fwd,
        chunk_gated_delta_rule_fwd_h,
        _chunk_fwd_o,
        kkt_kernel,
        solve_16_kernel,
        merge_64_kernel,
        wy_kernel,
        fwd_h_kernel,
    ) = ops
    bt = 64
    h = b_pack.shape[-1]
    dk = k_pack.shape[-1]
    dv = v_pack.shape[-1]
    h_pad = triton.next_power_of_2(max(h, 16))
    if chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu, bt)
    if g_cumsum is None:
        assert g_pack is not None
        g_cumsum = torch.empty_like(g_pack)
        _monotonic_chunk_cumsum_sm90_kernel[(len(chunk_indices),)](
            g_pack,
            g_cumsum,
            cu,
            chunk_indices,
            H=h,
            H_PAD=h_pad,
            BT=bt,
            num_warps=1,
        )
    if (
        chunk_indices_16 is not None
        and chunk_offsets is not None
        and k_pack.shape[0] == 1
        and k_pack.shape[2] == h
    ):
        vt = k_pack.shape[1]
        nt64 = len(chunk_indices)
        nt16 = len(chunk_indices_16)
        n_seqs = cu.shape[0] - 1
        dev = k_pack.device
        a_mat = torch.empty((1, vt, h, bt), device=dev, dtype=torch.float32)
        kkt_kernel[(nt64, h)](
            k=k_pack,
            beta=b_pack,
            g_cumsum=g_cumsum,
            A=a_mat,
            cu_seqlens=cu,
            chunk_indices=chunk_indices,
            T=vt,
            H=h,
            Hg=h,
            K=dk,
            BT=bt,
            BK=64,
            num_warps=4 if vt >= 1024 else 8,
            num_stages=1,
        )
        u_mat = torch.empty_like(v_pack)
        w_mat = k_pack.new_empty((1, vt, h, dk))
        if (
            _USE_FUSED_SOLVE_WY
            and k_pack.dtype in (torch.bfloat16, torch.float16)
            and v_pack.dtype == k_pack.dtype
            and dk >= 16
            and dv >= 16
        ):
            _solve64_wy_fused_wgmma_sm90_kernel[(nt64, h)](
                a_mat,
                k_pack,
                v_pack,
                b_pack,
                g_cumsum,
                w_mat,
                u_mat,
                cu,
                chunk_indices,
                vt,
                H=h,
                K=dk,
                V=dv,
                BK=64,
                BV=64,
                PREC_DIAG="ieee",
                PREC_SCHUR="tf32",
                num_warps=4,
                num_stages=3,
            )
        else:
            ad_mat = torch.empty((1, vt, h, 16), device=dev, dtype=torch.float32)
            solve_16_kernel[(nt16, h)](
                A=a_mat,
                Ad=ad_mat,
                cu_seqlens=cu,
                chunk_indices=chunk_indices_16,
                T=vt,
                H=h,
                BT=bt,
                num_warps=1,
                num_stages=4,
            )
            a_inv = torch.empty((1, vt, h, bt), device=dev, dtype=k_pack.dtype)
            merge_64_kernel[(nt64, h)](
                A=a_mat,
                Ad=ad_mat,
                Ai=a_inv,
                cu_seqlens=cu,
                chunk_indices=chunk_indices,
                T=vt,
                H=h,
                BT=bt,
                num_warps=4,
                num_stages=3,
            )
            wy_kernel[(nt64, h)](
                k=k_pack,
                v=v_pack,
                beta=b_pack,
                w=w_mat,
                u=u_mat,
                A=a_inv,
                g=g_cumsum,
                cu_seqlens=cu,
                chunk_indices=chunk_indices,
                T=vt,
                H=h,
                Hg=h,
                K=dk,
                V=dv,
                BT=bt,
                BK=64,
                BV=64,
                num_warps=4,
                num_stages=3,
            )
        h_chunks = k_pack.new_empty((1, nt64, h, dk, dv))
        v_new = torch.empty_like(u_mat)
        if (
            dk == 128
            and dv == 64
            and k_pack.dtype in (torch.bfloat16, torch.float16)
            and pool.stride(1) == dk * dv
            and pool.stride(2) == dk
            and pool.stride(3) == 1
        ):
            eff_n = active_long_seqs if active_long_seqs > 0 else n_seqs
            nh_eff = eff_n * h
            if nh_eff <= 32:
                bv_h = 16
                ns_h = 4 if (h <= 16 or vt >= 8192) else 3
            elif nh_eff <= 64:
                bv_h = 32
                ns_h = 3
            else:
                bv_h = 64
                ns_h = 3
            _chunk_fwd_h_sm90_fullk_kernel[(triton.cdiv(dv, bv_h), n_seqs * h)](
                k_pack,
                u_mat,
                w_mat,
                v_new,
                g_cumsum,
                h_chunks,
                pool,
                slots,
                cu,
                chunk_offsets,
                pool.stride(0),
                H=h,
                K=dk,
                V=dv,
                BT=bt,
                BV=bv_h,
                num_warps=4,
                num_stages=ns_h,
            )
        else:
            fwd_h_kernel[lambda meta: (triton.cdiv(dv, meta["BV"]), n_seqs * h)](
                k=k_pack,
                v=u_mat,
                w=w_mat,
                v_new=v_new,
                g=g_cumsum,
                h=h_chunks,
                h0=pool,
                h0_i=slots,
                ht=None,
                cu_seqlens=cu,
                chunk_offsets=chunk_offsets,
                T=vt,
                stride_h0=pool.stride(0),
                H=h,
                Hg=h,
                K=dk,
                V=dv,
                BT=bt,
            )
    else:
        a_mat = chunk_scaled_dot_kkt_fwd(
            k=k_pack,
            beta=b_pack,
            g_cumsum=g_cumsum,
            cu_seqlens=cu,
            output_dtype=torch.float32,
        )
        a_inv = solve_tril(A=a_mat, cu_seqlens=cu, output_dtype=k_pack.dtype)
        w_mat, u_mat = recompute_w_u_fwd(
            k=k_pack,
            v=v_pack,
            beta=b_pack,
            A=a_inv,
            g_cumsum=g_cumsum,
            cu_seqlens=cu,
        )
        h_chunks, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k_pack,
            w=w_mat,
            u=u_mat,
            g=g_cumsum,
            initial_state=pool,
            initial_state_indices=slots,
            output_final_state=False,
            inplace_indexed_state_update=True,
            cu_seqlens=cu,
        )
    bq = 32 if M >= 2 else 64
    _chunk_fwd_o_last_m_sm90_kernel[(len(chunk_indices), h)](
        q_in,
        k_pack,
        v_new,
        h_chunks,
        g_cumsum,
        out_buf,
        cu,
        chunk_indices,
        q_in.stride(0),
        out_buf.stride(0),
        scale,
        H=h,
        M=M,
        DK=dk,
        DV=dv,
        BT=bt,
        BQ=bq,
        num_warps=4,
        num_stages=2,
    )
    return out_buf


@triton.jit
def _zero_fresh_states_kernel(
    pool_ptr,
    slots_ptr,
    resumed_ptr,
    pool_stride0,
    pool_stride1,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    if tl.load(resumed_ptr + req) != 0:
        return
    h = tl.program_id(1)
    slot = tl.load(slots_ptr + req).to(tl.int64)
    if slot < 0:
        return
    base = pool_ptr + slot * pool_stride0 + h * pool_stride1
    zero = tl.zeros((BLOCK,), dtype=pool_ptr.dtype.element_ty)
    for off in tl.static_range(0, ELEMS, BLOCK):
        tl.store(base + off + tl.arange(0, BLOCK), zero)


def _zero_fresh_states(pool: torch.Tensor, slots: torch.Tensor, resumed: torch.Tensor) -> None:
    """Zero only non-resumed state slots in place without touching resumed states."""
    n = slots.numel()
    if n == 0:
        return
    h, v, k = pool.shape[1], pool.shape[2], pool.shape[3]
    elems = v * k
    if pool.is_cuda and pool.stride(2) == k and pool.stride(3) == 1 and elems % 1024 == 0:
        _zero_fresh_states_kernel[(n, h)](
            pool,
            slots,
            resumed,
            pool.stride(0),
            pool.stride(1),
            ELEMS=elems,
            BLOCK=1024,
            num_warps=8,
        )
        return
    rows = slots.long()
    pool[rows] = torch.where(resumed[:, None, None, None].bool(), pool[rows], 0.0)


@triton.jit
def _pack_gdp_for_fla_kernel(
    q_in_ptr,
    k_in_ptr,
    v_in_ptr,
    ld_in_ptr,
    beta_in_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    g_out_ptr,
    b_out_ptr,
    T,
    q_stride_t,
    k_stride_t,
    v_stride_t,
    ld_stride_t,
    b_stride_t,
    H: tl.constexpr,
    M: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Pack BLOCK_T tokens per CTA into M virtual tokens [t*M .. t*M + M - 1] with fused Q/K L2-norm."""
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    h = tl.program_id(1)
    k_offs = tl.arange(0, DK)
    v_offs = tl.arange(0, DV)
    zero_k = tl.zeros((DK,), dtype=tl.bfloat16)

    for dt in tl.static_range(0, BLOCK_T):
        t = t0 + dt
        if t < T:
            q_val = tl.load(q_in_ptr + t * q_stride_t + h * DK + k_offs).to(tl.float32)
            q_norm = (q_val * tl.rsqrt(tl.sum(q_val * q_val, axis=0) + 1e-6)).to(tl.bfloat16)
            ld_val = tl.load(ld_in_ptr + t * ld_stride_t + h).to(tl.float32)

            for j in tl.static_range(0, M):
                vt = t * M + j
                vh = vt * H + h
                tl.store(q_out_ptr + vh * DK + k_offs, q_norm if j == M - 1 else zero_k)
                tl.store(g_out_ptr + vh, ld_val if j == 0 else 0.0)
                k_val = tl.load(
                    k_in_ptr + t * k_stride_t + (j * H + h) * DK + k_offs
                ).to(tl.float32)
                k_norm = (k_val * tl.rsqrt(tl.sum(k_val * k_val, axis=0) + 1e-6)).to(tl.bfloat16)
                v_val = tl.load(v_in_ptr + t * v_stride_t + (j * H + h) * DV + v_offs)
                b_val = tl.load(beta_in_ptr + t * b_stride_t + j * H + h).to(tl.float32)
                tl.store(k_out_ptr + vh * DK + k_offs, k_norm)
                tl.store(v_out_ptr + vh * DV + v_offs, v_val)
                tl.store(b_out_ptr + vh, b_val)


@triton.jit
def _extract_last_m_kernel(
    src_ptr,
    dst_ptr,
    T,
    H: tl.constexpr,
    M: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Extract virtual token j = M - 1 for each token t directly into destination [T, H, DV]."""
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    h = tl.program_id(1)
    v_offs = tl.arange(0, DV)
    for dt in tl.static_range(0, BLOCK_T):
        t = t0 + dt
        if t < T:
            src_vh = (t * M + (M - 1)) * H + h
            dst_th = t * H + h
            val = tl.load(src_ptr + src_vh * DV + v_offs)
            tl.store(dst_ptr + dst_th * DV + v_offs, val)


def warm_chunked_gdp_sm90(
    h: int,
    m: int,
    dk: int,
    dv: int,
    pool_dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Pre-compile and autotune vendored FLA chunked GDP kernels before serving."""
    if _FLA_STATE["disabled"]:
        return
    ops = _fla_chunk_ops()
    if ops is None or dk != 128 or dv != 64:
        return
    key = (device.index, h, m, dk, dv, pool_dtype)
    warmed: set = _FLA_STATE["warmed"]  # type: ignore[assignment]
    if key in warmed:
        return
    warmed.add(key)
    try:
        vt = 64 * m
        q = torch.zeros((64, h, dk), dtype=torch.bfloat16, device=device)
        k = torch.zeros((1, vt, h, dk), dtype=torch.bfloat16, device=device)
        v = torch.zeros((1, vt, h, dv), dtype=torch.bfloat16, device=device)
        g = torch.zeros((1, vt, h), dtype=torch.float32, device=device)
        b = torch.zeros((1, vt, h), dtype=torch.float32, device=device)
        pool = torch.zeros((2, h, dv, dk), dtype=pool_dtype, device=device)
        slots = torch.zeros((1,), dtype=torch.int32, device=device)
        cu = torch.tensor([0, vt], dtype=torch.long, device=device)
        ci64 = torch.tensor([(0, i) for i in range((vt + 63) // 64)], dtype=torch.long, device=device)
        ci16 = torch.tensor([(0, i) for i in range((vt + 15) // 16)], dtype=torch.long, device=device)
        co64 = torch.tensor([0, (vt + 63) // 64], dtype=torch.long, device=device)
        out_w = torch.empty((64, h, dv), dtype=torch.bfloat16, device=device)
        _run_fla_chunked_gdr_monotonic(
            ops,
            q,
            k,
            v,
            g,
            b,
            dk**-0.5,
            pool,
            slots,
            cu,
            out_w,
            m,
            chunk_indices=ci64,
            chunk_indices_16=ci16,
            chunk_offsets=co64,
        )
        h_w = torch.empty((1, len(ci64), h, dk, dv), dtype=torch.bfloat16, device=device)
        v_w = torch.empty_like(v)
        for bv_w, ns_w in ((16, 3), (16, 4), (32, 3), (64, 3)):
            _chunk_fwd_h_sm90_fullk_kernel[(triton.cdiv(dv, bv_w), h)](
                k,
                v,
                k,
                v_w,
                g,
                h_w,
                pool,
                slots,
                cu,
                co64,
                pool.stride(0),
                H=h,
                K=dk,
                V=dv,
                BT=64,
                BV=bv_w,
                num_warps=4,
                num_stages=ns_w,
            )
        torch.cuda.synchronize(device)
        logger.info(
            f"Nemotron Shortcut SM90 FLA chunked GDP prefill warmed (H={h}, M={m}, pool={pool_dtype})"
        )
    except Exception as err:
        _FLA_STATE["disabled"] = True
        logger.warning(f"Nemotron Shortcut SM90 FLA chunked GDP prefill disabled: {err}")


def can_chunked_gdp_prefill_sm90(
    q_dtype: torch.dtype,
    dk: int,
    dv: int,
    pool: torch.Tensor,
    longest_context: int,
) -> bool:
    """Return True when SM90 FLA chunked GDP prefill is eligible for this step."""
    if _FLA_STATE["disabled"] or longest_context < _CHUNKED_MIN_TOKENS:
        return False
    if _fla_chunk_ops() is None:
        return False
    return (
        dk == 128
        and dv == 64
        and q_dtype == torch.bfloat16
        and pool.stride(1) == dv * dk
        and pool.stride(2) == dk
        and pool.stride(3) == 1
    )


def chunked_gdp_prefill_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor | None,
    beta: torch.Tensor | None,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    long_bounds: torch.Tensor,
    longest_context: int,
    virt_bounds: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    *,
    raw_time: torch.Tensor | None = None,
    raw_beta: torch.Tensor | None = None,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    g_clamp: float = 10.0,
    chunk_indices: torch.Tensor | None = None,
    chunk_indices_16: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    active_long_seqs: int = 0,
) -> torch.Tensor | None:
    """Run Hopper SM90 Tensor-Core chunked GDP prefill via vendored FLA stages with monotonic cumsum."""
    if _FLA_STATE["disabled"]:
        return None
    ops = _fla_chunk_ops()
    if ops is None or longest_context < _CHUNKED_MIN_TOKENS:
        return None
    T, H, DK = q.shape
    M = k.shape[1]
    DV = v.shape[-1]
    if (
        DK != 128
        or DV != 64
        or q.dtype != torch.bfloat16
        or pool.stride(1) != DV * DK
        or pool.stride(2) != DK
        or pool.stride(3) != 1
    ):
        return None

    dev = q.device
    VT = T * M
    k_pack = torch.empty((1, VT, H, DK), dtype=torch.bfloat16, device=dev)
    v_pack = torch.empty((1, VT, H, DV), dtype=torch.bfloat16, device=dev)
    b_pack = torch.empty((1, VT, H), dtype=torch.float32, device=dev)

    if T >= 256 and H >= 8:
        kv_bh = 8
        _pack_gdp_kv_v2_sm90_kernel[(VT, triton.cdiv(H, kv_bh))](
            k,
            v,
            k_pack,
            v_pack,
            T,
            k.stride(0),
            v.stride(0),
            H=H,
            M=M,
            DK=DK,
            DV=DV,
            BH=kv_bh,
            num_warps=4,
        )
    else:
        kv_bt = 8 if T >= 256 else 4
        _pack_gdp_kv_sm90_kernel[(triton.cdiv(T, kv_bt), M, H)](
            k,
            v,
            k_pack,
            v_pack,
            T,
            k.stride(0),
            v.stride(0),
            H=H,
            M=M,
            DK=DK,
            DV=DV,
            BLOCK_T=kv_bt,
            num_warps=2,
        )

    cu = virt_bounds if virt_bounds is not None else (long_bounds * M)
    if chunk_indices is None:
        chunk_indices = ops[0](cu, 64)

    g_pack: torch.Tensor | None = None
    g_cumsum: torch.Tensor | None = None
    if (
        raw_time is not None
        and raw_beta is not None
        and a_log is not None
        and dt_bias is not None
        and raw_time.stride(-1) == 1
        and raw_beta.stride(-1) == 1
    ):
        g_cumsum = torch.empty((1, VT, H), dtype=torch.float32, device=dev)
        _chunk_cumsum_gb_raw_sm90_kernel[(len(chunk_indices),)](
            raw_time,
            raw_beta,
            a_log,
            dt_bias,
            g_cumsum,
            b_pack,
            cu,
            chunk_indices,
            raw_time.stride(0),
            raw_beta.stride(0),
            float(g_clamp),
            H=H,
            M=M,
            H_PAD=triton.next_power_of_2(max(H, 16)),
            BT=64,
            num_warps=4,
        )
    else:
        assert log_decay is not None and beta is not None
        g_pack = torch.empty((1, VT, H), dtype=torch.float32, device=dev)
        gb_bt = 32
        _pack_gdp_gb_sm90_kernel[(triton.cdiv(T, gb_bt),)](
            log_decay,
            beta,
            g_pack,
            b_pack,
            T,
            log_decay.stride(0),
            beta.stride(0),
            H=H,
            M=M,
            BLOCK_T=gb_bt,
            H_PAD=triton.next_power_of_2(max(H, 16)),
            num_warps=4,
        )

    _zero_fresh_states(pool, slots, resumed)
    dst = (
        out_buf
        if (out_buf is not None and out_buf.is_contiguous() and out_buf.dtype == q.dtype)
        else torch.empty((T, H, DV), dtype=q.dtype, device=dev)
    )
    try:
        return _run_fla_chunked_gdr_monotonic(
            ops,
            q,
            k_pack,
            v_pack,
            g_pack,
            b_pack,
            DK**-0.5,
            pool,
            slots,
            cu,
            dst,
            M,
            g_cumsum=g_cumsum,
            chunk_indices=chunk_indices,
            chunk_indices_16=chunk_indices_16,
            chunk_offsets=chunk_offsets,
            active_long_seqs=active_long_seqs,
        )
    except Exception as err:
        _FLA_STATE["disabled"] = True
        logger.warning(f"Nemotron Shortcut SM90 FLA chunked GDP prefill disabled: {err}")
        return None


# ---------------------------------------------------------------------------
# 5. Wave 23C: Fused Conv1d(K=4) + Inline Decay/Beta + GDP Decode (+ Optional GatedRMSNorm + FP8)
# ---------------------------------------------------------------------------
@triton.jit
def _conv_step_k4_inline(
    x_in,
    w0,
    w1,
    w2,
    w3,
    h0,
    h1,
    h2,
    active,
):
    x_f = x_in.to(tl.float32)
    acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_f
    silu = tl.div_rn(acc, 1.0 + libdevice.exp(-acc))
    out_bf16 = tl.where(active, silu.to(tl.bfloat16), x_in)
    return out_bf16.to(tl.float32), h1, h2, x_f


@triton.jit
def _gdp_conv_decode_sm90_kernel(
    RAW,
    CONV_W,
    CONV_POOL,
    INTER_CONV,
    RAW_TIME,
    RAW_BETA,
    A_LOG,
    DT_BIAS,
    POOL,
    SLOTS,
    OUT,
    INTERMEDIATE,
    ROWS,
    RAW_ROW_STRIDE,
    W_STRIDE_C,
    CPOOL_STRIDE_S,
    CPOOL_STRIDE_C,
    ICONV_STRIDE_R,
    ICONV_STRIDE_W,
    ICONV_STRIDE_C,
    TIME_ROW_STRIDE,
    BETA_ROW_STRIDE,
    G_CLAMP,
    SLOT_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    INTER_ROW_STRIDE: tl.constexpr,
    INTER_TOKEN_STRIDE: tl.constexpr,
    TOKENS: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Fused 2-in-1: K=4 causal_conv1d + inline decay/beta + strided GDP decode (zero tail HBM)."""
    seq, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(SLOTS + seq).to(tl.int64)
    active = slot >= 0
    k_col = tl.arange(0, DK)
    v_row = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    v_ok = v_row < DV
    live = active & v_ok

    address = POOL + slot * SLOT_STRIDE + head * HEAD_STRIDE + v_row[:, None] * DK + k_col[None, :]
    state = tl.load(address, mask=live[:, None], other=0.0).to(tl.float32)

    neg_exp_a = -libdevice.exp(tl.load(A_LOG + head).to(tl.float32))
    dt_b = tl.load(DT_BIAS + head).to(tl.float32)

    inter_row = tl.load(ROWS + seq).to(tl.int64) if TOKENS > 1 else slot
    if TOKENS > 1:
        scratch = INTERMEDIATE + inter_row * INTER_ROW_STRIDE + head * DV * DK
        scratch += v_row[:, None] * DK + k_col[None, :]

    write_qk_conv = tile == 0
    cpool_s = CONV_POOL + slot * CPOOL_STRIDE_S
    iconv_r = INTER_CONV + inter_row * ICONV_STRIDE_R

    # Preload Q conv weights & history taps
    cq = (M * H * (DV + DK) + head * DK + k_col).to(tl.int64)
    qw0 = tl.load(CONV_W + cq * W_STRIDE_C + 0).to(tl.float32)
    qw1 = tl.load(CONV_W + cq * W_STRIDE_C + 1).to(tl.float32)
    qw2 = tl.load(CONV_W + cq * W_STRIDE_C + 2).to(tl.float32)
    qw3 = tl.load(CONV_W + cq * W_STRIDE_C + 3).to(tl.float32)
    qh0 = tl.load(cpool_s + cq * CPOOL_STRIDE_C + 0, mask=active, other=0.0).to(tl.float32)
    qh1 = tl.load(cpool_s + cq * CPOOL_STRIDE_C + 1, mask=active, other=0.0).to(tl.float32)
    qh2 = tl.load(cpool_s + cq * CPOOL_STRIDE_C + 2, mask=active, other=0.0).to(tl.float32)

    # Preload j=0 K and V conv weights & history taps
    ck0 = (M * H * DV + head * DK + k_col).to(tl.int64)
    kw0_0 = tl.load(CONV_W + ck0 * W_STRIDE_C + 0).to(tl.float32)
    kw0_1 = tl.load(CONV_W + ck0 * W_STRIDE_C + 1).to(tl.float32)
    kw0_2 = tl.load(CONV_W + ck0 * W_STRIDE_C + 2).to(tl.float32)
    kw0_3 = tl.load(CONV_W + ck0 * W_STRIDE_C + 3).to(tl.float32)
    kh0_0 = tl.load(cpool_s + ck0 * CPOOL_STRIDE_C + 0, mask=active, other=0.0).to(tl.float32)
    kh0_1 = tl.load(cpool_s + ck0 * CPOOL_STRIDE_C + 1, mask=active, other=0.0).to(tl.float32)
    kh0_2 = tl.load(cpool_s + ck0 * CPOOL_STRIDE_C + 2, mask=active, other=0.0).to(tl.float32)

    cv0 = (head * DV + v_row).to(tl.int64)
    vw0_0 = tl.load(CONV_W + cv0 * W_STRIDE_C + 0, mask=v_ok, other=0.0).to(tl.float32)
    vw0_1 = tl.load(CONV_W + cv0 * W_STRIDE_C + 1, mask=v_ok, other=0.0).to(tl.float32)
    vw0_2 = tl.load(CONV_W + cv0 * W_STRIDE_C + 2, mask=v_ok, other=0.0).to(tl.float32)
    vw0_3 = tl.load(CONV_W + cv0 * W_STRIDE_C + 3, mask=v_ok, other=0.0).to(tl.float32)
    vh0_0 = tl.load(cpool_s + cv0 * CPOOL_STRIDE_C + 0, mask=live, other=0.0).to(tl.float32)
    vh0_1 = tl.load(cpool_s + cv0 * CPOOL_STRIDE_C + 1, mask=live, other=0.0).to(tl.float32)
    vh0_2 = tl.load(cpool_s + cv0 * CPOOL_STRIDE_C + 2, mask=live, other=0.0).to(tl.float32)

    if M == 2:
        ck1 = (M * H * DV + (H + head) * DK + k_col).to(tl.int64)
        kw1_0 = tl.load(CONV_W + ck1 * W_STRIDE_C + 0).to(tl.float32)
        kw1_1 = tl.load(CONV_W + ck1 * W_STRIDE_C + 1).to(tl.float32)
        kw1_2 = tl.load(CONV_W + ck1 * W_STRIDE_C + 2).to(tl.float32)
        kw1_3 = tl.load(CONV_W + ck1 * W_STRIDE_C + 3).to(tl.float32)
        kh1_0 = tl.load(cpool_s + ck1 * CPOOL_STRIDE_C + 0, mask=active, other=0.0).to(tl.float32)
        kh1_1 = tl.load(cpool_s + ck1 * CPOOL_STRIDE_C + 1, mask=active, other=0.0).to(tl.float32)
        kh1_2 = tl.load(cpool_s + ck1 * CPOOL_STRIDE_C + 2, mask=active, other=0.0).to(tl.float32)

        cv1 = ((H + head) * DV + v_row).to(tl.int64)
        vw1_0 = tl.load(CONV_W + cv1 * W_STRIDE_C + 0, mask=v_ok, other=0.0).to(tl.float32)
        vw1_1 = tl.load(CONV_W + cv1 * W_STRIDE_C + 1, mask=v_ok, other=0.0).to(tl.float32)
        vw1_2 = tl.load(CONV_W + cv1 * W_STRIDE_C + 2, mask=v_ok, other=0.0).to(tl.float32)
        vw1_3 = tl.load(CONV_W + cv1 * W_STRIDE_C + 3, mask=v_ok, other=0.0).to(tl.float32)
        vh1_0 = tl.load(cpool_s + cv1 * CPOOL_STRIDE_C + 0, mask=live, other=0.0).to(tl.float32)
        vh1_1 = tl.load(cpool_s + cv1 * CPOOL_STRIDE_C + 1, mask=live, other=0.0).to(tl.float32)
        vh1_2 = tl.load(cpool_s + cv1 * CPOOL_STRIDE_C + 2, mask=live, other=0.0).to(tl.float32)

    for t in tl.static_range(TOKENS):
        tok_idx = (seq * TOKENS + t).to(tl.int64)
        token_head = tok_idx * H + head
        raw_row = RAW + tok_idx * RAW_ROW_STRIDE

        tv = tl.load(RAW_TIME + tok_idx * TIME_ROW_STRIDE + head).to(tl.float32) + dt_b
        sp = tl.where(tv > 20.0, tv, libdevice.log1p(libdevice.exp(tv)))
        g_lin = libdevice.exp(tl.maximum(neg_exp_a * sp, -G_CLAMP))
        state *= g_lin
        b_tok_ptr = RAW_BETA + tok_idx * BETA_ROW_STRIDE

        # Householder update j=0
        xk0 = tl.load(raw_row + ck0)
        key0, kh0_0, kh0_1, kh0_2 = _conv_step_k4_inline(
            xk0, kw0_0, kw0_1, kw0_2, kw0_3, kh0_0, kh0_1, kh0_2, active
        )
        xv0 = tl.load(raw_row + cv0, mask=v_ok, other=0.0)
        val0, vh0_0, vh0_1, vh0_2 = _conv_step_k4_inline(
            xv0, vw0_0, vw0_1, vw0_2, vw0_3, vh0_0, vh0_1, vh0_2, active
        )
        if TOKENS > 1:
            ic_v0 = iconv_r + t * ICONV_STRIDE_W + cv0 * ICONV_STRIDE_C
            tl.store(ic_v0 + 0, vh0_0.to(tl.bfloat16), mask=live)
            tl.store(ic_v0 + 1, vh0_1.to(tl.bfloat16), mask=live)
            tl.store(ic_v0 + 2, xv0, mask=live)
            if write_qk_conv:
                ic_k0 = iconv_r + t * ICONV_STRIDE_W + ck0 * ICONV_STRIDE_C
                tl.store(ic_k0 + 0, kh0_0.to(tl.bfloat16), mask=active)
                tl.store(ic_k0 + 1, kh0_1.to(tl.bfloat16), mask=active)
                tl.store(ic_k0 + 2, xk0, mask=active)
        else:
            tl.store(cpool_s + cv0 * CPOOL_STRIDE_C + 0, vh0_0.to(tl.bfloat16), mask=live)
            tl.store(cpool_s + cv0 * CPOOL_STRIDE_C + 1, vh0_1.to(tl.bfloat16), mask=live)
            tl.store(cpool_s + cv0 * CPOOL_STRIDE_C + 2, xv0, mask=live)
            if write_qk_conv:
                tl.store(cpool_s + ck0 * CPOOL_STRIDE_C + 0, kh0_0.to(tl.bfloat16), mask=active)
                tl.store(cpool_s + ck0 * CPOOL_STRIDE_C + 1, kh0_1.to(tl.bfloat16), mask=active)
                tl.store(cpool_s + ck0 * CPOOL_STRIDE_C + 2, xk0, mask=active)

        key0 *= tl.rsqrt(tl.sum(key0 * key0, axis=0) + 1e-6)
        bv0 = tl.load(b_tok_ptr + head).to(tl.float32)
        beta0 = tl.div_rn(1.0, 1.0 + libdevice.exp(-bv0)).to(tl.bfloat16).to(tl.float32)
        delta0 = (val0 - tl.sum(state * key0[None, :], axis=1)) * beta0
        state += delta0[:, None] * key0[None, :]

        # Householder update j=1 (when M == 2)
        if M == 2:
            xk1 = tl.load(raw_row + ck1)
            key1, kh1_0, kh1_1, kh1_2 = _conv_step_k4_inline(
                xk1, kw1_0, kw1_1, kw1_2, kw1_3, kh1_0, kh1_1, kh1_2, active
            )
            xv1 = tl.load(raw_row + cv1, mask=v_ok, other=0.0)
            val1, vh1_0, vh1_1, vh1_2 = _conv_step_k4_inline(
                xv1, vw1_0, vw1_1, vw1_2, vw1_3, vh1_0, vh1_1, vh1_2, active
            )
            if TOKENS > 1:
                ic_v1 = iconv_r + t * ICONV_STRIDE_W + cv1 * ICONV_STRIDE_C
                tl.store(ic_v1 + 0, vh1_0.to(tl.bfloat16), mask=live)
                tl.store(ic_v1 + 1, vh1_1.to(tl.bfloat16), mask=live)
                tl.store(ic_v1 + 2, xv1, mask=live)
                if write_qk_conv:
                    ic_k1 = iconv_r + t * ICONV_STRIDE_W + ck1 * ICONV_STRIDE_C
                    tl.store(ic_k1 + 0, kh1_0.to(tl.bfloat16), mask=active)
                    tl.store(ic_k1 + 1, kh1_1.to(tl.bfloat16), mask=active)
                    tl.store(ic_k1 + 2, xk1, mask=active)
            else:
                tl.store(cpool_s + cv1 * CPOOL_STRIDE_C + 0, vh1_0.to(tl.bfloat16), mask=live)
                tl.store(cpool_s + cv1 * CPOOL_STRIDE_C + 1, vh1_1.to(tl.bfloat16), mask=live)
                tl.store(cpool_s + cv1 * CPOOL_STRIDE_C + 2, xv1, mask=live)
                if write_qk_conv:
                    tl.store(cpool_s + ck1 * CPOOL_STRIDE_C + 0, kh1_0.to(tl.bfloat16), mask=active)
                    tl.store(cpool_s + ck1 * CPOOL_STRIDE_C + 1, kh1_1.to(tl.bfloat16), mask=active)
                    tl.store(cpool_s + ck1 * CPOOL_STRIDE_C + 2, xk1, mask=active)

            key1 *= tl.rsqrt(tl.sum(key1 * key1, axis=0) + 1e-6)
            bv1 = tl.load(b_tok_ptr + H + head).to(tl.float32)
            beta1 = tl.div_rn(1.0, 1.0 + libdevice.exp(-bv1)).to(tl.bfloat16).to(tl.float32)
            delta1 = (val1 - tl.sum(state * key1[None, :], axis=1)) * beta1
            state += delta1[:, None] * key1[None, :]

        if TOKENS > 1:
            tl.store(
                scratch + t * INTER_TOKEN_STRIDE,
                state.to(INTERMEDIATE.dtype.element_ty),
                mask=live[:, None],
            )
        else:
            tl.store(address, state.to(POOL.dtype.element_ty), mask=live[:, None])

        # Query conv + readout
        xq = tl.load(raw_row + cq)
        query, qh0, qh1, qh2 = _conv_step_k4_inline(
            xq, qw0, qw1, qw2, qw3, qh0, qh1, qh2, active
        )
        if write_qk_conv:
            if TOKENS > 1:
                ic_q = iconv_r + t * ICONV_STRIDE_W + cq * ICONV_STRIDE_C
                tl.store(ic_q + 0, qh0.to(tl.bfloat16), mask=active)
                tl.store(ic_q + 1, qh1.to(tl.bfloat16), mask=active)
                tl.store(ic_q + 2, xq, mask=active)
            else:
                tl.store(cpool_s + cq * CPOOL_STRIDE_C + 0, qh0.to(tl.bfloat16), mask=active)
                tl.store(cpool_s + cq * CPOOL_STRIDE_C + 1, qh1.to(tl.bfloat16), mask=active)
                tl.store(cpool_s + cq * CPOOL_STRIDE_C + 2, xq, mask=active)

        query *= tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6) * (DK**-0.5)
        value = tl.sum(state * query[None, :], axis=1)
        tl.store(OUT + token_head * DV + v_row, value.to(tl.bfloat16), mask=v_ok)


def gdp_conv_decode_sm90(
    raw: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_pool: torch.Tensor,
    inter_conv: torch.Tensor | None,
    raw_time: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    g_clamp: float,
    state: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
    intermediate: torch.Tensor | None,
    intermediate_rows: torch.Tensor | None,
    tokens_per_decode: int,
    m: int,
    h: int,
    dk: int,
    dv: int,
    *,
    block_v: int | None = None,
) -> bool:
    """Fused 2-in-1 K=4 causal_conv1d + inline decay/beta + GDP decode (returns False if unsupported)."""
    if (
        m not in (1, 2)
        or conv_weight.shape[-1] != 4
        or not (1 <= tokens_per_decode <= 4)
        or not raw.is_cuda
        or raw.dtype != torch.bfloat16
        or raw.stride(-1) != 1
        or conv_weight.stride(-1) != 1
        or conv_pool.stride(-1) != 1
        or raw_time.stride(-1) != 1
        or raw_beta.stride(-1) != 1
    ):
        return False
    if tokens_per_decode > 1 and (
        inter_conv is None or intermediate is None or intermediate_rows is None or inter_conv.stride(-1) != 1
    ):
        return False
    decodes = slots.numel()
    bv = (16 if decodes * h >= 64 else 8) if block_v is None else int(block_v)
    ic_ref = inter_conv if inter_conv is not None else conv_pool
    _gdp_conv_decode_sm90_kernel[(decodes, h, triton.cdiv(dv, bv))](
        raw,
        conv_weight,
        conv_pool,
        ic_ref,
        raw_time,
        raw_beta,
        a_log,
        dt_bias,
        state,
        slots,
        out,
        intermediate if intermediate is not None else state,
        intermediate_rows if intermediate_rows is not None else slots,
        raw.stride(0),
        conv_weight.stride(0),
        conv_pool.stride(0),
        conv_pool.stride(1),
        ic_ref.stride(0),
        ic_ref.stride(1) if tokens_per_decode > 1 else 0,
        ic_ref.stride(2) if tokens_per_decode > 1 else ic_ref.stride(1),
        raw_time.stride(0),
        raw_beta.stride(0),
        float(g_clamp),
        SLOT_STRIDE=state.stride(0),
        HEAD_STRIDE=state.stride(1),
        INTER_ROW_STRIDE=intermediate.stride(0) if intermediate is not None else 0,
        INTER_TOKEN_STRIDE=intermediate.stride(1) if intermediate is not None else 0,
        TOKENS=tokens_per_decode,
        M=m,
        H=h,
        DK=dk,
        DV=dv,
        BLOCK_V=bv,
        num_warps=4,
    )
    return True

