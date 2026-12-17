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
    state = tl.load(address, mask=live[:, None], other=0.0).to(tl.float32)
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
            tl.store(scratch + t * INTER_TOKEN_STRIDE, state, mask=live[:, None])
        else:
            tl.store(address, state, mask=live[:, None])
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
    block_v = 16 if decodes * h >= 64 else 8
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
):
    seq, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(SLOTS + seq).to(tl.int64)
    k_col = tl.arange(0, DK)
    v_row = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    address = POOL + slot * SLOT_STRIDE + head * HEAD_STRIDE + v_row[:, None] * DK + k_col[None, :]
    live = (slot >= 0) & (v_row < DV)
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
            tl.store(scratch + t * INTER_TOKEN_STRIDE, state, mask=live[:, None])
        else:
            tl.store(address, state, mask=live[:, None])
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
    decodes = slots.numel()
    _, m, h, dk = k.shape
    dv = v.shape[-1]
    block_v = 16 if decodes * h >= 64 else 8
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
        num_warps=4,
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
        from tensorrt_llm._torch.modules.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        from tensorrt_llm._torch.modules.fla.chunk_o import chunk_fwd_o
        from tensorrt_llm._torch.modules.fla.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
        from tensorrt_llm._torch.modules.fla.index import prepare_chunk_indices
        from tensorrt_llm._torch.modules.fla.solve_tril import solve_tril
        from tensorrt_llm._torch.modules.fla.wy_fast import recompute_w_u_fwd

        return (
            prepare_chunk_indices,
            chunk_scaled_dot_kkt_fwd,
            solve_tril,
            recompute_w_u_fwd,
            chunk_gated_delta_rule_fwd_h,
            chunk_fwd_o,
        )
    except ImportError as err:
        logger.info(f"FLA chunked GDR stages unavailable: {err}")
        return None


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


def _run_fla_chunked_gdr_monotonic(
    ops,
    q_pack: torch.Tensor,
    k_pack: torch.Tensor,
    v_pack: torch.Tensor,
    g_pack: torch.Tensor,
    b_pack: torch.Tensor,
    scale: float,
    pool: torch.Tensor,
    slots: torch.Tensor,
    cu: torch.Tensor,
) -> torch.Tensor:
    (
        prepare_chunk_indices,
        chunk_scaled_dot_kkt_fwd,
        solve_tril,
        recompute_w_u_fwd,
        chunk_gated_delta_rule_fwd_h,
        chunk_fwd_o,
    ) = ops
    bt = 64
    h = g_pack.shape[-1]
    h_pad = triton.next_power_of_2(max(h, 16))
    chunk_indices = prepare_chunk_indices(cu, bt)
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
    o_pack = chunk_fwd_o(
        q=q_pack,
        k=k_pack,
        v=v_new,
        h=h_chunks,
        g=g_cumsum,
        scale=scale,
        cu_seqlens=cu,
    )
    return o_pack.to(q_pack.dtype)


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
    zero = tl.zeros((BLOCK,), dtype=tl.float32)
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
        q = torch.zeros((1, vt, h, dk), dtype=torch.bfloat16, device=device)
        k = torch.zeros((1, vt, h, dk), dtype=torch.bfloat16, device=device)
        v = torch.zeros((1, vt, h, dv), dtype=torch.bfloat16, device=device)
        g = torch.zeros((1, vt, h), dtype=torch.float32, device=device)
        b = torch.zeros((1, vt, h), dtype=torch.float32, device=device)
        pool = torch.zeros((2, h, dv, dk), dtype=pool_dtype, device=device)
        slots = torch.zeros((1,), dtype=torch.int32, device=device)
        cu = torch.tensor([0, vt], dtype=torch.long, device=device)
        _run_fla_chunked_gdr_monotonic(ops, q, k, v, g, b, dk**-0.5, pool, slots, cu)
        torch.cuda.synchronize(device)
        logger.info(
            f"Nemotron Shortcut SM90 FLA chunked GDP prefill warmed (H={h}, M={m}, pool={pool_dtype})"
        )
    except Exception as err:
        _FLA_STATE["disabled"] = True
        logger.warning(f"Nemotron Shortcut SM90 FLA chunked GDP prefill disabled: {err}")


def chunked_gdp_prefill_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    long_bounds: torch.Tensor,
    longest_context: int,
    virt_bounds: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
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
    q_pack = torch.empty((1, VT, H, DK), dtype=torch.bfloat16, device=dev)
    k_pack = torch.empty((1, VT, H, DK), dtype=torch.bfloat16, device=dev)
    v_pack = torch.empty((1, VT, H, DV), dtype=torch.bfloat16, device=dev)
    g_pack = torch.empty((1, VT, H), dtype=torch.float32, device=dev)
    b_pack = torch.empty((1, VT, H), dtype=torch.float32, device=dev)

    block_t = 4 if T >= 256 else 1
    _pack_gdp_for_fla_kernel[(triton.cdiv(T, block_t), H)](
        q,
        k,
        v,
        log_decay,
        beta,
        q_pack,
        k_pack,
        v_pack,
        g_pack,
        b_pack,
        T,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        log_decay.stride(0),
        beta.stride(0),
        H=H,
        M=M,
        DK=DK,
        DV=DV,
        BLOCK_T=block_t,
        num_warps=4,
    )

    _zero_fresh_states(pool, slots, resumed)
    cu = virt_bounds if virt_bounds is not None else (long_bounds * M)
    try:
        o_pack = _run_fla_chunked_gdr_monotonic(
            ops, q_pack, k_pack, v_pack, g_pack, b_pack, DK**-0.5, pool, slots, cu
        )
    except Exception as err:
        _FLA_STATE["disabled"] = True
        logger.warning(f"Nemotron Shortcut SM90 FLA chunked GDP prefill disabled: {err}")
        return None
    if out_buf is not None and out_buf.is_contiguous() and out_buf.dtype == o_pack.dtype:
        _extract_last_m_kernel[(triton.cdiv(T, block_t), H)](
            o_pack,
            out_buf,
            T,
            H=H,
            M=M,
            DV=DV,
            BLOCK_T=block_t,
            num_warps=4,
        )
        return out_buf
    return o_pack.squeeze(0).view(T, M, H, DV)[:, -1].contiguous()
