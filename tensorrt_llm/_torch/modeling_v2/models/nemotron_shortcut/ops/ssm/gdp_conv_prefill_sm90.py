# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coalesced channel-last Triton causal conv1d (width=4, SiLU) + fused conv_state update for SM90."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _causal_conv1d_w4_silu_sm90_kernel(
    x_ptr,
    w_ptr,
    state_ptr,
    offsets_ptr,
    slots_ptr,
    resumed_ptr,
    out_ptr,
    x_stride_t,
    w_stride_c,
    s_stride_slot,
    s_stride_c,
    s_stride_k,
    o_stride_t,
    C,
    n_chunks,
    T_CHUNK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FUSE_STATE: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_rn = tl.program_id(1)
    r = pid_rn // n_chunks
    chunk = pid_rn - r * n_chunks

    t0 = tl.load(offsets_ptr + r)
    t1 = tl.load(offsets_ptr + r + 1)
    seq_len = t1 - t0
    c_start = chunk * T_CHUNK
    if c_start >= seq_len:
        return
    c_end = tl.minimum(c_start + T_CHUNK, seq_len)

    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = c < C
    c64 = c.to(tl.int64)

    w_base = w_ptr + c64 * w_stride_c
    w0 = tl.load(w_base + 0, mask=c_ok, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1, mask=c_ok, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2, mask=c_ok, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3, mask=c_ok, other=0.0).to(tl.float32)

    slot = tl.load(slots_ptr + r).to(tl.int64)
    has_init = (tl.load(resumed_ptr + r) != 0) & (slot >= 0)
    s_base = state_ptr + tl.maximum(slot, 0) * s_stride_slot + c64 * s_stride_c

    p0 = c_start - 3
    if p0 >= 0:
        h0 = tl.load(
            x_ptr + (t0 + p0).to(tl.int64) * x_stride_t + c64,
            mask=c_ok,
            other=0.0,
        ).to(tl.float32)
    elif has_init:
        h0 = tl.load(s_base + (3 + p0) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h0 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p1 = c_start - 2
    if p1 >= 0:
        h1 = tl.load(
            x_ptr + (t0 + p1).to(tl.int64) * x_stride_t + c64,
            mask=c_ok,
            other=0.0,
        ).to(tl.float32)
    elif has_init:
        h1 = tl.load(s_base + (3 + p1) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h1 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    p2 = c_start - 1
    if p2 >= 0:
        h2 = tl.load(
            x_ptr + (t0 + p2).to(tl.int64) * x_stride_t + c64,
            mask=c_ok,
            other=0.0,
        ).to(tl.float32)
    elif has_init:
        h2 = tl.load(s_base + (3 + p2) * s_stride_k, mask=c_ok, other=0.0).to(tl.float32)
    else:
        h2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    out_ty = out_ptr.dtype.element_ty
    k = c_start
    while k + 3 < c_end:
        t64_0 = (t0 + k).to(tl.int64)
        x0 = tl.load(x_ptr + t64_0 * x_stride_t + c64, mask=c_ok, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + (t64_0 + 1) * x_stride_t + c64, mask=c_ok, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + (t64_0 + 2) * x_stride_t + c64, mask=c_ok, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + (t64_0 + 3) * x_stride_t + c64, mask=c_ok, other=0.0).to(tl.float32)
        a0 = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x0
        a1 = w0 * h1 + w1 * h2 + w2 * x0 + w3 * x1
        a2 = w0 * h2 + w1 * x0 + w2 * x1 + w3 * x2
        a3 = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
        tl.store(
            out_ptr + t64_0 * o_stride_t + c64,
            (a0 * tl.sigmoid(a0)).to(out_ty),
            mask=c_ok,
            cache_modifier=".cs",
        )
        tl.store(
            out_ptr + (t64_0 + 1) * o_stride_t + c64,
            (a1 * tl.sigmoid(a1)).to(out_ty),
            mask=c_ok,
            cache_modifier=".cs",
        )
        tl.store(
            out_ptr + (t64_0 + 2) * o_stride_t + c64,
            (a2 * tl.sigmoid(a2)).to(out_ty),
            mask=c_ok,
            cache_modifier=".cs",
        )
        tl.store(
            out_ptr + (t64_0 + 3) * o_stride_t + c64,
            (a3 * tl.sigmoid(a3)).to(out_ty),
            mask=c_ok,
            cache_modifier=".cs",
        )
        h0 = x1
        h1 = x2
        h2 = x3
        k += 4

    while k < c_end:
        t64 = (t0 + k).to(tl.int64)
        xc = tl.load(x_ptr + t64 * x_stride_t + c64, mask=c_ok, other=0.0).to(tl.float32)
        acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc
        tl.store(
            out_ptr + t64 * o_stride_t + c64,
            (acc * tl.sigmoid(acc)).to(out_ty),
            mask=c_ok,
            cache_modifier=".cs",
        )
        h0 = h1
        h1 = h2
        h2 = xc
        k += 1

    if FUSE_STATE:
        if slot >= 0:
            st_ty = state_ptr.dtype.element_ty
            tl.store(s_base + 0 * s_stride_k, h0.to(st_ty), mask=c_ok)
            tl.store(s_base + 1 * s_stride_k, h1.to(st_ty), mask=c_ok)
            tl.store(s_base + 2 * s_stride_k, h2.to(st_ty), mask=c_ok)


@triton.jit
def _update_conv_state_w4_sm90_kernel(
    x_ptr,
    state_ptr,
    offsets_ptr,
    slots_ptr,
    resumed_ptr,
    x_stride_t,
    s_stride_slot,
    s_stride_c,
    s_stride_k,
    C,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    r = tl.program_id(1)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    if slot < 0:
        return
    t0 = tl.load(offsets_ptr + r)
    t1 = tl.load(offsets_ptr + r + 1)
    seq_len = t1 - t0
    if seq_len <= 0:
        return
    has_init = tl.load(resumed_ptr + r) != 0

    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = c < C
    c64 = c.to(tl.int64)
    s_base = state_ptr + slot * s_stride_slot + c64 * s_stride_c

    need_old = has_init & (seq_len < 3)
    o0 = tl.load(s_base + 0 * s_stride_k, mask=c_ok & need_old, other=0.0)
    o1 = tl.load(s_base + 1 * s_stride_k, mask=c_ok & need_old, other=0.0)
    o2 = tl.load(s_base + 2 * s_stride_k, mask=c_ok & need_old, other=0.0)

    q0 = seq_len - 3
    if q0 >= 0:
        v0 = tl.load(x_ptr + (t0 + q0).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0)
    elif has_init:
        v0 = tl.where(seq_len == 1, o1, o2)
    else:
        v0 = tl.zeros((BLOCK_C,), dtype=state_ptr.dtype.element_ty)

    q1 = seq_len - 2
    if q1 >= 0:
        v1 = tl.load(x_ptr + (t0 + q1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0)
    elif has_init:
        v1 = o2
    else:
        v1 = tl.zeros((BLOCK_C,), dtype=state_ptr.dtype.element_ty)

    v2 = tl.load(x_ptr + (t1 - 1).to(tl.int64) * x_stride_t + c64, mask=c_ok, other=0.0)

    tl.store(s_base + 0 * s_stride_k, v0, mask=c_ok)
    tl.store(s_base + 1 * s_stride_k, v1, mask=c_ok)
    tl.store(s_base + 2 * s_stride_k, v2, mask=c_ok)


def fast_causal_conv1d_fwd_sm90(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    out: torch.Tensor,
    longest: int,
) -> bool:
    """Coalesced channel-last causal conv1d (width=4, SiLU) + fused conv_state update."""
    if (
        not raw.is_cuda
        or weight.ndim != 2
        or weight.shape[1] != 4
        or raw.stride(1) != 1
        or out.stride(1) != 1
        or conv_state.ndim != 3
        or conv_state.shape[2] != 3
    ):
        return False
    n = slots.numel()
    c = raw.shape[1]
    if n == 0 or c == 0 or raw.shape[0] == 0:
        return True
    longest_i = max(1, int(longest))
    t_chunk = 64
    n_chunks = max(1, triton.cdiv(longest_i, t_chunk))
    fuse_state = n_chunks == 1
    block_c = 512
    grid_c = triton.cdiv(c, block_c)
    _causal_conv1d_w4_silu_sm90_kernel[(grid_c, n * n_chunks)](
        raw,
        weight,
        conv_state,
        offsets,
        slots,
        resumed,
        out,
        raw.stride(0),
        weight.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        out.stride(0),
        c,
        n_chunks,
        T_CHUNK=t_chunk,
        BLOCK_C=block_c,
        FUSE_STATE=fuse_state,
        num_warps=4,
    )
    if not fuse_state:
        upd_block_c = 256
        _update_conv_state_w4_sm90_kernel[(triton.cdiv(c, upd_block_c), n)](
            raw,
            conv_state,
            offsets,
            slots,
            resumed,
            raw.stride(0),
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            c,
            BLOCK_C=upd_block_c,
            num_warps=4,
        )
    return True
