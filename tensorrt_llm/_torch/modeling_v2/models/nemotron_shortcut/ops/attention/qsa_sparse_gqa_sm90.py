# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) coalesced BF16 paged token-sparse GQA with inline 1x128 FP8 o_proj quantization."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

_LOG2_E = tl.constexpr(1.4426950408889634)
_USE_QSA_SPLITK = os.environ.get("TLLM_SHORTCUT_SM90_QSA_SPLITK", "1") != "0"


@triton.jit(do_not_specialize=["num_rows", "m_pad"])
def _qsa_sparse_gqa_splitk_sm90_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    selected_tokens,
    request_indices,
    partial_output,
    partial_lse,
    output,
    aq_ptr,
    sa_ptr,
    softmax_scale,
    num_rows,
    m_pad,
    q_stride_row: tl.constexpr,
    q_stride_head: tl.constexpr,
    k_stride_page: tl.constexpr,
    k_stride_head: tl.constexpr,
    k_stride_token: tl.constexpr,
    v_stride_page: tl.constexpr,
    v_stride_head: tl.constexpr,
    v_stride_token: tl.constexpr,
    bt_stride_req: tl.constexpr,
    sel_stride_row: tl.constexpr,
    out_stride_row: tl.constexpr,
    out_stride_head: tl.constexpr,
    aq_stride_row: tl.constexpr,
    NUM_CACHE_PAGES: tl.constexpr,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    LOG2_TPB: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_PDL: tl.constexpr,
    WRITE_FP8: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    request = tl.load(request_indices + row).to(tl.int64)
    valid_request = (request >= 0) & (request < NUM_REQUESTS)
    safe_request = tl.minimum(tl.maximum(request, 0), NUM_REQUESTS - 1)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    token_offsets = tl.arange(0, BLOCK_N)
    query_heads = kv_head * GROUP_SIZE + head_offsets
    head_ok = head_offsets < GROUP_SIZE

    query_values = tl.load(
        q + row * q_stride_row + query_heads[:, None] * q_stride_head + dim_offsets[None, :],
        mask=head_ok[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    split_tile_start = (split * NUM_TILES) // NUM_SPLITS
    split_tile_end = ((split + 1) * NUM_TILES) // NUM_SPLITS

    score_scale = softmax_scale * _LOG2_E
    bt_row = block_table + safe_request * bt_stride_req
    sel_row = selected_tokens + row * sel_stride_row
    k_head_base = k_cache + kv_head * k_stride_head
    v_head_base = v_cache + kv_head * v_stride_head

    for tile in range(split_tile_start, split_tile_end):
        selected_columns = tile * BLOCK_N + token_offsets
        logical_tokens = tl.load(
            sel_row + selected_columns,
            mask=selected_columns < TOPK,
            other=-1,
        )
        safe_tokens = tl.maximum(logical_tokens, 0)
        if LOG2_TPB >= 0:
            logical_pages = safe_tokens >> LOG2_TPB
            token_in_page = (safe_tokens & (TOKENS_PER_BLOCK - 1)).to(tl.int64)
        else:
            logical_pages = safe_tokens // TOKENS_PER_BLOCK
            token_in_page = (safe_tokens % TOKENS_PER_BLOCK).to(tl.int64)
        valid = (
            valid_request
            & (selected_columns < TOPK)
            & (logical_tokens >= 0)
            & (logical_pages < PAGE_TABLE_WIDTH)
        )
        physical_pages = tl.load(
            bt_row + tl.minimum(logical_pages, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        ).to(tl.int64)
        valid &= (physical_pages >= 0) & (physical_pages < NUM_CACHE_PAGES)
        safe_pages = tl.maximum(physical_pages, 0)

        # Coalesced [BLOCK_N, HEAD_DIM] loads along contiguous dim_offsets for LDG.E.128.
        # Default L2 caching allows MTP draft tokens and clustered prefill queries to share KV pages.
        keys = tl.load(
            k_head_base
            + safe_pages[:, None] * k_stride_page
            + token_in_page[:, None] * k_stride_token
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        values = tl.load(
            v_head_base
            + safe_pages[:, None] * v_stride_page
            + token_in_page[:, None] * v_stride_token
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        scores = tl.dot(query_values, tl.trans(keys)) * score_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        next_max = tl.maximum(running_max, tl.max(scores, axis=1))
        correction = tl.where(
            next_max > -float("inf"),
            tl.math.exp2(running_max - next_max),
            0.0,
        )
        probabilities = tl.where(
            valid[None, :],
            tl.math.exp2(scores - next_max[:, None]),
            0.0,
        )
        accumulator = tl.dot(
            probabilities.to(tl.bfloat16),
            values,
            accumulator * correction[:, None],
        )
        running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
        running_max = next_max

    has_values = running_sum > 0
    normalized = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(running_sum[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_ok[:, None]
    if NUM_SPLITS == 1:
        if WRITE_FP8:
            val = normalized.to(tl.bfloat16).to(tl.float32)
            if HEAD_DIM == 128:
                amax = tl.maximum(tl.max(tl.abs(val), axis=1), 1e-12)
                sc = amax * (1.0 / 448.0)
                inv_sc = tl.div_rn(448.0, amax)
                q_fp8 = (val * inv_sc[:, None]).to(tl.float8e4nv)
                tl.store(
                    aq_ptr + row * aq_stride_row + query_heads[:, None] * 128 + dim_offsets[None, :],
                    q_fp8,
                    mask=output_mask,
                )
                tl.store(
                    sa_ptr + query_heads.to(tl.int64) * m_pad + row,
                    sc,
                    mask=head_ok,
                )
            else:
                GROUPS_D: tl.constexpr = HEAD_DIM // 128
                val3 = tl.reshape(val, (BLOCK_M, GROUPS_D, 128))
                amax = tl.maximum(tl.max(tl.abs(val3), axis=2), 1e-12)
                sc = amax * (1.0 / 448.0)
                inv_sc = tl.div_rn(448.0, amax)
                q_fp8 = tl.reshape((val3 * inv_sc[:, :, None]).to(tl.float8e4nv), (BLOCK_M, HEAD_DIM))
                tl.store(
                    aq_ptr
                    + row * aq_stride_row
                    + query_heads[:, None] * HEAD_DIM
                    + dim_offsets[None, :],
                    q_fp8,
                    mask=output_mask,
                )
                g_offs = tl.arange(0, GROUPS_D)
                tl.store(
                    sa_ptr + (query_heads[:, None] * GROUPS_D + g_offs[None, :]).to(tl.int64) * m_pad + row,
                    sc,
                    mask=output_mask,
                )
        else:
            tl.store(
                output + row * out_stride_row + query_heads[:, None] * out_stride_head + dim_offsets[None, :],
                normalized.to(tl.bfloat16),
                mask=output_mask,
            )
    else:
        partial_lse_values = tl.where(
            has_values,
            running_max + tl.math.log2(tl.maximum(running_sum, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output
            + ((split * num_rows + row) * NUM_QUERY_HEADS + query_heads[:, None]) * HEAD_DIM
            + dim_offsets[None, :],
            normalized,
            mask=output_mask,
        )
        tl.store(
            partial_lse + (split * num_rows + row) * NUM_QUERY_HEADS + query_heads,
            partial_lse_values,
            mask=head_ok,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_rows", "m_pad"])
def _qsa_merge_splitk_sm90_kernel(
    partial_output,
    partial_lse,
    output,
    aq_ptr,
    sa_ptr,
    num_rows,
    m_pad,
    out_stride_row: tl.constexpr,
    out_stride_head: tl.constexpr,
    aq_stride_row: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_PDL: tl.constexpr,
    WRITE_FP8: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    max_lse = tl.max(lse, axis=0)
    has_values = max_lse > -float("inf")
    weights = tl.math.exp2(tl.where(split_mask & has_values, lse - max_lse, -float("inf")))
    denominator = tl.sum(weights, axis=0)
    partials = tl.load(
        partial_output
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partials * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    if WRITE_FP8:
        val = merged.to(tl.bfloat16).to(tl.float32)
        if HEAD_DIM == 128:
            amax = tl.maximum(tl.max(tl.abs(val), axis=0), 1e-12)
            sc = amax * (1.0 / 448.0)
            inv_sc = tl.div_rn(448.0, amax)
            q_fp8 = (val * inv_sc).to(tl.float8e4nv)
            tl.store(aq_ptr + row * aq_stride_row + head * 128 + dim_offsets, q_fp8)
            tl.store(sa_ptr + head * m_pad + row, sc)
        else:
            GROUPS_D: tl.constexpr = HEAD_DIM // 128
            val2 = tl.reshape(val, (GROUPS_D, 128))
            amax = tl.maximum(tl.max(tl.abs(val2), axis=1), 1e-12)
            sc = amax * (1.0 / 448.0)
            inv_sc = tl.div_rn(448.0, amax)
            q_fp8 = tl.reshape((val2 * inv_sc[:, None]).to(tl.float8e4nv), (HEAD_DIM,))
            tl.store(aq_ptr + row * aq_stride_row + head * HEAD_DIM + dim_offsets, q_fp8)
            g_offs = tl.arange(0, GROUPS_D)
            tl.store(sa_ptr + (head * GROUPS_D + g_offs) * m_pad + row, sc)
    else:
        tl.store(
            output + row * out_stride_row + head * out_stride_head + dim_offsets,
            merged.to(tl.bfloat16),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _qsa_sm90_launch_config(
    rows: int,
    num_kv_heads: int,
    selected_width: int,
    head_dim: int = 128,
) -> tuple[int, int, int, int]:
    """Verified H200 (132-SM) launch config: (block_n, num_splits, num_warps, num_stages)."""
    use_bn64 = head_dim >= 256 and rows > 8 and selected_width >= 128
    block_n = (
        64
        if use_bn64
        else (128 if selected_width >= 128 else max(16, triton.next_power_of_2(max(1, selected_width))))
    )
    sp_tiles = triton.cdiv(selected_width, 128 if use_bn64 else block_n)
    base_ctas = rows * num_kv_heads
    sp = 1
    num_stages = 4 if use_bn64 else 2
    if _USE_QSA_SPLITK and sp_tiles >= 2 and 0 < base_ctas < 256:
        if use_bn64 and num_kv_heads == 2 and selected_width >= 1024 and 16 < rows <= 96:
            if rows <= 28:
                block_n = 32
                sp = 8
            elif rows <= 32:
                sp = 4
            elif rows <= 44:
                sp = 3
            elif rows <= 52:
                block_n = 32
                sp = 4
            elif rows <= 64:
                sp = 2
            else:
                sp = 3
        elif use_bn64 and num_kv_heads == 1 and selected_width >= 1024 and 64 < rows <= 96:
            sp = 3
            num_stages = 2
        else:
            target_sp = 256 // base_ctas
            while (sp << 1) <= target_sp and (sp << 1) <= 16 and (sp << 1) <= sp_tiles:
                sp <<= 1
    return block_n, sp, 4, num_stages


def qsa_sparse_gqa_bf16_sm90(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    selected_tokens: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    softmax_scale: float,
    *,
    return_fp8: bool = False,
    out_buf: torch.Tensor | None = None,
    block_n: int | None = None,
    num_splits: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run SM90 coalesced BF16 paged sparse GQA with optional bit-exact inline 1x128 FP8 output."""
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    dev = q.device

    if return_fp8:
        assert head_dim % 128 == 0, f"Inline FP8 o_proj requires head_dim % 128 == 0, got {head_dim}"
        H = num_q_heads * head_dim
        m_pad = ((rows + 3) // 4) * 4
        aq = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=dev)
        sa = torch.empty((H // 128, m_pad), dtype=torch.float32, device=dev)
        if rows == 0:
            return aq, sa
        output = q
    else:
        output = (
            out_buf.view(rows, num_q_heads, head_dim)
            if out_buf is not None
            else torch.empty_like(q)
        )
        if rows == 0:
            return output
        m_pad = 0
        aq = output
        sa = output

    cfg_bn, cfg_sp, cfg_nw, cfg_ns = _qsa_sm90_launch_config(
        rows, num_kv_heads, selected_tokens.shape[1], head_dim
    )
    bn = cfg_bn if block_n is None else int(block_n)
    sp = cfg_sp if num_splits is None else int(num_splits)
    nw = cfg_nw if num_warps is None else int(num_warps)
    ns = cfg_ns if num_stages is None else int(num_stages)
    num_tiles = triton.cdiv(selected_tokens.shape[1], bn)
    sp = max(1, min(sp, num_tiles))
    log2_tpb = (
        (tokens_per_block.bit_length() - 1)
        if (tokens_per_block > 0 and (tokens_per_block & (tokens_per_block - 1)) == 0)
        else -1
    )
    use_pdl = sp > 1 and rows <= 32 and get_env_enable_pdl()

    if sp == 1:
        partial_output = output
        partial_lse = output
    else:
        partial_output = torch.empty((sp, rows, num_q_heads, head_dim), dtype=torch.float32, device=dev)
        partial_lse = torch.empty((sp, rows, num_q_heads), dtype=torch.float32, device=dev)

    _qsa_sparse_gqa_splitk_sm90_kernel[(rows, num_kv_heads, sp)](
        q,
        k_cache,
        v_cache,
        block_table,
        selected_tokens,
        request_indices,
        partial_output,
        partial_lse,
        output,
        aq,
        sa,
        softmax_scale,
        rows,
        m_pad,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        block_table.stride(0),
        selected_tokens.stride(0),
        output.stride(0),
        output.stride(1),
        aq.stride(0) if return_fp8 else 0,
        NUM_CACHE_PAGES=k_cache.shape[0],
        NUM_REQUESTS=block_table.shape[0],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        NUM_QUERY_HEADS=num_q_heads,
        TOKENS_PER_BLOCK=tokens_per_block,
        LOG2_TPB=log2_tpb,
        TOPK=selected_tokens.shape[1],
        NUM_SPLITS=sp,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=bn,
        HEAD_DIM=head_dim,
        USE_PDL=use_pdl,
        WRITE_FP8=return_fp8,
        num_warps=nw,
        num_stages=ns,
        launch_pdl=use_pdl,
    )
    if sp > 1:
        _qsa_merge_splitk_sm90_kernel[(rows, num_q_heads)](
            partial_output,
            partial_lse,
            output,
            aq,
            sa,
            rows,
            m_pad,
            output.stride(0),
            output.stride(1),
            aq.stride(0) if return_fp8 else 0,
            NUM_QUERY_HEADS=num_q_heads,
            NUM_SPLITS=sp,
            BLOCK_SPLITS=triton.next_power_of_2(sp),
            HEAD_DIM=head_dim,
            USE_PDL=use_pdl,
            WRITE_FP8=return_fp8,
            num_warps=2 if sp <= 4 else 4,
            num_stages=1,
            launch_pdl=use_pdl,
        )
    return (aq, sa) if return_fp8 else output
