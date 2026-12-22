# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-launch Triton acceptance kernel for one-model MTP pure-decode steps."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

MAX_BATCH = 256
MAX_DRAFT_LEN = 8


@triton.jit
def _fused_accept_kernel(
    target_ptr,
    draft_ptr,
    counter_ptr,
    pool_ptr,
    accepted_ptr,
    num_accepted_ptr,
    input_ids_ptr,
    frac,
    counter_stride,
    slot_stride,
    pool_mask,
    B: tl.constexpr,
    K: tl.constexpr,
    FORCE_MODE: tl.constexpr,
    BASE_TOTAL: tl.constexpr,
    MAX_TOTAL: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    offs_b = tl.arange(0, BLOCK_B)
    offs_k = tl.arange(0, BLOCK_K)
    mask_b = offs_b < B
    row_mask = mask_b[:, None] & (offs_k[None, :] < K + 1)
    flat = offs_b[:, None] * (K + 1) + offs_k[None, :]
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    target = tl.load(target_ptr + flat, mask=row_mask, other=0)
    target32 = target.to(tl.int32)
    tl.store(accepted_ptr + flat, target32, mask=row_mask)
    tl.store(input_ids_ptr + flat, target32, mask=row_mask)

    draft_mask = mask_b[:, None] & (offs_k[None, :] < K)
    draft = tl.load(draft_ptr + offs_b[:, None] * K + offs_k[None, :], mask=draft_mask, other=0)
    mismatch = draft_mask & (draft.to(tl.int64) != target.to(tl.int64))
    num_accepted = 1 + tl.min(tl.where(mismatch, offs_k[None, :], K), 1)

    if FORCE_MODE == 1:
        num_accepted = tl.full((BLOCK_B,), BASE_TOTAL, tl.int32)
    elif FORCE_MODE == 2:
        counter = tl.load(counter_ptr) + 1
        tl.store(counter_ptr, counter)
        index = (counter * counter_stride + offs_b.to(tl.int64) * slot_stride) & pool_mask
        draw = tl.load(pool_ptr + index, mask=mask_b, other=1.0)
        extra = (draw < frac).to(tl.int32)
        num_accepted = tl.minimum(BASE_TOTAL + extra, MAX_TOTAL)
    tl.store(num_accepted_ptr + offs_b, num_accepted, mask=mask_b)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_accept(
    target_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    counter: torch.Tensor,
    pool: torch.Tensor,
    *,
    batch_size: int,
    draft_len: int,
    force_mode: int,
    base_total: int,
    frac: float,
    counter_stride: int,
    slot_stride: int,
    pool_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict MTP acceptance + forced-acceptance override + flattened draft-0 input_ids in 1 launch."""
    device = target_tokens.device
    accepted = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=device)
    num_accepted = torch.empty((batch_size,), dtype=torch.int32, device=device)
    input_ids = torch.empty((batch_size * (draft_len + 1),), dtype=torch.int32, device=device)
    pdl = get_env_enable_pdl()
    _fused_accept_kernel[(1,)](
        target_tokens,
        draft_tokens,
        counter,
        pool,
        accepted,
        num_accepted,
        input_ids,
        float(frac),
        int(counter_stride),
        int(slot_stride),
        int(pool_size - 1),
        B=batch_size,
        K=draft_len,
        FORCE_MODE=force_mode,
        BASE_TOTAL=base_total,
        MAX_TOTAL=draft_len + 1,
        BLOCK_B=max(2, triton.next_power_of_2(batch_size)),
        BLOCK_K=max(2, triton.next_power_of_2(draft_len + 1)),
        USE_PDL=pdl,
        num_warps=1,
        launch_pdl=pdl,
    )
    return accepted, num_accepted, input_ids
