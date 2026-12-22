# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Router logits, expert selection and selected weights in two launches.

``fused_router`` returns what ``routing_weights(x @ router.T, bias, topk, scale)`` returns.

Logits. Up to ``MAX_GEMV_ROWS`` rows, ``_router_partials`` multiplies the bf16 rows with the
bf16 router in FP32 (each product is exact, so only the order of the additions differs
from cuBLAS): ``SPLITS`` programs per 16-expert block each reduce one K range, and the
selection kernel adds the ``SPLITS`` partial sums in split order. Neither the K ranges nor
the order depend on the row count, so a row's logits do not depend on its batch. Larger
batches take the logits from cuBLAS, as the reference does.

Selection. ``_select_experts`` reproduces ``torch.topk(logits + bias, topk, sorted=False)``
on CUDA: keys are ATen's order-preserving radix keys (NaN largest, -0.0 below +0.0); the
experts strictly above the k-th largest key come first in ascending expert order, then the
experts equal to it in ascending expert order until ``topk`` are taken. Each chosen expert
stores its id and score at its output slot directly.

Weights. The sigmoid of each selected raw logit, the ATen-ordered sum, the 1e-20 guard and
the scale use the arithmetic of ``routing_tail.selected_weights``, so the weights have the
reference's bits for the same logits.
"""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

from .rubin_router_exact import rubin_router_logits
from .rubin_tcgen05 import is_sm107

MAX_TOPK = 32
#: Rows up to which the logits come from ``_router_partials`` instead of cuBLAS.
MAX_GEMV_ROWS = 128
_SM107_MAX_GEMV_ROWS = int(os.environ.get("SHORTCUT_RUBIN_ROUTER_MAX_GEMV_ROWS", "128"))
_BLOCK_E = 16
_BLOCK_K = 128


@triton.jit
def _router_partials(
    x,
    w,
    part,
    rows,
    hidden,
    x_stride,
    w_stride,
    k_per_split,
    E: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    expert = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    split = tl.program_id(1)
    row = tl.arange(0, BLOCK_T)
    acc = tl.zeros((BLOCK_T, BLOCK_E), tl.float32)
    k0 = split * k_per_split
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    for k in range(0, k_per_split, BLOCK_K):
        col = k0 + k + tl.arange(0, BLOCK_K)
        in_k = col < hidden
        xv = tl.load(
            x + row[:, None] * x_stride + col[None, :],
            mask=(row[:, None] < rows) & in_k[None, :],
            other=0.0,
        )
        wv = tl.load(w + expert[:, None] * w_stride + col[None, :], mask=in_k[None, :], other=0.0)
        acc = tl.dot(xv, tl.trans(wv), acc)
    out = part + (split * rows + row[:, None]).to(tl.int64) * E + expert[None, :]
    tl.store(out, acc, mask=row[:, None] < rows)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _select_experts(
    part,
    bias,
    weights,
    ids,
    split_stride,
    E: tl.constexpr,
    SPLITS: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, E)
    b_val = tl.load(bias + expert)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    logit = tl.load(part + row * E + expert)
    for split in tl.static_range(1, SPLITS):
        logit += tl.load(part + split * split_stride + row * E + expert)
    corrected = logit + b_val
    # ATen's TopKTypeConfig<float>::convert: flip every bit of a negative value, the sign
    # bit of a positive one; NaN becomes the largest key. The keys compare unsigned.
    bits = corrected.to(tl.uint32, bitcast=True)
    negative = (bits >> 31) != 0
    flip = tl.where(
        negative, tl.full((E,), 0xFFFFFFFF, tl.uint32), tl.full((E,), 0x80000000, tl.uint32)
    )
    key = tl.where(corrected == corrected, bits ^ flip, tl.full((E,), 0xFFFFFFFF, tl.uint32))
    kth = tl.max(
        tl.where(expert == TOPK - 1, tl.sort(key, descending=True), tl.zeros((E,), tl.uint32)),
        axis=0,
    )
    above = key > kth
    tie = key == kth
    n_above = tl.sum(above.to(tl.int32), axis=0)
    slot = tl.where(
        above,
        tl.cumsum(above.to(tl.int32), axis=0) - 1,
        n_above + tl.cumsum(tie.to(tl.int32), axis=0) - 1,
    )
    chosen = above | (tie & (slot < TOPK))
    # torch.sigmoid on FP32: 1 / (1 + expf(-x)) with an IEEE division.
    score = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-logit))
    # Every chosen expert writes its id and normalized weight directly from registers.
    out = row * TOPK + slot
    tl.store(ids + out, expert.to(tl.int32), mask=chosen)
    if TOPK == 1:
        tl.store(weights + out, score * SCALE, mask=chosen)
    else:
        total = tl.sum(tl.where(chosen, score, 0.0), axis=0)
        weight = tl.math.div_rn(score, total + 1e-20) * SCALE
        tl.store(weights + out, weight, mask=chosen)


def _splits(hidden: int) -> int:
    return max(1, min(8, hidden // 512))


def _sm107_router_config(rows: int, hidden: int, experts: int) -> tuple[int, int, int]:
    """212-SM tuned (splits, block_e, num_stages) for SM107 _router_partials."""
    if 16 < rows <= 64:
        block_e = 32 if experts % 32 == 0 else _BLOCK_E
        splits = max(1, min(8, hidden // 512))
        return splits, block_e, 4
    if rows <= 16:
        block_e = _BLOCK_E if experts % _BLOCK_E == 0 else (32 if experts % 32 == 0 else _BLOCK_E)
        e_blocks = max(1, experts // block_e)
        max_splits = max(1, 212 // e_blocks)
        splits = max(1, min(max_splits, hidden // 256))
        return splits, block_e, 3
    block_e = 32 if experts % 32 == 0 else _BLOCK_E
    splits = max(1, min(12, hidden // 256))
    return splits, block_e, 3


def router_partials(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``[SPLITS, rows, E]`` FP32 partial logits of ``x @ w.T``; the logits add them in order."""
    rows, hidden = x.shape
    experts = w.shape[0]
    if is_sm107(x.device):
        splits, block_e, num_stages = _sm107_router_config(rows, hidden, experts)
    else:
        splits = _splits(hidden)
        block_e = 32 if experts % 32 == 0 else _BLOCK_E
        num_stages = 4
    part = torch.empty((splits, rows, experts), dtype=torch.float32, device=x.device)
    k_per_split = triton.cdiv(triton.cdiv(hidden, splits), _BLOCK_K) * _BLOCK_K
    block_t = max(16, triton.next_power_of_2(rows))
    pdl = get_env_enable_pdl()
    _router_partials[(experts // block_e, splits)](
        x,
        w,
        part,
        rows,
        hidden,
        x.stride(0),
        w.stride(0),
        k_per_split,
        E=experts,
        BLOCK_T=block_t,
        BLOCK_E=block_e,
        BLOCK_K=_BLOCK_K,
        USE_PDL=pdl,
        num_warps=4,
        num_stages=num_stages,
        launch_pdl=pdl,
    )
    return part


def select_experts(part: torch.Tensor, bias: torch.Tensor, topk: int, scale: float):
    """``(weights, ids)`` of ``routing_weights(part.sum(0), bias, topk, scale)``.

    ``part`` is ``[splits, rows, experts]`` FP32 (the logits are its splits added in order),
    ``bias`` FP32 ``[experts]``; experts a power of two, ``1 <= topk <= 32``.
    """
    splits, rows, experts = part.shape
    weights = torch.empty((rows, topk), dtype=torch.float32, device=part.device)
    ids = torch.empty((rows, topk), dtype=torch.int32, device=part.device)
    pdl = get_env_enable_pdl()
    if experts >= 256:
        num_warps = 4 if (rows >= 512 and is_sm107(part.device)) else 8
    else:
        num_warps = 4
    _select_experts[(rows,)](
        part,
        bias,
        weights,
        ids,
        rows * experts,
        E=experts,
        SPLITS=splits,
        TOPK=topk,
        SCALE=float(scale),
        USE_PDL=pdl,
        num_warps=num_warps,
        launch_pdl=pdl,
    )
    return weights, ids


def fused_router(x, router, bias, topk: int, scale: float):
    """``(weights, ids)`` of ``routing_weights(x @ router, bias, topk, scale)``, or None.

    ``router`` is the decoder's ``[hidden, experts]`` view of the contiguous bf16
    ``[experts, hidden]`` router weight. None when the kernels do not take the call.
    """
    w = router.t()
    rows, hidden = x.shape
    experts = w.shape[0]
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and w.shape[1] == hidden
        and bias.dtype == torch.float32
        and bias.is_contiguous()
        and bias.numel() == experts
        and experts >= _BLOCK_E
        and experts & (experts - 1) == 0
        and 1 <= topk <= min(MAX_TOPK, experts)
        and rows > 0
    ):
        return None
    x = x.contiguous()
    if is_sm107(x.device):
        if rows <= 16:
            exact = rubin_router_logits(x, w)
            if exact is not None:
                return select_experts(exact.unsqueeze(0), bias, topk, scale)
        if rows <= _SM107_MAX_GEMV_ROWS:
            part = router_partials(x, w)
        else:
            part = cublas_mm(x, router, out_dtype=torch.float32).unsqueeze(0)
        return select_experts(part, bias, topk, scale)
    if rows <= MAX_GEMV_ROWS:
        part = router_partials(x, w)
    else:
        part = cublas_mm(x, router, out_dtype=torch.float32).unsqueeze(0)
    return select_experts(part, bias, topk, scale)
