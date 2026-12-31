# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer compact NVFP4 KV-cache sparse GQA attention for SM10x."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

_FI_COMPACT_CACHE: list[Any] = []
_FI_COMPACT_WS: dict[int, _FiCompactWorkspace] = {}
_FI_COMPACT_LOGGED: set[str] = set()
_TRTLLM_WS_BYTES = 256 * 1024 * 1024
_BITMAP_WORD_BITS = tl.constexpr(32)
_NUMBER_WORDS_PER_STEP = tl.constexpr(1024)


@triton.jit
def _fi_bitmap_popcount(words):
    """Return the set-bit count for each int32 bitmap word."""
    x = words.to(tl.uint32, bitcast=True)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) >> 24).to(tl.int32)


@triton.jit
def _compact_number_kernel_synced(
    Bitmap,
    Prefix,
    Sizes,
    Ends,
    GroupDense,
    WORDS,
    HAS_DENSE: tl.constexpr,
):
    """Number selected bitmap keys and synchronize all warps before clearing the end word."""
    group = tl.program_id(0).to(tl.int64)
    bitmap = Bitmap + group * (WORDS + 1)
    end = tl.load(bitmap + WORDS)
    tl.store(Ends + group, end)
    tl.debug_barrier()
    tl.store(bitmap + WORDS, end * 0)
    dense = False
    if HAS_DENSE:
        dense = tl.load(GroupDense + group) != 0
    if dense:
        tl.store(Sizes + group, end)
    else:
        words = (end + _BITMAP_WORD_BITS - 1) // _BITMAP_WORD_BITS
        total = end * 0
        for first in range(0, words, _NUMBER_WORDS_PER_STEP):
            word = first + tl.arange(0, _NUMBER_WORDS_PER_STEP)
            inside = word < words
            counts = _fi_bitmap_popcount(tl.load(bitmap + word, mask=inside, other=0))
            below = total + tl.cumsum(counts, 0) - counts
            tl.store(Prefix + group * WORDS + word, below, mask=inside)
            total += tl.sum(counts, 0)
        tl.store(Sizes + group, total)


def _patch_fi_compact_number_kernel() -> None:
    """Install the barrier-synchronized compact_number_kernel in FlashInfer SDSA."""
    try:
        import flashinfer.sdsa._token_sparse_nvfp4 as fi_ts
    except Exception:
        return
    if getattr(fi_ts, "compact_number_kernel", None) is _compact_number_kernel_synced:
        return
    fi_ts.compact_number_kernel = _compact_number_kernel_synced


def resolve_fi_compact_attn() -> dict[str, Any] | None:
    """Probe FlashInfer compact NVFP4 KV-cache and TRTLLM-GEN decode support once."""
    if _FI_COMPACT_CACHE:
        return _FI_COMPACT_CACHE[0]
    try:
        from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.sdsa.token_sparse import (
            compact_nvfp4_bitmap_numel,
            compact_nvfp4_kv_cache,
            compact_nvfp4_scratch_numel,
        )
        from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

        if not is_cute_dsl_experimental_available():
            _FI_COMPACT_CACHE.append(None)
            return None
        _patch_fi_compact_number_kernel()
        bundle = {
            "compact_nvfp4_kv_cache": compact_nvfp4_kv_cache,
            "compact_nvfp4_bitmap_numel": compact_nvfp4_bitmap_numel,
            "compact_nvfp4_scratch_numel": compact_nvfp4_scratch_numel,
            "trtllm_batch_decode_with_kv_cache": trtllm_batch_decode_with_kv_cache,
            "get_counter_bytes": get_trtllm_gen_multi_ctas_kv_counter_bytes,
        }
    except Exception:
        bundle = None
    _FI_COMPACT_CACHE.append(bundle)
    return bundle


def fi_compact_attn_enabled() -> bool:
    """Return whether FlashInfer compact NVFP4 attention is enabled."""
    return os.environ.get("TRTLLM_NEMOTRON_FI_COMPACT_ATTN", "1") != "0"


def fi_compact_decode_min_rows() -> int:
    """Return the minimum decode row count for compact NVFP4 attention."""
    try:
        return max(1, int(os.environ.get("TRTLLM_NEMOTRON_FI_COMPACT_ATTN_DECODE_MIN_ROWS", "96")))
    except ValueError:
        return 96


def fi_compact_ctx_min_rows() -> int:
    """Return the minimum context row count for compact NVFP4 attention."""
    try:
        return max(1, int(os.environ.get("TRTLLM_NEMOTRON_FI_COMPACT_ATTN_CTX_MIN_ROWS", "1024")))
    except ValueError:
        return 1024


def fi_compact_override_dense_kv_threshold() -> int:
    """Return the dense KV-head token threshold above which compact attention takes over."""
    try:
        return max(
            0, int(os.environ.get("TRTLLM_NEMOTRON_FI_COMPACT_DENSE_KV_THRESHOLD", str(1 << 20)))
        )
    except ValueError:
        return 1 << 20


def fi_compact_override_dense(dense_kv_tokens: int) -> bool:
    """Return whether compact NVFP4 attention replaces dense context attention."""
    raw = os.environ.get("TRTLLM_NEMOTRON_FI_COMPACT_ATTN_OVERRIDE_DENSE")
    if raw is not None:
        return raw == "1"
    return dense_kv_tokens > fi_compact_override_dense_kv_threshold()


def fi_compact_region_rows() -> int:
    """Return the row capacity of the shared FP8 converted KV region."""
    try:
        return max(
            65536, int(os.environ.get("TRTLLM_NEMOTRON_FI_COMPACT_REGION_ROWS", str(1 << 20)))
        )
    except ValueError:
        return 1 << 20


@triton.jit
def _fi_q_amax_kernel(
    q_ptr,
    q_amax_ptr,
    n_rows,
    q_stride_row,
    q_stride_head,
    Q_PER_KV: tl.constexpr,
    Q_PER_KV_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    kv_h = tl.program_id(1)
    h_offs = tl.arange(0, Q_PER_KV_PAD)
    d_offs = tl.arange(0, HEAD_DIM)
    mask = h_offs[:, None] < Q_PER_KV
    row_max = tl.full([], 0.0, tl.float32)
    base_r = tl.program_id(0) * BLOCK_R
    for ri in range(BLOCK_R):
        r = base_r + ri
        if r < n_rows:
            ptrs = (
                q_ptr
                + r.to(tl.int64) * q_stride_row
                + (kv_h * Q_PER_KV + h_offs[:, None]).to(tl.int64) * q_stride_head
                + d_offs[None, :]
            )
            vals = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals)))
    tl.atomic_max(q_amax_ptr + kv_h, row_max.to(tl.int32, bitcast=True))


@triton.jit
def _fi_q_quant_and_scales_kernel(
    q_ptr,
    q_amax_ptr,
    kv_scales_ptr,
    q_fp8_ptr,
    bmm1_scales_ptr,
    bmm2_scales_ptr,
    softmax_scale,
    q_stride_row,
    q_stride_head,
    dst_stride_kv,
    dst_stride_row,
    Q_PER_KV: tl.constexpr,
    Q_PER_KV_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    r = tl.program_id(0)
    kv_h = tl.program_id(1)
    amax = tl.load(q_amax_ptr + kv_h).to(tl.float32, bitcast=True)
    amax = tl.maximum(amax, 1e-12)
    if r == 0:
        k_qo = tl.load(kv_scales_ptr + 1)
        v_qo = tl.load(kv_scales_ptr + 2)
        tl.store(bmm1_scales_ptr + kv_h, softmax_scale * 6.0 * k_qo * (amax * (1.0 / 448.0)))
        tl.store(bmm2_scales_ptr + kv_h, 6.0 * v_qo)
    inv_s = 448.0 / amax
    h_offs = tl.arange(0, Q_PER_KV_PAD)
    d_offs = tl.arange(0, HEAD_DIM)
    mask = h_offs[:, None] < Q_PER_KV
    src_ptrs = (
        q_ptr
        + r.to(tl.int64) * q_stride_row
        + (kv_h * Q_PER_KV + h_offs[:, None]).to(tl.int64) * q_stride_head
        + d_offs[None, :]
    )
    vals = tl.load(src_ptrs, mask=mask, other=0.0).to(tl.float32)
    q_fp8 = tl.clamp(vals * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    dst_ptrs = (
        q_fp8_ptr
        + kv_h.to(tl.int64) * dst_stride_kv
        + r.to(tl.int64) * dst_stride_row
        + h_offs[:, None].to(tl.int64) * HEAD_DIM
        + d_offs[None, :]
    )
    tl.store(dst_ptrs, q_fp8, mask=mask)


@triton.jit
def _fi_head_concat_kernel(
    y_heads_ptr,
    sl_out_ptr,
    out_ptr,
    fp8_out_ptr,
    fp8_scale_ptr,
    src_stride_kv,
    src_stride_row,
    out_stride_row,
    out_stride_head,
    Q_PER_KV: tl.constexpr,
    Q_PER_KV_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUANT_FP8: tl.constexpr,
):
    r = tl.program_id(0)
    kv_h = tl.program_id(1)
    h_offs = tl.arange(0, Q_PER_KV_PAD)
    d_offs = tl.arange(0, HEAD_DIM)
    mask = h_offs[:, None] < Q_PER_KV
    seq_len = tl.load(sl_out_ptr + r)
    dst_off = (
        r.to(tl.int64) * out_stride_row
        + (kv_h * Q_PER_KV + h_offs[:, None]).to(tl.int64) * out_stride_head
        + d_offs[None, :]
    )
    if seq_len == 0:
        zeros = tl.zeros((Q_PER_KV_PAD, HEAD_DIM), dtype=tl.bfloat16)
        tl.store(out_ptr + dst_off, zeros, mask=mask)
        if QUANT_FP8:
            z_u8 = tl.zeros((Q_PER_KV_PAD, HEAD_DIM), dtype=tl.uint8)
            tl.store(fp8_out_ptr + dst_off, z_u8, mask=mask)
        return
    src_ptrs = (
        y_heads_ptr
        + kv_h.to(tl.int64) * src_stride_kv
        + r.to(tl.int64) * src_stride_row
        + h_offs[:, None].to(tl.int64) * HEAD_DIM
        + d_offs[None, :]
    )
    vals = tl.load(src_ptrs, mask=mask, other=0.0)
    tl.store(out_ptr + dst_off, vals, mask=mask)
    if QUANT_FP8:
        inv_s = tl.math.div_rn(1.0, tl.load(fp8_scale_ptr))
        q_val = tl.clamp(vals.to(tl.float32) * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(fp8_out_ptr + dst_off, q_val.to(tl.uint8, bitcast=True), mask=mask)


@triton.jit
def _fi_zero_empty_rows_kernel(
    out_ptr,
    sl_out_ptr,
    out_stride_row,
    out_stride_head,
    Q_HEADS: tl.constexpr,
    Q_HEADS_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    r = tl.program_id(0)
    if tl.load(sl_out_ptr + r) != 0:
        return
    h_offs = tl.arange(0, Q_HEADS_PAD)
    d_offs = tl.arange(0, HEAD_DIM)
    mask = h_offs[:, None] < Q_HEADS
    dst_off = (
        r.to(tl.int64) * out_stride_row
        + h_offs[:, None].to(tl.int64) * out_stride_head
        + d_offs[None, :]
    )
    zeros = tl.zeros((Q_HEADS_PAD, HEAD_DIM), dtype=tl.bfloat16)
    tl.store(out_ptr + dst_off, zeros, mask=mask)


def _quantize_q_and_scales(
    q: torch.Tensor,
    kv_scales: torch.Tensor,
    softmax_scale: float,
    q_amax_i32: torch.Tensor,
    q_fp8: torch.Tensor,
    bmm1_scales: torch.Tensor,
    bmm2_scales: torch.Tensor,
    kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    *,
    block_r: int | None = None,
) -> None:
    """Quantize BF16 queries per KV head to FP8 E4M3 and compute TRTLLM-GEN scales."""
    n_rows = q.shape[0]
    q_per_kv_pad = triton.next_power_of_2(q_per_kv)
    if block_r is None:
        block_r = 1 if n_rows <= 512 else 4
    q_amax_i32.zero_()
    _fi_q_amax_kernel[(triton.cdiv(n_rows, block_r), kv_heads)](
        q,
        q_amax_i32,
        n_rows,
        q.stride(0),
        q.stride(1),
        Q_PER_KV=q_per_kv,
        Q_PER_KV_PAD=q_per_kv_pad,
        HEAD_DIM=head_dim,
        BLOCK_R=block_r,
    )
    _fi_q_quant_and_scales_kernel[(n_rows, kv_heads)](
        q,
        q_amax_i32,
        kv_scales,
        q_fp8,
        bmm1_scales,
        bmm2_scales,
        softmax_scale,
        q.stride(0),
        q.stride(1),
        q_fp8.stride(0),
        q_fp8.stride(1),
        Q_PER_KV=q_per_kv,
        Q_PER_KV_PAD=q_per_kv_pad,
        HEAD_DIM=head_dim,
    )


def _concat_heads_and_quantize(
    y_heads: torch.Tensor,
    sl_out: torch.Tensor,
    out: torch.Tensor,
    kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    fp8_out: torch.Tensor | None = None,
    fp8_scale: torch.Tensor | None = None,
) -> None:
    """Transpose per-KV-head BF16 outputs into [n, q_heads, head_dim] and optional FP8."""
    n_rows = out.shape[0]
    q_per_kv_pad = triton.next_power_of_2(q_per_kv)
    quant_fp8 = (
        fp8_out is not None
        and fp8_scale is not None
        and out.is_contiguous()
        and fp8_out.is_contiguous()
    )
    fp8_u8 = fp8_out.view(torch.uint8) if quant_fp8 else out
    scale_arg = fp8_scale if quant_fp8 else out
    _fi_head_concat_kernel[(n_rows, kv_heads)](
        y_heads,
        sl_out,
        out,
        fp8_u8,
        scale_arg,
        y_heads.stride(0),
        y_heads.stride(1),
        out.stride(0),
        out.stride(1),
        Q_PER_KV=q_per_kv,
        Q_PER_KV_PAD=q_per_kv_pad,
        HEAD_DIM=head_dim,
        QUANT_FP8=quant_fp8,
    )


def _zero_empty_rows(
    out: torch.Tensor,
    sl_out: torch.Tensor,
    q_heads: int,
    head_dim: int,
) -> None:
    """Zero BF16 output rows whose compacted KV length is zero."""
    n_rows = out.shape[0]
    _fi_zero_empty_rows_kernel[(n_rows,)](
        out,
        sl_out,
        out.stride(0),
        out.stride(1),
        Q_HEADS=q_heads,
        Q_HEADS_PAD=triton.next_power_of_2(q_heads),
        HEAD_DIM=head_dim,
    )


class _FiCompactWorkspace:
    """Reusable per-device buffers for compact NVFP4 KV conversion and attention."""

    def __init__(self, device: torch.device, head_dim: int, region_rows: int) -> None:
        self.device = device
        self.head_dim = head_dim
        self.region_rows = region_rows
        self.converted = torch.empty(
            (region_rows + 1, 1, 1, 2 * head_dim), dtype=torch.float8_e4m3fn, device=device
        )
        self.converted[region_rows].zero_()
        self.keys_fp8, self.vals_fp8 = self.converted.chunk(2, dim=-1)
        self.trtllm_ws = torch.empty((_TRTLLM_WS_BYTES,), dtype=torch.uint8, device=device)
        self.bt_out: torch.Tensor | None = None
        self.sl_out: torch.Tensor | None = None
        self.scratch: torch.Tensor | None = None
        self.bitmap: torch.Tensor | None = None
        self.counters: torch.Tensor | None = None
        self.q_fp8: torch.Tensor | None = None
        self.y_heads: torch.Tensor | None = None
        self.q_amax_i32: torch.Tensor | None = None
        self.bmm1_scales: torch.Tensor | None = None
        self.bmm2_scales: torch.Tensor | None = None

    def ensure(
        self,
        fi: dict[str, Any],
        *,
        kv_heads: int,
        q_per_kv: int,
        topk: int,
        n_rows: int,
        launch_rows: int,
        groups: int,
        max_keys: int,
        num_sms: int,
    ) -> None:
        """Grow workspace tensors when eager calls exceed current capacity."""
        dev = self.device
        if self.bt_out is None or self.bt_out.shape[0] < launch_rows or self.bt_out.shape[2] != topk:
            rows_cap = max(launch_rows, 0 if self.bt_out is None else self.bt_out.shape[0])
            self.bt_out = torch.empty((rows_cap, 2, topk), dtype=torch.int32, device=dev)
        sl_need = max(n_rows, launch_rows)
        if self.sl_out is None or self.sl_out.shape[0] < sl_need:
            rows_cap = max(sl_need, 0 if self.sl_out is None else self.sl_out.shape[0])
            self.sl_out = torch.zeros((rows_cap,), dtype=torch.int32, device=dev)
        scr_need = int(fi["compact_nvfp4_scratch_numel"](groups, max_keys, self.converted.shape[0]))
        if self.scratch is None or self.scratch.numel() < scr_need:
            self.scratch = torch.empty((scr_need,), dtype=torch.int32, device=dev)
        bmp_need = int(fi["compact_nvfp4_bitmap_numel"](groups, max_keys))
        if self.bitmap is None or self.bitmap.numel() < bmp_need:
            self.bitmap = torch.zeros((bmp_need,), dtype=torch.int32, device=dev)
        cnt_need = int(fi["get_counter_bytes"](launch_rows, q_per_kv, num_sms))
        if self.counters is None or self.counters.numel() < cnt_need:
            self.counters = torch.zeros((cnt_need,), dtype=torch.uint8, device=dev)
        if (
            self.q_fp8 is None
            or self.q_fp8.shape[0] < kv_heads
            or self.q_fp8.shape[1] < n_rows
            or self.q_fp8.shape[2] != q_per_kv
        ):
            r_cap = max(n_rows, 0 if self.q_fp8 is None else self.q_fp8.shape[1])
            h_cap = max(kv_heads, 0 if self.q_fp8 is None else self.q_fp8.shape[0])
            self.q_fp8 = torch.empty(
                (h_cap, r_cap, q_per_kv, self.head_dim), dtype=torch.float8_e4m3fn, device=dev
            )
            self.y_heads = torch.zeros(
                (h_cap, r_cap, q_per_kv, self.head_dim), dtype=torch.bfloat16, device=dev
            )
        if self.q_amax_i32 is None or self.q_amax_i32.numel() < kv_heads:
            h_cap = max(kv_heads, 0 if self.q_amax_i32 is None else self.q_amax_i32.numel())
            self.q_amax_i32 = torch.zeros((h_cap,), dtype=torch.int32, device=dev)
            self.bmm1_scales = torch.empty((h_cap,), dtype=torch.float32, device=dev)
            self.bmm2_scales = torch.empty((h_cap,), dtype=torch.float32, device=dev)


def get_fi_compact_workspace(
    device: torch.device, head_dim: int, region_rows: int
) -> _FiCompactWorkspace:
    """Return the persistent per-device compact NVFP4 workspace."""
    dev_idx = device.index if device.index is not None else 0
    ws = _FI_COMPACT_WS.get(dev_idx)
    if ws is None or ws.head_dim != head_dim or ws.region_rows < region_rows:
        ws = _FiCompactWorkspace(device, head_dim, region_rows)
        _FI_COMPACT_WS[dev_idx] = ws
    return ws


@dataclass
class FiCompactLaunch:
    """One compact-and-attend launch covering a contiguous slice of groups and rows."""

    r0: int
    r1: int
    g0: int
    g1: int
    max_keys: int
    max_capacity: int
    has_dense: bool


@dataclass
class FiCompactPass:
    """Prebuilt eager pass metadata for FlashInfer compact NVFP4 sparse attention."""

    row_groups: torch.Tensor
    group_requests: torch.Tensor
    group_dense: torch.Tensor | None
    group_offsets: torch.Tensor
    launches: list[FiCompactLaunch]
    region_rows: int
    max_launch_rows: int
    max_launch_groups: int
    max_launch_keys: int


@dataclass
class FiCompactDecodeState:
    """Graph-capturable decode buffers for FlashInfer compact NVFP4 sparse attention."""

    converted: torch.Tensor
    keys_fp8: torch.Tensor
    vals_fp8: torch.Tensor
    region_rows: int
    trtllm_ws: torch.Tensor
    bt_out: torch.Tensor
    sl_out: torch.Tensor
    scratch: torch.Tensor
    bitmap: torch.Tensor
    counters: torch.Tensor
    q_fp8: torch.Tensor
    y_heads: torch.Tensor
    q_amax_i32: torch.Tensor
    bmm1_scales: torch.Tensor
    bmm2_scales: torch.Tensor
    row_groups_by_w: dict[int, torch.Tensor]
    offsets_by_w: dict[int, torch.Tensor]
    group_reqs: torch.Tensor
    cap_by_w: dict[int, int]
    groups_per_launch_by_w: dict[int, int]
    max_width: int
    min_rows: int
    num_sms: int


def build_fi_compact_pass(
    group: list[tuple[int, int, int, int]],
    pass_start: int,
    all_kv_lens: list[int],
    req_offset: int,
    topk: int,
    device: torch.device,
) -> FiCompactPass:
    """Group pass rows by request and pack non-overlapping compact KV launches."""
    region_rows = fi_compact_region_rows()
    max_union_rows = max(1, region_rows // topk)

    # Collapse consecutive tiles from the same request into request segments.
    raw_segs: list[tuple[int, int, int, int]] = []
    for row, size, b, idx in group:
        r0 = row - pass_start
        r1 = r0 + size
        if raw_segs and raw_segs[-1][2] == b and raw_segs[-1][1] == r0:
            prev_r0, _, prev_b, prev_idx = raw_segs[-1]
            raw_segs[-1] = (prev_r0, r1, prev_b, prev_idx)
        else:
            raw_segs.append((r0, r1, b, idx))

    # Split any segment whose KV length exceeds the FP8 region into safe union sub-groups.
    grp_rows: list[tuple[int, int, int, int, int, int]] = []
    for r0, r1, b, idx in raw_segs:
        raw_kv_len = int(all_kv_lens[b - req_offset])
        kv_len = max(1, raw_kv_len)
        nr = r1 - r0
        if kv_len <= region_rows:
            is_dense = 1 if (raw_kv_len > 0 and nr * topk >= raw_kv_len) else 0
            cap = kv_len if is_dense else max(1, min(kv_len, nr * topk))
            grp_rows.append((r0, r1, b, kv_len, is_dense, cap))
        else:
            sub = r0
            while sub < r1:
                sub_end = min(r1, sub + max_union_rows)
                sub_cap = max(1, (sub_end - sub) * topk)
                grp_rows.append((sub, sub_end, b, kv_len, 0, sub_cap))
                sub = sub_end

    n_rows = grp_rows[-1][1] if grp_rows else 0
    row_groups_list = [0] * n_rows
    group_reqs_list: list[int] = []
    group_dense_list: list[int] = []
    for g_idx, (r0, r1, b, _, is_dense, _) in enumerate(grp_rows):
        for r in range(r0, r1):
            row_groups_list[r] = g_idx
        group_reqs_list.append(b)
        group_dense_list.append(is_dense)

    launches: list[FiCompactLaunch] = []
    offsets_list: list[int] = []
    g0 = 0
    n_groups = len(grp_rows)
    while g0 < n_groups:
        g1 = g0
        used = 0
        max_keys = 1
        max_cap = 1
        has_dense = False
        while g1 < n_groups:
            _, _, _, kv_len, is_dense, cap = grp_rows[g1]
            if g1 > g0 and used + cap > region_rows:
                break
            offsets_list.append(used)
            used += cap
            max_keys = max(max_keys, kv_len)
            max_cap = max(max_cap, cap)
            if is_dense:
                has_dense = True
            g1 += 1
        launches.append(
            FiCompactLaunch(
                r0=grp_rows[g0][0],
                r1=grp_rows[g1 - 1][1],
                g0=g0,
                g1=g1,
                max_keys=max_keys,
                max_capacity=max_cap,
                has_dense=has_dense,
            )
        )
        g0 = g1

    any_dense = any(group_dense_list)
    packed_i32_src = row_groups_list + group_reqs_list + (group_dense_list if any_dense else [])
    packed_i32 = maybe_pin_memory(torch.tensor(packed_i32_src, dtype=torch.int32)).to(
        device, non_blocking=True
    )
    row_groups = packed_i32[:n_rows]
    group_requests = packed_i32[n_rows : n_rows + n_groups]
    group_dense = packed_i32[n_rows + n_groups :] if any_dense else None
    group_offsets = maybe_pin_memory(torch.tensor(offsets_list, dtype=torch.int64)).to(
        device, non_blocking=True
    )

    return FiCompactPass(
        row_groups=row_groups,
        group_requests=group_requests,
        group_dense=group_dense,
        group_offsets=group_offsets,
        launches=launches,
        region_rows=region_rows,
        max_launch_rows=max(lc.r1 - lc.r0 for lc in launches),
        max_launch_groups=max(lc.g1 - lc.g0 for lc in launches),
        max_launch_keys=max(lc.max_keys for lc in launches),
    )


def build_fi_compact_decode_state(
    *,
    device: torch.device,
    max_seqs: int,
    max_width: int,
    max_seq_len: int,
    topk: int,
    kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    num_sms: int,
    tokens_per_block: int = 64,
) -> FiCompactDecodeState | None:
    """Allocate and warm up graph-capturable compact NVFP4 decode state."""
    if not fi_compact_attn_enabled() or head_dim != 256 or topk < 64 or (topk & (topk - 1)) != 0:
        return None
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        return None
    fi = resolve_fi_compact_attn()
    if fi is None:
        return None

    region_rows = fi_compact_region_rows()
    ws = get_fi_compact_workspace(device, head_dim, region_rows)
    row_groups_by_w: dict[int, torch.Tensor] = {}
    offsets_by_w: dict[int, torch.Tensor] = {}
    cap_by_w: dict[int, int] = {}
    groups_per_launch_by_w: dict[int, int] = {}
    max_groups_needed = 1
    max_launch_rows = 1
    total_rows = max_seqs * max_width
    for w in range(1, max_width + 1):
        cap = min(max_seq_len, w * topk)
        gpl = max(1, min(max_seqs, region_rows // cap))
        cap_by_w[w] = cap
        groups_per_launch_by_w[w] = gpl
        row_groups_by_w[w] = (
            torch.arange(max_seqs, dtype=torch.int32, device=device)
            .repeat_interleave(w)
            .contiguous()
        )
        offsets_by_w[w] = torch.arange(gpl, dtype=torch.int64, device=device) * cap
        max_groups_needed = max(max_groups_needed, gpl)
        max_launch_rows = max(max_launch_rows, gpl * w)

    # Pin immutable decode buffers so eager prefill resizing never frees CUDA-graph addresses.
    bt_out = torch.empty((max_launch_rows, 2, topk), dtype=torch.int32, device=device)
    sl_out = torch.zeros((max(total_rows, max_launch_rows),), dtype=torch.int32, device=device)
    scr_need = int(
        fi["compact_nvfp4_scratch_numel"](max_groups_needed, max_seq_len, ws.converted.shape[0])
    )
    scratch = torch.empty((scr_need,), dtype=torch.int32, device=device)
    bmp_need = int(fi["compact_nvfp4_bitmap_numel"](max_groups_needed, max_seq_len))
    bitmap = torch.zeros((bmp_need,), dtype=torch.int32, device=device)
    cnt_need = int(fi["get_counter_bytes"](max_launch_rows, q_per_kv, num_sms))
    counters = torch.zeros((cnt_need,), dtype=torch.uint8, device=device)
    q_fp8 = torch.empty(
        (kv_heads, total_rows, q_per_kv, head_dim), dtype=torch.float8_e4m3fn, device=device
    )
    y_heads = torch.zeros(
        (kv_heads, total_rows, q_per_kv, head_dim), dtype=torch.bfloat16, device=device
    )
    q_amax_i32 = torch.zeros((kv_heads,), dtype=torch.int32, device=device)
    bmm1_scales = torch.empty((kv_heads,), dtype=torch.float32, device=device)
    bmm2_scales = torch.empty((kv_heads,), dtype=torch.float32, device=device)

    # Warm up Triton helpers, compact_nvfp4_kv_cache, and TRTLLM-GEN decode before graph capture.
    if not torch.cuda.is_current_stream_capturing():
        try:
            warm_n = min(max(1, max_width), total_rows)
            warm_q = torch.zeros(
                (warm_n, kv_heads * q_per_kv, head_dim), dtype=torch.bfloat16, device=device
            )
            warm_kv_scales = torch.ones((3,), dtype=torch.float32, device=device)
            warm_tpb = tokens_per_block if tokens_per_block > 0 else 64
            warm_kd = torch.zeros(
                (1, kv_heads, warm_tpb, head_dim // 2), dtype=torch.uint8, device=device
            )
            warm_ks = torch.full(
                (1, kv_heads, warm_tpb, head_dim // 16), 0x38, dtype=torch.uint8, device=device
            ).view(torch.float8_e4m3fn)
            warm_bt = torch.zeros(
                (1, triton.cdiv(max_seq_len, warm_tpb)), dtype=torch.int32, device=device
            )
            warm_pos = torch.full((warm_n, topk), -1, dtype=torch.int32, device=device)
            warm_pos[:, 0] = 0
            warm_rg = torch.zeros((warm_n,), dtype=torch.int32, device=device)
            warm_gr = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_go = torch.zeros((1,), dtype=torch.int64, device=device)
            for br in (1, 4):
                _quantize_q_and_scales(
                    warm_q,
                    warm_kv_scales,
                    head_dim**-0.5,
                    q_amax_i32,
                    q_fp8,
                    bmm1_scales,
                    bmm2_scales,
                    kv_heads,
                    q_per_kv,
                    head_dim,
                    block_r=br,
                )
            fi["compact_nvfp4_kv_cache"](
                (warm_kd[:, :1], warm_kd[:, :1]),
                (warm_ks[:, :1], warm_ks[:, :1]),
                warm_pos,
                warm_rg,
                warm_gr,
                warm_bt,
                warm_go,
                out=ws.converted,
                block_tables=bt_out[:warm_n],
                seq_lens=sl_out[:warm_n],
                scratch=scratch,
                bitmap=bitmap,
                max_keys=max_seq_len,
                max_capacity=cap_by_w[1],
                zero_row=ws.region_rows,
                group_base=0,
                v_sf_swizzled=True,
            )
            fi["trtllm_batch_decode_with_kv_cache"](
                q_fp8[0, :warm_n],
                (ws.keys_fp8, ws.vals_fp8),
                ws.trtllm_ws,
                bt_out[:warm_n],
                sl_out[:warm_n],
                topk,
                bmm1_scale=bmm1_scales[0:1],
                bmm2_scale=bmm2_scales[0:1],
                out=y_heads[0, :warm_n],
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                multi_ctas_kv_counter_buffer=counters,
                sparse_top_k=topk,
            )
            warm_out = torch.empty_like(warm_q)
            warm_fp8 = torch.empty(
                (warm_n, kv_heads * q_per_kv, head_dim), dtype=torch.float8_e4m3fn, device=device
            )
            warm_fp8_s = torch.ones((1,), dtype=torch.float32, device=device)
            _concat_heads_and_quantize(
                y_heads, sl_out[:warm_n], warm_out, kv_heads, q_per_kv, head_dim
            )
            _concat_heads_and_quantize(
                y_heads,
                sl_out[:warm_n],
                warm_out,
                kv_heads,
                q_per_kv,
                head_dim,
                warm_fp8,
                warm_fp8_s,
            )
            _zero_empty_rows(warm_out, sl_out[:warm_n], kv_heads * q_per_kv, head_dim)
            logger.info(
                "Nemotron Shortcut FlashInfer compact NVFP4 attention active "
                f"(region_rows={region_rows}, max_width={max_seq_len}, "
                f"decode_min_rows={fi_compact_decode_min_rows()}, "
                f"ctx_min_rows={fi_compact_ctx_min_rows()}, "
                f"dense_kv_threshold={fi_compact_override_dense_kv_threshold()}, "
                f"kv_heads={kv_heads}, q_per_kv={q_per_kv})"
            )
        except Exception as error:
            logger.warning(
                "Nemotron Shortcut FlashInfer compact NVFP4 attention warmup failed; "
                f"falling back after {type(error).__name__}: {error}"
            )
            return None

    return FiCompactDecodeState(
        converted=ws.converted,
        keys_fp8=ws.keys_fp8,
        vals_fp8=ws.vals_fp8,
        region_rows=ws.region_rows,
        trtllm_ws=ws.trtllm_ws,
        bt_out=bt_out,
        sl_out=sl_out,
        scratch=scratch,
        bitmap=bitmap,
        counters=counters,
        q_fp8=q_fp8,
        y_heads=y_heads,
        q_amax_i32=q_amax_i32,
        bmm1_scales=bmm1_scales,
        bmm2_scales=bmm2_scales,
        row_groups_by_w=row_groups_by_w,
        offsets_by_w=offsets_by_w,
        group_reqs=torch.arange(max_seqs, dtype=torch.int32, device=device),
        cap_by_w=cap_by_w,
        groups_per_launch_by_w=groups_per_launch_by_w,
        max_width=max_seq_len,
        min_rows=fi_compact_decode_min_rows(),
        num_sms=num_sms,
    )


def run_fi_compact_pass(
    q: torch.Tensor,
    planes: tuple[torch.Tensor, ...],
    positions: torch.Tensor,
    cp: FiCompactPass,
    scale: float,
    topk: int,
    num_sms: int,
    *,
    out: torch.Tensor | None = None,
    fp8_out: torch.Tensor | None = None,
    fp8_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one eager prefill or mixed-decode pass with compact NVFP4 attention."""
    fi = resolve_fi_compact_attn()
    k_data, v_data, k_scales, v_scales, kv_scales, block_table = planes
    n_rows, q_heads, head_dim = q.shape
    kv_heads = k_data.shape[1]
    q_per_kv = q_heads // kv_heads
    ws = get_fi_compact_workspace(q.device, head_dim, cp.region_rows)
    ws.ensure(
        fi,
        kv_heads=kv_heads,
        q_per_kv=q_per_kv,
        topk=topk,
        n_rows=n_rows,
        launch_rows=cp.max_launch_rows,
        groups=cp.max_launch_groups,
        max_keys=cp.max_launch_keys,
        num_sms=num_sms,
    )
    if out is None:
        out = torch.empty((n_rows, q_heads, head_dim), dtype=q.dtype, device=q.device)
    _quantize_q_and_scales(
        q,
        kv_scales,
        scale,
        ws.q_amax_i32,
        ws.q_fp8,
        ws.bmm1_scales,
        ws.bmm2_scales,
        kv_heads,
        q_per_kv,
        head_dim,
    )
    k_sf_e = k_scales.view(torch.float8_e4m3fn)
    v_sf_e = v_scales.view(torch.float8_e4m3fn)
    direct_out = kv_heads == 1 and fp8_out is None and out.is_contiguous()
    for h in range(kv_heads):
        kd_h = k_data[:, h : h + 1]
        vd_h = v_data[:, h : h + 1]
        ks_h = k_sf_e[:, h : h + 1]
        vs_h = v_sf_e[:, h : h + 1]
        q_h = ws.q_fp8[h]
        y_h = out if direct_out else ws.y_heads[h]
        b1_h = ws.bmm1_scales[h : h + 1]
        b2_h = ws.bmm2_scales[h : h + 1]
        for lc in cp.launches:
            nr = lc.r1 - lc.r0
            g_dense = (
                cp.group_dense[lc.g0 : lc.g1]
                if (lc.has_dense and cp.group_dense is not None)
                else None
            )
            fi["compact_nvfp4_kv_cache"](
                (kd_h, vd_h),
                (ks_h, vs_h),
                positions[lc.r0 : lc.r1],
                cp.row_groups[lc.r0 : lc.r1],
                cp.group_requests[lc.g0 : lc.g1],
                block_table,
                cp.group_offsets[lc.g0 : lc.g1],
                out=ws.converted,
                block_tables=ws.bt_out[:nr],
                seq_lens=ws.sl_out[lc.r0 : lc.r1],
                scratch=ws.scratch,
                bitmap=ws.bitmap,
                max_keys=lc.max_keys,
                max_capacity=lc.max_capacity,
                zero_row=ws.region_rows,
                group_base=lc.g0,
                group_dense=g_dense,
                v_sf_swizzled=True,
            )
            fi["trtllm_batch_decode_with_kv_cache"](
                q_h[lc.r0 : lc.r1],
                (ws.keys_fp8, ws.vals_fp8),
                ws.trtllm_ws,
                ws.bt_out[:nr],
                ws.sl_out[lc.r0 : lc.r1],
                topk,
                bmm1_scale=b1_h,
                bmm2_scale=b2_h,
                out=y_h[lc.r0 : lc.r1],
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                multi_ctas_kv_counter_buffer=ws.counters,
                sparse_top_k=topk,
            )
    if not direct_out:
        _concat_heads_and_quantize(
            ws.y_heads, ws.sl_out, out, kv_heads, q_per_kv, head_dim, fp8_out, fp8_scale
        )
    else:
        _zero_empty_rows(out, ws.sl_out, q_heads, head_dim)
    if "eager" not in _FI_COMPACT_LOGGED:
        _FI_COMPACT_LOGGED.add("eager")
        logger.info(
            "Nemotron Shortcut FlashInfer compact NVFP4 eager pass active "
            f"(rows={n_rows}, launches={len(cp.launches)}, max_keys={cp.max_launch_keys})"
        )
    return out


def run_fi_compact_decode(
    q: torch.Tensor,
    planes: tuple[torch.Tensor, ...],
    positions: torch.Tensor,
    group_requests: torch.Tensor,
    width_per_req: int,
    max_keys: int,
    scale: float,
    topk: int,
    state: FiCompactDecodeState,
    *,
    out: torch.Tensor | None = None,
    fp8_out: torch.Tensor | None = None,
    fp8_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one graph-capturable decode pass with compact NVFP4 sparse attention."""
    fi = resolve_fi_compact_attn()
    k_data, v_data, k_scales, v_scales, kv_scales, block_table = planes
    n_rows, q_heads, head_dim = q.shape
    kv_heads = k_data.shape[1]
    q_per_kv = q_heads // kv_heads
    n_reqs = group_requests.numel()
    row_groups = state.row_groups_by_w[width_per_req][:n_rows]
    cap_per_req = state.cap_by_w[width_per_req]
    gpl = state.groups_per_launch_by_w[width_per_req]
    offsets_tmpl = state.offsets_by_w[width_per_req]

    if out is None:
        out = torch.empty((n_rows, q_heads, head_dim), dtype=q.dtype, device=q.device)
    _quantize_q_and_scales(
        q,
        kv_scales,
        scale,
        state.q_amax_i32,
        state.q_fp8,
        state.bmm1_scales,
        state.bmm2_scales,
        kv_heads,
        q_per_kv,
        head_dim,
    )
    k_sf_e = k_scales.view(torch.float8_e4m3fn)
    v_sf_e = v_scales.view(torch.float8_e4m3fn)
    direct_out = kv_heads == 1 and fp8_out is None and out.is_contiguous()
    for h in range(kv_heads):
        kd_h = k_data[:, h : h + 1]
        vd_h = v_data[:, h : h + 1]
        ks_h = k_sf_e[:, h : h + 1]
        vs_h = v_sf_e[:, h : h + 1]
        q_h = state.q_fp8[h]
        y_h = out if direct_out else state.y_heads[h]
        b1_h = state.bmm1_scales[h : h + 1]
        b2_h = state.bmm2_scales[h : h + 1]
        for g0 in range(0, n_reqs, gpl):
            g1 = min(n_reqs, g0 + gpl)
            ng = g1 - g0
            r0 = g0 * width_per_req
            r1 = g1 * width_per_req
            nr = r1 - r0
            fi["compact_nvfp4_kv_cache"](
                (kd_h, vd_h),
                (ks_h, vs_h),
                positions[r0:r1],
                row_groups[r0:r1],
                group_requests[g0:g1],
                block_table,
                offsets_tmpl[:ng],
                out=state.converted,
                block_tables=state.bt_out[:nr],
                seq_lens=state.sl_out[r0:r1],
                scratch=state.scratch,
                bitmap=state.bitmap,
                max_keys=max_keys,
                max_capacity=cap_per_req,
                zero_row=state.region_rows,
                group_base=g0,
                v_sf_swizzled=True,
            )
            fi["trtllm_batch_decode_with_kv_cache"](
                q_h[r0:r1],
                (state.keys_fp8, state.vals_fp8),
                state.trtllm_ws,
                state.bt_out[:nr],
                state.sl_out[r0:r1],
                topk,
                bmm1_scale=b1_h,
                bmm2_scale=b2_h,
                out=y_h[r0:r1],
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                multi_ctas_kv_counter_buffer=state.counters,
                sparse_top_k=topk,
            )
    if not direct_out:
        _concat_heads_and_quantize(
            state.y_heads, state.sl_out, out, kv_heads, q_per_kv, head_dim, fp8_out, fp8_scale
        )
    else:
        _zero_empty_rows(out, state.sl_out, q_heads, head_dim)
    if "decode" not in _FI_COMPACT_LOGGED and not torch.cuda.is_current_stream_capturing():
        _FI_COMPACT_LOGGED.add("decode")
        logger.info(
            "Nemotron Shortcut FlashInfer compact NVFP4 decode pass active "
            f"(rows={n_rows}, reqs={n_reqs}, width_per_req={width_per_req}, max_keys={max_keys})"
        )
    return out
