# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan causal dot-product selection over the one-head, paged index-key cache."""

from __future__ import annotations

import itertools
import math
import os
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

from . import archs
from .attention_metadata import generation_width
from .ops.attention import sparse_context_attention as _context_kernel
from .ops.attention.fi_compact_sparse_gqa_nvfp4 import (
    FiCompactDecodeState,
    FiCompactPass,
    build_fi_compact_decode_state,
    build_fi_compact_pass,
    fi_compact_attn_enabled,
    fi_compact_ctx_min_rows,
    fi_compact_decode_min_rows,
    fi_compact_override_dense,
    resolve_fi_compact_attn,
    run_fi_compact_decode,
    run_fi_compact_pass,
)
from .ops.attention.index_key_store import index_key_store
from .ops.attention.index_nvfp4 import index_key_store_nvfp4, index_scores_nvfp4
from .ops.attention.index_pool_rows import index_pool_rows
from .ops.attention.index_scores import index_scores
from .ops.attention.index_split_lamport import (
    SelectionLamport,
    build_selection_lamport,
    selection_lamport_allgather,
)
from .ops.attention.index_topk_rows import index_topk_rows
from .ops.attention.index_topk_rows_fp16 import index_topk_rows_fp16
from .ops.attention.index_topk_rows_unsorted import index_topk_rows_unsorted
from .ops.attention.index_union import index_union
from .ops.attention.qsa_paged_kv_store_bf16 import qsa_paged_kv_store_bf16
from .ops.attention.qsa_paged_kv_store_nvfp4 import qsa_paged_kv_store_nvfp4
from .ops.attention.qsa_paged_sparse_gqa_bf16 import qsa_paged_sparse_gqa_bf16
from .ops.attention.qsa_paged_sparse_gqa_nvfp4 import qsa_paged_sparse_gqa_nvfp4
from .ops.attention.union_sparse_attention import (
    MAX_SPLITS,
    decode_kv_nvfp4,
    rows_per_tile,
    union_sparse_attention_nvfp4,
)

_PREFILL_ROWS = 16
_DECODE_ROWS = 16
_SCORE_COLS = 64
_PREFILL_SCORE_BYTES = 1 << 30
_DECODE_SCORE_BYTES = 1760 * (1 << 20)
_UNION_BLOCK_N = 64
_CONTEXT_BLOCK_N = 128
_INDEX_SPLIT_MIN_SEQ = 32768
_FP16_INDEX_MIN_SEQ = 4096
_DENSE_KV_ALL_TOKENS = 1 << 19
_DENSE_KV_TOKENS = 1 << 21
_FI_PREFILL_TILE = 128
_FI_PREFILL_PAGE = 64
_FI_PREFILL_SAMPLES = 3
_FI_PREFILL_PAGES = 2
_FI_PREFILL_MAX_TILES = 64
_FI_PREFILL_RANK_CAP = {2048: (96, 9216), 512: (39, 4608)}
_FI_SDSA_CACHE: list[Any] = []
_FI_SAMPLE_OFFSETS_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_FI_GVR2_WS_CACHE: dict[int, torch.Tensor] = {}
_FI_SDSA_LOGGED: set[str] = set()


def _resolve_fi_sdsa() -> dict[str, Any] | None:
    """Probe FlashInfer SDSA NVFP4 indexer and GVR2 top-k support once per process."""
    if _FI_SDSA_CACHE:
        return _FI_SDSA_CACHE[0]
    try:
        from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available
        from flashinfer.sdsa import (
            gather_key_sample,
            indexer_scores as fi_indexer_scores,
            indexer_threshold_select,
            quantize_write_index_qk_nvfp4,
            thresholds_from_sample,
            top_k_from_candidates,
        )
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import (
            run_varlen as gvr2_run_varlen,
            warmup_varlen as gvr2_warmup_varlen,
            workspace_bytes as gvr2_workspace_bytes,
        )

        if not is_cute_dsl_experimental_available():
            _FI_SDSA_CACHE.append(None)
            return None
        bundle = {
            "gather_key_sample": gather_key_sample,
            "indexer_scores": fi_indexer_scores,
            "indexer_threshold_select": indexer_threshold_select,
            "quantize_write_index_qk_nvfp4": quantize_write_index_qk_nvfp4,
            "thresholds_from_sample": thresholds_from_sample,
            "top_k_from_candidates": top_k_from_candidates,
            "gvr2_run_varlen": gvr2_run_varlen,
            "gvr2_warmup_varlen": gvr2_warmup_varlen,
            "gvr2_workspace_bytes": gvr2_workspace_bytes,
        }
    except Exception:
        bundle = None
    _FI_SDSA_CACHE.append(bundle)
    return bundle


def _fi_sdsa_decode_enabled() -> bool:
    return os.environ.get("TRTLLM_NEMOTRON_FI_SDSA_DECODE", "1") != "0"


def _fi_sdsa_prefill_enabled() -> bool:
    return os.environ.get("TRTLLM_NEMOTRON_FI_SDSA_PREFILL", "1") != "0"


def _fi_sdsa_prefill_min_seq() -> int:
    try:
        return max(1, int(os.environ.get("TRTLLM_NEMOTRON_FI_SDSA_PREFILL_MIN_SEQ", "8192")))
    except ValueError:
        return 8192


def _fi_nvfp4_key_views(view: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return zero-copy (key_cache, key_scales) views for FlashInfer SDSA NVFP4 kernels."""
    if (
        view.ndim != 4
        or view.dtype != torch.uint8
        or view.shape[1] != 64
        or view.shape[2] != 1
        or view.shape[3] != 72
        or view.stride(1) != 72
        or view.stride(3) != 1
        or view.stride(0) < 64 * 72
        or view.stride(0) % 16 != 0
        or view.data_ptr() % 16 != 0
    ):
        return None
    pages = view.shape[0]
    stride0 = view.stride(0)
    off = view.storage_offset()
    key_cache = torch.as_strided(view, (pages, 64, 64), (stride0, 64, 1), off)
    key_scales = torch.as_strided(
        view, (pages, 64, 8), (stride0, 8, 1), off + 64 * 64
    ).view(torch.float8_e4m3fn)
    return key_cache, key_scales


def _fi_sample_offsets(device: torch.device, capacity: int) -> torch.Tensor:
    """Return deterministic cached per-run sample offsets for FlashInfer SDSA prefill."""
    key = (device.index if device.index is not None else 0, capacity)
    cached = _FI_SAMPLE_OFFSETS_CACHE.get(key)
    if cached is not None:
        return cached
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    span = _FI_PREFILL_PAGE * _FI_PREFILL_PAGES
    offsets = torch.randint(0, span, (capacity,), dtype=torch.uint8, device=device, generator=gen)
    _FI_SAMPLE_OFFSETS_CACHE[key] = offsets
    return offsets


def _fi_gvr2_workspace(device: torch.device, fi: dict[str, Any]) -> torch.Tensor:
    """Return a cached GVR2 workspace tensor for eager prefill and mixed steps."""
    dev_idx = device.index if device.index is not None else 0
    ws = _FI_GVR2_WS_CACHE.get(dev_idx)
    if ws is None:
        ws = torch.zeros(fi["gvr2_workspace_bytes"](), dtype=torch.uint8, device=device)
        _FI_GVR2_WS_CACHE[dev_idx] = ws
    return ws


class _Layout:
    """The physical index-key views and K/V page addressing for one cache manager."""

    def __init__(
        self,
        manager: Any,
        md: Any,
        layers: list[int],
        index_dim: int,
        nvfp4_kv: bool,
        bf16_triton_kv: bool = False,
    ) -> None:
        self.manager = weakref.ref(manager)
        self.nvfp4_index = bool(getattr(manager, "nvfp4_index_key", False))
        self.views = {}
        self.fi_nvfp4_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.nvfp4_planes = {}
        self.bf16_planes = {}
        self.layer_in_pool = {}
        pools = set()
        for layer in layers:
            if layer not in manager.layer_offsets:
                continue
            if self.nvfp4_index:
                view = manager.get_index_k_buffer(
                    layer, head_dim=index_dim // 2 + index_dim // 16, dtype=torch.uint8
                )
            else:
                view = manager.get_index_k_buffer(layer, head_dim=index_dim)
            if view is None:
                raise ValueError(f"Attention layer {layer} has no registered index-key buffer")
            self.views[layer] = view
            if self.nvfp4_index and index_dim == 128:
                fi_view = _fi_nvfp4_key_views(view)
                if fi_view is not None:
                    self.fi_nvfp4_views[layer] = fi_view
            if nvfp4_kv:
                data, scales = manager.get_nvfp4_kv_buffers(layer)
                self.nvfp4_planes[layer] = (data[:, 0], data[:, 1], scales[:, 0], scales[:, 1])
            elif bf16_triton_kv:
                self.bf16_planes[layer] = manager.get_bf16_kv_buffers(layer)
            row = manager.layer_offsets[layer]
            pool, offset = md.host_kv_cache_pool_mapping[row].tolist()
            pools.add(pool)
            self.layer_in_pool[layer] = offset
        if len(pools) != 1:
            raise ValueError(f"Expected one attention K/V pool, found {sorted(pools)}")
        self.pool = pools.pop()
        self.slot_scale = int(manager.index_scales[self.pool])


@dataclass
class _Tiles:
    """Attention row tiles of a pass: pass-local first row, row count, and request."""

    row0: torch.Tensor | None
    rows: torch.Tensor | None
    request: torch.Tensor | None
    max_rows: int
    splits: int = 1
    per_row: bool = False
    kv_base: torch.Tensor | None = None
    block_n: int = _UNION_BLOCK_N
    items: bool = False


_PER_ROW_TILES = _Tiles(None, None, None, 1, per_row=True)


@dataclass
class _DenseKv:
    """Requests, K/V lengths, first decoded rows, and total decoded row count for a step."""

    requests: torch.Tensor
    lengths: torch.Tensor
    bases: torch.Tensor
    total: int
    max_length: int


@dataclass
class _FiDecodePass:
    """FlashInfer SDSA decode pass metadata for eager mixed-step decode tails."""

    reqs: torch.Tensor
    req_start: int
    req_end: int
    width_per_req: int


@dataclass
class _FiPrefillPass:
    """FlashInfer SDSA fused threshold-selection metadata for one prefill pass."""

    req_start: int
    req_end: int
    n_tiles: int
    tiled_rows: int
    max_context: int
    sample_cap: int
    rank: int
    capacity: int
    tile_reqs: torch.Tensor
    group_reqs: torch.Tensor
    row_ends: torch.Tensor
    q_tiled_slots: torch.Tensor
    sample_ends: torch.Tensor
    sample_row_ends: torch.Tensor
    sample_group_ends: torch.Tensor
    sample_table: torch.Tensor
    sample_offsets: torch.Tensor


@dataclass
class _Pass:
    start: int
    end: int
    tile_starts: torch.Tensor
    tile_sizes: torch.Tensor
    splits: int
    width: int
    block_m: int
    attn: _Tiles | None = None
    is_decode: bool = False
    fi_decode: _FiDecodePass | None = None
    fi_prefill: _FiPrefillPass | None = None
    fi_compact: FiCompactPass | None = None


@dataclass
class _DecodeSplit:
    """Request-split decode selection metadata for one TP rank."""

    lam: SelectionLamport
    own_rows: torch.Tensor
    dst_rows: torch.Tensor
    requests: torch.Tensor
    lengths: torch.Tensor
    tile_starts: torch.Tensor
    tile_sizes: torch.Tensor
    splits: int
    gathered: torch.Tensor
    fi_requests: torch.Tensor | None = None
    fi_lengths: torch.Tensor | None = None


@dataclass
class _DecodeBuffers:
    indices: torch.Tensor
    pool_rows: torch.Tensor | None
    logits: torch.Tensor
    row_starts: torch.Tensor | None = None
    gathered: torch.Tensor | None = None
    fi_gvr2_ws: torch.Tensor | None = None
    fi_iq_q: torch.Tensor | None = None
    fi_iq_s: torch.Tensor | None = None
    fi_empty_k: torch.Tensor | None = None
    fi_empty_slots: torch.Tensor | None = None
    fi_q_rows: torch.Tensor | None = None
    fi_reqs: torch.Tensor | None = None


_WARMED: dict[tuple[Any, ...], bool] = {}


def _union_kernels_run(
    q: torch.Tensor,
    planes: tuple[torch.Tensor, ...],
    page_size: int,
    topk: int,
    height: int,
) -> bool:
    """Check once per eager shape whether union sparse context kernels compile and launch."""
    key = (tuple(q.shape[1:]), q.stride(0), page_size, topk, height, q.device.index)
    ok = _WARMED.get(key)
    if ok is not None:
        return ok
    if torch.cuda.is_current_stream_capturing():
        return True
    try:
        _warm_union_kernels(q, planes, page_size, topk, height)
        ok = True
    except (RuntimeError, ValueError, ImportError, triton.OutOfResources) as error:
        ok = False
        logger.warning(
            "Nemotron Shortcut union sparse attention: the per-row sparse attention serves the "
            f"context steps of this shape from now on, after {type(error).__name__}: {error}"
        )
    _WARMED[key] = ok
    return ok


def _warm_union_kernels(
    q: torch.Tensor,
    planes: tuple[torch.Tensor, ...],
    page_size: int,
    topk: int,
    height: int,
) -> None:
    """Compile the union selection and sparse context attention variants before steady serving."""
    k_data, v_data, k_scales, v_scales, _kv_scales, block_table = planes
    n = min(q.shape[0], page_size, height)
    i32 = dict(dtype=torch.int32, device=q.device)
    lengths = torch.arange(1, n + 1, **i32)
    zero = torch.zeros(1, **i32)
    tile_rows = torch.full((1,), n, **i32)
    positions = torch.arange(topk, **i32)
    indices = torch.where(positions < lengths[:, None], positions, -1).contiguous()
    words = triton.cdiv(n, 32)
    bits = torch.empty(n, words, **i32)
    scratch = torch.empty(1, 2 * words, **i32)
    union = torch.empty(1, min(n * topk, 32 * words), **i32)
    count = torch.empty(1, **i32)
    for expand in (False, True):
        index_union(indices, lengths, zero, tile_rows, bits, scratch, union, count, expand=expand)
        index_union(
            indices,
            lengths,
            zero,
            tile_rows,
            bits,
            scratch,
            union,
            count,
            expand=expand,
            row_programs=n,
        )
    decoded = decode_kv_nvfp4(
        k_data, v_data, k_scales, v_scales, block_table, zero, tile_rows, zero, n, n
    )
    decode_kv_nvfp4(
        k_data, v_data, k_scales, v_scales, block_table, zero, tile_rows, zero, n, n, True
    )
    sources: list[Any] = [None, (decoded, zero)]
    for causal in (True, False):
        for dense in sources:
            for splits in (1, 2):
                union_sparse_attention_nvfp4(
                    q[:n],
                    *planes,
                    zero,
                    tile_rows,
                    zero,
                    lengths,
                    None if causal else union,
                    None if causal else count,
                    None if causal else bits,
                    page_size,
                    1.0,
                    height,
                    causal=causal,
                    splits=splits,
                    block_n=_CONTEXT_BLOCK_N,
                    dense_kv=dense,
                )


def _union_splits(num_tiles: int, num_sms: int, max_splits: int) -> int:
    """Choose split-K ways so union attention tiles fill roughly two waves of SMs."""
    if num_tiles >= num_sms:
        return 1
    return max(1, min(max_splits, triton.next_power_of_2(triton.cdiv(2 * num_sms, num_tiles))))


def _run_unsorted_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    indices: torch.Tensor,
    row_starts: torch.Tensor,
) -> torch.Tensor:
    """Dispatch unsorted causal top-k to the single-format FP16 or FP32 OpWrapper."""
    if logits.dtype == torch.float16:
        return index_topk_rows_fp16(logits, lengths, indices, row_starts=row_starts, sorting=None)
    return index_topk_rows_unsorted(logits, lengths, indices, row_starts=row_starts)


def _run_sorted_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Dispatch ascending causal top-k to the single-format FP16 or FP32 OpWrapper."""
    if logits.dtype == torch.float16:
        return index_topk_rows_fp16(logits, lengths, indices, sorting="ascending")
    return index_topk_rows(logits, lengths, indices)


class IndexPlan:
    """One step shared by the attention layers. Each row names a request and an absolute position."""

    def __init__(
        self,
        layout: _Layout,
        offsets: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        num_ctx_tokens: int,
        topk: int,
        passes: list[_Pass],
        buffers: _DecodeBuffers | None = None,
        *,
        verify_width: int = 1,
        batch_invariant: bool = False,
        causal_tiles: _Tiles | None = None,
        dense_kv: _DenseKv | None = None,
        context_rows: int = 1,
        decode_split: _DecodeSplit | None = None,
        fp16_logits: bool = False,
        enable_pdl: bool = True,
        nvfp4_kv_store: Any = qsa_paged_kv_store_nvfp4,
        nvfp4_sparse_gqa: Any = qsa_paged_sparse_gqa_nvfp4,
        fi_decode_lens: torch.Tensor | None = None,
        fi_compact_decode: FiCompactDecodeState | None = None,
        num_sms: int = 0,
    ) -> None:
        self.layout = layout
        self.offsets = offsets
        self.requests = requests
        self.positions = positions
        self.lengths = positions + 1
        self.num_ctx_tokens = num_ctx_tokens
        self.topk = topk
        self.passes = passes
        self.buffers = buffers
        self.batch_invariant = batch_invariant
        self.verify_width = verify_width
        self.context_rows = context_rows
        self.decode_split = decode_split
        self.fp16_logits = fp16_logits
        self.enable_pdl = enable_pdl
        self.nvfp4_kv_store = nvfp4_kv_store
        self.nvfp4_sparse_gqa = nvfp4_sparse_gqa
        self.fi_decode_lens = fi_decode_lens
        self.fi_compact_decode = fi_compact_decode
        self.num_sms = num_sms
        self.causal_indices = None
        self.block_table = (
            offsets[:, 0] // layout.slot_scale
            if (getattr(layout, "nvfp4_planes", None) or getattr(layout, "bf16_planes", None))
            else None
        )
        self.union = bool(getattr(layout, "nvfp4_planes", None)) and (
            causal_tiles is not None if not passes else all(p.attn is not None for p in passes)
        )
        self.causal_tiles = causal_tiles if self.union and not passes else None
        self.dense_kv = dense_kv if self.union else None
        if (verify_width > 1 or self.block_table is not None) and not passes and not self.union:
            self.causal_indices = self._causal_selection()
        self.sparse = bool(passes) or self.causal_indices is not None or self.union

    def _causal_selection(self) -> torch.Tensor:
        """Select every causal key when the sequence fits within top-k."""
        cols = torch.arange(self.topk, dtype=torch.int32, device=self.positions.device)
        return torch.where(cols < self.lengths[:, None], cols, -1)

    def _union_ready(
        self, q: torch.Tensor, planes: tuple[torch.Tensor, ...], page_size: int
    ) -> bool:
        """Return whether the union sparse attention kernels are ready for this step."""
        if self.num_ctx_tokens:
            return _union_kernels_run(q, planes, page_size, self.topk, self.context_rows)
        return True

    def store(self, layer: int, keys: torch.Tensor) -> None:
        """Store this layer's [tokens, index_dim] keys, including those from dense steps."""
        store_fn = index_key_store_nvfp4 if self.layout.nvfp4_index else index_key_store
        store_fn(
            keys,
            self.layout.views[layer],
            self.offsets[:, 0],
            self.layout.slot_scale,
            self.requests,
            self.positions,
        )

    def _score_pass(
        self,
        layer: int,
        q: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        tile_starts: torch.Tensor,
        tile_sizes: torch.Tensor,
        logits: torch.Tensor,
        splits: int,
        block_m: int,
        *,
        is_decode: bool,
    ) -> None:
        """Score one pass using the active index-key cache format."""
        if self.layout.nvfp4_index:
            index_scores_nvfp4(
                q,
                self.layout.views[layer],
                self.offsets[:, 0],
                self.layout.slot_scale,
                requests,
                lengths,
                tile_starts,
                tile_sizes,
                logits,
                splits,
                block_m,
                is_decode=is_decode,
            )
            return
        index_scores(
            q,
            self.layout.views[layer],
            self.offsets[:, 0],
            self.layout.slot_scale,
            requests,
            lengths,
            tile_starts,
            tile_sizes,
            logits,
            splits,
            block_m,
        )

    def select(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        """Return causal logical token indices or their physical K and V pool rows."""
        logical = self.block_table is not None
        if self.causal_indices is not None:
            if logical:
                return self.causal_indices
            return index_pool_rows(
                self.causal_indices,
                self.requests,
                self.offsets,
                self.layout.layer_in_pool[layer],
                self.layout.views[layer].shape[1],
            )
        n = q.shape[0]
        out = None
        if self.buffers is None:
            if not logical:
                out = torch.empty(1, n, 2, self.topk, dtype=torch.int32, device=q.device)
            indices = torch.empty(n, self.topk, dtype=torch.int32, device=q.device)
        else:
            if not logical:
                out = self.buffers.pool_rows[:, :n]
            indices = self.buffers.indices[:n]
        for work in self.passes:
            rows = slice(work.start, work.end)
            if self.buffers is None:
                l_dtype = torch.float16 if self.fp16_logits else torch.float32
                l_align = 8 if self.fp16_logits else 4
                logits = torch.empty(
                    work.end - work.start,
                    triton.cdiv(work.width, l_align) * l_align,
                    dtype=l_dtype,
                    device=q.device,
                )[:, : work.width]
            else:
                logits = self.buffers.logits[: work.end - work.start]
            self._score_pass(
                layer,
                q[rows],
                self.requests[rows],
                self.lengths[rows],
                work.tile_starts,
                work.tile_sizes,
                logits,
                work.splits,
                work.block_m,
                is_decode=work.is_decode,
            )
            _run_sorted_topk(logits, self.lengths[rows], indices[rows])
            if out is not None:
                index_pool_rows(
                    indices[rows],
                    self.requests[rows],
                    self.offsets,
                    self.layout.layer_in_pool[layer],
                    self.layout.views[layer].shape[1],
                    out[:, rows],
                )
        return indices[:n] if out is None else out

    def attend_nvfp4(
        self,
        layer: int,
        qkv: torch.Tensor,
        index_q: torch.Tensor,
        kv_scales: torch.Tensor,
        inv_kv_scales: torch.Tensor,
        *,
        plan_o: Any = None,
        return_quantized: bool = False,
    ) -> Any:
        """Append K/V to their packed pages and attend to the selected tokens in those pages."""
        k_data, v_data, k_scales, v_scales = self.layout.nvfp4_planes[layer]
        _, kv_heads, page_size, packed_dim = k_data.shape
        head_dim = packed_dim * 2
        heads = qkv.view(qkv.shape[0], -1, head_dim)
        q, k, v = heads.split((heads.shape[1] - 2 * kv_heads, kv_heads, kv_heads), dim=1)
        self.nvfp4_kv_store(
            k,
            v,
            k_data,
            v_data,
            k_scales,
            v_scales,
            self.requests,
            self.positions,
            self.block_table,
            page_size,
            inv_kv_scales,
        )
        planes = (k_data, v_data, k_scales, v_scales, kv_scales, self.block_table)
        if self.union and self._union_ready(q, planes, page_size):
            flat_out, fp8_out = self._attend_union(
                layer, q, index_q, planes, page_size, head_dim, plan_o=plan_o
            )
            return (flat_out, fp8_out) if return_quantized else flat_out
        if self.union and not self.passes and self.causal_indices is None:
            self.causal_indices = self._causal_selection()
        selected = self.select(layer, index_q)
        flat_out = self.nvfp4_sparse_gqa(
            q,
            k_data,
            v_data,
            k_scales,
            v_scales,
            kv_scales,
            self.block_table,
            selected,
            self.requests,
            page_size,
            head_dim**-0.5,
            batch_invariant=self.batch_invariant,
            enable_pdl=self.enable_pdl,
        ).flatten(1)
        return (flat_out, None) if return_quantized else flat_out

    def attend_bf16(self, layer: int, qkv: torch.Tensor, index_q: torch.Tensor) -> torch.Tensor:
        """Append BF16 K/V into HND pages and attend to the selected logical token indices."""
        k_cache, v_cache = self.layout.bf16_planes[layer]
        _, kv_heads, page_size, head_dim = k_cache.shape
        heads = qkv.view(qkv.shape[0], -1, head_dim)
        q, k, v = heads.split((heads.shape[1] - 2 * kv_heads, kv_heads, kv_heads), dim=1)
        qsa_paged_kv_store_bf16(
            k,
            v,
            k_cache,
            v_cache,
            self.requests,
            self.positions,
            self.block_table,
            page_size,
        )
        selected = self.select(layer, index_q)
        return qsa_paged_sparse_gqa_bf16(
            q,
            k_cache,
            v_cache,
            self.block_table,
            selected,
            self.requests,
            page_size,
            head_dim**-0.5,
            batch_invariant=self.batch_invariant,
            enable_pdl=self.enable_pdl,
        ).flatten(1)

    def _fi_score_and_topk_decode(
        self,
        layer: int,
        q_pass: torch.Tensor,
        reqs_grp: torch.Tensor,
        lens_grp: torch.Tensor,
        scores_buf: torch.Tensor,
        out_indices: torch.Tensor,
        width_per_req: int,
        gvr2_ws: torch.Tensor,
        iq_q: torch.Tensor,
        iq_s: torch.Tensor,
        empty_k: torch.Tensor,
        empty_slots: torch.Tensor,
        q_rows: torch.Tensor,
    ) -> None:
        """Score NVFP4 decode rows with FlashInfer SDSA and select causal top-k via GVR2."""
        fi = _resolve_fi_sdsa()
        kc, ks = self.layout.fi_nvfp4_views[layer]
        n = q_pass.shape[0]
        fi["quantize_write_index_qk_nvfp4"](
            empty_k,
            empty_slots,
            q_pass.contiguous(),
            q_rows[:n],
            key_cache=kc,
            key_scales=ks,
            packed_query=iq_q[:n],
            query_scales=iq_s[:n],
        )
        fi["indexer_scores"](
            iq_q[:n],
            kc,
            self.block_table,
            lens_grp,
            requests=reqs_grp,
            scores=scores_buf,
            query_scales=iq_s[:n],
            key_scales=ks,
        )
        fi["gvr2_run_varlen"](
            scores_buf,
            None,
            lens_grp,
            out_indices,
            next_n=width_per_req,
            max_seq_len=scores_buf.shape[1],
            workspace=gvr2_ws,
            top_k=self.topk,
        )

    def _fi_select_prefill_threshold(
        self,
        layer: int,
        q_pass: torch.Tensor,
        fp: _FiPrefillPass,
        out_indices: torch.Tensor,
        scratch: dict[str, torch.Tensor],
    ) -> None:
        """Run FlashInfer SDSA fused threshold selection without materializing full logits."""
        fi = _resolve_fi_sdsa()
        kc, ks = self.layout.fi_nvfp4_views[layer]
        bt = self.block_table[fp.req_start : fp.req_end].contiguous()
        n_reqs = fp.req_end - fp.req_start
        tr = fp.tiled_rows
        sc = fp.sample_cap
        rank = fp.rank
        cap = fp.capacity
        iq_q = scratch["iq_q"][:tr]
        iq_s = scratch["iq_s"][:tr]
        # Zero padding slots so partial 8-row sample groups never read uninitialized scales.
        iq_q.zero_()
        iq_s.view(torch.uint8).zero_()
        fi["quantize_write_index_qk_nvfp4"](
            scratch["empty_k"],
            scratch["empty_slots"],
            q_pass.contiguous(),
            fp.q_tiled_slots,
            key_cache=kc,
            key_scales=ks,
            packed_query=iq_q,
            query_scales=iq_s,
        )
        sample_keys = scratch["sample_keys"][: n_reqs * sc * 64].view(n_reqs, sc, 64)
        sample_scales = scratch["sample_scales"][: n_reqs * sc * 8].view(n_reqs, sc, 8)
        fi["gather_key_sample"](
            kc,
            bt,
            fp.sample_offsets,
            fp.sample_ends,
            sample_keys=sample_keys,
            samples_per_run=_FI_PREFILL_SAMPLES,
            pages_per_run=_FI_PREFILL_PAGES,
            key_scales=ks,
            sample_scales=sample_scales,
        )
        sample_scores = scratch["sample_scores"][: tr * sc].view(tr, sc)
        fi["indexer_scores"](
            iq_q,
            sample_keys.view(-1, _FI_PREFILL_PAGE, 64),
            fp.sample_table,
            fp.sample_group_ends,
            requests=fp.group_reqs,
            scores=sample_scores,
            query_scales=iq_s,
            key_scales=sample_scales.view(-1, _FI_PREFILL_PAGE, 8),
        )
        sample_top = scratch["sample_top"][: tr * rank].view(tr, rank)
        fi["gvr2_run_varlen"](
            sample_scores,
            None,
            fp.sample_row_ends,
            sample_top,
            next_n=1,
            max_seq_len=sc,
            workspace=scratch["gvr2_ws"],
            top_k=rank,
        )
        thresholds = scratch["thresholds"][:tr]
        counters = scratch["counters"][:tr]
        fi["thresholds_from_sample"](
            sample_scores, sample_top, thresholds=thresholds, counters=counters
        )
        candidates = scratch["candidates"][: tr * (self.topk + cap) * 2].view(
            tr, self.topk + cap, 2
        )
        ranges = scratch["ranges"][: 2 * tr].view(2, tr)
        arrivals = scratch["arrivals"][: fp.n_tiles]
        fi["indexer_threshold_select"](
            iq_q,
            kc,
            fp.row_ends,
            fp.tile_reqs,
            bt,
            thresholds=thresholds,
            counters=counters,
            candidates=candidates,
            max_context=fp.max_context,
            top_k=self.topk,
            query_scales=iq_s,
            key_scales=ks,
            arrivals=arrivals,
            ranges=ranges,
        )
        positions = scratch["positions"][:tr]
        fi["top_k_from_candidates"](candidates, ranges, top_keys=positions)
        torch.index_select(positions, 0, fp.q_tiled_slots, out=out_indices)

    def _attend_union(
        self,
        layer: int,
        q: torch.Tensor,
        index_q: torch.Tensor,
        planes: tuple[torch.Tensor, ...],
        page_size: int,
        head_dim: int,
        *,
        plan_o: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Select per pass, then attend per row tile over the union of each tile's keys."""
        k_data, v_data, k_scales, v_scales = planes[:4]
        out: torch.Tensor | None = None
        scale = head_dim**-0.5
        decoded = q_items = None
        if self.dense_kv is not None and (
            self.causal_tiles is not None
            or any(work.attn is not None and work.attn.items for work in self.passes)
        ):
            dense = self.dense_kv
            max_item_end = max(
                (work.end for work in self.passes if work.attn is not None and work.attn.items),
                default=0,
            )
            natural = max_item_end > 0
            if natural:
                q_items = q[:max_item_end].to(torch.float16, memory_format=torch.contiguous_format)
            decoded = decode_kv_nvfp4(
                k_data,
                v_data,
                k_scales,
                v_scales,
                self.block_table,
                dense.requests,
                dense.lengths,
                dense.bases,
                dense.total,
                dense.max_length,
                natural,
            )
        tiles = self.causal_tiles
        if tiles is not None:
            out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
            union_sparse_attention_nvfp4(
                q,
                *planes,
                tiles.row0,
                tiles.rows,
                tiles.request,
                self.lengths,
                None,
                None,
                None,
                page_size,
                scale,
                tiles.max_rows,
                causal=True,
                splits=tiles.splits,
                block_n=tiles.block_n,
                output=out,
                dense_kv=None if decoded is None else (decoded, tiles.kv_base),
            )
            return out.flatten(1), None

        fi_prefill_scratch = None
        step_fi_logits = None
        step_fi_dec_aux = None
        if self.buffers is None and self.passes:
            step_scratch = getattr(self, "_step_scratch", None)
            if step_scratch is None:
                use_f16 = self.fp16_logits
                l_dtype = torch.float16 if use_f16 else torch.float32
                l_align = 8 if use_f16 else 4
                max_n = max(w.end - w.start for w in self.passes)
                fallback_passes = [
                    w for w in self.passes if w.fi_prefill is None and w.fi_decode is None
                ]
                max_logits_elems = (
                    max(
                        (w.end - w.start) * (triton.cdiv(w.width, l_align) * l_align)
                        for w in fallback_passes
                    )
                    if fallback_passes
                    else 0
                )
                fi_dec_passes = [w for w in self.passes if w.fi_decode is not None]
                max_fi_dec_elems = (
                    max((w.end - w.start) * (triton.cdiv(w.width, 64) * 64) for w in fi_dec_passes)
                    if fi_dec_passes
                    else 0
                )
                max_fi_dec_n = (
                    max(w.end - w.start for w in fi_dec_passes) if fi_dec_passes else 0
                )
                fi_pf_passes = [w.fi_prefill for w in self.passes if w.fi_prefill is not None]
                if fi_pf_passes:
                    fi_bundle = _resolve_fi_sdsa()
                    max_tr = max(fp.tiled_rows for fp in fi_pf_passes)
                    max_tiles = max(fp.n_tiles for fp in fi_pf_passes)
                    max_sample_elems = max(
                        (fp.req_end - fp.req_start) * fp.sample_cap for fp in fi_pf_passes
                    )
                    max_sscores = max(fp.tiled_rows * fp.sample_cap for fp in fi_pf_passes)
                    max_stop = max(fp.tiled_rows * fp.rank for fp in fi_pf_passes)
                    max_cands = max(
                        fp.tiled_rows * (self.topk + fp.capacity) * 2 for fp in fi_pf_passes
                    )
                    fi_pf_scr = {
                        "iq_q": torch.empty((max_tr, 64), dtype=torch.uint8, device=q.device),
                        "iq_s": torch.empty(
                            (max_tr, 8), dtype=torch.float8_e4m3fn, device=q.device
                        ),
                        "empty_k": torch.empty((0, 128), dtype=index_q.dtype, device=q.device),
                        "empty_slots": torch.empty((0,), dtype=torch.int64, device=q.device),
                        "sample_keys": torch.empty(
                            max_sample_elems * 64, dtype=torch.uint8, device=q.device
                        ),
                        "sample_scales": torch.empty(
                            max_sample_elems * 8, dtype=torch.float8_e4m3fn, device=q.device
                        ),
                        "sample_scores": torch.empty(
                            max_sscores, dtype=torch.float32, device=q.device
                        ),
                        "sample_top": torch.empty(max_stop, dtype=torch.int32, device=q.device),
                        "thresholds": torch.empty(max_tr, dtype=torch.float32, device=q.device),
                        "counters": torch.empty((max_tr, 2), dtype=torch.int32, device=q.device),
                        "ranges": torch.empty(2 * max_tr, dtype=torch.int32, device=q.device),
                        "candidates": torch.empty(max_cands, dtype=torch.int32, device=q.device),
                        "positions": torch.empty(
                            (max_tr, self.topk), dtype=torch.int32, device=q.device
                        ),
                        "arrivals": torch.zeros(max_tiles, dtype=torch.int32, device=q.device),
                        "gvr2_ws": _fi_gvr2_workspace(q.device, fi_bundle),
                    }
                else:
                    fi_pf_scr = None
                if max_fi_dec_n:
                    fi_bundle = _resolve_fi_sdsa()
                    fi_dec_aux = (
                        _fi_gvr2_workspace(q.device, fi_bundle),
                        torch.empty((max_fi_dec_n, 64), dtype=torch.uint8, device=q.device),
                        torch.empty(
                            (max_fi_dec_n, 8), dtype=torch.float8_e4m3fn, device=q.device
                        ),
                        torch.empty((0, 128), dtype=index_q.dtype, device=q.device),
                        torch.empty((0,), dtype=torch.int64, device=q.device),
                        torch.arange(max_fi_dec_n, dtype=torch.int64, device=q.device),
                    )
                else:
                    fi_dec_aux = None
                max_bits_elems = 0
                max_scratch_elems = 0
                max_union_elems = 0
                max_union_tiles = 0
                for w in self.passes:
                    wt = w.attn
                    if wt.per_row:
                        continue
                    wn = w.end - w.start
                    w_tiles = wt.row0.numel()
                    max_union_tiles = max(max_union_tiles, w_tiles)
                    ww = triton.cdiv(w.width, 32)
                    max_bits_elems = max(max_bits_elems, wn * ww)
                    max_scratch_elems = max(max_scratch_elems, w_tiles * 2 * ww)
                    max_union_elems = max(
                        max_union_elems, w_tiles * min(ww * 32, wt.max_rows * self.topk)
                    )
                step_scratch = (
                    torch.zeros(max_n, dtype=torch.int32, device=q.device),
                    torch.empty(max_logits_elems, dtype=l_dtype, device=q.device)
                    if max_logits_elems
                    else None,
                    torch.empty(max_n, self.topk, dtype=torch.int32, device=q.device),
                    torch.empty(max_bits_elems, dtype=torch.int32, device=q.device)
                    if max_bits_elems
                    else None,
                    torch.empty(max_scratch_elems, dtype=torch.int32, device=q.device)
                    if max_scratch_elems
                    else None,
                    torch.empty(max_union_elems, dtype=torch.int32, device=q.device)
                    if max_union_elems
                    else None,
                    torch.empty(max_union_tiles, dtype=torch.int32, device=q.device)
                    if max_union_tiles
                    else None,
                    l_align,
                    fi_pf_scr,
                    torch.empty(max_fi_dec_elems, dtype=torch.float32, device=q.device)
                    if max_fi_dec_elems
                    else None,
                    fi_dec_aux,
                )
                self._step_scratch = step_scratch
            (
                zero_rs,
                step_logits,
                step_indices,
                step_bits,
                step_scr,
                step_union,
                step_ucnt,
                l_align,
                fi_prefill_scratch,
                step_fi_logits,
                step_fi_dec_aux,
            ) = step_scratch

        for work in self.passes:
            rows = slice(work.start, work.end)
            n = work.end - work.start
            lengths = self.lengths[rows]
            tiles = work.attn
            buffers = self.buffers
            if buffers is None:
                indices = step_indices[:n]
                row_starts = zero_rs[:n]
                logits = None
                if work.fi_prefill is None and work.fi_decode is None:
                    aligned_w = triton.cdiv(work.width, l_align) * l_align
                    logits = step_logits[: n * aligned_w].view(n, aligned_w)[:, : work.width]
            else:
                logits, indices = buffers.logits, buffers.indices[:n]
                row_starts = buffers.row_starts[:n]

            if self.decode_split is not None:
                sp = self.decode_split
                n_local = sp.own_rows.numel()
                iq_local = index_q.index_select(0, sp.own_rows)
                if (
                    buffers is not None
                    and buffers.fi_gvr2_ws is not None
                    and sp.fi_requests is not None
                    and sp.fi_lengths is not None
                    and layer in self.layout.fi_nvfp4_views
                    and self.block_table is not None
                    and logits.is_contiguous()
                    and logits.dtype == torch.float32
                    and logits.shape[1] <= 64 * self.block_table.shape[1]
                    and 1 <= self.verify_width <= 8
                    and n_local == sp.fi_requests.numel() * self.verify_width
                    and iq_local.dtype in (torch.bfloat16, torch.float16)
                ):
                    self._fi_score_and_topk_decode(
                        layer,
                        iq_local,
                        sp.fi_requests,
                        sp.fi_lengths,
                        logits[:n_local],
                        indices[:n_local],
                        self.verify_width,
                        buffers.fi_gvr2_ws,
                        buffers.fi_iq_q,
                        buffers.fi_iq_s,
                        buffers.fi_empty_k,
                        buffers.fi_empty_slots,
                        buffers.fi_q_rows,
                    )
                else:
                    self._score_pass(
                        layer,
                        iq_local,
                        sp.requests,
                        sp.lengths,
                        sp.tile_starts,
                        sp.tile_sizes,
                        logits[:n_local],
                        sp.splits,
                        work.block_m,
                        is_decode=True,
                    )
                    _run_unsorted_topk(
                        logits[:n_local], sp.lengths, indices[:n_local], row_starts[:n_local]
                    )
                selected = selection_lamport_allgather(
                    indices[:n_local, : self.topk],
                    sp.lam,
                    dst_rows=sp.dst_rows,
                    out=sp.gathered,
                )
                result = self.nvfp4_sparse_gqa(
                    q[rows],
                    *planes,
                    selected,
                    self.requests[rows],
                    page_size,
                    scale,
                    enable_pdl=self.enable_pdl,
                )
                return result.flatten(1), None

            q_pass = index_q[rows]
            used_fi = False
            if (
                work.fi_prefill is not None
                and fi_prefill_scratch is not None
                and layer in self.layout.fi_nvfp4_views
                and self.block_table is not None
                and work.fi_prefill.max_context <= 64 * self.block_table.shape[1]
                and q_pass.dtype in (torch.bfloat16, torch.float16)
            ):
                self._fi_select_prefill_threshold(
                    layer, q_pass, work.fi_prefill, indices, fi_prefill_scratch
                )
                used_fi = True
                if "prefill" not in _FI_SDSA_LOGGED:
                    _FI_SDSA_LOGGED.add("prefill")
                    logger.info(
                        "Nemotron Shortcut FlashInfer SDSA prefill threshold select active "
                        f"(topk={self.topk}, max_context={work.fi_prefill.max_context})"
                    )
            elif (
                buffers is not None
                and work.is_decode
                and buffers.fi_gvr2_ws is not None
                and self.fi_decode_lens is not None
                and layer in self.layout.fi_nvfp4_views
                and self.block_table is not None
                and logits.is_contiguous()
                and logits.dtype == torch.float32
                and logits.shape[1] <= 64 * self.block_table.shape[1]
                and 1 <= self.verify_width <= 8
                and n % self.verify_width == 0
                and work.start % self.verify_width == 0
                and work.end // self.verify_width <= buffers.fi_reqs.numel()
                and q_pass.dtype in (torch.bfloat16, torch.float16)
            ):
                r0 = work.start // self.verify_width
                r1 = work.end // self.verify_width
                self._fi_score_and_topk_decode(
                    layer,
                    q_pass,
                    buffers.fi_reqs[r0:r1],
                    self.fi_decode_lens[r0:r1],
                    logits[:n],
                    indices,
                    self.verify_width,
                    buffers.fi_gvr2_ws,
                    buffers.fi_iq_q,
                    buffers.fi_iq_s,
                    buffers.fi_empty_k,
                    buffers.fi_empty_slots,
                    buffers.fi_q_rows,
                )
                used_fi = True
            elif (
                buffers is None
                and work.fi_decode is not None
                and step_fi_logits is not None
                and step_fi_dec_aux is not None
                and self.fi_decode_lens is not None
                and layer in self.layout.fi_nvfp4_views
                and self.block_table is not None
                and triton.cdiv(work.width, 64) * 64 <= 64 * self.block_table.shape[1]
                and q_pass.dtype in (torch.bfloat16, torch.float16)
            ):
                fd = work.fi_decode
                fi_w = triton.cdiv(work.width, 64) * 64
                scores_f32 = step_fi_logits[: n * fi_w].view(n, fi_w)
                self._fi_score_and_topk_decode(
                    layer,
                    q_pass,
                    fd.reqs,
                    self.fi_decode_lens[fd.req_start : fd.req_end],
                    scores_f32,
                    indices,
                    fd.width_per_req,
                    *step_fi_dec_aux,
                )
                used_fi = True
                if "mixed_decode" not in _FI_SDSA_LOGGED:
                    _FI_SDSA_LOGGED.add("mixed_decode")
                    logger.info(
                        "Nemotron Shortcut FlashInfer SDSA mixed-step decode active "
                        f"(topk={self.topk}, width={fi_w}, w={fd.width_per_req})"
                    )

            if not used_fi:
                if logits is None:
                    use_f16 = self.fp16_logits
                    l_dtype = torch.float16 if use_f16 else torch.float32
                    aligned_w = triton.cdiv(work.width, 8 if use_f16 else 4) * (
                        8 if use_f16 else 4
                    )
                    logits = torch.empty((n, aligned_w), dtype=l_dtype, device=q.device)[
                        :, : work.width
                    ]
                self._score_pass(
                    layer,
                    q_pass,
                    self.requests[rows],
                    lengths,
                    work.tile_starts,
                    work.tile_sizes,
                    logits[:n],
                    work.splits,
                    work.block_m,
                    is_decode=work.is_decode,
                )
                _run_unsorted_topk(logits[:n], lengths, indices, row_starts)

            if tiles.per_row:
                q_slice = q[rows]
                use_fp8_o = (
                    plan_o is not None
                    and plan_o.kind == "fp8"
                    and plan_o.wants(n)
                    and len(self.passes) == 1
                    and self.topk >= 64
                    and q_slice.dtype == torch.bfloat16
                )
                fp8_out = (
                    torch.empty(
                        (n, q_slice.shape[1] * head_dim),
                        dtype=torch.float8_e4m3fn,
                        device=q.device,
                    )
                    if use_fp8_o
                    else None
                )
                compact_ok = (
                    q_slice.dtype == torch.bfloat16
                    and head_dim == 256
                    and page_size % 4 == 0
                    and self.topk >= 64
                    and (self.topk & (self.topk - 1)) == 0
                )
                fc_dec = self.fi_compact_decode
                if work.fi_compact is not None and compact_ok:
                    if len(self.passes) > 1 and out is None:
                        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
                    result = run_fi_compact_pass(
                        q_slice,
                        planes,
                        indices[:n, : self.topk],
                        work.fi_compact,
                        scale,
                        self.topk,
                        self.num_sms
                        or torch.cuda.get_device_properties(q.device).multi_processor_count,
                        out=out[rows] if out is not None else None,
                        fp8_out=fp8_out,
                        fp8_scale=plan_o.scale if fp8_out is not None else None,
                    )
                    if len(self.passes) == 1:
                        return result.flatten(1), fp8_out
                    continue
                if (
                    fc_dec is not None
                    and buffers is not None
                    and work.is_decode
                    and compact_ok
                    and n >= fc_dec.min_rows
                    and self.verify_width in fc_dec.row_groups_by_w
                    and n % self.verify_width == 0
                    and work.start % self.verify_width == 0
                    and work.width <= fc_dec.max_width
                    and work.end // self.verify_width <= fc_dec.group_reqs.numel()
                ):
                    r0 = work.start // self.verify_width
                    r1 = work.end // self.verify_width
                    if len(self.passes) > 1 and out is None:
                        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
                    result = run_fi_compact_decode(
                        q_slice,
                        planes,
                        indices[:n, : self.topk],
                        fc_dec.group_reqs[r0:r1],
                        self.verify_width,
                        work.width,
                        scale,
                        self.topk,
                        fc_dec,
                        out=out[rows] if out is not None else None,
                        fp8_out=fp8_out,
                        fp8_scale=plan_o.scale if fp8_out is not None else None,
                    )
                    if len(self.passes) == 1:
                        return result.flatten(1), fp8_out
                    continue
                result = self.nvfp4_sparse_gqa(
                    q_slice,
                    *planes,
                    indices[:n, : self.topk],
                    self.requests[rows],
                    page_size,
                    scale,
                    fp8_out=fp8_out,
                    fp8_scale=plan_o.scale if fp8_out is not None else None,
                    enable_pdl=self.enable_pdl,
                )
                if len(self.passes) == 1:
                    return result.flatten(1), fp8_out
                if out is None:
                    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
                out[rows] = result
                continue

            if out is None:
                out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
            words = triton.cdiv(work.width, 32)
            num_tiles = tiles.row0.numel()
            bits = step_bits[: n * words].view(n, words)
            scratch = step_scr[: num_tiles * 2 * words].view(num_tiles, 2 * words)
            cap = min(words * 32, tiles.max_rows * self.topk)
            union = step_union[: num_tiles * cap].view(num_tiles, cap)
            union_count = step_ucnt[:num_tiles]
            index_union(
                indices,
                lengths,
                tiles.row0,
                tiles.rows,
                bits,
                scratch,
                union,
                union_count,
                pad=False,
                expand=work.width <= tiles.max_rows * self.topk,
                row_programs=tiles.max_rows if self.num_ctx_tokens else 0,
            )
            if tiles.items:
                _context_kernel.sparse_context_attention(
                    q_items[rows],
                    decoded,
                    planes[4],
                    tiles.row0,
                    tiles.rows,
                    tiles.kv_base,
                    union,
                    union_count,
                    bits,
                    scale,
                    out[rows],
                    use_pdl=self.enable_pdl,
                )
                continue
            union_sparse_attention_nvfp4(
                q[rows],
                *planes,
                tiles.row0,
                tiles.rows,
                tiles.request,
                lengths,
                union,
                union_count,
                bits,
                page_size,
                scale,
                tiles.max_rows,
                causal=False,
                splits=tiles.splits,
                block_n=tiles.block_n,
                output=out[rows],
                dense_kv=None
                if decoded is None or tiles.kv_base is None
                else (decoded, tiles.kv_base),
            )
        if out is None:
            out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        return out.flatten(1), None

    def attend(self, qkv: torch.Tensor, out: torch.Tensor, rows: torch.Tensor, args: dict) -> None:
        """Run the context and generation portions using their own token-sparse dispatcher."""
        n_ctx = self.num_ctx_tokens
        qkv = qkv.contiguous()
        sparse = dict(
            args,
            use_paged_context_fmha=True,
            sparse_attn_indices_block_size=1,
            num_sparse_topk=self.topk,
        )
        if n_ctx:
            thop_attention(
                q=qkv[:n_ctx],
                output=out[:n_ctx],
                **dict(sparse, attention_input_type=1, sparse_attn_indices=rows[:, :n_ctx]),
            )
        if n_ctx < qkv.shape[0]:
            thop_attention(
                q=qkv[n_ctx:],
                output=out[n_ctx:],
                **dict(sparse, attention_input_type=2, sparse_attn_indices=rows[:, n_ctx:]),
            )


class IndexState:
    """Index-key cache binding and persistent selection buffers for generation."""

    def __init__(
        self,
        topk: int,
        layers: list[int],
        num_sms: int,
        *,
        index_dim: int,
        batch_invariant: bool = False,
        nvfp4_kv: bool = False,
        heads_per_kv: int = 1,
        kv_heads: int = 1,
        head_dim: int = 0,
        mapping: Any = None,
        bf16_triton_kv: bool = False,
        nvfp4_kv_store: Any = qsa_paged_kv_store_nvfp4,
        nvfp4_sparse_gqa: Any = qsa_paged_sparse_gqa_nvfp4,
    ) -> None:
        if topk <= 0 or topk % 4:
            raise ValueError("Token-sparse attention requires a positive top-k divisible by four")
        self.topk = topk
        self.layers = layers
        self.index_dim = index_dim
        self.num_sms = num_sms
        self.batch_invariant = batch_invariant
        # TRTLLM_ENABLE_PDL defaults on ("1"); resolve once at load so per-step QSA never reads os.environ.
        self.enable_pdl = os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"
        self.nvfp4_kv = nvfp4_kv
        self.bf16_triton_kv = bf16_triton_kv and not nvfp4_kv
        self.nvfp4_kv_store = nvfp4_kv_store
        self.nvfp4_sparse_gqa = nvfp4_sparse_gqa
        self.union = (
            nvfp4_kv
            and not batch_invariant
            and archs.is_sm100_or_sm103()
            and nvfp4_sparse_gqa is qsa_paged_sparse_gqa_nvfp4
        )
        self.context_rows = rows_per_tile(heads_per_kv)
        self.heads_per_kv = heads_per_kv
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.item_rows = 0
        if self.union and _context_kernel.supports(heads_per_kv, head_dim):
            self.item_rows = _context_kernel.rows_per_item(heads_per_kv)
        self._layouts: weakref.WeakKeyDictionary[object, _Layout] = weakref.WeakKeyDictionary()
        self._rows: torch.Tensor | None = None
        self._decode_tiles: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._width = 0
        self._nvfp4_index = False
        self._buffers: _DecodeBuffers | None = None
        self._mapping = mapping
        self._split_enabled = (
            self.union
            and mapping is not None
            and not mapping.enable_attention_dp
            and mapping.tp_size in (2, 4)
        )
        self._lam: SelectionLamport | None = None
        self._max_seqs = 0
        self._fi_compact_decode: FiCompactDecodeState | None = None

    def _use_fp16_logits(self, width: int, *, nvfp4_index: bool | None = None) -> bool:
        use_nvfp4_index = self._nvfp4_index if nvfp4_index is None else nvfp4_index
        return (
            self.topk >= 8
            and width >= _FP16_INDEX_MIN_SEQ
            and self.union
            and use_nvfp4_index
            and not self.batch_invariant
            and self._mapping is not None
            and (self._mapping.enable_attention_dp or self._mapping.tp_size == 1)
        )

    def bind(self, md: Any, device: torch.device) -> None:
        """Allocate decode buffers during profiling so KV-cache sizing accounts for the memory."""
        max_width = 1 + (md.max_total_draft_tokens or 0)
        rows = md.max_num_sequences * max_width
        width = getattr(md.kv_cache_manager, "mixed_precision_max_seq_len", md.max_seq_len)
        self._nvfp4_index = bool(getattr(md.kv_cache_manager, "nvfp4_index_key", False))
        self._rows = torch.arange(rows, dtype=torch.int32, device=device)
        self._decode_tiles = {}
        for w in range(1, max_width + 1):
            max_reqs = rows // w
            sub_starts = torch.arange(0, w, _DECODE_ROWS, dtype=torch.int32, device=device)
            sub_sizes = (w - sub_starts).clamp_max(_DECODE_ROWS)
            req_bases = torch.arange(max_reqs, dtype=torch.int32, device=device) * w
            self._decode_tiles[w] = (
                (req_bases[:, None] + sub_starts[None, :]).reshape(-1),
                sub_sizes.repeat(max_reqs),
            )
        self._width = width
        self._max_seqs = int(md.max_num_sequences)
        if width <= self.topk:
            self._buffers = None
            self._fi_compact_decode = None
            return
        tpb = getattr(md.kv_cache_manager, "tokens_per_block", None)
        if tpb is None:
            tpb = getattr(md, "tokens_per_block", None)
        tpb_ok = tpb is None or int(tpb) == 64
        fi_sdsa = _resolve_fi_sdsa() if _fi_sdsa_decode_enabled() else None
        use_fi_decode = (
            fi_sdsa is not None
            and self.union
            and self._nvfp4_index
            and self.index_dim == 128
            and not self.batch_invariant
            and tpb_ok
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3))
        )
        if not use_fi_decode and _fi_sdsa_decode_enabled() and self.union and self._nvfp4_index:
            logger.info(
                "Nemotron Shortcut FlashInfer SDSA decode skipped "
                f"(fi_sdsa={fi_sdsa is not None}, tpb={tpb}, width={width}, "
                f"index_dim={self.index_dim}, batch_invariant={self.batch_invariant})"
            )
        logits_width = triton.cdiv(width, 64) * 64 if use_fi_decode else width
        use_fp16_logits = False if use_fi_decode else self._use_fp16_logits(width)
        logits_dtype = torch.float16 if use_fp16_logits else torch.float32
        logits_elem = 2 if use_fp16_logits else 4
        logits_align = 8 if use_fp16_logits else 4
        score_rows = max(1, min(rows, _DECODE_SCORE_BYTES // (logits_elem * logits_width)))
        from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
            warmup_prefill,
        )

        # Decode uses the same per-row selection rule as prefill. Compile the selected
        # engine before a decode step can enter CUDA graph capture.
        warmup_prefill(
            self.topk,
            logits_width,
            deterministic=(logits_dtype == torch.float32),
            dtype=logits_dtype,
        )
        logits_buf = (
            torch.empty(score_rows, logits_width, dtype=torch.float32, device=device)
            if use_fi_decode
            else torch.empty(
                score_rows,
                triton.cdiv(width, logits_align) * logits_align,
                dtype=logits_dtype,
                device=device,
            )[:, :width]
        )
        self._buffers = _DecodeBuffers(
            torch.empty(rows, self.topk, dtype=torch.int32, device=device),
            None
            if (self.nvfp4_kv or self.bf16_triton_kv)
            else torch.empty(1, rows, 2, self.topk, dtype=torch.int32, device=device),
            logits_buf,
        )
        if self.union:
            buffers = self._buffers
            buffers.row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
            if use_fi_decode and not torch.cuda.is_current_stream_capturing():
                try:
                    fi_gvr2_ws = torch.zeros(
                        fi_sdsa["gvr2_workspace_bytes"](), dtype=torch.uint8, device=device
                    )
                    fi_iq_q = torch.empty((rows, 64), dtype=torch.uint8, device=device)
                    fi_iq_s = torch.empty((rows, 8), dtype=torch.float8_e4m3fn, device=device)
                    fi_empty_k = torch.empty((0, 128), dtype=torch.bfloat16, device=device)
                    fi_empty_slots = torch.empty((0,), dtype=torch.int64, device=device)
                    fi_q_rows = torch.arange(rows, dtype=torch.int64, device=device)
                    fi_reqs = torch.arange(self._max_seqs, dtype=torch.int32, device=device)
                    warm_max_w = min(max_width, 8, score_rows)
                    base_kc = torch.zeros((1, 64, 64), dtype=torch.uint8, device=device)
                    base_ks = torch.zeros((1, 64, 8), dtype=torch.float8_e4m3fn, device=device)
                    wide_kc = torch.as_strided(base_kc, (1, 64, 64), (1 << 31, 64, 1))
                    wide_ks = torch.as_strided(base_ks, (1, 64, 8), (1 << 31, 8, 1))
                    min_pages = logits_width // 64
                    warm_bts: list[torch.Tensor] = []
                    seen_bt_align: set[int] = set()
                    for d in range(4):
                        cols = min_pages + d
                        al = math.gcd(cols * 4, 16)
                        if al not in seen_bt_align:
                            seen_bt_align.add(al)
                            warm_bts.append(torch.zeros((1, cols), dtype=torch.int32, device=device))
                    warm_lens = torch.zeros((1,), dtype=torch.int32, device=device)
                    warm_reqs = torch.zeros((1,), dtype=torch.int32, device=device)
                    warm_q = torch.zeros((warm_max_w, 128), dtype=torch.bfloat16, device=device)
                    for kc_w, ks_w in ((base_kc, base_ks), (wide_kc, wide_ks)):
                        fi_sdsa["quantize_write_index_qk_nvfp4"](
                            fi_empty_k,
                            fi_empty_slots,
                            warm_q,
                            fi_q_rows[:warm_max_w],
                            key_cache=kc_w,
                            key_scales=ks_w,
                            packed_query=fi_iq_q[:warm_max_w],
                            query_scales=fi_iq_s[:warm_max_w],
                        )
                    for w in range(1, warm_max_w + 1):
                        for kc_w, ks_w in ((base_kc, base_ks), (wide_kc, wide_ks)):
                            for warm_bt in warm_bts:
                                fi_sdsa["indexer_scores"](
                                    fi_iq_q[:w],
                                    kc_w,
                                    warm_bt,
                                    warm_lens,
                                    requests=warm_reqs,
                                    scores=buffers.logits[:w],
                                    query_scales=fi_iq_s[:w],
                                    key_scales=ks_w,
                                )
                        max_pass_rows = min(rows, (score_rows // w) * w)
                        fi_sdsa["gvr2_warmup_varlen"](
                            top_k=self.topk,
                            max_seq_len=logits_width,
                            compress_ratio=1,
                            next_n=w,
                            num_rows_list=list(range(w, max_pass_rows + 1, w)),
                            row_stride=logits_width,
                        )
                        fi_sdsa["gvr2_run_varlen"](
                            buffers.logits[:w],
                            None,
                            warm_lens,
                            buffers.indices[:w],
                            next_n=w,
                            max_seq_len=logits_width,
                            workspace=fi_gvr2_ws,
                            top_k=self.topk,
                        )
                    buffers.fi_gvr2_ws = fi_gvr2_ws
                    buffers.fi_iq_q = fi_iq_q
                    buffers.fi_iq_s = fi_iq_s
                    buffers.fi_empty_k = fi_empty_k
                    buffers.fi_empty_slots = fi_empty_slots
                    buffers.fi_q_rows = fi_q_rows
                    buffers.fi_reqs = fi_reqs
                    logger.info(
                        "Nemotron Shortcut FlashInfer SDSA decode active "
                        f"(max_seq_len={width}, logits_width={logits_width}, "
                        f"topk={self.topk}, max_width={warm_max_w}, max_pass_rows={score_rows})"
                    )
                except Exception as error:
                    logger.warning(
                        "Nemotron Shortcut FlashInfer SDSA decode warmup failed; "
                        f"falling back after {type(error).__name__}: {error}"
                    )
            self._fi_compact_decode = build_fi_compact_decode_state(
                device=device,
                max_seqs=self._max_seqs,
                max_width=max_width,
                max_seq_len=logits_width,
                topk=self.topk,
                kv_heads=self.kv_heads,
                q_per_kv=self.heads_per_kv,
                head_dim=self.head_dim,
                num_sms=self.num_sms,
                tokens_per_block=int(tpb) if tpb is not None else 64,
            )
            if (
                self._split_enabled
                and width >= _INDEX_SPLIT_MIN_SEQ
                and self._max_seqs >= self._mapping.tp_size
            ):
                tp_sz = self._mapping.tp_size
                self._lam = build_selection_lamport(self._mapping, max(rows, tp_sz) * self.topk)
                if self._lam is not None:
                    buffers.gathered = torch.empty(
                        rows, self.topk, dtype=torch.int32, device=device
                    )
                    tp = self._lam.world
                    rank = self._lam.rank
                    warm_src = torch.zeros((1, self.topk), dtype=torch.int32, device=device)
                    warm_dst = torch.arange(tp, dtype=torch.int32, device=device)
                    selection_lamport_allgather(warm_src, self._lam, dst_rows=warm_dst)
                    torch.cuda.synchronize()
                    logger.info(
                        "Nemotron Shortcut decode index split active: "
                        f"TP{tp} rank {rank}, capacity {rows} rows"
                    )

    def _union_tiles(
        self,
        row0: torch.Tensor,
        rows: torch.Tensor,
        request: torch.Tensor,
        max_rows: int,
        block_n: int = _UNION_BLOCK_N,
    ) -> _Tiles:
        splits = _union_splits(
            row0.numel(), self.num_sms, min(MAX_SPLITS, max(1, self.topk // _UNION_BLOCK_N))
        )
        return _Tiles(row0, rows, request, max_rows, splits, block_n=block_n)

    def _host_tiles(
        self, seq_lens: list[int], device: torch.device, kv_bases: list[int] | None
    ) -> _Tiles:
        """Build causal attention tiles over every row of an eager step."""
        row0, sizes, request = [], [], []
        offset = 0
        for b, length in enumerate(seq_lens):
            for row in range(0, length, self.context_rows):
                row0.append(offset + row)
                sizes.append(min(self.context_rows, length - row))
                request.append(b)
            offset += length
        columns = [row0, sizes, request]
        if kv_bases is not None:
            columns.append([kv_bases[b] for b in request])
        grid = maybe_pin_memory(torch.tensor(columns, dtype=torch.int32))
        grid = grid.to(device, non_blocking=True)
        tiles = self._union_tiles(
            grid[0], grid[1], grid[2], self.context_rows, block_n=_CONTEXT_BLOCK_N
        )
        if kv_bases is not None:
            tiles.kv_base = grid[3]
        return tiles

    def _cache_layout(self, md: Any) -> _Layout:
        manager = md.kv_cache_manager
        layout = self._layouts.get(manager)
        if layout is None:
            layout = _Layout(
                manager, md, self.layers, self.index_dim, self.nvfp4_kv, self.bf16_triton_kv
            )
            self._layouts[manager] = layout
        return layout

    def _context_kernel_ready(self, device: torch.device) -> bool:
        """Check once per eager geometry whether the CuTe DSL context attention kernel runs."""
        if not self.item_rows:
            return False
        key = (
            "items",
            self.heads_per_kv,
            self.kv_heads,
            self.head_dim,
            device.index,
            self.enable_pdl,
        )
        ok = _WARMED.get(key)
        if ok is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            try:
                _context_kernel.warm(
                    self.heads_per_kv,
                    self.kv_heads,
                    self.head_dim,
                    device,
                    use_pdl=self.enable_pdl,
                )
                ok = True
            except (RuntimeError, ValueError, ImportError, triton.OutOfResources) as error:
                ok = False
                logger.warning(
                    "Nemotron Shortcut context attention: the Triton union kernel serves context "
                    f"steps from now on, after {type(error).__name__}: {error}"
                )
            _WARMED[key] = ok
        return ok

    def _build_fi_prefill_pass(
        self,
        group: list[tuple[int, int, int, int]],
        starts: list[int],
        seq_lens: list[int],
        all_kv_lens: list[int],
        req_offset: int,
        device: torch.device,
        *,
        kv_cuda: torch.Tensor | None = None,
        lengths_cuda: torch.Tensor | None = None,
    ) -> _FiPrefillPass:
        """Build 128-row FlashInfer SDSA threshold-selection metadata for one prefill pass."""
        segments: list[tuple[int, int, int, int]] = []
        for row, size, b, idx in group:
            if segments and segments[-1][2] == b:
                seg_row0, seg_len, seg_b, seg_idx = segments[-1]
                segments[-1] = (seg_row0, seg_len + size, seg_b, seg_idx)
            else:
                segments.append((row, size, b, idx))
        req_start = segments[0][2]
        req_end = segments[-1][2] + 1
        n_reqs = req_end - req_start
        pass_kv_lens = [all_kv_lens[b - req_offset] for b in range(req_start, req_end)]
        use_device_lens = kv_cuda is not None and lengths_cuda is not None
        max_context = max(max(pass_kv_lens) + (16 if use_device_lens else 0), self.topk)
        sample_cap = max(
            _FI_PREFILL_TILE,
            _FI_PREFILL_TILE
            * triton.cdiv(
                max_context * _FI_PREFILL_SAMPLES,
                _FI_PREFILL_TILE * _FI_PREFILL_PAGE * _FI_PREFILL_PAGES,
            ),
        )
        tile_reqs_list: list[int] = []
        row_ends_list: list[int] = []
        q_slots_list: list[int] = []
        tile_base = 0
        for seg_row0, seg_len, b, idx in segments:
            local_req = b - req_start
            n_req_tiles = triton.cdiv(seg_len, _FI_PREFILL_TILE)
            tile_reqs_list.extend([local_req] * n_req_tiles)
            padded = n_req_tiles * _FI_PREFILL_TILE
            q_slots_list.extend(range(tile_base, tile_base + seg_len))
            if not use_device_lens:
                kv_start = all_kv_lens[idx] - seq_lens[idx] + (seg_row0 - starts[idx])
                row_ends_list.extend(range(kv_start + 1, kv_start + 1 + seg_len))
                row_ends_list.extend([0] * (padded - seg_len))
            tile_base += padded
        n_tiles = len(tile_reqs_list)
        tiled_rows = tile_base
        stride_keys = _FI_PREFILL_PAGE * _FI_PREFILL_PAGES
        q_tiled_slots = maybe_pin_memory(torch.tensor(q_slots_list, dtype=torch.int64)).to(
            device, non_blocking=True
        )
        if use_device_lens:
            pass_start = group[0][0]
            pass_end = group[-1][0] + group[-1][1]
            tile_reqs = maybe_pin_memory(torch.tensor(tile_reqs_list, dtype=torch.int32)).to(
                device, non_blocking=True
            )
            row_ends = torch.zeros((tiled_rows,), dtype=torch.int32, device=device)
            row_ends.index_copy_(0, q_tiled_slots, lengths_cuda[pass_start:pass_end])
            sample_ends = (
                ((kv_cuda[req_start:req_end] // stride_keys) * _FI_PREFILL_SAMPLES)
                .clamp(min=0, max=sample_cap)
                .to(torch.int32)
                .contiguous()
            )
        else:
            sample_ends_list = [(kv // stride_keys) * _FI_PREFILL_SAMPLES for kv in pass_kv_lens]
            packed_i32 = maybe_pin_memory(
                torch.tensor(tile_reqs_list + row_ends_list + sample_ends_list, dtype=torch.int32)
            ).to(device, non_blocking=True)
            tile_reqs = packed_i32[:n_tiles]
            row_ends = packed_i32[n_tiles : n_tiles + tiled_rows]
            sample_ends = packed_i32[n_tiles + tiled_rows :]
        group_reqs = tile_reqs.repeat_interleave(_FI_PREFILL_TILE // 8).contiguous()
        sample_row_ends = (
            ((row_ends // stride_keys) * _FI_PREFILL_SAMPLES)
            .clamp(min=0, max=sample_cap)
            .to(torch.int32)
        )
        sample_group_ends = sample_row_ends.view(-1, 8).amax(1).contiguous()
        sample_pages = sample_cap // _FI_PREFILL_PAGE
        sample_table = torch.arange(
            n_reqs * sample_pages, dtype=torch.int32, device=device
        ).view(n_reqs, sample_pages)
        rank, capacity = _FI_PREFILL_RANK_CAP[self.topk]
        return _FiPrefillPass(
            req_start=req_start,
            req_end=req_end,
            n_tiles=n_tiles,
            tiled_rows=tiled_rows,
            max_context=max_context,
            sample_cap=sample_cap,
            rank=rank,
            capacity=capacity,
            tile_reqs=tile_reqs,
            group_reqs=group_reqs,
            row_ends=row_ends,
            q_tiled_slots=q_tiled_slots,
            sample_ends=sample_ends,
            sample_row_ends=sample_row_ends,
            sample_group_ends=sample_group_ends,
            sample_table=sample_table,
            sample_offsets=_fi_sample_offsets(device, sample_cap),
        )

    def _prefill_passes(
        self,
        seq_lens: list[int],
        width: int,
        device: torch.device,
        kv_bases: list[int] | None = None,
        kv_lens: list[int] | None = None,
        row_offset: int = 0,
        req_offset: int = 0,
        force_per_row: bool = False,
        tile_m: int = _PREFILL_ROWS,
        is_decode: bool = False,
        nvfp4_index: bool | None = None,
        all_kv_lens: list[int] | None = None,
        kv_cuda: torch.Tensor | None = None,
        lengths_cuda: torch.Tensor | None = None,
    ) -> list[_Pass]:
        """Partition contiguous rows of each request without exceeding the score-buffer budget."""
        tiles = []
        offset = row_offset
        starts = []
        for idx, length in enumerate(seq_lens):
            b = req_offset + idx
            starts.append(offset)
            for row in range(0, length, tile_m):
                tiles.append((offset + row, min(tile_m, length - row), b, idx))
            offset += length
        items = (
            not force_per_row
            and kv_bases is not None
            and kv_lens is not None
            and self._context_kernel_ready(device)
        )
        per_row = self.union and (force_per_row or not items)
        height = 1 if per_row else (self.item_rows if items else self.context_rows)
        prefix = [kv - n for kv, n in zip(kv_lens, seq_lens)] if items else []
        use_nvfp4 = self._nvfp4_index if nvfp4_index is None else nvfp4_index
        is_sm10x = device.type == "cuda" and torch.cuda.get_device_capability(device) in (
            (10, 0),
            (10, 3),
        )
        fi_sdsa = _resolve_fi_sdsa() if (self.union and use_nvfp4 and is_sm10x) else None
        use_fi_prefill = (
            fi_sdsa is not None
            and not is_decode
            and not self.batch_invariant
            and self.index_dim == 128
            and self.topk in _FI_PREFILL_RANK_CAP
            and all_kv_lens is not None
            and width >= _fi_sdsa_prefill_min_seq()
            and _fi_sdsa_prefill_enabled()
        )
        dec_uniform_w = (
            seq_lens[0]
            if (
                is_decode
                and seq_lens
                and 1 <= seq_lens[0] <= 8
                and all(length == seq_lens[0] for length in seq_lens)
            )
            else 0
        )
        use_fi_decode = (
            fi_sdsa is not None
            and dec_uniform_w > 0
            and not self.batch_invariant
            and self.index_dim == 128
            and _fi_sdsa_decode_enabled()
        )
        use_fi_compact_base = (
            per_row
            and all_kv_lens is not None
            and not self.batch_invariant
            and self.head_dim == 256
            and self.topk >= 64
            and (self.topk & (self.topk - 1)) == 0
            and is_sm10x
            and fi_compact_attn_enabled()
            and resolve_fi_compact_attn() is not None
        )
        fi_compact_min_rows = (
            fi_compact_decode_min_rows() if is_decode else fi_compact_ctx_min_rows()
        )
        prefill_elem = (
            4
            if use_fi_decode
            else (2 if self._use_fp16_logits(width, nvfp4_index=nvfp4_index) else 4)
        )
        eff_width = triton.cdiv(width, 64) * 64 if use_fi_decode else width
        budget = max(tile_m, _PREFILL_SCORE_BYTES // (prefill_elem * eff_width))
        if use_fi_decode:
            budget = max(dec_uniform_w, (budget // dec_uniform_w) * dec_uniform_w)
        passes = []
        first = 0
        while first < len(tiles):
            start = tiles[first][0]
            if use_fi_prefill:
                end = first
                req_counts: dict[int, int] = {}
                total_fi_tiles = 0
                while end < len(tiles):
                    _, size, b, _ = tiles[end]
                    prev_q = req_counts.get(b, 0)
                    prev_t = triton.cdiv(prev_q, _FI_PREFILL_TILE) if prev_q else 0
                    new_t = triton.cdiv(prev_q + size, _FI_PREFILL_TILE)
                    if end > first and total_fi_tiles - prev_t + new_t > _FI_PREFILL_MAX_TILES:
                        break
                    req_counts[b] = prev_q + size
                    total_fi_tiles = total_fi_tiles - prev_t + new_t
                    end += 1
            else:
                end = first + 1
                while end < len(tiles) and tiles[end][0] + tiles[end][1] - start <= budget:
                    end += 1
            group = tiles[first:end]
            columns = [[row - start for row, _, _, _ in group], [size for _, size, _, _ in group]]
            attn = []
            if self.union and not per_row:
                attn = [
                    (row - start + sub, min(height, size - sub), b, idx)
                    for row, size, b, idx in group
                    for sub in range(0, size, height)
                ]
                if items:
                    attn.sort(key=lambda a: -(prefix[a[3]] + start + a[0] - starts[a[3]] + a[1]))
                columns += [[a[0] for a in attn], [a[1] for a in attn], [a[2] for a in attn]]
                if kv_bases is not None:
                    columns.append([kv_bases[a[3]] for a in attn])
            grid = maybe_pin_memory(torch.tensor(sum(columns, []), dtype=torch.int32))
            grid = grid.to(device, non_blocking=True)
            n = len(group)
            target_mult = 26 if width >= 65536 else 8
            splits = min(
                triton.cdiv(target_mult * self.num_sms, n), triton.cdiv(width, _SCORE_COLS)
            )
            last_start, last_size, _, _ = group[-1]
            pass_end = last_start + last_size
            fi_prefill_meta = (
                self._build_fi_prefill_pass(
                    group,
                    starts,
                    seq_lens,
                    all_kv_lens,
                    req_offset,
                    device,
                    kv_cuda=kv_cuda,
                    lengths_cuda=lengths_cuda,
                )
                if use_fi_prefill
                else None
            )
            fi_decode_meta = None
            if use_fi_decode and (pass_end - start) % dec_uniform_w == 0:
                r_start = group[0][2]
                r_end = group[-1][2] + 1
                if (r_end - r_start) * dec_uniform_w == pass_end - start:
                    fi_decode_meta = _FiDecodePass(
                        reqs=torch.arange(r_start, r_end, dtype=torch.int32, device=device),
                        req_start=r_start,
                        req_end=r_end,
                        width_per_req=dec_uniform_w,
                    )
            fi_compact_meta = (
                build_fi_compact_pass(
                    group, start, all_kv_lens, req_offset, self.topk, device
                )
                if (use_fi_compact_base and (pass_end - start) >= fi_compact_min_rows)
                else None
            )
            work = _Pass(
                start,
                pass_end,
                grid[:n],
                grid[n : 2 * n],
                splits,
                width,
                tile_m,
                is_decode=is_decode,
                fi_decode=fi_decode_meta,
                fi_prefill=fi_prefill_meta,
                fi_compact=fi_compact_meta,
            )
            if self.union:
                if per_row:
                    work.attn = _PER_ROW_TILES
                else:
                    m = len(attn)
                    tiles_at = grid[2 * n :].view(-1, m)
                    work.attn = self._union_tiles(
                        tiles_at[0],
                        tiles_at[1],
                        tiles_at[2],
                        height,
                        block_n=_CONTEXT_BLOCK_N,
                    )
                    work.attn.items = items
                    if kv_bases is not None:
                        work.attn.kv_base = tiles_at[3]
            passes.append(work)
            first = end
        return passes

    def prefill_plan(self, md: Any, n_rows: int) -> IndexPlan:
        """Build an eager plan including cached prefixes, chunks, and mixed generation rows."""
        layout = self._cache_layout(md)
        nvfp4_index = bool(getattr(layout, "nvfp4_index", self._nvfp4_index))
        seq = md.seq_lens_cuda[: md.num_seqs]
        kv = md.kv_lens_cuda_runtime[: md.num_seqs]
        requests = torch.repeat_interleave(
            torch.arange(md.num_seqs, dtype=torch.int32, device=seq.device), seq, output_size=n_rows
        )
        starts = torch.cumsum(seq, 0, dtype=torch.int32) - seq
        rows = torch.arange(n_rows, dtype=torch.int32, device=seq.device)
        positions = (kv - seq)[requests] + rows - starts[requests]
        width = int(md.kv_lens_runtime[: md.num_seqs].max()) if n_rows else 0
        passes: list[_Pass] = []
        causal_tiles = None
        seq_lens = md.seq_lens[: md.num_seqs].tolist()
        kv_lens_all = md.kv_lens_runtime[: md.num_seqs].tolist() if n_rows else []
        num_ctx = min(int(md.num_contexts), len(seq_lens))
        dense_kv = None
        kv_bases = ctx_kv_lens = None
        # A pure decode graph uses token-sparse attention whenever its maximum sequence length
        # exceeds top-k; deterministic mode keeps the same arithmetic on mixed prefill steps.
        sparse_step = width > self.topk or (self.batch_invariant and self._buffers is not None)
        all_dense = False
        if self.union and n_rows:
            if kv_lens_all and sum(kv_lens_all) * self.kv_heads <= _DENSE_KV_ALL_TOKENS:
                all_dense = True
                cand_kv = kv_lens_all
                dense_count = len(kv_lens_all)
            else:
                dense_count = num_ctx if (sparse_step and num_ctx > 0) else len(kv_lens_all)
                cand_kv = kv_lens_all[:dense_count]
            use_dense_kv = bool(cand_kv) and sum(cand_kv) * self.kv_heads <= _DENSE_KV_TOKENS
            if use_dense_kv and sparse_step:
                # Skip unpacking the dense KV table when paged sparse attention touches fewer
                # total positions (for example one context row over a long cached prefix).
                paged_positions = sum(
                    q_len * min(kv_len, self.topk)
                    for q_len, kv_len in zip(seq_lens[:dense_count], cand_kv)
                )
                if sum(cand_kv) > paged_positions:
                    use_dense_kv = False
            if (
                use_dense_kv
                and sparse_step
                and not self.batch_invariant
                and self.head_dim == 256
                and self.topk >= 64
                and (self.topk & (self.topk - 1)) == 0
                and fi_compact_attn_enabled()
                and fi_compact_override_dense(sum(cand_kv) * self.kv_heads)
                and resolve_fi_compact_attn() is not None
                and sum(seq_lens[:dense_count]) >= fi_compact_ctx_min_rows()
            ):
                use_dense_kv = False
            if use_dense_kv:
                kv_bases = [0, *itertools.accumulate(cand_kv)][:-1]
                ctx_kv_lens = cand_kv
                table = maybe_pin_memory(
                    torch.tensor([list(range(dense_count)), cand_kv, kv_bases], dtype=torch.int32)
                ).to(seq.device, non_blocking=True)
                dense_kv = _DenseKv(table[0], table[1], table[2], sum(cand_kv), max(cand_kv))
        prefill_tile_m = _DECODE_ROWS if self.batch_invariant else _PREFILL_ROWS
        if sparse_step:
            kv_i32 = kv.to(torch.int32)
            lengths_i32 = (positions + 1).to(torch.int32)
            if all_dense or num_ctx == len(seq_lens):
                passes = self._prefill_passes(
                    seq_lens,
                    max(width, self.topk),
                    seq.device,
                    kv_bases,
                    ctx_kv_lens,
                    row_offset=0,
                    req_offset=0,
                    force_per_row=False,
                    tile_m=prefill_tile_m,
                    is_decode=False,
                    nvfp4_index=nvfp4_index,
                    all_kv_lens=kv_lens_all,
                    kv_cuda=kv_i32,
                    lengths_cuda=lengths_i32,
                )
            else:
                if num_ctx > 0:
                    ctx_w = max(max(kv_lens_all[:num_ctx]), self.topk)
                    passes.extend(
                        self._prefill_passes(
                            seq_lens[:num_ctx],
                            ctx_w,
                            seq.device,
                            kv_bases,
                            ctx_kv_lens,
                            row_offset=0,
                            req_offset=0,
                            force_per_row=False,
                            tile_m=prefill_tile_m,
                            is_decode=False,
                            nvfp4_index=nvfp4_index,
                            all_kv_lens=kv_lens_all[:num_ctx],
                            kv_cuda=kv_i32,
                            lengths_cuda=lengths_i32,
                        )
                    )
                if num_ctx < len(seq_lens):
                    dec_w = max(max(kv_lens_all[num_ctx:]), self.topk)
                    dec_row0 = sum(seq_lens[:num_ctx])
                    passes.extend(
                        self._prefill_passes(
                            seq_lens[num_ctx:],
                            dec_w,
                            seq.device,
                            None,
                            None,
                            row_offset=dec_row0,
                            req_offset=num_ctx,
                            force_per_row=True,
                            tile_m=_DECODE_ROWS,
                            is_decode=True,
                            nvfp4_index=nvfp4_index,
                            all_kv_lens=kv_lens_all[num_ctx:],
                        )
                    )
        elif self.union and n_rows:
            causal_tiles = self._host_tiles(seq_lens, seq.device, kv_bases)
        fi_dec_lens = (
            kv.to(torch.int32).contiguous()
            if any(p.fi_decode is not None for p in passes)
            else None
        )
        return IndexPlan(
            layout,
            md.kv_cache_block_offsets[layout.pool],
            requests,
            positions.to(torch.int32),
            md.num_ctx_tokens,
            self.topk,
            passes,
            verify_width=generation_width(
                n_rows - md.num_ctx_tokens, md.num_seqs - md.num_contexts
            ),
            batch_invariant=self.batch_invariant,
            causal_tiles=causal_tiles,
            dense_kv=dense_kv,
            context_rows=self.context_rows,
            fp16_logits=self._use_fp16_logits(width, nvfp4_index=nvfp4_index),
            enable_pdl=self.enable_pdl,
            nvfp4_kv_store=self.nvfp4_kv_store,
            nvfp4_sparse_gqa=self.nvfp4_sparse_gqa,
            fi_decode_lens=fi_dec_lens,
            num_sms=self.num_sms,
        )

    def plan(self, md: Any, n_rows: int) -> IndexPlan:
        if md.num_contexts:
            return self.prefill_plan(md, n_rows)
        return self.decode_plan(md, n_rows)

    def decode_plan(self, md: Any, n_rows: int) -> IndexPlan:
        """Build a graph-capturable generation plan using device-resident runtime lengths."""
        if self._rows is None:
            raise RuntimeError("IndexState.bind must run before decoding")
        if n_rows > self._rows.numel():
            raise ValueError(f"{n_rows} generation rows exceed the reserved index buffers")
        # A cache manager clamps its sequence limit to its pool, so two managers can differ.
        if md.max_seq_len > self._width:
            raise ValueError(
                f"The cache manager admits {md.max_seq_len} tokens per sequence, but the "
                f"index buffers were bound for {self._width}"
            )
        width_per_request = generation_width(n_rows, md.num_seqs)
        layout = self._cache_layout(md)
        rows = self._rows[:n_rows]
        if width_per_request == 1:
            requests = rows
            positions = (md.kv_lens_cuda_runtime[:n_rows] - 1).to(torch.int32)
        else:
            requests = rows // width_per_request
            positions = (
                md.kv_lens_cuda_runtime[requests] - width_per_request + rows % width_per_request
            )
        buffers = self._buffers
        passes: list[_Pass] = []
        w = width_per_request
        causal_tiles = None
        decode_split = None
        if buffers is not None:
            score_rows, width = buffers.logits.shape
            if w <= score_rows:
                tile_row0, tile_rows = self._decode_tiles[w]
                tiles_per_req = triton.cdiv(w, _DECODE_ROWS)
                group_size = (score_rows // w) * w
                unit_tiles = False
            else:
                tile_row0, tile_rows = self._decode_tiles[1]
                tiles_per_req = w
                group_size = score_rows
                unit_tiles = True
            for start in range(0, n_rows, group_size):
                end = min(n_rows, start + group_size)
                size = end - start
                n_tiles = size if unit_tiles else (size // w) * tiles_per_req
                splits = min(
                    triton.cdiv(32 * self.num_sms, n_tiles), triton.cdiv(width, _SCORE_COLS)
                )
                work = _Pass(
                    start,
                    end,
                    tile_row0[:n_tiles],
                    tile_rows[:n_tiles],
                    splits,
                    width,
                    _DECODE_ROWS,
                    is_decode=True,
                )
                if self.union:
                    work.attn = _PER_ROW_TILES
                passes.append(work)
            b_total = n_rows // w
            if (
                self._lam is not None
                and len(passes) == 1
                and not unit_tiles
                and buffers.gathered is not None
                and b_total >= self._lam.world
                and b_total % self._lam.world == 0
                and b_total <= self._max_seqs
            ):
                tp = self._lam.world
                rank = self._lam.rank
                b_local = b_total // tp
                n_local_tiles = b_local * tiles_per_req
                n_local_rows = b_local * w
                dst_rows = self._rows[:n_rows].view(b_local, tp, w).transpose(0, 1).reshape(-1)
                own_rows = dst_rows[rank * n_local_rows : (rank + 1) * n_local_rows].long()
                local_reqs = requests.index_select(0, own_rows)
                local_lens = positions.index_select(0, own_rows) + 1
                local_splits = min(
                    triton.cdiv(32 * self.num_sms, n_local_tiles), triton.cdiv(width, _SCORE_COLS)
                )
                fi_split_reqs = (
                    self._rows[rank:b_total:tp].contiguous()
                    if buffers.fi_gvr2_ws is not None
                    else None
                )
                fi_split_lens = (
                    md.kv_lens_cuda_runtime[rank:b_total:tp].to(torch.int32).contiguous()
                    if buffers.fi_gvr2_ws is not None
                    else None
                )
                decode_split = _DecodeSplit(
                    lam=self._lam,
                    own_rows=own_rows,
                    dst_rows=dst_rows,
                    requests=local_reqs,
                    lengths=local_lens,
                    tile_starts=tile_row0[:n_local_tiles],
                    tile_sizes=tile_rows[:n_local_tiles],
                    splits=local_splits,
                    gathered=buffers.gathered[:n_rows],
                    fi_requests=fi_split_reqs,
                    fi_lengths=fi_split_lens,
                )
        fi_dec_lens = (
            md.kv_lens_cuda_runtime[: n_rows // w].to(torch.int32)
            if (buffers is not None and buffers.fi_gvr2_ws is not None and n_rows % w == 0)
            else None
        )
        return IndexPlan(
            layout,
            md.kv_cache_block_offsets[layout.pool],
            requests,
            positions,
            0,
            self.topk,
            passes,
            buffers,
            verify_width=width_per_request,
            batch_invariant=self.batch_invariant,
            causal_tiles=causal_tiles,
            decode_split=decode_split,
            enable_pdl=self.enable_pdl,
            nvfp4_kv_store=self.nvfp4_kv_store,
            nvfp4_sparse_gqa=self.nvfp4_sparse_gqa,
            fi_decode_lens=fi_dec_lens,
            fi_compact_decode=self._fi_compact_decode,
            num_sms=self.num_sms,
        )
