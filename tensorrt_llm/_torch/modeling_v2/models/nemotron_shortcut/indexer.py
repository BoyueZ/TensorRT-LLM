# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan causal dot-product selection over the one-head, paged index-key cache."""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_bf16 import (
    qsa_paged_kv_store_bf16,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_nvfp4 import (
    qsa_paged_kv_store_nvfp4,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_bf16 import (
    qsa_paged_sparse_gqa_bf16,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_nvfp4 import (
    qsa_paged_sparse_gqa_nvfp4,
)
from tensorrt_llm._utils import maybe_pin_memory

from .attention_metadata import generation_width
from .ops.attention.index_fp8_sm90 import index_key_store_fp8_sm90, index_scores_fp8_sm90
from .ops.attention.index_key_store import index_key_store
from .ops.attention.index_pool_rows import index_pool_rows
from .ops.attention.index_scores import index_scores
from .ops.attention.index_topk_rows import (
    _zero_row_starts,
    index_topk_decode_varlen,
    index_topk_rows,
)
from .ops.attention.index_union_sm90 import (
    can_prefill_union_hash_sm90,
    index_union_sm90,
    mtp_union_hash_sm90,
    mtp_union_smem_sm90,
    prefill_union_hash_sm90,
)
from .ops.attention.qsa_sparse_gqa_sm90 import qsa_sparse_gqa_bf16_sm90
from .ops.attention.union_sparse_attention_sm90 import (
    sm90_union_bq,
    union_sparse_attention_bf16_sm90,
)

_PREFILL_ROWS = 64
_DECODE_ROWS = 16
_SCORE_COLS = 64
_PREFILL_SCORE_BYTES = 1 << 30
_DECODE_SCORE_BYTES = 1400 * (1 << 20)
_SM90_BF16_UNION_PREFILL = os.environ.get("TLLM_SHORTCUT_SM90_BF16_UNION_PREFILL", "1") != "0"
_SM90_BF16_UNION_MTP_DECODE = os.environ.get("TLLM_SHORTCUT_SM90_BF16_UNION_MTP_DECODE", "0") == "1"
_SM90_FP8_INDEX_KEY = os.environ.get("TLLM_SHORTCUT_SM90_FP8_INDEX_KEY", "1") != "0"
_SM90_BF16_INDEX_LOGITS = os.environ.get("TLLM_SHORTCUT_SM90_BF16_INDEX_LOGITS", "1") != "0"
_VARLEN_MAX_REQS = 32


def _union_splits(num_tiles: int, num_sms: int, max_splits: int = 8) -> int:
    """Choose split-K ways so tiles cover ~2 SM waves while staying within 4 * num_sms."""
    if num_tiles <= 0 or num_tiles >= num_sms:
        return 1
    target = triton.cdiv(2 * num_sms, num_tiles)
    cap = max(1, (4 * num_sms) // num_tiles)
    return max(1, min(max_splits, cap, target))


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
        self.views = {}
        self.nvfp4_planes = {}
        self.bf16_planes = {}
        self.layer_in_pool = {}
        pools = set()
        for layer in layers:
            if layer not in manager.layer_offsets:
                continue
            if getattr(manager, "compact_fp8_index_key", False):
                view = manager.get_index_k_buffer(
                    layer, head_dim=index_dim + 4, dtype=torch.uint8
                )
            else:
                view = manager.get_index_k_buffer(layer, head_dim=index_dim)
            if view is None:
                raise ValueError(f"Attention layer {layer} has no registered index-key buffer")
            self.views[layer] = view
            if nvfp4_kv:
                data, scales = manager.get_nvfp4_kv_buffers(layer)
                self.nvfp4_planes[layer] = (data[:, 0], data[:, 1], scales[:, 0], scales[:, 1])
            elif bf16_triton_kv:
                from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role

                local = manager.layer_offsets[layer]
                heads = manager.num_kv_heads_per_layer[local]
                dim = manager.head_dim_per_layer[local]
                buf = manager._get_view_by_role_and_layer(
                    layer,
                    (Role.KEY, Role.VALUE),
                    dtype=torch.bfloat16,
                    page_shape=[heads, manager.tokens_per_block, dim],
                )
                self.bf16_planes[layer] = (buf[:, 0], buf[:, 1])
            row = manager.layer_offsets[layer]
            pool, offset = md.host_kv_cache_pool_mapping[row].tolist()
            pools.add(pool)
            self.layer_in_pool[layer] = offset
        if len(pools) != 1:
            raise ValueError(f"Expected one attention K/V pool, found {sorted(pools)}")
        self.pool = pools.pop()
        self.slot_scale = int(manager.index_scales[self.pool])


@dataclass
class _Pass:
    start: int
    end: int
    tile_starts: torch.Tensor
    tile_sizes: torch.Tensor
    splits: int
    width: int
    block_m: int
    attn_starts: torch.Tensor | None = None
    attn_sizes: torch.Tensor | None = None
    attn_splits: int = 1


@dataclass
class _MtpUnionBuffers:
    scratch: torch.Tensor
    union: torch.Tensor
    mask: torch.Tensor
    count: torch.Tensor
    split_po_flat: torch.Tensor
    split_pl_flat: torch.Tensor
    max_m_active: int
    head_dim: int


@dataclass
class _DecodeBuffers:
    indices: torch.Tensor
    pool_rows: torch.Tensor | None
    logits: torch.Tensor
    mtp_union: _MtpUnionBuffers | None = None
    logits_full: torch.Tensor | None = None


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
        nvfp4_kv_store: Any = qsa_paged_kv_store_nvfp4,
        nvfp4_sparse_gqa: Any = qsa_paged_sparse_gqa_nvfp4,
        bf16_union_bq: int = 0,
        bf16_causal_tiles: tuple[torch.Tensor, torch.Tensor, int] | None = None,
        decode_tiles: tuple[torch.Tensor, torch.Tensor] | None = None,
        mtp_splits: int = 1,
        kv_lens: torch.Tensor | None = None,
        varlen_ok: bool = False,
        num_sms: int = 132,
        pick_tiles: tuple[torch.Tensor, torch.Tensor] | None = None,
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
        self.verify_width = verify_width
        self.batch_invariant = batch_invariant
        self.nvfp4_kv_store = nvfp4_kv_store
        self.nvfp4_sparse_gqa = nvfp4_sparse_gqa
        self.bf16_union_bq = bf16_union_bq
        self.bf16_causal_tiles = bf16_causal_tiles if (bf16_union_bq > 0 and not passes) else None
        self.decode_tiles = decode_tiles
        self.mtp_splits = mtp_splits
        self.kv_lens = kv_lens
        self.varlen_ok = varlen_ok
        self.num_sms = num_sms
        self.pick_tiles = pick_tiles
        self.use_bf16_logits = (
            _SM90_FP8_INDEX_KEY
            and _SM90_BF16_INDEX_LOGITS
            and not batch_invariant
            and bool(layout.nvfp4_planes or getattr(layout, "bf16_planes", None))
        )
        self.causal_indices = None
        self._step_indices: torch.Tensor | None = None
        self._step_logits: torch.Tensor | None = None
        self._step_bits: torch.Tensor | None = None
        self._step_scratch: torch.Tensor | None = None
        self._step_union: torch.Tensor | None = None
        self._step_union_count: torch.Tensor | None = None
        self.block_table = (
            offsets[:, 0] // layout.slot_scale
            if (layout.nvfp4_planes or getattr(layout, "bf16_planes", None))
            else None
        )
        if (
            (verify_width > 1 or self.block_table is not None)
            and not passes
            and self.bf16_causal_tiles is None
        ):
            # Every key fits. Each query attends to its own causal prefix.
            cols = torch.arange(topk, dtype=torch.int32, device=positions.device)
            self.causal_indices = torch.where(cols < self.lengths[:, None], cols, -1)
        self.sparse = (
            bool(passes) or self.causal_indices is not None or self.bf16_causal_tiles is not None
        )

    def store(self, layer: int, keys: torch.Tensor) -> None:
        """Store this layer's [tokens, index_dim] keys, including those from dense steps."""
        if _SM90_FP8_INDEX_KEY and not self.batch_invariant:
            index_key_store_fp8_sm90(
                keys,
                self.layout.views[layer],
                self.offsets[:, 0],
                self.layout.slot_scale,
                self.requests,
                self.positions,
            )
            return
        index_key_store(
            keys,
            self.layout.views[layer],
            self.offsets[:, 0],
            self.layout.slot_scale,
            self.requests,
            self.positions,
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
            if self._step_indices is None or self._step_indices.shape[0] < n:
                self._step_indices = torch.empty(n, self.topk, dtype=torch.int32, device=q.device)
            indices = self._step_indices[:n]
            max_pass_rows = max((w.end - w.start for w in self.passes), default=0)
            max_pass_width = max((w.width for w in self.passes), default=0)
            logit_dtype = torch.bfloat16 if self.use_bf16_logits else torch.float32
            col_align = 8 if self.use_bf16_logits else 4
            aligned_w = triton.cdiv(max_pass_width, col_align) * col_align
            if max_pass_rows > 0 and (
                self._step_logits is None
                or self._step_logits.dtype != logit_dtype
                or self._step_logits.shape[0] < max_pass_rows
                or self._step_logits.shape[1] < aligned_w
            ):
                self._step_logits = torch.empty(
                    max_pass_rows, aligned_w, dtype=logit_dtype, device=q.device
                )
        else:
            if not logical:
                out = self.buffers.pool_rows[:, :n]
            indices = self.buffers.indices[:n]
        need_sort = self.batch_invariant or not logical
        use_varlen = (
            self.buffers is not None
            and self.use_bf16_logits
            and self.varlen_ok
            and self.kv_lens is not None
            and len(self.passes) == 1
            and not need_sort
            and self.buffers.logits_full is not None
        )
        for work in self.passes:
            rows = slice(work.start, work.end)
            nr = work.end - work.start
            if self.buffers is None:
                logits = self._step_logits[:nr, : work.width]
            else:
                logits = self.buffers.logits[:nr]
            if _SM90_FP8_INDEX_KEY and not self.batch_invariant:
                dec_r = (
                    self.verify_width
                    if (self.buffers is not None and 1 <= self.verify_width <= 4)
                    else 0
                )
                index_scores_fp8_sm90(
                    q[rows],
                    self.layout.views[layer],
                    self.offsets[:, 0],
                    self.layout.slot_scale,
                    self.requests[rows],
                    self.lengths[rows],
                    work.tile_starts,
                    work.tile_sizes,
                    logits,
                    work.splits,
                    work.block_m,
                    decode_max_rows=dec_r,
                    contig_split=True,
                    force_splits=self.use_bf16_logits,
                )
            else:
                index_scores(
                    q[rows],
                    self.layout.views[layer],
                    self.offsets[:, 0],
                    self.layout.slot_scale,
                    self.requests[rows],
                    self.lengths[rows],
                    work.tile_starts,
                    work.tile_sizes,
                    logits,
                    work.splits,
                    work.block_m,
                )
            if use_varlen:
                index_topk_decode_varlen(
                    self.buffers.logits_full[:nr],
                    self.kv_lens,
                    indices[rows],
                    next_n=self.verify_width,
                    max_seq_len=work.width,
                )
            else:
                index_topk_rows(
                    logits,
                    self.lengths[rows],
                    indices[rows],
                    sort=need_sort,
                    deterministic=not self.use_bf16_logits,
                )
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
    ) -> torch.Tensor:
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
        selected = self.select(layer, index_q)
        return self.nvfp4_sparse_gqa(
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
        ).flatten(1)

    @staticmethod
    def _alloc_attn_fp8(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows, num_q_heads, head_dim = q.shape
        hidden = num_q_heads * head_dim
        m_pad = ((rows + 3) // 4) * 4
        aq = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=q.device)
        sa = torch.empty((hidden // 128, m_pad), dtype=torch.float32, device=q.device)
        return aq, sa

    def _attend_bf16_union_prefill(
        self,
        layer: int,
        q: torch.Tensor,
        index_q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_size: int,
        scale: float,
        *,
        return_fp8: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Select per pass and attend over deduplicated per-tile unions on SM90."""
        n = q.shape[0]
        bq = self.bf16_union_bq
        use_fp8 = return_fp8 and (q.shape[2] % 128 == 0)
        if use_fp8:
            aq, sa = self._alloc_attn_fp8(q)
            out = None
        else:
            aq = sa = None
            out = torch.empty_like(q)
        if self._step_indices is None or self._step_indices.shape[0] < n:
            self._step_indices = torch.empty(n, self.topk, dtype=torch.int32, device=q.device)
        indices = self._step_indices[:n]
        max_pass_rows = max((w.end - w.start for w in self.passes), default=0)
        max_pass_width = max((w.width for w in self.passes), default=0)
        max_pass_tiles = max((w.attn_starts.numel() for w in self.passes), default=0)
        logit_dtype = torch.bfloat16 if self.use_bf16_logits else torch.float32
        col_align = 8 if self.use_bf16_logits else 4
        aligned_w = triton.cdiv(max_pass_width, col_align) * col_align
        if max_pass_rows > 0 and (
            self._step_logits is None
            or self._step_logits.dtype != logit_dtype
            or self._step_logits.shape[0] < max_pass_rows
            or self._step_logits.shape[1] < aligned_w
        ):
            self._step_logits = torch.empty(
                max_pass_rows, aligned_w, dtype=logit_dtype, device=q.device
            )
        allow_hash = can_prefill_union_hash_sm90(bq, self.topk)
        bitmap_passes = [w for w in self.passes if not (allow_hash and w.width > 98304)]
        if bitmap_passes:
            bm_rows = max(w.end - w.start for w in bitmap_passes)
            bm_tiles = max(w.attn_starts.numel() for w in bitmap_passes)
            bm_words = triton.cdiv(max(w.width for w in bitmap_passes), 32)
            if self._step_bits is None or self._step_bits.shape[0] < bm_rows or self._step_bits.shape[1] < bm_words:
                self._step_bits = torch.empty(bm_rows, bm_words, dtype=torch.int32, device=q.device)
            if self._step_scratch is None or self._step_scratch.shape[0] < bm_tiles or self._step_scratch.shape[1] < 2 * bm_words:
                self._step_scratch = torch.empty(bm_tiles, 2 * bm_words, dtype=torch.int32, device=q.device)
        max_words = triton.cdiv(max_pass_width, 32)
        union_cap = min(max_words * 32, bq * self.topk)
        if self._step_union is None or self._step_union.shape[0] < max_pass_tiles or self._step_union.shape[1] < union_cap:
            self._step_union = torch.empty(max_pass_tiles, union_cap, dtype=torch.int32, device=q.device)
        if bitmap_passes:
            if getattr(self, "_step_union_mask", None) is None or self._step_union_mask.shape[0] < max_pass_tiles or self._step_union_mask.shape[1] < union_cap:
                self._step_union_mask = torch.empty(max_pass_tiles, union_cap, dtype=torch.int32, device=q.device)
        if allow_hash and any(w.width > 98304 for w in self.passes):
            if getattr(self, "_step_union_mask_u8", None) is None or self._step_union_mask_u8.shape[0] < max_pass_tiles or self._step_union_mask_u8.shape[1] < union_cap:
                self._step_union_mask_u8 = torch.empty(max_pass_tiles, union_cap, dtype=torch.uint8, device=q.device)
        if self._step_union_count is None or self._step_union_count.shape[0] < max_pass_tiles:
            self._step_union_count = torch.empty(max_pass_tiles, dtype=torch.int32, device=q.device)

        for work in self.passes:
            rows = slice(work.start, work.end)
            nr = work.end - work.start
            nt = work.attn_starts.numel()
            words = triton.cdiv(work.width, 32)
            logits = self._step_logits[:nr, : work.width]
            if _SM90_FP8_INDEX_KEY and not self.batch_invariant:
                index_scores_fp8_sm90(
                    index_q[rows],
                    self.layout.views[layer],
                    self.offsets[:, 0],
                    self.layout.slot_scale,
                    self.requests[rows],
                    self.lengths[rows],
                    work.tile_starts,
                    work.tile_sizes,
                    logits,
                    work.splits,
                    work.block_m,
                    contig_split=True,
                    force_splits=self.use_bf16_logits,
                )
            else:
                index_scores(
                    index_q[rows],
                    self.layout.views[layer],
                    self.offsets[:, 0],
                    self.layout.slot_scale,
                    self.requests[rows],
                    self.lengths[rows],
                    work.tile_starts,
                    work.tile_sizes,
                    logits,
                    work.splits,
                    work.block_m,
                )
            index_topk_rows(
                logits,
                self.lengths[rows],
                indices[rows],
                sort=False,
                deterministic=not self.use_bf16_logits,
            )
            ucap = min(words * 32, bq * self.topk)
            union = self._step_union[:nt, :ucap]
            ucount = self._step_union_count[:nt]
            if allow_hash and work.width > 98304:
                umask = self._step_union_mask_u8[:nt, :ucap]
                prefill_union_hash_sm90(
                    indices[rows],
                    self.lengths[rows],
                    work.attn_starts,
                    work.attn_sizes,
                    union,
                    umask,
                    ucount,
                    bq,
                )
            else:
                bits = self._step_bits[:nr, :words]
                scratch = self._step_scratch[:nt, : 2 * words]
                umask = self._step_union_mask[:nt, :ucap]
                index_union_sm90(
                    indices[rows],
                    self.lengths[rows],
                    work.attn_starts,
                    work.attn_sizes,
                    bits,
                    scratch,
                    union,
                    ucount,
                    union_mask=umask,
                    expand=(work.width <= 8192),
                    row_programs=bq if bq >= 8 else 0,
                )
            union_sparse_attention_bf16_sm90(
                q[rows],
                k_cache,
                v_cache,
                self.block_table,
                self.requests[rows],
                self.lengths[rows],
                work.attn_starts,
                work.attn_sizes,
                union,
                ucount,
                umask,
                None if use_fp8 else out[rows],
                page_size,
                scale,
                bq=bq,
                splits=work.attn_splits,
                causal=False,
                compact_mask=True,
                out_fp8=(aq[rows], sa[:, rows]) if use_fp8 else None,
            )
        return (aq, sa) if use_fp8 else out.flatten(1)

    def _attend_bf16_picked(
        self,
        layer: int,
        q: torch.Tensor,
        index_q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_size: int,
        scale: float,
        pick_rows: torch.Tensor,
        *,
        return_fp8: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Attend only on ``pick_rows`` after KV and index-K have been stored for every row."""
        n_p = pick_rows.shape[0]
        q_p = q.index_select(0, pick_rows)
        req_p = self.requests.index_select(0, pick_rows)
        len_p = self.lengths.index_select(0, pick_rows)
        if not self.passes:
            if self.causal_indices is not None:
                selected_p = self.causal_indices.index_select(0, pick_rows)
            else:
                cols = torch.arange(self.topk, dtype=torch.int32, device=q.device)
                selected_p = torch.where(cols < len_p[:, None], cols, -1)
        else:
            iq_p = index_q.index_select(0, pick_rows)
            width = max(w.width for w in self.passes)
            if self.pick_tiles is not None and n_p <= self.pick_tiles[0].numel():
                tile_starts = self.pick_tiles[0][:n_p]
                tile_sizes = self.pick_tiles[1][:n_p]
            else:
                tile_starts = torch.arange(n_p, dtype=torch.int32, device=q.device)
                tile_sizes = torch.ones(n_p, dtype=torch.int32, device=q.device)
            dec_cta = 4 * self.num_sms if self.use_bf16_logits else 32 * self.num_sms
            splits = max(
                1,
                min(
                    264 if self.use_bf16_logits else triton.cdiv(width, _SCORE_COLS),
                    triton.cdiv(dec_cta, max(1, n_p)),
                    triton.cdiv(width, _SCORE_COLS),
                ),
            )
            use_buf = (
                self.buffers is not None
                and n_p <= self.buffers.logits.shape[0]
                and self.buffers.logits.shape[1] >= width
            )
            if use_buf:
                logits_p = self.buffers.logits[:n_p, :width]
                selected_p = self.buffers.indices[:n_p]
            else:
                logit_dtype = torch.bfloat16 if self.use_bf16_logits else torch.float32
                col_align = 8 if self.use_bf16_logits else 4
                aligned_w = triton.cdiv(width, col_align) * col_align
                logits_full_p = torch.empty((n_p, aligned_w), dtype=logit_dtype, device=q.device)
                logits_p = logits_full_p[:, :width]
                selected_p = torch.empty((n_p, self.topk), dtype=torch.int32, device=q.device)
            if _SM90_FP8_INDEX_KEY:
                index_scores_fp8_sm90(
                    iq_p,
                    self.layout.views[layer],
                    self.offsets[:, 0],
                    self.layout.slot_scale,
                    req_p,
                    len_p,
                    tile_starts,
                    tile_sizes,
                    logits_p,
                    splits,
                    _DECODE_ROWS,
                    decode_max_rows=1,
                    contig_split=True,
                    force_splits=self.use_bf16_logits,
                )
            else:
                index_scores(
                    iq_p,
                    self.layout.views[layer],
                    self.offsets[:, 0],
                    self.layout.slot_scale,
                    req_p,
                    len_p,
                    tile_starts,
                    tile_sizes,
                    logits_p,
                    splits,
                    _DECODE_ROWS,
                )
            if (
                use_buf
                and self.use_bf16_logits
                and self.varlen_ok
                and self.buffers.logits_full is not None
                and 1 <= n_p <= _VARLEN_MAX_REQS
            ):
                index_topk_decode_varlen(
                    self.buffers.logits_full[:n_p],
                    len_p,
                    selected_p,
                    next_n=1,
                    max_seq_len=width,
                )
            else:
                index_topk_rows(
                    logits_p,
                    len_p,
                    selected_p,
                    sort=False,
                    deterministic=not self.use_bf16_logits,
                )
        head_dim = q_p.shape[2]
        if q_p.is_cuda and head_dim in (128, 256):
            res = qsa_sparse_gqa_bf16_sm90(
                q_p,
                k_cache,
                v_cache,
                self.block_table,
                selected_p,
                req_p,
                page_size,
                scale,
                return_fp8=return_fp8,
            )
            return res if return_fp8 else res.flatten(1)
        return qsa_paged_sparse_gqa_bf16(
            q_p,
            k_cache,
            v_cache,
            self.block_table,
            selected_p,
            req_p,
            page_size,
            scale,
            batch_invariant=False,
        ).flatten(1)

    def attend_bf16(
        self,
        layer: int,
        qkv: torch.Tensor,
        index_q: torch.Tensor,
        *,
        return_fp8: bool = False,
        pick_rows: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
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
        scale = head_dim**-0.5
        want_fp8 = return_fp8 and not self.batch_invariant and (head_dim % 128 == 0)
        if pick_rows is not None and not self.batch_invariant:
            return self._attend_bf16_picked(
                layer, q, index_q, k_cache, v_cache, page_size, scale, pick_rows, return_fp8=want_fp8
            )
        if self.bf16_causal_tiles is not None and not self.batch_invariant:
            c_starts, c_sizes, c_splits = self.bf16_causal_tiles
            fp8_pair = self._alloc_attn_fp8(q) if want_fp8 else None
            out = None if want_fp8 else torch.empty_like(q)
            res = union_sparse_attention_bf16_sm90(
                q,
                k_cache,
                v_cache,
                self.block_table,
                self.requests,
                self.lengths,
                c_starts,
                c_sizes,
                None,
                None,
                None,
                out,
                page_size,
                scale,
                bq=self.bf16_union_bq,
                splits=c_splits,
                causal=True,
                out_fp8=fp8_pair,
            )
            return res if want_fp8 else res.flatten(1)
        if (
            self.bf16_union_bq > 0
            and self.num_ctx_tokens > 0
            and self.passes
            and not self.batch_invariant
            and (q.shape[1] // kv_heads) < 32
            and all(p.attn_starts is not None for p in self.passes)
        ):
            return self._attend_bf16_union_prefill(
                layer, q, index_q, k_cache, v_cache, page_size, scale, return_fp8=want_fp8
            )
        if (
            self.num_ctx_tokens == 0
            and self.passes
            and not self.batch_invariant
            and 2 <= self.verify_width <= 4
            and self.buffers is not None
            and self.buffers.mtp_union is not None
            and self.decode_tiles is not None
        ):
            w = self.verify_width
            n_reqs = q.shape[0] // w
            if w >= 4 and n_reqs > 0 and n_reqs * w == q.shape[0] and n_reqs * kv_heads >= 256:
                selected = self.select(layer, index_q)
                mtp = self.buffers.mtp_union
                row0, rsz = self.decode_tiles
                mtp_union_hash_sm90(
                    selected,
                    mtp.scratch[:n_reqs],
                    mtp.union[:n_reqs],
                    mtp.mask[:n_reqs],
                    mtp.count[:n_reqs],
                    w,
                )
                fp8_pair = self._alloc_attn_fp8(q) if want_fp8 else None
                out = None if want_fp8 else torch.empty_like(q)
                po = pl = None
                splits = self.mtp_splits
                if splits > 1:
                    m_active = w * (q.shape[1] // kv_heads)
                    total_po = n_reqs * kv_heads * splits * m_active * head_dim
                    total_pl = n_reqs * kv_heads * splits * m_active
                    if total_po <= mtp.split_po_flat.numel() and total_pl <= mtp.split_pl_flat.numel():
                        po = mtp.split_po_flat[:total_po].view(
                            n_reqs, kv_heads, splits, m_active, head_dim
                        )
                        pl = mtp.split_pl_flat[:total_pl].view(n_reqs, kv_heads, splits, m_active)
                    else:
                        splits = 1
                res = union_sparse_attention_bf16_sm90(
                    q,
                    k_cache,
                    v_cache,
                    self.block_table,
                    self.requests,
                    self.lengths,
                    row0[:n_reqs],
                    rsz[:n_reqs],
                    mtp.union[:n_reqs],
                    mtp.count[:n_reqs],
                    mtp.mask[:n_reqs],
                    out,
                    page_size,
                    scale,
                    bq=w,
                    splits=splits,
                    causal=False,
                    compact_mask=True,
                    partial_out=po,
                    partial_lse=pl,
                    out_fp8=fp8_pair,
                )
                return res if want_fp8 else res.flatten(1)
        selected = self.select(layer, index_q)
        if not self.batch_invariant and q.is_cuda and head_dim in (128, 256):
            res = qsa_sparse_gqa_bf16_sm90(
                q,
                k_cache,
                v_cache,
                self.block_table,
                selected,
                self.requests,
                page_size,
                scale,
                return_fp8=want_fp8,
            )
            return res if want_fp8 else res.flatten(1)
        return qsa_paged_sparse_gqa_bf16(
            q,
            k_cache,
            v_cache,
            self.block_table,
            selected,
            self.requests,
            page_size,
            scale,
            batch_invariant=self.batch_invariant,
        ).flatten(1)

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
        bf16_triton_kv: bool = False,
        nvfp4_kv_store: Any = qsa_paged_kv_store_nvfp4,
        nvfp4_sparse_gqa: Any = qsa_paged_sparse_gqa_nvfp4,
        q_group_size: int = 0,
        num_kv_heads: int = 1,
        head_dim: int = 128,
    ) -> None:
        if topk <= 0 or topk % 4:
            raise ValueError("Token-sparse attention requires a positive top-k divisible by four")
        self.topk = topk
        self.layers = layers
        self.index_dim = index_dim
        self.num_sms = num_sms
        self.batch_invariant = batch_invariant
        self.nvfp4_kv = nvfp4_kv
        self.bf16_triton_kv = bf16_triton_kv and not nvfp4_kv
        self.nvfp4_kv_store = nvfp4_kv_store
        self.nvfp4_sparse_gqa = nvfp4_sparse_gqa
        self.q_group_size = q_group_size
        self.num_kv_heads = max(1, num_kv_heads)
        self.head_dim = head_dim
        self.union_bq = (
            sm90_union_bq(q_group_size, head_dim)
            if (self.bf16_triton_kv and not self.batch_invariant and q_group_size > 0)
            else 0
        )
        self._layouts: weakref.WeakKeyDictionary[object, _Layout] = weakref.WeakKeyDictionary()
        self._rows: torch.Tensor | None = None
        self._decode_tiles: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._width = 0
        self._buffers: _DecodeBuffers | None = None
        self._varlen_warmed: tuple[set[int], int, int] | None = None

    @property
    def _use_bf16_logits(self) -> bool:
        return (
            _SM90_FP8_INDEX_KEY
            and _SM90_BF16_INDEX_LOGITS
            and not self.batch_invariant
            and (self.nvfp4_kv or self.bf16_triton_kv)
        )

    def bind(self, md: Any, device: torch.device) -> None:
        """Allocate decode buffers during profiling so KV-cache sizing accounts for the memory."""
        max_width = 1 + (md.max_total_draft_tokens or 0)
        rows = md.max_num_sequences * max_width
        width = md.kv_cache_manager.mixed_precision_max_seq_len
        self._rows = torch.arange(rows, dtype=torch.int32, device=device)
        self._decode_tiles = {
            w: (
                torch.arange(0, (rows // w) * w, w, dtype=torch.int32, device=device),
                torch.full((rows // w,), w, dtype=torch.int32, device=device),
            )
            for w in range(1, max_width + 1)
        }
        _zero_row_starts(rows, device)
        self._width = width
        self._varlen_warmed = None
        if width <= self.topk:
            self._buffers = None
            return
        use_bf16 = self._use_bf16_logits
        elem_bytes = 2 if use_bf16 else 4
        col_align = 8 if use_bf16 else 4
        aligned_w = triton.cdiv(width, col_align) * col_align
        score_rows = max(1, min(rows, _DECODE_SCORE_BYTES // (elem_bytes * aligned_w)))
        from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
            warmup_prefill,
            warmup_varlen,
        )

        # Compile top-k engines before any decode step can enter CUDA graph capture.
        if use_bf16:
            warmup_prefill(self.topk, width, deterministic=False, dtype=torch.bfloat16)
            max_v_reqs = min(_VARLEN_MAX_REQS, md.max_num_sequences)
            warm_ws = {1, max_width}
            for w in sorted(warm_ws):
                row_list = [r * w for r in range(1, max_v_reqs + 1) if r * w <= score_rows]
                if row_list:
                    warmup_varlen(
                        self.topk,
                        width,
                        compress_ratio=1,
                        next_n=w,
                        num_rows_list=row_list,
                        row_stride=aligned_w,
                        deterministic=False,
                        dtype=torch.bfloat16,
                    )
            self._varlen_warmed = (warm_ws, max_v_reqs, aligned_w)
        else:
            warmup_prefill(self.topk, width, deterministic=True)
        mtp_union = None
        if (
            self.bf16_triton_kv
            and not self.batch_invariant
            and _SM90_BF16_UNION_MTP_DECODE
            and 2 <= max_width <= 4
            and self.q_group_size > 0
        ):
            max_seqs = md.max_num_sequences
            cap = triton.next_power_of_2(max_width * self.topk)
            dims = getattr(md.kv_cache_manager, "head_dim_per_layer", None)
            head_dim = int(dims[0]) if dims else 256
            max_m_active = max_width * self.q_group_size
            split_slots = 4 * self.num_sms
            mtp_union = _MtpUnionBuffers(
                scratch=torch.empty((max_seqs, cap), dtype=torch.int32, device=device),
                union=torch.empty((max_seqs, max_width * self.topk), dtype=torch.int32, device=device),
                mask=torch.empty((max_seqs, max_width * self.topk), dtype=torch.uint8, device=device),
                count=torch.empty((max_seqs,), dtype=torch.int32, device=device),
                split_po_flat=torch.empty(
                    (split_slots * max_m_active * head_dim,), dtype=torch.float32, device=device
                ),
                split_pl_flat=torch.empty(
                    (split_slots * max_m_active,), dtype=torch.float32, device=device
                ),
                max_m_active=max_m_active,
                head_dim=head_dim,
            )
        logit_dtype = torch.bfloat16 if use_bf16 else torch.float32
        logits_full = torch.empty(score_rows, aligned_w, dtype=logit_dtype, device=device)
        self._buffers = _DecodeBuffers(
            torch.empty(rows, self.topk, dtype=torch.int32, device=device),
            None
            if (self.nvfp4_kv or self.bf16_triton_kv)
            else torch.empty(1, rows, 2, self.topk, dtype=torch.int32, device=device),
            logits_full[:, :width],
            mtp_union=mtp_union,
            logits_full=logits_full,
        )

    def _cache_layout(self, md: Any) -> _Layout:
        manager = md.kv_cache_manager
        layout = self._layouts.get(manager)
        if layout is None:
            layout = _Layout(
                manager, md, self.layers, self.index_dim, self.nvfp4_kv, self.bf16_triton_kv
            )
            self._layouts[manager] = layout
        return layout

    def _prefill_causal_tiles(
        self, seq_lens: list[int], bq: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        """Partition causal prefill/mixed rows into BQ-row tiles without crossing requests."""
        pairs = []
        offset = 0
        for length in seq_lens:
            for row in range(0, length, bq):
                pairs.append((offset + row, min(bq, length - row)))
            offset += length
        if not pairs:
            return None
        grid = maybe_pin_memory(
            torch.tensor([[r for r, _ in pairs], [s for _, s in pairs]], dtype=torch.int32)
        ).to(device, non_blocking=True)
        splits = _union_splits(len(pairs) * self.num_kv_heads, self.num_sms, max_splits=8)
        return (grid[0], grid[1], splits)

    def _prefill_passes(self, seq_lens: list[int], width: int, device: torch.device) -> list[_Pass]:
        """Partition contiguous rows of each request without exceeding the score-buffer budget."""
        # Use the decode block_m under batch_invariant so mixed steps and pure decode steps
        # compile and run the exact same index_scores MMA tile shape.
        use_bf16 = self._use_bf16_logits
        tile_rows = (
            _DECODE_ROWS
            if self.batch_invariant
            else (
                64
                if (use_bf16 and width >= 65536)
                else (128 if _SM90_FP8_INDEX_KEY else _PREFILL_ROWS)
            )
        )
        tiles = []
        offset = 0
        for length in seq_lens:
            for row in range(0, length, tile_rows):
                tiles.append((offset + row, min(tile_rows, length - row)))
            offset += length
        elem_bytes = 2 if use_bf16 else 4
        budget = max(tile_rows, _PREFILL_SCORE_BYTES // (elem_bytes * width))
        use_union = self.union_bq > 0 and _SM90_BF16_UNION_PREFILL
        bq = self.union_bq
        passes = []
        first = 0
        while first < len(tiles):
            start = tiles[first][0]
            end = first + 1
            while end < len(tiles) and tiles[end][0] + tiles[end][1] - start <= budget:
                end += 1
            group = tiles[first:end]
            grid = maybe_pin_memory(
                torch.tensor(
                    [[row - start for row, _ in group], [size for _, size in group]],
                    dtype=torch.int32,
                )
            ).to(device, non_blocking=True)
            if use_bf16 and width >= 65536:
                max_sp = 64 if width < 500000 else 108
                splits = max(
                    1,
                    min(
                        max(32, triton.cdiv(26 * self.num_sms, len(group))),
                        max_sp,
                        triton.cdiv(width, 128),
                    ),
                )
            else:
                target_mult = 8 if use_bf16 else (26 if width >= 65536 else 2)
                splits = max(
                    1, min(triton.cdiv(target_mult * self.num_sms, len(group)), triton.cdiv(width, _SCORE_COLS))
                )
            attn_starts = attn_sizes = None
            attn_splits = 1
            if use_union:
                attn_pairs = []
                for row, size in group:
                    rel = row - start
                    for off in range(0, size, bq):
                        attn_pairs.append((rel + off, min(bq, size - off)))
                agrid = maybe_pin_memory(
                    torch.tensor(
                        [[r for r, _ in attn_pairs], [s for _, s in attn_pairs]],
                        dtype=torch.int32,
                    )
                ).to(device, non_blocking=True)
                attn_starts, attn_sizes = agrid[0], agrid[1]
                attn_splits = _union_splits(
                    len(attn_pairs) * self.num_kv_heads, self.num_sms, max_splits=8
                )
            last_start, last_size = group[-1]
            passes.append(
                _Pass(
                    start,
                    last_start + last_size,
                    grid[0],
                    grid[1],
                    splits,
                    width,
                    tile_rows,
                    attn_starts=attn_starts,
                    attn_sizes=attn_sizes,
                    attn_splits=attn_splits,
                )
            )
            first = end
        return passes

    def prefill_plan(self, md: Any, n_rows: int) -> IndexPlan:
        """Build an eager plan including cached prefixes, chunks and mixed generation rows."""
        layout = self._cache_layout(md)
        seq = md.seq_lens_cuda[: md.num_seqs]
        kv = md.kv_lens_cuda_runtime[: md.num_seqs]
        requests = torch.repeat_interleave(
            torch.arange(md.num_seqs, dtype=torch.int32, device=seq.device), seq, output_size=n_rows
        )
        starts = torch.cumsum(seq, 0, dtype=torch.int32) - seq
        rows = torch.arange(n_rows, dtype=torch.int32, device=seq.device)
        positions = (kv - seq)[requests] + rows - starts[requests]
        width = int(md.kv_lens_runtime[: md.num_seqs].max()) if n_rows else 0
        seq_list = md.seq_lens[: md.num_seqs].tolist()
        passes = []
        causal_tiles = None
        # A pure decode graph uses token-sparse attention whenever its maximum
        # sequence length can exceed top-k. In deterministic mode the same row
        # must use that arithmetic when it shares a step with a short prefill.
        if width > self.topk or (self.batch_invariant and self._buffers is not None):
            width = max(width, self.topk)
            passes = self._prefill_passes(seq_list, width, seq.device)
        elif self.union_bq > 0 and _SM90_BF16_UNION_PREFILL and n_rows > 0:
            causal_tiles = self._prefill_causal_tiles(seq_list, self.union_bq, seq.device)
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
            nvfp4_kv_store=self.nvfp4_kv_store,
            nvfp4_sparse_gqa=self.nvfp4_sparse_gqa,
            bf16_union_bq=self.union_bq,
            bf16_causal_tiles=causal_tiles,
            num_sms=self.num_sms,
            pick_tiles=self._decode_tiles.get(1),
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
        passes = []
        decode_tiles = self._decode_tiles.get(width_per_request)
        grouped_scores = (
            width_per_request > 1
            and not self.batch_invariant
            and decode_tiles is not None
            and (n_rows % width_per_request == 0)
        )
        use_bf16 = self._use_bf16_logits
        varlen_ok = False
        kv_lens_slice = md.kv_lens_cuda_runtime[: md.num_seqs]
        if buffers is not None:
            group_size, width = buffers.logits.shape
            dec_cta = (32 if width >= 131072 else 4) * self.num_sms if use_bf16 else 32 * self.num_sms
            if grouped_scores:
                group_size = max(width_per_request, (group_size // width_per_request) * width_per_request)
                d_starts, d_sizes = decode_tiles
                for start in range(0, n_rows, group_size):
                    end = min(n_rows, start + group_size)
                    num_reqs = (end - start) // width_per_request
                    splits = max(
                        1,
                        min(
                            triton.cdiv(dec_cta, max(1, num_reqs)),
                            triton.cdiv(width, _SCORE_COLS),
                        ),
                    )
                    passes.append(
                        _Pass(
                            start,
                            end,
                            d_starts[:num_reqs],
                            d_sizes[:num_reqs],
                            splits,
                            width,
                            _DECODE_ROWS,
                        )
                    )
            else:
                sizes = torch.ones(
                    min(n_rows, group_size), dtype=torch.int32, device=requests.device
                )
                for start in range(0, n_rows, group_size):
                    end = min(n_rows, start + group_size)
                    size = end - start
                    splits = max(
                        1, min(triton.cdiv(dec_cta, size), triton.cdiv(width, _SCORE_COLS))
                    )
                    passes.append(
                        _Pass(
                            start,
                            end,
                            rows[:size],
                            sizes[:size],
                            splits,
                            width,
                            _DECODE_ROWS,
                        )
                    )
            if (
                use_bf16
                and self._varlen_warmed is not None
                and len(passes) == 1
                and n_rows > 0
                and n_rows == md.num_seqs * width_per_request
            ):
                warm_ws, max_v_reqs, warm_stride = self._varlen_warmed
                if (
                    width_per_request in warm_ws
                    and 1 <= md.num_seqs <= max_v_reqs
                    and buffers.logits_full is not None
                    and buffers.logits_full.stride(0) == warm_stride
                ):
                    varlen_ok = True
        mtp_splits = (
            _union_splits(md.num_seqs * self.num_kv_heads, self.num_sms, max_splits=8)
            if (width_per_request >= 2 and buffers is not None and buffers.mtp_union is not None)
            else 1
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
            nvfp4_kv_store=self.nvfp4_kv_store,
            nvfp4_sparse_gqa=self.nvfp4_sparse_gqa,
            bf16_union_bq=self.union_bq,
            decode_tiles=decode_tiles,
            mtp_splits=mtp_splits,
            kv_lens=kv_lens_slice,
            varlen_ok=varlen_ok,
            num_sms=self.num_sms,
            pick_tiles=self._decode_tiles.get(1),
        )
