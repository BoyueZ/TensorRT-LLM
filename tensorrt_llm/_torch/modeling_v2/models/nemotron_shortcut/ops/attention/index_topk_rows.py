# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic causal top-k selection from caller-owned FP32 index scores."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


_ZERO_STARTS: dict[torch.device, torch.Tensor] = {}
_ZERO_STARTS_FIXED = 32768
_SM90_TIER0_SLAB: dict[int, int] = {}
_SM90_LONG_PREFILL_MIN_WIDTH = 524288


def _sm90_tier0_slab(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    slab = _SM90_TIER0_SLAB.get(idx)
    if slab is None:
        props = torch.cuda.get_device_properties(idx)
        slab = int(props.multi_processor_count) if (props.major, props.minor) == (9, 0) else 0
        _SM90_TIER0_SLAB[idx] = slab
    return slab


def _zero_row_starts(n: int, device: torch.device) -> torch.Tensor:
    buf = _ZERO_STARTS.get(device)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(n, dtype=torch.int32, device=device)
        buf = torch.zeros(max(n, _ZERO_STARTS_FIXED), dtype=torch.int32, device=device)
        _ZERO_STARTS[device] = buf
    if n <= buf.numel():
        return buf[:n]
    return torch.zeros(n, dtype=torch.int32, device=device)


class IndexTopkRows(OpWrapper):
    """Keep the best causal positions, sorted by position; cutoff ties prefer earlier keys."""

    ARCHS = frozenset({Arch.SM_90, Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="long and short rows sharing a padded score buffer",
            spec=dict(width=520, topk=512, lengths=(519, 7)),
        ),
        Cell(
            why="checkpoint top-k with cutoff ties and a nonaligned history width",
            spec=dict(width=2813, topk=2048, lengths=(2813, 5)),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
        *,
        sort: bool = True,
        deterministic: bool = True,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_prefill

        is_16bit = logits.dtype in (torch.bfloat16, torch.float16)
        det = False if is_16bit else deterministic
        sorting = "ascending" if (sort and det) else None
        n_rows = int(lengths.numel())
        starts = _zero_row_starts(n_rows, lengths.device)
        slab = (
            _sm90_tier0_slab(logits.device)
            if (is_16bit and not det and logits.shape[1] >= _SM90_LONG_PREFILL_MIN_WIDTH)
            else 0
        )
        if slab > 0 and n_rows > slab:
            for r0 in range(0, n_rows, slab):
                r1 = min(r0 + slab, n_rows)
                selfsampling_topk_run_prefill(
                    logits[r0:r1],
                    starts[r0:r1],
                    lengths[r0:r1],
                    indices[r0:r1],
                    deterministic=False,
                    sorting=None,
                )
        else:
            selfsampling_topk_run_prefill(
                logits,
                starts,
                lengths,
                indices,
                deterministic=det,
                sorting=sorting,
            )
        return indices

    def reference(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        result = torch.full_like(indices, -1)
        topk = indices.shape[1]
        for row, length in enumerate(lengths.tolist()):
            positions = torch.arange(length, device=logits.device)
            selected = (
                positions
                if length <= topk
                else logits[row, :length].argsort(descending=True, stable=True)[:topk].sort().values
            )
            result[row, : selected.numel()] = selected.int()
        return result

    def is_valid(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        assert logits.dtype in (torch.float32, torch.bfloat16, torch.float16) and logits.stride(1) == 1
        align = 4 if logits.dtype == torch.float32 else 8
        assert logits.stride(0) % align == 0, "Top-k scores require 16-byte-aligned rows"
        assert lengths.dtype == torch.int32 and lengths.is_contiguous()
        assert indices.dtype == torch.int32 and indices.is_contiguous()
        assert indices.shape[0] == logits.shape[0] == lengths.numel()
        assert indices.shape[1] % 4 == 0 and indices.shape[1] <= logits.shape[1]


def index_topk_decode_varlen(
    logits: torch.Tensor,
    kv_lens: torch.Tensor,
    indices: torch.Tensor,
    *,
    next_n: int = 1,
    max_seq_len: int | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Hint-free self-sampling Top-K decode using per-request kv_lens (FP32 or 16-bit)."""
    from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_varlen

    is_16bit = logits.dtype in (torch.bfloat16, torch.float16)
    selfsampling_topk_run_varlen(
        logits,
        kv_lens,
        indices,
        next_n=next_n,
        compress_ratio=1,
        max_seq_len=max_seq_len,
        deterministic=False if is_16bit else deterministic,
    )
    return indices


index_topk_rows = IndexTopkRows()
