# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nemotron Shortcut GDP state and sparse-attention index pages for the hybrid executor."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import torch

from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2LayerCache, Mamba2State
from tensorrt_llm._torch.pyexecutor.config_utils import (
    build_mamba_kv_cache_params,
    get_nemotron_shortcut_layer_masks,
    mamba_effective_tp_size,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaLayerCache,
    MambaStateLayout,
    _get_local_mamba_cache_layout,
    _promote_intermediate_states,
    _stack_state_views,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, get_size_in_bytes
from tensorrt_llm.bindings import DataType
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole, PageIndexMode

_USE_SM90_GDP_REPLAY = os.environ.get("TLLM_SHORTCUT_SM90_GDP_REPLAY", "1") != "0"
_USE_SM90_FP8_INDEX_KEY = os.environ.get("TLLM_SHORTCUT_SM90_FP8_INDEX_KEY", "1") != "0"
_USE_SM90_COMPACT_FP8_INDEX_KEY = (
    os.environ.get("TLLM_SHORTCUT_SM90_COMPACT_FP8_INDEX_KEY", "1") != "0"
)


def _use_compact_fp8_index_key(index_dim: int, model_config: Any = None) -> bool:
    if (
        not _USE_SM90_FP8_INDEX_KEY
        or not _USE_SM90_COMPACT_FP8_INDEX_KEY
        or index_dim < 16
        or (index_dim % 4) != 0
    ):
        return False
    if os.environ.get("FORCE_DETERMINISTIC", "0") == "1":
        return False
    if model_config is not None and bool(getattr(model_config, "batch_invariant", False)):
        return False
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability()[0] == 9
    except Exception:
        return False


def _index_key_bytes_per_token(index_dim: int, compact_fp8: bool) -> int:
    if index_dim <= 0:
        return 0
    return (index_dim + 4) if compact_fp8 else (index_dim * torch.bfloat16.itemsize)


@dataclass(frozen=True, kw_only=True)
class GdpReplayLayerCache(Mamba2LayerCache):
    """Per-layer GDP cache view exposing compact speculative replay buffers."""

    replay_k: torch.Tensor | None = None
    replay_v: torch.Tensor | None = None
    replay_g: torch.Tensor | None = None
    replay_beta: torch.Tensor | None = None


class GdpReplayState(Mamba2State):
    """Zero-intermediate-SSM speculative state using compact per-step GDP replay."""

    uses_replay = False

    def __init__(self, *, num_householder: int) -> None:
        super().__init__(stochastic_rounding=False)
        self._num_householder = int(num_householder)
        self.replay_k: torch.Tensor | None = None
        self.replay_v: torch.Tensor | None = None
        self.replay_g: torch.Tensor | None = None
        self.replay_beta: torch.Tensor | None = None

    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_cute_sm90 import (
            is_cute_gdp_replay_ready,
        )

        self._ssm_states = tuple(ssm_states)
        self._conv_states = tuple(conv_states)
        self._stacked_ssm = _stack_state_views(ssm_states)
        self._stacked_conv = _stack_state_views(conv_states)
        if not context.mamba_pp_layers:
            return

        device = ssm_states[0].device
        if context.spec_config is None:
            return

        tokens_per_step = int(context.spec_config.tokens_per_gen_step)
        ssm_shape = tuple(context.ssm_state_shape)
        can_replay = (
            _USE_SM90_GDP_REPLAY
            and is_cute_gdp_replay_ready()
            and context.ssm_state_dtype in (torch.float32, torch.float16)
            and len(ssm_shape) == 3
            and ssm_shape[2] == 128
            and (ssm_shape[1] % 8 == 0)
            and 2 <= tokens_per_step <= 8
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] == 9
        )
        if not can_replay:
            super().bind(context, ssm_states, conv_states)
            return

        num_layers = len(context.mamba_pp_layers)
        max_bs = int(context.max_batch_size)
        heads, dv, dk = ssm_shape
        m = self._num_householder
        self.intermediate_ssm = None
        self.replay_k = torch.empty(
            (num_layers, max_bs, tokens_per_step, m, heads, dk),
            dtype=torch.bfloat16,
            device=device,
        )
        self.replay_v = torch.empty(
            (num_layers, max_bs, tokens_per_step, m, heads, dv),
            dtype=torch.bfloat16,
            device=device,
        )
        self.replay_g = torch.empty(
            (num_layers, max_bs, tokens_per_step, heads),
            dtype=torch.float32,
            device=device,
        )
        self.replay_beta = torch.empty(
            (num_layers, max_bs, tokens_per_step, m, heads),
            dtype=torch.float32,
            device=device,
        )
        self.intermediate_conv = torch.zeros(
            [num_layers, max_bs, tokens_per_step] + list(context.conv_state_shape),
            dtype=context.conv_state_dtype,
            device=device,
        )
        self.intermediate_indices = torch.arange(max_bs, dtype=torch.int32, device=device)

    def _layer_cache_fields(self, layer_offset: int) -> dict[str, torch.Tensor | None]:
        fields = super()._layer_cache_fields(layer_offset)
        if self.replay_k is not None:
            fields["replay_k"] = self.replay_k[layer_offset]
            fields["replay_v"] = self.replay_v[layer_offset]
            fields["replay_g"] = self.replay_g[layer_offset]
            fields["replay_beta"] = self.replay_beta[layer_offset]
        return fields

    def make_layer_cache(
        self, layer_offset: int, conv: torch.Tensor, temporal: torch.Tensor
    ) -> MambaLayerCache:
        return GdpReplayLayerCache(
            conv=conv, temporal=temporal, **self._layer_cache_fields(layer_offset)
        )

    def update(self, batch: MambaAcceptanceBatch) -> None:
        if self.intermediate_indices is None:
            return
        if self.replay_k is not None:
            from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_cute_sm90 import (
                gdp_replay_promote_cute_sm90,
            )

            assert (
                self.replay_v is not None
                and self.replay_g is not None
                and self.replay_beta is not None
            )
            if self._stacked_ssm is not None:
                gdp_replay_promote_cute_sm90(
                    self._stacked_ssm,
                    self.replay_k,
                    self.replay_v,
                    self.replay_g,
                    self.replay_beta,
                    batch.source_state_indices,
                    batch.accepted_positions,
                    batch.destination_state_indices,
                    batch.is_dummy_request,
                )
            else:
                for layer_offset, dst in enumerate(self._ssm_states):
                    gdp_replay_promote_cute_sm90(
                        dst.unsqueeze(0),
                        self.replay_k[layer_offset : layer_offset + 1],
                        self.replay_v[layer_offset : layer_offset + 1],
                        self.replay_g[layer_offset : layer_offset + 1],
                        self.replay_beta[layer_offset : layer_offset + 1],
                        batch.source_state_indices,
                        batch.accepted_positions,
                        batch.destination_state_indices,
                        batch.is_dummy_request,
                    )
        else:
            _promote_intermediate_states(
                self._ssm_states, self.intermediate_ssm, batch, self._stacked_ssm
            )
        _promote_intermediate_states(
            self._conv_states, self.intermediate_conv, batch, self._stacked_conv
        )

    def shutdown(self) -> None:
        super().shutdown()
        self.replay_k = None
        self.replay_v = None
        self.replay_g = None
        self.replay_beta = None


def get_nemotron_shortcut_cache_params(
    config: Any, *, spec_config: Any = None, quant_config: Any = None
) -> Any:
    """Express the packed Householder histories and one [head, V, K] state per GDP block."""
    config = getattr(config, "text_config", None) or config
    attention, recurrent = get_nemotron_shortcut_layer_masks(config)
    value_width = config.gdp_num_heads * config.gdp_head_dim
    # The hybrid manager sizes its conv plane as value_width + 2 * n_groups * key_head_dim.
    groups, remainder = divmod(config.gdp_conv_dim - value_width, 2 * config.gdp_key_head_dim)
    if groups < 0 or remainder:
        raise ValueError("GDP convolution width cannot be represented by the hybrid cache manager")
    return build_mamba_kv_cache_params(
        config,
        state_size=config.gdp_key_head_dim,
        conv_kernel=config.gdp_conv_kernel,
        num_heads=config.gdp_num_heads,
        n_groups=groups,
        head_dim=config.gdp_head_dim,
        mamba_mask=recurrent,
        target_full_attn_mask=attention,
        spec_config=spec_config,
        quant_config=quant_config,
    )


class NemotronShortcutCacheManager(MambaHybridCacheManagerV2):
    """Paged attention K/V, BF16 index keys, and independent GDP state slots."""

    _supports_mixed_precision_kv = False

    def __init__(
        self,
        *,
        model_config: Any,
        dtype: DataType,
        model: torch.nn.Module | None = None,
        sparse_attention_config: Any = None,
        **kwargs: Any,
    ) -> None:
        config = model_config.pretrained_config
        config = getattr(config, "text_config", None) or config
        if dtype not in (DataType.BF16, DataType.NVFP4):
            raise ValueError("Nemotron Shortcut supports BF16 and NVFP4 attention KV caches")
        self.index_key_dim = config.index_head_dim if config.index_topk is not None else 0
        self.compact_fp8_index_key = _use_compact_fp8_index_key(self.index_key_dim, model_config)
        self._index_key_bytes = _index_key_bytes_per_token(
            self.index_key_dim, self.compact_fp8_index_key
        )
        self._gdp_num_householder = int(getattr(config, "gdp_num_householder", 1))
        super().__init__(
            pretrained_config=config,
            dtype=dtype,
            conv_section_widths=config.gdp_conv_section_widths,
            **kwargs,
        )

    def _initialize_spec_state(self) -> Mamba2State | None:
        if self.spec_config is None:
            return None
        if _USE_SM90_GDP_REPLAY:
            return GdpReplayState(num_householder=self._gdp_num_householder)
        return Mamba2State()

    @classmethod
    def _estimate_attention_cache_cost(
        cls, model_config: Any, mapping: Any, **kwargs: Any
    ) -> tuple[int, int, int]:
        config = model_config.pretrained_config
        config = getattr(config, "text_config", None) or config
        _, _, layer_count = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=kwargs.get("spec_config"),
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        # One complete KV head is replicated when TP exceeds the number of KV heads.
        tp = mamba_effective_tp_size(mapping)
        kv_heads = max(1, config.num_key_value_heads // tp)
        index_dim = config.index_head_dim if config.index_topk is not None else 0
        kv_elements = 2 * kv_heads * config.head_dim
        if model_config.quant_config and model_config.quant_config.quant_mode.has_fp4_kv_cache():
            kv_bytes = get_size_in_bytes(kv_elements, DataType.NVFP4)
            kv_bytes += cls.calculate_scaling_factor_size_bytes(kv_elements, 16, DataType.FP8)
        else:
            kv_bytes = get_size_in_bytes(kv_elements, DataType.BF16)
        index_bytes = _index_key_bytes_per_token(
            index_dim, _use_compact_fp8_index_key(index_dim, model_config)
        )
        return layer_count * (kv_bytes + index_bytes), 0, 0

    def _get_view_by_role_and_layer(
        self,
        layer_idx: int,
        roles: tuple[DataRole, ...],
        *,
        dtype: torch.dtype,
        page_shape: list[int],
    ) -> torch.Tensor:
        """Return a zero-copy strided view of one layer's selected roles across the pool.

        The view has shape [slots, roles, *page_shape] and preserves the physical
        slot stride when layers or roles share a pool. Selected roles must be
        adjacent and equal-sized; expanded page mappings are unsupported.
        """
        if not roles:
            raise ValueError("A slot view requires at least one role")
        layer_offset = self.layer_offsets[layer_idx]
        first_role = roles[0]
        address = self.impl.get_mem_pool_base_address(
            layer_offset, first_role, PageIndexMode.SHARED
        )
        page_stride = self.impl.get_page_stride(layer_offset, first_role)
        expected_stride = math.prod(page_shape) * dtype.itemsize
        if page_stride != expected_stride:
            raise RuntimeError(
                f"Slot-view page stride mismatch: expected {expected_stride}, got {page_stride}"
            )
        for offset, role in enumerate(roles[1:], start=1):
            role_address = self.impl.get_mem_pool_base_address(
                layer_offset, role, PageIndexMode.SHARED
            )
            if (
                role_address != address + offset * page_stride
                or self.impl.get_page_stride(layer_offset, role) != page_stride
            ):
                raise RuntimeError(f"Slot-view roles are not adjacent equal-sized pages: {roles}")

        converter = self.impl.get_page_index_converter(layer_offset, first_role)
        scale = int(converter.scale)
        if scale < len(roles):
            raise RuntimeError(
                f"Invalid slot-view page-index scale: {scale} for {len(roles)} roles"
            )
        if int(converter.expansion) != 1:
            raise RuntimeError("Slot views do not support expanded page indices")
        page_upper = self.impl.get_page_index_upper_bound(layer_offset, first_role)
        num_pages_with_offset = page_upper + int(converter.layer_offset)
        if num_pages_with_offset % scale != 0:
            raise RuntimeError("Slot-view page mapping is inconsistent")
        view = convert_to_torch_tensor(
            TensorWrapper(address, dtype, [num_pages_with_offset // scale, scale, *page_shape])
        )
        return view[:, : len(roles)]

    def get_nvfp4_kv_buffers(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed K/V data and block scales in HND order, indexed by lifecycle slot."""
        if self.dtype != DataType.NVFP4:
            raise ValueError("NVFP4 data and scale views require an NVFP4 KV cache")
        local = self.layer_offsets[layer_idx]
        heads = self.num_kv_heads_per_layer[local]
        dim = self.head_dim_per_layer[local]
        data = self._get_view_by_role_and_layer(
            layer_idx,
            (Role.KEY, Role.VALUE),
            dtype=torch.uint8,
            page_shape=[heads, self.tokens_per_block, dim // 2],
        )
        scales = self._get_view_by_role_and_layer(
            layer_idx,
            (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE),
            dtype=torch.uint8,
            page_shape=[heads, self.tokens_per_block, dim // 16],
        )
        return data, scales

    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> dict[int, list[BufferConfig]]:
        if not self.index_key_dim:
            return {}
        size = self._index_key_bytes * tokens_per_block
        return {
            local: [BufferConfig(role=Role.INDEX_KEY, size=size, coalescing_group=3)]
            for local in range(self.num_local_layers)
            if not self._is_local_mamba_layer(local)
        }

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: Role) -> int:
        index_bytes = (
            0 if self._is_local_mamba_layer(local_layer_idx) else self._index_key_bytes
        )
        if data_role == Role.INDEX_KEY:
            return index_bytes
        base = super().get_layer_bytes_per_token(local_layer_idx, data_role)
        return base + index_bytes if data_role == Role.ALL else base

    def _attention_cache_bytes_per_token(self) -> int:
        return sum(
            self.get_layer_bytes_per_token(i, Role.ALL) for i in range(self.num_local_layers)
        )
