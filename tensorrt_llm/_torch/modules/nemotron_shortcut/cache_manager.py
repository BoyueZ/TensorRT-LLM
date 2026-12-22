# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nemotron Shortcut GDP state and sparse-attention index pages for the hybrid executor."""

from __future__ import annotations

import math
import os
from dataclasses import replace

import torch

from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2State
from tensorrt_llm._torch.pyexecutor.config_utils import (
    build_mamba_kv_cache_params,
    get_nemotron_shortcut_layer_masks,
    mamba_effective_tp_size,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    _get_local_mamba_cache_layout,
    _is_disagg_context_server,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, get_size_in_bytes
from tensorrt_llm.bindings import DataType
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole, PageIndexMode

from .gdp_replay_region import GDP_REPLAY_REGION, GdpReplayRegion
from .gdp_replay_state import TRACKER_BYTES, TRACKER_ROLE, GdpReplayState, gdp_replay_spec


def nvfp4_index_key_enabled() -> bool:
    return (
        os.environ.get("TLLM_SHORTCUT_NVFP4_INDEX_KEY", "0") == "1"
        and os.environ.get("FORCE_DETERMINISTIC", "0") != "1"
    )


def index_key_bytes_per_token(index_dim: int) -> int:
    if index_dim <= 0:
        return 0
    if nvfp4_index_key_enabled() and index_dim % 16 == 0:
        return index_dim // 2 + index_dim // 16
    return index_dim * torch.bfloat16.itemsize


def get_nemotron_shortcut_cache_params(config, *, spec_config=None, quant_config=None):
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
    """Paged attention K/V, BF16/NVFP4 index keys, and independent GDP state slots."""

    _supports_mixed_precision_kv = False
    # Replay planes in slots of their own (with block reuse); declared while the base builds.
    _gdp_replay_region: GdpReplayRegion | None = None

    def __init__(self, *, model_config, dtype, model=None, sparse_attention_config=None, **kwargs):
        pretrained_config = model_config.pretrained_config
        config = getattr(pretrained_config, "text_config", None) or pretrained_config
        if dtype not in (DataType.BF16, DataType.NVFP4):
            raise ValueError("Nemotron Shortcut supports BF16 and NVFP4 attention KV caches")
        self.index_key_dim = config.index_head_dim if config.index_topk is not None else 0
        self.nvfp4_index_key = (
            nvfp4_index_key_enabled() and self.index_key_dim > 0 and self.index_key_dim % 16 == 0
        )
        state_layout = kwargs.get("state_layout")
        mamba_params = kwargs.get("mamba_params")
        if state_layout is not None:
            conv_dtype = state_layout.conv_state_dtype
            ssm_dtype = state_layout.ssm_state_dtype
            conv_kernel = state_layout.conv_state_shape[-1] + 1
            head_dim = state_layout.ssm_state_shape[1]
            state_size = state_layout.ssm_state_shape[2]
            if (
                ssm_dtype == torch.float32
                and os.environ.get("TLLM_SHORTCUT_GDP_STATE_FP16", "0") == "1"
                and os.environ.get("FORCE_DETERMINISTIC", "0") != "1"
            ):
                ssm_dtype = torch.float16
                state_layout = replace(state_layout, ssm_state_dtype=torch.float16)
                kwargs["state_layout"] = state_layout
            has_recurrent_layout = True
        elif mamba_params is not None:
            conv_dtype = mamba_params.dtype
            ssm_dtype = mamba_params.mamba_ssm_cache_dtype or mamba_params.dtype
            conv_kernel = mamba_params.conv_kernel
            head_dim = mamba_params.head_dim
            state_size = mamba_params.state_size
            if (
                ssm_dtype == torch.float32
                and os.environ.get("TLLM_SHORTCUT_GDP_STATE_FP16", "0") == "1"
                and os.environ.get("FORCE_DETERMINISTIC", "0") != "1"
            ):
                ssm_dtype = torch.float16
                mamba_params = replace(mamba_params, mamba_ssm_cache_dtype=torch.float16)
                kwargs["mamba_params"] = mamba_params
            has_recurrent_layout = True
        else:
            conv_dtype = None
            ssm_dtype = torch.float32
            conv_kernel = head_dim = state_size = 0
            has_recurrent_layout = False
        is_draft = kwargs.get("is_draft", False)
        is_disagg = kwargs.get("is_disagg", False)
        self._gdp_replay_spec = (
            gdp_replay_spec(
                config,
                mapping=kwargs["mapping"],
                spec_config=kwargs.get("spec_config"),
                kv_cache_config=kwargs["kv_cache_config"],
                conv_dtype=conv_dtype,
                ssm_dtype=ssm_dtype,
                conv_kernel=conv_kernel,
                head_dim=head_dim,
                state_size=state_size,
                is_draft=is_draft,
                is_disagg=is_disagg,
            )
            if has_recurrent_layout
            else None
        )
        if (
            ssm_dtype == torch.float16
            and self._gdp_replay_spec is None
            and not is_draft
            and not _is_disagg_context_server(is_disagg)
        ):
            raise ValueError(
                "An FP16 GDP state (kv_cache_config.mamba_ssm_cache_dtype=float16) needs the GDP "
                "replay decode, which is off here; the log gives the reason."
            )
        self._gdp_replay_sizing_only = kwargs.get("is_estimating_kv_cache", False)
        self._gdp_replay_ready: set[int] = set()
        super().__init__(
            pretrained_config=config,
            dtype=dtype,
            conv_section_widths=config.gdp_conv_section_widths,
            **kwargs,
        )

    def _initialize_spec_state(self):
        if self._gdp_replay_spec is not None:
            return GdpReplayState(
                self._gdp_replay_spec, compile_rows=not self._gdp_replay_sizing_only
            )
        return Mamba2State() if self.spec_config is not None else None

    def _region_providers(self):
        providers = super()._region_providers()
        spec = self._gdp_replay_spec
        if spec is None or not spec.own_slots or not self.mamba_pp_layers:
            return providers
        self._gdp_replay_region = GdpReplayRegion(
            spec,
            [self.layer_offsets[layer] for layer in self.mamba_pp_layers],
            self._index_mapper_capacity,
            self.kv_cache_config.max_util_for_resume,
        )
        return (*providers, self._gdp_replay_region)

    def _get_recurrent_buffer_configs(self, global_layer_id):
        buffers = super()._get_recurrent_buffer_configs(global_layer_id)
        spec = self._gdp_replay_spec
        if spec is None or spec.own_slots:
            return buffers
        buffers += [BufferConfig(role=role, size=size) for role, size in spec.plane_bytes().items()]
        if global_layer_id == self.mamba_pp_layers[0]:
            buffers.append(BufferConfig(role=TRACKER_ROLE, size=TRACKER_BYTES))
        return buffers

    def _setup_model_state(self):
        spec = self._gdp_replay_spec
        if spec is not None and self.local_num_mamba_layers:
            region = self._gdp_replay_region
            if region is not None:
                region.bind(
                    self.get_region_group_ids(GDP_REPLAY_REGION),
                    self._host_state_indices.shape[0],
                    self.cuda_state_indices.device,
                )
            planes = spec.planes()
            layers = [
                {
                    role: self._get_state_buffer(self.layer_offsets[layer], role, dtype, shape)
                    for role, (dtype, shape) in planes.items()
                }
                for layer in self.mamba_pp_layers
            ]
            trackers = self._get_state_buffer(
                self.layer_offsets[self.mamba_pp_layers[0]], TRACKER_ROLE, torch.int32, [4]
            )
            self._speculative_state.bind_planes(layers, trackers)
        super()._setup_model_state()

    def _setup_state_indices(self, requests, num_contexts: int = 0):
        super()._setup_state_indices(requests, num_contexts)
        if self._gdp_replay_region is not None and self.local_num_mamba_layers:
            self._gdp_replay_region.prepare(requests, self.kv_cache_map)

    def prepare_resources(self, scheduled_batch):
        super().prepare_resources(scheduled_batch)
        if self._gdp_replay_spec is None or not self.local_num_mamba_layers:
            return
        region = self._gdp_replay_region
        ready = self._gdp_replay_ready
        if region is None:
            for request in scheduled_batch.context_requests:
                if not request.is_disagg_generation_init_state:
                    ready.add(request.py_request_id)
        generation = scheduled_batch.generation_requests
        if not generation:
            return
        arrived = [
            request.py_request_id
            for request in generation
            if not request.is_dummy and request.py_request_id not in ready
        ]
        if arrived:
            state_slots = [self._request_id_to_state_index[request_id] for request_id in arrived]
            replay_slots = region.slots(arrived) if region is not None else state_slots
            self._speculative_state.hand_off(state_slots, replay_slots)
            ready.update(arrived)
        self._speculative_state.stage(
            region.cuda_indices if region is not None else self.cuda_state_indices,
            self._dummy_request_mask,
            len(scheduled_batch.context_requests),
            len(generation),
        )

    def free_resources(self, request, pin_on_release: bool = False):
        self._gdp_replay_ready.discard(request.py_request_id)
        if self._gdp_replay_region is not None:
            self._gdp_replay_region.release(request.py_request_id)
        super().free_resources(request, pin_on_release)

    def shutdown(self):
        if self._gdp_replay_region is not None:
            self._gdp_replay_region.shutdown()
        super().shutdown()

    def page_table_spec(self):
        spec = super().page_table_spec()
        if self._gdp_replay_spec is None:
            return spec
        return replace(
            spec, untransferred_roles=spec.untransferred_roles | self._gdp_replay_roles()
        )

    def get_disagg_ignored_roles(self):
        roles = super().get_disagg_ignored_roles()
        return roles | self._gdp_replay_roles() if self._gdp_replay_spec is not None else roles

    def _gdp_replay_roles(self):
        return frozenset((*self._gdp_replay_spec.planes(), TRACKER_ROLE))

    @classmethod
    def _estimate_fixed_region_bytes(
        cls, model_config, mapping, *, max_batch_size, kv_cache_config, **kwargs
    ):
        spec_config = kwargs.get("spec_config")
        if spec_config is None or not kv_cache_config.enable_block_reuse:
            return 0
        is_draft = kwargs.get("is_draft", False)
        params, layers, _ = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=spec_config,
            is_draft=is_draft,
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        if not layers:
            return 0
        from tensorrt_llm._torch.recurrent_state_spec import (
            RecurrentStateSpec,
            mamba_params_from_recurrent_state_spec,
        )

        if isinstance(params, RecurrentStateSpec):
            params = mamba_params_from_recurrent_state_spec(params)
        config = model_config.pretrained_config
        ssm_dtype = params.mamba_ssm_cache_dtype or params.dtype
        if (
            ssm_dtype == torch.float32
            and os.environ.get("TLLM_SHORTCUT_GDP_STATE_FP16", "0") == "1"
            and os.environ.get("FORCE_DETERMINISTIC", "0") != "1"
        ):
            ssm_dtype = torch.float16
        spec = gdp_replay_spec(
            getattr(config, "text_config", None) or config,
            mapping=mapping,
            spec_config=spec_config,
            kv_cache_config=kv_cache_config,
            conv_dtype=params.dtype,
            ssm_dtype=ssm_dtype,
            conv_kernel=params.conv_kernel,
            head_dim=params.head_dim,
            state_size=params.state_size,
            is_draft=is_draft,
            is_disagg=kwargs.get("is_disagg", False),
            announce=False,
        )
        if spec is None or not spec.own_slots:
            return 0
        return GdpReplayRegion.estimate_fixed_bytes(
            spec, layers, mapping, max_batch_size, kv_cache_config.max_util_for_resume, **kwargs
        )

    @classmethod
    def _estimate_attention_cache_cost(cls, model_config, mapping, **kwargs):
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
        return layer_count * (kv_bytes + index_key_bytes_per_token(index_dim)), 0, 0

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

    def _extra_buffers_per_layer(self, *, tokens_per_block):
        if not self.index_key_dim:
            return {}
        size = index_key_bytes_per_token(self.index_key_dim) * tokens_per_block
        return {
            local: [BufferConfig(role=Role.INDEX_KEY, size=size, coalescing_group=3)]
            for local in range(self.num_local_layers)
            if not self.is_local_recurrent_layer(local)
        }

    def get_layer_bytes_per_token(self, local_layer_idx, data_role):
        index_bytes = (
            0
            if self.is_local_recurrent_layer(local_layer_idx)
            else index_key_bytes_per_token(self.index_key_dim)
        )
        if data_role == Role.INDEX_KEY:
            return index_bytes
        base = super().get_layer_bytes_per_token(local_layer_idx, data_role)
        return base + index_bytes if data_role == Role.ALL else base

    def _attention_cache_bytes_per_token(self):
        return sum(
            self.get_layer_bytes_per_token(i, Role.ALL) for i in range(self.num_local_layers)
        )
