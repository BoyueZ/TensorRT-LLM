# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 (W8A16) text-generation target for Hopper (SM90)."""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any

import torch

from ..decoder import ShortcutForCausalLM, Sm90ShortcutDecoder, bind_projection
from ..ops.gemm.mxfp8_deepgemm_moe_sm90 import align_experts_1x32_to_128x128_inplace
from ..ops.gemm.mxfp8_sm90 import align_dense_1x32_to_128x128
from .ops import Mxfp8W8A16Projection, grouped_mxfp8_w8a16_experts
from .weights import load, plan_weights

_USE_SM90_DEEPGEMM_MOE = os.environ.get("TLLM_SHORTCUT_SM90_DEEPGEMM_MOE", "1") != "0"
_USE_SM90_DEEPGEMM_DENSE = os.environ.get("TLLM_SHORTCUT_SM90_DEEPGEMM_DENSE", "1") != "0"


class Mxfp8Sm90Decoder(Sm90ShortcutDecoder):
    def __init__(self, model_config: Any) -> None:
        self.quant_config = model_config.quant_config
        self.weight_manifest, self.logical_shapes, self.mxfp8_shapes = plan_weights(model_config)
        super().__init__(model_config)

    def _declare_matrix(
        self,
        weights: dict[str, torch.nn.Parameter],
        name: str,
        shape: tuple[int, ...],
        P: Callable[..., torch.nn.Parameter],
    ) -> None:
        if shape != self.logical_shapes[name]:
            raise ValueError(f"{name}: declared shape {shape} differs from the weight plan")
        if name not in self.mxfp8_shapes:
            super()._declare_matrix(weights, name, shape, P)
            return
        *bank, rows, cols = shape
        # Store linear E4M3 weights and linear UE8M0 scales without 128x4 swizzle padding.
        weights[name] = P(*bank, rows, cols, dtype=torch.float8_e4m3fn)
        weights[name + "_scale"] = P(*bank, rows, cols // 32, dtype=torch.uint8)

    def _matrix_view(self, name: str) -> Any:
        if name in self.mxfp8_shapes:
            w_t = self.w[name]
            s_t = self.w[name + "_scale"]
            if (
                _USE_SM90_DEEPGEMM_MOE
                and not self.batch_invariant
                and os.getenv("FORCE_DETERMINISTIC", "0") != "1"
                and len(self.logical_shapes[name]) == 3
                and s_t.dtype == torch.uint8
                and w_t.device.type == "cuda"
                and w_t.shape[1] % 128 == 0
                and w_t.shape[2] % 128 == 0
            ):
                # In-place 1x32 -> 128x128 alignment frees ~2.5 GiB/GPU of UE8M0 scales and unlocks DeepGEMM SM90 MoE.
                s_128 = align_experts_1x32_to_128x128_inplace(w_t.data, s_t.data)
                self.w[name + "_scale"] = torch.nn.Parameter(s_128, requires_grad=False)
                s_t = self.w[name + "_scale"]
            elif (
                _USE_SM90_DEEPGEMM_DENSE
                and not self.batch_invariant
                and os.getenv("FORCE_DETERMINISTIC", "0") != "1"
                and len(self.logical_shapes[name]) == 2
                and s_t.dtype == torch.uint8
                and w_t.device.type == "cuda"
                and w_t.shape[0] >= 1024
                and w_t.shape[1] >= 1024
                and w_t.shape[1] % 128 == 0
            ):
                # One-time 1x32 -> 128x128 alignment for dense MXFP8 weights (frees ~1 GiB/GPU & 1.8-3.24x at M>=12!).
                w_128, s_128 = align_dense_1x32_to_128x128(w_t.data, s_t.data)
                self.w[name] = torch.nn.Parameter(w_128, requires_grad=False)
                self.w[name + "_scale"] = torch.nn.Parameter(s_128, requires_grad=False)
                w_t = self.w[name]
                s_t = self.w[name + "_scale"]
            view = Mxfp8W8A16Projection(w_t, s_t, self.mxfp8_shapes[name][0])
            return bind_projection(view) if len(self.logical_shapes[name]) == 2 else view
        return super()._matrix_view(name)

    _grouped_experts = staticmethod(grouped_mxfp8_w8a16_experts)


class ShortcutMxfp8Sm90ForCausalLM(ShortcutForCausalLM):
    decoder_cls = Mxfp8Sm90Decoder
    weight_loader = staticmethod(load)

    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        # Fused in-register SM90 MXFP8 MoE eliminates chunked BF16 dequantization scratch.
        return {"kv_cache_config": {"free_gpu_memory_fraction": 0.78}}
