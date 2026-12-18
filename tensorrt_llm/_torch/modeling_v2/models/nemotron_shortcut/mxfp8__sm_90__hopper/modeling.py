# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dedicated Hopper (SM90) high-performance MXFP8 text-generation ModelCore.

Decoupled from mxfp8__sm_90__default so Hopper-specific weight transforms (in-place 128x128
block-scale alignment for DeepGEMM WGMMA & zero-UE8M0 CuTe LDG.E.128 GEMV), 132-SM NVLink4
Lamport collectives, WGMMA union sparse attention, and Hopper serving defaults can evolve freely
without constraining deterministic / batch-invariant / LoRA fallback paths.
"""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any

import torch

from tensorrt_llm.logger import logger

from ..decoder import (
    _USE_BREAKABLE_PREFILL,
    HopperDecodeTarget,
    HopperPrefillTarget,
    ShortcutForCausalLM,
    Sm90ShortcutDecoder,
    bind_projection,
)
from ..ops.gemm.bf16_moe_sm90 import bf16_grouped_experts_sm90
from ..ops.gemm.mxfp8_deepgemm_moe_sm90 import (
    _supports_contig_neg1,
    align_experts_1x32_to_128x128_inplace,
)
from ..ops.gemm.mxfp8_sm90 import align_dense_1x32_to_128x128
from .ops import Mxfp8HopperProjection, grouped_mxfp8_hopper_experts
from .weights import load, plan_weights

_USE_SM90_DEEPGEMM_MOE = os.environ.get("TLLM_SHORTCUT_SM90_DEEPGEMM_MOE", "1") != "0"
_USE_SM90_DEEPGEMM_DENSE = os.environ.get("TLLM_SHORTCUT_SM90_DEEPGEMM_DENSE", "1") != "0"


class Mxfp8Sm90HopperDecoder(Sm90ShortcutDecoder):
    """Hopper-native MXFP8 decoder with 128x128 pre-aligned WGMMA/CuTe weights."""

    _hopper_target: bool = True
    supports_prefill_cuda_graph: bool = _USE_BREAKABLE_PREFILL

    def __init__(self, model_config: Any) -> None:
        self.quant_config = model_config.quant_config
        self.weight_manifest, self.logical_shapes, self.mxfp8_shapes = plan_weights(model_config)
        super().__init__(model_config)
        self.prefill_target = HopperPrefillTarget(self)
        self.decode_target = HopperDecodeTarget(self)
        logger.info("Nemotron Shortcut: active ModelCore = mxfp8__sm_90__hopper (Hopper SM90 fast target)")

    def build_layer_views(self) -> None:
        super().build_layer_views()
        if _USE_SM90_DEEPGEMM_MOE and self.w:
            dev = next(iter(self.w.values())).device
            if dev.type == "cuda":
                _supports_contig_neg1(dev)
                torch.cuda.empty_cache()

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
        weights[name] = P(*bank, rows, cols, dtype=torch.float8_e4m3fn)
        weights[name + "_scale"] = P(*bank, rows, cols // 32, dtype=torch.uint8)

    def _matrix_view(self, name: str) -> Any:
        if name in self.mxfp8_shapes:
            w_t = self.w[name]
            s_t = self.w[name + "_scale"]
            if (
                _USE_SM90_DEEPGEMM_MOE
                and len(self.logical_shapes[name]) == 3
                and s_t.dtype == torch.uint8
                and w_t.device.type == "cuda"
                and w_t.shape[1] % 128 == 0
                and w_t.shape[2] % 128 == 0
            ):
                s_128 = align_experts_1x32_to_128x128_inplace(w_t.data, s_t.data)
                self.w[name + "_scale"] = torch.nn.Parameter(s_128, requires_grad=False)
                s_t = self.w[name + "_scale"]
            elif (
                _USE_SM90_DEEPGEMM_DENSE
                and len(self.logical_shapes[name]) == 2
                and s_t.dtype == torch.uint8
                and w_t.device.type == "cuda"
                and w_t.shape[0] >= 1024
                and w_t.shape[1] >= 1024
                and w_t.shape[1] % 128 == 0
            ):
                w_128, s_128 = align_dense_1x32_to_128x128(w_t.data, s_t.data)
                self.w[name] = torch.nn.Parameter(w_128, requires_grad=False)
                self.w[name + "_scale"] = torch.nn.Parameter(s_128, requires_grad=False)
                w_t = self.w[name]
                s_t = self.w[name + "_scale"]
            view = Mxfp8HopperProjection(
                w_t, s_t, self.mxfp8_shapes[name][0], allow_strided_out=name.endswith("_gdp_in")
            )
            return bind_projection(view) if len(self.logical_shapes[name]) == 2 else view
        return super()._matrix_view(name)

    _grouped_experts = staticmethod(grouped_mxfp8_hopper_experts)
    _bf16_grouped_experts = staticmethod(bf16_grouped_experts_sm90)


class ShortcutMxfp8Sm90HopperForCausalLM(ShortcutForCausalLM):
    step_targets = (HopperPrefillTarget, HopperDecodeTarget)
    decoder_cls = Mxfp8Sm90HopperDecoder
    weight_loader = staticmethod(load)

    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        return {"kv_cache_config": {"free_gpu_memory_fraction": 0.78}}
