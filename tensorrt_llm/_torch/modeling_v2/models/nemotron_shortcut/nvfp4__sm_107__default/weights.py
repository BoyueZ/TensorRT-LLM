# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rubin (SM107) weight planning, projection views, and dual-die NVFP4 layout loader."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from ..nvfp4__sm_10x__default.weights import load as _load_base
from ..nvfp4__sm_10x__default.weights import plan_weights
from .ops import Fp8Projection, Nvfp4Projection

__all__ = ["plan_weights", "view_projection", "load"]


def view_projection(part: Any, w: Mapping[str, torch.nn.Parameter]) -> Any:
    """Bind a planned projection part to SM107-specialized FP8 / NVFP4 projection ops."""
    if part.algorithm == "BF16":
        return w[part.name]
    block = w[part.name + "_weight_scale"]
    if part.algorithm == "FP8":
        return Fp8Projection(w[part.name], w[part.name + "_input_scale"], block)
    if part.is_bank:
        inv = w[part.name + "_inv_input_scale"]
        return Nvfp4Projection(
            w[part.name],
            block,
            inv,
            w[part.name + "_alpha"],
            part.shape[-2],
            None,
            bool((inv == inv[0]).all()),
        )
    scale = w[part.name + "_input_scale"]
    return Nvfp4Projection(
        w[part.name],
        block,
        scale.reciprocal(),
        scale * w[part.name + "_weight_scale_2"],
        part.shape[-2],
        None,
        False,
    )


@torch.no_grad()
def load(model: Any, weights: Mapping[str, Any]) -> None:
    """Load NVFP4 mixed-precision checkpoint weights with Rubin SM107 dual-die placement."""
    _load_base(model, weights)
