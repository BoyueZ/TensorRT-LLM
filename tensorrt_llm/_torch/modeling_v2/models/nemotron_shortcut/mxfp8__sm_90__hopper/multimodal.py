# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin

from ..multimodal import ShortcutMedia
from .modeling import ShortcutMxfp8Sm90HopperForCausalLM


class ShortcutMxfp8Sm90HopperForConditionalGeneration(
    ShortcutMedia, ShortcutMxfp8Sm90HopperForCausalLM, MultimodalModelMixin
):
    """Generate text conditioned on visual inputs on the dedicated Hopper (SM90) target."""
