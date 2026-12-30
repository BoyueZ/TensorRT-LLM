# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed text decoder with wide residual connections, GDP and shortcut MoE."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import nn

from tensorrt_llm._torch.distributed.allreduce_helper import force_all_reduce_deterministic
from tensorrt_llm._torch.distributed.communicator import pp_recv_tensors, pp_send_tensors
from tensorrt_llm._torch.distributed.ops import alltoall_helix
from tensorrt_llm._torch.modeling_v2._features import MoeLoadBalancer, PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import eplb_call
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.peft.lora.layer import LoraLayer, LoraModuleType
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping as _Mapping

from .attention_metadata import attention_step_args
from .gdp import GdpStep, gdp_mixer, prepare_gdp_step
from .indexer import IndexPlan, IndexState
from .lora import ShortcutLoraOwner
from .moe import clamped_relu2, grouped_experts, routing_weights
from .ops.clamped_relu2_triton import fused_clamped_relu2, fused_clamped_relu2_fp8_sm90
from .ops.gemm.mxfp8_deepgemm_moe_sm90 import (
    bcg_eager_moe_scope,
    pack_routed_ag_fp8_sm90,
    precount_contig_sm90,
    tail_zero_sync_moe_scope,
    unpack_routed_ag_fp8_sm90,
)
from .ops.gemm.mxfp8_sm90 import quant_fp8_1x128_colmajor_into
from .ops.moe.dep_lamport_sm90 import (
    build_dep_lamport_sm90,
    build_dep_lmhead_lamport_sm90,
    build_tp_lamport_ar_sm90,
    dep_lamport_allgather_fp8_sm90,
    dep_lamport_allgather_ragged_fp8_sm90,
    dep_lamport_allgather_ragged_sm90,
    dep_lamport_allgather_sm90,
    dep_lamport_reducescatter_rmsnorm_ragged_sm90,
    dep_lamport_reducescatter_rmsnorm_sm90,
    dep_lmhead_allgather_bf16_sm90,
    dep_lmhead_alltoall_transpose_sm90,
    dep_lmhead_argmax_exchange_sm90,
    tp_lamport_allreduce_sm90,
    tp_lamport_ar_rmsnorm_fp8_sm90,
    tp_lamport_ar_rmsnorm_sm90,
    tp_lamport_ar_wide_residual_fp8_sm90,
    tp_lamport_ar_wide_residual_sm90,
    tp_lamport_argmax_exchange_sm90,
)
from .ops.router import fused_router
from .ops.wide_residual_sm90 import (
    fused_rmsnorm_fp8_sm90,
    fused_rmsnorm_sm90,
    wide_residual_norm_reads_fp8_sm90,
    wide_residual_norm_reads_sm90,
)

_USE_SM90_LAMPORT = os.environ.get("TLLM_SHORTCUT_SM90_LAMPORT", "1") != "0"
_USE_SM90_MOE_OVERLAP = os.environ.get("TLLM_SHORTCUT_SM90_MOE_OVERLAP", "1") != "0"
_USE_SM90_DEP_SHARDED_HEAD = os.environ.get("TLLM_SHORTCUT_SM90_DEP_SHARDED_HEAD", "1") != "0"
_USE_SM90_CUTE_BF16_GEMV = os.environ.get("TLLM_SHORTCUT_SM90_CUTE_BF16_GEMV", "1") != "0"
_USE_SM90_BF16_DENSE_GEMM = os.environ.get("TLLM_SHORTCUT_SM90_BF16_DENSE_GEMM", "1") != "0"
_USE_SM90_FUSE_TP_WR = os.environ.get("TLLM_SHORTCUT_SM90_FUSE_TP_WR", "1") != "0"
_USE_BREAKABLE_PREFILL = os.environ.get("TLLM_SHORTCUT_BREAKABLE_PREFILL", "1") != "0"
_USE_BCG_MOE_OVERLAP = os.environ.get("TLLM_SHORTCUT_BCG_MOE_OVERLAP", "1") != "0"
_USE_BCG_EAGER_MOE = os.environ.get("TLLM_SHORTCUT_SM90_BCG_EAGER_MOE", "1") != "0"
_USE_SM90_PREQUANT_FP8 = os.environ.get("TLLM_SHORTCUT_SM90_PREQUANT_FP8", "1") != "0"
_USE_SM90_COMM_FP8 = os.environ.get("TLLM_SHORTCUT_SM90_COMM_FP8", "1") != "0"
_USE_SM90_NCCL_FP8_AG = os.environ.get("TLLM_SHORTCUT_SM90_NCCL_FP8_AG", "1") != "0"
from .ops.attention.qsa_paged_kv_store_nvfp4 import (
    qsa_paged_kv_store_nvfp4,
    qsa_paged_kv_store_nvfp4_sm90,
)
from .ops.attention.qsa_paged_sparse_gqa_nvfp4 import (
    qsa_paged_sparse_gqa_nvfp4,
    qsa_paged_sparse_gqa_nvfp4_sm90,
)

_CALL_CONSTANTS = dict(
    output_sf=None,
    k=None,
    v=None,
    is_fused_qkv=True,
    update_kv_cache=True,
    attention_input_type=0,
    is_mla_enable=False,
    mask_type=1,
    q_scaling=1.0,
    quant_mode=0,
    kv_scale_orig_quant=None,
    kv_scale_quant_orig=None,
    # position_embedding_type=0 applies no rotation; the rope_* values are
    # the contract's inert placeholders.
    position_embedding_type=0,
    rotary_inv_freq=None,
    rotary_cos_sin=None,
    rope_dim=0,
    rope_base=10000.0,
    rope_scale_type=0,
    rope_scale=1.0,
    rope_short_m_scale=1.0,
    rope_long_m_scale=1.0,
    rope_max_positions=1024,
    rope_original_max_positions=1024,
    out_scale=None,
    latent_cache=None,
    q_pe=None,
    q_lora_rank=None,
    kv_lora_rank=None,
    qk_nope_head_dim=None,
    qk_rope_head_dim=None,
    v_head_dim=None,
    rope_append=None,
    chunked_prefill_buffer_batch_size=1,
    attention_chunk_size=None,
    softmax_stats_tensor=None,
    sparse_kv_indices=None,
    sparse_kv_offsets=None,
    sparse_attn_indices=None,
    sparse_attn_offsets=None,
    sparse_attn_indices_block_size=0,
    mrope_rotary_cos_sin=None,
    mrope_position_deltas=None,
    helix_position_offsets=None,
    helix_is_inactive_rank=None,
    cross_kv=None,
    relative_attention_bias=None,
    relative_attention_max_distance=0,
    kv_norm_weight=None,
    kv_norm_eps=1e-6,
    skip_correction_threshold=0.0,
    attention_sinks=None,
)

_GDP = "linear_attention"
_MLP = "mlp"
_ATTN_MOE = "shortcut_moe_attn"
_GDP_MOE = "shortcut_moe_gdp"
# Residual-connection names in the checkpoint, per block kind.
_CONNECTIONS = {
    _GDP: ("res",),
    _MLP: ("res",),
    _ATTN_MOE: ("mix", "moe"),
    _GDP_MOE: ("mix", "moe"),
}


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    wide = x.float()
    normalized = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps)
    return normalized.to(x.dtype) * weight


def _apply_candidate_rows(
    num_ctx: int,
    width: int,
    op: Callable[..., torch.Tensor],
    x: torch.Tensor,
    *args: Any,
) -> torch.Tensor:
    """Run a row-local operation at ordinary decode batch size for each MTP position."""
    candidates = x[num_ctx:].unflatten(0, (-1, width)).unbind(1)
    rows = torch.stack([op(group, *args) for group in candidates], dim=1).flatten(0, 1)
    return torch.cat((op(x[:num_ctx], *args), rows)) if num_ctx else rows


def _project_bf16_sm90(
    x: torch.Tensor,
    *,
    weight: torch.Tensor,
    weight_nk: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[1]), dtype=out_dtype or x.dtype)
    if (
        _USE_SM90_CUTE_BF16_GEMV
        and out_dtype is None
        and 1 <= x.shape[0] <= 3
        and x.shape[1] >= 2048
        and weight_nk.shape[0] <= 2048
        and x.dtype == torch.bfloat16
        and x.is_cuda
    ):
        from .ops.gemm.mxfp8_cute_sm90 import bf16_cute_dense_gemv_sm90

        return bf16_cute_dense_gemv_sm90(x.contiguous(), weight_nk)
    if (
        _USE_SM90_BF16_DENSE_GEMM
        and out_dtype is None
        and 1 <= x.shape[0] <= 80
        and x.shape[1] >= 1024
        and x.dtype == torch.bfloat16
        and x.is_cuda
    ):
        from .ops.gemm.bf16_dense_gemm_sm90 import (
            bf16_dense_gemm_sm90,
            can_use_bf16_dense_gemm_sm90,
        )

        if can_use_bf16_dense_gemm_sm90(x.shape[0], weight_nk.shape[0], x.shape[1]):
            return bf16_dense_gemm_sm90(x, weight_nk)
    return cublas_mm(x, weight, out_dtype=out_dtype)


def _quantized_projection(
    x: torch.Tensor, *, weight: Any, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return weight.apply(x)


def _segmented_projection(
    x: torch.Tensor,
    *,
    parts: tuple[Callable[..., torch.Tensor], ...],
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return torch.cat([project(x, out_dtype=out_dtype) for project in parts], dim=-1)


def bind_projection(weight: Any) -> Callable[..., torch.Tensor]:
    """Bind a loaded weight format once; forwards call the resulting projection directly."""
    if isinstance(weight, torch.Tensor):
        return partial(ShortcutDecoder._project, weight=weight)
    if isinstance(weight, list):
        return partial(_segmented_projection, parts=tuple(bind_projection(part) for part in weight))
    return partial(_quantized_projection, weight=weight)


def _supports_prequant_fp8(weight: Any) -> bool:
    if isinstance(weight, partial):
        if weight.func is _quantized_projection:
            return bool(getattr(weight.keywords.get("weight"), "supports_prequant_fp8", False))
        if weight.func is _segmented_projection:
            parts = weight.keywords.get("parts") or ()
            return bool(parts) and all(_supports_prequant_fp8(part) for part in parts)
    return False


def _apply_prequant_fp8(fp8: tuple[torch.Tensor, torch.Tensor], weight: Any) -> torch.Tensor:
    if isinstance(weight, partial):
        if weight.func is _quantized_projection:
            return weight.keywords["weight"].apply_fp8(fp8[0], fp8[1])
        if weight.func is _segmented_projection:
            return torch.cat(
                [_apply_prequant_fp8(fp8, part) for part in weight.keywords["parts"]], dim=-1
            )
    raise TypeError(f"weight {type(weight)} does not support pre-quantized FP8 input")


class ShortcutDecoder(DecoderModel):
    # Sparse prefill constructs per-request plans from host context lengths.
    supports_prefill_cuda_graph = False
    nvfp4_kv = False
    bf16_triton_kv = False
    nvfp4_kv_store = qsa_paged_kv_store_nvfp4
    nvfp4_sparse_gqa = qsa_paged_sparse_gqa_nvfp4

    def __init__(self, model_config: Any) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        dt = model_config.torch_dtype
        self._mapping = mapping
        self._dep_lam = None
        self._tp_lam = None
        self._moe_stream = None
        self._fork_evs = None
        self._join_evs = None
        self.attn_dp = mapping.enable_attention_dp
        tp = 1 if self.attn_dp else mapping.tp_size
        tp_rank = 0 if self.attn_dp else mapping.tp_rank
        self.tp_size = tp
        self.dp_size = mapping.tp_size if self.attn_dp else 1
        self.tp_group = list(mapping.tp_group)
        self.deterministic_allreduce = force_all_reduce_deterministic()
        # A request's output is independent of the requests batched with it only under
        # FORCE_DETERMINISTIC=1. The fixed launch shapes this takes cost throughput.
        # Off by default; enable it when exact independence from co-batched requests is required.
        self.batch_invariant = os.getenv("FORCE_DETERMINISTIC", "0") == "1"
        self._apply_rows = self._fixed_rows if self.batch_invariant else self._direct_rows
        self.tp_reduce = (
            self._identity_reduce
            if self.tp_size == 1
            else self._deterministic_reduce
            if self.deterministic_allreduce
            else self._allreduce
        )
        self._attend = (
            self._attention_nvfp4
            if self.nvfp4_kv
            else self._attention_bf16_triton
            if (self.bf16_triton_kv and cfg.index_topk is not None)
            else self._attention_bf16
        )
        if mapping.tp_size > 1:
            if self.tp_size > 1 and not self.deterministic_allreduce:
                raw_strategy = getattr(model_config, "allreduce_strategy", AllReduceStrategy.AUTO)
                strategy = (
                    AllReduceStrategy[raw_strategy.upper()]
                    if isinstance(raw_strategy, str)
                    else AllReduceStrategy(int(raw_strategy))
                )
                if strategy in (AllReduceStrategy.UB, AllReduceStrategy.LOWPRECISION):
                    raise ValueError(
                        f"allreduce_strategy={strategy.name} is not supported by ShortcutDecoder."
                    )
                if strategy in (AllReduceStrategy.MNNVL, AllReduceStrategy.SYMM_MEM):
                    logger.warning_once(
                        f"Nemotron Shortcut runs allreduce_strategy={strategy.name} as AUTO; "
                        f"its attention-TP all-reduce has no {strategy.name} kernel.",
                        key=f"shortcut_allreduce_{strategy.name}",
                    )
                    strategy = AllReduceStrategy.AUTO
                ar_strategy = int(strategy)
            else:
                ar_strategy = int(AllReduceStrategy.NCCL)
            self.allreduce_args = allreduce_group_args(mapping, strategy=ar_strategy)
        else:
            self.allreduce_args = {}
        self.process_group = self.allreduce_args.get("process_group")
        self.dp_rank = mapping.tp_rank
        self.pp_size = mapping.pp_size
        self.pp_rank = mapping.pp_rank
        self.is_first_pp = mapping.is_first_pp_rank()
        self.is_last_pp = mapping.is_last_pp_rank()
        self.dtype = dt
        self.vocab_size = cfg.vocab_size
        self.kinds = list(cfg.block_types)
        self.num_layers = len(self.kinds)
        self.local_layer_ids = list(mapping.pp_layers(self.num_layers))
        self.has_gdp = any(self.kinds[i] in (_GDP, _GDP_MOE) for i in self.local_layer_ids)
        spec = getattr(model_config, "spec_config", None)
        self.mtp_enabled = spec is not None and spec.spec_dec_mode.is_mtp_eagle_one_model()
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.streams = cfg.wide_residual_num_streams
        self.max_forget = cfg.wide_residual_retention_max_forget

        self.clamp = float(cfg.activation_clamp_value)
        # Split query heads across ranks and replicate a single KV head.
        self.head_dim = cfg.head_dim
        self.heads_q = cfg.num_attention_heads // tp
        self.heads_kv_global = cfg.num_key_value_heads
        self.heads_kv = max(1, cfg.num_key_value_heads // tp)
        # Each sparse layer replicates the index projection across ranks.
        self.index_topk = cfg.index_topk
        self.index_dim = cfg.index_head_dim

        self.m = cfg.gdp_num_householder
        self.num_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        self.gdp_heads = cfg.gdp_num_heads // tp
        self.gdp_groups = cfg.gdp_num_groups // tp
        self.gdp_dv = cfg.gdp_head_dim
        self.gdp_dk = cfg.gdp_key_head_dim
        self.gdp_eps = cfg.gdp_norm_eps
        self.gdp_g_clamp_value = cfg.gdp_g_clamp_value
        self.gdp_kernel = cfg.gdp_conv_kernel
        self.gdp_v = self.gdp_heads * self.gdp_dv
        self.gdp_k = self.gdp_groups * self.gdp_dk
        self.gdp_conv_sections = [w // tp for w in cfg.gdp_conv_section_widths]
        self.gdp_conv = sum(self.gdp_conv_sections)
        self.gdp_proj = self.gdp_v + self.gdp_conv + (self.m + 1) * self.gdp_heads

        self.inter = cfg.intermediate_size // tp
        self.shared_inter = cfg.moe_shared_expert_intermediate_size // tp

        # Routed experts: split by expert over EP, by column over MoE-TP.
        ep, moe_tp = mapping.moe_ep_size, mapping.moe_tp_size
        self.num_experts = cfg.n_routed_experts
        self.topk = cfg.num_experts_per_tok
        self.routed_scale = float(cfg.routed_scaling_factor)
        self.latent = cfg.moe_latent_size
        self.expert_inter = cfg.moe_intermediate_size // moe_tp
        self.local_experts = self.num_experts // ep
        self.moe_ep_rank = mapping.moe_ep_rank
        self.expert_placements = {}
        from tensorrt_llm._torch.modeling_v2._router_index import moe_eplb_mode

        if moe_eplb_mode(model_config) is not None:
            from .expert_placement import create_placements

            self.expert_placements = create_placements(
                model_config,
                self.kinds,
                (_ATTN_MOE, _GDP_MOE),
                self.num_experts,
                self.topk,
                layer_ids=self.local_layer_ids,
            )

        attention_layers = [i for i in self.local_layer_ids if self.kinds[i] == _ATTN_MOE]
        if self.mtp_enabled and self.is_last_pp:
            attention_layers.append(self.num_layers)
        self.index = (
            IndexState(
                self.index_topk,
                attention_layers,
                self.num_sms,
                index_dim=self.index_dim,
                batch_invariant=self.batch_invariant,
                nvfp4_kv=self.nvfp4_kv,
                bf16_triton_kv=self.bf16_triton_kv,
                nvfp4_kv_store=self.nvfp4_kv_store,
                nvfp4_sparse_gqa=self.nvfp4_sparse_gqa,
                q_group_size=self.heads_q // self.heads_kv,
                num_kv_heads=self.heads_kv,
                head_dim=self.head_dim,
            )
            if (self.index_topk is not None and attention_layers)
            else None
        )
        self.slices = dict(
            tp_rank=tp_rank, moe_ep_rank=mapping.moe_ep_rank, moe_tp_rank=mapping.moe_tp_rank
        )

        def P(*shape: int, dtype: torch.dtype = dt) -> nn.Parameter:
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        H, f32 = self.hidden, torch.float32
        w = nn.ParameterDict()
        for i in self.local_layer_ids:
            kind = self.kinds[i]
            for conn in _CONNECTIONS[kind]:
                w[f"l{i}_{conn}_read"] = P(self.streams, dtype=f32)
                w[f"l{i}_{conn}_write"] = P(self.streams, dtype=f32)
                w[f"l{i}_{conn}_retain"] = P(self.streams, dtype=f32)
            w[f"l{i}_norm_in"] = P(H)
            if kind in (_GDP, _GDP_MOE):
                self._declare_matrix(w, f"l{i}_gdp_in", (self.gdp_proj, H), P)
                w[f"l{i}_gdp_conv"] = P(self.gdp_conv, self.gdp_kernel)
                w[f"l{i}_gdp_a_log"] = P(self.gdp_heads, dtype=f32)
                w[f"l{i}_gdp_dt_bias"] = P(self.gdp_heads, dtype=f32)
                w[f"l{i}_gdp_norm"] = P(self.gdp_v)
                self._declare_matrix(w, f"l{i}_gdp_out", (H, self.gdp_v), P)
            if kind == _ATTN_MOE:
                self._declare_attention(w, f"l{i}_", P)
            if kind == _MLP:
                self._declare_matrix(w, f"l{i}_up", (self.inter, H), P)
                self._declare_matrix(w, f"l{i}_down", (H, self.inter), P)
            if kind in (_ATTN_MOE, _GDP_MOE):
                w[f"l{i}_shortcut_read"] = P(self.streams, dtype=f32)
                w[f"l{i}_shortcut_norm"] = P(H)
                self._declare_moe(w, f"l{i}_", P)
        if self.mtp_enabled and self.is_last_pp:
            for name in ("enorm", "hnorm", "norm_in", "final_norm"):
                w["mtp_" + name] = P(H)
            self._declare_matrix(w, "mtp_eh", (H, 2 * H), P)
            self._declare_attention(w, "mtp_", P)
            self._declare_moe(w, "mtp_", P)
        if self.is_last_pp:
            w["readout"] = P(self.streams, dtype=f32)
            w["final_norm"] = P(H)
        if self.is_first_pp or (self.mtp_enabled and self.is_last_pp):
            w["embed"] = P(cfg.vocab_size, H)

        self.adapters = nn.ModuleDict()
        if model_config.lora_config is not None:
            for i in self.local_layer_ids:
                kind = self.kinds[i]
                if kind == _ATTN_MOE:
                    slots = {
                        "q": (LoraModuleType.ATTENTION_Q, self.heads_q * self.head_dim),
                        "k": (LoraModuleType.ATTENTION_K, self.heads_kv * self.head_dim),
                        "v": (LoraModuleType.ATTENTION_V, self.heads_kv * self.head_dim),
                        "o": (LoraModuleType.ATTENTION_DENSE, H),
                    }
                elif kind == _MLP:
                    slots = {
                        "up": (LoraModuleType.MLP_H_TO_4H, self.inter),
                        "down": (LoraModuleType.MLP_4H_TO_H, H),
                    }
                else:
                    continue
                group = nn.ModuleDict(
                    {name: LoraLayer([module], [size]) for name, (module, size) in slots.items()}
                )
                group.layer_idx = i
                self.adapters[str(i)] = group

        self.w = w
        self._layers = None
        self._kv_layer = {}
        self._cache_bound = False
        self._bcg_md: Any = None
        self._bcg_live: int = 0
        self._bcg_step: dict[str, Any] | None = None
        self._bcg_plan: IndexPlan | None = None
        self._bcg_gdp_step: GdpStep | None = None
        self._bcg_prepped: bool = False
        self._bcg_ag_state: dict[int, Any] = {}

        def _run_bcg_gdp_inner(li: int, proj: torch.Tensor, out: torch.Tensor) -> None:
            live = self._bcg_live
            if live == 0:
                if out.shape[0]:
                    out.zero_()
                return
            p = self._layers[li]
            out_live = gdp_mixer(
                self,
                p,
                None,
                self._bcg_md,
                p["layer_idx"],
                step=self._bcg_gdp_step,
                projection=proj[:live],
                out_buf=out[:live],
            )
            if out_live.data_ptr() != out[:live].data_ptr():
                out[:live].copy_(out_live)
            if live < out.shape[0]:
                out[live:].zero_()

        def _run_bcg_attn_inner(
            li: int, qkv: torch.Tensor, iq_ik: torch.Tensor | None, out: torch.Tensor
        ) -> None:
            live = self._bcg_live
            if live == 0:
                if out.shape[0]:
                    out.zero_()
                return
            p = self._layers[li]
            i = p["layer_idx"]
            plan = self._bcg_plan
            iq = None
            if plan is not None and iq_ik is not None:
                iq, ik = iq_ik[:live].split(self.index_dim, dim=-1)
                plan.store(i, ik)
            res = self._attend(
                self._kv_layer[i], p, qkv[:live], iq, self._bcg_step, self._bcg_md, plan, i
            )
            out[:live].copy_(res)
            if live < out.shape[0]:
                out[live:].zero_()

        def _run_bcg_gdp_inner_fp8(
            li: int, proj: torch.Tensor, out_aq: torch.Tensor, out_sa: torch.Tensor
        ) -> None:
            live = self._bcg_live
            if live == 0:
                if out_aq.shape[0]:
                    out_aq.zero_()
                    out_sa.zero_()
                return
            p = self._layers[li]
            gdp_mixer(
                self,
                p,
                None,
                self._bcg_md,
                p["layer_idx"],
                step=self._bcg_gdp_step,
                projection=proj[:live],
                out_fp8_buf=(out_aq[:live], out_sa),
            )
            if live < out_aq.shape[0]:
                out_aq[live:].zero_()
                out_sa[:, live:].zero_()

        def _run_bcg_attn_inner_fp8(
            li: int,
            qkv: torch.Tensor,
            iq_ik: torch.Tensor | None,
            out_aq: torch.Tensor,
            out_sa: torch.Tensor,
        ) -> None:
            live = self._bcg_live
            if live == 0:
                if out_aq.shape[0]:
                    out_aq.zero_()
                    out_sa.zero_()
                return
            p = self._layers[li]
            i = p["layer_idx"]
            plan = self._bcg_plan
            iq = None
            if plan is not None and iq_ik is not None:
                iq, ik = iq_ik[:live].split(self.index_dim, dim=-1)
                plan.store(i, ik)
            if (
                plan is not None
                and not self.batch_invariant
                and self._attend is self._attention_bf16_triton
                and live >= 5
            ):
                res = plan.attend_bf16(i, qkv[:live], iq, return_fp8=True)
                if isinstance(res, tuple):
                    r_aq, r_sa = res
                    out_aq[:live].copy_(r_aq)
                    out_sa[:, :live].copy_(r_sa[:, :live])
                else:
                    quant_fp8_1x128_colmajor_into(res, out_aq[:live], out_sa)
            else:
                res = self._attend(
                    self._kv_layer[i], p, qkv[:live], iq, self._bcg_step, self._bcg_md, plan, i
                )
                quant_fp8_1x128_colmajor_into(res, out_aq[:live], out_sa)
            if live < out_aq.shape[0]:
                out_aq[live:].zero_()
                out_sa[:, live:].zero_()

        @eager_on_graph
        def _bcg_gdp_break(li: int, proj: torch.Tensor, out: torch.Tensor) -> None:
            _run_bcg_gdp_inner(li, proj, out)

        @eager_on_graph
        def _bcg_gdp_break_fp8(
            li: int, proj: torch.Tensor, out_aq: torch.Tensor, out_sa: torch.Tensor
        ) -> None:
            _run_bcg_gdp_inner_fp8(li, proj, out_aq, out_sa)

        @eager_on_graph
        def _bcg_attn_break(
            li: int, qkv: torch.Tensor, iq_ik: torch.Tensor | None, out: torch.Tensor
        ) -> None:
            _run_bcg_attn_inner(li, qkv, iq_ik, out)

        @eager_on_graph
        def _bcg_attn_break_fp8(
            li: int,
            qkv: torch.Tensor,
            iq_ik: torch.Tensor | None,
            out_aq: torch.Tensor,
            out_sa: torch.Tensor,
        ) -> None:
            _run_bcg_attn_inner_fp8(li, qkv, iq_ik, out_aq, out_sa)

        @eager_on_graph
        def _bcg_mixer_moe_dep_fork(
            li: int,
            mix_in: torch.Tensor,
            iq_ik: torch.Tensor | None,
            routed_in: torch.Tensor,
            r_xq: torch.Tensor | None,
            r_sx: torch.Tensor | None,
            mix_out: torch.Tensor | None,
            mix_aq: torch.Tensor | None = None,
            mix_sa: torch.Tensor | None = None,
            routed_out: torch.Tensor | None = None,
        ) -> None:
            p = self._layers[li]
            is_attn = p["kind"] == _ATTN_MOE
            r_fp8 = (r_xq, r_sx) if r_xq is not None else None
            with bcg_eager_moe_scope():
                if self._moe_stream is not None:
                    main_s = torch.cuda.current_stream(routed_in.device)
                    moe_s = self._moe_stream
                    self._fork_evs[li].record(main_s)
                    moe_s.wait_event(self._fork_evs[li])
                    with torch.cuda.stream(moe_s):
                        ag_state = self._moe_routed_dep_nccl_ag(
                            p, routed_in, sizes=None, routed_fp8=r_fp8
                        )
                else:
                    ag_state = None
                    self._bcg_ag_state[li] = (routed_in, r_fp8)
                if mix_aq is not None and mix_sa is not None:
                    if is_attn:
                        _run_bcg_attn_inner_fp8(li, mix_in, iq_ik, mix_aq, mix_sa)
                    else:
                        _run_bcg_gdp_inner_fp8(li, mix_in, mix_aq, mix_sa)
                elif is_attn:
                    assert mix_out is not None
                    _run_bcg_attn_inner(li, mix_in, iq_ik, mix_out)
                else:
                    assert mix_out is not None
                    _run_bcg_gdp_inner(li, mix_in, mix_out)
                if self._moe_stream is not None:
                    max_masked_t = 1024 if self.local_experts <= 64 else 512
                    if (
                        routed_out is not None
                        and ag_state[0] in ("fp8_packed", "raw")
                        and ag_state[1].shape[0] <= max_masked_t
                    ):
                        moe_s = self._moe_stream
                        with torch.cuda.stream(moe_s):
                            routed = self._moe_routed_dep_nccl_tail(p, ag_state, sizes=None)
                            routed_out.copy_(routed)
                            self._join_evs[li].record(moe_s)
                    else:
                        self._bcg_ag_state[li] = ag_state

        @eager_on_graph
        def _bcg_moe_dep_tail_join(li: int, routed_out: torch.Tensor) -> None:
            p = self._layers[li]
            state = self._bcg_ag_state.pop(li, None)
            with bcg_eager_moe_scope():
                if self._moe_stream is not None:
                    main_s = torch.cuda.current_stream(routed_out.device)
                    if state is not None:
                        moe_s = self._moe_stream
                        with torch.cuda.stream(moe_s):
                            routed = self._moe_routed_dep_nccl_tail(p, state, sizes=None)
                            routed_out.copy_(routed)
                            self._join_evs[li].record(moe_s)
                    main_s.wait_event(self._join_evs[li])
                else:
                    assert state is not None
                    routed_in, r_fp8 = state
                    routed = self._moe_routed_dep_nccl(
                        p, routed_in, sizes=None, routed_fp8=r_fp8
                    )
                    routed_out.copy_(routed)

        self._bcg_gdp_break = _bcg_gdp_break
        self._bcg_gdp_break_fp8 = _bcg_gdp_break_fp8
        self._bcg_attn_break = _bcg_attn_break
        self._bcg_attn_break_fp8 = _bcg_attn_break_fp8
        self._bcg_mixer_moe_dep_fork = _bcg_mixer_moe_dep_fork
        self._bcg_moe_dep_tail_join = _bcg_moe_dep_tail_join
        self.prefill_target = PrefillTarget(self)
        self.decode_target = DecodeTarget(self)

    def __pp_init__(self) -> None:
        # Pipeline stages are already sliced at construction via local_layer_ids.
        pass

    def _declare_matrix(
        self,
        weights: nn.ParameterDict,
        name: str,
        shape: tuple[int, ...],
        P: Callable[..., nn.Parameter],
    ) -> None:
        weights[name] = P(*shape)

    def _matrix_view(self, name: str) -> Any:
        weight = self.w[name]
        if weight.ndim == 2:
            if (
                (_USE_SM90_BF16_DENSE_GEMM or _USE_SM90_CUTE_BF16_GEMV)
                and not self.batch_invariant
                and weight.dtype == torch.bfloat16
                and weight.shape[0] >= 1024
                and weight.shape[1] >= 1024
                and weight.shape[1] % 128 == 0
                and weight.is_contiguous()
            ):
                return partial(_project_bf16_sm90, weight=weight.t(), weight_nk=weight)
            return bind_projection(weight.t())
        return weight

    def _declare_attention(
        self, w: nn.ParameterDict, prefix: str, P: Callable[..., nn.Parameter]
    ) -> None:
        qkv_rows = (self.heads_q + 2 * self.heads_kv) * self.head_dim
        self._declare_matrix(w, f"{prefix}qkv", (qkv_rows, self.hidden), P)
        self._declare_matrix(w, f"{prefix}o", (self.hidden, self.heads_q * self.head_dim), P)
        if self.index_topk is not None:
            self._declare_matrix(w, f"{prefix}idx", (2 * self.index_dim, self.hidden), P)

    def _declare_moe(
        self, w: nn.ParameterDict, prefix: str, P: Callable[..., nn.Parameter]
    ) -> None:
        """The post-mixer norm, router and latent / shared experts."""
        placement = self.expert_placements.get(prefix)
        slots = placement.slots.local_slots if placement else self.local_experts
        H = self.hidden
        w[f"{prefix}pre_moe_norm"] = P(H)
        self._declare_matrix(w, f"{prefix}router", (self.num_experts, H), P)
        w[f"{prefix}router_bias"] = P(self.num_experts, dtype=torch.float32)
        self._declare_matrix(w, f"{prefix}fc1_latent", (self.latent, H), P)
        w[f"{prefix}fc2_norm"] = P(self.latent)
        self._declare_matrix(w, f"{prefix}fc2_latent", (H, self.latent), P)
        self._declare_matrix(w, f"{prefix}experts_up", (slots, self.expert_inter, self.latent), P)
        self._declare_matrix(w, f"{prefix}experts_down", (slots, self.latent, self.expert_inter), P)
        self._declare_matrix(w, f"{prefix}shared_up", (self.shared_inter, H), P)
        self._declare_matrix(w, f"{prefix}shared_down", (H, self.shared_inter), P)

    def build_layer_views(self) -> None:
        """Build matrix views and FP32 stream factors after loading the parameters."""
        w = self.w
        layers = []
        for i in self.local_layer_ids:
            kind = self.kinds[i]
            p = {"layer_idx": i, "kind": kind, "norm_in": w[f"l{i}_norm_in"]}
            for conn in _CONNECTIONS[kind]:
                p[f"{conn}_read"] = torch.sigmoid(w[f"l{i}_{conn}_read"])
                p[f"{conn}_write"] = 2.0 * torch.sigmoid(w[f"l{i}_{conn}_write"])
                p[f"{conn}_retain"] = 1.0 - self.max_forget * torch.sigmoid(
                    -w[f"l{i}_{conn}_retain"]
                )
            if kind in (_GDP, _GDP_MOE):
                p["gdp_in"] = self._matrix_view(f"l{i}_gdp_in")
                p["gdp_conv"] = w[f"l{i}_gdp_conv"]
                p["gdp_a_log"] = w[f"l{i}_gdp_a_log"]
                p["gdp_dt_bias"] = w[f"l{i}_gdp_dt_bias"]
                p["gdp_norm"] = w[f"l{i}_gdp_norm"]
                p["gdp_out"] = self._matrix_view(f"l{i}_gdp_out")
            if kind == _ATTN_MOE:
                p.update(self._attention_views(f"l{i}_"))
            if kind == _MLP:
                p["up"] = self._matrix_view(f"l{i}_up")
                p["down"] = self._matrix_view(f"l{i}_down")
            if kind in (_ATTN_MOE, _GDP_MOE):
                p["shortcut_read"] = torch.sigmoid(w[f"l{i}_shortcut_read"])
                p["shortcut_norm"] = w[f"l{i}_shortcut_norm"]
                p.update(self._moe_views(f"l{i}_"))
            layers.append(p)
        self._layers = layers
        self._readout = torch.sigmoid(w["readout"]) if self.is_last_pp else None
        if self.mtp_enabled and self.is_last_pp:
            self.mtp = {
                name: w["mtp_" + name] for name in ("enorm", "hnorm", "norm_in", "final_norm")
            }
            self.mtp["eh"] = self._matrix_view("mtp_eh")
            self.mtp.update(self._attention_views("mtp_"))
            self.mtp.update(self._moe_views("mtp_"))
        if not self.batch_invariant:
            dev = next(iter(w.values())).device
            if dev.type == "cuda":
                if _USE_SM90_LAMPORT and self.attn_dp and self._dep_lam is None and self.dp_size in (2, 4, 8):
                    total_hbm = torch.cuda.get_device_properties(dev).total_memory
                    if total_hbm >= 100 * (1 << 30):
                        # H200 (141 GiB): cover full MNT=4096 ragged mixed_ctx with zero NCCL
                        dep_max_rows = 4096
                    else:
                        # H100 (80 GiB): conserve KV cache HBM
                        dep_max_rows = 1024 if self.dp_size <= 4 else 512
                    self._dep_lam = build_dep_lamport_sm90(
                        self._mapping,
                        self.latent,
                        self.topk,
                        max_rows=dep_max_rows,
                        device=dev,
                    )
                if (
                    _USE_SM90_LAMPORT
                    and not self.attn_dp
                    and not self.deterministic_allreduce
                    and self._tp_lam is None
                    and self.tp_size in (2, 4, 8)
                ):
                    self._tp_lam = build_tp_lamport_ar_sm90(
                        self._mapping,
                        max_words=96 * max(self.hidden, self.latent),
                        device=dev,
                    )
                if _USE_SM90_MOE_OVERLAP and self._moe_stream is None and len(self._layers) > 0:
                    self._moe_stream = torch.cuda.Stream(device=dev, priority=-1)
                    from .ops.gemm.bf16_dense_gemm_sm90 import register_bf16_fsk_side_stream
                    from .ops.gemm.mxfp8_sm90 import register_dense128_side_stream

                    register_dense128_side_stream(self._moe_stream)
                    register_bf16_fsk_side_stream(self._moe_stream)
                    self._fork_evs = [torch.cuda.Event() for _ in range(len(self._layers))]
                    self._join_evs = [torch.cuda.Event() for _ in range(len(self._layers))]
                    self._mtp_fork_ev = torch.cuda.Event()
                    self._mtp_join_ev = torch.cuda.Event()
                    logger.info(
                        f"Nemotron Shortcut SM90 dual-stream MoE/mixer overlap active "
                        f"(layers={len(self._layers)}, attn_dp={self.attn_dp})"
                    )
                try:
                    from .ops.gemm.mxfp8_cute_sm90 import warmup_cute_dense_gemv_sm90

                    # Pre-warm only the exact dense K-dims present in this layout (cuts startup by ~3 min).
                    k_dims = {self.hidden}
                    bf16_shapes: set[tuple[int, int]] = set()
                    has_128_dense = False
                    layer_dicts = list(self._layers)
                    if hasattr(self, "mtp") and isinstance(self.mtp, dict):
                        layer_dicts.append(self.mtp)
                    for p in layer_dicts:
                        for kname in ("shared_up", "shared_down", "gdp_in", "gdp_out", "up", "down"):
                            v = p.get(kname)
                            obj = getattr(v, "__self__", None)
                            wt = getattr(obj, "weight", None)
                            bs = getattr(obj, "block_scales", None)
                            if bs is not None and bs.dtype == torch.float32:
                                has_128_dense = True
                            if wt is not None and wt.ndim == 2 and wt.shape[1] >= 1024 and wt.shape[1] % 128 == 0:
                                k_dims.add(int(wt.shape[1]))
                        for kname in ("eh", "qkv", "o", "fc1_latent", "fc2_latent"):
                            v = p.get(kname)
                            wnk = v.keywords.get("weight_nk") if isinstance(v, partial) else None
                            if isinstance(wnk, torch.Tensor) and wnk.ndim == 2 and wnk.shape[1] >= 512 and wnk.shape[1] % 128 == 0 and wnk.shape[0] >= 512:
                                bf16_shapes.add((int(wnk.shape[0]), int(wnk.shape[1])))
                    # Also pre-warm LMHead CuTe BF16 GEMV (N >= 16384, K = hidden)
                    bf16_shapes.add((32784, self.hidden))
                    warmup_cute_dense_gemv_sm90(
                        tuple(sorted(k_dims)),
                        moe_latent=self.latent,
                        moe_inter=self.expert_inter,
                        moe_topk=self.topk,
                        moe_clamp=self.clamp,
                        bf16_shapes=tuple(sorted(bf16_shapes)) if _USE_SM90_CUTE_BF16_GEMV else (),
                        use_128_dense=has_128_dense,
                    )
                    from .ops.cute_sm90 import warmup_cute_ops_sm90
                    from .ops.gemm.mxfp8_deepgemm_moe_sm90 import _supports_contig_neg1
                    from .ops.ssm.gdp_cute_sm90 import warmup_cute_gdp_sm90

                    _supports_contig_neg1(dev)
                    warmup_cute_gdp_sm90(
                        m=self.m,
                        h=self.gdp_heads,
                        dv=self.gdp_dv,
                        dk=self.gdp_dk,
                    )
                    warmup_cute_ops_sm90(
                        gdp_heads=self.gdp_heads,
                        gdp_dv=self.gdp_dv,
                        eps=self.gdp_eps,
                        e_loc=self.local_experts,
                        moe_inter=self.expert_inter,
                        moe_clamp=self.clamp,
                    )
                    if self._dep_lam is not None:
                        from .ops.moe.tp_nvls_sm90 import (
                            warmup_dep_nvls_ag_sm90,
                            warmup_dep_nvls_rs_sm90,
                        )

                        if self._dep_lam.ag_nvls is not None:
                            warmup_dep_nvls_ag_sm90(self._dep_lam.ag_nvls)
                        if self._dep_lam.rs_nvls is not None:
                            warmup_dep_nvls_rs_sm90(self._dep_lam.rs_nvls)
                except Exception:
                    pass

    def _attention_views(self, prefix: str) -> dict:
        views = {"qkv": self._matrix_view(f"{prefix}qkv"), "o": self._matrix_view(f"{prefix}o")}
        if self.index_topk is not None:
            views["idx"] = self._matrix_view(f"{prefix}idx")
        return views

    def _moe_views(self, prefix: str) -> dict:
        w = self.w
        views = {"pre_moe_norm": w[f"{prefix}pre_moe_norm"]}
        views["placement"] = self.expert_placements.get(prefix)
        for name in (
            "router",
            "fc1_latent",
            "fc2_latent",
            "shared_up",
            "shared_down",
            "experts_up",
            "experts_down",
        ):
            views[name] = self._matrix_view(f"{prefix}{name}")
        for name in ("router_bias", "fc2_norm"):
            views[name] = w[f"{prefix}{name}"]
        views["router_t"] = w[f"{prefix}router"].t()
        # Some checkpoints keep the repeated prediction layer's experts in BF16.
        views["expert_op"] = (
            (grouped_experts if self.batch_invariant else self._bf16_grouped_experts)
            if isinstance(views["experts_up"], torch.Tensor)
            else self._grouped_experts
        )
        return views

    def _bind_cache_layout(self, md: Any) -> None:
        """Record where each attention block's KV lives in the pool, once.

        The hybrid cache manager is built after the model, so the layer
        offsets are first readable on the first forward; they are fixed for
        the engine's life. It also has to be the hybrid manager at all: a
        manager without per-layer recurrent state means the engine did not
        treat this checkpoint as a hybrid linear-attention model.
        """
        manager = md.kv_cache_manager
        assert hasattr(manager, "mamba_layer_cache"), (
            f"{type(manager).__name__} holds no recurrent state; the engine did "
            "not treat this checkpoint as a hybrid linear-attention model"
        )
        kv_layer = {
            i: manager.layer_offsets[i] for i in self.local_layer_ids if self.kinds[i] == _ATTN_MOE
        }
        # Every attention block is full (no window), so all of them address one
        # pool; the rows of GDP and MLP blocks are the manager's business.
        mapping = md.host_kv_cache_pool_mapping.tolist()
        pools = {mapping[local][0] for local in kv_layer.values()}
        assert len(pools) <= 1, f"one attention window class expected; pool ids {sorted(pools)}"
        self._kv_layer = kv_layer
        if self.index is not None:
            self.index.bind(md, next(iter(self.w.values())).device)
        if self.has_gdp and not self.batch_invariant and not torch.cuda.is_current_stream_capturing():
            gdp_layers = [i for i in self.local_layer_ids if self.kinds[i] == _GDP_MOE]
            if gdp_layers:
                from .ops.ssm.gdp_sm90 import warm_chunked_gdp_sm90

                pool = manager.mamba_layer_cache(gdp_layers[0]).temporal
                warm_chunked_gdp_sm90(
                    self.gdp_heads,
                    self.m,
                    self.gdp_dk,
                    self.gdp_dv,
                    pool.dtype,
                    pool.device,
                )
                if pool.dtype == torch.float16:
                    from .ops.ssm.gdp_cute_sm90 import warmup_cute_gdp_sm90

                    warmup_cute_gdp_sm90(
                        m=self.m,
                        h=self.gdp_heads,
                        dv=self.gdp_dv,
                        dk=self.gdp_dk,
                        state_fp16=True,
                    )
        self._cache_bound = True

    @staticmethod
    def _project(
        x: torch.Tensor, weight: Any, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[1]), dtype=out_dtype or x.dtype)
        return cublas_mm(x, weight, out_dtype=out_dtype)

    @staticmethod
    def _direct_rows(
        op: Callable[..., torch.Tensor], x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        return op(x, *args, **kwargs)

    @staticmethod
    def _fixed_rows(
        op: Callable[..., torch.Tensor], x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return op(x, *args, **kwargs)
        # GEMM and RMS reductions both change their reduction tree with M.
        # Keep their launch shape identical for single and co-batched tokens.
        rows_per_launch = 128
        outputs = []
        for chunk in x.split(rows_per_launch):
            count = chunk.shape[0]
            if count < rows_per_launch:
                chunk = nn.functional.pad(chunk, (0, 0, 0, rows_per_launch - count))
            outputs.append(op(chunk.contiguous(), *args, **kwargs)[:count])
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def mm(
        self, x: torch.Tensor, weight: Any, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return self._apply_rows(weight, x, out_dtype=out_dtype)

    def mm_fp8(self, fp8: tuple[torch.Tensor, torch.Tensor], weight: Any) -> torch.Tensor:
        return _apply_prequant_fp8(fp8, weight)

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not self.batch_invariant:
            res = fused_rmsnorm_sm90(x, weight, self.eps, round_input_bf16=(x.dtype == torch.float32))
            if res is not None:
                return res
        return self._apply_rows(rms_norm, x.to(weight.dtype) if x.dtype != weight.dtype else x, weight, self.eps)

    def _norm_mm_fp8(self, x: torch.Tensor, norm_w: torch.Tensor, proj_w: Any) -> torch.Tensor:
        if (
            _USE_SM90_PREQUANT_FP8
            and not self.batch_invariant
            and x.shape[0] >= 5
            and _supports_prequant_fp8(proj_w)
        ):
            fp8 = fused_rmsnorm_fp8_sm90(
                x, norm_w, self.eps, round_input_bf16=(x.dtype == torch.float32)
            )
            if fp8 is not None:
                return _apply_prequant_fp8(fp8, proj_w)
        return self.mm(self._norm(x, norm_w), proj_w)

    _grouped_experts = staticmethod(grouped_experts)
    _bf16_grouped_experts = staticmethod(grouped_experts)

    @staticmethod
    def _identity_reduce(x: torch.Tensor) -> torch.Tensor:
        return x

    def _deterministic_reduce(self, x: torch.Tensor) -> torch.Tensor:
        # Fixed rank order preserves each row's reduction tree across batch sizes.
        gathered = allgather(x.contiguous(), None, self.tp_group, self.process_group)
        ranks = gathered.view(self.tp_size, *x.shape)
        total = ranks[0].float()
        for contribution in ranks[1:]:
            total = total + contribution.float()
        return total.to(x.dtype)

    def _allreduce(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._tp_lam is not None
            and x.ndim == 2
            and 0 < x.shape[0] <= 64
            and x.dtype in (torch.bfloat16, torch.float32)
        ):
            n_words = x.numel() // 2 if x.dtype == torch.bfloat16 else x.numel()
            if self._tp_lam.fits(n_words):
                return tp_lamport_allreduce_sm90(x, self._tp_lam)
        return allreduce(
            x.contiguous(),
            residual=None,
            norm_weight=None,
            scale=None,
            bias=None,
            op=int(AllReduceFusionOp.NONE),
            eps=0.0,
            trigger_completion_at_end=False,
            **self.allreduce_args,
        )

    def _adapted_mm(
        self,
        x: torch.Tensor,
        weight: Any,
        name: str,
        layer: int | None,
        lora_params: Any,
    ) -> torch.Tensor:
        if not lora_params:
            return self.mm(x, weight)
        return LoraLayer.forward_with_base(
            lambda: self.mm(x, weight), (self.adapters[str(layer)][name],), x, lora_params, layer
        )

    def attention(
        self,
        local_layer: int,
        p: dict[str, Any],
        x: torch.Tensor | None,
        step: dict[str, Any],
        md: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        plan: Any = None,
        layer: int | None = None,
        lora_params: Any = None,
        *,
        x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        pick_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Store every index key and use the selected causal keys on sparse steps."""
        if x_fp8 is not None and not lora_params and _supports_prequant_fp8(p["qkv"]):
            qkv = _apply_prequant_fp8(x_fp8, p["qkv"])
        else:
            qkv = self.mm(x, p["qkv"])
        if lora_params:
            adapters = self.adapters[str(layer)]
            start = 0
            for name in ("q", "k", "v"):
                adapter = adapters[name]
                width = adapter.output_hidden_sizes[0]
                delta = adapter(x, lora_params, layer)
                if delta is not None:
                    qkv[:, start : start + width].add_(delta)
                start += width
        iq = None
        if plan is not None:
            if x_fp8 is not None and _supports_prequant_fp8(p["idx"]):
                iq, ik = _apply_prequant_fp8(x_fp8, p["idx"]).split(self.index_dim, dim=-1)
            else:
                iq, ik = self.mm(x, p["idx"]).split(self.index_dim, dim=-1)
            plan.store(layer, ik)
        out_rows = qkv.shape[0] if pick_rows is None else pick_rows.shape[0]
        if (
            plan is not None
            and not lora_params
            and not self.batch_invariant
            and self._attend is self._attention_bf16_triton
            and out_rows >= 5
            and _supports_prequant_fp8(p["o"])
        ):
            out = plan.attend_bf16(layer, qkv, iq, return_fp8=True, pick_rows=pick_rows)
            if isinstance(out, tuple):
                return tp_reduce(_apply_prequant_fp8(out, p["o"]))
            return tp_reduce(self._adapted_mm(out, p["o"], "o", layer, lora_params))
        if (
            pick_rows is not None
            and plan is not None
            and not self.batch_invariant
            and self._attend is self._attention_bf16_triton
        ):
            out = plan.attend_bf16(layer, qkv, iq, return_fp8=False, pick_rows=pick_rows)
            return tp_reduce(self._adapted_mm(out, p["o"], "o", layer, lora_params))
        out = self._attend(local_layer, p, qkv, iq, step, md, plan, layer)
        if pick_rows is not None:
            out = out.index_select(0, pick_rows)
        return tp_reduce(self._adapted_mm(out, p["o"], "o", layer, lora_params))

    @staticmethod
    def _attention_nvfp4(
        local_layer: int,
        p: dict[str, Any],
        qkv: torch.Tensor,
        iq: torch.Tensor | None,
        step: dict[str, Any],
        md: Any,
        plan: IndexPlan,
        layer: int,
    ) -> torch.Tensor:
        return plan.attend_nvfp4(layer, qkv, iq, p["kv_scales"], p["inv_kv_scales"])

    @staticmethod
    def _attention_bf16_triton(
        local_layer: int,
        p: dict[str, Any],
        qkv: torch.Tensor,
        iq: torch.Tensor | None,
        step: dict[str, Any],
        md: Any,
        plan: IndexPlan | None,
        layer: int,
    ) -> torch.Tensor:
        assert plan is not None, "SM90 BF16 sparse attention requires an IndexPlan"
        return plan.attend_bf16(layer, qkv, iq)

    def _attention_bf16(
        self,
        local_layer: int,
        p: dict[str, Any],
        qkv: torch.Tensor,
        iq: torch.Tensor | None,
        step: dict[str, Any],
        md: Any,
        plan: IndexPlan | None,
        layer: int,
    ) -> torch.Tensor:
        out = torch.empty(
            qkv.shape[0], self.heads_q * self.head_dim, dtype=qkv.dtype, device=qkv.device
        )
        args = dict(
            local_layer_idx=local_layer,
            num_heads=self.heads_q,
            num_kv_heads=self.heads_kv,
            head_size=self.head_dim,
            attention_window_size=md.max_seq_len,
            **step,
            **_CALL_CONSTANTS,
        )
        if plan is not None and plan.sparse:
            plan.attend(qkv, out, plan.select(layer, iq), args)
        else:
            thop_attention(q=qkv, output=out, **args)
        return out

    def _mlp(
        self,
        x: torch.Tensor | None,
        up: Any,
        down: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        layer: int | None = None,
        lora_params: Any = None,
        *,
        x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if x_fp8 is not None and not lora_params and not self.batch_invariant and _supports_prequant_fp8(up):
            up_out = _apply_prequant_fp8(x_fp8, up)
        else:
            up_out = self._adapted_mm(x, up, "up", layer, lora_params)
        if (
            _USE_SM90_PREQUANT_FP8
            and not self.batch_invariant
            and not lora_params
            and up_out.shape[0] >= 5
            and _supports_prequant_fp8(down)
        ):
            h_fp8 = fused_clamped_relu2_fp8_sm90(up_out, self.clamp)
            if h_fp8 is not None:
                return tp_reduce(_apply_prequant_fp8(h_fp8, down))
        h = clamped_relu2(up_out, self.clamp) if self.batch_invariant else fused_clamped_relu2(up_out, self.clamp)
        return tp_reduce(self._adapted_mm(h, down, "down", layer, lora_params))

    def _dp_sizes(self, all_rank_num_tokens: Sequence[int], rows: int) -> list[int] | None:
        """Per-rank token counts for the attention-DP exchange, or None when
        uniform. The engine publishes them as host ints identical on every
        rank; a decode graph is captured and replayed at one batch size on
        every rank, so the ragged form never reaches a capture."""
        sizes = [int(n) for n in all_rank_num_tokens]
        assert len(sizes) == self.dp_size and sizes[self.dp_rank] == rows, (
            f"rank {self.dp_rank} holds {rows} rows; all_rank_num_tokens says {sizes}"
        )
        return None if len(set(sizes)) == 1 else sizes

    def _route_and_latent(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        routed_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        routed_sel = (
            None
            if self.batch_invariant
            else fused_router(routed_in, p["router_t"], p["router_bias"], self.topk, self.routed_scale)
        )
        if routed_sel is not None:
            weights, ids = routed_sel
        else:
            logits = self.mm(routed_in, p["router"], out_dtype=torch.float32)
            weights, ids = routing_weights(logits, p["router_bias"], self.topk, self.routed_scale)
        if routed_fp8 is not None and _supports_prequant_fp8(p["fc1_latent"]):
            latent = _apply_prequant_fp8(routed_fp8, p["fc1_latent"])
        else:
            latent = self.mm(routed_in, p["fc1_latent"])
        return latent, ids, weights

    def _tp_ar_norm_mm(
        self,
        mixed_local: torch.Tensor,
        norm_w: torch.Tensor,
        proj_w: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if (
            self._tp_lam is not None
            and not self.batch_invariant
            and mixed_local.dtype == torch.float32
            and 0 < mixed_local.shape[0] <= 96
            and self._tp_lam.fits(mixed_local.numel())
        ):
            if (
                _USE_SM90_COMM_FP8
                and _USE_SM90_PREQUANT_FP8
                and mixed_local.shape[0] >= 5
                and _supports_prequant_fp8(proj_w)
            ):
                fp8 = tp_lamport_ar_rmsnorm_fp8_sm90(mixed_local, norm_w, self.eps, self._tp_lam)
                if fp8 is not None:
                    return _apply_prequant_fp8(fp8, proj_w)
            normed = tp_lamport_ar_rmsnorm_sm90(mixed_local, norm_w, self.eps, self._tp_lam)
            return self.mm(normed, proj_w)
        return self._norm_mm_fp8(tp_reduce(mixed_local), norm_w, proj_w)

    def _moe_routed_dep_lamport(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        sizes: Sequence[int] | None = None,
        *,
        overlapped: bool = False,
        routed_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Full routed branch on uniform or ragged DEP using NVLS/Lamport AG + fused RS+RMSNorm."""
        my_rows = routed_in.shape[0]
        if my_rows > 0:
            latent, ids, weights = self._route_and_latent(p, routed_in, routed_fp8=routed_fp8)
        else:
            dev = routed_in.device
            latent = routed_in.new_empty((0, self.latent))
            ids = torch.empty((0, self.topk), dtype=torch.int32, device=dev)
            weights = torch.empty((0, self.topk), dtype=torch.float32, device=dev)
        total_m = (my_rows * self._dep_lam.world) if sizes is None else sum(sizes)
        my_off = (
            my_rows * self._dep_lam.rank
            if sizes is None
            else sum(int(x) for x in sizes[: self._dep_lam.rank])
        )
        rs_nvls = self._dep_lam.rs_nvls
        use_rs_nvls = (
            rs_nvls is not None
            and not self.batch_invariant
            and rs_nvls.fits_total(total_m)
            and p["fc2_norm"].dtype == torch.bfloat16
            and bool(getattr(p["expert_op"], "_accepts_out", False))
        )
        use_ag_fp8 = (
            _USE_SM90_COMM_FP8
            and not self.batch_invariant
            and total_m >= 17
            and (self.latent % 128 == 0)
            and (
                self._dep_lam.ag_nvls is not None
                or (self.latent & (self.latent - 1)) == 0
            )
            and bool(getattr(p["expert_op"], "_accepts_x_fp8", False))
        )
        rs_slot = -1
        rs_uc_out = None
        if use_ag_fp8:
            if sizes is None:
                x_fp8, ids, weights = dep_lamport_allgather_fp8_sm90(
                    latent, ids, weights, self._dep_lam, overlapped=overlapped
                )
            else:
                x_fp8, ids, weights = dep_lamport_allgather_ragged_fp8_sm90(
                    latent, ids, weights, sizes, self._dep_lam, overlapped=overlapped
                )
            if use_rs_nvls:
                rs_slot, rs_uc_out = rs_nvls.acquire_slot(total_m)
            with eplb_call(p.get("placement"), ids) as (slot_ids, _):
                use_bf16_wire_out = (
                    not self.batch_invariant
                    and (self.latent % 2 == 0)
                    and bool(getattr(p["expert_op"], "_accepts_out_dtype", False))
                )
                if rs_uc_out is not None:
                    mixed = p["expert_op"](
                        None,
                        slot_ids,
                        weights,
                        p["experts_up"],
                        p["experts_down"],
                        self.moe_ep_rank,
                        self.clamp,
                        x_fp8=x_fp8,
                        out_dtype=torch.bfloat16,
                        out=rs_uc_out,
                    )
                    if mixed.data_ptr() != rs_uc_out.data_ptr():
                        rs_uc_out.copy_(mixed)
                elif use_bf16_wire_out:
                    mixed = p["expert_op"](
                        None,
                        slot_ids,
                        weights,
                        p["experts_up"],
                        p["experts_down"],
                        self.moe_ep_rank,
                        self.clamp,
                        x_fp8=x_fp8,
                        out_dtype=torch.bfloat16,
                    )
                else:
                    mixed = p["expert_op"](
                        None,
                        slot_ids,
                        weights,
                        p["experts_up"],
                        p["experts_down"],
                        self.moe_ep_rank,
                        self.clamp,
                        x_fp8=x_fp8,
                    )
        else:
            if sizes is None:
                latent, ids, weights = dep_lamport_allgather_sm90(
                    latent, ids, weights, self._dep_lam, overlapped=overlapped
                )
            else:
                latent, ids, weights = dep_lamport_allgather_ragged_sm90(
                    latent, ids, weights, sizes, self._dep_lam, overlapped=overlapped
                )
            if use_rs_nvls:
                rs_slot, rs_uc_out = rs_nvls.acquire_slot(total_m)
            with eplb_call(p.get("placement"), ids) as (slot_ids, _):
                use_bf16_wire_out = (
                    not self.batch_invariant
                    and (self.latent % 2 == 0)
                    and bool(getattr(p["expert_op"], "_accepts_out_dtype", False))
                )
                if rs_uc_out is not None:
                    mixed = p["expert_op"](
                        latent,
                        slot_ids,
                        weights,
                        p["experts_up"],
                        p["experts_down"],
                        self.moe_ep_rank,
                        self.clamp,
                        out_dtype=torch.bfloat16,
                        out=rs_uc_out,
                    )
                    if mixed.data_ptr() != rs_uc_out.data_ptr():
                        rs_uc_out.copy_(mixed)
                elif use_bf16_wire_out:
                    mixed = p["expert_op"](
                        latent,
                        slot_ids,
                        weights,
                        p["experts_up"],
                        p["experts_down"],
                        self.moe_ep_rank,
                        self.clamp,
                        out_dtype=torch.bfloat16,
                    )
                else:
                    mixed = p["expert_op"](
                        latent,
                        slot_ids,
                        weights,
                        p["experts_up"],
                        p["experts_down"],
                        self.moe_ep_rank,
                        self.clamp,
                    )
        use_rs_fp8 = (
            _USE_SM90_COMM_FP8
            and _USE_SM90_PREQUANT_FP8
            and not self.batch_invariant
            and my_rows >= 5
            and (self.latent % 128 == 0)
            and _supports_prequant_fp8(p["fc2_latent"])
        )
        if rs_uc_out is not None:
            from .ops.moe.tp_nvls_sm90 import dep_nvls_rs_rmsnorm_sm90

            normed = dep_nvls_rs_rmsnorm_sm90(
                p["fc2_norm"],
                self.eps,
                rs_nvls,
                slot=rs_slot,
                my_off=my_off,
                my_rows=my_rows,
                overlapped=overlapped,
                return_fp8=use_rs_fp8,
            )
        elif sizes is None:
            normed = dep_lamport_reducescatter_rmsnorm_sm90(
                mixed,
                p["fc2_norm"],
                self.eps,
                self._dep_lam,
                overlapped=overlapped,
                return_fp8=use_rs_fp8,
            )
        else:
            normed = dep_lamport_reducescatter_rmsnorm_ragged_sm90(
                mixed,
                p["fc2_norm"],
                self.eps,
                sizes,
                self._dep_lam,
                overlapped=overlapped,
                return_fp8=use_rs_fp8,
            )
        if use_rs_fp8 and isinstance(normed, tuple):
            return _apply_prequant_fp8(normed, p["fc2_latent"])
        return self.mm(normed, p["fc2_latent"])

    def _moe_routed_dep_lamport_ag(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        sizes: Sequence[int] | None = None,
        *,
        overlapped: bool = False,
        routed_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[Any, ...]:
        """Async NVLS/Lamport AG + contig precount prologue (zero host sync for 2-stream MIXED_CTX overlap)."""
        my_rows = routed_in.shape[0]
        if my_rows > 0:
            latent, ids, weights = self._route_and_latent(p, routed_in, routed_fp8=routed_fp8)
        else:
            dev = routed_in.device
            latent = routed_in.new_empty((0, self.latent))
            ids = torch.empty((0, self.topk), dtype=torch.int32, device=dev)
            weights = torch.empty((0, self.topk), dtype=torch.float32, device=dev)
        total_m = (my_rows * self._dep_lam.world) if sizes is None else sum(sizes)
        my_off = (
            my_rows * self._dep_lam.rank
            if sizes is None
            else sum(int(x) for x in sizes[: self._dep_lam.rank])
        )
        use_ag_fp8 = (
            _USE_SM90_COMM_FP8
            and not self.batch_invariant
            and total_m >= 17
            and (self.latent % 128 == 0)
            and (
                self._dep_lam.ag_nvls is not None
                or (self.latent & (self.latent - 1)) == 0
            )
            and bool(getattr(p["expert_op"], "_accepts_x_fp8", False))
        )
        if use_ag_fp8:
            if sizes is None:
                x_in, ids, weights = dep_lamport_allgather_fp8_sm90(
                    latent, ids, weights, self._dep_lam, overlapped=overlapped
                )
            else:
                x_in, ids, weights = dep_lamport_allgather_ragged_fp8_sm90(
                    latent, ids, weights, sizes, self._dep_lam, overlapped=overlapped
                )
        else:
            if sizes is None:
                x_in, ids, weights = dep_lamport_allgather_sm90(
                    latent, ids, weights, self._dep_lam, overlapped=overlapped
                )
            else:
                x_in, ids, weights = dep_lamport_allgather_ragged_sm90(
                    latent, ids, weights, sizes, self._dep_lam, overlapped=overlapped
                )
        precount = None
        if (
            p.get("placement") is None
            and not self.batch_invariant
            and bool(getattr(p["expert_op"], "_accepts_precount", False))
            and (2560 if self.local_experts <= 64 else 512) < total_m <= 65536
        ):
            precount = precount_contig_sm90(ids, self.local_experts, self.moe_ep_rank)
        return (use_ag_fp8, x_in, ids, weights, my_rows, my_off, total_m, precount)

    def _moe_routed_dep_lamport_tail(
        self,
        p: Mapping[str, Any],
        lam_state: tuple[Any, ...],
        sizes: Sequence[int] | None = None,
        *,
        overlapped: bool = False,
    ) -> torch.Tensor:
        """EP routed MoE + fused NVLS/Lamport RS+RMSNorm epilogue paired with _moe_routed_dep_lamport_ag."""
        use_ag_fp8, x_in, ids, weights, my_rows, my_off, total_m, precount = lam_state
        rs_nvls = self._dep_lam.rs_nvls
        use_rs_nvls = (
            rs_nvls is not None
            and not self.batch_invariant
            and rs_nvls.fits_total(total_m)
            and p["fc2_norm"].dtype == torch.bfloat16
            and bool(getattr(p["expert_op"], "_accepts_out", False))
        )
        rs_slot, rs_uc_out = rs_nvls.acquire_slot(total_m) if use_rs_nvls else (-1, None)
        use_bf16_wire_out = (
            not self.batch_invariant
            and (self.latent % 2 == 0)
            and bool(getattr(p["expert_op"], "_accepts_out_dtype", False))
        )
        kw: dict[str, Any] = {}
        if use_ag_fp8:
            kw["x_fp8"] = x_in
        if precount is not None and bool(getattr(p["expert_op"], "_accepts_precount", False)):
            kw["precount"] = precount
        if rs_uc_out is not None:
            kw["out_dtype"] = torch.bfloat16
            kw["out"] = rs_uc_out
        elif use_bf16_wire_out:
            kw["out_dtype"] = torch.bfloat16
        with eplb_call(p.get("placement"), ids) as (slot_ids, _):
            mixed = p["expert_op"](
                None if use_ag_fp8 else x_in,
                slot_ids,
                weights,
                p["experts_up"],
                p["experts_down"],
                self.moe_ep_rank,
                self.clamp,
                **kw,
            )
            if rs_uc_out is not None and mixed.data_ptr() != rs_uc_out.data_ptr():
                rs_uc_out.copy_(mixed)
        use_rs_fp8 = (
            _USE_SM90_COMM_FP8
            and _USE_SM90_PREQUANT_FP8
            and not self.batch_invariant
            and my_rows >= 5
            and (self.latent % 128 == 0)
            and _supports_prequant_fp8(p["fc2_latent"])
        )
        if rs_uc_out is not None:
            from .ops.moe.tp_nvls_sm90 import dep_nvls_rs_rmsnorm_sm90

            normed = dep_nvls_rs_rmsnorm_sm90(
                p["fc2_norm"],
                self.eps,
                rs_nvls,
                slot=rs_slot,
                my_off=my_off,
                my_rows=my_rows,
                overlapped=overlapped,
                return_fp8=use_rs_fp8,
            )
        elif sizes is None:
            normed = dep_lamport_reducescatter_rmsnorm_sm90(
                mixed,
                p["fc2_norm"],
                self.eps,
                self._dep_lam,
                overlapped=overlapped,
                return_fp8=use_rs_fp8,
            )
        else:
            normed = dep_lamport_reducescatter_rmsnorm_ragged_sm90(
                mixed,
                p["fc2_norm"],
                self.eps,
                sizes,
                self._dep_lam,
                overlapped=overlapped,
                return_fp8=use_rs_fp8,
            )
        if use_rs_fp8 and isinstance(normed, tuple):
            return _apply_prequant_fp8(normed, p["fc2_latent"])
        return self.mm(normed, p["fc2_latent"])

    def _moe_routed_dep_nccl_ag(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        sizes: Sequence[int] | None = None,
        *,
        routed_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[Any, ...]:
        """Async NCCL AllGather + contig precount prologue for DEP routed branch."""
        latent, ids, weights = self._route_and_latent(p, routed_in, routed_fp8=routed_fp8)
        can_precount = (
            p.get("placement") is None
            and not self.batch_invariant
            and bool(getattr(p["expert_op"], "_accepts_precount", False))
            and not torch.cuda.is_current_stream_capturing()
        )
        masked_max_t = 2560 if self.local_experts <= 64 else 512
        if (
            _USE_SM90_NCCL_FP8_AG
            and not self.batch_invariant
            and bool(getattr(p["expert_op"], "_accepts_x_fp8", False))
            and latent.dtype == torch.bfloat16
            and (latent.shape[1] % 128) == 0
            and ids.dtype == torch.int32
            and weights.dtype in (torch.bfloat16, torch.float32)
        ):
            packed = pack_routed_ag_fp8_sm90(latent, ids, weights)
            packed_ag = allgather(packed, sizes, self.tp_group, self.process_group)
            if can_precount and masked_max_t < packed_ag.shape[0] <= 65536:
                x_fp8, ids_ag, weights_ag = unpack_routed_ag_fp8_sm90(
                    packed_ag, latent.shape[1], ids.shape[1], weights.dtype
                )
                precount = precount_contig_sm90(ids_ag, self.local_experts, self.moe_ep_rank)
                return ("fp8_unpacked", x_fp8, ids_ag, weights_ag, precount)
            return ("fp8_packed", packed_ag, latent.shape[1], ids.shape[1], weights.dtype)
        lat_ag = allgather(latent, sizes, self.tp_group, self.process_group)
        ids_ag = allgather(ids, sizes, self.tp_group, self.process_group)
        w_ag = allgather(weights, sizes, self.tp_group, self.process_group)
        precount = (
            precount_contig_sm90(ids_ag, self.local_experts, self.moe_ep_rank)
            if (can_precount and masked_max_t < ids_ag.shape[0] <= 65536)
            else None
        )
        return ("raw", lat_ag, ids_ag, w_ag, precount)

    def _moe_routed_dep_nccl_tail(
        self,
        p: Mapping[str, Any],
        ag_state: tuple[Any, ...],
        sizes: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """EP routed MoE + zero-copy NVLS-RS (or BF16 NCCL RS) + fused RMSNorm+FP8 fc2_latent."""
        use_bf16_out = (not self.batch_invariant) and bool(
            getattr(p["expert_op"], "_accepts_out_dtype", False)
        )
        rs_nvls = self._dep_lam.rs_nvls if self._dep_lam is not None else None
        precount = None
        if ag_state[0] in ("fp8_packed", "fp8_unpacked"):
            if ag_state[0] == "fp8_packed":
                _, packed_ag, K, topk, w_dtype = ag_state
                x_fp8, ids, weights = unpack_routed_ag_fp8_sm90(packed_ag, K, topk, w_dtype)
            else:
                _, x_fp8, ids, weights, precount = ag_state
            total_m = ids.shape[0]
            use_rs_nvls = (
                rs_nvls is not None
                and not self.batch_invariant
                and rs_nvls.fits_total(total_m)
                and p["fc2_norm"].dtype == torch.bfloat16
                and bool(getattr(p["expert_op"], "_accepts_out", False))
            )
            rs_slot, rs_uc_out = rs_nvls.acquire_slot(total_m) if use_rs_nvls else (-1, None)
            kw: dict[str, Any] = {"x_fp8": x_fp8}
            if precount is not None and bool(getattr(p["expert_op"], "_accepts_precount", False)):
                kw["precount"] = precount
            if rs_uc_out is not None:
                kw["out_dtype"] = torch.bfloat16
                kw["out"] = rs_uc_out
            elif use_bf16_out:
                kw["out_dtype"] = torch.bfloat16
            with eplb_call(p.get("placement"), ids) as (slot_ids, _):
                mixed = p["expert_op"](
                    None,
                    slot_ids,
                    weights,
                    p["experts_up"],
                    p["experts_down"],
                    self.moe_ep_rank,
                    self.clamp,
                    **kw,
                )
                if rs_uc_out is not None and mixed.data_ptr() != rs_uc_out.data_ptr():
                    rs_uc_out.copy_(mixed)
        else:
            _, latent, ids, weights, precount = ag_state
            total_m = ids.shape[0]
            use_rs_nvls = (
                rs_nvls is not None
                and not self.batch_invariant
                and rs_nvls.fits_total(total_m)
                and p["fc2_norm"].dtype == torch.bfloat16
                and bool(getattr(p["expert_op"], "_accepts_out", False))
            )
            rs_slot, rs_uc_out = rs_nvls.acquire_slot(total_m) if use_rs_nvls else (-1, None)
            kw = {}
            if precount is not None and bool(getattr(p["expert_op"], "_accepts_precount", False)):
                kw["precount"] = precount
            if rs_uc_out is not None:
                kw["out_dtype"] = torch.bfloat16
                kw["out"] = rs_uc_out
            elif use_bf16_out:
                kw["out_dtype"] = torch.bfloat16
            with eplb_call(p.get("placement"), ids) as (slot_ids, _):
                mixed = p["expert_op"](
                    latent,
                    slot_ids,
                    weights,
                    p["experts_up"],
                    p["experts_down"],
                    self.moe_ep_rank,
                    self.clamp,
                    **kw,
                )
                if rs_uc_out is not None and mixed.data_ptr() != rs_uc_out.data_ptr():
                    rs_uc_out.copy_(mixed)
        if rs_uc_out is not None:
            from .ops.moe.tp_nvls_sm90 import dep_nvls_rs_rmsnorm_sm90

            if sizes is None:
                my_rows = total_m // rs_nvls.world
                my_off = my_rows * rs_nvls.rank
            else:
                my_rows = int(sizes[rs_nvls.rank])
                my_off = sum(int(x) for x in sizes[: rs_nvls.rank])
            use_rs_fp8 = (
                _USE_SM90_COMM_FP8
                and _USE_SM90_PREQUANT_FP8
                and not self.batch_invariant
                and my_rows >= 5
                and (self.latent % 128 == 0)
                and _supports_prequant_fp8(p["fc2_latent"])
            )
            normed = dep_nvls_rs_rmsnorm_sm90(
                p["fc2_norm"],
                self.eps,
                rs_nvls,
                slot=rs_slot,
                my_off=my_off,
                my_rows=my_rows,
                overlapped=False,
                return_fp8=use_rs_fp8,
            )
            if use_rs_fp8 and isinstance(normed, tuple):
                return _apply_prequant_fp8(normed, p["fc2_latent"])
            return self.mm(normed, p["fc2_latent"])
        rs_in = (
            mixed.to(torch.bfloat16)
            if (not self.batch_invariant and mixed.dtype == torch.float32)
            else mixed
        )
        mixed = reducescatter(rs_in, sizes, self.tp_group, self.process_group)
        return self._norm_mm_fp8(mixed, p["fc2_norm"], p["fc2_latent"])

    def _moe_routed_dep_nccl(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        sizes: Sequence[int] | None = None,
        *,
        routed_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """DEP routed branch via NCCL AG/RS (BF16 RS wire) for overlap above Lamport max_rows."""
        ag_state = self._moe_routed_dep_nccl_ag(p, routed_in, sizes=sizes, routed_fp8=routed_fp8)
        return self._moe_routed_dep_nccl_tail(p, ag_state, sizes=sizes)

    def _moe_routed_tp_local(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        *,
        routed_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Rank-local TP routed compute (no collectives) safe to overlap beside mixer on _moe_stream."""
        latent, ids, weights = self._route_and_latent(p, routed_in, routed_fp8=routed_fp8)
        with eplb_call(p.get("placement"), ids) as (slot_ids, _):
            return p["expert_op"](
                latent,
                slot_ids,
                weights,
                p["experts_up"],
                p["experts_down"],
                self.moe_ep_rank,
                self.clamp,
            )

    def moe(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        shared_in: torch.Tensor | None,
        sizes: list[int] | None,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        *,
        routed_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        shared_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.attn_dp and self._dep_lam is not None and (
            (sizes is None and self._dep_lam.fits_rows(routed_in.shape[0], require_ipc=self.batch_invariant))
            or (sizes is not None and self._dep_lam.fits_ragged(sizes, require_ipc=self.batch_invariant))
        ):
            routed = self._moe_routed_dep_lamport(
                p, routed_in, sizes=sizes, routed_fp8=routed_fp8
            )
            return routed + self._mlp(
                shared_in, p["shared_up"], p["shared_down"], tp_reduce, x_fp8=shared_fp8
            )
        if self.attn_dp:
            routed = self._moe_routed_dep_nccl(p, routed_in, sizes=sizes, routed_fp8=routed_fp8)
            return routed + self._mlp(
                shared_in, p["shared_up"], p["shared_down"], tp_reduce, x_fp8=shared_fp8
            )
        latent, ids, weights = self._route_and_latent(p, routed_in, routed_fp8=routed_fp8)
        with eplb_call(p.get("placement"), ids) as (slot_ids, _):
            mixed = p["expert_op"](
                latent,
                slot_ids,
                weights,
                p["experts_up"],
                p["experts_down"],
                self.moe_ep_rank,
                self.clamp,
            )
        routed = self._tp_ar_norm_mm(mixed, p["fc2_norm"], p["fc2_latent"], tp_reduce)
        return routed + self._mlp(
            shared_in, p["shared_up"], p["shared_down"], tp_reduce, x_fp8=shared_fp8
        )

    def _read_streams(
        self, streams: torch.Tensor, factors: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return self._norm(torch.matmul(factors, streams).to(weight.dtype), weight)

    def _norm_reads(
        self,
        streams: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        reads: Sequence[tuple[torch.Tensor, torch.Tensor]],
        read_streams: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        store_streams: bool = True,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if not self.batch_invariant:
            res = wide_residual_norm_reads_sm90(
                streams, pending, tuple(reads), self.eps, store_streams=store_streams
            )
            if res is not None:
                return res
        if pending is not None:
            update, write, retain = pending
            if isinstance(update, tuple):
                update = update[0] + update[1]
            streams = torch.addcmul(
                streams * retain[:, None], update.float()[:, None], write[:, None]
            )
        return streams, [read_streams(streams, factors, weight) for factors, weight in reads]

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_metadata: Any = None,
        lora_params: Any = None,
    ) -> torch.Tensor:
        if spec_metadata is not None:
            raise ValueError("ShortcutForCausalLM handles speculative decoding metadata.")
        rows = inputs_embeds.shape[0] if inputs_embeds is not None else input_ids.numel()
        if rows and not self._cache_bound:
            # MV2-EXCEPTION(modelcore): the runtime creates cache managers after loading;
            # their fixed layer offsets become available only at the first nonempty step.
            self._bind_cache_layout(attn_metadata)
        target = (
            self.prefill_target
            if (attn_metadata.num_contexts or is_in_breakable_cuda_graph())
            else self.decode_target
        )
        prepared = target.prepare(attn_metadata, rows)
        return target.forward(input_ids, inputs_embeds, prepared, lora_params)


class Sm90ShortcutDecoder(ShortcutDecoder):
    """Shared Hopper (SM90) decoder base for BF16, MXFP8, and NVFP4 targets."""

    # Hopper lacks SM100 trtllm-gen token-sparse FMHA and native FP4 PTX conversion;
    # route BF16 sparse attention through Triton QSA and bind software NVFP4 ops at load.
    bf16_triton_kv = True
    nvfp4_kv_store = qsa_paged_kv_store_nvfp4_sm90
    nvfp4_sparse_gqa = qsa_paged_sparse_gqa_nvfp4_sm90

    def _read_streams(
        self, streams: torch.Tensor, factors: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        # Fixed-order FP32 accumulation avoids Hopper cuBLAS batched-GEMV algorithm
        # switches across batch sizes (e.g. M=1 decode vs M>1000 mixed batches).
        mixed = streams[:, 0] * factors[0]
        for stream in range(1, streams.shape[1]):
            mixed = mixed + streams[:, stream] * factors[stream]
        return self._norm(mixed.to(weight.dtype), weight)


@dataclass(frozen=True)
class _PreparedStep:
    metadata: Any
    step: dict[str, Any] | None
    plan: IndexPlan | None
    gdp_step: GdpStep | None
    read_streams: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    tp_reduce: Callable[[torch.Tensor], torch.Tensor]
    peer_active: bool
    dp_sizes: list[int] | None


# MV2-EXCEPTION(target): prefill and decode share the same ordered block computation;
# their subclasses fix step preparation at load, so no mutable mode selects the forward.
class _DecoderTarget:
    """The ordered block computation shared by prefill and decode Targets."""

    decode: bool

    def __init__(self, core: ShortcutDecoder) -> None:
        self.core = core

    def prepare(self, metadata: Any, rows: int) -> _PreparedStep:
        """Read host step geometry and prepare sparse state before the forward."""
        core = self.core
        if not self.decode and is_in_breakable_cuda_graph():
            return _PreparedStep(
                metadata,
                core._bcg_step,
                core._bcg_plan,
                core._bcg_gdp_step,
                core._read_streams,
                core.tp_reduce,
                core.attn_dp,
                None,
            )
        step = attention_step_args(metadata, n_rows=rows, decode=self.decode) if rows else None
        plan = core.index.plan(metadata, rows) if rows and core.index is not None else None
        read_streams, tp_reduce = core._read_streams, core.tp_reduce
        if step is not None and core.nvfp4_kv and step["predicted_tokens_per_seq"] > 1:
            # Match ordinary decode rounding before the verified candidates enter FP4 KV.
            per_candidate = partial(
                _apply_candidate_rows, step["num_ctx_tokens"], step["predicted_tokens_per_seq"]
            )
            read_streams = partial(per_candidate, read_streams)
            if core.tp_size > 1 and not core.deterministic_allreduce:
                tp_reduce = partial(per_candidate, tp_reduce)
        return _PreparedStep(
            metadata,
            step,
            plan,
            prepare_gdp_step(metadata, rows, m=core.m) if rows and core.has_gdp else None,
            read_streams,
            tp_reduce,
            core.attn_dp and any(metadata.all_rank_num_tokens),
            core._dp_sizes(metadata.all_rank_num_tokens, rows) if core.attn_dp else None,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        prepared: _PreparedStep,
        lora_params: Any,
    ) -> torch.Tensor:
        core = self.core
        md = prepared.metadata
        if core.is_first_pp:
            embedding = (
                nn.functional.embedding(input_ids.long(), core.w["embed"])
                if inputs_embeds is None
                else inputs_embeds
            )
            if embedding.shape[0] == 0:
                # An idle attention-DP rank still owns experts needed by its peers.
                if core.attn_dp and prepared.peer_active:
                    for p in core._layers:
                        if p["kind"] in (_ATTN_MOE, _GDP_MOE):
                            core.moe(p, embedding, embedding, prepared.dp_sizes, core.tp_reduce)
                return embedding
            streams = embedding.float()[:, None, :].expand(-1, core.streams, -1)
        else:
            rows = inputs_embeds.shape[0] if inputs_embeds is not None else input_ids.numel()
            device = next(iter(core.w.values())).device
            if rows == 0:
                empty = torch.empty((0, core.hidden), dtype=core.dtype, device=device)
                if core.attn_dp and prepared.peer_active:
                    for p in core._layers:
                        if p["kind"] in (_ATTN_MOE, _GDP_MOE):
                            core.moe(p, empty, empty, prepared.dp_sizes, core.tp_reduce)
                return empty
            streams = torch.empty(
                (rows, core.streams, core.hidden), dtype=torch.float32, device=device
            )
            pp_recv_tensors([streams])

        step, plan = prepared.step, prepared.plan
        read_streams, tp_reduce = prepared.read_streams, prepared.tp_reduce
        n_rows = streams.shape[0]
        in_bcg = not self.decode and is_in_breakable_cuda_graph()
        dep_lam_ok = core._dep_lam is not None and (
            (prepared.dp_sizes is None and core._dep_lam.fits_rows(n_rows, require_ipc=core.batch_invariant))
            or (prepared.dp_sizes is not None and core._dep_lam.fits_ragged(prepared.dp_sizes, require_ipc=core.batch_invariant))
        )
        dep_ovl = (
            not in_bcg
            and core._moe_stream is not None
            and core.attn_dp
            and n_rows > 0
            and (
                dep_lam_ok
                or (
                    not torch.cuda.is_current_stream_capturing()
                    and (prepared.dp_sizes is None or all(s > 0 for s in prepared.dp_sizes))
                )
            )
        )
        tp_ovl = not in_bcg and core._moe_stream is not None and not core.attn_dp and n_rows > 0
        bcg_ovl = in_bcg and _USE_BCG_MOE_OVERLAP and core._moe_stream is not None and n_rows > 0
        bcg_dep_lam = (
            bcg_ovl
            and core.attn_dp
            and core._dep_lam is not None
            and core._dep_lam.fits_rows(n_rows, require_ipc=core.batch_invariant)
        )
        bcg_eager_moe = (
            in_bcg
            and _USE_BCG_EAGER_MOE
            and core.attn_dp
            and not core.batch_invariant
            and (n_rows * core.dp_size > 1024)
        )
        fuse_tp_wr = (
            _USE_SM90_FUSE_TP_WR
            and core._tp_lam is not None
            and not core.attn_dp
            and core.tp_size > 1
            and not core.batch_invariant
            and not core.deterministic_allreduce
            and core.streams == 3
            and (
                (1 <= n_rows <= 96 and core._tp_lam.nvls is not None)
                or (48 <= n_rows <= 96 and core._tp_lam.fits(n_rows * (core.hidden // 2)))
            )
        )
        main_stream = (
            torch.cuda.current_stream(streams.device) if (dep_ovl or tp_ovl or bcg_ovl) else None
        )
        moe_stream = core._moe_stream
        fork_evs = core._fork_evs
        join_evs = core._join_evs
        pending = None

        def _apply_reads(
            cur_streams: torch.Tensor,
            cur_pending: Any,
            reads: Sequence[tuple[torch.Tensor, torch.Tensor]],
            *,
            store_streams: bool = True,
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            if cur_pending is not None and len(cur_pending) == 4:
                u_loc, wr_f, rt_f, add_rep = cur_pending
                res = tp_lamport_ar_wide_residual_sm90(
                    u_loc,
                    cur_streams,
                    wr_f,
                    rt_f,
                    tuple(reads),
                    core.eps,
                    core._tp_lam,
                    add_replicated=add_rep,
                    store_streams=store_streams,
                )
                if res is not None:
                    return res
                u_red = tp_reduce(u_loc)
                if add_rep is not None:
                    u_red = add_rep + u_red
                cur_pending = (u_red, wr_f, rt_f)
            return core._norm_reads(
                cur_streams, cur_pending, reads, read_streams, store_streams=store_streams
            )

        use_prequant = (
            _USE_SM90_PREQUANT_FP8
            and not core.batch_invariant
            and not lora_params
            and n_rows >= 5
            and core.streams == 3
            and (core.hidden % 128 == 0)
            and (read_streams == core._read_streams)
        )

        def _apply_reads_fp8(
            cur_streams: torch.Tensor,
            cur_pending: Any,
            reads: Sequence[tuple[torch.Tensor, torch.Tensor]],
            write_bf16: tuple[bool, ...],
            write_fp8: tuple[bool, ...],
            *,
            store_streams: bool = True,
        ) -> tuple[
            torch.Tensor,
            list[torch.Tensor | None],
            list[tuple[torch.Tensor, torch.Tensor] | None],
        ]:
            if use_prequant and any(write_fp8):
                if cur_pending is not None and len(cur_pending) == 4:
                    if _USE_SM90_COMM_FP8:
                        u_loc, wr_f, rt_f, add_rep = cur_pending
                        res = tp_lamport_ar_wide_residual_fp8_sm90(
                            u_loc,
                            cur_streams,
                            wr_f,
                            rt_f,
                            tuple(reads),
                            core.eps,
                            core._tp_lam,
                            add_replicated=add_rep,
                            store_streams=store_streams,
                            fp8_mask=write_fp8,
                            bf16_mask=write_bf16,
                        )
                        if res is not None:
                            return res
                else:
                    res = wide_residual_norm_reads_fp8_sm90(
                        cur_streams,
                        cur_pending,
                        tuple(reads),
                        core.eps,
                        store_streams=store_streams,
                        write_bf16=write_bf16,
                        write_fp8=write_fp8,
                    )
                    if res is not None:
                        return res
            out_s, bf_outs = _apply_reads(
                cur_streams, cur_pending, reads, store_streams=store_streams
            )
            return out_s, bf_outs, [None] * len(reads)

        def _run_gdp_out(
            p_layer: Mapping[str, Any],
            x_bf: torch.Tensor | None,
            x_fp8_in: tuple[torch.Tensor, torch.Tensor] | None,
            layer_idx: int,
        ) -> torch.Tensor:
            ret_fp8 = use_prequant and _supports_prequant_fp8(p_layer["gdp_out"])
            g = gdp_mixer(
                core,
                p_layer,
                x_bf,
                md,
                layer_idx,
                step=prepared.gdp_step,
                x_fp8=x_fp8_in,
                return_fp8=ret_fp8,
            )
            return (
                core.mm_fp8(g, p_layer["gdp_out"])
                if isinstance(g, tuple)
                else core.mm(g, p_layer["gdp_out"])
            )

        m_pad_bcg = ((n_rows + 3) // 4) * 4
        attn_dim = core.heads_q * core.head_dim
        bcg_attn_use_fp8 = (
            in_bcg
            and use_prequant
            and (attn_dim % 128 == 0)
            and any(p["kind"] == _ATTN_MOE for p in core._layers)
            and all(_supports_prequant_fp8(p["o"]) for p in core._layers if p["kind"] == _ATTN_MOE)
        )
        bcg_gdp_use_fp8 = (
            in_bcg
            and use_prequant
            and (core.gdp_v % 128 == 0)
            and any(p["kind"] in (_GDP, _GDP_MOE) for p in core._layers)
            and all(
                _supports_prequant_fp8(p["gdp_out"])
                for p in core._layers
                if p["kind"] in (_GDP, _GDP_MOE)
            )
        )
        bcg_attn_fp8 = (
            (
                torch.empty((n_rows, attn_dim), dtype=torch.float8_e4m3fn, device=streams.device),
                torch.empty((attn_dim // 128, m_pad_bcg), dtype=torch.float32, device=streams.device),
            )
            if bcg_attn_use_fp8
            else None
        )
        bcg_attn_buf = (
            torch.empty((n_rows, attn_dim), dtype=core.dtype, device=streams.device)
            if (in_bcg and not bcg_attn_use_fp8)
            else None
        )
        bcg_gdp_fp8 = (
            (
                torch.empty((n_rows, core.gdp_v), dtype=torch.float8_e4m3fn, device=streams.device),
                torch.empty((core.gdp_v // 128, m_pad_bcg), dtype=torch.float32, device=streams.device),
            )
            if bcg_gdp_use_fp8
            else None
        )
        bcg_gdp_buf = (
            torch.empty((n_rows, core.gdp_v), dtype=core.dtype, device=streams.device)
            if (in_bcg and not bcg_gdp_use_fp8)
            else None
        )
        bcg_routed_buf = (
            torch.empty((n_rows, core.hidden), dtype=core.dtype, device=streams.device)
            if bcg_eager_moe
            else None
        )

        n_layers = len(core._layers)
        tail_zs_cfg = int(os.environ.get("TLLM_SHORTCUT_SM90_TAIL_ZERO_SYNC_LAYERS", "7"))
        step_total_m = (
            sum(prepared.dp_sizes)
            if prepared.dp_sizes is not None
            else (n_rows * (core._dep_lam.world if core._dep_lam is not None else 1))
        )
        if tail_zs_cfg <= 0 or step_total_m > 3200:
            tail_zs_layers = 0
        else:
            tail_zs_layers = tail_zs_cfg
        for li, p in enumerate(core._layers):
            i = p["layer_idx"]
            kind = p["kind"]
            if kind in (_GDP, _MLP):
                w_in = p["gdp_in"] if kind == _GDP else p["up"]
                want_fp8 = use_prequant and _supports_prequant_fp8(w_in)
                streams, (x,), (x_fp8,) = _apply_reads_fp8(
                    streams,
                    pending,
                    ((p["res_read"], p["norm_in"]),),
                    write_bf16=(not want_fp8,),
                    write_fp8=(want_fp8,),
                )
                if kind == _GDP:
                    if in_bcg:
                        proj = (
                            core.mm_fp8(x_fp8, p["gdp_in"])
                            if x_fp8 is not None
                            else core.mm(x, p["gdp_in"])
                        )
                        if bcg_gdp_fp8 is not None:
                            core._bcg_gdp_break_fp8(li, proj, bcg_gdp_fp8[0], bcg_gdp_fp8[1])
                            u_loc = core.mm_fp8(bcg_gdp_fp8, p["gdp_out"])
                        else:
                            assert bcg_gdp_buf is not None
                            core._bcg_gdp_break(li, proj, bcg_gdp_buf)
                            u_loc = core.mm(bcg_gdp_buf, p["gdp_out"])
                    else:
                        u_loc = _run_gdp_out(p, x, x_fp8, i)
                    if fuse_tp_wr:
                        pending = (u_loc, p["res_write"], p["res_retain"], None)
                    else:
                        pending = (tp_reduce(u_loc), p["res_write"], p["res_retain"])
                else:
                    if fuse_tp_wr:
                        u_loc = core._mlp(
                            x, p["up"], p["down"], core._identity_reduce, i, lora_params, x_fp8=x_fp8
                        )
                        pending = (u_loc, p["res_write"], p["res_retain"], None)
                    else:
                        u = core._mlp(x, p["up"], p["down"], tp_reduce, i, lora_params, x_fp8=x_fp8)
                        pending = (u, p["res_write"], p["res_retain"])
            else:
                # The router reads the block input, before the mixer writes.
                r_want_fp8 = use_prequant and _supports_prequant_fp8(p["fc1_latent"])
                if kind == _ATTN_MOE:
                    idx_needed = (core.index is not None) if in_bcg else (plan is not None)
                    x_want_fp8 = use_prequant and _supports_prequant_fp8(p["qkv"])
                    x_want_bf16 = (not x_want_fp8) or (
                        idx_needed and not _supports_prequant_fp8(p["idx"])
                    )
                else:
                    x_want_fp8 = use_prequant and _supports_prequant_fp8(p["gdp_in"])
                    x_want_bf16 = not x_want_fp8
                streams, (routed_in, x), (routed_fp8, x_fp8) = _apply_reads_fp8(
                    streams,
                    pending,
                    ((p["shortcut_read"], p["shortcut_norm"]), (p["mix_read"], p["norm_in"])),
                    write_bf16=(True, x_want_bf16),
                    write_fp8=(r_want_fp8, x_want_fp8),
                )
                sh_want_fp8 = use_prequant and _supports_prequant_fp8(p["shared_up"])
                if in_bcg:
                    if kind == _ATTN_MOE:
                        qkv = (
                            core.mm_fp8(x_fp8, p["qkv"])
                            if x_fp8 is not None
                            else core.mm(x, p["qkv"])
                        )
                        if core.index is not None:
                            iq_ik = (
                                core.mm_fp8(x_fp8, p["idx"])
                                if (x_fp8 is not None and _supports_prequant_fp8(p["idx"]))
                                else core.mm(x, p["idx"])
                            )
                        else:
                            iq_ik = None
                        mix_in = qkv
                        mix_buf = bcg_attn_buf
                        mix_fp8 = bcg_attn_fp8
                        mix_out_w = p["o"]
                    else:
                        proj = (
                            core.mm_fp8(x_fp8, p["gdp_in"])
                            if x_fp8 is not None
                            else core.mm(x, p["gdp_in"])
                        )
                        iq_ik = None
                        mix_in = proj
                        mix_buf = bcg_gdp_buf
                        mix_fp8 = bcg_gdp_fp8
                        mix_out_w = p["gdp_out"]
                    if bcg_eager_moe:
                        r_xq, r_sx = routed_fp8 if routed_fp8 is not None else (None, None)
                        m_aq, m_sa = mix_fp8 if mix_fp8 is not None else (None, None)
                        core._bcg_mixer_moe_dep_fork(
                            li, mix_in, iq_ik, routed_in, r_xq, r_sx, mix_buf, m_aq, m_sa, bcg_routed_buf
                        )
                        u = (
                            core.mm_fp8(mix_fp8, mix_out_w)
                            if mix_fp8 is not None
                            else core.mm(mix_buf, mix_out_w)
                        )
                        streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                            streams,
                            (u, p["mix_write"], p["mix_retain"]),
                            ((p["moe_read"], p["pre_moe_norm"]),),
                            write_bf16=(not sh_want_fp8,),
                            write_fp8=(sh_want_fp8,),
                        )
                        shared = core._mlp(
                            shared_in, p["shared_up"], p["shared_down"], tp_reduce, x_fp8=shared_fp8
                        )
                        core._bcg_moe_dep_tail_join(li, bcg_routed_buf)
                        del routed_in, routed_fp8
                        pending = ((bcg_routed_buf, shared), p["moe_write"], p["moe_retain"])
                    else:
                        if mix_fp8 is not None:
                            if kind == _ATTN_MOE:
                                core._bcg_attn_break_fp8(li, mix_in, iq_ik, mix_fp8[0], mix_fp8[1])
                            else:
                                core._bcg_gdp_break_fp8(li, mix_in, mix_fp8[0], mix_fp8[1])
                        elif kind == _ATTN_MOE:
                            core._bcg_attn_break(li, mix_in, iq_ik, mix_buf)
                        else:
                            core._bcg_gdp_break(li, mix_in, mix_buf)
                        if bcg_ovl and core.attn_dp:
                            fork_evs[li].record(main_stream)
                            moe_stream.wait_event(fork_evs[li])
                            with torch.cuda.stream(moe_stream):
                                routed = (
                                    core._moe_routed_dep_lamport(
                                        p, routed_in, sizes=None, overlapped=True, routed_fp8=routed_fp8
                                    )
                                    if bcg_dep_lam
                                    else core._moe_routed_dep_nccl(p, routed_in, routed_fp8=routed_fp8)
                                )
                                join_evs[li].record(moe_stream)
                            u = (
                                core.mm_fp8(mix_fp8, mix_out_w)
                                if mix_fp8 is not None
                                else core.mm(mix_buf, mix_out_w)
                            )
                            streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                                streams,
                                (u, p["mix_write"], p["mix_retain"]),
                                ((p["moe_read"], p["pre_moe_norm"]),),
                                write_bf16=(not sh_want_fp8,),
                                write_fp8=(sh_want_fp8,),
                            )
                            shared = core._mlp(
                                shared_in, p["shared_up"], p["shared_down"], tp_reduce, x_fp8=shared_fp8
                            )
                            main_stream.wait_event(join_evs[li])
                            del routed_in, routed_fp8
                            pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                        elif bcg_ovl:
                            fork_evs[li].record(main_stream)
                            moe_stream.wait_event(fork_evs[li])
                            with torch.cuda.stream(moe_stream):
                                mixed_local = core._moe_routed_tp_local(
                                    p, routed_in, routed_fp8=routed_fp8
                                )
                                join_evs[li].record(moe_stream)
                            u_loc = (
                                core.mm_fp8(mix_fp8, mix_out_w)
                                if mix_fp8 is not None
                                else core.mm(mix_buf, mix_out_w)
                            )
                            if fuse_tp_wr:
                                streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                                    streams,
                                    (u_loc, p["mix_write"], p["mix_retain"], None),
                                    ((p["moe_read"], p["pre_moe_norm"]),),
                                    write_bf16=(not sh_want_fp8,),
                                    write_fp8=(sh_want_fp8,),
                                )
                                shared_loc = core._mlp(
                                    shared_in,
                                    p["shared_up"],
                                    p["shared_down"],
                                    core._identity_reduce,
                                    x_fp8=shared_fp8,
                                )
                                main_stream.wait_event(join_evs[li])
                                del routed_in, routed_fp8
                                routed = core._tp_ar_norm_mm(
                                    mixed_local, p["fc2_norm"], p["fc2_latent"], tp_reduce
                                )
                                del mixed_local
                                pending = (shared_loc, p["moe_write"], p["moe_retain"], routed)
                            else:
                                u = tp_reduce(u_loc)
                                streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                                    streams,
                                    (u, p["mix_write"], p["mix_retain"]),
                                    ((p["moe_read"], p["pre_moe_norm"]),),
                                    write_bf16=(not sh_want_fp8,),
                                    write_fp8=(sh_want_fp8,),
                                )
                                shared = core._mlp(
                                    shared_in,
                                    p["shared_up"],
                                    p["shared_down"],
                                    tp_reduce,
                                    x_fp8=shared_fp8,
                                )
                                main_stream.wait_event(join_evs[li])
                                del routed_in, routed_fp8
                                routed = core._tp_ar_norm_mm(
                                    mixed_local, p["fc2_norm"], p["fc2_latent"], tp_reduce
                                )
                                del mixed_local
                                pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                        else:
                            u_loc = (
                                core.mm_fp8(mix_fp8, mix_out_w)
                                if mix_fp8 is not None
                                else core.mm(mix_buf, mix_out_w)
                            )
                            if fuse_tp_wr:
                                streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                                    streams,
                                    (u_loc, p["mix_write"], p["mix_retain"], None),
                                    ((p["moe_read"], p["pre_moe_norm"]),),
                                    write_bf16=(not sh_want_fp8,),
                                    write_fp8=(sh_want_fp8,),
                                )
                            else:
                                u = tp_reduce(u_loc)
                                streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                                    streams,
                                    (u, p["mix_write"], p["mix_retain"]),
                                    ((p["moe_read"], p["pre_moe_norm"]),),
                                    write_bf16=(not sh_want_fp8,),
                                    write_fp8=(sh_want_fp8,),
                                )
                            u = core.moe(
                                p,
                                routed_in,
                                shared_in,
                                None,
                                tp_reduce,
                                routed_fp8=routed_fp8,
                                shared_fp8=shared_fp8,
                            )
                            pending = (u, p["moe_write"], p["moe_retain"])
                elif dep_ovl:
                    fork_evs[li].record(main_stream)
                    moe_stream.wait_event(fork_evs[li])
                    if not torch.cuda.is_current_stream_capturing():
                        if routed_in is not None:
                            routed_in.record_stream(moe_stream)
                        if routed_fp8 is not None:
                            routed_fp8[0].record_stream(moe_stream)
                            routed_fp8[1].record_stream(moe_stream)
                    ag_state = None
                    lam_state = None
                    is_tail_zs = tail_zs_layers > 0 and li >= (n_layers - tail_zs_layers)
                    is_fp8_expert = bool(getattr(p["expert_op"], "_accepts_x_fp8", False))
                    if dep_lam_ok:
                        total_m_lam = (
                            (n_rows * core._dep_lam.world)
                            if prepared.dp_sizes is None
                            else sum(prepared.dp_sizes)
                        )
                        lam_zs_guaranteed = (
                            is_fp8_expert
                            and core.local_experts <= 64
                            and (total_m_lam <= 2560 or is_tail_zs)
                        )
                        lam_split = (
                            not torch.cuda.is_current_stream_capturing()
                            and total_m_lam > (2560 if core.local_experts <= 64 else 512)
                            and not lam_zs_guaranteed
                        )
                        with torch.cuda.stream(moe_stream):
                            if lam_split:
                                lam_state = core._moe_routed_dep_lamport_ag(
                                    p,
                                    routed_in,
                                    sizes=prepared.dp_sizes,
                                    overlapped=True,
                                    routed_fp8=routed_fp8,
                                )
                            elif is_tail_zs:
                                with tail_zero_sync_moe_scope():
                                    routed = core._moe_routed_dep_lamport(
                                        p,
                                        routed_in,
                                        sizes=prepared.dp_sizes,
                                        overlapped=True,
                                        routed_fp8=routed_fp8,
                                    )
                                join_evs[li].record(moe_stream)
                            else:
                                routed = core._moe_routed_dep_lamport(
                                    p,
                                    routed_in,
                                    sizes=prepared.dp_sizes,
                                    overlapped=True,
                                    routed_fp8=routed_fp8,
                                )
                                join_evs[li].record(moe_stream)
                    else:
                        # Launch async NCCL AG first (zero host sync), enqueue main_stream mixer+shared
                        # so GPU executes both streams concurrently even while eager MoE queries total_pad.
                        with torch.cuda.stream(moe_stream):
                            ag_state = core._moe_routed_dep_nccl_ag(
                                p, routed_in, sizes=prepared.dp_sizes, routed_fp8=routed_fp8
                            )
                    if kind == _ATTN_MOE:
                        u = core.attention(
                            core._kv_layer[i],
                            p,
                            x,
                            step,
                            md,
                            tp_reduce,
                            plan,
                            i,
                            lora_params,
                            x_fp8=x_fp8,
                        )
                    else:
                        u = tp_reduce(_run_gdp_out(p, x, x_fp8, i))
                    nccl_total_m = (
                        ag_state[2].shape[0]
                        if (ag_state is not None and ag_state[0] == "fp8_unpacked")
                        else (ag_state[1].shape[0] if ag_state is not None else 0)
                    )
                    tail_early = (
                        ag_state is not None
                        and (
                            (
                                ag_state[0] in ("fp8_packed", "raw")
                                and nccl_total_m <= (2560 if core.local_experts <= 64 else 512)
                            )
                            or (
                                is_fp8_expert
                                and core.local_experts <= 64
                                and (nccl_total_m <= 2560 or is_tail_zs)
                            )
                        )
                    )
                    if tail_early:
                        with torch.cuda.stream(moe_stream):
                            if is_tail_zs:
                                with tail_zero_sync_moe_scope():
                                    routed = core._moe_routed_dep_nccl_tail(
                                        p, ag_state, sizes=prepared.dp_sizes
                                    )
                            else:
                                routed = core._moe_routed_dep_nccl_tail(
                                    p, ag_state, sizes=prepared.dp_sizes
                                )
                            join_evs[li].record(moe_stream)
                    streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                        streams,
                        (u, p["mix_write"], p["mix_retain"]),
                        ((p["moe_read"], p["pre_moe_norm"]),),
                        write_bf16=(not sh_want_fp8,),
                        write_fp8=(sh_want_fp8,),
                    )
                    shared = core._mlp(
                        shared_in, p["shared_up"], p["shared_down"], tp_reduce, x_fp8=shared_fp8
                    )
                    if lam_state is not None:
                        with torch.cuda.stream(moe_stream):
                            if is_tail_zs:
                                with tail_zero_sync_moe_scope():
                                    routed = core._moe_routed_dep_lamport_tail(
                                        p, lam_state, sizes=prepared.dp_sizes, overlapped=True
                                    )
                            else:
                                routed = core._moe_routed_dep_lamport_tail(
                                    p, lam_state, sizes=prepared.dp_sizes, overlapped=True
                                )
                            join_evs[li].record(moe_stream)
                    elif ag_state is not None and not tail_early:
                        with torch.cuda.stream(moe_stream):
                            if is_tail_zs:
                                with tail_zero_sync_moe_scope():
                                    routed = core._moe_routed_dep_nccl_tail(
                                        p, ag_state, sizes=prepared.dp_sizes
                                    )
                            else:
                                routed = core._moe_routed_dep_nccl_tail(
                                    p, ag_state, sizes=prepared.dp_sizes
                                )
                            join_evs[li].record(moe_stream)
                    main_stream.wait_event(join_evs[li])
                    if not torch.cuda.is_current_stream_capturing():
                        routed.record_stream(main_stream)
                    pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                elif tp_ovl:
                    fork_evs[li].record(main_stream)
                    moe_stream.wait_event(fork_evs[li])
                    if routed_fp8 is not None and not torch.cuda.is_current_stream_capturing():
                        routed_fp8[0].record_stream(moe_stream)
                        routed_fp8[1].record_stream(moe_stream)
                    with torch.cuda.stream(moe_stream):
                        mixed_local = core._moe_routed_tp_local(
                            p, routed_in, routed_fp8=routed_fp8
                        )
                        join_evs[li].record(moe_stream)
                    if fuse_tp_wr:
                        if kind == _ATTN_MOE:
                            u_loc = core.attention(
                                core._kv_layer[i],
                                p,
                                x,
                                step,
                                md,
                                core._identity_reduce,
                                plan,
                                i,
                                lora_params,
                                x_fp8=x_fp8,
                            )
                        else:
                            u_loc = _run_gdp_out(p, x, x_fp8, i)
                        streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                            streams,
                            (u_loc, p["mix_write"], p["mix_retain"], None),
                            ((p["moe_read"], p["pre_moe_norm"]),),
                            write_bf16=(not sh_want_fp8,),
                            write_fp8=(sh_want_fp8,),
                        )
                        shared_loc = core._mlp(
                            shared_in,
                            p["shared_up"],
                            p["shared_down"],
                            core._identity_reduce,
                            x_fp8=shared_fp8,
                        )
                        main_stream.wait_event(join_evs[li])
                        mixed_local.record_stream(main_stream)
                        routed = core._tp_ar_norm_mm(
                            mixed_local, p["fc2_norm"], p["fc2_latent"], tp_reduce
                        )
                        pending = (shared_loc, p["moe_write"], p["moe_retain"], routed)
                    else:
                        if kind == _ATTN_MOE:
                            u = core.attention(
                                core._kv_layer[i],
                                p,
                                x,
                                step,
                                md,
                                tp_reduce,
                                plan,
                                i,
                                lora_params,
                                x_fp8=x_fp8,
                            )
                        else:
                            u = tp_reduce(_run_gdp_out(p, x, x_fp8, i))
                        streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                            streams,
                            (u, p["mix_write"], p["mix_retain"]),
                            ((p["moe_read"], p["pre_moe_norm"]),),
                            write_bf16=(not sh_want_fp8,),
                            write_fp8=(sh_want_fp8,),
                        )
                        shared = core._mlp(
                            shared_in, p["shared_up"], p["shared_down"], tp_reduce, x_fp8=shared_fp8
                        )
                        main_stream.wait_event(join_evs[li])
                        mixed_local.record_stream(main_stream)
                        routed = core._tp_ar_norm_mm(
                            mixed_local, p["fc2_norm"], p["fc2_latent"], tp_reduce
                        )
                        pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                else:
                    if fuse_tp_wr:
                        if kind == _ATTN_MOE:
                            u_loc = core.attention(
                                core._kv_layer[i],
                                p,
                                x,
                                step,
                                md,
                                core._identity_reduce,
                                plan,
                                i,
                                lora_params,
                                x_fp8=x_fp8,
                            )
                        else:
                            u_loc = _run_gdp_out(p, x, x_fp8, i)
                        streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                            streams,
                            (u_loc, p["mix_write"], p["mix_retain"], None),
                            ((p["moe_read"], p["pre_moe_norm"]),),
                            write_bf16=(not sh_want_fp8,),
                            write_fp8=(sh_want_fp8,),
                        )
                    else:
                        if kind == _ATTN_MOE:
                            u = core.attention(
                                core._kv_layer[i],
                                p,
                                x,
                                step,
                                md,
                                tp_reduce,
                                plan,
                                i,
                                lora_params,
                                x_fp8=x_fp8,
                            )
                        else:
                            u = tp_reduce(_run_gdp_out(p, x, x_fp8, i))
                        streams, (shared_in,), (shared_fp8,) = _apply_reads_fp8(
                            streams,
                            (u, p["mix_write"], p["mix_retain"]),
                            ((p["moe_read"], p["pre_moe_norm"]),),
                            write_bf16=(not sh_want_fp8,),
                            write_fp8=(sh_want_fp8,),
                        )
                    u = core.moe(
                        p,
                        routed_in,
                        shared_in,
                        prepared.dp_sizes,
                        tp_reduce,
                        routed_fp8=routed_fp8,
                        shared_fp8=shared_fp8,
                    )
                    pending = (u, p["moe_write"], p["moe_retain"])

        if not core.is_last_pp:
            if pending is not None:
                if len(pending) == 4:
                    u_loc, write, retain, add_rep = pending
                    update = tp_reduce(u_loc)
                    if add_rep is not None:
                        update = add_rep + update
                else:
                    update, write, retain = pending
                    if isinstance(update, tuple):
                        update = update[0] + update[1]
                streams = torch.addcmul(
                    streams * retain[:, None], update.float()[:, None], write[:, None]
                )
            pp_send_tensors([streams.contiguous()])
            return streams[:, 0].to(core.dtype)

        _, (out,) = _apply_reads(
            streams, pending, ((core._readout, core.w["final_norm"]),), store_streams=False
        )
        return out


@MoeLoadBalancer.supported(when=lambda feature: feature.mode == "static")
@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class PrefillTarget(_DecoderTarget):
    """Context or mixed context/generation step on the core's loaded weights."""

    decode = False


@MoeLoadBalancer.supported(when=lambda feature: feature.mode == "static")
@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class DecodeTarget(_DecoderTarget):
    """Generation or MTP verification step on the same loaded weights."""

    decode = True


def _breakable_prefill_cuda_graph(feature: PrefillCudaGraph) -> bool:
    return feature.backend == PrefillCudaGraphBackend.BREAKABLE


def _decode_left_uncompiled(feature: PrefillCudaGraph) -> bool:
    return not feature.compiles_decode


@MoeLoadBalancer.supported(when=lambda feature: feature.mode == "static")
@PrefillCudaGraph.supported(when=_breakable_prefill_cuda_graph, warning_if_not_support=True)
class HopperPrefillTarget(_DecoderTarget):
    """Hopper context or mixed context/generation step supporting BreakableCUDAGraph."""

    decode = False


@MoeLoadBalancer.supported(when=lambda feature: feature.mode == "static")
@PrefillCudaGraph.supported(when=_decode_left_uncompiled, warning_if_not_support=True)
class HopperDecodeTarget(_DecoderTarget):
    """Hopper generation or MTP verification step paired with BreakableCUDAGraph."""

    decode = True


class DepShardedLmHeadSm90(nn.Module):
    """Vocab-sharded BF16 LMHead across attention-DP ranks via Lamport AG + sharded GEMM + A2A."""

    dep_sharded = True
    tp_mode = None
    gather_output = False
    padding_size = 0

    def __init__(
        self,
        head: nn.Module,
        dp_size: int,
        tp_group: list[int],
        pg: Any,
        vocab_size: int,
        *,
        mapping: Any = None,
        hidden_size: int = 0,
    ) -> None:
        super().__init__()
        self._head = head
        self._dp = dp_size
        self._tp_group = tp_group
        self._pg = pg
        self._vocab = vocab_size
        self._shard = vocab_size // dp_size
        self._mapping = mapping
        self._hidden = hidden_size
        self._lam = None
        self._lam_init = False

    @property
    def weight(self) -> torch.Tensor:
        return self._head.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return getattr(self._head, "bias", None)

    @property
    def dtype(self) -> torch.dtype:
        return self._head.weight.dtype

    @property
    def mapping(self) -> Any:
        return self._head.mapping

    @property
    def num_embeddings(self) -> int:
        return self._vocab

    @property
    def embedding_dim(self) -> int:
        return self._hidden

    @property
    def output_dtype(self) -> Any:
        return getattr(self._head, "output_dtype", None)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._head, name)

    def ensure_lamport(self, device: torch.device) -> None:
        if self._lam_init:
            return
        self._lam_init = True
        if _USE_SM90_LAMPORT and self._mapping is not None and self._hidden > 0 and device.type == "cuda":
            self._lam = build_dep_lmhead_lamport_sm90(
                self._mapping,
                self._hidden,
                self._shard,
                max_rows=256,
                elem_bytes=4,
                device=device,
            )

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        m = x.shape[0]
        capturing = torch.cuda.is_current_stream_capturing()
        if self._lam is not None and capturing and self._lam.fits_rows(m, 4):
            x_all = dep_lmhead_allgather_bf16_sm90(x, self._lam)
            shard_out = self._head(x_all)
            return dep_lmhead_alltoall_transpose_sm90(shard_out, self._lam)
        if capturing:
            max_m = m
        elif self._mapping is not None:
            # Exchange row count on CPU (MPI) so eager/mixed steps avoid a full GPU stream sync.
            from tensorrt_llm._torch.distributed.communicator import Distributed

            max_m = max(Distributed.get(self._mapping).tp_allgather(m))
        else:
            m_t = torch.tensor([m], dtype=torch.int64, device=x.device)
            m_all = allgather(m_t, None, self._tp_group, self._pg)
            max_m = int(m_all.max().item())
        if max_m == 0:
            return x.new_empty((0, self._vocab))
        if m < max_m:
            x_in = torch.zeros((max_m, x.shape[1]), dtype=x.dtype, device=x.device)
            if m > 0:
                x_in[:m] = x
        else:
            x_in = x.contiguous()
        if self._lam is not None and self._lam.fits_rows(max_m, 4):
            x_all = dep_lmhead_allgather_bf16_sm90(x_in, self._lam)
            shard_out = self._head(x_all)
            out = dep_lmhead_alltoall_transpose_sm90(shard_out, self._lam)
            return out if m == max_m else out[:m]
        x_all = allgather(x_in, None, self._tp_group, self._pg)
        shard_out = self._head(x_all)
        chunks = [c.contiguous() for c in shard_out.view(self._dp, max_m, self._shard).unbind(0)]
        gathered = alltoall_helix(chunks, self._tp_group)[0]
        out = gathered.permute(1, 0, 2).reshape(max_m, self._vocab)
        return out if m == max_m else out[:m]


class DepDraftHeadSm90:
    """Zero-A2A local-shard greedy verify/draft head for DEP vocab-sharded BF16 LMHead."""

    def __init__(self, lm_head: DepShardedLmHeadSm90) -> None:
        self._lm_head = lm_head

    def supports(self, rows: int) -> bool:
        lam = self._lm_head._lam
        return (
            lam is not None
            and torch.cuda.is_current_stream_capturing()
            and lam.fits_rows(rows, 2)
            and self._lm_head.weight.dtype == torch.bfloat16
        )

    def sample(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        lam = self._lm_head._lam
        x_all = dep_lmhead_allgather_bf16_sm90(x, lam)
        shard_out = self._lm_head._head(x_all)
        res = dep_lmhead_argmax_exchange_sm90(shard_out, lam)
        if out is not None:
            out[: res.numel()].copy_(res)
            return out
        return res


class TpDraftHeadSm90:
    """Zero-NCCL local-shard 4.07 TB/s CuTe BF16 LMHead + 8-byte Lamport argmax for TP4/TP8 decode."""

    def __init__(self, lm_head: Any, core: Any) -> None:
        self._lm_head = lm_head
        self._core = core

    def supports(self, rows: int) -> bool:
        ar = getattr(self._core, "_tp_lam", None)
        w = getattr(self._lm_head, "weight", None)
        return (
            ar is not None
            and torch.cuda.is_current_stream_capturing()
            and 0 < rows <= 128
            and ar.fits(rows * 2)
            and isinstance(w, torch.Tensor)
            and w.dtype == torch.bfloat16
            and w.ndim == 2
            and w.shape[1] % 128 == 0
            and getattr(self._lm_head, "bias", None) is None
        )

    def sample(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        w = self._lm_head.weight
        m = x.shape[0]
        if _USE_SM90_CUTE_BF16_GEMV and 1 <= m <= 3 and w.shape[0] >= 16384:
            from .ops.gemm.mxfp8_cute_sm90 import bf16_cute_dense_gemv_sm90

            shard_out = bf16_cute_dense_gemv_sm90(x.contiguous(), w)
        elif _USE_SM90_BF16_DENSE_GEMM and 4 <= m <= 80 and w.shape[0] >= 16384:
            from .ops.gemm.bf16_dense_gemm_sm90 import bf16_dense_gemm_sm90

            shard_out = bf16_dense_gemm_sm90(x, w)
        else:
            from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

            shard_out = cublas_mm(x.contiguous(), w.t())
        res = tp_lamport_argmax_exchange_sm90(shard_out, self._core._tp_lam)
        if out is not None:
            out[: res.numel()].copy_(res)
            return out
        return res


class ShortcutForCausalLM(DecoderModelForCausalLM):
    step_targets = (PrefillTarget, DecodeTarget)
    resets_recurrent_state_in_context = True

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> str:
        return "V2"

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        return True

    def __init__(self, model_config: Any) -> None:
        cfg = model_config.pretrained_config
        super().__init__(
            self.decoder_cls(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self._dep_draft_head = None
        if (
            _USE_SM90_DEP_SHARDED_HEAD
            and self.model.attn_dp
            and self.model.is_last_pp
            and self.model.dp_size in (2, 4, 8)
            and not self.model.batch_invariant
            and cfg.vocab_size % self.model.dp_size == 0
            and self.lm_head.weight.dtype == torch.bfloat16
        ):
            head_mapping = _Mapping(
                world_size=self.model.dp_size,
                rank=self.model.dp_rank,
                tp_size=self.model.dp_size,
                gpus_per_node=model_config.mapping.gpus_per_node,
            )
            lm_head_cls = type(self.lm_head)
            sharded = lm_head_cls(
                cfg.vocab_size,
                cfg.hidden_size,
                dtype=cfg.torch_dtype,
                mapping=head_mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                gather_output=False,
                reduce_output=False,
                quant_config=getattr(self.lm_head, "quant_config", None),
                output_dtype=model_config.lm_head_output_dtype,
            )
            self.lm_head = DepShardedLmHeadSm90(
                sharded,
                self.model.dp_size,
                self.model.tp_group,
                self.model.process_group,
                cfg.vocab_size,
                mapping=self.model._mapping,
                hidden_size=cfg.hidden_size,
            )
            logger.info(
                f"Nemotron Shortcut SM90 DEP{self.model.dp_size} vocab-sharded BF16 LMHead active "
                f"(shard={cfg.vocab_size // self.model.dp_size})"
            )
        self.lora_owner = ShortcutLoraOwner(
            module_path="model",
            head_size=self.model.head_dim,
            attention_tp=self.model.tp_size,
        )
        self.draft_model = None
        self.spec_worker = None
        if self.model.mtp_enabled and self.model.is_last_pp:
            from tensorrt_llm._torch.speculative import (
                get_spec_worker,
                should_use_separate_draft_kv_cache,
            )

            from .mtp import DraftModel

            spec = model_config.spec_config
            self.draft_model = DraftModel(self.model, self.lm_head, self.logits_processor)
            self.spec_worker = get_spec_worker(
                spec,
                model_config,
                model_config.mapping,
                use_separate_draft_kv_cache=should_use_separate_draft_kv_cache(spec),
            )
            # Overlap Mamba/GDP state promotion on a side stream beside MTP draft passes.
            if (
                getattr(self.spec_worker, "is_mtp_eagle", False)
                and not getattr(self.spec_worker, "_uses_external_shared_target_kv", True)
                and getattr(self.spec_worker, "_promotion_stream", None) is None
                and not self.model.batch_invariant
            ):
                self.spec_worker._promotion_stream = torch.cuda.Stream()
                self.spec_worker._promotion_done = torch.cuda.Event()
            if _USE_SM90_LAMPORT and hasattr(self.spec_worker, "draft_head"):
                draft_h = None
                if isinstance(self.lm_head, DepShardedLmHeadSm90):
                    draft_h = DepDraftHeadSm90(self.lm_head)
                elif (
                    not self.model.attn_dp
                    and self.model.tp_size in (2, 4, 8)
                    and not self.model.batch_invariant
                    and getattr(self.lm_head, "tp_mode", None) == TensorParallelMode.COLUMN
                    and getattr(self.lm_head, "weight", None) is not None
                    and self.lm_head.weight.dtype == torch.bfloat16
                    and getattr(self.lm_head, "bias", None) is None
                ):
                    draft_h = TpDraftHeadSm90(self.lm_head, self.model)
                if draft_h is not None:
                    self._dep_draft_head = draft_h
                    self.spec_worker.draft_head = draft_h
                    worker = self.spec_worker
                    orig_sample = worker._sample_tokens_for_batch
                    worker._dep_precomputed_tokens = None

                    def _shortcut_sample_tokens_for_batch(
                        logits, spec_metadata, num_contexts, batch_size
                    ):
                        pre = worker._dep_precomputed_tokens
                        if pre is not None:
                            worker._dep_precomputed_tokens = None
                            return pre
                        return orig_sample(logits, spec_metadata, num_contexts, batch_size)

                    worker._sample_tokens_for_batch = _shortcut_sample_tokens_for_batch
            if (
                not self.model.batch_invariant
                and getattr(self.spec_worker, "is_mtp_eagle", False)
            ):
                from tensorrt_llm._torch.speculative import interface as _spec_iface

                from .ops.draft_loop import MAX_BATCH as _FA_MAX_B
                from .ops.draft_loop import MAX_DRAFT_LEN as _FA_MAX_K
                from .ops.draft_loop import fused_accept as _fused_accept

                worker = self.spec_worker
                orig_accept = worker.sample_and_accept_draft_tokens
                orig_prep1 = worker.prepare_1st_drafter_inputs
                worker._fused_draft0_ids = None

                def _shortcut_sample_and_accept(input_ids, logits, attn_metadata, spec_metadata):
                    worker._fused_draft0_ids = None
                    bs = attn_metadata.num_seqs
                    dl = spec_metadata.runtime_draft_len
                    if (
                        attn_metadata.num_contexts == 0
                        and 1 <= bs <= _FA_MAX_B
                        and 1 <= dl <= _FA_MAX_K
                        and worker.guided_decoder is None
                        and worker.sa_enhancer is None
                        and not getattr(worker, "_auxiliary_state_handlers", None)
                        and worker._verifies_target_by_argmax()
                        and getattr(spec_metadata, "is_all_greedy_sample", False)
                        and not getattr(spec_metadata, "is_ragged_verify", False)
                        and spec_metadata.draft_tokens is not None
                        and spec_metadata.draft_tokens.is_contiguous()
                    ):
                        if logits.dim() == 1:
                            logits = logits.unsqueeze(0)
                        target_tokens = worker._sample_tokens_for_batch(
                            logits, spec_metadata, 0, bs
                        )
                        force = worker.force_num_accepted_tokens
                        is_warmup = (
                            spec_metadata.is_cuda_graph
                            and not torch.cuda.is_current_stream_capturing()
                        )
                        force_mode, base_total, frac = 0, 0, 0.0
                        counter = pool = spec_metadata.batch_indices_cuda
                        if force != 0.0 and not is_warmup:
                            int_part = int(force)
                            frac = force - int_part
                            base_total = min(int_part + 1, dl + 1)
                            if frac > 0.0 and base_total < dl + 1:
                                worker._ensure_force_accept_rng_state(target_tokens.device)
                                force_mode = 2
                                counter = worker._force_accept_rng_counter
                                pool = worker._force_accept_rng_pool
                            else:
                                force_mode = 1
                        accepted, num_accepted, draft0_ids = _fused_accept(
                            target_tokens,
                            spec_metadata.draft_tokens,
                            counter,
                            pool,
                            batch_size=bs,
                            draft_len=dl,
                            force_mode=force_mode,
                            base_total=base_total,
                            frac=frac,
                            counter_stride=_spec_iface._FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                            slot_stride=_spec_iface._FORCE_ACCEPT_RNG_SLOT_STRIDE,
                            pool_size=_spec_iface._FORCE_ACCEPT_RNG_POOL_SIZE,
                        )
                        worker._fused_draft0_ids = draft0_ids
                        return accepted, num_accepted
                    return orig_accept(input_ids, logits, attn_metadata, spec_metadata)

                def _shortcut_prepare_1st(
                    input_ids,
                    position_ids,
                    hidden_states,
                    accepted_tokens,
                    attn_metadata,
                    spec_metadata,
                    draft_model,
                ):
                    ids0 = worker._fused_draft0_ids
                    if ids0 is not None:
                        worker._fused_draft0_ids = None
                        return {
                            "input_ids": ids0,
                            "position_ids": position_ids,
                            "hidden_states": hidden_states,
                            "attn_metadata": attn_metadata,
                            "spec_metadata": spec_metadata,
                        }
                    return orig_prep1(
                        input_ids,
                        position_ids,
                        hidden_states,
                        accepted_tokens,
                        attn_metadata,
                        spec_metadata,
                        draft_model,
                    )

                worker.sample_and_accept_draft_tokens = _shortcut_sample_and_accept
                worker.prepare_1st_drafter_inputs = _shortcut_prepare_1st

    def set_guided_decoder(self, guided_decoder: Any) -> bool:
        return self.spec_worker is not None and self.spec_worker.set_guided_decoder(guided_decoder)

    def _prepare_bcg_step(self, md: Any) -> None:
        core = self.model
        live = int(md.num_tokens)
        if live and not core._cache_bound:
            core._bind_cache_layout(md)
        core._bcg_md = md
        core._bcg_live = live
        is_dec = md.num_contexts == 0
        core._bcg_step = attention_step_args(md, n_rows=live, decode=is_dec) if live else None
        core._bcg_plan = core.index.plan(md, live) if live and core.index is not None else None
        core._bcg_gdp_step = prepare_gdp_step(md, live, m=core.m) if live and core.has_gdp else None
        core._bcg_ag_state.clear()
        core._bcg_prepped = True

    def prepare_breakable_cuda_graph_replay(self, kwargs: Mapping[str, Any]) -> None:
        core = self.model
        if core._bcg_prepped:
            core._bcg_prepped = False
            return
        md = kwargs.get("attn_metadata")
        if md is not None:
            self._prepare_bcg_step(md)
            core._bcg_prepped = False

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_context_logits: bool = False,
        spec_metadata: Any = None,
        lora_params: Any = None,
        **kwargs: Any,
    ) -> Any:
        if is_in_breakable_cuda_graph():
            self._prepare_bcg_step(attn_metadata)
        try:
            if self.spec_worker is None:
                if getattr(attn_metadata, "padded_num_tokens", None) is None:
                    return super().forward(
                        attn_metadata,
                        input_ids,
                        position_ids,
                        inputs_embeds,
                        return_context_logits,
                        None if not self.model.is_last_pp else spec_metadata,
                        lora_params,
                        **kwargs,
                    )
                hidden = self.model(
                    attn_metadata=attn_metadata,
                    input_ids=input_ids,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    lora_params=lora_params,
                )
                hidden = hidden[: int(attn_metadata.num_tokens)]
                return self.logits_processor(
                    hidden, self.lm_head, attn_metadata, return_context_logits
                )
            if spec_metadata is None:
                raise ValueError("MTP requires speculative decoding metadata.")
            hidden = self.model(
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                lora_params=lora_params,
            )
        finally:
            self.model._bcg_ag_state.clear()
            self.model._bcg_prepped = False
        if getattr(attn_metadata, "padded_num_tokens", None) is not None:
            live = int(attn_metadata.num_tokens)
            hidden = hidden[:live]
            if input_ids is not None:
                input_ids = input_ids[:live]
            if position_ids is not None:
                position_ids = position_ids[..., :live]
        gather_hidden = hidden[spec_metadata.gather_ids]
        use_dep_verify_argmax = (
            self._dep_draft_head is not None
            and attn_metadata.num_contexts == 0
            and not return_context_logits
            and getattr(spec_metadata, "is_all_greedy_sample", False)
            and not getattr(spec_metadata, "return_generation_logits", False)
            and getattr(spec_metadata, "runtime_draft_len", 0) > 0
            and self.spec_worker.guided_decoder is None
            and self.spec_worker._verifies_target_by_argmax()
            and self._dep_draft_head.supports(gather_hidden.shape[0])
        )
        if use_dep_verify_argmax:
            self.spec_worker._dep_precomputed_tokens = self._dep_draft_head.sample(gather_hidden)
            logits = torch.empty((0, 0), dtype=hidden.dtype, device=hidden.device)
        else:
            logits = self.logits_processor(gather_hidden, self.lm_head, attn_metadata, True)
        try:
            return self.spec_worker(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden,
                logits=logits,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_model=self.draft_model,
                resource_manager=kwargs.get("resource_manager"),
            )
        finally:
            if hasattr(self.spec_worker, "_dep_precomputed_tokens"):
                self.spec_worker._dep_precomputed_tokens = None
            if hasattr(self.spec_worker, "_fused_draft0_ids"):
                self.spec_worker._fused_draft0_ids = None

    def load_weights(self, weights: Mapping[str, Any], *args: Any, **kwargs: Any) -> None:
        self.weight_loader(self, weights)

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        self.model.build_layer_views()
        if isinstance(self.lm_head, DepShardedLmHeadSm90):
            self.lm_head.ensure_lamport(self.lm_head.weight.device)
