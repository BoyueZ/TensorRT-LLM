# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed text decoder with wide residual connections, GDP and shortcut MoE."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.distributed.allreduce_helper import force_all_reduce_deterministic
from tensorrt_llm._torch.modeling_v2._features import MoeLoadBalancer, PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import EplbLayer, EplbLayers, eplb_call
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.logits_cast import widen_logits_to_fp32
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.peft.lora.layer import LoraLayer, LoraModuleType
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.logger import logger

from .attention_metadata import attention_step_args
from .gdp import gdp_mixer
from .gdp_replay import prepare_replay_weights
from .indexer import IndexState
from .lora import ShortcutLoraOwner
from .moe import clamped_relu2, grouped_experts, routing_weights
from .ops import act_quant
from .ops.gemm.fp8_nvfp4_out import (
    _ENABLED as _USE_FP8_NVFP4_OUT,
    fp8_low_m_nvfp4_out,
)
from .ops.gemm.nvfp4_low_m_push import (
    TpPushedPending,
    build_tp_push_ring,
    can_nvfp4_low_m_push,
    nvfp4_low_m_push,
    rubin_poll_only_wide_residual,
)
from .ops.moe.dep_lamport import (
    build_dep_lamport,
    build_dep_lamport_ragged,
    build_dep_lmhead_lamport,
    dep_lamport_allgather,
    dep_lamport_allgather_nvfp4,
    dep_lamport_allgather_ragged,
    dep_lamport_allgather_ragged_nvfp4,
    dep_lamport_reducescatter,
    dep_lamport_reducescatter_ragged,
    dep_lamport_reducescatter_ragged_rmsnorm,
    dep_lamport_reducescatter_rmsnorm,
    dep_lmhead_allgather_fp8,
    dep_lmhead_alltoall_transpose,
    dep_lmhead_argmax_exchange,
)
from .ops.moe.small_m_experts import small_m_spare_sms
from .ops.moe.tp_lamport import (
    MAX_NVLS_ROWS,
    TpPending,
    build_tp_lamport_ring,
    tp_lamport_ar_rmsnorm,
    tp_lamport_ar_wide_residual,
    tp_lamport_argmax_exchange,
    tp_overlap_spare_sms,
    warmup_tp_lamport,
)
from .ops.rms_norm import row_rms_norm, supports_row_rms_norm
from .ops.router import fused_router
from .ops.rubin_tcgen05 import is_sm107, register_fi_side_stream, tuned_fp8_gemm_sm107
from .ops.wide_residual import wide_residual_reads

_FIXED_LAUNCH_ROWS = 128

#: Load-time performance switches (read once at module load; never queried per step).
_USE_FUSED_EXPERTS = os.environ.get("TLLM_SHORTCUT_FUSED_EXPERTS", "1") == "1"
_USE_DEP_LAMPORT = os.environ.get("TLLM_SHORTCUT_DEP_LAMPORT", "1") == "1"
_USE_DEP_LAMPORT_NVFP4 = os.environ.get("TLLM_SHORTCUT_DEP_LAMPORT_NVFP4", "1") == "1"
_USE_DEP_LAMPORT_RAGGED = os.environ.get("TLLM_SHORTCUT_DEP_LAMPORT_RAGGED", "1") == "1"
_USE_TP_NVFP4_PUSH = os.environ.get("TLLM_SHORTCUT_TP_NVFP4_PUSH", "1") == "1"
_TP_PUSH_MAX_ROWS = int(os.environ.get("TLLM_SHORTCUT_TP_PUSH_MAX_ROWS", "32"))
_IS_CTX_ROLE = os.environ.get("TRTLLM_DISAGG_ROLE") == "context"
_DEP_LAMPORT_RAGGED_MAX_RANK = int(
    os.environ.get("TLLM_SHORTCUT_DEP_LAMPORT_RAGGED_MAX_RANK", "16384")
)
_DEP_LAMPORT_RAGGED_MAX_TOTAL = int(
    os.environ.get("TLLM_SHORTCUT_DEP_LAMPORT_RAGGED_MAX_TOTAL", "65536")
)
_USE_MOE_OVERLAP = os.environ.get("TLLM_SHORTCUT_MOE_OVERLAP", "1") == "1"
_USE_BREAKABLE_PREFILL = os.environ.get("TLLM_SHORTCUT_BREAKABLE_PREFILL", "0") == "1"
_USE_BCG_MOE_OVERLAP = os.environ.get("TLLM_SHORTCUT_BCG_MOE_OVERLAP", "1") == "1"
_USE_BCG_EAGER_MOE = os.environ.get("TLLM_SHORTCUT_BCG_EAGER_MOE", "0") == "1"
_USE_DEP_PREFILL_OVERLAP = os.environ.get("TLLM_SHORTCUT_DEP_PREFILL_OVERLAP", "1") == "1"
_DEP_PREFILL_OVERLAP_MAX_TOTAL = int(
    os.environ.get("TLLM_SHORTCUT_DEP_PREFILL_OVERLAP_MAX_TOTAL", "0")
)
_USE_MNNVL_AR = os.environ.get("TLLM_SHORTCUT_MNNVL_AR", "1") == "1"
_MNNVL_AR_MAX_ROWS = int(os.environ.get("TLLM_SHORTCUT_MNNVL_AR_MAX_ROWS", "512"))
_MNNVL_AR_MIN_ROWS = int(os.environ.get("TLLM_SHORTCUT_MNNVL_AR_MIN_ROWS", "64"))
_USE_DEP_SHARDED_LM_HEAD = os.environ.get("TLLM_SHORTCUT_DEP_SHARDED_LM_HEAD", "1") == "1"
_USE_DEP_LMHEAD_LAMPORT = os.environ.get("TLLM_SHORTCUT_DEP_LMHEAD_LAMPORT", "1") == "1"
_USE_DEP_DRAFT_HEAD = os.environ.get("TLLM_SHORTCUT_DEP_DRAFT_HEAD", "1") == "1"
_USE_FUSED_ACCEPT = os.environ.get("TLLM_SHORTCUT_FUSED_ACCEPT", "1") == "1"
_USE_DEP_RS_NORM = os.environ.get("TLLM_SHORTCUT_DEP_RS_NORM", "1") == "1"
_TP_LAMPORT_ENV = os.environ.get("TLLM_SHORTCUT_TP_LAMPORT", "").strip()
_TP_LAM_MAX_ROWS = int(os.environ.get("TLLM_SHORTCUT_TP_LAMPORT_MAX_ROWS", "96"))
_USE_TP_DRAFT_HEAD = os.environ.get("TLLM_SHORTCUT_TP_DRAFT_HEAD", "0") == "1"


def _tp_lamport_enabled(device: torch.device | None = None) -> bool:
    if _TP_LAMPORT_ENV != "":
        return _TP_LAMPORT_ENV == "1"
    return is_sm107(device)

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


def fused_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None, plan: Any = None
) -> torch.Tensor:
    """``rms_norm(x.to(weight.dtype), weight, eps)`` in one launch where the fused kernel applies.

    The kernel reads an FP32 ``x`` directly; ``out`` may be a strided view to write into. With a
    ``plan`` the rows also carry their quantized form for the next projection.
    """
    if x.is_cuda and supports_row_rms_norm(x, weight, out=out):
        return row_rms_norm(x, weight, eps, out=out, plan=plan)
    result = rms_norm(x.to(weight.dtype), weight, eps)
    return result if out is None else out.copy_(result)


def add_rms_norm(
    x: torch.Tensor,
    addends: tuple[torch.Tensor, ...],
    weight: torch.Tensor,
    eps: float,
    *,
    keep_sum: bool = True,
    fused: bool = True,
    plan: Any = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """``(x + delta, rms_norm(x + delta))`` with ``delta = addends[0] (+ addends[1])`` in BF16.

    One launch where the fused kernel applies (``fused``); the sum is None without ``keep_sum``.
    """
    if fused and x.is_cuda and supports_row_rms_norm(x, weight, addends):
        result = row_rms_norm(x, weight, eps, addends, keep_sum, plan=plan)
        return result[::-1] if keep_sum else (None, result)
    delta = addends[0] if len(addends) == 1 else addends[0] + addends[1]
    summed = x + delta
    return (summed if keep_sum else None), rms_norm(summed, weight, eps)


def embedding_ids(input_ids: torch.Tensor) -> torch.Tensor:
    """Embedding lookups take int32 and int64 ids as they are; others go through int64."""
    return input_ids if input_ids.dtype in (torch.int32, torch.int64) else input_ids.long()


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


def _verify_single_node_tp8_mpi(world_size: int) -> bool:
    """Return True for an unsplit host-local MPI session, False for a valid split session."""
    from mpi4py import MPI

    from tensorrt_llm import _bootstrap
    from tensorrt_llm._utils import global_mpi_size, mpi_disabled, mpi_rank, mpi_world_size
    from tensorrt_llm.bindings import BuildInfo, MpiComm

    libs = getattr(torch.classes, "loaded_libraries", ())
    has_th = any(os.path.basename(p) in ("libth_common.so", "th_common.dll") for p in libs)
    ready = (
        not mpi_disabled()
        and os.getenv("TRT_LLM_NO_LIB_INIT", "0") != "1"
        and BuildInfo.ENABLE_MULTI_DEVICE
        and getattr(_bootstrap, "_inited", False)
        and has_th
        and MPI.Is_initialized()
        and not MPI.Is_finalized()
    )
    if not ready or mpi_world_size() != world_size or global_mpi_size() < world_size:
        raise RuntimeError("Single-node 8-rank TP requires an initialized MPI instance.")
    if MpiComm.size() != world_size or MpiComm.rank() != mpi_rank():
        raise RuntimeError("Single-node 8-rank TP requires a synchronized C++ MPI session.")
    if global_mpi_size() > world_size:
        return False
    local_size = MpiComm.local_size()
    if local_size != world_size:
        raise RuntimeError(
            f"Single-node 8-rank TP requires {world_size} local MPI ranks; got {local_size}."
        )
    return True


class _TokenEmbeddings(nn.Module):
    """Use the decoder's vocabulary table, including after meta materialization."""

    def __init__(self, weights: nn.ParameterDict) -> None:
        super().__init__()
        # Storing the ParameterDict here would register it as a second child module.
        self._get_weight = partial(weights.__getitem__, "embed")
        self.num_embeddings, self.embedding_dim = weights["embed"].shape

    @property
    def weight(self) -> torch.Tensor:
        return self._get_weight()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(input_ids.long(), self.weight)


class ShortcutDecoder(DecoderModel):
    # Opt-in breakable mixed/prefill CUDA graph (TLLM_SHORTCUT_BREAKABLE_PREFILL=1).
    supports_prefill_cuda_graph = _USE_BREAKABLE_PREFILL
    nvfp4_kv = False

    def __init__(self, model_config: Any) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        dt = model_config.torch_dtype
        self._mapping = mapping
        self._dep_lam = None
        self._dep_lam_rag = None
        self._tp_lam_main = None
        self._tp_lam_push = None
        self._tp_lam_moe = None
        self._tp_lam_arg = None
        self._mnnvl_ar = None
        self._moe_stream = None
        self._fork_evs = None
        self._join_evs = None
        self._ar1_evs = None
        self._ar2_evs = None
        self._bcg_md = None
        self._bcg_live = 0
        self._bcg_step = None
        self._bcg_plan = None
        self._bcg_prepped = False

        @eager_on_graph
        def _bcg_gdp_break(layer_idx: int, proj: torch.Tensor, out_buf: torch.Tensor) -> None:
            md = self._bcg_md
            live = self._bcg_live
            if live == 0:
                out_buf.zero_()
                return
            p = self._layers[layer_idx]
            out_live = gdp_mixer(
                self, p, None, md, layer_idx, projection=proj[:live], out_buf=out_buf[:live]
            )
            if out_live.data_ptr() != out_buf.data_ptr():
                out_buf[:live].copy_(out_live)
            if live < out_buf.shape[0]:
                out_buf[live:].zero_()

        @eager_on_graph
        def _bcg_gdp_break_nvfp4(
            layer_idx: int,
            proj: torch.Tensor,
            out_buf: torch.Tensor,
            q_data: torch.Tensor,
            q_sf: torch.Tensor,
        ) -> None:
            md = self._bcg_md
            live = self._bcg_live
            if live == 0:
                out_buf.zero_()
                q_data.zero_()
                q_sf.zero_()
                return
            p = self._layers[layer_idx]
            plan_g = p["plan_gdp_out"]
            qbuf = act_quant.Quantized(plan_g, q_data, q_sf)
            out_live = gdp_mixer(
                self,
                p,
                None,
                md,
                layer_idx,
                projection=proj[:live],
                out_buf=out_buf[:live],
                qbuf=qbuf,
            )
            if out_live.data_ptr() != out_buf.data_ptr():
                out_buf[:live].copy_(out_live)
            if getattr(out_live, act_quant._ATTR, None) is qbuf:
                if live < out_buf.shape[0]:
                    q_data[live:].zero_()
                    tile_end = (
                        ((live + 127) // 128)
                        * 128
                        * act_quant.padded_scale_cols(out_buf.shape[1])
                    )
                    if tile_end < q_sf.numel():
                        q_sf[tile_end:].zero_()
            else:
                if live < out_buf.shape[0]:
                    out_buf[live:].zero_()
                from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import (
                    fp4_quantize,
                )

                qd, qs = fp4_quantize(out_buf, plan_g.scale, 16)
                q_data.copy_(qd)
                q_sf.copy_(qs.view(-1))

        @eager_on_graph
        def _bcg_attn_break(
            layer_idx: int, qkv: torch.Tensor, iq_ik: torch.Tensor, out_buf: torch.Tensor
        ) -> None:
            md = self._bcg_md
            live = self._bcg_live
            if live == 0:
                out_buf.zero_()
                return
            p = self._layers[layer_idx]
            plan = self._bcg_plan
            iq = ik = None
            if plan is not None:
                iq, ik = iq_ik[:live].split(self.index_dim, dim=-1)
                if not self.nvfp4_kv:
                    plan.store(layer_idx, ik)
            if self.nvfp4_kv:
                out_live = plan.attend_nvfp4(
                    layer_idx, qkv[:live], iq, p["kv_scales"], p["inv_kv_scales"], index_k=ik
                )
            else:
                out_live = out_buf[:live]
                args = dict(
                    local_layer_idx=self._kv_layer[layer_idx],
                    num_heads=self.heads_q,
                    num_kv_heads=self.heads_kv,
                    head_size=self.head_dim,
                    attention_window_size=md.max_seq_len,
                    **self._bcg_step,
                    **_CALL_CONSTANTS,
                )
                if plan is not None and plan.sparse:
                    plan.attend(qkv[:live], out_live, plan.select(layer_idx, iq), args)
                else:
                    thop_attention(q=qkv[:live], output=out_live, **args)
            if out_live.data_ptr() != out_buf.data_ptr():
                out_buf[:live].copy_(out_live)
            if live < out_buf.shape[0]:
                out_buf[live:].zero_()

        def _bcg_fork_live_moe(
            layer_idx: int,
            routed_in: torch.Tensor,
            routed_buf: torch.Tensor,
            main_stream: torch.cuda.Stream,
        ) -> None:
            md = self._bcg_md
            live = self._bcg_live
            p = self._layers[layer_idx]
            n_pad = routed_in.shape[0]
            all_rt = getattr(md, "all_rank_num_tokens", None) if md is not None else None
            if (
                all_rt is not None
                and len(all_rt) == self.dp_size
                and int(all_rt[self.dp_rank]) == live
                and all(int(x) > 0 for x in all_rt)
            ):
                live_sizes = [int(x) for x in all_rt]
                use_live = True
            else:
                live_sizes = [n_pad] * self.dp_size
                use_live = False
            moe_stream = self._moe_stream
            self._fork_evs[layer_idx].record(main_stream)
            moe_stream.wait_event(self._fork_evs[layer_idx])
            r_in = routed_in[:live] if use_live else routed_in
            r_in.record_stream(moe_stream)
            routed_buf.record_stream(moe_stream)
            with torch.cuda.stream(moe_stream):
                if (
                    len(set(live_sizes)) == 1
                    and self._dep_lam is not None
                    and self._dep_lam.fits_rows(live_sizes[0])
                ):
                    routed_out = self._moe_routed_dep_lamport(p, r_in)
                else:
                    rag = (
                        live_sizes
                        if (self._dep_lam_rag is not None and self._dep_lam_rag.fits_sizes(live_sizes))
                        else None
                    )
                    sz_arg = None if len(set(live_sizes)) == 1 else live_sizes
                    routed_out = self._moe_routed_dep_nccl(p, r_in, sz_arg, rag)
                if use_live:
                    if live > 0:
                        routed_buf[:live].copy_(routed_out)
                    if live < n_pad:
                        routed_buf[live:].zero_()
                else:
                    routed_buf.copy_(routed_out)
                self._join_evs[layer_idx].record(moe_stream)

        @eager_on_graph
        def _bcg_gdp_moe_break(
            layer_idx: int,
            proj: torch.Tensor,
            out_buf: torch.Tensor,
            routed_in: torch.Tensor,
            routed_buf: torch.Tensor,
        ) -> None:
            main_stream = torch.cuda.current_stream(proj.device)
            _bcg_fork_live_moe(layer_idx, routed_in, routed_buf, main_stream)
            md = self._bcg_md
            live = self._bcg_live
            if live == 0:
                out_buf.zero_()
            else:
                p = self._layers[layer_idx]
                out_live = gdp_mixer(
                    self, p, None, md, layer_idx, projection=proj[:live], out_buf=out_buf[:live]
                )
                if out_live.data_ptr() != out_buf.data_ptr():
                    out_buf[:live].copy_(out_live)
                if live < out_buf.shape[0]:
                    out_buf[live:].zero_()
            main_stream.wait_event(self._join_evs[layer_idx])

        @eager_on_graph
        def _bcg_gdp_moe_break_nvfp4(
            layer_idx: int,
            proj: torch.Tensor,
            out_buf: torch.Tensor,
            q_data: torch.Tensor,
            q_sf: torch.Tensor,
            routed_in: torch.Tensor,
            routed_buf: torch.Tensor,
        ) -> None:
            main_stream = torch.cuda.current_stream(proj.device)
            _bcg_fork_live_moe(layer_idx, routed_in, routed_buf, main_stream)
            md = self._bcg_md
            live = self._bcg_live
            if live == 0:
                out_buf.zero_()
                q_data.zero_()
                q_sf.zero_()
            else:
                p = self._layers[layer_idx]
                plan_g = p["plan_gdp_out"]
                qbuf = act_quant.Quantized(plan_g, q_data, q_sf)
                out_live = gdp_mixer(
                    self,
                    p,
                    None,
                    md,
                    layer_idx,
                    projection=proj[:live],
                    out_buf=out_buf[:live],
                    qbuf=qbuf,
                )
                if out_live.data_ptr() != out_buf.data_ptr():
                    out_buf[:live].copy_(out_live)
                if getattr(out_live, act_quant._ATTR, None) is qbuf:
                    if live < out_buf.shape[0]:
                        q_data[live:].zero_()
                        tile_end = (
                            ((live + 127) // 128)
                            * 128
                            * act_quant.padded_scale_cols(out_buf.shape[1])
                        )
                        if tile_end < q_sf.numel():
                            q_sf[tile_end:].zero_()
                else:
                    if live < out_buf.shape[0]:
                        out_buf[live:].zero_()
                    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import (
                        fp4_quantize,
                    )

                    qd, qs = fp4_quantize(out_buf, plan_g.scale, 16)
                    q_data.copy_(qd)
                    q_sf.copy_(qs.view(-1))
            main_stream.wait_event(self._join_evs[layer_idx])

        @eager_on_graph
        def _bcg_attn_moe_break(
            layer_idx: int,
            qkv: torch.Tensor,
            iq_ik: torch.Tensor,
            out_buf: torch.Tensor,
            routed_in: torch.Tensor,
            routed_buf: torch.Tensor,
        ) -> None:
            main_stream = torch.cuda.current_stream(qkv.device)
            _bcg_fork_live_moe(layer_idx, routed_in, routed_buf, main_stream)
            md = self._bcg_md
            live = self._bcg_live
            if live == 0:
                out_buf.zero_()
            else:
                p = self._layers[layer_idx]
                plan = self._bcg_plan
                iq = ik = None
                if plan is not None:
                    iq, ik = iq_ik[:live].split(self.index_dim, dim=-1)
                    if not self.nvfp4_kv:
                        plan.store(layer_idx, ik)
                if self.nvfp4_kv:
                    out_live = plan.attend_nvfp4(
                        layer_idx, qkv[:live], iq, p["kv_scales"], p["inv_kv_scales"], index_k=ik
                    )
                else:
                    out_live = out_buf[:live]
                    args = dict(
                        local_layer_idx=self._kv_layer[layer_idx],
                        num_heads=self.heads_q,
                        num_kv_heads=self.heads_kv,
                        head_size=self.head_dim,
                        attention_window_size=md.max_seq_len,
                        **self._bcg_step,
                        **_CALL_CONSTANTS,
                    )
                    if plan is not None and plan.sparse:
                        plan.attend(qkv[:live], out_live, plan.select(layer_idx, iq), args)
                    else:
                        thop_attention(q=qkv[:live], output=out_live, **args)
                if out_live.data_ptr() != out_buf.data_ptr():
                    out_buf[:live].copy_(out_live)
                if live < out_buf.shape[0]:
                    out_buf[live:].zero_()
            main_stream.wait_event(self._join_evs[layer_idx])

        self._bcg_gdp_break = _bcg_gdp_break
        self._bcg_gdp_break_nvfp4 = _bcg_gdp_break_nvfp4
        self._bcg_attn_break = _bcg_attn_break
        self._bcg_gdp_moe_break = _bcg_gdp_moe_break
        self._bcg_gdp_moe_break_nvfp4 = _bcg_gdp_moe_break_nvfp4
        self._bcg_attn_moe_break = _bcg_attn_moe_break
        self.attn_dp = mapping.enable_attention_dp
        tp = 1 if self.attn_dp else mapping.tp_size
        tp_rank = 0 if self.attn_dp else mapping.tp_rank
        self.tp_size = tp
        self.dp_size = mapping.tp_size if self.attn_dp else 1
        self.tp_group = list(mapping.tp_group)
        self.deterministic_allreduce = force_all_reduce_deterministic()
        # A request's output is independent of the requests batched with it only under
        # FORCE_DETERMINISTIC=1. The fixed launch shapes this takes cost throughput.
        self.batch_invariant = os.getenv("FORCE_DETERMINISTIC", "0") == "1"
        self._blend_streams = (
            self._blend_streams_ordered if self.batch_invariant else self._blend_streams_matmul
        )
        if mapping.tp_size > 1:
            self.allreduce_args = allreduce_group_args(
                mapping, strategy=int(AllReduceStrategy.NCCL)
            )
            if self.tp_size > 1 and not self.deterministic_allreduce and not self.batch_invariant:
                raw_strategy = getattr(model_config, "allreduce_strategy", AllReduceStrategy.AUTO)
                raw_strategy = AllReduceStrategy.AUTO if raw_strategy is None else raw_strategy
                strategy = (
                    AllReduceStrategy[raw_strategy.upper()]
                    if isinstance(raw_strategy, str)
                    else AllReduceStrategy(int(raw_strategy))
                )
                if strategy in (AllReduceStrategy.UB, AllReduceStrategy.LOWPRECISION):
                    raise ValueError(
                        f"allreduce_strategy={strategy.name} is not supported by ShortcutDecoder."
                    )
                tp_spans_nodes = any(
                    mapping.get_node_rank(r) != mapping.node_rank for r in mapping.tp_group
                )
                is_8gpu_tp = mapping.world_size == 8 and self.tp_size == 8
                if tp_spans_nodes or (is_8gpu_tp and strategy == AllReduceStrategy.NCCL_SYMMETRIC):
                    if strategy not in (AllReduceStrategy.AUTO, AllReduceStrategy.NCCL):
                        scope = "across nodes" if tp_spans_nodes else "for 8-rank attention-TP"
                        logger.warning_once(
                            f"Nemotron Shortcut runs allreduce_strategy={strategy.name} as NCCL "
                            f"{scope}.",
                            key=f"shortcut_allreduce_nccl_{scope}_{strategy.name}",
                        )
                    strategy = AllReduceStrategy.NCCL
                elif strategy in (AllReduceStrategy.MNNVL, AllReduceStrategy.SYMM_MEM):
                    logger.warning_once(
                        f"Nemotron Shortcut runs allreduce_strategy={strategy.name} as AUTO; "
                        f"its attention-TP all-reduce has no {strategy.name} kernel.",
                        key=f"shortcut_allreduce_{strategy.name}",
                    )
                    strategy = AllReduceStrategy.AUTO
                if is_8gpu_tp and not tp_spans_nodes and strategy != AllReduceStrategy.NCCL:
                    if not _verify_single_node_tp8_mpi(mapping.world_size):
                        if strategy != AllReduceStrategy.AUTO:
                            raise RuntimeError(
                                "Single-node 8-rank TP IPC requires an unsplit MPI instance."
                            )
                        logger.warning_once(
                            "Nemotron Shortcut runs allreduce_strategy=AUTO as NCCL in a split "
                            "MPI session.",
                            key="shortcut_allreduce_nccl_split_mpi_AUTO",
                        )
                        strategy = AllReduceStrategy.NCCL
                self.allreduce_args_auto = allreduce_group_args(mapping, strategy=int(strategy))
            else:
                self.allreduce_args_auto = self.allreduce_args
        else:
            self.allreduce_args = {}
            self.allreduce_args_auto = {}
        self.process_group = self.allreduce_args.get("process_group")
        self.dp_rank = mapping.tp_rank
        self.kinds = list(cfg.block_types)
        self.num_layers = len(self.kinds)
        self.has_gdp = any(kind in (_GDP, _GDP_MOE) for kind in self.kinds)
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
        self.moe_ep_size = ep
        self.moe_ep_rank = mapping.moe_ep_rank
        self.eplb = EplbLayers()
        self.eplb_host_copies: set[str] = set()
        self.expert_placements: dict[str, EplbLayer] = {}
        from tensorrt_llm._torch.modeling_v2._router_index import moe_eplb_mode

        if moe_eplb_mode(model_config) is not None:
            from .expert_placement import create_placements

            self.eplb, self.expert_placements = create_placements(
                model_config,
                self.kinds,
                (_ATTN_MOE, _GDP_MOE),
                self.num_experts,
                self.topk,
            )

        attention_layers = [i for i, kind in enumerate(self.kinds) if kind == _ATTN_MOE]
        if self.mtp_enabled:
            attention_layers.append(self.num_layers)
        self.index = (
            IndexState(
                self.index_topk,
                attention_layers,
                self.num_sms,
                index_dim=self.index_dim,
                batch_invariant=self.batch_invariant,
                nvfp4_kv=self.nvfp4_kv,
                heads_per_kv=self.heads_q // self.heads_kv,
                kv_heads=self.heads_kv,
                head_dim=self.head_dim,
                mapping=mapping,
            )
            if self.index_topk is not None
            else None
        )
        self.slices = dict(
            tp_rank=tp_rank, moe_ep_rank=mapping.moe_ep_rank, moe_tp_rank=mapping.moe_tp_rank
        )

        def P(*shape: int, dtype: torch.dtype = dt) -> nn.Parameter:
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        H, f32 = self.hidden, torch.float32
        w = nn.ParameterDict()
        for i, kind in enumerate(self.kinds):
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
        if self.mtp_enabled:
            for name in ("enorm", "hnorm", "norm_in", "final_norm"):
                w["mtp_" + name] = P(H)
            self._declare_matrix(w, "mtp_eh", (H, 2 * H), P)
            self._declare_attention(w, "mtp_", P)
            self._declare_moe(w, "mtp_", P)
        w["readout"] = P(self.streams, dtype=f32)
        w["final_norm"] = P(H)
        w["embed"] = P(cfg.vocab_size, H)

        self.adapters = nn.ModuleDict()
        if model_config.lora_config is not None:
            for i, kind in enumerate(self.kinds):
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
        self.warmup_placements: dict[str, tuple[Any, int, Any]] = {}
        if self.expert_placements:
            from .expert_placement import register_warmup_placements

            self.warmup_placements = register_warmup_placements(self)
        self.embed_tokens = _TokenEmbeddings(self.w)
        self._layers = None
        self._kv_layer = {}
        self.prefill_target = PrefillTarget(self)
        self.decode_target = DecodeTarget(self)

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
        return weight.t() if weight.ndim == 2 else weight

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

    def slot_weights(self, prefix: str) -> dict[str, nn.Parameter]:
        """Per-slot expert weights and scales registered for online migration."""
        head = f"{prefix}experts_"
        return {
            name.removeprefix(head): param
            for name, param in self.w.items()
            if name.startswith(head)
        }

    def bind_eplb_slots(self) -> None:
        """Bind online EPLB slot storage before views capture parameter addresses."""
        for prefix, eplb in self.expert_placements.items():
            if eplb.online and prefix not in self.eplb_host_copies:
                raise RuntimeError(
                    f"Online expert placement of {prefix} has no host expert copies; only "
                    "loading the checkpoint with load_format=AUTO shares them."
                )
            eplb.bind_slots(self.slot_weights(prefix))

    def build_layer_views(self) -> None:
        """Build matrix views and FP32 stream factors after loading the parameters."""
        w = self.w
        layers = []
        for i, kind in enumerate(self.kinds):
            p = {"kind": kind, "norm_in": w[f"l{i}_norm_in"]}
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
                prepare_replay_weights(p, self.gdp_g_clamp_value)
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
        for p in layers:
            self._add_quant_plans(p)
        self._layers = layers
        self._bcg_eplb_body_layers = (
            sum(1 for p in layers if p.get("placement") is not None)
            if self.eplb._online
            else 0
        )
        self._readout = torch.sigmoid(w["readout"])
        if self.mtp_enabled:
            self.mtp = {
                name: w["mtp_" + name] for name in ("enorm", "hnorm", "norm_in", "final_norm")
            }
            self.mtp["kind"] = _ATTN_MOE
            self.mtp["eh"] = self._matrix_view("mtp_eh")
            self.mtp["plan_eh"] = self._quant_plan(self.mtp["eh"])
            self.mtp.update(self._attention_views("mtp_"))
            self.mtp.update(self._moe_views("mtp_"))
            self._add_quant_plans(self.mtp)

    def _run_bcg_gdp(self, layer_idx: int, p: Mapping[str, Any], proj: torch.Tensor) -> torch.Tensor:
        n_rows = proj.shape[0]
        g_buf = proj.new_empty((n_rows, self.gdp_v))
        plan_g = p.get("plan_gdp_out")
        if (
            plan_g is not None
            and plan_g.kind == act_quant.NVFP4
            and plan_g.wants(n_rows)
            and not self.batch_invariant
            and self.gdp_dv == 64
            and proj.is_cuda
            and proj.dtype == torch.bfloat16
            and (proj.stride(0) * 2) % 16 == 0
            and p["gdp_norm"].data_ptr() % 16 == 0
        ):
            qbuf = act_quant.buffers(plan_g, n_rows, self.gdp_v, proj.device)
            self._bcg_gdp_break_nvfp4(layer_idx, proj, g_buf, qbuf.data, qbuf.scales)
            act_quant.attach(g_buf, qbuf)
        else:
            self._bcg_gdp_break(layer_idx, proj, g_buf)
        return g_buf

    def _run_bcg_gdp_moe(
        self,
        layer_idx: int,
        p: Mapping[str, Any],
        proj: torch.Tensor,
        routed_in: torch.Tensor,
        routed_buf: torch.Tensor,
    ) -> torch.Tensor:
        n_rows = proj.shape[0]
        g_buf = proj.new_empty((n_rows, self.gdp_v))
        plan_g = p.get("plan_gdp_out")
        if (
            plan_g is not None
            and plan_g.kind == act_quant.NVFP4
            and plan_g.wants(n_rows)
            and not self.batch_invariant
            and self.gdp_dv == 64
            and proj.is_cuda
            and proj.dtype == torch.bfloat16
            and (proj.stride(0) * 2) % 16 == 0
            and p["gdp_norm"].data_ptr() % 16 == 0
        ):
            qbuf = act_quant.buffers(plan_g, n_rows, self.gdp_v, proj.device)
            self._bcg_gdp_moe_break_nvfp4(
                layer_idx, proj, g_buf, qbuf.data, qbuf.scales, routed_in, routed_buf
            )
            act_quant.attach(g_buf, qbuf)
        else:
            self._bcg_gdp_moe_break(layer_idx, proj, g_buf, routed_in, routed_buf)
        return g_buf

    def _quant_plan(self, *consumers: Any) -> Any:
        """How a producer quantizes rows for these projections (``ops.act_quant``); None here."""
        return None

    def _quant_plan_only(self, *consumers: Any) -> Any:
        """QuantPlan whose consumers never read the BF16 buffer when quantized buffers exist."""
        plan = self._quant_plan(*consumers)
        if plan is None or bool(self.adapters):
            return plan
        return act_quant.QuantPlan(
            plan.kind, plan.scale, plan.consumers, plan.min_rows, skip_bf16=True
        )

    def _add_quant_plans(self, p: dict[str, Any]) -> None:
        """Producer-side quantization: each producer quantizes for the projections it feeds."""
        kind = p["kind"]
        if kind in (_GDP, _GDP_MOE):
            p["plan_x"] = self._quant_plan_only(p["gdp_in"])
        elif kind == _MLP:
            p["plan_x"] = self._quant_plan_only(p["up"])
            p["plan_down"] = self._quant_plan_only(p["down"])
        elif kind == _ATTN_MOE:
            p["plan_x"] = self._quant_plan_only(p["qkv"], p.get("idx"))
            p["plan_o"] = self._quant_plan(p["o"])
        if kind in (_ATTN_MOE, _GDP_MOE):
            # The router reads the same rows in BF16, which the producer keeps writing.
            plan_routed = self._quant_plan(p["fc1_latent"])
            if (
                not self.attn_dp
                and _USE_FP8_NVFP4_OUT
                and os.environ.get("SHORTCUT_RUBIN_FP8_NVFP4_PREQ", "1") == "1"
                and p.get("up_inv_scale_1") is not None
                and plan_routed is not None
                and plan_routed.kind == act_quant.FP8
                and plan_routed.min_rows > 1
            ):
                plan_routed = act_quant.QuantPlan(
                    plan_routed.kind, plan_routed.scale, plan_routed.consumers, 1
                )
            p["plan_routed"] = plan_routed
            p["plan_shared"] = self._quant_plan_only(p["shared_up"])
            p["plan_shared_down"] = self._quant_plan_only(p["shared_down"])
            p["plan_fc2"] = self._quant_plan_only(p["fc2_latent"])

    def _attention_views(self, prefix: str) -> dict[str, Any]:
        views = {"qkv": self._matrix_view(f"{prefix}qkv"), "o": self._matrix_view(f"{prefix}o")}
        if self.index_topk is not None:
            views["idx"] = self._matrix_view(f"{prefix}idx")
        return views

    def _moe_views(self, prefix: str) -> dict[str, Any]:
        w = self.w
        views = {"pre_moe_norm": w[f"{prefix}pre_moe_norm"]}
        views["placement"] = self.expert_placements.get(prefix)
        views["warmup_placement"] = self.warmup_placements.get(prefix)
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
        up, down = views["experts_up"], views["experts_down"]
        placement = views["placement"]
        if (
            placement is not None
            and (placement.online or prefix in self.warmup_placements)
            and hasattr(up, "uniform_input_scale")
        ):
            up.uniform_input_scale = bool(
                getattr(self, "uniform_expert_scales", {}).get(f"{prefix}experts_up", False)
            )
        views["expert_op"] = (
            grouped_experts if isinstance(up, torch.Tensor) else self._grouped_experts
        )
        can_nvfp4_input = (
            not isinstance(up, torch.Tensor)
            and not self.batch_invariant
            and getattr(up, "uniform_input_scale", False)
            and getattr(up, "live_scales", None) is None
            and getattr(down, "live_scales", None) is None
            and self.latent % 64 == 0
            and _USE_FUSED_EXPERTS
        )
        use_nvfp4_ag = can_nvfp4_input and _USE_DEP_LAMPORT_NVFP4
        views["use_nvfp4_ag"] = use_nvfp4_ag
        views["up_inv_scale_1"] = up.inverse_input_scale[:1] if can_nvfp4_input else None
        return views

    def _bind_cache_layout(self, md: Any) -> None:
        """Record where each attention block's KV lives in the pool, once."""
        manager = md.kv_cache_manager
        assert hasattr(manager, "mamba_layer_cache"), (
            f"{type(manager).__name__} holds no recurrent state; the engine did "
            "not treat this checkpoint as a hybrid linear-attention model"
        )
        kv_layer = {
            i: manager.layer_offsets[i] for i, kind in enumerate(self.kinds) if kind == _ATTN_MOE
        }
        mapping = md.host_kv_cache_pool_mapping.tolist()
        pools = {mapping[local][0] for local in kv_layer.values()}
        assert len(pools) == 1, f"one attention window class expected; pool ids {sorted(pools)}"
        self._kv_layer = kv_layer
        if self.index is not None:
            self.index.bind(md, self.w["final_norm"].device)
        if (
            self.attn_dp
            and not self.batch_invariant
            and self._dep_lam is None
            and _USE_DEP_LAMPORT
        ):
            self._dep_lam = build_dep_lamport(
                self._mapping,
                self.latent,
                self.topk,
                max_rows=640,
                device=self.w["final_norm"].device,
            )
            if _USE_DEP_LAMPORT_RAGGED:
                self._dep_lam_rag = build_dep_lamport_ragged(
                    self._mapping,
                    self.latent,
                    self.topk,
                    max_rank_rows=_DEP_LAMPORT_RAGGED_MAX_RANK,
                    max_total_rows=_DEP_LAMPORT_RAGGED_MAX_TOTAL,
                    device=self.w["final_norm"].device,
                )
        if (
            not self.attn_dp
            and self.tp_size in (2, 4, 8)
            and not self.batch_invariant
            and not self.deterministic_allreduce
            and self._tp_lam_main is None
            and _tp_lamport_enabled(self.w["final_norm"].device)
        ):
            dev = self.w["final_norm"].device
            nvls = is_sm107(dev)
            self._tp_lam_main = build_tp_lamport_ring(
                self._mapping,
                _TP_LAM_MAX_ROWS * (self.hidden // 2),
                dev,
                tag="main",
                use_nvls=nvls,
                bf16_sentinel=True,
            )
            self._tp_lam_moe = build_tp_lamport_ring(
                self._mapping,
                _TP_LAM_MAX_ROWS * self.latent,
                dev,
                tag="moe",
                use_nvls=nvls,
                bf16_sentinel=False,
            )
            if _USE_TP_DRAFT_HEAD:
                self._tp_lam_arg = build_tp_lamport_ring(
                    self._mapping,
                    8 * _TP_LAM_MAX_ROWS * 2,
                    dev,
                    tag="argmax",
                )
            warmup_tp_lamport(
                self._tp_lam_main,
                self._tp_lam_moe,
                self._tp_lam_arg,
                self.hidden,
                self.latent,
                self.eps,
                dev,
            )
            if (
                nvls
                and _USE_TP_NVFP4_PUSH
                and self.tp_size in (2, 4)
                and self._tp_lam_main is not None
                and self._tp_lam_push is None
                and _TP_PUSH_MAX_ROWS > 0
            ):
                self._tp_lam_push = build_tp_push_ring(
                    self._mapping,
                    self.hidden,
                    min(_TP_PUSH_MAX_ROWS, _TP_LAM_MAX_ROWS),
                    dev,
                )
        if not self.batch_invariant and self._moe_stream is None and _USE_MOE_OVERLAP:
            dev = self.w["final_norm"].device
            moe_prio = -1 if os.environ.get("TLLM_SHORTCUT_MOE_STREAM_HIGH_PRIO", "0") == "1" else 0
            self._moe_stream = torch.cuda.Stream(device=dev, priority=moe_prio)
            register_fi_side_stream(self._moe_stream)
            self._fork_evs = [torch.cuda.Event() for _ in range(len(self._layers))]
            self._join_evs = [torch.cuda.Event() for _ in range(len(self._layers))]
            self._ar1_evs = [torch.cuda.Event() for _ in range(len(self._layers))]
            self._ar2_evs = [torch.cuda.Event() for _ in range(len(self._layers))]
            logger.info(
                f"Nemotron Shortcut dual-stream MoE/mixer overlap active "
                f"(layers={len(self._layers)}, attn_dp={self.attn_dp}, stage2_tp={not self.attn_dp})"
            )
        if (
            self.tp_size > 1
            and not self.batch_invariant
            and not self.deterministic_allreduce
            and self._mnnvl_ar is None
            and _USE_MNNVL_AR
        ):
            try:
                from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import (
                    mnnvl_workspace_args,
                    workspace_bytes,
                )

                max_rows = _MNNVL_AR_MAX_ROWS
                min_rows = _MNNVL_AR_MIN_ROWS
                ws = mnnvl_workspace_args(
                    self._mapping, max_rows=max_rows, hidden=self.hidden, dtype=torch.bfloat16
                )
                have_bytes = ws["comm_buffer"].shape[-1] * ws["comm_buffer"].element_size()
                self._mnnvl_ar = (
                    ws["comm_buffer"],
                    ws["buffer_flags"],
                    ws["world"],
                    min_rows,
                    max_rows,
                    have_bytes,
                    workspace_bytes,
                )
                logger.info(
                    f"Nemotron Shortcut MNNVL BF16 AllReduce active: TP{ws['world']} "
                    f"rows=[{min_rows}, {max_rows}], buffer={have_bytes // (1 << 20)} MiB"
                )
            except Exception as error:  # noqa: BLE001 (fall back to stock allreduce)
                logger.warning(
                    f"Nemotron Shortcut MNNVL AllReduce init disabled "
                    f"({type(error).__name__}: {error})"
                )

    @staticmethod
    def _project(
        x: torch.Tensor, weight: Any, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[1]), dtype=out_dtype or x.dtype)
        return cublas_mm(x, weight, out_dtype=out_dtype)

    @staticmethod
    def _fixed_rows(
        op: Callable[..., torch.Tensor], x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return op(x, *args, **kwargs)
        rows_per_launch = _FIXED_LAUNCH_ROWS
        outputs = []
        for chunk in x.split(rows_per_launch):
            count = chunk.shape[0]
            if count < rows_per_launch:
                chunk = nn.functional.pad(chunk, (0, 0, 0, rows_per_launch - count))
            outputs.append(op(chunk.contiguous(), *args, **kwargs)[:count])
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def _apply_rows(
        self, op: Callable[..., torch.Tensor], x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        if not self.batch_invariant or x.shape[0] == 0:
            return op(x, *args, **kwargs)
        return self._fixed_rows(op, x, *args, **kwargs)

    def mm(
        self, x: torch.Tensor, weight: Any, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return self._apply_rows(self._project, x, weight, out_dtype=out_dtype)

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        norm = rms_norm if self.batch_invariant else fused_rms_norm
        return self._apply_rows(norm, x, weight, self.eps)

    def _norm_rounded(
        self, x: torch.Tensor, weight: torch.Tensor, plan: Any = None
    ) -> torch.Tensor:
        """``_norm(x.to(weight.dtype), weight)``; the fused kernel reads ``x`` as it is."""
        if self.batch_invariant:
            return self._norm(x.to(weight.dtype), weight)
        return fused_rms_norm(x, weight, self.eps, plan=plan)

    _grouped_experts = staticmethod(grouped_experts)

    @staticmethod
    def _identity_reduce(x: torch.Tensor) -> torch.Tensor:
        return x

    def tp_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return x
        x = x.contiguous()
        if self.deterministic_allreduce:
            gathered = allgather(x, None, self.tp_group, self.process_group)
            ranks = gathered.view(self.tp_size, *x.shape)
            total = ranks[0].float()
            for contribution in ranks[1:]:
                total = total + contribution.float()
            return total.to(x.dtype)
        if (
            self._mnnvl_ar is not None
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[1] == self.hidden
            and self._mnnvl_ar[3] <= x.shape[0] <= self._mnnvl_ar[4]
            and self._mnnvl_ar[6](x.shape[0], x.shape[1], self._mnnvl_ar[2], x.dtype)
            <= self._mnnvl_ar[5]
        ):
            return torch.ops.trtllm.mnnvl_fusion_allreduce(
                x,
                None,
                None,
                1e-6,
                self._mnnvl_ar[0],
                self._mnnvl_ar[1],
                False,
                None,
                int(AllReduceFusionOp.NONE),
                trigger_completion_at_end=False,
            )[0]
        return allreduce(
            x,
            residual=None,
            norm_weight=None,
            scale=None,
            bias=None,
            op=int(AllReduceFusionOp.NONE),
            eps=0.0,
            trigger_completion_at_end=False,
            **self.allreduce_args_auto,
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

    def _try_tp_nvfp4_push(self, x: torch.Tensor, proj: Any) -> bool:
        ring = self._tp_lam_push
        if (
            ring is None
            or x.dtype != torch.bfloat16
            or not hasattr(proj, "block_scales")
            or not hasattr(proj, "inverse_input_scale")
            or not hasattr(proj, "alpha")
            or getattr(proj, "live_scales", None) is not None
            or getattr(proj, "out_features", -1) != self.hidden
            or proj.weight.dim() != 2
            or proj.weight.shape[0] != self.hidden
        ):
            return False
        k = proj.weight.shape[1] * 2
        quantized = act_quant.take(x, proj)
        x_fp4 = (quantized.data, quantized.scales) if quantized is not None else None
        if not can_nvfp4_low_m_push(x.shape[0], self.hidden, k, ring, x_fp4=x_fp4):
            if quantized is not None:
                act_quant.attach(x, quantized)
            return False
        nvfp4_low_m_push(
            x,
            proj.weight,
            proj.block_scales,
            proj.inverse_input_scale,
            proj.alpha,
            ring,
            x_fp4=x_fp4,
        )
        return True

    def attention(
        self,
        local_layer: int,
        p: dict[str, Any],
        x: torch.Tensor,
        step: dict[str, Any],
        md: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        plan: Any = None,
        layer: int | None = None,
        lora_params: Any = None,
        *,
        push_tp: bool = False,
    ) -> Any:
        """Store every index key and use the selected causal keys on sparse steps."""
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
        iq = ik = None
        if plan is not None:
            iq, ik = self.mm(x, p["idx"]).split(self.index_dim, dim=-1)
            if not self.nvfp4_kv:
                plan.store(layer, ik)
        if self.nvfp4_kv:
            out = plan.attend_nvfp4(
                layer,
                qkv,
                iq,
                p["kv_scales"],
                p["inv_kv_scales"],
                plan_o=p.get("plan_o"),
                index_k=ik,
            )
        else:
            out = torch.empty(
                x.shape[0], self.heads_q * self.head_dim, dtype=x.dtype, device=x.device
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
        if push_tp and not lora_params and self._try_tp_nvfp4_push(out, p["o"]):
            return TpPushedPending()
        return tp_reduce(self._adapted_mm(out, p["o"], "o", layer, lora_params))

    def _mlp_hidden(
        self,
        x: torch.Tensor,
        up: Any,
        layer: int | None = None,
        lora_params: Any = None,
        plan: Any = None,
    ) -> torch.Tensor:
        return clamped_relu2(self._adapted_mm(x, up, "up", layer, lora_params), self.clamp, plan=plan)

    def _mlp(
        self,
        x: torch.Tensor,
        up: Any,
        down: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        layer: int | None = None,
        lora_params: Any = None,
        plan: Any = None,
    ) -> torch.Tensor:
        """``plan``: the activation also writes its output quantized for ``down``."""
        h = self._mlp_hidden(x, up, layer, lora_params, plan)
        return tp_reduce(self._adapted_mm(h, down, "down", layer, lora_params))

    def _mlp_tp_pending(
        self,
        x: torch.Tensor,
        up: Any,
        down: Any,
        *,
        layer: int | None = None,
        lora_params: Any = None,
        plan: Any = None,
        add_replicated: torch.Tensor | None = None,
        push_tp: bool = False,
    ) -> TpPending | TpPushedPending:
        if not push_tp or lora_params:
            return TpPending(
                self._mlp(x, up, down, self._identity_reduce, layer, lora_params, plan=plan),
                add_replicated,
            )
        h = self._mlp_hidden(x, up, layer, lora_params, plan)
        if self._try_tp_nvfp4_push(h, down):
            return TpPushedPending(add_replicated)
        return TpPending(self._adapted_mm(h, down, "down", layer, lora_params), add_replicated)

    def _dp_sizes(self, all_rank_num_tokens: Sequence[int], rows: int) -> list[int] | None:
        sizes = [int(n) for n in all_rank_num_tokens]
        assert len(sizes) == self.dp_size and sizes[self.dp_rank] == rows, (
            f"rank {self.dp_rank} holds {rows} rows; all_rank_num_tokens says {sizes}"
        )
        return None if len(set(sizes)) == 1 else sizes

    def _route(self, x: torch.Tensor, p: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """The selected experts' weights and ids of the router logits of ``x``."""
        routed = None
        if not self.batch_invariant and x.is_cuda:
            routed = fused_router(x, p["router"], p["router_bias"], self.topk, self.routed_scale)
        if routed is None:
            logits = self.mm(x, p["router"], out_dtype=torch.float32)
            routed = routing_weights(logits, p["router_bias"], self.topk, self.routed_scale)
        wp = p.get("warmup_placement")
        if wp is not None:
            controller, index, _ = wp
            counters = (
                controller.route_counters(index, 0)
                if torch.cuda.is_current_stream_capturing()
                else controller.counters(index, 0)
            )
            if counters is not None:
                from .expert_placement import count_routing_ids

                count_routing_ids(routed[1], counters)
        return routed

    @staticmethod
    def _record_quant_stream(x: torch.Tensor, stream: torch.cuda.Stream) -> None:
        x.record_stream(stream)
        q = getattr(x, "_shortcut_quantized", None)
        if q is not None:
            q.data.record_stream(stream)
            if q.scales is not None:
                q.scales.record_stream(stream)

    def _moe_routed_dep_lamport(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        *,
        release_placement: bool = True,
    ) -> torch.Tensor:
        """DEP routed MoE branch using packed Lamport AG/RS (no NCCL, safe on side stream)."""
        placement = p.get("placement")
        if placement is not None:
            placement.prepare()
        weights, ids = self._route(routed_in, p)
        latent = self.mm(routed_in, p["fc1_latent"])
        up, down = p["experts_up"], p["experts_down"]
        x_fp4 = None
        if p["use_nvfp4_ag"]:
            x_q, x_sf, ids, weights = dep_lamport_allgather_nvfp4(
                latent, p["up_inv_scale_1"], ids, weights, self._dep_lam
            )
            x_fp4 = (x_q, x_sf)
        else:
            latent, ids, weights = dep_lamport_allgather(latent, ids, weights, self._dep_lam)
        expert_op = p["expert_op"]
        with eplb_call(placement, ids, last=release_placement) as (slot_ids, _):
            if x_fp4 is not None:
                mixed = expert_op(
                    latent, slot_ids, weights, up, down, self.moe_ep_rank, self.clamp, x_fp4=x_fp4
                )
            else:
                mixed = expert_op(
                    latent, slot_ids, weights, up, down, self.moe_ep_rank, self.clamp
                )
        if placement is not None and release_placement:
            placement.release()
        if mixed.dtype == torch.float32:
            if (
                _USE_DEP_RS_NORM
                and not self.batch_invariant
                and self._dep_lam.latent % 64 == 0
            ):
                normed = dep_lamport_reducescatter_rmsnorm(
                    mixed, p["fc2_norm"], self.eps, self._dep_lam, plan=p.get("plan_fc2")
                )
                return self.mm(normed, p["fc2_latent"])
            mixed = dep_lamport_reducescatter(mixed, self._dep_lam)
        return self.mm(self._norm_rounded(mixed, p["fc2_norm"], p.get("plan_fc2")), p["fc2_latent"])

    def _moe_routed_dep_nccl(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        sizes: list[int] | None,
        rag_sizes: list[int] | None = None,
        *,
        release_placement: bool = True,
    ) -> torch.Tensor:
        """DEP prefill/large-batch routed MoE branch on side stream (uses ragged Lamport when it fits)."""
        placement = p.get("placement")
        if placement is not None:
            placement.prepare()
        weights, ids = self._route(routed_in, p)
        latent = self.mm(routed_in, p["fc1_latent"])
        up, down = p["experts_up"], p["experts_down"]
        x_fp4 = None
        if rag_sizes is not None:
            if p["use_nvfp4_ag"] and self._dep_lam_rag.latent % 64 == 0 and ids.shape[1] <= 32:
                x_q, x_sf, ids, weights = dep_lamport_allgather_ragged_nvfp4(
                    latent, p["up_inv_scale_1"], ids, weights, rag_sizes, self._dep_lam_rag
                )
                x_fp4 = (x_q, x_sf)
            else:
                latent, ids, weights = dep_lamport_allgather_ragged(
                    latent, ids, weights, rag_sizes, self._dep_lam_rag
                )
        else:
            latent, ids, weights = [
                allgather(t, sizes, self.tp_group, self.process_group)
                for t in (latent, ids, weights)
            ]
        with eplb_call(placement, ids, last=release_placement) as (slot_ids, _):
            if x_fp4 is not None:
                mixed = p["expert_op"](
                    latent, slot_ids, weights, up, down, self.moe_ep_rank, self.clamp, x_fp4=x_fp4
                )
            else:
                mixed = p["expert_op"](
                    latent, slot_ids, weights, up, down, self.moe_ep_rank, self.clamp
                )
        if placement is not None and release_placement:
            placement.release()
        can_rag_norm = (
            _USE_DEP_RS_NORM
            and not self.batch_invariant
            and self._dep_lam_rag is not None
            and self._dep_lam_rag.latent % 64 == 0
        )
        if (
            rag_sizes is not None
            and mixed.dtype == torch.float32
            and self._dep_lam_rag is not None
            and self._dep_lam_rag.fits_rs_sizes(rag_sizes, with_norm=can_rag_norm)
        ):
            if can_rag_norm:
                normed = dep_lamport_reducescatter_ragged_rmsnorm(
                    mixed,
                    rag_sizes,
                    p["fc2_norm"],
                    self.eps,
                    self._dep_lam_rag,
                    plan=p.get("plan_fc2"),
                )
                return self.mm(normed, p["fc2_latent"])
            mixed = dep_lamport_reducescatter_ragged(mixed, rag_sizes, self._dep_lam_rag)
        else:
            mixed = reducescatter(mixed, sizes, self.tp_group, self.process_group)
        return self.mm(self._norm_rounded(mixed, p["fc2_norm"], p.get("plan_fc2")), p["fc2_latent"])

    def _moe_routed_tp_local(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        *,
        spare_sms: int = 0,
        release_placement: bool = True,
    ) -> torch.Tensor:
        """TP local routed MoE branch up to pre-allreduce FP32 partial (no comm, safe on side stream)."""
        placement = p.get("placement")
        if placement is not None:
            placement.prepare()
        weights, ids = self._route(routed_in, p)
        x_fp4 = (
            fp8_low_m_nvfp4_out(routed_in, p["fc1_latent"], p["up_inv_scale_1"])
            if p.get("up_inv_scale_1") is not None
            else None
        )
        latent = routed_in if x_fp4 is not None else self.mm(routed_in, p["fc1_latent"])
        up, down = p["experts_up"], p["experts_down"]
        with eplb_call(placement, ids, last=release_placement) as (slot_ids, _):
            if spare_sms > 0:
                with small_m_spare_sms(spare_sms):
                    if x_fp4 is not None:
                        mixed = p["expert_op"](
                            latent,
                            slot_ids,
                            weights,
                            up,
                            down,
                            self.moe_ep_rank,
                            self.clamp,
                            x_fp4=x_fp4,
                        )
                    else:
                        mixed = p["expert_op"](
                            latent, slot_ids, weights, up, down, self.moe_ep_rank, self.clamp
                        )
            elif x_fp4 is not None:
                mixed = p["expert_op"](
                    latent,
                    slot_ids,
                    weights,
                    up,
                    down,
                    self.moe_ep_rank,
                    self.clamp,
                    x_fp4=x_fp4,
                )
            else:
                mixed = p["expert_op"](
                    latent, slot_ids, weights, up, down, self.moe_ep_rank, self.clamp
                )
        if placement is not None and release_placement:
            placement.release()
        return mixed

    def moe(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        shared_in: torch.Tensor,
        all_rank_num_tokens: Sequence[int] | None,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        split_output: bool = False,
        *,
        release_placement: bool = True,
    ) -> Any:
        """The routed plus the shared expert output; ``split_output`` returns the two parts."""
        placement = p.get("placement")
        if placement is not None:
            placement.prepare()
        weights, ids = self._route(routed_in, p)
        sizes = None
        use_dep_lamport = False
        x_fp4 = None
        if not self.attn_dp and p.get("up_inv_scale_1") is not None:
            x_fp4 = fp8_low_m_nvfp4_out(routed_in, p["fc1_latent"], p["up_inv_scale_1"])
        latent = routed_in if x_fp4 is not None else self.mm(routed_in, p["fc1_latent"])
        up, down = p["experts_up"], p["experts_down"]
        if self.attn_dp:
            sizes = self._dp_sizes(all_rank_num_tokens, latent.shape[0])
            if (
                self._dep_lam is not None
                and sizes is None
                and self._dep_lam.fits_rows(latent.shape[0])
            ):
                if p["use_nvfp4_ag"]:
                    x_q, x_sf, ids, weights = dep_lamport_allgather_nvfp4(
                        latent, p["up_inv_scale_1"], ids, weights, self._dep_lam
                    )
                    x_fp4 = (x_q, x_sf)
                else:
                    latent, ids, weights = dep_lamport_allgather(
                        latent, ids, weights, self._dep_lam
                    )
                use_dep_lamport = True
            else:
                cand_sizes = sizes if sizes is not None else [latent.shape[0]] * self.dp_size
                if self._dep_lam_rag is not None and self._dep_lam_rag.fits_sizes(cand_sizes):
                    if p["use_nvfp4_ag"] and self._dep_lam_rag.latent % 64 == 0 and ids.shape[1] <= 32:
                        x_q, x_sf, ids, weights = dep_lamport_allgather_ragged_nvfp4(
                            latent, p["up_inv_scale_1"], ids, weights, cand_sizes, self._dep_lam_rag
                        )
                        x_fp4 = (x_q, x_sf)
                    else:
                        latent, ids, weights = dep_lamport_allgather_ragged(
                            latent, ids, weights, cand_sizes, self._dep_lam_rag
                        )
                else:
                    latent, ids, weights = [
                        allgather(x, sizes, self.tp_group, self.process_group)
                        for x in (latent, ids, weights)
                    ]
        expert_op = p["expert_op"]
        with eplb_call(placement, ids, last=release_placement) as (slot_ids, _):
            if x_fp4 is not None:
                mixed = expert_op(
                    latent, slot_ids, weights, up, down, self.moe_ep_rank, self.clamp, x_fp4=x_fp4
                )
            else:
                mixed = expert_op(
                    latent, slot_ids, weights, up, down, self.moe_ep_rank, self.clamp
                )
        if placement is not None and release_placement:
            placement.release()
        normed_routed = None
        if use_dep_lamport and mixed.dtype == torch.float32:
            if (
                _USE_DEP_RS_NORM
                and not self.batch_invariant
                and self._dep_lam.latent % 64 == 0
            ):
                normed_routed = dep_lamport_reducescatter_rmsnorm(
                    mixed, p["fc2_norm"], self.eps, self._dep_lam, plan=p.get("plan_fc2")
                )
            else:
                mixed = dep_lamport_reducescatter(mixed, self._dep_lam)
        elif self.attn_dp:
            cand_sizes = [int(n) for n in all_rank_num_tokens]
            can_rag_norm = (
                _USE_DEP_RS_NORM
                and not self.batch_invariant
                and self._dep_lam_rag is not None
                and self._dep_lam_rag.latent % 64 == 0
            )
            if (
                mixed.dtype == torch.float32
                and self._dep_lam_rag is not None
                and self._dep_lam_rag.fits_rs_sizes(cand_sizes, with_norm=can_rag_norm)
            ):
                if can_rag_norm:
                    normed_routed = dep_lamport_reducescatter_ragged_rmsnorm(
                        mixed,
                        cand_sizes,
                        p["fc2_norm"],
                        self.eps,
                        self._dep_lam_rag,
                        plan=p.get("plan_fc2"),
                    )
                else:
                    mixed = dep_lamport_reducescatter_ragged(mixed, cand_sizes, self._dep_lam_rag)
            else:
                mixed = reducescatter(mixed, sizes, self.tp_group, self.process_group)
        elif (
            mixed.dtype == torch.float32
            and self._tp_lam_moe is not None
            and not self.batch_invariant
            and not self.deterministic_allreduce
            and self.latent % 64 == 0
            and 0 < mixed.shape[0] <= _TP_LAM_MAX_ROWS
            and self._tp_lam_moe.fits(mixed.shape[0] * self.latent)
        ):
            normed_routed = tp_lamport_ar_rmsnorm(
                mixed, p["fc2_norm"], self.eps, self._tp_lam_moe, plan=p.get("plan_fc2")
            )
        else:
            mixed = tp_reduce(mixed)
        routed = self.mm(
            normed_routed
            if normed_routed is not None
            else self._norm_rounded(mixed, p["fc2_norm"], p.get("plan_fc2")),
            p["fc2_latent"],
        )
        shared = self._mlp(
            shared_in,
            p["shared_up"],
            p["shared_down"],
            tp_reduce,
            plan=p.get("plan_shared_down"),
        )
        return (routed, shared) if split_output else routed + shared

    @staticmethod
    def _blend_streams_matmul(streams: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
        return torch.matmul(factors, streams)

    def _blend_streams_ordered(self, streams: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
        blended = streams[:, 0] * factors[0]
        for idx in range(1, self.streams):
            blended = blended + streams[:, idx] * factors[idx]
        return blended

    def _read_streams(
        self, streams: torch.Tensor, factors: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return self._norm(self._blend_streams(streams, factors).to(weight.dtype), weight)

    def _norm_reads(
        self,
        streams: torch.Tensor,
        pending: Any,
        reads: Sequence[tuple[torch.Tensor, torch.Tensor]],
        read_streams: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        keep: bool = True,
        plans: tuple[Any, Any] = (None, None),
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Apply the pending write and return the streams and each read's normalized mix."""
        if pending is not None and isinstance(pending[0], TpPushedPending):
            tp_p, write, retain = pending
            return rubin_poll_only_wide_residual(
                streams,
                write,
                retain,
                list(reads),
                self.eps,
                self._tp_lam_push,
                keep=keep,
                add_replicated=tp_p.add_replicated,
                plans=plans,
            )
        if pending is not None and isinstance(pending[0], TpPending):
            tp_p, write, retain = pending
            if not self.batch_invariant and self._tp_lam_main is not None and streams.is_cuda:
                fused = tp_lamport_ar_wide_residual(
                    tp_p.u_local,
                    streams,
                    write,
                    retain,
                    tuple(reads),
                    self.eps,
                    self._tp_lam_main,
                    add_replicated=tp_p.add_replicated,
                    store_streams=keep,
                    plans=plans,
                )
                if fused is not None:
                    return fused
            u_red = self.tp_reduce(tp_p.u_local)
            u_mat = (u_red, tp_p.add_replicated) if tp_p.add_replicated is not None else u_red
            pending = (u_mat, write, retain)
        if not self.batch_invariant and streams.is_cuda:
            fused = wide_residual_reads(streams, pending, reads, self.eps, keep, plans)
            if fused is not None:
                return fused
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
        with self.eplb.forward_scope():
            if spec_metadata is not None:
                raise ValueError("ShortcutForCausalLM handles speculative decoding metadata.")
            md = attn_metadata
            embedding = (
                nn.functional.embedding(embedding_ids(input_ids), self.w["embed"])
                if inputs_embeds is None
                else inputs_embeds
            )
            if embedding.shape[0] == 0:
                # An idle attention-DP rank still owns experts needed by its peers.
                if self.attn_dp and any(md.all_rank_num_tokens):
                    for p in self._layers:
                        if p["kind"] in (_ATTN_MOE, _GDP_MOE):
                            self.moe(p, embedding, embedding, md.all_rank_num_tokens, self.tp_reduce)
                return embedding
            if not self._kv_layer:
                # MV2-EXCEPTION(modelcore): the runtime creates cache managers after loading;
                # their fixed layer offsets become available only at the first nonempty step.
                self._bind_cache_layout(md)
            target = (
                self.decode_target
                if md.num_contexts == 0 and not is_in_breakable_cuda_graph()
                else self.prefill_target
            )
            return target.forward(embedding, md, lora_params)


# MV2-EXCEPTION(target): prefill and decode share the same ordered block computation;
# their subclasses fix step preparation at load, so no mutable mode selects the forward.
class _DecoderTarget:
    """The ordered block computation shared by prefill and decode Targets."""

    decode: bool

    def __init__(self, core: ShortcutDecoder) -> None:
        self.core = core

    def forward(self, embedding: torch.Tensor, md: Any, lora_params: Any = None) -> torch.Tensor:
        core = self.core
        n_rows = embedding.shape[0]
        in_bcg = not self.decode and is_in_breakable_cuda_graph()
        read_streams, tp_reduce = core._read_streams, core.tp_reduce
        if in_bcg:
            step = core._bcg_step
            plan = core._bcg_plan
        else:
            step = attention_step_args(md, n_rows=n_rows, decode=self.decode)
            width = step["predicted_tokens_per_seq"]
            if core.nvfp4_kv and width > 1 and core.batch_invariant:
                per_candidate = partial(_apply_candidate_rows, step["num_ctx_tokens"], width)
                read_streams = partial(per_candidate, read_streams)
                if core.tp_size > 1 and not core.deterministic_allreduce:
                    tp_reduce = partial(per_candidate, tp_reduce)
            plan = None
            if core.index is not None:
                plan = (
                    core.index.decode_plan(md, n_rows)
                    if self.decode
                    else core.index.prefill_plan(md, n_rows)
                )
        streams = embedding.float()[:, None, :].expand(-1, core.streams, -1)
        # Resolve step-level MoE overlap mode once before the layer loop.
        dep_ovl = False
        dep_ovl_nccl = False
        tp_ovl = False
        bcg_ovl = False
        bcg_eager_moe = False
        bcg_dep_lam = False
        bcg_rag_sizes = None
        sizes = None
        rag_sizes = None
        if not in_bcg and core._moe_stream is not None and n_rows > 0:
            if core.attn_dp:
                sizes = core._dp_sizes(md.all_rank_num_tokens, n_rows)
                if core._dep_lam is not None and sizes is None and core._dep_lam.fits_rows(n_rows):
                    dep_ovl = True
                elif (
                    _USE_DEP_PREFILL_OVERLAP
                    and md.all_rank_num_tokens is not None
                    and all(n > 0 for n in md.all_rank_num_tokens)
                    and (
                        _DEP_PREFILL_OVERLAP_MAX_TOTAL <= 0
                        or sum(md.all_rank_num_tokens) <= _DEP_PREFILL_OVERLAP_MAX_TOTAL
                    )
                ):
                    dep_ovl_nccl = True
                    cand = sizes if sizes is not None else [n_rows] * core.dp_size
                    if core._dep_lam_rag is not None and core._dep_lam_rag.fits_sizes(cand):
                        rag_sizes = cand
            else:
                tp_ovl = True
        elif (
            in_bcg
            and _USE_BCG_EAGER_MOE
            and core._moe_stream is not None
            and core.attn_dp
            and n_rows > 0
        ):
            bcg_eager_moe = True
        elif (
            in_bcg
            and _USE_BCG_MOE_OVERLAP
            and core._moe_stream is not None
            and core.attn_dp
            and n_rows > 0
        ):
            bcg_ovl = True
            if core._dep_lam is not None and core._dep_lam.fits_rows(n_rows):
                bcg_dep_lam = True
            else:
                cand = [n_rows] * core.dp_size
                if core._dep_lam_rag is not None and core._dep_lam_rag.fits_sizes(cand):
                    bcg_rag_sizes = cand

        main_stream = (
            torch.cuda.current_stream(embedding.device)
            if (dep_ovl or dep_ovl_nccl or tp_ovl or bcg_ovl)
            else None
        )
        moe_stream = core._moe_stream
        fork_evs = core._fork_evs
        join_evs = core._join_evs
        ar1_evs = core._ar1_evs
        ar2_evs = core._ar2_evs
        id_reduce = core._identity_reduce
        tp_lam_active = (
            not in_bcg
            and not core.attn_dp
            and not core.batch_invariant
            and not core.deterministic_allreduce
            and lora_params is None
            and core._tp_lam_main is not None
            and core._tp_lam_moe is not None
            and core.streams == 3
            and core.hidden % 64 == 0
            and core.latent % 64 == 0
            and 0 < n_rows <= _TP_LAM_MAX_ROWS
            and core._tp_lam_main.fits(n_rows * (core.hidden // 2))
            and core._tp_lam_moe.fits(n_rows * core.latent)
        )
        tp_push_active = (
            tp_lam_active
            and core._tp_lam_push is not None
            and core._tp_lam_push.fits(n_rows, core.hidden)
        )
        pending = None

        for i, p in enumerate(core._layers):
            kind = p["kind"]
            if kind in (_GDP, _MLP):
                streams, (x,) = core._norm_reads(
                    streams,
                    pending,
                    ((p["res_read"], p["norm_in"]),),
                    read_streams,
                    plans=(p.get("plan_x"), None),
                )
                if tp_lam_active:
                    if kind == _GDP:
                        g_out = gdp_mixer(core, p, x, md, i)
                        if tp_push_active and core._try_tp_nvfp4_push(g_out, p["gdp_out"]):
                            u_pending = TpPushedPending()
                        else:
                            u_pending = TpPending(core.mm(g_out, p["gdp_out"]))
                    else:
                        u_pending = core._mlp_tp_pending(
                            x,
                            p["up"],
                            p["down"],
                            layer=i,
                            lora_params=lora_params,
                            plan=p.get("plan_down"),
                            push_tp=tp_push_active,
                        )
                    pending = (u_pending, p["res_write"], p["res_retain"])
                else:
                    if kind == _GDP:
                        if in_bcg:
                            proj = core.mm(x, p["gdp_in"])
                            g_buf = core._run_bcg_gdp(i, p, proj)
                            u = tp_reduce(core.mm(g_buf, p["gdp_out"]))
                        else:
                            u = tp_reduce(core.mm(gdp_mixer(core, p, x, md, i), p["gdp_out"]))
                    else:
                        u = core._mlp(
                            x, p["up"], p["down"], tp_reduce, i, lora_params, plan=p.get("plan_down")
                        )
                    pending = (u, p["res_write"], p["res_retain"])
            else:
                streams, (routed_in, x) = core._norm_reads(
                    streams,
                    pending,
                    ((p["shortcut_read"], p["shortcut_norm"]), (p["mix_read"], p["norm_in"])),
                    read_streams,
                    plans=(None if bcg_eager_moe else p.get("plan_routed"), p.get("plan_x")),
                )
                if dep_ovl or dep_ovl_nccl:
                    fork_evs[i].record(main_stream)
                    moe_stream.wait_event(fork_evs[i])
                    core._record_quant_stream(routed_in, moe_stream)
                    with torch.cuda.stream(moe_stream):
                        if dep_ovl:
                            routed = core._moe_routed_dep_lamport(p, routed_in)
                        else:
                            routed = core._moe_routed_dep_nccl(p, routed_in, sizes, rag_sizes)
                        routed.record_stream(main_stream)
                        join_evs[i].record(moe_stream)
                    if kind == _ATTN_MOE:
                        u = core.attention(
                            core._kv_layer[i], p, x, step, md, tp_reduce, plan, i, lora_params
                        )
                    else:
                        u = tp_reduce(core.mm(gdp_mixer(core, p, x, md, i), p["gdp_out"]))
                    streams, (shared_in,) = core._norm_reads(
                        streams,
                        (u, p["mix_write"], p["mix_retain"]),
                        ((p["moe_read"], p["pre_moe_norm"]),),
                        read_streams,
                        plans=(p.get("plan_shared"), None),
                    )
                    shared = core._mlp(
                        shared_in,
                        p["shared_up"],
                        p["shared_down"],
                        tp_reduce,
                        plan=p.get("plan_shared_down"),
                    )
                    main_stream.wait_event(join_evs[i])
                    pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                elif tp_ovl and tp_lam_active:
                    # Lock-free dual-ring TP overlap: moe_stream runs on Ring A (_tp_lam_moe)
                    # while main_stream runs fused AR+WideResidual on Ring B (_tp_lam_main) with
                    # zero cross-stream collective serialization (no ar1_evs / ar2_evs).
                    fork_evs[i].record(main_stream)
                    moe_stream.wait_event(fork_evs[i])
                    core._record_quant_stream(routed_in, moe_stream)
                    with torch.cuda.stream(moe_stream):
                        mixed = core._moe_routed_tp_local(
                            p,
                            routed_in,
                            spare_sms=tp_overlap_spare_sms(n_rows, core._tp_lam_main),
                        )
                        if mixed.dtype != torch.float32:
                            raise RuntimeError(
                                f"TP Lamport routed partial expects float32, got {mixed.dtype}"
                            )
                        normed_r = tp_lamport_ar_rmsnorm(
                            mixed,
                            p["fc2_norm"],
                            core.eps,
                            core._tp_lam_moe,
                            plan=p.get("plan_fc2"),
                        )
                        routed = core.mm(normed_r, p["fc2_latent"])
                        routed.record_stream(main_stream)
                        join_evs[i].record(moe_stream)
                    if kind == _ATTN_MOE:
                        u_out = core.attention(
                            core._kv_layer[i],
                            p,
                            x,
                            step,
                            md,
                            id_reduce,
                            plan,
                            i,
                            lora_params,
                            push_tp=tp_push_active,
                        )
                        u_pending = (
                            u_out if isinstance(u_out, TpPushedPending) else TpPending(u_out)
                        )
                    else:
                        g_out = gdp_mixer(core, p, x, md, i)
                        if tp_push_active and core._try_tp_nvfp4_push(g_out, p["gdp_out"]):
                            u_pending = TpPushedPending()
                        else:
                            u_pending = TpPending(core.mm(g_out, p["gdp_out"]))
                    streams, (shared_in,) = core._norm_reads(
                        streams,
                        (u_pending, p["mix_write"], p["mix_retain"]),
                        ((p["moe_read"], p["pre_moe_norm"]),),
                        read_streams,
                        plans=(p.get("plan_shared"), None),
                    )
                    if tp_push_active:
                        shared_h = core._mlp_hidden(
                            shared_in,
                            p["shared_up"],
                            plan=p.get("plan_shared_down"),
                        )
                        if core._try_tp_nvfp4_push(shared_h, p["shared_down"]):
                            main_stream.wait_event(join_evs[i])
                            pending = (TpPushedPending(routed), p["moe_write"], p["moe_retain"])
                        else:
                            shared_raw = core._adapted_mm(
                                shared_h, p["shared_down"], "down", None, None
                            )
                            main_stream.wait_event(join_evs[i])
                            pending = (
                                TpPending(shared_raw, routed),
                                p["moe_write"],
                                p["moe_retain"],
                            )
                    else:
                        shared_raw = core._mlp(
                            shared_in,
                            p["shared_up"],
                            p["shared_down"],
                            id_reduce,
                            plan=p.get("plan_shared_down"),
                        )
                        main_stream.wait_event(join_evs[i])
                        pending = (TpPending(shared_raw, routed), p["moe_write"], p["moe_retain"])
                elif tp_ovl:
                    fork_evs[i].record(main_stream)
                    moe_stream.wait_event(fork_evs[i])
                    core._record_quant_stream(routed_in, moe_stream)
                    with torch.cuda.stream(moe_stream):
                        mixed = core._moe_routed_tp_local(p, routed_in)
                    if kind == _ATTN_MOE:
                        u = core.attention(
                            core._kv_layer[i], p, x, step, md, tp_reduce, plan, i, lora_params
                        )
                    else:
                        u = tp_reduce(core.mm(gdp_mixer(core, p, x, md, i), p["gdp_out"]))
                    ar1_evs[i].record(main_stream)
                    moe_stream.wait_event(ar1_evs[i])
                    with torch.cuda.stream(moe_stream):
                        mixed = tp_reduce(mixed)
                        ar2_evs[i].record(moe_stream)
                        routed = core.mm(
                            core._norm_rounded(mixed, p["fc2_norm"], p.get("plan_fc2")),
                            p["fc2_latent"],
                        )
                        routed.record_stream(main_stream)
                        join_evs[i].record(moe_stream)
                    streams, (shared_in,) = core._norm_reads(
                        streams,
                        (u, p["mix_write"], p["mix_retain"]),
                        ((p["moe_read"], p["pre_moe_norm"]),),
                        read_streams,
                        plans=(p.get("plan_shared"), None),
                    )
                    shared_raw = core._mlp(
                        shared_in,
                        p["shared_up"],
                        p["shared_down"],
                        id_reduce,
                        plan=p.get("plan_shared_down"),
                    )
                    main_stream.wait_event(ar2_evs[i])
                    shared = tp_reduce(shared_raw)
                    main_stream.wait_event(join_evs[i])
                    pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                elif bcg_eager_moe:
                    routed_buf = routed_in.new_empty((n_rows, core.hidden))
                    if kind == _ATTN_MOE:
                        qkv = core.mm(x, p["qkv"])
                        iq_ik = core.mm(x, p["idx"]) if core.index is not None else qkv
                        a_buf = qkv.new_empty((n_rows, core.heads_q * core.head_dim))
                        core._bcg_attn_moe_break(i, qkv, iq_ik, a_buf, routed_in, routed_buf)
                        u = tp_reduce(core.mm(a_buf, p["o"]))
                    else:
                        proj = core.mm(x, p["gdp_in"])
                        g_buf = core._run_bcg_gdp_moe(i, p, proj, routed_in, routed_buf)
                        u = tp_reduce(core.mm(g_buf, p["gdp_out"]))
                    streams, (shared_in,) = core._norm_reads(
                        streams,
                        (u, p["mix_write"], p["mix_retain"]),
                        ((p["moe_read"], p["pre_moe_norm"]),),
                        read_streams,
                        plans=(p.get("plan_shared"), None),
                    )
                    shared = core._mlp(
                        shared_in,
                        p["shared_up"],
                        p["shared_down"],
                        tp_reduce,
                        plan=p.get("plan_shared_down"),
                    )
                    if p.get("placement") is not None:
                        p["placement"].close()
                    pending = ((routed_buf, shared), p["moe_write"], p["moe_retain"])
                elif bcg_ovl:
                    if kind == _ATTN_MOE:
                        qkv = core.mm(x, p["qkv"])
                        iq_ik = core.mm(x, p["idx"]) if core.index is not None else qkv
                        a_buf = qkv.new_empty((n_rows, core.heads_q * core.head_dim))
                        core._bcg_attn_break(i, qkv, iq_ik, a_buf)
                    else:
                        proj = core.mm(x, p["gdp_in"])
                        g_buf = core._run_bcg_gdp(i, p, proj)
                    fork_evs[i].record(main_stream)
                    moe_stream.wait_event(fork_evs[i])
                    core._record_quant_stream(routed_in, moe_stream)
                    with torch.cuda.stream(moe_stream):
                        if bcg_dep_lam:
                            routed = core._moe_routed_dep_lamport(p, routed_in)
                        else:
                            routed = core._moe_routed_dep_nccl(p, routed_in, None, bcg_rag_sizes)
                        routed.record_stream(main_stream)
                        join_evs[i].record(moe_stream)
                    u = (
                        tp_reduce(core.mm(a_buf, p["o"]))
                        if kind == _ATTN_MOE
                        else tp_reduce(core.mm(g_buf, p["gdp_out"]))
                    )
                    streams, (shared_in,) = core._norm_reads(
                        streams,
                        (u, p["mix_write"], p["mix_retain"]),
                        ((p["moe_read"], p["pre_moe_norm"]),),
                        read_streams,
                        plans=(p.get("plan_shared"), None),
                    )
                    shared = core._mlp(
                        shared_in,
                        p["shared_up"],
                        p["shared_down"],
                        tp_reduce,
                        plan=p.get("plan_shared_down"),
                    )
                    main_stream.wait_event(join_evs[i])
                    if p.get("placement") is not None:
                        p["placement"].close()
                    pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                else:
                    if kind == _ATTN_MOE:
                        if in_bcg:
                            qkv = core.mm(x, p["qkv"])
                            iq_ik = core.mm(x, p["idx"]) if core.index is not None else qkv
                            a_buf = qkv.new_empty((n_rows, core.heads_q * core.head_dim))
                            core._bcg_attn_break(i, qkv, iq_ik, a_buf)
                            u = tp_reduce(core.mm(a_buf, p["o"]))
                        else:
                            u = core.attention(
                                core._kv_layer[i], p, x, step, md, tp_reduce, plan, i, lora_params
                            )
                    else:
                        if in_bcg:
                            proj = core.mm(x, p["gdp_in"])
                            g_buf = core._run_bcg_gdp(i, p, proj)
                            u = tp_reduce(core.mm(g_buf, p["gdp_out"]))
                        else:
                            u = tp_reduce(core.mm(gdp_mixer(core, p, x, md, i), p["gdp_out"]))
                    streams, (shared_in,) = core._norm_reads(
                        streams,
                        (u, p["mix_write"], p["mix_retain"]),
                        ((p["moe_read"], p["pre_moe_norm"]),),
                        read_streams,
                        plans=(p.get("plan_shared"), None),
                    )
                    u = core.moe(
                        p, routed_in, shared_in, md.all_rank_num_tokens, tp_reduce, split_output=True
                    )
                    if in_bcg and p.get("placement") is not None:
                        p["placement"].close()
                    pending = (u, p["moe_write"], p["moe_retain"])

        _, (out,) = core._norm_reads(
            streams, pending, ((core._readout, core.w["final_norm"]),), read_streams, keep=False
        )
        return out


@MoeLoadBalancer.supported(when=lambda feature: feature.mode in ("static", "online"))
@PrefillCudaGraph.supported(when=lambda _: _USE_BREAKABLE_PREFILL, warning_if_not_support=True)
class PrefillTarget(_DecoderTarget):
    """Context or mixed context/generation step on the core's loaded weights."""

    decode = False


@MoeLoadBalancer.supported(when=lambda feature: feature.mode in ("static", "online"))
@PrefillCudaGraph.supported(when=lambda _: _USE_BREAKABLE_PREFILL, warning_if_not_support=True)
class DecodeTarget(_DecoderTarget):
    """Generation or MTP verification step on the same loaded weights."""

    decode = True


class FixedRowsLogitsProcessor(LogitsProcessor):
    """Project logits in fixed-row output-head launches under FORCE_DETERMINISTIC=1.

    Pads 1-D and 2-D inputs to ``_FIXED_LAUNCH_ROWS`` rows per launch so the
    output-head GEMM keeps the same reduction tree regardless of batch size
    (higher-rank inputs call ``lm_head`` directly). Multi-chunk 2-D inputs
    pre-allocate a single output tensor and write each chunk into it directly,
    avoiding an intermediate concatenated BF16 tensor. Because variable chunk
    sizes would break batch invariance, this disables ``ContextLogitsPlan``;
    steps serving ``prompt_logprobs`` or ``return_context_logits`` materialize
    all prompt rows in FP32 at once without the bounded workspace or cross-rank
    OOM coordination.
    """

    def __init__(self) -> None:
        super().__init__(allow_context_logits_plan=False)

    @staticmethod
    def _project_chunk(
        lm_head: Callable[[torch.Tensor], torch.Tensor], chunk: torch.Tensor
    ) -> torch.Tensor:
        count = chunk.shape[0]
        if count < _FIXED_LAUNCH_ROWS:
            chunk = nn.functional.pad(chunk, (0, 0, 0, _FIXED_LAUNCH_ROWS - count))
        return lm_head(chunk.contiguous())[:count]

    @nvtx_range("LogitsProcessor")
    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Callable[[torch.Tensor], torch.Tensor],
        attn_metadata: AttentionMetadata | None,
        return_context_logits: bool = False,
        *,
        keep_lm_head_dtype: bool = False,
    ) -> torch.Tensor:
        if not return_context_logits:
            if attn_metadata is not None:
                last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last_tokens]
            else:
                hidden_states = hidden_states[-1]

        if hidden_states.ndim == 2 and hidden_states.shape[0] > _FIXED_LAUNCH_ROWS:
            rows = hidden_states.shape[0]
            out: torch.Tensor | None = None
            for start in range(0, rows, _FIXED_LAUNCH_ROWS):
                chunk = hidden_states[start : start + _FIXED_LAUNCH_ROWS]
                projected = self._project_chunk(lm_head, chunk)
                if out is None:
                    out = torch.empty(
                        (rows, *projected.shape[1:]),
                        dtype=projected.dtype if keep_lm_head_dtype else torch.float32,
                        device=projected.device,
                    )
                out[start : start + chunk.shape[0]].copy_(projected)
            assert out is not None
            return out

        if hidden_states.ndim == 2 and hidden_states.shape[0] > 0:
            logits = self._project_chunk(lm_head, hidden_states)
        elif hidden_states.ndim == 1:
            logits = self._project_chunk(lm_head, hidden_states.unsqueeze(0)).squeeze(0)
        else:
            logits = lm_head(hidden_states)
        return logits if keep_lm_head_dtype else widen_logits_to_fp32(logits)


class DepShardedLmHead(nn.Module):
    """Vocab-sharded FP8 LM head across attention-DP ranks via allgather + sharded GEMM + alltoall."""

    dep_sharded = True
    tp_mode = None
    gather_output = False
    padding_size = 0

    def __init__(
        self,
        head: Any,
        dp_size: int,
        tp_group: list[int],
        process_group: Any,
        vocab_size: int,
        mapping: Any = None,
        hidden_size: int = 0,
    ) -> None:
        super().__init__()
        self._head = head
        self._dp = dp_size
        self._tp_group = tp_group
        self._pg = process_group
        self._vocab = vocab_size
        self._shard = vocab_size // dp_size
        self._mapping = mapping
        self._hidden = hidden_size
        self._lam = None
        self._lam_inited = False
        self.out_features = vocab_size
        self.num_embeddings = vocab_size
        self.num_embeddings_padded = vocab_size

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._head, name)

    @property
    def weight(self):
        return self._head.weight

    @property
    def input_scale(self):
        return self._head.input_scale

    @property
    def weight_scale(self):
        return self._head.weight_scale

    @property
    def inv_input_scale(self):
        return self._head.inv_input_scale

    @property
    def kv_scales(self):
        return self._head.kv_scales

    @property
    def inv_kv_scales(self):
        return self._head.inv_kv_scales

    @property
    def quant_config(self):
        return self._head.quant_config

    @property
    def dtype(self):
        return self._head.dtype

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        from tensorrt_llm._torch.distributed.ops import alltoall_helix

        m = x.shape[0]
        if torch.cuda.is_current_stream_capturing():
            max_m = m
        elif self._mapping is not None:
            from tensorrt_llm._torch.distributed.communicator import Distributed

            max_m = max(Distributed.get(self._mapping).tp_allgather(m))
        else:
            counts = allgather(
                torch.tensor([m], dtype=torch.int32, device=x.device),
                None,
                self._tp_group,
                self._pg,
            )
            max_m = int(counts.max().item())
        if max_m == 0:
            return x.new_empty((0, self._vocab))
        x_in = x.contiguous()
        if m < max_m:
            pad = x_in.new_zeros((max_m - m, x_in.shape[1]))
            x_in = torch.cat([x_in, pad], dim=0)
        if (
            _USE_DEP_LMHEAD_LAMPORT
            and not self._lam_inited
            and self._mapping is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._lam_inited = True
            out_dt = self._head.dtype or x_in.dtype
            elem_b = 4 if out_dt == torch.float32 else 2
            self._lam = build_dep_lmhead_lamport(
                self._mapping,
                x_in.shape[1],
                self._shard,
                elem_b,
                max_rows=768,
                device=x_in.device,
            )
        out_dt = self._head.dtype or x_in.dtype
        if (
            self._lam is not None
            and x_in.dtype == torch.bfloat16
            and self._head.weight.dtype == torch.float8_e4m3fn
            and self._head.input_scale is not None
            and self._head.weight_scale is not None
            and self._lam.fits_rows(max_m, 4 if out_dt == torch.float32 else 2)
        ):
            x_all_fp8 = dep_lmhead_allgather_fp8(x_in, self._head.input_scale, self._lam)
            shard_out = tuned_fp8_gemm_sm107(
                x_all_fp8,
                self._head.weight,
                self._head.input_scale,
                self._head.weight_scale,
                out_dt,
            )
            out = dep_lmhead_alltoall_transpose(shard_out, self._lam)
            return out if m == max_m else out[:m]
        x_all = allgather(x_in, None, self._tp_group, self._pg)
        shard_out = self._head(x_all)
        chunks = [
            c.contiguous() for c in shard_out.view(self._dp, max_m, self._shard).unbind(0)
        ]
        gathered = alltoall_helix(chunks, self._tp_group)[0]
        out = gathered.permute(1, 0, 2).reshape(max_m, self._vocab)
        return out if m == max_m else out[:m]


class DepDraftHead:
    """Zero-A2A local-shard greedy draft head for DEP vocab-sharded FP8 LMHead inside CUDA graphs."""

    def __init__(self, lm_head: DepShardedLmHead) -> None:
        self._lm_head = lm_head

    def supports(self, rows: int) -> bool:
        lam = self._lm_head._lam
        if lam is None or not torch.cuda.is_current_stream_capturing():
            return False
        head = self._lm_head._head
        out_dt = head.dtype or torch.bfloat16
        return (
            head.weight.dtype == torch.float8_e4m3fn
            and head.input_scale is not None
            and head.weight_scale is not None
            and lam.fits_rows(rows, 4 if out_dt == torch.float32 else 2)
        )

    def sample(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        x_in = x.reshape(-1, x.shape[-1]).contiguous()
        lam = self._lm_head._lam
        head = self._lm_head._head
        out_dt = head.dtype or x_in.dtype
        x_all_fp8 = dep_lmhead_allgather_fp8(x_in, head.input_scale, lam)
        shard_out = tuned_fp8_gemm_sm107(
            x_all_fp8,
            head.weight,
            head.input_scale,
            head.weight_scale,
            out_dt,
        )
        return dep_lmhead_argmax_exchange(shard_out, lam, out=out)


class TpDraftHead:
    """Zero-NCCL local-shard greedy head for TP vocab-sharded LMHead inside CUDA graphs."""

    def __init__(self, core: ShortcutDecoder, lm_head: Any) -> None:
        self._core = core
        self._lm_head = lm_head

    def supports(self, rows: int) -> bool:
        ring = self._core._tp_lam_arg
        if (
            ring is None
            or not torch.cuda.is_current_stream_capturing()
            or rows <= 0
            or rows > _TP_LAM_MAX_ROWS
            or not ring.fits(8 * rows * 2)
        ):
            return False
        head = self._lm_head
        if getattr(head, "bias", None) is not None:
            return False
        if head.weight.dtype == torch.float8_e4m3fn:
            return head.input_scale is not None and head.weight_scale is not None
        return head.weight.dtype == torch.bfloat16

    def sample(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        x_in = x.reshape(-1, x.shape[-1]).contiguous()
        head = self._lm_head
        out_dt = getattr(head, "dtype", None) or x_in.dtype
        if head.weight.dtype == torch.float8_e4m3fn:
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                x_in, head.input_scale
            )
            shard_out = tuned_fp8_gemm_sm107(
                packed,
                head.weight,
                head.input_scale,
                head.weight_scale,
                out_dt,
            )
        else:
            shard_out = cublas_mm(x_in, head.weight.t(), out_dtype=out_dt)
        return tp_lamport_argmax_exchange(shard_out, self._core._tp_lam_arg, out=out)


class ShortcutForCausalLM(DecoderModelForCausalLM):
    step_targets = (PrefillTarget, DecodeTarget)
    resets_recurrent_state_in_context = True

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> str:
        return "V2"

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        return True

    @staticmethod
    def get_num_mtp_layers(pretrained_config: Any) -> int | None:
        """Return 1 when prediction depths reuse one physical MTP layer."""
        num_layers = getattr(pretrained_config, "num_nextn_predict_layers", None)
        if num_layers is None:
            num_layers = getattr(pretrained_config, "mtp_num_hidden_layers", None)
        if (
            num_layers is not None
            and num_layers > 0
            and getattr(pretrained_config, "mtp_use_repeated_layer", False)
        ):
            return 1
        return None

    def __init__(self, model_config: Any) -> None:
        cfg = model_config.pretrained_config
        if not isinstance(cfg, NemotronShortcutTextConfig) and hasattr(cfg, "text_config"):
            cfg = cfg.text_config
            model_config.pretrained_config = cfg
        super().__init__(
            self.decoder_cls(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        if self.model.batch_invariant:
            self.logits_processor = FixedRowsLogitsProcessor()
            if (
                not self.model.mtp_enabled
                and not model_config.mapping.enable_attention_dp
                and not self.lm_head.has_any_quant
            ):
                logger.warning_once(
                    "FORCE_DETERMINISTIC=1: Nemotron Shortcut projects the context logits of "
                    "a step's prompt rows at once, in FP32, without the bounded context-logits "
                    "workspace; leave room for them with kv_cache_config.free_gpu_memory_fraction.",
                    key="shortcut_deterministic_context_logits",
                )
        if (
            self.model.attn_dp
            and not self.model.batch_invariant
            and self.model.dp_size > 1
            and cfg.vocab_size % self.model.dp_size == 0
            and self.lm_head.weight.dtype == torch.float8_e4m3fn
            and _USE_DEP_SHARDED_LM_HEAD
        ):
            from tensorrt_llm._torch.modules.linear import TensorParallelMode
            from tensorrt_llm.mapping import Mapping

            m = model_config.mapping
            head_mapping = Mapping(
                world_size=m.world_size,
                rank=m.rank,
                gpus_per_node=m.gpus_per_node,
                tp_size=m.tp_size,
                enable_attention_dp=False,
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
                quant_config=self._resolve_lm_head_quant_config(model_config),
                output_dtype=model_config.lm_head_output_dtype,
            )
            self.lm_head = DepShardedLmHead(
                sharded,
                self.model.dp_size,
                self.model.tp_group,
                self.model.process_group,
                cfg.vocab_size,
                mapping=self.model._mapping,
                hidden_size=cfg.hidden_size,
            )
            logger.info(
                f"Nemotron Shortcut DEP{self.model.dp_size} vocab-sharded FP8 LMHead active "
                f"(shard={cfg.vocab_size // self.model.dp_size})"
            )
        self.lora_owner = ShortcutLoraOwner(
            module_path="model",
            head_size=self.model.head_dim,
            attention_tp=self.model.tp_size,
        )
        self.draft_model = None
        self.spec_worker = None
        self._dep_draft_head = None
        if self.model.mtp_enabled:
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
            if (
                getattr(self.spec_worker, "is_mtp_eagle", False)
                and not getattr(self.spec_worker, "_uses_external_shared_target_kv", True)
                and getattr(self.spec_worker, "_promotion_stream", None) is None
                and not self.model.batch_invariant
            ):
                self.spec_worker._promotion_stream = torch.cuda.Stream()
                self.spec_worker._promotion_done = torch.cuda.Event()
            if (
                _USE_DEP_DRAFT_HEAD
                and _USE_DEP_LMHEAD_LAMPORT
                and isinstance(self.lm_head, DepShardedLmHead)
                and hasattr(self.spec_worker, "draft_head")
            ):
                self._dep_draft_head = DepDraftHead(self.lm_head)
            elif (
                _tp_lamport_enabled()
                and _USE_TP_DRAFT_HEAD
                and not self.model.attn_dp
                and self.model.tp_size in (2, 4, 8)
                and not self.model.batch_invariant
                and not self.model.deterministic_allreduce
                and hasattr(self.spec_worker, "draft_head")
                and getattr(self.lm_head, "bias", None) is None
                and getattr(self.lm_head, "padding_size", 0) == 0
                and self.lm_head.weight.shape[0] * self.model.tp_size == cfg.vocab_size
                and self.lm_head.weight.dtype in (torch.float8_e4m3fn, torch.bfloat16)
            ):
                self._dep_draft_head = TpDraftHead(self.model, self.lm_head)
                logger.info(
                    f"Nemotron Shortcut TP{self.model.tp_size} zero-NCCL Lamport argmax "
                    f"verify/draft head active (shard={self.lm_head.weight.shape[0]})"
                )
            if self._dep_draft_head is not None:
                self.spec_worker.draft_head = self._dep_draft_head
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
                _USE_FUSED_ACCEPT
                and not self.model.batch_invariant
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
        if not core._kv_layer:
            core._bind_cache_layout(md)
        live = int(md.num_tokens)
        core._bcg_md = md
        core._bcg_live = live
        if live == 0:
            core._bcg_step = None
            core._bcg_plan = None
        else:
            is_dec = md.num_contexts == 0
            core._bcg_step = attention_step_args(md, n_rows=live, decode=is_dec)
            core._bcg_plan = (
                (core.index.decode_plan(md, live) if is_dec else core.index.prefill_plan(md, live))
                if core.index is not None
                else None
            )
        core._bcg_prepped = True

    def prepare_breakable_cuda_graph_replay(self, kwargs: Mapping[str, Any]) -> None:
        core = self.model
        if getattr(core, "_bcg_prepped", False):
            core._bcg_prepped = False
        else:
            self._prepare_bcg_step(kwargs["attn_metadata"])
        body_eplb = getattr(core, "_bcg_eplb_body_layers", 0)
        if body_eplb:
            core.eplb.mark_replayed(body_eplb)

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_context_logits: bool = False,
        spec_metadata: Any = None,
        lora_params: Any = None,
        raw_input_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        with self.model.eplb.forward_scope():
            in_bcg = is_in_breakable_cuda_graph()
            if in_bcg:
                self._prepare_bcg_step(attn_metadata)
            try:
                if self.spec_worker is None:
                    return super().forward(
                        attn_metadata,
                        input_ids,
                        position_ids,
                        inputs_embeds,
                        return_context_logits,
                        spec_metadata,
                        lora_params,
                        **kwargs,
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
                if attn_metadata.padded_num_tokens is not None:
                    live = int(attn_metadata.num_tokens)
                    hidden = hidden[:live]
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
                    self.spec_worker._dep_precomputed_tokens = self._dep_draft_head.sample(
                        gather_hidden
                    )
                    logits = torch.empty((0, 0), dtype=hidden.dtype, device=hidden.device)
                else:
                    logits = self.logits_processor(gather_hidden, self.lm_head, attn_metadata, True)
                try:
                    return self.spec_worker(
                        input_ids=input_ids if input_ids is not None else raw_input_ids,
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
            finally:
                if in_bcg:
                    self.model._bcg_prepped = False
                    self.model._bcg_md = None
                    self.model._bcg_step = None
                    self.model._bcg_plan = None

    def load_weights(self, weights: Mapping[str, Any], *args: Any, **kwargs: Any) -> None:
        self.weight_loader(self, weights)

    def transform_weights(self) -> None:
        super().transform_weights()
        self.model.bind_eplb_slots()

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        self.model.build_layer_views()
