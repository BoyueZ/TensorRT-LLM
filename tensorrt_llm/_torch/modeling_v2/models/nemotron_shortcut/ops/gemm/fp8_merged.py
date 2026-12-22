# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 projections of one input in one launch at decode row counts.

The projections share the input and its static per-tensor scale; each keeps its own weight scale.
Main's warp-MMA kernel runs over the concatenated weights with the BF16 rows quantized in
registers (``scaleMatrixPerTensorVec``'s arithmetic, so the E4M3 input is today's bit for bit).
Every projection spans whole CTAs, and each CTA reads its projection's weight scale; the output
columns before ``split_out`` and after it land in two tensors.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

from ..rubin_tcgen05 import (
    cublas_scaled_mm_sm107,
    is_sm107,
    torch_scaled_mm_sm107,
    tuned_fp8_gemm_sm107,
)

#: The most rows of one launch here; larger steps keep one projection per launch.
MAX_ROWS = 32
#: Maximum rows for single-GEMM cuBLAS + fused segment rescale-split.
CUBLAS_RESCALE_MAX_ROWS = 256
_OP = "trtllm::shortcut_fp8_merged"
_PREQ_OP = "trtllm::shortcut_fp8_merged_preq"
_BUCKETS = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)


@triton.jit(do_not_specialize=["rows"])
def _seg_rescale_split_kernel(
    inp,
    out0,
    out1,
    scales_col,
    rows,
    SPLIT_OUT: tl.constexpr,
    N_TOT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = col < N_TOT
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    v = tl.load(inp + row * N_TOT + col, mask=m, other=0.0).to(tl.float32)
    s = tl.load(scales_col + col, mask=m, other=1.0)
    y = (v * s).to(tl.bfloat16)
    m0 = col < SPLIT_OUT
    m1 = (col >= SPLIT_OUT) & m
    tl.store(out0 + row * SPLIT_OUT + col, y, mask=m0)
    tl.store(out1 + row * (N_TOT - SPLIT_OUT) + (col - SPLIT_OUT), y, mask=m1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _cublas_rescale_split(
    packed,
    weight,
    input_scale,
    ws0,
    scales_rel,
    split_out,
    out_dtype,
    *,
    use_tuned: bool = False,
    use_torch_mm: bool = False,
):
    rows = packed.shape[0]
    n_tot = weight.shape[0]
    if use_torch_mm:
        raw = torch_scaled_mm_sm107(packed, weight, input_scale, ws0, out_dtype)
    elif use_tuned:
        raw = tuned_fp8_gemm_sm107(packed, weight, input_scale, ws0, out_dtype)
    else:
        raw = cublas_scaled_mm_sm107(packed, weight, input_scale, ws0, out_dtype)
    out0 = torch.empty((rows, split_out), dtype=out_dtype, device=packed.device)
    out1 = torch.empty((rows, n_tot - split_out), dtype=out_dtype, device=packed.device)
    pdl = get_env_enable_pdl()
    block_n = 1024 if n_tot >= 1024 else 256
    _seg_rescale_split_kernel[(rows, triton.cdiv(n_tot, block_n))](
        raw,
        out0,
        out1,
        scales_rel,
        rows,
        SPLIT_OUT=split_out,
        N_TOT=n_tot,
        BLOCK_N=block_n,
        USE_PDL=pdl,
        num_warps=8 if block_n == 1024 else 4,
        launch_pdl=pdl,
    )
    return out0, out1


@functools.lru_cache(maxsize=None)
def _kernel_class():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32

    from tensorrt_llm._torch.kernels.blackwell.low_m_mma_gemm import LowMMmaGemmKernel

    class SegmentScaledLowMKernel(LowMMmaGemmKernel):
        """The warp-MMA kernel with one weight scale per run of CTAs."""

        def __init__(self, *, segment_starts, **kwargs):
            super().__init__(**kwargs)
            # The first CTA of every segment but the first.
            self.segment_starts = tuple(segment_starts)

        @cute.jit
        def _cta(
            self,
            gA16: cute.Tensor,
            gA8: cute.Tensor,
            gB: cute.Tensor,
            gSw: cute.Tensor,
            gSin: cute.Tensor,
            gSo: cute.Tensor,
            gB2: cute.Tensor,
            gC: cute.Tensor,
            gC2: cute.Tensor,
            gCw: cute.Tensor,
            gCs: cute.Tensor,
            gSlot: cute.Tensor,
            gWin: cute.Tensor,
            red: cute.Tensor,
            part: cute.Tensor,
            xs: cute.Tensor,
            copy_a16: cute.CopyAtom,
            copy_a8: cute.CopyAtom,
            copy_b: cute.CopyAtom,
            copy_b2: cute.CopyAtom,
            tidx,
            cta,
            kslice,
            fp8: cutlass.Constexpr,
        ) -> None:
            segment = Int32(0)
            for i in cutlass.range_constexpr(len(self.segment_starts)):
                if cta >= self.segment_starts[i]:
                    segment = segment + 1
            # The base kernel reads element 0 of the weight scales: this CTA's projection's.
            scale = cute.make_tensor(gSw.iterator + segment, cute.make_layout((1,)))
            super()._cta(
                gA16,
                gA8,
                gB,
                scale,
                gSin,
                gSo,
                gB2,
                gC,
                gC2,
                gCw,
                gCs,
                gSlot,
                gWin,
                red,
                part,
                xs,
                copy_a16,
                copy_a8,
                copy_b,
                copy_b2,
                tidx,
                cta,
                kslice,
                fp8,
            )

    return SegmentScaledLowMKernel


_COMPILED = {}


def _compiled(rows, k, n, split_out, segment_rows, tactic, use_pdl):
    key = (rows, k, n, split_out, segment_rows, tactic, use_pdl)
    if key not in _COMPILED:
        if torch.cuda.is_current_stream_capturing():
            return None
        _COMPILED[key] = _compile(*key)
    return _COMPILED[key]


def _compile(rows, k, n, split_out, segment_rows, tactic, use_pdl):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute

    from tensorrt_llm._torch.cute_dsl_utils import graph_safe_cute_tensor
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    k_warps, n_tiles, ksplit, swap, min_blocks = tactic
    cols = 8 * n_tiles
    starts, total = [], 0
    for width in segment_rows[:-1]:
        total += width
        starts.append(total // cols)
    kernel = _kernel_class()(
        segment_starts=starts,
        num_rows=rows,
        k_extent=k,
        k_warps=k_warps,
        use_pdl=use_pdl,
        n_fp8=n,
        n_tiles=n_tiles,
        fp8_act="quant",
        split_out=split_out,
        early_trigger=True,
        ksplit=ksplit,
        swap_ab=bool(swap) and rows <= 8,
        min_blocks=min_blocks,
    )
    dev = torch.device("cuda")
    a16 = torch.empty((rows, k), dtype=torch.bfloat16, device=dev)
    w = torch.empty((n, k), dtype=torch.uint8, device=dev)
    scales = torch.ones((len(segment_rows),), dtype=torch.float32, device=dev)
    ones = warp_mma._dummy("s", dev)
    out = torch.empty((rows, split_out), dtype=torch.bfloat16, device=dev)
    out2 = torch.empty((rows, n - split_out), dtype=torch.bfloat16, device=dev)
    dummies = [warp_mma._dummy(kind, dev) for kind in ("a8", "b16", "cw", "cs", "slot", "win")]
    a8, b16, cw, cs, slot, win = dummies
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        *(graph_safe_cute_tensor(t) for t in (a16, a8, w, scales, ones, ones, b16, out, out2)),
        *(graph_safe_cute_tensor(t) for t in (cw, cs, slot, win)),
        stream,
    )


def fits(tactic, segment_rows):
    """Whether every projection spans whole CTAs of ``tactic``."""
    return all(width % (8 * tactic[1]) == 0 for width in segment_rows)


def merged_fp8(x, weight, weight_scales, input_scale, split_out, segment_rows, tactic):
    """``(x @ weight.T)`` with per-segment weight scales: (columns < split_out, the rest), or
    None during a CUDA graph capture that would need a kernel not compiled yet."""
    import cuda.bindings.driver as cuda

    from tensorrt_llm._torch.cute_dsl_utils import graph_safe_cute_tensor
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    rows, k = x.shape
    n = weight.shape[0]
    fn = _compiled(rows, k, n, split_out, tuple(segment_rows), tuple(tactic), get_env_enable_pdl())
    if fn is None:
        return None
    out = torch.empty((rows, split_out), dtype=torch.bfloat16, device=x.device)
    out2 = torch.empty((rows, n - split_out), dtype=torch.bfloat16, device=x.device)
    dev = x.device
    dummies = [warp_mma._dummy(kind, dev) for kind in ("a8", "b16", "cw", "cs", "slot", "win")]
    a8, b16, cw, cs, slot, win = dummies
    ones = warp_mma._dummy("s", dev)
    fn(
        *(
            graph_safe_cute_tensor(t)
            for t in (
                x,
                a8,
                weight.view(torch.uint8),
                weight_scales,
                input_scale.reshape(1),
                ones,
                b16,
                out,
                out2,
            )
        ),
        *(graph_safe_cute_tensor(t) for t in (cw, cs, slot, win)),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    return out, out2


def _bucket(rows):
    return rows if rows <= 8 else next((b for b in _BUCKETS if b >= rows), -1)


@functools.lru_cache(maxsize=None)
def _tuning():
    from tensorrt_llm._torch.autotuner import (
        ConstraintSpec,
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    class MergedRunner(TunableRunner):
        def __init__(self, split_out, segment_rows):
            self.split_out = split_out
            self.segment_rows = tuple(segment_rows)

        def unique_id(self):
            return ("shortcut_fp8_merged", self.split_out, self.segment_rows)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            x, weight = inputs[0], inputs[1]
            rows, k = x.shape
            return [
                t
                for t in warp_mma.candidate_tactics(rows, weight.shape[0], k, True)
                if fits(warp_mma._tactic3(t), self.segment_rows)
            ]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scales, input_scale = inputs[:4]
            rows, k = x.shape
            if tactic == -1:
                tactic = default_tactic(rows, weight.shape[0], k, self.segment_rows)
            return merged_fp8(
                x,
                weight,
                weight_scales,
                input_scale,
                self.split_out,
                self.segment_rows,
                warp_mma._tactic3(tactic),
            )

    class CublasSplitRunner(TunableRunner):
        def __init__(self, split_out, segment_rows, ws0, scales_rel, *, use_torch_mm: bool = False):
            self.split_out = split_out
            self.segment_rows = tuple(segment_rows)
            self.ws0 = ws0
            self.scales_rel = scales_rel
            self.use_torch_mm = use_torch_mm

        def unique_id(self):
            tag = "shortcut_fp8_torch_rescale" if self.use_torch_mm else "shortcut_fp8_cublas_rescale"
            return (tag, self.split_out, self.segment_rows)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, _weight_scales, input_scale = inputs[:4]
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, input_scale)
            return _cublas_rescale_split(
                packed,
                weight,
                input_scale,
                self.ws0,
                self.scales_rel,
                self.split_out,
                x.dtype,
                use_torch_mm=self.use_torch_mm,
            )

    class PreqMergedRunner(MergedRunner):
        def unique_id(self):
            return ("shortcut_fp8_merged_preq", self.split_out, self.segment_rows)

    class PreqSplitRunner(CublasSplitRunner):
        def unique_id(self):
            tag = (
                "shortcut_fp8_preq_torch_rescale"
                if self.use_torch_mm
                else "shortcut_fp8_preq_cublas_rescale"
            )
            return (tag, self.split_out, self.segment_rows)

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, _weight_scales, input_scale, packed = inputs
            return _cublas_rescale_split(
                packed,
                weight,
                input_scale,
                self.ws0,
                self.scales_rel,
                self.split_out,
                x.dtype,
                use_torch_mm=self.use_torch_mm,
            )

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0, dim_idx=0, gen_tuning_buckets=_BUCKETS, map_to_tuning_buckets=_bucket
            ),
        ),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    preq_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0, dim_idx=0, gen_tuning_buckets=_BUCKETS, map_to_tuning_buckets=_bucket
            ),
        ),
        constraint_specs=(ConstraintSpec(4, 0, lambda shapes: shapes[0][0]),),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    return MergedRunner, CublasSplitRunner, config, PreqMergedRunner, PreqSplitRunner, preq_config


def default_tactic(rows, n, k, segment_rows):
    """Main's heuristic tactic, narrowed to CTAs that never straddle two projections."""
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    for tactic in warp_mma.candidate_tactics(rows, n, k, True):
        tactic = warp_mma._tactic3(tactic)
        if fits(tactic, segment_rows):
            return tactic
    return None


class MergedFp8:
    """FP8 projections of one input with one input scale, run as one launch at decode row counts.

    ``parts``: the projections' views (``Fp8Projection``), in output order; ``split_out``: the
    output columns of the first result. Larger steps run each part as before.
    """

    def __init__(self, parts, split_out):
        self.parts = list(parts)
        self.split_out = split_out
        self.segment_rows = tuple(p.weight.shape[0] for p in parts)
        weights = [p.weight for p in parts]
        self.weight = torch.cat(weights)
        # The parts' parameters become views of the concatenated weight, which is then held once.
        offset = 0
        for w in weights:
            w.data = self.weight[offset : offset + w.shape[0]]
            offset += w.shape[0]
        self.weight_scales = torch.cat([p.weight_scale.reshape(1) for p in parts]).float()
        self.input_scale = parts[0].input_scale
        ws0_val = self.weight_scales[:1]
        ws0_safe = torch.where(ws0_val != 0, ws0_val, torch.ones_like(ws0_val))
        self.ws0 = ws0_safe.contiguous()
        self.scales_rel = torch.cat(
            [
                torch.full((sr,), 1.0, dtype=torch.float32, device=self.weight.device)
                * (self.weight_scales[i : i + 1] / ws0_safe)
                for i, sr in enumerate(self.segment_rows)
            ]
        ).contiguous()
        self.runner = None
        self.cublas_runner = None
        self.torch_runner = None
        self.preq_runner = None
        self.preq_cublas_runner = None
        self.preq_torch_runner = None
        # The input and second output of the last launch, until the second output is read.
        self.pending = None
        # Row buckets whose compile or launch failed once: the parts serve them from then on.
        self.failed = set()

    def _ensure_runners(self):
        runner_cls, cublas_cls, config, pm_cls, ps_cls, preq_config = _tuning()
        if self.runner is None:
            self.runner = runner_cls(self.split_out, self.segment_rows)
            self.cublas_runner = cublas_cls(
                self.split_out, self.segment_rows, self.ws0, self.scales_rel, use_torch_mm=False
            )
            self.torch_runner = cublas_cls(
                self.split_out, self.segment_rows, self.ws0, self.scales_rel, use_torch_mm=True
            )
            self.preq_runner = pm_cls(self.split_out, self.segment_rows)
            self.preq_cublas_runner = ps_cls(
                self.split_out, self.segment_rows, self.ws0, self.scales_rel, use_torch_mm=False
            )
            self.preq_torch_runner = ps_cls(
                self.split_out, self.segment_rows, self.ws0, self.scales_rel, use_torch_mm=True
            )
        return config, preq_config

    def __call__(self, x, quantized=None):
        """(first ``split_out`` output columns, the rest) for decode row counts, else None."""
        rows = x.shape[0]
        if (
            torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            return None
        sm107 = is_sm107(x.device)
        if rows > MAX_ROWS:
            from tensorrt_llm._torch.autotuner import AutoTuner

            tuner = AutoTuner.get()
            if tuner.is_tuning_mode and not tuner.skip_dynamic_tuning_buckets:
                try:
                    config, preq_config = self._ensure_runners()
                    if sm107 and quantized is not None:
                        tuner.choose_one(
                            _PREQ_OP,
                            [self.preq_runner, self.preq_cublas_runner, self.preq_torch_runner],
                            preq_config,
                            [
                                x[:MAX_ROWS].contiguous(),
                                self.weight,
                                self.weight_scales,
                                self.input_scale,
                                quantized.data[:MAX_ROWS].contiguous(),
                            ],
                        )
                    else:
                        runners = (
                            [self.runner, self.cublas_runner, self.torch_runner]
                            if sm107
                            else [self.runner, self.cublas_runner]
                        )
                        tuner.choose_one(
                            _OP,
                            runners,
                            config,
                            [
                                x[:MAX_ROWS].contiguous(),
                                self.weight,
                                self.weight_scales,
                                self.input_scale,
                            ],
                        )
                except Exception:  # noqa: BLE001
                    pass
            sm107_max = (
                4096
                if (sm107 and self.weight.shape[0] <= 4096)
                else (2048 if sm107 else CUBLAS_RESCALE_MAX_ROWS)
            )
            if rows <= sm107_max:
                packed_data = quantized.data if quantized is not None else None
                if packed_data is None and sm107:
                    packed_data, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                        x, self.input_scale
                    )
                if packed_data is not None:
                    return _cublas_rescale_split(
                        packed_data,
                        self.weight,
                        self.input_scale,
                        self.ws0,
                        self.scales_rel,
                        self.split_out,
                        x.dtype,
                        use_tuned=True,
                    )
            return None
        if _bucket(rows) in self.failed:
            return None
        from tensorrt_llm._torch.autotuner import AutoTuner
        from tensorrt_llm.logger import logger

        capturing = torch.cuda.is_current_stream_capturing()
        try:
            config, preq_config = self._ensure_runners()
            if sm107 and quantized is not None:
                inputs = [x, self.weight, self.weight_scales, self.input_scale, quantized.data]
                runner, tactic = AutoTuner.get().choose_one(
                    _PREQ_OP,
                    [self.preq_runner, self.preq_cublas_runner, self.preq_torch_runner],
                    preq_config,
                    inputs,
                )
                if runner is self.preq_cublas_runner or runner is self.preq_torch_runner:
                    return runner(inputs, tactic=tactic)
                if (
                    runner is self.preq_runner
                    and tactic == -1
                    and default_tactic(rows, *self.weight.shape, self.segment_rows) is None
                ):
                    return self.preq_torch_runner(inputs, tactic=-1)
                return runner(inputs, tactic=tactic)
            inputs = [x, self.weight, self.weight_scales, self.input_scale]
            runners = (
                [self.runner, self.cublas_runner, self.torch_runner]
                if sm107
                else [self.runner, self.cublas_runner]
            )
            runner, tactic = AutoTuner.get().choose_one(_OP, runners, config, inputs)
            if runner is self.torch_runner:
                if quantized is not None:
                    return _cublas_rescale_split(
                        quantized.data,
                        self.weight,
                        self.input_scale,
                        self.ws0,
                        self.scales_rel,
                        self.split_out,
                        x.dtype,
                        use_torch_mm=True,
                    )
                return self.torch_runner(inputs, tactic=tactic)
            if runner is self.cublas_runner or (
                runner is self.runner
                and tactic == -1
                and default_tactic(rows, *self.weight.shape, self.segment_rows) is None
            ):
                if quantized is not None:
                    return _cublas_rescale_split(
                        quantized.data,
                        self.weight,
                        self.input_scale,
                        self.ws0,
                        self.scales_rel,
                        self.split_out,
                        x.dtype,
                        use_tuned=True,
                    )
                return self.cublas_runner(inputs, tactic=-1)
            return runner(inputs, tactic=tactic)
        except Exception as error:  # noqa: BLE001 (any compile or launch failure: the parts)
            if capturing:
                raise
            self.failed.add(_bucket(rows))
            logger.warning(
                "Nemotron Shortcut merged FP8 attention inputs: the separate projections serve "
                f"this row bucket from now on, after {type(error).__name__}: {error}"
            )
            return None
