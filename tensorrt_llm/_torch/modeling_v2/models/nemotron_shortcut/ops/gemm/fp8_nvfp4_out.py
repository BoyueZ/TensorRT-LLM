# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 warp-MMA FP8 GEMM with fused linear-NVFP4 output epilogue.

Produces ``(packed_e2m1 [M, N/2] uint8, linear_sf [M*N/16] uint8)`` matching
``fp4_quantize(bf16(fp8_gemm(x, w)), out_inv_scale, 16, False, False)`` directly from the
warp-MMA FP32 reduction, eliminating the standalone NVFP4 quantization kernel between an
FP8 projection and a linear-NVFP4 consumer (such as TP ``fc1_latent -> SmallMExpertEngine``).
"""

import functools
import os
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

from .. import act_quant
from ..rubin_tcgen05 import is_sm107

_ENABLED = os.environ.get("SHORTCUT_RUBIN_FP8_NVFP4_OUT", "1") == "1"
_MAX_ROWS = int(os.environ.get("SHORTCUT_RUBIN_FP8_NVFP4_MAX_M", "32"))
_TUNED_OP = "trtllm::shortcut_sm107_fp8_nvfp4_out"


@functools.lru_cache(maxsize=None)
def _kernel_class():
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int8, Int16, Int32, Uint8, const_expr

    from tensorrt_llm._torch.kernels.blackwell.low_m_mma_gemm import (
        CHUNK,
        N_TILE,
        LowMMmaGemmKernel,
        _g2r_atom,
        _rcp_rn,
        _SmemAllocator,
    )
    from tensorrt_llm._torch.kernels.blackwell.utils import (
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
    )

    class Fp8LowMNvfp4OutKernel(LowMMmaGemmKernel):
        """Warp-MMA FP8 GEMM with fused linear-NVFP4 output epilogue."""

        def __init__(
            self,
            *,
            num_rows: int,
            k_extent: int,
            k_warps: int,
            use_pdl: bool,
            n_fp8: int,
            n_tiles: int = 2,
            fp8_act: str = "fp8",
            ksplit: int = 1,
            swap_ab: bool = False,
            min_blocks: int = 1,
        ) -> None:
            if n_tiles not in (2, 4):
                raise ValueError(f"n_tiles={n_tiles} must be 2 or 4 (16-col NVFP4 blocks)")
            super().__init__(
                num_rows=num_rows,
                k_extent=k_extent,
                k_warps=k_warps,
                use_pdl=use_pdl,
                n_fp8=n_fp8,
                n_tiles=n_tiles,
                fp8_act=fp8_act,
                swiglu_fp8=False,
                n_bf16=0,
                ksplit=ksplit,
                swap_ab=swap_ab,
                min_blocks=min_blocks,
            )

        @cute.jit
        def __call__(
            self,
            gA16: cute.Tensor,
            gA8: cute.Tensor,
            gB: cute.Tensor,
            gSw: cute.Tensor,
            gSin: cute.Tensor,
            gOutInvScale: cute.Tensor,
            gQ16: cute.Tensor,
            gSf: cute.Tensor,
            stream,
        ) -> None:
            copy_a16 = _g2r_atom(BFloat16, streaming=False)
            copy_a8 = _g2r_atom(Uint8, streaming=False)
            copy_b = _g2r_atom(Uint8, streaming=True)
            smem = (
                (self.k_warps + (1 if self.ksplit > 1 else 0))
                * self.row_tiles
                * 16
                * self.max_cols
                * 4
            )
            grid = [self.fp8_ctas * self.ksplit, 1, 1]
            kernel = self.kernel(
                gA16,
                gA8,
                gB,
                gSw,
                gSin,
                gOutInvScale,
                gQ16,
                gSf,
                copy_a16,
                copy_a8,
                copy_b,
            )
            if const_expr(self.ksplit > 1):
                kernel.launch(
                    grid=grid,
                    block=[32 * self.k_warps, 1, 1],
                    cluster=[self.ksplit, 1, 1],
                    smem=smem,
                    stream=stream,
                    use_pdl=self.use_pdl,
                    min_blocks_per_mp=self.min_blocks,
                )
            else:
                kernel.launch(
                    grid=grid,
                    block=[32 * self.k_warps, 1, 1],
                    smem=smem,
                    stream=stream,
                    use_pdl=self.use_pdl,
                    min_blocks_per_mp=self.min_blocks,
                )

        @cute.kernel
        def kernel(
            self,
            gA16: cute.Tensor,
            gA8: cute.Tensor,
            gB: cute.Tensor,
            gSw: cute.Tensor,
            gSin: cute.Tensor,
            gOutInvScale: cute.Tensor,
            gQ16: cute.Tensor,
            gSf: cute.Tensor,
            copy_a16: cute.CopyAtom,
            copy_a8: cute.CopyAtom,
            copy_b: cute.CopyAtom,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            smem = _SmemAllocator()
            red = smem.allocate_tensor(
                Float32,
                cute.make_layout(
                    (self.k_warps, self.row_tiles * 16, self.max_cols),
                    stride=(self.row_tiles * 16 * self.max_cols, self.max_cols, 1),
                ),
                byte_alignment=16,
            )
            part = red
            cta = bidx
            kslice = Int32(0)
            if const_expr(self.ksplit > 1):
                part = smem.allocate_tensor(
                    Float32,
                    cute.make_layout(
                        (self.row_tiles * 16, self.max_cols), stride=(self.max_cols, 1)
                    ),
                    byte_alignment=16,
                )
                cta = bidx // self.ksplit
                kslice = bidx % self.ksplit

            warp = tidx // 32
            lane = tidx % 32
            r = lane // 4
            q = lane % 4

            num_rows: cutlass.Constexpr = self.num_rows
            row_tiles: cutlass.Constexpr = self.row_tiles
            k_warps: cutlass.Constexpr = self.k_warps
            chunks: cutlass.Constexpr = self.chunks_per_warp
            n_tiles: cutlass.Constexpr = self.n_tiles
            cols: cutlass.Constexpr = N_TILE * n_tiles
            threads: cutlass.Constexpr = 32 * k_warps
            n0 = cta * cols
            k_warp0 = (kslice * k_warps + warp) * (chunks * CHUNK)

            w8 = cute.make_rmem_tensor(
                cute.make_layout((n_tiles * chunks, 16), stride=(16, 1)), Uint8
            )
            gB_vec = cute.logical_divide(gB, (None, 16))
            for nt in cutlass.range_constexpr(n_tiles):
                b_row = n0 + N_TILE * nt + r
                for c in cutlass.range_constexpr(chunks):
                    k0 = k_warp0 + c * CHUNK + 16 * q
                    cute.copy(copy_b, gB_vec[b_row, (None, k0 // 16)], w8[nt * chunks + c, None])

            s_in = gSin[0]
            alpha = s_in * gSw[0]
            factor = Float32(1.0)
            if const_expr(self.fp8_act == "quant"):
                factor = _rcp_rn(s_in)
            qc = act_quant.QuantConstants(act_quant.NVFP4, gOutInvScale)

            if const_expr(self.use_pdl):
                griddepcontrol_wait()

            acc = cute.make_rmem_tensor(
                cute.make_layout((n_tiles * row_tiles, 4), stride=(4, 1)), Float32
            )
            acc.fill(0.0)
            swap: cutlass.Constexpr = self.swap_ab and n_tiles % 2 == 0
            if const_expr(swap):
                self._mainloop_fp8_swap(
                    acc, gA16, gA8, w8, factor, copy_a16, copy_a8, k_warp0, r, q, n_tiles
                )
            else:
                self._mainloop_fp8(
                    acc, gA16, gA8, w8, factor, copy_a16, copy_a8, k_warp0, r, q, n_tiles
                )

            if const_expr(swap):
                for pair in cutlass.range_constexpr(n_tiles // 2):
                    col = 2 * N_TILE * pair + r
                    red[warp, 2 * q, col] = acc[pair, 0]
                    red[warp, 2 * q + 1, col] = acc[pair, 1]
                    red[warp, 2 * q, col + N_TILE] = acc[pair, 2]
                    red[warp, 2 * q + 1, col + N_TILE] = acc[pair, 3]
            else:
                for nt in cutlass.range_constexpr(n_tiles):
                    for t in cutlass.range_constexpr(row_tiles):
                        col = N_TILE * nt + 2 * q
                        red[warp, 16 * t + r, col] = acc[nt * row_tiles + t, 0]
                        red[warp, 16 * t + r, col + 1] = acc[nt * row_tiles + t, 1]
                        red[warp, 16 * t + r + 8, col] = acc[nt * row_tiles + t, 2]
                        red[warp, 16 * t + r + 8, col + 1] = acc[nt * row_tiles + t, 3]
            cute.arch.sync_threads()

            vec4_cols: cutlass.Constexpr = cols // 4
            n_blks_cta: cutlass.Constexpr = cols // 16
            if const_expr(self.ksplit == 1):
                total_v: cutlass.Constexpr = num_rows * vec4_cols
                n_iters: cutlass.Constexpr = (total_v + threads - 1) // threads
                for it in cutlass.range_constexpr(n_iters):
                    v_idx = tidx + it * threads
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    if v_idx < total_v:
                        row = v_idx // vec4_cols
                        vc = v_idx % vec4_cols
                        c0 = vc * 4
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        for w in cutlass.range_constexpr(k_warps):
                            s0 = s0 + red[w, row, c0]
                            s1 = s1 + red[w, row, c0 + 1]
                            s2 = s2 + red[w, row, c0 + 2]
                            s3 = s3 + red[w, row, c0 + 3]
                        v0 = (s0 * alpha).to(BFloat16).to(Float32)
                        v1 = (s1 * alpha).to(BFloat16).to(Float32)
                        v2 = (s2 * alpha).to(BFloat16).to(Float32)
                        v3 = (s3 * alpha).to(BFloat16).to(Float32)
                    code16, sf_byte = act_quant.quantize_vector(qc, (v0, v1, v2, v3))
                    if v_idx < total_v:
                        row = v_idx // vec4_cols
                        vc = v_idx % vec4_cols
                        global_vc = cta * vec4_cols + vc
                        gQ16[row, global_vc] = Int16(code16)
                        if (vc & Int32(3)) == Int32(0):
                            gSf[row, global_vc >> Int32(2)] = Int8(sf_byte)
            else:
                for idx in cutlass.range(tidx, num_rows * cols, threads):
                    row = idx // cols
                    col = idx % cols
                    total = Float32(0.0)
                    for w in cutlass.range_constexpr(k_warps):
                        total = total + red[w, row, col]
                    part[row, col] = total
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                total_blks: cutlass.Constexpr = num_rows * n_blks_cta
                max_rank_blks: cutlass.Constexpr = (total_blks + self.ksplit - 1) // self.ksplit
                max_rank_v: cutlass.Constexpr = max_rank_blks * 4
                n_iters: cutlass.Constexpr = (max_rank_v + threads - 1) // threads
                for it in cutlass.range_constexpr(n_iters):
                    v_idx = tidx + it * threads
                    my_blk = v_idx >> Int32(2)
                    lane4 = v_idx & Int32(3)
                    blk_idx = kslice + my_blk * self.ksplit
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    if blk_idx < total_blks:
                        row = blk_idx // n_blks_cta
                        local_blk = blk_idx % n_blks_cta
                        c0 = local_blk * 16 + lane4 * 4
                        v0 = (self._cluster_sum(part, row, c0) * alpha).to(BFloat16).to(Float32)
                        v1 = (
                            (self._cluster_sum(part, row, c0 + 1) * alpha)
                            .to(BFloat16)
                            .to(Float32)
                        )
                        v2 = (
                            (self._cluster_sum(part, row, c0 + 2) * alpha)
                            .to(BFloat16)
                            .to(Float32)
                        )
                        v3 = (
                            (self._cluster_sum(part, row, c0 + 3) * alpha)
                            .to(BFloat16)
                            .to(Float32)
                        )
                    code16, sf_byte = act_quant.quantize_vector(qc, (v0, v1, v2, v3))
                    if blk_idx < total_blks:
                        row = blk_idx // n_blks_cta
                        local_blk = blk_idx % n_blks_cta
                        global_blk = cta * n_blks_cta + local_blk
                        gQ16[row, global_blk * 4 + lane4] = Int16(code16)
                        if lane4 == Int32(0):
                            gSf[row, global_blk] = Int8(sf_byte)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()

            if const_expr(self.use_pdl):
                griddepcontrol_launch_dependents()

    Fp8LowMNvfp4OutKernel.kernel.set_name_prefix(
        Fp8LowMNvfp4OutKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )
    return Fp8LowMNvfp4OutKernel


_COMPILED = {}
_FAILED = set()


def _valid_tactics(rows: int, k: int, n: int) -> list[tuple[int, int, int, bool, int]]:
    swap = rows <= 8
    cands = [
        (4, 2, 2, swap, 1),
        (4, 2, 2, swap, 2),
        (8, 2, 1, swap, 1),
        (4, 4, 4, swap, 1),
        (4, 2, 1, swap, 1),
        (8, 4, 2, swap, 1),
    ]
    out = []
    for k_warps, n_tiles, ksplit, sw, mb in cands:
        cols = 8 * n_tiles
        if n % cols != 0:
            continue
        if k % (k_warps * ksplit * 64) != 0:
            continue
        out.append((k_warps, n_tiles, ksplit, sw, mb))
    return out


def _default_tactic(rows: int, k: int, n: int) -> Optional[Tuple[int, int, int, bool, int]]:
    tactics = _valid_tactics(rows, k, n)
    return tactics[0] if tactics else None


def _compile(rows: int, k: int, n: int, fp8_act: str, tactic, use_pdl: bool):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute

    from tensorrt_llm._torch.cute_dsl_utils import graph_safe_cute_tensor

    k_warps, n_tiles, ksplit, swap, min_blocks = tactic
    kern = _kernel_class()(
        num_rows=rows,
        k_extent=k,
        k_warps=k_warps,
        use_pdl=use_pdl,
        n_fp8=n,
        n_tiles=n_tiles,
        fp8_act=fp8_act,
        ksplit=ksplit,
        swap_ab=swap,
        min_blocks=min_blocks,
    )
    dev = torch.cuda.current_device()
    a16 = torch.empty((rows, k), dtype=torch.bfloat16, device=dev)
    a8 = torch.empty((rows, k), dtype=torch.uint8, device=dev)
    b = torch.empty((n, k), dtype=torch.uint8, device=dev)
    s1 = torch.empty((1,), dtype=torch.float32, device=dev)
    q16 = torch.empty((rows, n // 4), dtype=torch.int16, device=dev)
    sf = torch.empty((rows, n // 16), dtype=torch.int8, device=dev)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kern,
        graph_safe_cute_tensor(a16, assumed_align=16),
        graph_safe_cute_tensor(a8, assumed_align=16),
        graph_safe_cute_tensor(b, assumed_align=16),
        graph_safe_cute_tensor(s1, assumed_align=4),
        graph_safe_cute_tensor(s1, assumed_align=4),
        graph_safe_cute_tensor(s1, assumed_align=4),
        graph_safe_cute_tensor(q16, assumed_align=16),
        graph_safe_cute_tensor(sf, assumed_align=16),
        stream,
    )


def _get_compiled(rows: int, k: int, n: int, fp8_act: str, tactic, use_pdl: bool):
    key = (rows, k, n, fp8_act, tactic, use_pdl)
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        fn = _COMPILED[key] = _compile(*key)
    return fn


def run_fp8_low_m_nvfp4_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    out_inv_scale: torch.Tensor,
    *,
    packed: Optional[torch.Tensor] = None,
    tactic: Optional[Tuple[int, int, int, bool, int]] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Run ``Fp8LowMNvfp4OutKernel`` and return ``(q_u8 [M, N/2], sf_u8 [M*N/16])`` or None."""
    import cuda.bindings.driver as cuda

    from tensorrt_llm._torch.cute_dsl_utils import graph_safe_cute_tensor

    rows, k = x.shape
    n = weight.shape[0]
    if tactic is None:
        tactic = _default_tactic(rows, k, n)
        if tactic is None:
            return None
    fp8_act = "fp8" if packed is not None else "quant"
    use_pdl = False
    fn = _get_compiled(rows, k, n, fp8_act, tactic, use_pdl)
    if fn is None:
        return None
    a8 = packed.view(torch.uint8) if packed is not None else x.view(torch.uint8)[:, :k]
    q_u8 = torch.empty((rows, n // 2), dtype=torch.uint8, device=x.device)
    sf_u8 = torch.empty((rows, n // 16), dtype=torch.uint8, device=x.device)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        graph_safe_cute_tensor(x, assumed_align=16),
        graph_safe_cute_tensor(a8, assumed_align=16),
        graph_safe_cute_tensor(weight.view(torch.uint8), assumed_align=16),
        graph_safe_cute_tensor(weight_scale.reshape(1), assumed_align=4),
        graph_safe_cute_tensor(input_scale.reshape(1), assumed_align=4),
        graph_safe_cute_tensor(out_inv_scale.reshape(1), assumed_align=4),
        graph_safe_cute_tensor(q_u8.view(torch.int16), assumed_align=16),
        graph_safe_cute_tensor(sf_u8.view(torch.int8), assumed_align=16),
        stream,
    )
    return q_u8, sf_u8.reshape(-1)


def fp8_low_m_nvfp4_out(
    x: torch.Tensor,
    proj,
    out_inv_scale: torch.Tensor,
    *,
    tactic: tuple[int, int, int, bool, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """SM107 fused FP8 projection -> linear NVFP4 ``(x_q, x_sf)`` for ``SmallMExpertEngine``."""
    if not _ENABLED or not is_sm107(x.device):
        return None
    if x.dtype != torch.bfloat16 or x.ndim != 2:
        return None
    rows, k = x.shape
    if not (1 <= rows <= _MAX_ROWS) or k % 256 != 0:
        return None
    weight = getattr(proj, "weight", None)
    input_scale = getattr(proj, "input_scale", None)
    weight_scale = getattr(proj, "weight_scale", None)
    if (
        weight is None
        or input_scale is None
        or weight_scale is None
        or weight.dtype != torch.float8_e4m3fn
        or weight.ndim != 2
        or weight.shape[1] != k
        or weight.shape[0] % 16 != 0
        or input_scale.numel() != 1
        or weight_scale.numel() != 1
    ):
        return None
    x = x.contiguous()
    if (x.data_ptr() | weight.data_ptr()) % 16 != 0:
        return None
    quantized = act_quant.take(x, proj)
    packed = quantized.data if quantized is not None else None
    if packed is not None and (not packed.is_contiguous() or packed.data_ptr() % 16 != 0):
        packed = None
    fail_key = (rows, k, weight.shape[0], packed is not None)
    if fail_key in _FAILED:
        return None
    try:
        res = run_fp8_low_m_nvfp4_out(
            x,
            weight,
            weight_scale,
            input_scale,
            out_inv_scale[:1],
            packed=packed,
            tactic=tactic,
        )
        if res is None and quantized is not None:
            act_quant.attach(x, quantized)
        return res
    except Exception as error:  # noqa: BLE001
        if torch.cuda.is_current_stream_capturing():
            raise
        _FAILED.add(fail_key)
        if quantized is not None:
            act_quant.attach(x, quantized)
        logger.warning(
            "SM107 Fp8LowMNvfp4OutKernel fallback to 2-kernel path "
            f"after {type(error).__name__}: {error}"
        )
        return None
