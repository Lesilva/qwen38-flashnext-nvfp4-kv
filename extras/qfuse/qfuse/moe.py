"""Kernel 'moe': decode-size NVFP4 W4A4 expert MoE (qf_moe.cu) in place of the FlashInfer CUTLASS runner.
Extended in 2026-12-01 (D2): supports 1..16 rows via QFUSE_MOE_MAX_T (default 8; set 12 for C1..C3 on 512-expert
Qwen3.8 Flash-Next — 16 regresses C4 on 512 experts due to ~137 unique experts/step, while 12 wins C3 cleanly).
T<=8 uses the original MAXT=8 template; 9<=T<=16 uses MAXT=16 (bit-identical row-independent output).
"""
import os as _os
import torch

from . import MODE, STATE, check_contract, count, dump, ext, log
from .selfcheck import record, rel_err

TOL = 0.05
SPLIT = _os.environ.get("QFUSE_MOE_SPLIT", "") == "1"
MAX_T = max(8, min(16, int(_os.environ.get("QFUSE_MOE_MAX_T", "8"))))
_layers = {}
_warm = [False]


def _eligible(dispatch_output, quant_info, runner_config, output, enable_alltoall):
    x = dispatch_output.hidden_states
    topk = dispatch_output.topk_output
    return (
        output is None
        and not enable_alltoall
        and quant_info.quant_type == "fp4"
        and x.dim() == 2
        and 1 <= x.shape[0] and (SPLIT or x.shape[0] <= MAX_T)
        and x.shape[1] == 2560
        and x.dtype == torch.bfloat16
        and getattr(dispatch_output, "hidden_states_scale", None) is None
        and quant_info.moe_ep_size == 1
        and quant_info.moe_tp_size == 1
        and runner_config.is_gated
        and runner_config.activation == "silu"
        and not runner_config.apply_router_weight_on_input
        and runner_config.gemm1_alpha is None
        and runner_config.gemm1_beta is None
        and runner_config.gemm1_clamp_limit is None
        and runner_config.swiglu_limit is None
        and not runner_config.num_fused_shared_experts
        and topk.topk_ids.dim() == 2
        and topk.topk_ids.shape[-1] == 10
        and quant_info.w13_weight.dtype == torch.uint8
        and quant_info.w13_weight.shape[0] == 512
        and quant_info.quant_scales is not None
        and len(quant_info.quant_scales) == 6
        and not torch.compiler.is_compiling()
    )


_split_checked = [False]


def _call(x, topk, quant_info):
    if x.shape[0] > MAX_T:
        count("moe.split")
        ids, w = topk.topk_ids, topk.topk_weights
        y = torch.cat([_call1(x[i:i + MAX_T], ids[i:i + MAX_T], w[i:i + MAX_T], quant_info) for i in range(0, x.shape[0], MAX_T)])
        if not _split_checked[0] and x.shape[0] >= 16:
            y4 = torch.cat([_call1(x[i:i + 4], ids[i:i + 4], w[i:i + 4], quant_info) for i in range(0, x.shape[0], 4)])
            count("moe.split_identical" if torch.equal(y, y4) else "moe.split_mismatch")
            _split_checked[0] = True
            dump(force=True)
        else:
            dump()
        return y
    return _call1(x, topk.topk_ids, topk.topk_weights, quant_info)


def _call1(x, topk_ids, topk_weights, quant_info):
    qs = quant_info.quant_scales
    return ext().nvfp4_moe_decode(
        x.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        quant_info.w13_weight,
        qs[1],
        qs[2],
        qs[0],
        quant_info.w2_weight,
        qs[4],
        qs[5],
        qs[3],
    )


def _install(module):
    if not check_contract("moe", module, ["_run_flashinfer_cutlass", "_prepare_input", "FlashInferCutlassMoeQuantInfo"]):
        STATE["kernels"]["moe"] = "off: contract mismatch"
        return
    orig = module._run_flashinfer_cutlass

    def _run_flashinfer_cutlass(*, dispatch_output, quant_info, runner_config, output=None, enable_alltoall=False):
        def stock():
            return orig(
                dispatch_output=dispatch_output,
                quant_info=quant_info,
                runner_config=runner_config,
                output=output,
                enable_alltoall=enable_alltoall,
            )

        capturing = torch.cuda.is_current_stream_capturing()
        x = dispatch_output.hidden_states
        if not _warm[0] and not capturing and isinstance(x, torch.Tensor) and x.is_cuda:
            ext().nvfp4_moe_prealloc(x, MAX_T)
            _warm[0] = True
            log("moe scratch allocated (max_t=%d)" % MAX_T)
        if not _warm[0] or not _eligible(dispatch_output, quant_info, runner_config, output, enable_alltoall):
            return stock()
        topk = dispatch_output.topk_output
        key = quant_info.w13_weight.data_ptr()
        if MODE == "selftest":
            ref = stock()
            if not capturing:
                y1 = _call(x, topk, quant_info)
                y2 = _call(x, topk, quant_info)
                record("moe", x.shape[0], y1, y2, ref)
            return ref
        ok = _layers.get(key)
        if ok is False:
            return stock()
        if ok is None:
            if capturing:
                count("moe.capture_unverified")
                return stock()
            ref = stock()
            y = _call(x, topk, quant_info)
            r, m = rel_err(y, ref)
            good = ref.shape == y.shape and ref.dtype == y.dtype and (r <= TOL or m <= 1e-6)
            _layers[key] = bool(good)
            count("moe.verified" if good else "moe.rejected")
            if not good:
                log("moe layer rejected: rel=%g max_abs=%g" % (r, m))
            dump(force=True)
            return ref
        count("moe.fast")
        if x.shape[0] > 8:
            count("moe.fast_wide")
        dump()
        return _call(x, topk, quant_info)

    module._run_flashinfer_cutlass = _run_flashinfer_cutlass
    STATE["kernels"]["moe"] = MODE
    log("moe installed (max_t=%d)" % MAX_T)


TARGETS = [("sglang.srt.layers.moe.moe_runner.flashinfer_cutlass", _install)]
