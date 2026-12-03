"""Kernel 'moe': hybrid decode-size NVFP4 W4A4 expert MoE in place of FlashInfer CUTLASS.
2026-12-02 (Track M1 hybrid dispatch):
  - 1 <= T <= QFUSE_MOE_MAX_T (default 8 when TC enabled): qf_moe.cu (2-kernel fused, fastest at C1/C2)
  - QFUSE_MOE_TC_MIN_T <= T <= QFUSE_MOE_TC_MAX_T (default 9..64 when QFUSE_MOE_TC=1): qf_moe_tc.cu
    (SM120 native mma.sync.aligned.kind::mxf4nvf4.block_scale, 100% bit-exact to CUTLASS, 1.15-1.20x faster at C3..C16)
  - T > 64 (prefill): stock FlashInfer CUTLASS.
Startup verification checks BOTH qf_moe and qf_moe_tc on the first non-capturing call of each layer so both
paths are verified and eligible before CUDA graph capture begins.
"""
import os as _os
import torch

from . import MODE, STATE, check_contract, count, dump, ext, log
from .selfcheck import record, rel_err

TOL = 0.05
TC_TOL = 0.01
SPLIT = _os.environ.get("QFUSE_MOE_SPLIT", "") == "1"
TC_ON = _os.environ.get("QFUSE_MOE_TC", "1").lower() in ("1", "true", "yes", "on")
TC_MIN_T = max(1, min(64, int(_os.environ.get("QFUSE_MOE_TC_MIN_T", "9"))))
TC_MAX_T = max(TC_MIN_T, min(64, int(_os.environ.get("QFUSE_MOE_TC_MAX_T", "64"))))
MAX_T = max(8, min(16, int(_os.environ.get("QFUSE_MOE_MAX_T", "8"))))
_EFF_MAX_T = max(MAX_T, TC_MAX_T) if TC_ON else MAX_T

_layers = {}     # data_ptr(w13) -> True / False for qf_moe
_tc_layers = {}  # data_ptr(w13) -> True / False for qf_moe_tc
_warm = [False]


def _eligible(dispatch_output, quant_info, runner_config, output, enable_alltoall):
    x = dispatch_output.hidden_states
    topk = dispatch_output.topk_output
    return (
        output is None
        and not enable_alltoall
        and quant_info.quant_type == "fp4"
        and x.dim() == 2
        and 1 <= x.shape[0] and (SPLIT or x.shape[0] <= _EFF_MAX_T)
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


def _call_qf1(x, topk_ids, topk_weights, quant_info):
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


def _call_tc1(x, topk_ids, topk_weights, quant_info):
    qs = quant_info.quant_scales
    return ext().nvfp4_moe_tc_decode(
        x.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        quant_info.w13_weight,
        qs[1].view(torch.uint8),
        qs[2],
        qs[0],
        quant_info.w2_weight,
        qs[4].view(torch.uint8),
        qs[5],
        qs[3],
    )


def _call(x, topk, quant_info, use_tc=False):
    if SPLIT and x.shape[0] > MAX_T:
        count("moe.split")
        ids, w = topk.topk_ids, topk.topk_weights
        y = torch.cat([_call_qf1(x[i:i + MAX_T], ids[i:i + MAX_T], w[i:i + MAX_T], quant_info) for i in range(0, x.shape[0], MAX_T)])
        if not _split_checked[0] and x.shape[0] >= 16:
            y4 = torch.cat([_call_qf1(x[i:i + 4], ids[i:i + 4], w[i:i + 4], quant_info) for i in range(0, x.shape[0], 4)])
            count("moe.split_identical" if torch.equal(y, y4) else "moe.split_mismatch")
            _split_checked[0] = True
            dump(force=True)
        else:
            dump()
        return y
    if use_tc:
        return _call_tc1(x, topk.topk_ids, topk.topk_weights, quant_info)
    return _call_qf1(x, topk.topk_ids, topk.topk_weights, quant_info)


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
            if TC_ON:
                ext().nvfp4_moe_tc_prealloc(x)
            _warm[0] = True
            log("moe scratch allocated (max_t=%d tc=%s tc_range=%d..%d)" % (MAX_T, TC_ON, TC_MIN_T, TC_MAX_T))
        if not _warm[0] or not _eligible(dispatch_output, quant_info, runner_config, output, enable_alltoall):
            return stock()
        topk = dispatch_output.topk_output
        T = x.shape[0]
        key = quant_info.w13_weight.data_ptr()
        if MODE == "selftest":
            ref = stock()
            if not capturing:
                if T <= MAX_T:
                    y1 = _call(x, topk, quant_info, use_tc=False)
                    y2 = _call(x, topk, quant_info, use_tc=False)
                    record("moe", T, y1, y2, ref)
                if TC_ON and T <= TC_MAX_T:
                    y1 = _call(x, topk, quant_info, use_tc=True)
                    y2 = _call(x, topk, quant_info, use_tc=True)
                    record("moe_tc", T, y1, y2, ref)
            return ref

        want_tc = TC_ON and (TC_MIN_T <= T <= TC_MAX_T) and not SPLIT
        ok_qf = _layers.get(key)
        ok_tc = _tc_layers.get(key)

        # Verify BOTH qf_moe and qf_moe_tc on the first non-capturing call of each layer so both
        # are ready before CUDA graph capture begins (even if warmup only uses T=1 or T=4).
        need_qf_verify = (ok_qf is None) and (T <= MAX_T)
        need_tc_verify = TC_ON and (ok_tc is None) and (T <= TC_MAX_T)
        if need_qf_verify or need_tc_verify:
            if capturing:
                count("moe.capture_unverified")
                return stock()
            ref = stock()
            if need_qf_verify:
                y = _call_qf1(x, topk.topk_ids, topk.topk_weights, quant_info)
                r, m = rel_err(y, ref)
                good = ref.shape == y.shape and ref.dtype == y.dtype and (r <= TOL or m <= 1e-6)
                _layers[key] = bool(good)
                count("moe.verified" if good else "moe.rejected")
                if not good:
                    log("moe qf layer rejected: rel=%g max_abs=%g" % (r, m))
            if need_tc_verify:
                yt = _call_tc1(x, topk.topk_ids, topk.topk_weights, quant_info)
                rt, mt = rel_err(yt, ref)
                good_t = ref.shape == yt.shape and ref.dtype == yt.dtype and (rt <= TC_TOL or mt <= 1e-6)
                _tc_layers[key] = bool(good_t)
                count("moe.tc_verified" if good_t else "moe.tc_rejected")
                if not good_t:
                    log("moe tc layer rejected: rel=%g max_abs=%g" % (rt, mt))
            dump(force=True)
            return ref

        if want_tc:
            if ok_tc is True:
                count("moe.fast_tc")
                dump()
                return _call(x, topk, quant_info, use_tc=True)
            return stock()

        if T <= MAX_T or SPLIT:
            if ok_qf is True:
                count("moe.fast")
                if T > 8:
                    count("moe.fast_wide")
                dump()
                return _call(x, topk, quant_info, use_tc=False)
            return stock()

        return stock()

    module._run_flashinfer_cutlass = _run_flashinfer_cutlass
    STATE["kernels"]["moe"] = MODE
    log("moe installed (max_t=%d tc=%s tc_range=%d..%d)" % (MAX_T, TC_ON, TC_MIN_T, TC_MAX_T))


TARGETS = [("sglang.srt.layers.moe.moe_runner.flashinfer_cutlass", _install)]
