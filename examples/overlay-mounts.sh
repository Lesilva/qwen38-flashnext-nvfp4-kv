#!/usr/bin/env bash
# Print read-only `-v` mounts for the overlay, to paste into your own `docker run`
# on top of the stock Pennyroyal image of the same version (no image build needed). Usage:
#   ./examples/overlay-mounts.sh [--penny 3.1.7|3.1.5|3.1.1|3.0.1|2.5.3] \
#     [--with-pingpong-fix] [--with-splitk] [--with-recoverssm-budget] \
#     [--with-wide-verify] [--with-mqa-fused] [--with-decode-prefill-bv] \
#     [--with-fused-draft-prefill-eos] [--with-prefill-longctx-bundle]
# Optional performance/safety sets also print the env flags that turn their paths on.
# Notes:
#   - --with-splitk exists for 3.0.1/3.1.1/3.1.5 (3.1.7 ships upstream relative MQA split-K).
#   - --with-mqa-fused is a separate set on 3.1.5; on 3.1.7 it is integrated into --with-decode-prefill-bv.
#   - --with-fused-draft-prefill-eos exists for 3.1.7 only (D3/P1/P2/#168 + Track R1).
#   - --with-prefill-longctx-bundle exists for 3.1.7 only (hc_mix FP8-TC, #50306, #43032, #41273, #54463, D4b).
#   - --with-recoverssm-budget exists for 2.5.3 only; 3.0+ ships the upstream fix.
set -euo pipefail
PENNY=3.1.7; PINGPONG=0; BUDGET=0; SPLITK=0; WIDE=0; MQA_FUSED=0; DP_BV=0; FUSED_DPE=0; PREFILL_BUNDLE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --penny) PENNY="$2"; shift ;;
    --with-pingpong-fix) PINGPONG=1 ;;
    --with-splitk) SPLITK=1 ;;
    --with-recoverssm-budget) BUDGET=1 ;;
    --with-wide-verify) WIDE=1 ;;
    --with-mqa-fused) MQA_FUSED=1 ;;
    --with-decode-prefill-bv) DP_BV=1 ;;
    --with-fused-draft-prefill-eos) FUSED_DPE=1 ;;
    --with-prefill-longctx-bundle) PREFILL_BUNDLE=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
ROOT="$(cd "$(dirname "$0")/.." && pwd)/overlay/pennyroyal-$PENNY"
[ -d "$ROOT" ] || { echo "no overlay for Pennyroyal $PENNY" >&2; exit 2; }
if [ "$SPLITK" = 1 ] && [ ! -d "$ROOT/optional-qsa-indexer-splitk" ]; then
  echo "optional-qsa-indexer-splitk is only shipped for Pennyroyal 3.0.1, 3.1.1 and 3.1.5 (upstreamed in 3.1.7)" >&2; exit 2
fi
if [ "$WIDE" = 1 ] && [ ! -d "$ROOT/optional-wide-verify" ]; then
  echo "optional-wide-verify is only shipped for Pennyroyal 3.1.5 and 3.1.7" >&2; exit 2
fi
if [ "$MQA_FUSED" = 1 ] && [ ! -d "$ROOT/optional-qsa-mqa-fused" ]; then
  echo "optional-qsa-mqa-fused is a separate set on 3.1.5 only (on 3.1.7 use --with-decode-prefill-bv)" >&2; exit 2
fi
if [ "$DP_BV" = 1 ] && [ ! -d "$ROOT/optional-decode-prefill-bv" ]; then
  echo "optional-decode-prefill-bv is only shipped for Pennyroyal 3.1.5 and 3.1.7" >&2; exit 2
fi
if [ "$FUSED_DPE" = 1 ] && [ ! -d "$ROOT/optional-fused-draft-prefill-eos" ]; then
  echo "optional-fused-draft-prefill-eos is only shipped for Pennyroyal 3.1.7" >&2; exit 2
fi
if [ "$PREFILL_BUNDLE" = 1 ] && [ ! -d "$ROOT/optional-prefill-longctx-bundle" ]; then
  echo "optional-prefill-longctx-bundle is only shipped for Pennyroyal 3.1.7" >&2; exit 2
fi
if [ "$BUDGET" = 1 ] && [ ! -d "$ROOT/optional-recoverssm-budget" ]; then
  echo "optional-recoverssm-budget is not needed (and not shipped) for Pennyroyal $PENNY" >&2; exit 2
fi
emit() {  # emit <set>: one mount per file in that set
  find "$ROOT/$1" -type f \( -name '*.py' -o -name '*.cuh' \) | sort | while IFS= read -r f; do
    rel="${f#"$ROOT/$1/"}"
    # recoverssm-budget ships a kv_cache_configurator.py that already contains the
    # nvfp4-kv change; when selected, it replaces the nvfp4-kv copy.
    if [ "$1" = nvfp4-kv ] && [ "$BUDGET" = 1 ] && [ "$rel" = python/sglang/srt/mem_cache/kv_cache_configurator.py ]; then
      continue
    fi
    # optional-prefill-longctx-bundle supersedes overlapping files from earlier sets.
    if [ "$PREFILL_BUNDLE" = 1 ] && [ "$1" != optional-prefill-longctx-bundle ]; then
      case "$rel" in
        python/sglang/srt/managers/scheduler.py|\
        python/sglang/srt/models/qwen4_exp.py|\
        python/sglang/kernels/ops/gemm/hillclimb_wide_gemm.py|\
        python/sglang/srt/managers/schedule_batch.py|\
        python/sglang/srt/layers/attention/linear/gdn_backend.py|\
        python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py)
          continue ;;
      esac
    fi
    # optional-fused-draft-prefill-eos supersedes nvfp4_kv.py, qwen_sparse_attn_backend.py,
    # triton_gdn_fused_proj.py, gdn_backend.py, gdn_flashinfer.py, and spec_utils.py.
    if [ "$FUSED_DPE" = 1 ] && [ "$1" != optional-fused-draft-prefill-eos ]; then
      case "$rel" in
        python/sglang/srt/layers/attention/qsa/nvfp4_kv.py|\
        python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py|\
        python/sglang/kernels/ops/attention/triton_gdn_fused_proj.py|\
        python/sglang/srt/layers/attention/linear/gdn_backend.py|\
        python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py|\
        python/sglang/srt/speculative/spec_utils.py)
          continue ;;
      esac
    fi
    # optional-decode-prefill-bv supersedes mqa.py and qsa_indexer.py from earlier sets.
    if [ "$DP_BV" = 1 ]; then
      if [ "$1" != optional-decode-prefill-bv ] && { [ "$rel" = python/sglang/srt/layers/attention/qsa/mqa.py ] || [ "$rel" = python/sglang/srt/layers/attention/qsa/qsa_indexer.py ]; }; then
        continue
      fi
    elif [ "$MQA_FUSED" = 1 ]; then
      if [ "$1" = optional-qsa-indexer-splitk ] && [ "$rel" = python/sglang/srt/layers/attention/qsa/mqa.py ]; then
        continue
      fi
      if [ "$1" = optional-wide-verify ] && [ "$rel" = python/sglang/srt/layers/attention/qsa/qsa_indexer.py ]; then
        continue
      fi
    fi
    printf -- '-v %q:/opt/pennyroyal/%s:ro \\\n' "$f" "$rel"
  done
}
emit nvfp4-kv
[ "$PINGPONG" = 1 ] && emit optional-mamba-pingpong-fix
[ "$SPLITK" = 1 ] && emit optional-qsa-indexer-splitk
[ "$BUDGET" = 1 ] && emit optional-recoverssm-budget
[ "$WIDE" = 1 ] && emit optional-wide-verify
[ "$MQA_FUSED" = 1 ] && emit optional-qsa-mqa-fused
[ "$DP_BV" = 1 ] && emit optional-decode-prefill-bv
[ "$FUSED_DPE" = 1 ] && emit optional-fused-draft-prefill-eos
[ "$PREFILL_BUNDLE" = 1 ] && emit optional-prefill-longctx-bundle
if [ "$WIDE" = 1 ]; then
  for v in QWEN_C_MC_TOPK QWEN_EP_HC_WIDE QWEN_I_WIDE_LMHEAD QWEN_J_WIDE_FP8LIN; do echo "-e $v=1 \\"; done
fi
if [ "$MQA_FUSED" = 1 ] || { [ "$DP_BV" = 1 ] && [ "$PENNY" = 3.1.7 ]; }; then
  echo "-e QWEN_P_MQA_FUSED=1 \\"
fi
if [ "$DP_BV" = 1 ]; then
  for v in QWEN_A_MQA_DEC_GRP QWEN_A_FAST_CHAT QWEN_A_GDN_PREFILL QWEN_B_BLOCK_VERIFY; do echo "-e $v=1 \\"; done
fi
if [ "$FUSED_DPE" = 1 ]; then
  for v in QWEN_D3_FUSED_DRAFT_SAMPLE QWEN_P1_SPARSE_GQA_OPT QWEN_P2_GDN_6IN1 QWEN_S_REASONING_EOS_GUARD; do echo "-e $v=1 \\"; done
fi
if [ "$PREFILL_BUNDLE" = 1 ]; then
  for v in QWEN_PREFILL_HC_FP8 QWEN_GDN_PREWARM QWEN_PREFILL_PLE_PACKED QWEN_P3_CONV1D; do echo "-e $v=1 \\"; done
  echo "-e SGLANG_CHUNKED_PREFILL_RESERVE_TOKENS=1536 \\"
fi
echo "-e SGLANG_QSA_NVFP4_KV=1 \\"
