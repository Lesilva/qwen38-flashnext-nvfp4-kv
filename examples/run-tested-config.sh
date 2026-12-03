#!/usr/bin/env bash
# The exact serving configuration this patch set runs in production with
# (Pennyroyal 3.1.7, 1x RTX PRO 6000 Blackwell 96 GB, 350 W, 89 GiB host RAM).
# Adjust MODEL_DIR and anything marked "checkpoint-specific" for your setup.
set -euo pipefail
IMAGE="${IMAGE:-qwen38-nvfp4-kv:3.1.7}"      # built from ../Dockerfile
MODEL_DIR="${MODEL_DIR:?set MODEL_DIR to the checkpoint directory}"
PORT="${PORT:-30000}"

docker run -d --name qwen38-nvfp4-kv \
  --gpus device=0 --network host --ipc host --ulimit memlock=-1:-1 \
  --memory 78g --user 0:0 \
  --health-cmd "/opt/pennyroyal/.venv/bin/python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=3)\"" \
  --health-interval=30s --health-timeout=5s --health-start-period=900s --health-retries=3 \
  -e SGLANG_QSA_NVFP4_KV=1 \
  -e SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=true \
  -e SGLANG_MAMBA_CONV_DTYPE=bfloat16 \
  -e SGLANG_SM120_ONLINE_MXFP8=true \
  -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e FLASHINFER_GDN_FP16_ACCUM_MMA=1 \
  -e SGLANG_TRITON_PDL=1 \
  -e FLASHINFER_GDN_WY_STRIDED_QKV=1 \
  -e SGLANG_QSA_META_PAGE_PARALLEL=1 \
  -v "$MODEL_DIR":/models/nvfp4:ro \
  --entrypoint /opt/pennyroyal/.venv/bin/python \
  "$IMAGE" -m sglang.launch_server \
  --model-path /models/nvfp4 --host 0.0.0.0 --port "$PORT" \
  --quantization modelopt_fp4 --dtype bfloat16 \
  --kv-cache-dtype nvfp4 \
  --speculative-draft-kv-cache-dtype fp8_e4m3 \
  --max-total-tokens 1650000 \
  --mem-fraction-static 0.98 \
  --context-length 524288 \
  --json-model-override-args '{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}' \
  --page-size 64 --max-running-requests 16 \
  --chunked-prefill-size 2048 --prefill-decode-interval 1 \
  --mamba-radix-cache-strategy extra_buffer_lazy --mamba-ssm-dtype bfloat16 \
  --max-mamba-cache-size 48 --mamba-max-states-per-path 5 --mamba-track-interval 64 \
  --gdn-mtp-cache-mode none \
  --linear-attn-decode-backend flashinfer --linear-attn-prefill-backend flashinfer \
  --ple-offload-embedding \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --speculative-draft-model-quantization unquant \
  --cuda-graph-bs-decode 1 2 3 4 5 6 8 12 16 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder
# Notes
# - --kv-cache-dtype nvfp4 + SGLANG_QSA_NVFP4_KV=1 enable the QSA NVFP4 path. Switch back
#   to FP8 with --kv-cache-dtype fp8_e4m3 (same image, env var ignored).
# - --max-total-tokens is REQUIRED with NVFP4 for now: the stock capacity planner still
#   budgets a full-pool dequant workspace that this path never allocates. 1,500,000 left
#   ~2 GiB free under load with the 71 GiB-weight checkpoint we used; start lower on
#   other checkpoints and raise it while watching nvidia-smi.
# - --prefill-decode-interval 1 keeps other streams decoding during long prefills;
#   use it together with the optional ping-pong fix.
# - --gdn-mtp-cache-mode none: on 2.5.3 add the optional RecoverSSM budget fix; 3.0 ships it.
# - Fixed MTP (3 steps / 4 draft tokens) measured faster on our workload than 3.0's adaptive MTP
#   (C1 -3%, -0.86 GiB headroom). Try --speculative-num-steps 7 --speculative-num-draft-tokens 8
#   --speculative-adaptive --speculative-adaptive-config <adaptive-next.json> for code-rewrite-heavy use.
# - --ple-offload-embedding, --quantization modelopt_fp4, the online MXFP8 flag and the
#   YaRN override are checkpoint-/goal-specific (we serve 512K via YaRN x2).
# - Production on Pennyroyal 3.1.7 also enables optional-wide-verify, optional-decode-prefill-bv
#   (QWEN_P_MQA_FUSED=1 QWEN_A_MQA_DEC_GRP=1 QWEN_A_FAST_CHAT=1 QWEN_A_GDN_PREFILL=1
#   QWEN_B_BLOCK_VERIFY=1 + --speculative-use-rejection-sampling), optional-fused-draft-prefill-eos
#   (QWEN_D3_FUSED_DRAFT_SAMPLE=1 QWEN_P1_SPARSE_GQA_OPT=1 QWEN_P2_GDN_6IN1=1
#   QWEN_S_REASONING_EOS_GUARD=1 + SGLang #50622/#53163 & Penny #176),
#   optional-prefill-longctx-bundle (QWEN_PREFILL_HC_FP8=1 QWEN_GDN_PREWARM=1
#   QWEN_PREFILL_PLE_PACKED=1 QWEN_P3_CONV1D=1 SGLANG_CHUNKED_PREFILL_RESERVE_TOKENS=1536),
#   and extras/qfuse (QFUSE=on QFUSE_KERNELS=moe QFUSE_MOE_MAX_T=8 QFUSE_MOE_TC=1
#   QFUSE_MOE_TC_MIN_T=9 QFUSE_MOE_TC_MAX_T=64 PYTHONPATH=/opt/qfuse/boot).
#   With 96 GB VRAM + --max-total-tokens 1650000 --mem-fraction-static 0.98, SGLang auto-clamps
#   the pool to 1,577,472 tokens (+77,504 over 1.5M) with 3,451 MiB startup free VRAM and
#   2,731 MiB minimum free VRAM after 128K mixed-prefill + 386K needle + C1-C16 stress.
#   Note: --health-cmd overrides Pennyroyal 3.1.7's default :8000 probe.
