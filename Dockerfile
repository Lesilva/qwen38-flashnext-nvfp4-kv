# Derived image: Pennyroyal + QSA NVFP4 KV (+ optional fixes).
#   docker build -t qwen38-nvfp4-kv:3.1.7 .                                  # Pennyroyal 3.1.7 (default)
#   docker build --build-arg PENNY=3.1.5 \
#     --build-arg BASE=ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:6a10be9d0b34a3b78d81d20c649a1278ecea8acebdec835185a2605837c44f37 \
#     -t qwen38-nvfp4-kv:3.1.5 .                                            # Pennyroyal 3.1.5
#   docker build --build-arg PENNY=3.1.1 \
#     --build-arg BASE=ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:f2a6a8caf2d314fdcea37c2448e4548f97ab3ff201fe1e2426861347665da60b \
#     -t qwen38-nvfp4-kv:3.1.1 .                                            # Pennyroyal 3.1.1
#   docker build --build-arg PENNY=3.0.1 \
#     --build-arg BASE=ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:25400f5609a67a692a40e8567e4a0e635b619279ab411f2a363b02a06251f2d1 \
#     -t qwen38-nvfp4-kv:3.0.1 .                                            # Pennyroyal 3.0.1
#   docker build --build-arg PENNY=2.5.3 \
#     --build-arg BASE=ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:81d4d3d19b21e30b895f57e3628a8dd82c02a52c17e6234f5f3ea7836fd31fb3 \
#     -t qwen38-nvfp4-kv:2.5.3 .                                            # Pennyroyal 2.5.3
# The overlay files are complete replacements of that release's sources, so BASE and PENNY must match.
ARG BASE=ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:135cd55bc1d399631c62365135338d8904cbf9734c1602b9787b90b19b847a8d
FROM ${BASE}
ARG PENNY=3.1.7
USER 0:0

# Required: QSA NVFP4 KV cache.
COPY overlay/pennyroyal-${PENNY}/nvfp4-kv/python/ /opt/pennyroyal/python/

# Optional: Mamba ping-pong slot exhaustion fix (recommended with --prefill-decode-interval).
COPY overlay/pennyroyal-${PENNY}/optional-mamba-pingpong-fix/python/ /opt/pennyroyal/python/

# Optional (3.0.1, 3.1.1, 3.1.5 only; Pennyroyal 3.1.7 ships upstream relative MQA split-K):
# Uncomment when building PENNY=3.0.1, 3.1.1, or 3.1.5:
# COPY overlay/pennyroyal-${PENNY}/optional-qsa-indexer-splitk/python/ /opt/pennyroyal/python/

# Optional (3.1.5 and 3.1.7): wide-verify fast paths -- keep dense FP8 linears, HC mix, and FP8 lm_head on
# W8A16 / MIX2 fast paths up to 64 rows (NEXTN verify at 5-16 streams) and run QSA decode top-k across many CTAs.
# Uncomment for PENNY=3.1.5 or 3.1.7:
# COPY overlay/pennyroyal-${PENNY}/optional-wide-verify/python/ /opt/pennyroyal/python/
# ENV QWEN_C_MC_TOPK=1 QWEN_EP_HC_WIDE=1 QWEN_I_WIDE_LMHEAD=1 QWEN_J_WIDE_FP8LIN=1

# Optional (3.1.5 only; on 3.1.7 fused /Scale on relative MQA is integrated into optional-decode-prefill-bv):
# COPY overlay/pennyroyal-3.1.5/optional-qsa-mqa-fused/python/ /opt/pennyroyal/python/
# ENV QWEN_P_MQA_FUSED=1

# Optional (3.1.5 and 3.1.7): decode/prefill/Block-Verification set (A0/A1/A4/B2; on 3.1.7 also includes
# QWEN_P_MQA_FUSED=1 fused /Scale on relative MQA prefill and preserves QWEN_C_MC_TOPK=1):
# COPY overlay/pennyroyal-${PENNY}/optional-decode-prefill-bv/python/ /opt/pennyroyal/python/
# ENV QWEN_P_MQA_FUSED=1 QWEN_A_MQA_DEC_GRP=1 QWEN_A_FAST_CHAT=1 QWEN_A_GDN_PREFILL=1 QWEN_B_BLOCK_VERIFY=1

# Optional (3.1.7 only): 2026-12-01 fused draft sampler + sparse GQA / NVFP4 gather + 6-in-1 GDN prep + #168 EOS guard:
# - D3 (QWEN_D3_FUSED_DRAFT_SAMPLE=1): 2-kernel Split-V fused draft sampler (~5x faster on 96K draft vocab)
# - P1 (QWEN_P1_SPARSE_GQA_OPT=1): coalesced K + SM120 tuned sparse_gqa + batch metadata cache + fused K+V NVFP4 gather
# - P2 (QWEN_P2_GDN_6IN1=1): 6-in-1 GDN prefill prep fusing in-register l2norm(q/k) (bit-exact, 2.54x faster at M=2048)
# - S  (QWEN_S_REASONING_EOS_GUARD=1): mid-reasoning EOS guard (Pennyroyal #168)
# Must be copied AFTER nvfp4-kv and optional-decode-prefill-bv. Uncomment for PENNY=3.1.7:
# COPY overlay/pennyroyal-3.1.7/optional-fused-draft-prefill-eos/python/ /opt/pennyroyal/python/
# ENV QWEN_D3_FUSED_DRAFT_SAMPLE=1 QWEN_P1_SPARSE_GQA_OPT=1 QWEN_P2_GDN_6IN1=1 QWEN_S_REASONING_EOS_GUARD=1

# Optional (3.1.7 only): 2026-12-03 Prefill & Long-Context Bundle (patch 0006):
# - Prefill hc_mix Fused Norm + FP8-TC (QWEN_PREFILL_HC_FP8=1)
# - SGLang #50306 zero host-sync GDN prefill + startup 4-variant prewarm (QWEN_GDN_PREWARM=1)
# - SGLang #43032 packed varlen PLE short conv (QWEN_PREFILL_PLE_PACKED=1)
# - SGLang #41273 prefill-share scheduling (SGLANG_CHUNKED_PREFILL_RESERVE_TOKENS=1536)
# - Track P3 (#54463 causal_conv1d 8-tok prefetch ring, QWEN_P3_CONV1D=1) + D4b wide-GEMM SM120 PDL tuning
# Must be copied AFTER all earlier 3.1.7 overlays. Uncomment for PENNY=3.1.7:
# COPY overlay/pennyroyal-3.1.7/optional-prefill-longctx-bundle/python/ /opt/pennyroyal/python/
# ENV QWEN_PREFILL_HC_FP8=1 QWEN_GDN_PREWARM=1 QWEN_PREFILL_PLE_PACKED=1 QWEN_P3_CONV1D=1 SGLANG_CHUNKED_PREFILL_RESERVE_TOKENS=1536

# Also production-tested on Pennyroyal 3.1.5 / 3.1.7 (see docs/results.md §11-§15):
# ENV SGLANG_TRITON_PDL=1 FLASHINFER_GDN_WY_STRIDED_QKV=1 SGLANG_QSA_META_PAGE_PARALLEL=1

# 2.5.3 only: RecoverSSM none-mode budget fix (3.0+ ships the upstream fix).
# COPY overlay/pennyroyal-2.5.3/optional-recoverssm-budget/python/ /opt/pennyroyal/python/

ENV SGLANG_QSA_NVFP4_KV=1
