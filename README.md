# qwen38-flashnext-nvfp4-kv

**NVFP4 KV cache for Qwen3.8 Flash-Next's QSA sparse attention on SGLang (Pennyroyal build).**

It cuts KV memory by ~41% at ~1–2% decode cost. On a single RTX PRO 6000 (96 GB) that is enough for a 1.5M-token pool, 512K context and prefill/decode interleaving all at once. The quality difference was not measurable (24-window paired NLL, 8K–128K).

[中文说明见下方](#中文说明)

| | FP8 KV (stock) | NVFP4 KV (this repo) |
|---|---:|---:|
| Target KV pool, 1M tokens | 12.16 GiB | **7.15 GiB** |
| Free VRAM after CUDA graphs (1M pool) | ~2.3 GiB | **~7.35 GiB** |
| Decode throughput (24-case geomean, same config) | 1.000 | 0.989 |
| MTP acceptance length | 2.297 | 2.315 |
| Cold prefill 8K–240K | 11.1–9.7K tok/s | −0.2…−0.6 % |
| 490K three-needle retrieval | pass | pass |

Full numbers: [docs/results.md](docs/results.md). How it works: [docs/design.md](docs/design.md).

## Status

- **2026-12-03: `optional-prefill-longctx-bundle` (`3.1.7`, patch `0006`) + 1.58M KV Pool Expansion.** Six env-gated prefill & long-context optimizations promoted on top of the 2026-12-02 stack:
  - **`QWEN_PREFILL_HC_FP8=1` (`hc_mix_prefill_sm120.py` + `hyperconnection.py`):** Fused RMSNorm + dynamic FP8 quantization into SM120 FP8 Tensor-Core `hc_mix` for prefill (`M ≥ 128`), saving **5.21 ms/chunk** at `M=2048` (`cos=0.999996`, `y_max=0.0078`).
  - **`QWEN_GDN_PREWARM=1` (SGLang `#50306`):** Eliminates GDN prefill GPU→CPU host syncs per chunk and prewarms all 4 FlashInfer SM120 GDN prefill variants before CUDA graph capture (`Prewarmed FlashInfer GDN prefill (4 variants, ckpt=64) in 19.0 s`), removing the legacy **3.5–4.0 s first-concurrent-prefill JIT freeze**.
  - **`QWEN_PREFILL_PLE_PACKED=1` (SGLang `#43032`, `qwen4_short_conv.py` + `qwen4_exp.py`):** Packed varlen Triton PLE Layer-2 short conv (**5.67×–15.94× faster**, **100% bit-exact**), eliminating >2.2 GiB mixed-prefill padding OOM spikes.
  - **`SGLANG_CHUNKED_PREFILL_RESERVE_TOKENS=1536` (SGLang `#41273`, `scheduler.py` + `schedule_policy.py`):** Rebased `prefill-share` onto Pennyroyal 3.1.7 (preserving Mamba ping-pong fix A) so short subagents piggyback directly inside active long-context chunked prefills (`#new-seq: 3, #new-token: 2048` while `#pending-token: 77712`).
  - **`QWEN_P3_CONV1D=1` (SGLang `#54463`) + Track D4b (`hillclimb_wide_gemm.py`):** 100% bit-exact 8-token prefetch ring in `causal_conv1d_triton.py` (`1.09×–1.33×`) + SM120 PDL & L2-cold multi-weight tuned wide-GEMM configs.
  - **KV Pool Expansion (`--max-total-tokens 1650000`):** Auto-clamped by SGLang under `--mem-fraction-static 0.98` to **`1,577,472` tokens** (**+77,504 / +5.2%** over 1.5M) with `3,451 MiB` startup free VRAM and `2,731 MiB` post-stress free VRAM.
  - **Served A/B on one PRO 6000 (350 W, vs 2026-12-02 production):** 386K cold prefill **+11.9%** (`10,878 → 12,172 tok/s`, TTFT `35.50 → 31.65 s`, needle HIT, decode `372.1 tok/s`); 126K cold prefill **`13,018 tok/s`** (peak `13,455 tok/s`); **mid-126K short subagent TTFT `0.180 s` / total `0.335 s`** (**>45× faster** than 8–50+ s head-of-line blocking, zero OOM, `2,903 MiB` free); 108K cold prefill **+6.6%** (`11,893 → 12,678 tok/s`); C4 warm 90K+4K **TTFT -5.7% / decode +3.8%**; `T=0` C1 `316.4` (+0.5%), C3 `647.3` (+6.3%), C12 `1,371.9` (+2.4%), global `accept_length = 2.853`, `qfuse` 49/49 verified, 0 errors. Details: [docs/results.md §15](docs/results.md#15-prefill--long-context-bundle-hc_mix-fp8-tc-50306-43032-41273-54463-d4b--158m-kv-pool-production-since-2026-12-03).
- **2026-12-02: SM120 Native FP4 Tensor-Core MoE (`extras/qfuse` `qf_moe_tc`) + Track R1 (`#50622`, `#53163`, Penny `#176` in `3.1.7` `0005`).**
  - **`qf_moe_tc` (`QFUSE_MOE_TC=1`, `T = 9..64`, `QFUSE_MOE_MAX_T=8` for `T = 1..8`):** Adapted NVIDIA's SGLang `#53370` hardware block-scaled FP4 Tensor-Core MMA (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`) for standard ModelOpt NVFP4 (`E=512, H=2560, I=640, top_k=10`) with contiguous row-major activation scales (100 KB vs 10.5 MB swizzled), single-CTA `O(1)` `tile_desc` dispatch, `kMaxRows=8`, `8 warps / kTileM=128`, `L2::256B`, and 6-kernel PDL chaining (~6 MiB persistent workspace). **100.0% bit-for-bit identical (`rel_l2 = 0.000000`, `torch.equal == True`) to FlashInfer CUTLASS** across `T = 1..64`, **1.15×–1.20× faster than CUTLASS on 192 MB L2-flushed cold HBM** (`-2.41 to -4.42 ms/step` across 49 layers), verified on all 49/49 FP4 MoE layers (`moe.tc_verified=49, moe.verified=49, rejected=0`).
  - **Track R1 (merged into `pennyroyal-3.1.7` `optional-fused-draft-prefill-eos` `0005`, `tests/test_r1_fixes.py` 4/4 PASS):** SGLang `#50622` (eliminates GPU→CPU stream syncs in QSA `_extend_token_to_batch_idx` & `capture_mtp_sparse_indices`), SGLang `#53163` (`_fa2_graph_scratch` lifetime pin after larger eager batches), and Pennyroyal `#176` / SGLang `#50449` (`qwen3_coder` strict JSON guard preventing stream crashes on brace-written arrays like `{"-X", "utf8"}` or `NaN`/`Infinity`).
  - **Served A/B on one PRO 6000 (350 W, vs 2026-12-01 production):** `T=0` C1 `314.8 tok/s` (+0.3%), C3 **+6.1%** (`574.1 → 608.9`, +8.8%/req), C4 **+4.5%** (`705.8 → 737.4`, +7.2%/req), C6 **+2.5%** (`981.5`), C8 **+2.8%** (`1,150.0`), C12 wall **-5.0%**, C16 **+5.0%** (`1,583.1 → 1,661.8 tok/s`, wall **-6.7%**); `T=0.7 p=0.95` C3 **+9.5%** (`569.6 → 623.7`); 106–111K cold decode **+11.7%** (`311.7 → 348.3 tok/s`); 386K needle pass (`10,878 tok/s` prefill, `328.3 tok/s` decode); startup free VRAM jumped **+888 MiB** (`3,227 → 4,115 MiB`). Details: [docs/results.md §14](docs/results.md#14-sm120-native-fp4-tensor-core-moe-qf_moe_tc--track-r1-5062253163176-production-since-2026-12-02).
- **2026-12-01: Pennyroyal 3.1.7 rebase + `optional-fused-draft-prefill-eos` (`0005`) + `qfuse` D2 (`QFUSE_MOE_MAX_T=12`).** Rebased all overlays onto Pennyroyal **3.1.7** (`ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:135cd55b…`, which brings native Anthropic `/v1/messages` thinking + `display:"updates"`, upstream relative MQA split-K, and zero-drift `qfuse` contracts) and added four env-gated optimizations plus wider `qf_moe`:
  - **`QFUSE_MOE_MAX_T=12` (D2, `extras/qfuse`):** Templates `qf_moe.cu` for `MAXT ∈ {8, 16}` (`T ≤ 8` bit-identical to `MAXT=8`). Real 512-expert serving showed `MAX_T=16` regresses C4 (`M=16`, ~137 unique experts/step, −9.8% to −14.4%), while **`MAX_T=12`** unlocks C3 (`M=12`, **+5.5% to +10.3%**) and leaves C4 on CUTLASS with zero regression.
  - **`QWEN_D3_FUSED_DRAFT_SAMPLE=1` (D3):** 2-kernel Split-V fused draft sampler for 96K FR-Spec draft vocabularies (`kernels/ops/speculative/fused_draft_sample.py`, **4.71×–5.14× faster**: `67.6–79.9 → 14.3–16.4 µs`, greedy bit-exact, sampled `max_diff=1.27e-4`).
  - **`QWEN_P1_SPARSE_GQA_OPT=1` (P1):** Coalesced K + SM120-tuned `sparse_gqa` (`BN=32, W=4, S=3`) + batch-level QSA metadata cache (eliminates 23–24 host syncs/chunk) + fused vectorized K+V `nvfp4_gather_dequant_kv` (bit-exact vs separate K/V gather, **1.19×–1.22×** kernel speedup).
  - **`QWEN_P2_GDN_6IN1=1` (P2):** 6-in-1 GDN prefill prep fusing in-register `l2norm(q/k)` into `fused_gdn_prefill_prep` (bit-exact `torch.equal`, **2.54× faster** at `M=2048`: `39.5 → 15.5 µs` across 36 GDN layers).
  - **`QWEN_S_REASONING_EOS_GUARD=1` (S, Pennyroyal `#168`):** Suppresses bare model EOS before `</think>` while preserving explicit user `stop_token_ids` and non-reasoning requests (7/7 unit tests pass).
  - **Served A/B on one PRO 6000 (350 W, vs 2026-11-30 3.1.5 production):** `T=0` C1 **+2.5%** (`281.1 → 288.0 tok/s`), C3 up to **+6.1%** (`556.5 → 590.6`), C8 **+6.1%–+8.6%** (`949.4 → 1,007–1,031 tok/s`); `T=0.7, top_p=0.95` C3 **+10.3%** (`493.3 → 544.0 tok/s`), C4 **+2.4%**, C8 **+2.4%–+3.2%**; 359K cold decode **+2.9%–+7.7%** (`264.8 → 272.5–285.1 tok/s`); C4 207K cached + 7.5K fresh TTFT **-0.7%–-3.8%**; 471K needle pass (`471,103 tok`, `46.04 s` = `10,232 tok/s`, decode `239.5 tok/s`); Anthropic `/v1/messages` thinking `HTTP 200`. Startup free VRAM **3,227 MiB**. (`SPEC_STEPS=4` was also tested and rejected: −8.4% to −15.1% slower across all concurrencies.) Details: [docs/results.md §13](docs/results.md#13-pennyroyal-317-rebase-qfuse-d2-fused-draft-sampler-sparse-gqa-6-in-1-gdn--168-eos-guard-production-since-2026-12-01).
- **2026-11-30: `optional-decode-prefill-bv` (3.1.5, patch `0006`).** Four env-gated, lossless optimizations promoted to production on top of the 2026-11-29 stack:
  - **`QWEN_A_MQA_DEC_GRP=1` (A0, SGLang `#46631` adapted for SM120 `page_size=64`):** zero-copy 4-row grouped QSA decode MQA shares compressed-K HBM reads across the 4 NEXTN verify rows of each request and removes 50% head zero-padding + `-inf` fill before `mc_topk`/`fast_topk`. Bit-exact (`torch.equal == True`); **1.98×–3.21×** CUDA-graph speedup across 8K–512K (saves **1.21 ms/step** at 256K C16 and **2.40 ms/step** at 512K C16).
  - **`QWEN_B_BLOCK_VERIFY=1` + `--speculative-use-rejection-sampling` (B2, exact Block Verification, Sun et al. ICLR 2025 Alg. 2):** unlocks rejection sampling for **FR-Spec 96K hot vocabularies** via a 1 MB `full_to_hot[248320]` inverse map and a 2-kernel Split-V (`NUM_SPLITS=16`) CUDA-graph-safe Triton kernel (`25–37 µs`, float64 total variation **L1 = 1.32e-16** full / **1.69e-16** hot-96K), plus branchless `top_k == 1` greedy-aware drafting so `T=0` greedy and mixed batches stay exact with zero regression.
  - **`QWEN_A_FAST_CHAT=1` (A1, SGLang `#53103`):** skips redundant `tokenizer.decode` → re-encode on text-only Chat/Responses requests for multimodal models (**-49 to -223 ms** CPU TTFT at 64K–256K).
  - **`QWEN_A_GDN_PREFILL=1` (A4, SGLang `#53103`):** `layernorm_gated` `save_stats=False` (1.55× at `M=2048`, bit-exact) + 4-in-1 `fused_gdn_prefill_prep(..., exp_g=True)` (1.32×) + FlashInfer GDN prefill GCD checkpoint coarsening.
  - **Served A/B on one PRO 6000 (350 W, vs 2026-11-29 production):** `T=0.7 top_p=0.95` C1 **+7.1%–+11.6%** / C8 **+17.8%** (`662.2 → 780.3 tok/s`); `T=1.0` C1 **+14.3%–+18.9%** (accept len **+23%–+33%**) / C8 **+10.4%**; `T=0` 48.5K/380K decode **+4.0% / +1.5%**, 190K/380K prefill **+1.4% / +1.4%**, C4@193K TTFT **-6.9%**, C8@193K (1.55M full KV pool) **+2.2%**, `T=0` C1 short unchanged (**351–354 tok/s**). Startup free VRAM **4,097 MiB**. Details: [docs/results.md §12](docs/results.md#12-grouped-qsa-decode-mqa-fr-spec-block-verification--prefill-ttft-optional-decode-prefill-bv-pennyroyal-315-production-since-2026-11-30).
- **2026-11-29: `qfuse moe` + 3 env flags + `optional-qsa-mqa-fused` (3.1.5).** Added single-kernel W4A4 MoE (`extras/qfuse/` `QFUSE_KERNELS=moe`, verified on all 49 FP4 MoE layers including the MTP layer; paired KLD against W4A16/BF16 improved from 0.0377 to 0.0361), three zero-cost env flags (`SGLANG_TRITON_PDL=1`, `FLASHINFER_GDN_WY_STRIDED_QKV=1`, `SGLANG_QSA_META_PAGE_PARALLEL=1`), and `optional-qsa-mqa-fused` (fuses `/ Scale` into prefill MQA and skips zero-fill/mask before `fast_topk`, bit-exact logits). **On one PRO 6000 (vs 2026-11-24 production): single-stream step time 9.95 → 9.22 ms (+8.0%), C1 benchmark geomean 1.117 (+7.8–15.5%), C2 1.076, overall 32-case geomean 1.036 (min 0.988), 490K three-needle TTFT 52.1 → 51.03 s, full suite passed.** In production since 2026-11-29. Details: [docs/results.md §11](docs/results.md#11-single-stream-decode--prefill-fusion-qfuse-moe--env-flags--optional-qsa-mqa-fused-pennyroyal-315-production-since-2026-11-29).
- **2026-11-24: `optional-wide-verify` (3.1.5).** Keeps Penny's ≤16-row fast paths (dense FP8 W8A16, HC MIX2, FP8 lm_head) working up to 64 rows, so NEXTN verify at 5–16 streams stops falling onto slow fallbacks, and runs QSA decode top-k on many CTAs per row. **On one PRO 6000: +31–50% decode at 6–16 streams, 1–4 streams unchanged, +4.5% per stream at 230K context; 32-case geomean 1.186.** In production since 2026-11-24. Details: [docs/results.md §10](docs/results.md#10-wide-verify-fast-paths-pennyroyal-315-production-since-2026-11-24).
- **Pennyroyal 3.1.5** (`ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:6a10be9d…`): in production since 2026-11-05, full suite passed. Clean three-way merge from 3.1.1, hunks unchanged; decode, prefill, quality, long-context and headroom match 3.1.1 (decode geomean 1.005). The reason to move is correctness: 3.1.3 sizes the QSA pending index-key ring at 2 groups for fixed-W4 NEXTN (SGLang #46125), which is the configuration below. **If you run these sets with fixed 3-step / 4-token NEXTN on 3.1.1 or 3.0.1, upgrade** (see Limitations).
- **Pennyroyal 3.1.1** (`…@sha256:f2a6a8ca…`): ran in production 2026-10-22 → 11-05, full suite passed; decode, prefill, quality, long-context and headroom match 3.0.1 (decode geomean 1.002). We use Penny's native NEXTN MTP, which remains Penny's maintained default in 3.1; DFlash2 is an optional, experimental profile there (see Limitations).
- **Pennyroyal 3.0.1** (`…@sha256:25400f56…`): ran in production 2026-10-12 → 10-22, full suite passed. Relative to our 2.5.3 deployment, it is +5.6% decode (geomean; +13–18% at 1–2 streams) and +12–13% cold prefill.
- **Pennyroyal 2.5.3** (`…@sha256:81d4d3d1…`): validated and ran in production 09-28 → 10-12. Earlier, the same code ran on 2.5.2.
- All of these releases are on the SGLang 0.5.19 integration base.
- Hardware: **1× RTX PRO 6000 Blackwell 96 GB (SM120)**, 350 W cap. Other SM100/SM120 GPUs should work but are untested.
- Checkpoint used: `jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4` (NVFP4 weights). Any Qwen3.8 Flash-Next checkpoint that Pennyroyal serves through its QSA backend should work; others are untested.
- Not upstream. Upstream SGLang has no QSA NVFP4 KV path yet (as of 2026-10-12). vLLM has an open PR for Qwen4Exp (#54846). See [Related work](#related-work) for community implementations.

## What's in here

| Patch set | Required? | Files | What it does |
|---|---|---|---|
| `nvfp4-kv` | **required** | `qsa/nvfp4_kv.py` (new), `qwen_sparse_attn_backend.py`, `fp4_kv_cache_quant_method.py`, `kv_cache_configurator.py`, `flashinfer_backend.py`, `server_args.py` | Stores the QSA layers' KV as NVFP4 (packed E2M1 + one E4M3 scale per 16 values). QSA's own top-k and prefix gathers dequantize to FP8 on the fly, so the attention kernels are unchanged and no full-pool dequant workspace is allocated. |
| `optional-mamba-pingpong-fix` | optional, recommended with `--prefill-decode-interval` | `managers/scheduler.py`, `mem_cache/unified_radix_cache.py` | Fixes a scheduler crash (`Not enough space for mamba ping pong` / `Can not alloc mamba cache`) under mixed long/short agent load. (A) releases the COW-source lock on the early-return path of `cache_unfinished_req`. This part only takes effect with `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=true`. (B) adds a Mamba-slot admission check before batching. Upstream: sgl-project/sglang#34676, #39787. |
| `optional-qsa-indexer-splitk` | optional (3.0.1 and later), **independent of NVFP4 KV** | `layers/attention/qsa/mqa.py` | Fixes CTA starvation in the QSA indexer's prefill MQA scoring. At long context the 128 MiB logits budget leaves ~8 CTAs per launch on 188 SMs. Key tiles are now split across CTAs, with the split chosen from the shapes (≈512 CTAs, ≥4 tiles each, no device sync). Logits are bit-identical (each one is still computed by exactly one CTA). Single-launch speedup is 1.6× at 8K and 8.5× at 480K. Served: 490K needle TTFT 66.5 → 52.3 s, 480K main-agent TTFT 74.8 → 61.6 s, decode unchanged. `SGLANG_QSA_MQA_SPLITK=1` disables it; an integer forces a split. The first use of each split value JIT-compiles a TileLang kernel (a one-off ~2 s stall). Keep `TILELANG_CACHE_DIR` on a persistent mount, or prewarm with `tests/test_qsa_mqa_splitk.py`. Idea credit: redashes1984 (fixed split=64). |
| `optional-wide-verify` | optional, **3.1.5 and 3.1.7**, independent of NVFP4 KV | `models/qwen4_exp.py`, `kernels/ops/gemm/sm120_online_fp8.py`, `layers/hc_mix2_triton.py`, `layers/attention/qsa/qsa_indexer.py`, plus new `kernels/ops/gemm/hillclimb_wide_gemm.py`, `layers/hillclimb_hc_wide.py`, `kernels/ops/elementwise/mc_topk.{py,cuh}` | Fixes the 16-row cliff described above. Each path has its own env flag (`QWEN_J_WIDE_FP8LIN`, `QWEN_EP_HC_WIDE`, `QWEN_I_WIDE_LMHEAD`, `QWEN_C_MC_TOPK`; all off = stock code path) and logs one line when first used. `mc_topk.cuh` is JIT-compiled at first start. Tests: `tests/test_wide_verify.py` (no model, ~1 min). |
| `optional-qsa-mqa-fused` | optional, **3.1.5 only** (integrated into `optional-decode-prefill-bv` on **3.1.7**), independent of NVFP4 KV | `layers/attention/qsa/mqa.py`, `layers/attention/qsa/qsa_indexer.py` | Fuses `/ Scale` into the prefill MQA TileLang kernel and skips `torch.zeros` + mask kernel launch in `select_prefill_tokens` right before `fast_topk(512)` (which only reads `[row_starts, row_ends)`). Controlled by `QWEN_P_MQA_FUSED=1`; bit-exact inside valid ranges (`max_logit_diff = 0.0`). Tests: `tests/test_qsa_mqa_fused.py`. |
| `optional-decode-prefill-bv` | optional, **3.1.5 and 3.1.7**, independent of NVFP4 KV | `qsa/{mqa.py,qsa_indexer.py}`, `entrypoints/openai/{serving_chat.py,serving_responses.py}`, `fla/layernorm_gated.py`, `attention/triton_gdn_fused_proj.py`, `linear/{gdn_backend.py,kernels/gdn_flashinfer.py}`, `speculative/{block_verify.py,spec_utils.py,eagle_draft_cuda_graph_runner.py,eagle_worker_v2.py,eagle_utils.py}` | Four env-gated optimizations (`QWEN_A_MQA_DEC_GRP`, `QWEN_A_FAST_CHAT`, `QWEN_A_GDN_PREFILL`, `QWEN_B_BLOCK_VERIFY`, plus `QWEN_P_MQA_FUSED` on 3.1.7 relative MQA): 4-row grouped zero-copy QSA decode MQA, skip redundant multimodal text-only decode→re-encode, GDN prefill `save_stats=False` / 4-in-1 prep / GCD checkpoints, and FR-Spec-96K-compatible Split-V exact Block Verification (`T=0.7` C8 +17.8%, `T=1.0` C1 +14–19%). Tests: `tests/test_block_verify.py`, `tests/test_qsa_mqa_grouped_decode.py`. |
| `optional-fused-draft-prefill-eos` | optional, **3.1.7 only** (patch `0005`, builds on `nvfp4-kv` + `optional-decode-prefill-bv`) | `speculative/{fused_draft_sample.py,spec_utils.py}`, `qsa/{sparse_attn.py,nvfp4_kv.py}`, `qwen_sparse_attn_backend.py`, `attention/triton_gdn_fused_proj.py`, `linear/{gdn_backend.py,kernels/gdn_flashinfer.py}`, `managers/schedule_batch.py`, `function_call/qwen3_coder_detector.py` | Four env-gated 2026-12-01 improvements (`QWEN_D3_FUSED_DRAFT_SAMPLE=1`, `QWEN_P1_SPARSE_GQA_OPT=1`, `QWEN_P2_GDN_6IN1=1`, `QWEN_S_REASONING_EOS_GUARD=1`) plus 2026-12-02 Track R1 (`#50622`, `#53163`, Penny `#176`). Tests: `tests/test_v317_bundle.py`, `tests/test_r1_fixes.py`. |
| `optional-prefill-longctx-bundle` | optional, **3.1.7 only** (patch `0006`, applies on top of `0001`–`0005`) | `layers/{hc_mix_prefill_sm120.py,hyperconnection.py}`, `mamba/{qwen4_short_conv.py,causal_conv1d_triton.py}`, `models/qwen4_exp.py`, `attention/hybrid_linear_attn_backend.py`, `linear/{gdn_backend.py,kernels/gdn_flashinfer.py}`, `model_executor/{forward_batch_info.py,model_runner.py}`, `managers/{schedule_batch.py,schedule_policy.py,scheduler.py}`, `gemm/hillclimb_wide_gemm.py` | Five env-gated 2026-12-03 prefill & long-context improvements (`QWEN_PREFILL_HC_FP8=1`, `QWEN_GDN_PREWARM=1`, `QWEN_PREFILL_PLE_PACKED=1`, `SGLANG_CHUNKED_PREFILL_RESERVE_TOKENS=1536`, `QWEN_P3_CONV1D=1`) plus SM120 L2-cold PDL `hillclimb_wide_gemm.py`: **386K prefill +11.9%** (`12,172 tok/s`), **mid-126K subagent TTFT `0.180 s`** (>45×), zero 3.5 s first-concurrent stall, and zero mixed-prefill PLE OOM. Tests: `tests/test_prefill_longctx_bundle.py`. |
| `extras/qfuse` | optional, **3.1.5 and 3.1.7**, out-of-tree CUDA extension | `extras/qfuse/` (`QFUSE=on QFUSE_KERNELS=moe QFUSE_MOE_MAX_T=12`) | Post-import loader wrapping `FlashInfer` CUTLASS W4A4 MoE for 1–`QFUSE_MOE_MAX_T` rows (`qf_moe.cu`, from SSHdotCodes, Apache-2.0, extended to `MAXT ∈ {8, 16}` in D2) with source SHA-256 contracts (`tools/check.py`) and startup verification against stock. Production runs `QFUSE_MOE_MAX_T=12` (covers C1–C3 while leaving 512-expert C4 on CUTLASS). |
| `optional-recoverssm-budget` | **2.5.3 only**, needed there for `--gdn-mtp-cache-mode none` | `mem_cache/kv_cache_configurator.py` | Correct memory budgeting for conv windows in RecoverSSM none mode. This file also contains the `nvfp4-kv` change and replaces that set's copy. Pennyroyal 3.0 ships an upstream fix (Penny #51), so 3.0.1 has no such set. |

Each set comes in two forms:
- `overlay/pennyroyal-<ver>/<set>/python/...`: complete replacement files, for bind mounts or `COPY`.
- `patches/pennyroyal-<ver>/000N-*.patch`: unified diffs against that release's source root. Apply with `git apply` or `patch -p1` in numeric order; 0001 and 0002 also apply on their own.

Available versions: `pennyroyal-3.1.7` (0001 NVFP4 KV, 0002 ping-pong fix, 0003 wide-verify, 0004 decode-prefill-bv + relative MQA fused `/Scale`, 0005 fused-draft-prefill-eos + Track R1, 0006 prefill-longctx-bundle; 3.1.7 ships upstream relative MQA split-K), `pennyroyal-3.1.5` (0001–0006), `pennyroyal-3.1.1` and `pennyroyal-3.0.1` (0001–0003), and `pennyroyal-2.5.3` (0001, 0002, 0003 RecoverSSM budget).

## Quick start

**A. Build a derived image** (edit the optional `COPY` lines first):

```bash
git clone https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv
cd qwen38-flashnext-nvfp4-kv
docker build -t qwen38-nvfp4-kv:3.1.7 .      # see the Dockerfile header for 3.1.5 / 3.1.1 / 3.0.1 / 2.5.3
MODEL_DIR=/path/to/checkpoint ./examples/run-tested-config.sh
```

**B. No build: bind-mount the overlay** into the stock Pennyroyal image of the same version (run it as `--user 0:0` or adjust ownership; 3.0+ images default to user `penny`):

```bash
./examples/overlay-mounts.sh --with-pingpong-fix --with-wide-verify --with-decode-prefill-bv --with-fused-draft-prefill-eos --with-prefill-longctx-bundle  # 3.1.7 (default)
./examples/overlay-mounts.sh --penny 3.1.5 --with-pingpong-fix --with-splitk --with-wide-verify --with-mqa-fused --with-decode-prefill-bv
./examples/overlay-mounts.sh --penny 3.1.1 --with-pingpong-fix --with-splitk
./examples/overlay-mounts.sh --penny 3.0.1 --with-pingpong-fix --with-splitk
./examples/overlay-mounts.sh --penny 2.5.3 --with-pingpong-fix --with-recoverssm-budget
# paste the printed -v/-e lines into your docker run
```

Then add these flags to your launch:

```
--kv-cache-dtype nvfp4
--speculative-draft-kv-cache-dtype fp8_e4m3   # MTP draft layer stays FP8
--max-total-tokens <N>                        # required, see below
```

Keep `SGLANG_QSA_NVFP4_KV=1` in the environment. Without it, the stock code rejects `nvfp4` for QSA models. To switch back to FP8, set `--kv-cache-dtype fp8_e4m3`; nothing else changes.

**`--max-total-tokens` is required.** The stock capacity planner still budgets a full-pool FP8 dequant workspace (and sizes the draft pool from the target dtype), and this path allocates neither. With our 71 GiB-weight checkpoint on 96 GB, `1500000` leaves ~2 GiB free under stress. Start lower on other checkpoints and raise it while watching `nvidia-smi`.

## Verify

Run the unit tests on the GPU; they take about a minute:

```bash
docker run --rm --gpus device=0 --entrypoint /opt/pennyroyal/.venv/bin/python \
  -e PYTHONPATH=/opt/pennyroyal/python -v "$PWD/tests:/tests" \
  qwen38-nvfp4-kv:3.0.1 /tests/test_nvfp4_kv.py /tmp/nvfp4-unit.json
```

What the tests check:
- **T1** Layout probe. FlashInfer quantize, then FlashInfer dequantize, must match our independent PyTorch reference bit for bit. Relative error is 0.095 with the correct layout and 1.41 with swapped nibbles.
- **T3** Decode top-k gather: bit-exact, including `-1` / out-of-range slots and `topk=2051`.
- **T4** Prefix gather: bit-exact.
- **T5** Timings.
- `tests/test_qsa_mqa_splitk.py` (split-K set): bit-exact split vs no split at 8K–480K depth and on a packed batch, a check against the torch reference, and timing per depth. Running it with `/cache` mounted and `TILELANG_CACHE_DIR=/cache/tilelang` also pre-compiles the kernels.
- `tests/test_qsa_mqa_fused.py` (`optional-qsa-mqa-fused`): bit-exactness of valid logits (`max_logit_diff = 0.0`) and top-512 index sets across causal/packed/empty ranges, split-K compatibility, and timing.
- `tests/test_block_verify.py` (`optional-decode-prefill-bv`): exact float64 enumeration proof (`L1 = 1.32e-16` full / `1.69e-16` FR-Spec hot-96K), negative control, GPU Triton parity (8/8), and Split-V CUDA latency (`25–37 µs`).
- `tests/test_qsa_mqa_grouped_decode.py` (`optional-decode-prefill-bv`): bit-exactness (`torch.equal`) of zero-copy 4-row grouped QSA decode MQA vs stock TileLang decode MQA and CUDA-graph timing across 8K–512K × C1–C16.
- `tests/test_v317_bundle.py` (`pennyroyal-3.1.7` + `optional-fused-draft-prefill-eos`): 7-part verification suite covering `#168` EOS guard (7/7), 3.1.7 relative MQA fused `/Scale` + A0 grouped decode (bit-exact), `qfuse` D2 `MAXT=16` vs CUTLASS + 3.1.7 contract check, D3 fused draft sampler, P1 coalesced `sparse_gqa` + fused K+V NVFP4 gather (bit-exact), P2 6-in-1 GDN prefill prep (bit-exact), and clean import of all 20 patched modules.
- `tests/test_r1_fixes.py` (`pennyroyal-3.1.7` Track R1): 4-part suite verifying `#50622` zero-sync extend & `capture_mtp_sparse_indices` under `torch.cuda.set_sync_debug_mode("error")`, `#53163` CUDA-graph FA2 scratch survival after larger eager batches, and Penny `#176` / SGLang `#50449` `qwen3_coder` strict JSON handling across one-shot and streaming modes.
- `tests/test_prefill_longctx_bundle.py` (`pennyroyal-3.1.7` `optional-prefill-longctx-bundle` `0006`): syntax + lexical-scope undefined-name audit across all 14 overlay files, `0006` patch completeness check, and optional GPU bit-exactness check for `#43032` packed varlen PLE short conv.

Server log at startup should include `KV4: QSA NVFP4 KV enabled via SGLANG_QSA_NVFP4_KV=1`, and `/get_server_info` should report `"kv_cache_dtype": "nvfp4"`.

## Decode profile

[docs/decode-profile.md](docs/decode-profile.md) shows where a decode step goes on this card (2026-11-14). About two thirds of a single-stream round is weight reads that already run near the card's memory bandwidth, the GPU is busy 97% of the time, and the scheduler issues a round in 1.16 ms. On its own, `qfuse` `moe` (−4.1% at 1 stream) fell short of our whole-benchmark adoption bar; after removing the concurrency cliff ([§10](docs/results.md)) and completing a full 24-doc KLD measurement (`0.0377 -> 0.0361`), `extras/qfuse/` (`moe`) was promoted on 2026-11-29 together with three env flags (`SGLANG_TRITON_PDL`, `FLASHINFER_GDN_WY_STRIDED_QKV`, `SGLANG_QSA_META_PAGE_PARALLEL`) and `optional-qsa-mqa-fused` (+11.7% C1 benchmark; see [docs/results.md §11](docs/results.md)).

## Limitations

- `extras/qfuse/` (`moe`) is compiled and verified against Pennyroyal 3.1.5 + the OrcaRouter NVFP4 checkpoint (`tools/check.py` enforces source SHA-256 contracts and startup layer self-checks against CUTLASS). It slightly shifts FP4/W4A4 rounding (`rel_l2 = 0.0045`); 24-doc KLD and paired NLL showed no regression ([results.md §11](docs/results.md)).
- `optional-qsa-mqa-fused` skips zeroing/masking outside `[row_starts, row_ends)` only when `q.is_cuda` and `self.block_topk == 512`, assuming `fast_topk` is called immediately afterward and only reads `[row_starts, row_ends)`.

- `optional-wide-verify` changes numerics at 17–64 rows (toward the ≤16-row path, see results §10) and was tuned and served only on this card, checkpoint and config (NEXTN 3 steps / 4 tokens, graph batch sizes 1,2,3,4,5,6,8,12,16). Its multi-CTA top-k shares one workspace per device, so it assumes QSA decode calls are not issued concurrently on two streams (true for this decode path).
- Served and benchmarked with **all sets for that version together**. The sets touch independent code paths, but `nvfp4-kv` alone has not been run as a server yet.
- Pinned per release. The overlay files replace whole source files, so only mount them into the matching Pennyroyal version. Rebased sets are added per release as `overlay/pennyroyal-<ver>/`.
- Capacity planning is not fixed (see `--max-total-tokens` above).
- NVFP4 is storage-only. Attention still runs on an FP8 scratch buffer (`SGLANG_QSA_NVFP4_SCRATCH=bf16` switches it to BF16; we measured no quality difference).
- Checkpoint KV scales are not loaded (global scale = 1.0, same as the stock FP8 path).
- Tested with `--mamba-radix-cache-strategy extra_buffer_lazy`, MTP 3 steps, page size 64. On 3.0.1 we also served 3.0's adaptive MTP (4/8-token width at C1) with this patch set: it passed the full suite, but on our workload it was 3% slower at C1 than fixed MTP and used 0.86 GiB more VRAM, so production stays on fixed MTP. Other combinations are untested.
- **Fixed-W4 NEXTN needs Pennyroyal 3.1.3 or later.** Before 3.1.3, a 2–4-token speculative verify window got a single-group QSA pending ring, so the window's later rows could overwrite retained prefix keys before the group they complete was compressed ([sgl-project/sglang#46125](https://github.com/sgl-project/sglang/pull/46125), [jpezzulli/sglang-rtxpro6000#123](https://github.com/jpezzulli/sglang-rtxpro6000/issues/123)). The 3.0.1 and 3.1.1 sets here ran with that layout. The effect only shows past ~2K tokens of context, and my tests could not resolve it in logprobs: long-prompt prefill is not deterministic enough (cold-vs-cold ≈ 0.05–0.07 nat; Penny #84). Penny's default `tiered` policy starts at width 8 and was not affected.
- **DFlash2 (an optional, experimental Penny 3.1 profile) is not validated with this patch set.** On 3.1.1 we served Penny's DFlash2 speculative settings on top of these sets (NVFP4 KV, `extra_buffer_lazy`, 16 streams, 1.5M pool). C1 decode was 12% slower than NEXTN, 480K cold TTFT went from 61 s to 173 s, the concurrency test failed, and resuming from decode-time Mamba checkpoints produced wrong logprobs (#17 probe 3.99 vs 0.06). That last bug was in Penny's DFlash checkpoint tracking; I reported it as [jpezzulli/sglang-rtxpro6000#115](https://github.com/jpezzulli/sglang-rtxpro6000/issues/115) and it is fixed in Penny 3.1.2. The speed and 16-stream admission results still stand. Penny's own DFlash2 profile uses FP8 KV and `extra_buffer`, which we have not tested with these sets. Use NEXTN with these patches.

## Related work

We wrote this independently. Afterwards we found the same core idea (dequantize NVFP4 inside QSA's gather, with no full-pool workspace) already public in SGLang-based stacks:
- [Olyno/Qwen3.8-Flash-Next-Dual-DGX-Sparks](https://github.com/Olyno/Qwen3.8-Flash-Next-Dual-DGX-Sparks) ("dspark", MiaAI Lab): the original SGLang patch, on 2× DGX Spark (SM121).
- [redashes1984/sglang-flashnext-nvfp4kv-sm120](https://github.com/redashes1984/sglang-flashnext-nvfp4kv-sm120): a port of the dspark patch to the RTX PRO 6000, plus an expert cold pool and a 1M-context deployment.

Differences here:
- We dequantize into an **FP8** scratch, so the stock FP8 XQA decode kernel is reused and the gather is faster than the plain FP8 copy. Those projects dequantize to BF16.
- We ship bit-exact kernel tests against FlashInfer and a paired 24-window NLL measurement.
- We provide overlays rebased onto each Pennyroyal release.
- redashes1984 also published the indexer split-K diagnosis and a fixed split=64 patch. Our split-K set is an independent implementation on Pennyroyal 3.0.1 that picks the split adaptively per launch, with bit-exactness tests.

## License

Apache-2.0, same as SGLang and Pennyroyal. The overlay files are modified copies of SGLang/Pennyroyal sources and keep their original notices. See [NOTICE](NOTICE).

---

## 中文说明

这个仓库给 **Qwen3.8 Flash-Next 的 QSA 稀疏注意力**加上 **NVFP4 KV cache**，基于 SGLang 的 Pennyroyal 版本（SM120 发行版）。

- KV 显存减少约 41%，解码只慢约 1～2%。
- 在单张 RTX PRO 6000（96 GB）上，可以同时做到：150 万 token 的 KV 池、512K 上下文、长 prefill 期间其他流不卡顿。
- 精度：用 24 个窗口做配对的尾部 NLL 比较，8K～128K 都没有测出差异。

**做法**：QSA 每个 query 只看 top-k 的 2051 个 token，读 KV 之前本来就有一步 gather。我们只改这一步：gather 的同时把 NVFP4 反量化成 FP8，注意力 kernel 完全不动，也不分配整池大小的反量化 workspace。详见 [docs/design.md](docs/design.md)。

**内容**：
- 必需：`nvfp4-kv`。
- 可选：`optional-mamba-pingpong-fix`，修复长短 agent 混跑时调度器因 Mamba 状态槽耗尽而崩溃的问题。开 `--prefill-decode-interval` 时建议装。
- 可选（仅 2.5.3）：`optional-recoverssm-budget`，修正 `--gdn-mtp-cache-mode none` 下的显存预算。Pennyroyal 3.0 已自带上游修复，不再需要。

每组都提供两种形式：完整文件（overlay，挂载或 COPY 即可）和 diff 补丁（patches，可以 `git apply`）。

**用法**：
1. 用 Dockerfile 构建派生镜像，或者用 `examples/overlay-mounts.sh` 生成只读挂载参数。
2. 启动时加上：
   - `--kv-cache-dtype nvfp4`
   - `--speculative-draft-kv-cache-dtype fp8_e4m3`
   - `--max-total-tokens <N>`
   - 环境变量 `SGLANG_QSA_NVFP4_KV=1`
3. 想换回 FP8，只需把参数改成 `--kv-cache-dtype fp8_e4m3`。

**注意**：
- 完整的服务测试是在三组补丁一起装的情况下做的；只装 `nvfp4-kv` 的组合还没有单独起服务测过。
- `--max-total-tokens` 必须手动指定，因为容量规划还没有修正。
- 已在 Pennyroyal **3.1.5**（11-05 起用于生产，由 3.1.1 版三方合并、无冲突，速度、精度和 3.1.1 持平）、3.1.1、3.0.1 和 2.5.3 上验证过（更早也在 2.5.2 上跑过生产），硬件是 RTX PRO 6000。3.0.1 相对 2.5.3：解码快约 5.6%，冷 prefill 快 12～13%。
- 3.0 的自适应 MTP 和本补丁可以一起用，但在我们的负载下单路慢 3%，所以生产仍用固定 3 步。
- 社区里已有思路相同的实现（dspark、redashes1984），见上方 Related work。
- 可选（3.0.1 及以后）：`optional-qsa-indexer-splitk`，修复 QSA indexer 在长上下文 prefill 时 CTA 太少的问题，结果逐位一致，480K 冷启动首字时间缩短 18%。它和 NVFP4 无关，FP8 KV 也能用。思路来自 redashes1984，我们改成了按形状自动选择拆分数。
- Penny 3.1 的默认方案仍是原生 NEXTN MTP，DFlash2 是可选的实验性 profile。我们在 3.1.1 上把 DFlash2 和这套补丁一起测过：单路慢 12%、480K 冷启动从 61 秒变成 173 秒、16 路并发时长请求会排队。另外，从 Mamba 解码检查点续算的结果是错的，这是 Penny DFlash 自身的 bug，我报给了作者（#115），已在 3.1.2 修复。配合本补丁请继续用 NEXTN MTP。
- 如果用固定 4 个 draft token 的 NEXTN（我们的配置），请用 Pennyroyal **3.1.3 及以后**：之前的版本里 QSA pending ring 只有 1 组，验证窗口后面的行会覆盖还没压缩的前缀 key（SGLang #46125，Penny #123）。上下文超过约 2K token 才有影响；Penny 默认的 tiered 策略从宽度 8 起步，不受影响。
- overlay 是整文件替换，不要挂到其他版本上。

- **可选（仅 3.1.5）：`optional-wide-verify`**（2026-11-24 起用于生产）。Penny 的三条快速路径（dense FP8 W8A16、HC MIX2、FP8 输出层）只支持 ≤16 行，而 NEXTN verify 是“4 × 并发”行，所以从 5 路起每步都会掉进慢路径。这组补丁把它们扩到 64 行，并把 QSA 解码 top-k 改成每行多 CTA。单卡 PRO 6000 上：6～16 路解码 +31～50%，1～4 路不变，23 万上下文单路每路 +4.5%；32 项几何均值 1.186。每项各有一个环境变量开关，见 [docs/results.md §10](docs/results.md)。
- **可选（仅 3.1.5）：`optional-qsa-mqa-fused` + `extras/qfuse` (`moe`) + 3 环境变量**（2026-11-29 起用于生产）。`extras/qfuse` 在 11-14 初测时单路 −4.1%、整体 1.007 未达全盘门槛；11-25 完成独立 KLD 对照（0.0377 → 0.0361，逐文档差不显著）并在 49 层 FP4 MoE 上验证通过。2026-11-29 连同 `SGLANG_TRITON_PDL=1`、`FLASHINFER_GDN_WY_STRIDED_QKV=1`、`SGLANG_QSA_META_PAGE_PARALLEL=1` 与无损的 `optional-qsa-mqa-fused`（`QWEN_P_MQA_FUSED=1`，跳过 `fast_topk` 前的冗余全零与 mask 内核，有效区间 `max_logit_diff = 0.0`）合并上线：单路每步耗时 9.95 → **9.22 ms**（+8.0%），C1 benchmark 几何均值 **+11.7%**、C2 **+7.6%**、32 项均值 **1.036**（最低 0.988），490K 首字 52.1 → **51.03 s**。见 [docs/results.md §11](docs/results.md)。
- **可选（仅 3.1.5）：`optional-decode-prefill-bv`（补丁 `0006`，2026-11-30 起用于生产）**。在 11-29 组合上叠加 4 项环境变量门控、数学无损优化：① `QWEN_A_MQA_DEC_GRP=1`（零拷贝 4-row 分组 QSA decode MQA，逐 bit 一致，64K–512K CUDA Graph 提速 1.98×–3.21×，512K C16 每步省 2.40 ms）；② `QWEN_B_BLOCK_VERIFY=1` + `--speculative-use-rejection-sampling`（基于 1 MB 逆映射表与 2-kernel Split-V Triton 的 FR-Spec 96K 精确 Block Verification，float64 总变差 `L1 = 1.32e-16`、GPU 耗时 25–37 µs，含 `T=0` 全 greedy 1-hot 快路径与混合 batch 兼容）；③ `QWEN_A_FAST_CHAT=1`（纯文本多模态 Chat/Responses 免冗余 decode→re-encode，64K–256K 省 49–223 ms CPU TTFT）；④ `QWEN_A_GDN_PREFILL=1`（`layernorm_gated` `save_stats=False` + 4-in-1 `fused_gdn_prefill_prep` + FlashInfer GCD checkpoint 粗化）。单卡 PRO 6000（350 W）同口径实测：`T=0.7 p=0.95` C1 **+7.1%～+11.6%** / C8 **+17.8%**，`T=1.0` C1 **+14.3%～+18.9%**（接受长度 +23%～+33%）/ C8 **+10.4%**，长上下文 prefill/decode **+1.4%～+4.0%**，`T=0` C1 短上下文零回归（351–354 tok/s），启动空闲显存 **4,097 MiB**。见 [docs/results.md §12](docs/results.md)。
- **可选（仅 3.1.7）：`optional-fused-draft-prefill-eos`（补丁 `0005`）+ Pennyroyal 3.1.7 升级 + `qfuse` D2（`QFUSE_MOE_MAX_T=12`，2026-12-01 起用于生产）**。全套补丁平滑变基至 Pennyroyal **3.1.7**（内置原生 Anthropic `/v1/messages` `thinking` 与 `display:"updates"`、上游 relative MQA split-K；`qfuse` 源码契约零漂移），并新增 5 项可控优化：① `QFUSE_MOE_MAX_T=12`（`qf_moe.cu` 扩展 `MAXT ∈ {8,16}`，实测 512 专家模型下 `12` 为最优拐点：C3 `M=12` 提速 **+5.5%～+10.3%** 且 C4 `M=16` 零回归，`16` 在 C4 会因 ~137 唯一专家退步 −9.8%～−14.4%）；② `QWEN_D3_FUSED_DRAFT_SAMPLE=1`（96K FR-Spec 2-kernel Split-V 融合 draft 采样器，提速 **4.71×–5.14×**，`67.6–79.9 → 14.3–16.4 µs`，greedy 逐 bit 一致）；③ `QWEN_P1_SPARSE_GQA_OPT=1`（合并访存 K + SM120 调优 `sparse_gqa` + batch 级元数据缓存省 23–24 次 host sync + 向量化融合 K+V `nvfp4_gather_dequant_kv`，逐 bit 一致、单 kernel 提速 1.19×–1.22×）；④ `QWEN_P2_GDN_6IN1=1`（6-in-1 GDN prefill prep 寄存器内融合 `l2norm(q/k)`，逐 bit 一致、`M=2048` 提速 **2.54×**）；⑤ `QWEN_S_REASONING_EOS_GUARD=1`（Pennyroyal `#168` 思考中途误吐 EOS 防护，7/7 单测通过）。单卡 PRO 6000（350 W）相对 11-30 生产同口径实测：`T=0` C1 **+2.5%**（281.1 → 288.0 tok/s）、C3 最高 **+6.1%**、C8 **+6.1%～+8.6%**（949.4 → 1,007–1,031 tok/s）；`T=0.7 p=0.95` C3 **+10.3%**（493.3 → 544.0 tok/s）、C4 **+2.4%**、C8 **+2.4%～+3.2%**；359K 长文解码 **+2.9%～+7.7%**，471K 大海捞针通过（46.04 s = 10,232 tok/s，解码 239.5 tok/s），Anthropic `/v1/messages` `HTTP 200`；另实测 `SPEC_STEPS=4` 全并发比 3 步慢 −8.4%～−15.1%，已否决。详见 [docs/results.md §13](docs/results.md#13-pennyroyal-317-rebase-qfuse-d2-fused-draft-sampler-sparse-gqa-6-in-1-gdn--168-eos-guard-production-since-2026-12-01)。
- **2026-12-02 升级：`extras/qfuse` 混合 SM120 原生 FP4 Tensor-Core MoE（`qf_moe_tc`）+ Track R1 确定性加固（已并入 3.1.7 补丁 `0005`）**。基于 NVIDIA SGLang `#53370` 的硬件块缩放指令 `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` 适配重写 `qf_moe_tc.cu`（`E=512, H=2560, I=640, top_k=10`，100 KB 行优先激活 scale + 单 CTA `O(1)` `tile_desc` + `kMaxRows=8` + `8 warps/kTileM=128` + `L2::256B` + 6-kernel PDL 串联），实现混合路由：`T=1..8`（C1–C2）走 `qf_moe<8>`，**`T=9..64`（C3–C16）走 `qf_moe_tc`**——相对 FlashInfer CUTLASS **100.0% 逐 bit 一致**（`rel_l2 = 0.000000`, `torch.equal == True`），192 MB L2-Flush 冷 HBM 实测比 CUTLASS 快 **1.15×–1.20×**（49 层每步净省 2.41–4.42 ms）；同步合入 SGLang `#50622`（消除 QSA extend / `capture_mtp_sparse_indices` 隐性流同步）、`#53163`（CUDA Graph FA2 scratch 保活）及 Pennyroyal `#176` / SGLang `#50449`（`qwen3_coder` 花括号数组与 `NaN`/`Infinity` 防断流）。单卡 PRO 6000（350 W）相对 12-01 生产同口径实测：`T=0` C3 **+6.1%**（单路 +8.8%）、C4 **+4.5%**（单路 +7.2%）、C6 **+2.5%**、C8 **+2.8%**、C12 wall **−5.0%**、C16 **1,661.8 tok/s（+5.0%, wall −6.7%）**；`T=0.7` C3 **+9.5%**；111K 冷文解码 **+11.7%**（348.3 tok/s）；386K 捞针命中（328.3 tok/s 解码）；启动空闲显存再涨 **+888 MiB**（3,227 → **4,115 MiB**）。详见 [docs/results.md §14](docs/results.md#14-sm120-native-fp4-tensor-core-moe-qf_moe_tc--track-r1-5062253163176-production-since-2026-12-02)。
- **2026-12-03 升级：`optional-prefill-longctx-bundle`（3.1.7 补丁 `0006`）+ 1.58M KV 池扩容（生产运行中）**。在 12-02 组合上叠加 6 项 Prefill 与长上下文优化：① `QWEN_PREFILL_HC_FP8=1`（Prefill `hc_mix` Fused RMSNorm + SM120 FP8-TC，单 2048 chunk 离线省 5.21 ms，`cos=0.999996`）；② `QWEN_GDN_PREWARM=1`（SGLang `#50306` 消除 GDN prefill 每 chunk host sync + 启动 19.0 s 预热全部 4 种 FlashInfer SM120 变体，彻底消除首次并发 3.5–4.0 s 冻结）；③ `QWEN_PREFILL_PLE_PACKED=1`（SGLang `#43032` packed varlen PLE Layer-2 短卷积，提速 5.67×–15.94× 且 100% 逐 bit 一致，消除混批 >2.2 GiB 峰值 OOM）；④ `SGLANG_CHUNKED_PREFILL_RESERVE_TOKENS=1536`（SGLang `#41273` `prefill-share` 抢占调度，保留 Mamba ping-pong 修复 A）；⑤ `QWEN_P3_CONV1D=1`（SGLang `#54463` 逐 bit 一致 8-token prefetch ring）+ Track D4b（`hillclimb_wide_gemm.py` SM120 PDL 与 L2-cold 调优）；⑥ `--max-total-tokens 1650000` 自动标定 KV 池至 **`1,577,472` tokens（+77,504 / +5.2%）**。单卡 PRO 6000（350 W）相对 12-02 生产实测：**386K 冷 Prefill `12,172 tok/s`（+11.9%，TTFT −3.85 s，捞针命中，dec `372.1 tok/s`）**、**126K 冷 Prefill `13,018 tok/s`**（峰值 `13,455 tok/s`）、**126K 中途注入 2 路短 subagent `TTFT = 0.180 s` / 总耗时 `0.335 s`（>45× 终结队头阻塞，空闲显存 `2,903 MiB` 零 OOM）**、108K 冷文 **+6.6%**（`12,678 tok/s`）、C4 温前缀 90K+4K **TTFT −5.7% / dec +3.8%**、`T=0` C1 `316.4`（+0.5%）/ C3 `647.3`（+6.3%）/ C12 `1,371.9`（+2.4%）、全局 `accept_length = 2.853`、`qfuse` 49/49 自检通过、压测后最低空闲显存 **`2,731 MiB`**、0 报错。详见 [docs/results.md §15](docs/results.md#15-prefill--long-context-bundle-hc_mix-fp8-tc-50306-43032-41273-54463-d4b--158m-kv-pool-production-since-2026-12-03)。
- 解码耗时拆解（2026-11-14）：[docs/decode-profile.md](docs/decode-profile.md)。单路每步约三分之二的时间在读权重，已接近显存带宽，GPU 97% 的时间在忙。在此基础上叠加 `extras/qfuse`、`optional-qsa-mqa-fused` 与上述环境变量组合后已用于生产。

完整测试数据见 [docs/results.md](docs/results.md)。
