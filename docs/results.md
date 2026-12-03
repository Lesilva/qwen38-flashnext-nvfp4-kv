# Results

Setup:
- Hardware: 1× RTX PRO 6000 Blackwell 96 GB (SM120), power cap 350 W, 89 GiB host RAM.
- Checkpoint: `jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4` (71.1 GiB weights, PLE tables offloaded to host RAM).
- Serving: 524,288 context (YaRN ×2), 16 running requests, MTP (NEXTN) 3 steps / 4 draft tokens, page 64, chunked prefill 2048.

Each A/B was run back to back on the same image, with production stopped.

## 1. Kernels (per layer, T5 in `tests/test_nvfp4_kv.py`)

| Gather | FP8 row copy (stock) | NVFP4 dequant gather |
|---|---:|---:|
| Decode: 64 rows × top-k 2051 | 0.166 ms | **0.145 ms** |
| Prefix: 512K tokens | 0.312 ms | **0.266 ms** |

NVFP4 reads fewer bytes, so the dequantizing gather is faster than the plain FP8 copy.

## 2. FP8 vs NVFP4, same 1M-token pool (Pennyroyal 2.5.2)

| Metric | FP8 | NVFP4 |
|---|---:|---:|
| Functional suite (22 chat tests: tools, JSON, code, images, 250K retrieval) | pass | pass |
| Target KV pool size | 12.16 GiB | **7.15 GiB** |
| Free VRAM after CUDA graphs | ~2.3 GiB | **~7.35 GiB** |
| Decode throughput, geomean of 24 cases (4 workloads × C1/2/3/4/8/16) | 1.000 | 0.989 (min 0.957) |
| MTP acceptance length | 2.297 | 2.315 |
| Cold prefill 8K / 32K / 128K / 240K | 11.1 / 11.1 / 10.5 / 9.7 K tok/s | −0.6 / −0.4 / −0.2 / −0.2 % |
| 490K three-needle retrieval | pass | pass |
| Stress (768 agent-style requests, cold injections) | 0 errors | 0 errors |

## 3. Spending the freed memory

We ran NVFP4 with `--prefill-decode-interval 1` and a 1.5M-token pool (1,499,968 after 64-page alignment), and compared it with the previous FP8 production config (1M pool, no interleave).

| Metric | FP8, 1M, interval 0 | NVFP4, 1.5M, interval 1 |
|---|---:|---:|
| KV pool | 1,000,000 tokens | **1,499,968 tokens** (10.73 GiB) |
| Decode throughput, 24-case geomean | 1.000 | 0.983 (min 0.954) |
| Longest stall of other streams during a 128K prefill | 12.2 s | **0.24 s** |
| 480K main-agent cold prefill: longest subagent stall | 67.5 s | **0.51 s** |
| 480K main-agent TTFT | 69.0 s | 79.3 s |
| Warm follow-up TTFT (480K cached) | 1.48 s | 1.48 s |
| Minimum free VRAM during the full suite | 1193 MiB | **2045 MiB** |

The +10 s main-agent TTFT is the cost of interleaving: other streams keep decoding while the long prefill runs.

Aggregate decode throughput of the final config (SparkDash harness: prose, 400 tokens, thinking off), in tok/s:

| Streams | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| tok/s | 258 | 365 | 608 | 655 | 818 | 883 | 1092 |

## 4. Quality

We measured tail NLL of the last 128 prompt tokens on 24 distinct real zh/en text windows per length, with the same windows in both arms (paired). Values are in nats with 95% CIs.

| Context | FP8 → NVFP4 Δ NLL | Relative |
|---|---:|---:|
| 8K | +0.004 ± 0.011 | +0.3 % |
| 32K | +0.013 ± 0.047 | +1.0 % |
| 128K | +0.008 ± 0.023 | +0.6 % |

All intervals include 0. An FP8 → BF16 scratch buffer did not change the result. For reference, the vLLM community reported +0.37 … +0.59 % PPL for NVFP4 KV on the same model.

An earlier single-window measurement had shown 32K at +2–4 %. The paired 24-window run shows that was noise.

## 5. Pennyroyal 2.5.3 rebase

We compared 2.5.3 with the patches against 2.5.2 with the patches, both NVFP4 with the 1.5M pool.

| Metric | Result |
|---|---|
| Unit tests T1–T5; upstream `test_ngram_mamba_verify_update` | all pass |
| Functional (22) / Responses API | pass |
| Decode throughput vs 2.5.2, 24-case geomean | 1.010 (min 0.969) |
| Paired NLL vs 2.5.2 (8K / 32K / 128K) | −0.000 ± 0.013 / +0.016 ± 0.039 / +0.003 ± 0.046 |
| 490K retrieval / stress 768 requests | pass / 0 errors |
| Minimum free VRAM during the suite | 1987 MiB |

## 6. Pennyroyal 3.0.1 rebase (production since 2026-10-12)

The `qwen_sparse_attn_backend.py` merge had one conflict, a trivial init block. The RecoverSSM budget set was retired, since 3.0 ships the upstream fix. The configuration matches the production setup above, plus `FLASHINFER_GDN_FP16_ACCUM_MMA=1`, which 3.0's own launcher sets by default.

| Metric | 2.5.3 (prev. prod) | **3.0.1, fixed MTP (A, now prod)** | 3.0.1, adaptive MTP (B) |
|---|---:|---:|---:|
| Unit tests T1–T5 (FlashInfer 0.7.0.post1) | pass | pass | — |
| Functional / Responses / stress / concurrency | pass | pass | pass |
| Decode throughput vs 2.5.3, 24-case geomean | 1.000 | **1.056** (C1 +13–16%, C2 +13–18%, C4 +8%, C8+ ±3%) | — |
| C1 vs A, geomean | — | 1.000 | 0.970 |
| C1 decode, tok/s (zh / en / code / tool) | — | 227 / 222 / 248 / 236 | 221 / 207 / 254 / 226 |
| Cold prefill 8K / 32K / 128K / 240K | 11.1 / 11.1 / 10.6 / 9.7 K tok/s | 12.5 / 12.6 / 11.9 / 10.9 K | 11.6 / 12.6 / 11.9 / 10.8 K |
| 490K three-needle TTFT | 71.1 s | 66.5 s | 66.6 s |
| 480K main-agent TTFT / longest subagent stall | 79.0 s / 0.51 s | 74.8 s / 0.50 s | 75.0 s / 1.33 s |
| Paired NLL vs 2.5.3 (8K / 32K / 128K) | — | −0.008±0.024 / −0.041±0.054 / −0.014±0.030 | (vs A) −0.006±0.009 / −0.020±0.024 / −0.007±0.045 |
| Minimum free VRAM during the suite | 1987 MiB | **2749 MiB** | 1885 MiB |

All NLL intervals include 0. Adaptive MTP raised C1 acceptance from 2.62 to 2.72, but verifying 8 tokens per step cost more than that gained on our prose, tool and Chinese workloads. Only code was faster, by 2.4%.

## 7. QSA indexer split-K and chunk 4096 (Pennyroyal 3.0.1, 2026-10-12)

The `optional-qsa-indexer-splitk` set addresses CTA starvation in the indexer's prefill MQA scoring. With a 128 MiB logits budget, a 480K-deep chunk launches 8 CTAs on 188 SMs. The set splits key tiles across CTAs, choosing the split from the shapes; logits stay bit-identical.

Kernel test (`tests/test_qsa_mqa_splitk.py`, one indexer launch):

| Depth | Rows/launch | Split | Before | Split-K | Speedup | Bit-exact |
|---|---:|---:|---:|---:|---:|---|
| 8K | 2048 | 8 | 0.071 ms | 0.043 ms | 1.6× | yes |
| 32K | 2048 | 8 | 0.21 ms | 0.12 ms | 1.8× | yes |
| 128K | 992 | 16 | 0.78 ms | 0.30 ms | 2.6× | yes |
| 256K | 480 | 32 | 1.38 ms | 0.29 ms | 4.8× | yes |
| 480K | 256 | 64 | 2.48 ms | 0.29 ms | **8.5×** | yes |

Served, same production config. Arm F is now in production.

| Metric | 3.0.1 (chunk 2048) | **+ split-K (F)** | + split-K + chunk 4096 (G) |
|---|---:|---:|---:|
| Decode throughput vs 3.0.1, 24-case geomean | 1.000 | 0.994 | 1.000 |
| Cold prefill 128K / 240K | 11.9K / 10.9K tok/s | 12.1K / 11.6K | 12.8K / 12.3K |
| 490K three-needle TTFT | 66.5 s | **52.4 s** | 45.9 s |
| 480K main-agent TTFT | 74.8 s | **61.6 s** | 50.0 s |
| Longest stall of other streams during a 128K prefill (warm) | 0.22 s | 0.22 s | 0.36 s |
| Longest subagent stall during the 480K cold prefill (p99) | 0.50 s | 0.32 s (0.30) | 1.34 s (0.48) |
| Paired NLL vs 3.0.1 (8K / 32K / 128K) | — | +0.003 / +0.020 / +0.002, n.s. | n.s. |
| Minimum free VRAM during the full suite | 2749 MiB | 2649 MiB | **1001 MiB** (stress) |

- **First-use JIT.** Each new split value, and each new chunk shape, compiles a kernel on first use, which causes a one-off stall of about 2 s. Afterwards the TileLang cache in a persistent `TILELANG_CACHE_DIR` serves it.
- **Chunk 4096 is not in production.** Adding `--chunked-prefill-size 4096` on top of split-K reaches 50 s, but stress testing dropped headroom to 1.0 GiB with the 1.5M pool. A smaller pool (about 1.4M) should restore the margin; this is untested.

## 8. Pennyroyal 3.1.1 rebase (production 2026-10-22 → 11-05)

All five changed files three-way merged without conflicts, and our hunks are line-for-line identical before and after the merge. The other three files (`flashinfer_backend.py`, `fp4_kv_cache_quant_method.py`, `qsa/mqa.py`) are unchanged in 3.1.1, so 3.0.1's copies were reused. The 3.1.1 upstream changes in the merged files are small: QSA packed scratch is zero-initialised, the scheduler filters finished requests before admission and counts held rows once, and server_args gains `trust_request_chat_template`.

The configuration is production F (3.0.1 + all three sets, chunk 2048, 1.5M NVFP4 pool, 16 streams, 48 Mamba slots, 524K YaRN). Arm A keeps Penny's NEXTN MTP (3 steps) with our 96K FR-Spec map. Arm B swaps in Penny 3.1's DFlash2 speculative settings (`incoai/Qwen3.8-Flash-Next-DFlash2`, block 6 at C1 and block 4 at C2+, 2048-token draft window, FP8 draft KV, prefill CUDA graphs off) and leaves everything else the same.

The #17 probe was revised for this round: 12 prompts × 6 decode-checkpoint boundaries, reported with a bootstrap 95% CI, and re-measured on live F just before the window.

| Metric | 3.0.1 F (prev. prod) | **3.1.1 A, NEXTN (now prod)** | 3.1.1 B, DFlash2 |
|---|---:|---:|---:|
| Unit tests (NVFP4 KV T1–T5, split-K S1–S3) | pass | pass | — |
| Functional / Responses / stress (768 req) | pass | pass | pass |
| Concurrency suite | pass | pass | **fail** (never reached 16 simultaneous decodes in the mixed long/short batch) |
| Decode throughput vs F, 32-case geomean | 1.000 | **1.002** (min 0.945) | vs A: C1 **0.883**, rest 0.950, min 0.795 |
| C1 decode, tok/s (zh / code / en / tool) | 223 / 252 / 218 / 232 | 221 / 249 / 220 / 231 | 176 / 237 / 199 / 204 |
| Acceptance, C1 / all | 2.57 / 2.45 | 2.55 / 2.45 | 2.84 / 2.43 (block 6 at C1) |
| Cold prefill 128K / 240K | 12.1 / 11.6 K tok/s | 12.2 / 11.7 K | — |
| 490K needle / 480K main-agent TTFT | 52.4 / 61.6 s | **52.0 / 61.2 s** | 48.2 / **173.1 s** |
| Paired NLL vs F (8K / 32K / 128K) | — | −0.003 / −0.015 / −0.009 (n.s.) | — |
| #17 probe, warm-vs-cold mean abs logprob [95% CI] | 0.066 [0.042, 0.090] | **0.061 [0.048, 0.075]** | **3.99 [3.52, 4.42]**, 4 next-token mismatches |
| Minimum free VRAM during the suite | 2649 MiB | **2669 MiB** | — |
| Weights / free after startup | 70.97 / 4.04 GB | 70.97 / 4.04 GB | 70.97 / 4.11 GB (the NEXTN MTP layer is still loaded) |

With these sets, DFlash2 was slower at C1, especially on Chinese, and much slower on 480K cold prefill. It also gave wrong results when resuming from decode-time Mamba checkpoints. A likely suspect is our `extra_buffer_lazy` strategy (Penny's DFlash2 profile uses `extra_buffer` and FP8 KV), but we have not isolated the cause. Production stays on NEXTN.

## 9. Pennyroyal 3.1.5 rebase (production since 2026-11-05)

Three of the eight upstream files changed between 3.1.1 and 3.1.5 (`qwen_sparse_attn_backend.py`, `managers/scheduler.py`, `kv_cache_configurator.py`). All merged without conflicts, and the hunks of all three patches are identical to the 3.1.1 ones. The upstream changes that matter for this configuration:
- **QSA pending index-key ring** (3.1.3, Penny #130, from sgl-project/sglang#46125): a 2–4-token verify window now gets 2 ring groups instead of 1. For fixed 3-step / 4-token NEXTN this was a real bug: the window's later rows overwrote retained prefix keys before the group they complete was compressed. In this launch `pending_ring_groups_required(draft_tokens=4, compress_ratio=4)` now returns 2, where it returned 1 on 3.1.1.
- Truncated hybrid-Mamba prefill chunks end on a page boundary (Penny #131), the scheduler reopens admission on an empty batch (#132), and Mamba checkpoint copies are chunked to 64 MiB (3.1.5).

The configuration is unchanged from 3.1.1 (all three sets, NEXTN 3 steps + 96K FR-Spec, chunk 2048, 1.5M NVFP4 pool, 16 streams, 48 Mamba slots, 524K YaRN). The baseline is the 3.1.1 arm A run from §8 for speed and quality, and probes re-measured on live 3.1.1 just before the window.

| Metric | 3.1.1 (prev. prod) | **3.1.5 (now prod)** |
|---|---:|---:|
| Unit tests (NVFP4 KV T1–T5, split-K S1–S3) | pass | pass |
| Functional / Responses / stress (768 req) / concurrency | pass | pass |
| Decode throughput vs 3.1.1, 32-case geomean | 1.000 | **1.005** (min 0.965, en C1) |
| C1 decode, tok/s (zh / code / en / tool) | 221 / 249 / 220 / 231 | 225 / 246 / 212 / 236 |
| Acceptance, C1 / all | 2.55 / 2.45 | 2.61 / 2.47 |
| Cold prefill 8K / 32K / 128K | 12.6 / 12.7 / 12.2 K tok/s | 12.4 / 12.5 / 12.1 K (≈ −1%) |
| 490K needle / 480K main-agent TTFT | 52.0 / 61.2 s | 52.5 / 61.8 s |
| Paired NLL vs 3.1.1 (8K / 32K / 128K) | — | +0.007 / −0.007 / −0.013 (n.s.) |
| #17 probe [95% CI] | 0.057 [0.037, 0.079] | 0.067 [0.041, 0.094] (overlap; 1 next-token mismatch) |
| Long-context resume probe (~5.9K-token prefix) [95% CI] | 0.041 [0.025, 0.057] | 0.067 [0.036, 0.100] (overlap) |
| Same probe, cold-vs-cold noise | 0.067 | 0.054 |
| Minimum free VRAM during the suite | 2669 MiB | **2729 MiB** |

The long-context resume probe is the #17 probe with a ~20K-character reference document in front of each prompt, so the resumed tail also reads the generated part's compressed index keys from the cache. It was meant to show the ring fix directly, but it can't resolve it: two cold prefills of the same long prompt already differ by 0.05–0.07 nat (QSA top-k order, Penny #84), as much as warm vs cold does. Upstream measured the compressed keys themselves (81.5% of generated-part keys mismatched before the fix), not logprobs. A direct check would need a debug hook that reads the KV pool; I have not written one.

Note for anyone writing probes: do not ask `/generate` for input logprobs from position 0 on a long prompt. On an 8K prompt the logprob path allocated 1.9 GiB outside the KV budget and OOM-killed the scheduler at 2.7 GiB free. Tokenize with `/tokenize` and set `logprob_start_len` near the end instead.

## 10. Wide-verify fast paths (Pennyroyal 3.1.5, production since 2026-11-24)

**The cliff.** Penny's fast paths for the dense online-FP8 linears (W8A16 GEMV), the HC mix (MIX2) and the FP8 lm_head all stop at 16 rows. NEXTN verify with 4 draft tokens runs 4 × batch rows, so from 5 concurrent streams on, every verify step falls off all three:
- **J:** the dense linears drop to CUTLASS W8A8 with per-token activation quantization, about 40 µs per call whatever the shape. For example, `o_proj` goes from 7.7 µs at 16 rows to 39.8 µs at 20.
- **E′:** the HC mix drops to per-call dequantization plus BF16 math, 52 µs per call instead of 10 µs.
- **I:** above 32 rows (9+ streams), the 248K-row lm_head drops to a chunked dequantize + matmul, about 5.6 ms per call instead of about 0.45 ms.

Production logs showed it before any kernel work:
- 1–4 streams add 2.2–2.8 ms per step for each extra stream;
- going from 4 to 5 streams adds 8.9 ms;
- going from 8 to 9 adds 13 ms.

**The set.** `optional-wide-verify` keeps the same weights and formats and adds one env flag per path:

| Flag | Path |
|---|---|
| `QWEN_J_WIDE_FP8LIN=1` | Dense online-FP8 linears, 17–64 rows: W8A16 (an M-tiled Triton kernel, or Penny's own split-K kernel launched at M_PAD 32/64), tuned per shape |
| `QWEN_EP_HC_WIDE=1` | HC MIX2 for 17–64 rows: Penny's three MIX2 kernels with ROWS padded to 32/64 |
| `QWEN_I_WIDE_LMHEAD=1` | Rowwise-FP8 lm_head and FR-Spec hot head, 17–64 rows: the same M-tiled W8A16 kernel |
| `QWEN_C_MC_TOPK=1` | QSA decode top-512 as an exact multi-CTA radix select. Stock `fast_topk` runs one CTA per row, so at batch 1 it used 4 of 188 SMs. The cooperative launch has a per-row barrier; on a barrier timeout the last CTA of the row recomputes the row exactly. |

Each path logs one line the first time it is used.

**Kernel numbers** (CUDA graph, cold L2, µs per call). The dense linears are J, the HC mix is E′, the lm_head is I:

| Op | Stock at 20–64 rows | This set |
|---|---:|---:|
| `o_proj` / GDN `out_proj` (2560×6144) | 40.7 | 14.2–17.3 |
| Shared-expert `gate_up` / `down` | 19.4 / 8.3 | 6.0–6.3 / 3.3–3.8 |
| GDN `in_proj_qkvz` (16384×2560) | 34–40 | 29–32 |
| HC mix | 49–54 | 11.4–17.2 |
| lm_head, 48 / 64 rows | ~5,600 | 424 / 470 |
| QSA decode top-512 (C), 4 rows × 125K | 47.8 | 9.1 |

**Numerics.**
- J returns the verify rows to the same W8A16 numerics the ≤16-row path uses: relative error vs exact is 0.17%, against 2.6% for stock W8A8 at >16 rows.
- I is bit-identical to the ≤16-row path.
- E′ matches it up to atomic-order noise.
- C selects the same set (ties aside).
- Batch consistency (the same greedy prompt alone vs. inside 8 / 16 streams, mean |Δlogprob| over the matched prefix) went from 0.039–0.046 to **0.018**.

**Served A/B** (one window: control → candidate → two speculative-step variants → control; then the winner ran the full suite):

| Streams | Control ms/step | This set | Per-stream speed |
|---|---:|---:|---:|
| 1 (short) | 9.95 | 9.95 | 1.01 |
| 1 (230K context) | 10.66 | **10.39** | **1.045** (C) |
| 2 / 4 | 12.3 / 16.5 | 12.3 / 16.6 | 0.99 / 1.03 |
| 5 | 25.2 | **18.4** | **1.36** |
| 8 | 30.1 | **23.1** | **1.31** |
| 12 | 41.5 | **28.4** | **1.49** |
| 16 | 46.6 | **32.9** | **1.42** |

**32-case benchmark** against the same-window control:

| Streams | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| Geomean | 0.987 | 0.966 | 1.027 | 1.045 | **1.340** | **1.306** | **1.497** | **1.466** |

- **Overall 1.186**, minimum 0.955 (English, 1 stream).
- At 1–2 streams the hook's ms/step is identical to the control's. The difference there is acceptance-length noise: at 2 streams the two control runs alone were 2.69 and 2.57.
- Everything else passed: functional / Responses / stress / concurrency, the 490K needle (TTFT 52.1 s), 480K main agent + 15 subagents (TTFT 58.3 s), paired NLL (no significant change), the #17 and resume probes.
- Minimum free VRAM was 3.0 GiB, against 2.73 before. The verify CUDA graphs got smaller.

**Fewer draft steps at high concurrency was rejected.** I also tried Penny's adaptive tiers with 1 or 2 NEXTN steps at ≥5 streams. Both lost to fixed 3 steps once the cliff was gone: steps got faster, but acceptance fell from about 2.78 to 2.41 (2 steps) or 1.81 (1 step). An earlier "1 step is +22–24% at 8/16 streams" result was mostly the cliff.

A table that reaches 1 step also makes Penny disable `index_share_for_mtp_iteration` for every width, including 1–4 streams.

## 11. Single-stream decode + prefill fusion (`qfuse moe` + env flags + `optional-qsa-mqa-fused`, Pennyroyal 3.1.5, production since 2026-11-29)

On top of the 2026-11-24 production configuration (`optional-wide-verify` + 3-step NEXTN + 1.5M NVFP4 KV pool, 350 W cap), this round combines three production-promoted additions:
1. **`extras/qfuse/` (`QFUSE_KERNELS=moe`)**: single-kernel W4A4 MoE (`qf_moe`) for 1–8 rows (C1/C2 NEXTN verify). All **49** FP4 MoE layers (48 target + 1 MTP draft) passed verification.
2. **Three zero-cost env flags**: `SGLANG_TRITON_PDL=1`, `FLASHINFER_GDN_WY_STRIDED_QKV=1`, `SGLANG_QSA_META_PAGE_PARALLEL=1`.
3. **`optional-qsa-mqa-fused` (`QWEN_P_MQA_FUSED=1`)**: fuses `/ Scale` into `_tilelang_qsa_mqa_prefill_fused_kernel` (guarded by `col < keys`) and skips the `torch.zeros` fill + `_tilelang_qsa_mqa_mask_kernel` launch in `QSAIndexer.select_prefill_tokens` when `fast_topk` (`block_topk == 512`) immediately reads only `[row_starts, row_ends)`. Logits inside `[row_starts, row_ends)` and top-512 sets are **bit-exact** (`max_logit_diff = 0.0`).

**Hardware & offline microbenchmarks (350 W cap):**
- **350 W GPU ceiling**: 256 MiB D2D copy **1473.4 GB/s** (0.364 ms); BF16 GEMM `4096³` **425.4 TFLOPS** / `8192³` **395.2 TFLOPS**; FP8 GEMM (`sgl_kernel.fp8_scaled_mm`) `4096³` **735.4 TFLOPS** / `8192³` **818.8 TFLOPS** (post-burst 2610 MHz SM, 13365 MHz Mem).
- **`optional-qsa-mqa-fused` (mqa + `fast_topk`, `tests/test_qsa_mqa_fused.py`)**: `(544, 58448)` **340.48 → 253.50 µs** (**1.343×**); `(256, 120000)` **360.58 → 274.69 µs** (**1.313×**); `max_logit_diff = 0.0` across all 7 shapes and packed-segment cases.
- *Rejected offline*: switching `HyperConnection` `GatedResidual.mix()` prefill rows (`M > 64`, narrow `K/N = 320`) to FP8 saved only 18.6% at `M = 2048` and regressed at `M = 512` (`0.839×`) due to `per_token_quant` fixed overhead. Dropped before the serving window.

**`qf_moe` KLD measurement (2026-11-25, 24 documents against local unquantized W4A16/BF16 reference):**
- Reference KL went from `0.03771` (stock 2026-11-24 W4A4 MoE) to **`0.03610`** (with `qf_moe`), paired per-doc delta **`−0.0017 ± 0.0022`** (95% CI spans 0), top-1 match rate `0.9403 → 0.9410`, bit-exact 4-vs-8-row slice self-check passed.

**Served A/B panel (2026-11-29 window, 69.0 min downtime: `A0 → D (qf_moe + 3 env) → DP (D + P2) → A1`, then full suite on `DP`):**

| Streams | `A0` / `A1` ms/step | `D` ms/step | `DP` ms/step | `DP` per-stream rate ratio |
|---|---:|---:|---:|---:|
| 1 (short) | 9.96 / 9.95 | 9.23 | **9.22** | **1.066** (+8.0% step speedup; 279.1 tok/s) |
| 1 (230K context) | 10.40 / 10.39 | 9.68 | **9.67** | **1.069** (+7.5% step speedup; 253.8 tok/s) |
| 2 | 12.68 / 12.29 | 11.79 | **11.79** | **1.048** |
| 4 / 5 / 6 | 16.3 / 18.5 / 19.9 | 15.95 / 18.25 / 19.89 | **15.96 / 17.98 / 19.54** | 1.042 / 1.038 / 1.034 |
| 8 / 12 / 16 | 23.1 / 28.9 / 33.1 | 22.99 / 28.01 / 32.71 | **22.51 / 28.24 / 32.24** | 1.025 / 1.004 / 1.024 |

- 9-tier rate geomean vs `A0/A1`: **1.039** (min `1.004`). Panel batch consistency mean `|Δlogprob|`: `0.0205` (`A0/A1`: `0.0201/0.0146`, pass).
- Cold prefill vs `D` (without `P2`): 128K `12,168 → 12,280 tok/s` (+0.9%), 240K `11,636 → 11,808 tok/s` (TTFT `20.46 → 20.17 s`, +1.5%).

**32-case benchmark (`DP` full suite vs 2026-11-24 production baseline):**

| Streams | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| Geomean | **1.117** | **1.076** | 1.023 | 1.029 | 1.018 | 1.013 | 1.010 | 1.007 |

- **C1 geomean 1.117** (Chinese 1.117, English 1.155, Code 1.117, Tool 1.078), **overall 32-case geomean 1.036**, minimum `0.988` (`chinese-c12`).
- **Full suite:** functional 22/22, Responses 5/5, concurrency 149 reqs / 9 groups pass (`1,384.7 tok/s` at C16 short), 490K three-needle pass (TTFT **51.03 s** vs `52.1 s`), 480K main + 15 subagents (TTFT **57.43 s** vs `58.3 s`, subagent max stall **0.288 s**, warm resume 479,040 cached TTFT **1.45 s**), stress 768 reqs / 0 errors / 0 retractions, 24-window paired NLL (`8K +0.0006 ± 0.0093`, `32K +0.0335 ± 0.0757`, `128K +0.0336 ± 0.0451`, no significant regression), #17 probe `0.0539` & ring probe `0.0628` (0 mismatch), minimum free VRAM **3,065 MiB** (startup available 4.40 GiB, container RAM peak 52.04 GiB, 350 W compliant).

## 12. Grouped QSA decode MQA, FR-Spec Block Verification & prefill/TTFT (`optional-decode-prefill-bv`, Pennyroyal 3.1.5, production since 2026-11-30)

Built on top of the 2026-11-29 `DP` production stack (`qfuse moe` + 3 env flags + `0005`), patch `0006` (`optional-decode-prefill-bv`) adds four independently env-gated, lossless optimizations validated in two stages (offline SM120 microbenchmarks + served A/B on 1× RTX PRO 6000, 350 W cap, 524K YaRN, 1.5M NVFP4 KV pool, 16 streams, mixed-96K FR-Spec NEXTN-3).

### Offline verification & rejected candidates (Stage 1)

- **A0 (`QWEN_A_MQA_DEC_GRP=1`, SGLang `#46631` adapted for SM120 `page_size=64`):** Zero-copy 4-row grouped QSA decode MQA shares compressed-K HBM reads across the 4 NEXTN verify rows of each request (4× less KCache bandwidth, eliminates 50% head zero-padding + `-inf` fill before `mc_topk`/`fast_topk`). Bit-exact vs stock (`torch.equal == True`, `tests/test_qsa_mqa_grouped_decode.py`). CUDA-graph replay across 8K–512K × C1–C16: **1.98×–3.21× faster** with zero regressions (`64K C16`: 39.2 → 14.4 µs; `256K C16`: 145.8 → 45.4 µs, **-1.205 ms/step** across 12 QSA layers; `512K C16`: 295.5 → 95.4 µs, **-2.401 ms/step**).
- **B2 (`QWEN_B_BLOCK_VERIFY=1` + `--speculative-use-rejection-sampling`, Sun et al. ICLR 2025 Algorithm 2):** Stock `--speculative-use-rejection-sampling` rejects FR-Spec compressed draft vocabularies (`98,304 != 248,320`), forcing all `temperature > 0` traffic onto `target_only`. A 1 MB `full_to_hot[248320]` inverse map + 2-kernel Split-V (`NUM_SPLITS=16`) CUDA-graph-safe Triton kernel (`kernels/ops/speculative/block_verify.py`, `tests/test_block_verify.py`) preserves the exact target autoregressive law (**float64 exact enumeration L1 = `1.32e-16` full / `1.69e-16` hot-96K**, GPU parity 8/8) in **25.1–26.6 µs** (all-accept) / **35.6–37.2 µs** (worst-case reject) across `bs=1..16`. Draft-side branchless `top_k == 1` greedy handling + all-greedy 1-hot fast path preserves `T=0` throughput and mixed-batch exactness.
- **A1 (`QWEN_A_FAST_CHAT=1`, SGLang `#53103`):** Skips redundant `tokenizer.decode` → `TokenizerManager` re-encode on text-only Chat/Responses requests for multimodal checkpoints. Real Qwen3.8 tokenizer CPU savings (exact round-trip): **-11.7 ms** (16K), **-49.1 ms** (64K), **-95.5 ms** (128K), **-223.0 ms** (256K).
- **A4 (`QWEN_A_GDN_PREFILL=1`, SGLang `#53103`):** `layernorm_gated` `save_stats=False` (`max_abs_err = 0.0`, **1.55×** at `M=2048` / **1.84×** at `M=4096`) + 4-in-1 `fused_gdn_prefill_prep(..., exp_g=True)` (**1.32×** at `M=2048`, fuses QKV split + GDN gating + FP32 `exp(g)`/`beta` for FlashInfer GDN prefill) + FlashInfer GCD checkpoint coarsening.
- **Rejected after SM120 measurement (not shipped):**
  - **A3 (`hc_combine + grouped_gemma_rmsnorm` fusion, both Triton and custom CUDA JIT):** At `M=2048` (production chunk size), the 40 MB combined tensor stays completely resident inside the RTX PRO 6000's 96 MB L2 cache; fusing increased register pressure and L2 write pressure, regressing latency (`85.4 → 97.2 µs`, 0.88×). Dropped.
  - **B1 (hardware FP8→BF16 PTX audit):** Disassembling SM120 PTX confirmed Triton 3.7.1 already emits native `cvt.rn.f16x2.e4m3x2` (`prmt.b32 = 0`, `lop3.b32 = 0`) for both `hillclimb_wide_gemm` and `w8a16_gemv`. Closed.

### Served A/B on 1× RTX PRO 6000 (vs 2026-11-29 `DP` production)

| Workload | 2026-11-29 `DP` | 2026-11-30 `DP + 0006` | Delta |
|---|---:|---:|---:|
| `T=0.7, top_p=0.95` C1 (sampled chat) | 227.9 tok/s (`acc=2.175`) | **244.0–254.3 tok/s** (`acc=2.375–2.400`) | **+7.1% to +11.6%** |
| `T=0.7, top_p=0.95` C8 (8 streams, creative) | 662.2 tok/s (`94.2/req`) | **780.3 tok/s** (`104.1/req`) | **+17.8%** |
| `T=0.7, top_p=0.95` C8 (8 streams, technical) | 922.1 tok/s (`acc=2.125`) | **976.6 tok/s** (`acc=2.556`) | **+5.9%** (`+20.3%` acc) |
| `T=1.0, top_p=1.00` C1 (high-entropy) | 204.1 tok/s (`acc=1.825`) | **233.3–242.6 tok/s** (`acc=2.250–2.425`) | **+14.3% to +18.9%** (`+23–33%` acc) |
| `T=1.0, top_p=1.00` C8 (8 streams) | 705.4 tok/s (`acc=1.967`) | **778.9 tok/s** (`acc=2.214`) | **+10.4%** (`+12.6%` acc) |
| `T=0.0` C1 48.5K decode | 272.3 tok/s | **283.3 tok/s** | **+4.0%** |
| `T=0.0` C1 190K / 380K prefill | 11,496 / 10,707 tok/s | **11,662 / 10,859 tok/s** | **+1.4% / +1.4%** |
| `T=0.0` C1 380K decode | 258.2 tok/s | **262.2 tok/s** | **+1.5%** |
| `T=0.0` C4 @ 193K (770K KV) wall / TTFT | 74.45 s / 46.81 s | **71.77 s / 43.56 s** | **-2.68 s / -6.9% TTFT** |
| `T=0.0` C8 @ 193K (1.55M full KV) per-req | 41.6 tok/s | **42.5 tok/s** | **+2.2%** (0 OOM) |
| `T=0.0` C1 short (256 tok) | 351.4 tok/s | **351.6 / 353.9 / 350.6 tok/s** | **0.0% (no regression)** |
| Mixed batch (2× `T=0` + 2× `T=0.7`) | pass | **pass (`T=0` exact match, `acc=3.033`)** | stable |

Startup free VRAM on the promoted container: **4,097 MiB** (350 W compliant).

## 13. Pennyroyal 3.1.7 rebase, `qfuse` D2, fused draft sampler, sparse GQA, 6-in-1 GDN & #168 EOS guard (production since 2026-12-01)

Rebased the complete overlay stack onto **Pennyroyal 3.1.7** (`ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:135cd55bc1d399631c62365135338d8904cbf9734c1602b9787b90b19b847a8d`) and added `optional-fused-draft-prefill-eos` (`patches/pennyroyal-3.1.7/0005`) plus `extras/qfuse` D2 (`QFUSE_MOE_MAX_T=12`). Pennyroyal 3.1.7 brings native Anthropic `/v1/messages` thinking + `display: "updates"` and upstream relative MQA prefill split-K (eliminating the separate `0003` split-K patch; `QWEN_P_MQA_FUSED=1` is rebased onto 3.1.7's relative MQA kernel inside `0004`).

### Stage 1 offline SM120 verification & retired tracks (`tests/test_v317_bundle.py`, 7/7 PASS)

- **D2 (`extras/qfuse` `QFUSE_MOE_MAX_T`):** Templated `qf_moe.cu` for `MAXT ∈ {8, 16}` (`T ≤ 8` bit-identical to `MAXT=8`; `qfuse` source SHA-256 contract check passes unchanged on Pennyroyal 3.1.7; accuracy vs FlashInfer CUTLASS `rel_l2 = 0.0026–0.0027` at `T=4/8/12/16`). **512-expert real-traffic crossover finding:** synthetic 192-expert microbenchmarks favored `M=16` (1.20×), but real 512-expert serving activates ~137 unique experts at `M=16` (C4) and regresses **−9.8% to −14.4%**. Setting **`QFUSE_MOE_MAX_T=12`** captures the full C3 (`M=12`, **+5.5% to +10.3%**) speedup while leaving C4 (`M=16`) on CUTLASS with zero regression.
- **D3 (`QWEN_D3_FUSED_DRAFT_SAMPLE=1`):** 2-kernel Split-V (`NUM_SPLITS=16`) fused draft sampler for 96K FR-Spec draft vocabularies (`kernels/ops/speculative/fused_draft_sample.py`). Greedy rows are bit-exact (`torch.equal`); sampled rows match reference (`max_diff = 1.27e-4`). **4.71×–5.14× speedup** (`67.6–79.9 µs → 14.3–16.4 µs`).
- **P1 (`QWEN_P1_SPARSE_GQA_OPT=1`):** Coalesced K load + SM120-tuned `sparse_gqa` (`BN=32, W=4, S=3`) + batch-level QSA metadata cache (eliminates 23–24 host syncs per prefill chunk) + fused vectorized K+V `nvfp4_gather_dequant_kv` (bit-exact vs separate K and V gathers, `sparse_gqa max_diff = 0.00e+00`, **1.19×–1.22×** kernel speedup).
- **P2 (`QWEN_P2_GDN_6IN1=1`):** 6-in-1 GDN prefill prep fusing in-register `l2norm(q/k)` into `fused_gdn_prefill_prep` (bit-exact `torch.equal` vs 4-in-1 + `l2norm_fwd`, **2.54× faster** at `M=2048`: `39.5 → 15.5 µs` across 36 GDN layers).
- **S (`QWEN_S_REASONING_EOS_GUARD=1`, Pennyroyal `#168`):** Suppresses bare model EOS before `</think>` completes (`_is_reasoning_over == False`) while preserving explicit user `stop_token_ids` and non-reasoning requests (7/7 unit cases pass).
- **Retired offline (not shipped):**
  - **D1 (`qf_router.cu`):** Pennyroyal 3.1.5/3.1.7 already ships a hand-crafted SM120 32-bit packed-key `moe_router_softmax_fast.py` (`2.1 µs` + PDL overlapped with cuBLAS BF16 `F.linear`, totaling `6.2 µs/layer = 0.30 ms/step` across 49 layers).
  - **P1-direct (`_sparse_gqa_chunk_prefill_nvfp4`):** Dequantizing NVFP4 inside the attention inner loop repeats E2M1 software dequant 4.5×–64× per KV token and spills registers (~5× slower than gathering to FP8 scratch first).
  - **`--speculative-num-steps 4` (5 draft tokens):** Tested in Stage 2 and decisively slower than 3 steps across every concurrency (`T=0` C1 −15.1%, C3 −12.0%, C8 −11.4%; `T=0.7` C1 −9.3%, C8 −8.4%) because it disables A0 4-row grouping (`dtn==4`) and exceeds the 64-row wide-verify cap at C16. Locked to 3 steps.

### Stage 2 served A/B on 1× RTX PRO 6000 (350 W, vs 2026-11-30 Pennyroyal 3.1.5 production)

| Workload | 2026-11-30 (3.1.5) | 2026-12-01 (3.1.7 + D2`12`/D3/P1/P2/`#168`) | Delta |
|---|---:|---:|---:|
| `T=0.0` C1 (short) | 281.1 tok/s | **288.0 tok/s** | **+2.5%** |
| `T=0.0` C3 (3 streams, `M=12` D2 sweet spot) | 556.5 tok/s | **555.1–590.6 tok/s** | **up to +6.1%** |
| `T=0.0` C4 (4 streams, `M=16` CUTLASS) | 667.1 tok/s (`176.9/req`) | **657.0 tok/s** (`176.7/req`) | parity |
| `T=0.0` C8 (8 streams) | 949.4 tok/s | **1,007.1–1,030.9 tok/s** | **+6.1% to +8.6%** |
| `T=0.7, top_p=0.95` C3 | 493.3 tok/s | **544.0 tok/s** (`+6.1%/req`) | **+10.3%** |
| `T=0.7, top_p=0.95` C4 | 641.8 tok/s | **657.2 tok/s** | **+2.4%** |
| `T=0.7, top_p=0.95` C8 | 936.8 tok/s | **959.5–966.7 tok/s** | **+2.4% to +3.2%** |
| Mixed batch (2× `T=0` + 2× `T=0.7`) | pass | **pass (`greedy_pair_exact=True`)** | exact |
| 359K cold decode | 264.8 tok/s | **272.5–285.1 tok/s** | **+2.9% to +7.7%** |
| 90K warm cold prefill | 7.45 s | **7.44 s** (`12,065 tok/s`) | parity |
| C4 207K cached + 7.5K fresh avg TTFT | 2.267 s | **2.180–2.252 s** | **-0.7% to -3.8%** |
| 471K needle retrieval (`471,103 tok`) | — | **PASS (`46.04 s` = `10,232 tok/s`, decode `239.5 tok/s`)** | exact hit |
| Anthropic `/v1/messages` (`thinking` + `display:"updates"`) | N/A | **HTTP 200 (`['thinking', 'text']`)** | native 3.1.7 |

Startup free VRAM on the promoted container: **3,227 MiB** (350 W compliant; `qfuse` `moe.verified=49, moe.rejected=0, moe.fast_wide>0`; Docker `--health-cmd` pointed to `:30000/health` to override 3.1.7's default `:8000` probe).

## 14. SM120 Native FP4 Tensor-Core MoE (`qf_moe_tc`) + Track R1 (`#50622`/`#53163`/`#176`, production since 2026-12-02)

Extended `extras/qfuse` with **`qf_moe_tc.cu`** — a persistent SM120 hardware block-scaled FP4 Tensor-Core grouped MoE (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`) adapted from NVIDIA's SGLang `#53370` for standard ModelOpt NVFP4 (`E=512, H=2560, I=640, top_k=10, T=1..64`) — and backported three upstream correctness/sync fixes (`#50622`, `#53163`, Penny `#176` / SGLang `#50449`) into `pennyroyal-3.1.7` `optional-fused-draft-prefill-eos` (`0005`).

### Stage 1 offline SM120 verification (`192 MB L2-Flush` cold HBM)

- **Bit-exactness:** Across `T = 1..64`, random per-expert `a1_gs/a2_gs/g1_alpha/g2_alpha`, scalar global scales, hot-expert multi-tile stress (`64` tokens hitting the same 10 experts), and `-1`/`512` CUDA-graph padded expert IDs, `qf_moe_tc` is **100.0% bit-for-bit identical (`rel_l2 = 0.000000`, `max_abs = 0.00000`, `torch.equal == True`)** to FlashInfer CUTLASS (zero rounding drift / zero KLD shift).
- **L2-cold HBM kernel latency (192 MB L2 flush before every CUDA-graph replay, `E=512, H=2560, I=640, top_k=10`):**

| `T` (Streams) | FlashInfer CUTLASS | `qf_moe` | `qf_moe_tc` (8w L2) | Hybrid Winner | 49L Saving / Step |
|---|---:|---:|---:|---|---:|
| `T=1` | 59.4 µs | **32.7 µs** | 34.8 µs | `qf_moe<8>` | — |
| `T=4` (C1) | 129.0 µs | **92.2 µs** | 100.4 µs | `qf_moe<8>` | — |
| `T=8` (C2) | 182.3 µs | **141.3 µs** | 145.4 µs | `qf_moe<8>` | — |
| `T=12` (C3) | 229.4 µs | 192.5 µs | **188.4 µs** | **`qf_moe_tc`** | **+0.20 ms** (1.22× vs CUTLASS) |
| `T=16` (C4) | 309.2 µs | *(CUTLASS)* | **260.1 µs** | **`qf_moe_tc`** | **+2.41 ms** (1.19×) |
| `T=24` (C6) | 391.2 µs | *(CUTLASS)* | **329.7 µs** | **`qf_moe_tc`** | **+3.01 ms** (1.19×) |
| `T=32` (C8) | 485.4 µs | *(CUTLASS)* | **405.5 µs** | **`qf_moe_tc`** | **+3.91 ms** (1.20×) |
| `T=48` (C12) | 603.9 µs | *(CUTLASS)* | **516.1 µs** | **`qf_moe_tc`** | **+4.30 ms** (1.17×) |
| `T=64` (C16) | 694.3 µs | *(CUTLASS)* | **604.2 µs** | **`qf_moe_tc`** | **+4.42 ms** (1.15×) |

- **Hybrid dispatch:** `T = 1..8` stays on `qf_moe<8>`; `T = 9..64` uses `qf_moe_tc` (`QFUSE_MOE_MAX_T=8 QFUSE_MOE_TC=1 QFUSE_MOE_TC_MIN_T=9 QFUSE_MOE_TC_MAX_T=64`); `T > 64` stays on CUTLASS. Both paths self-verify on all 49 layers at startup before CUDA graph capture (`moe.verified=49, moe.tc_verified=49, rejected=0`).
- **Track R1 (`tests/test_r1_fixes.py`, 4/4 PASS):** SGLang `#50622` (`_extend_token_to_batch_idx` + `scatter_reduce_("amax")` in `capture_mtp_sparse_indices`, verified zero-sync under `torch.cuda.set_sync_debug_mode("error")`), SGLang `#53163` (`_fa2_graph_scratch` pin), and Penny `#176` / SGLang `#50449` (`_json_safe_value` in `qwen3_coder_detector.py`, 7/7 crash/invalid-JSON cases pass in one-shot & streaming).

### Stage 2 served A/B on 1× RTX PRO 6000 (350 W, vs 2026-12-01 production)

| Workload | 2026-12-01 Prod | 2026-12-02 Prod (`qf_moe_tc` + R1) | Delta |
|---|---:|---:|---:|
| `T=0.0` C1 | 313.9 tok/s (`314.3/req`) | **314.8 tok/s** (`315.3/req`) | **+0.3%** (parity) |
| `T=0.0` C3 (`M=12`) | 574.1 tok/s (`197.6/req`) | **608.9 tok/s** (`214.9/req`) | **+6.1%** (+8.8%/req) |
| `T=0.0` C4 (`M=16`) | 705.8 tok/s (`180.9/req`) | **737.4 tok/s** (`193.9/req`) | **+4.5%** (+7.2%/req) |
| `T=0.0` C6 (`M=24`) | 957.3 tok/s (`163.5/req`) | **981.5 tok/s** (`168.9/req`) | **+2.5%** (+3.3%/req) |
| `T=0.0` C8 (`M=32`) | 1,119.0 tok/s (`144.6/req`) | **1,150.0 tok/s** (`147.3/req`) | **+2.8%** (+1.9%/req) |
| `T=0.0` C12 (`M=48`) | wall `2.59 s` | **wall `2.46 s`** | **-5.0% wall** |
| `T=0.0` C16 (`M=64`) | 1,583.1 tok/s (`2.83 s`) | **1,661.8 tok/s** (`2.64 s`) | **+5.0%** (wall **-6.7%**) |
| `T=0.7, top_p=0.95` C3 | 569.6 tok/s (`1.48 s`) | **623.7 tok/s** (`1.36 s`) | **+9.5%** (wall **-8.1%**) |
| 106–111K cold decode | 311.7 tok/s | **348.3 tok/s** | **+11.7%** |
| 386K needle (`386,100 tok`) | — | **PASS (`35.50 s` = `10,878 tok/s`, dec `328.3 tok/s`)** | exact hit |
| Startup free VRAM | 3,227 MiB | **4,115 MiB** (`3,357 MiB` after 386K + C16 burst) | **+888 MiB** |

## 15. Prefill & Long-Context Bundle (`hc_mix` FP8-TC, `#50306`, `#43032`, `#41273`, `#54463`, D4b + 1.58M KV Pool, production since 2026-12-03)

Added **`optional-prefill-longctx-bundle`** (`patches/pennyroyal-3.1.7/0006-optional-prefill-longctx-bundle.patch`, 14 files) on top of the 2026-12-02 stack, targeting cold prefill throughput, multi-agent head-of-line blocking, first-concurrent-prefill JIT stalls, mixed-prefill PLE VRAM spikes, and KV capacity.

### Stage 1 offline SM120 verification

- **Prefill `hc_mix` Fused Norm + FP8-TC (`QWEN_PREFILL_HC_FP8=1`):** Fuses RMSNorm + per-row dynamic FP8 quantization ahead of SM120 FP8 Tensor-Core GEMM for `M ≥ 128` (`hc_mix_prefill_sm120.py`). Saves **5.21 ms/chunk** at `M=2048` and **7.47 ms/chunk** at `M=4096` across 48 layers (`cos = 0.999996`, `y_max = 0.0078`).
- **SGLang `#50306` (`QWEN_GDN_PREWARM=1`):** Removes GPU→CPU host syncs in GDN prefill and prewarms all 4 FlashInfer SM120 GDN prefill variants before CUDA graph capture (`Prewarmed FlashInfer GDN prefill (4 variants, ckpt=64) in 19.0 s`), eliminating the legacy 3.5–4.0 s first-concurrent-prefill JIT freeze.
- **SGLang `#43032` Packed Varlen PLE Short Conv (`QWEN_PREFILL_PLE_PACKED=1`):** Replaces dense padded `F.conv1d` on Layer-2 PLE with packed Triton varlen kernels (`qwen4_short_conv.py`). **5.67×–15.94× faster**, **100.0% bit-exact (`torch.equal`)**, eliminates >2.2 GiB mixed-prefill padding OOM spikes.
- **SGLang `#41273` Prefill-Share (`SGLANG_CHUNKED_PREFILL_RESERVE_TOKENS=1536`):** Rebased onto Pennyroyal 3.1.7 `scheduler.py` (preserving Mamba ping-pong fix A) + `schedule_policy.py` (7/7 simulator tests pass).
- **Track P3 (`#54463`, `QWEN_P3_CONV1D=1`) + Track D4b (`hillclimb_wide_gemm.py`):** 100% bit-exact 8-token prefetch ring in `causal_conv1d_triton.py` (**1.09×–1.33×**, `+0.22 ms/chunk`) + SM120 PDL & L2-cold multi-weight tuned wide-GEMM configs (`+0.14 ms/step` at C5–C8).
- *(Also audited and honestly retired offline: Track D4a single-stream `in_proj_qkvz+ba` lost to dual-stream `alt_stream` across `M=4..64`; Track D5 4 custom SM120 CUDA `hc_mix2` prototypes ran `0.47×–0.91×` vs Stock Triton PDL; EAGLE Tree `topk>1` is blocked in QSA/GDN backends and SGLang `#50497`.)*

### Stage 2 served A/B on 1× RTX PRO 6000 (350 W, vs 2026-12-02 production)

| Workload | 2026-12-02 Prod | 2026-12-03 Prod (`0006` + 1.58M KV) | Delta |
|---|---:|---:|---:|
| **386K cold prefill + needle** | `35.50 s` (`10,878 tok/s`), dec `328.3 tok/s`, HIT | **`31.65 s` (`12,172 tok/s`)**, dec **`372.1 tok/s`**, **HIT** (`385,205 tok`) | **+11.9% prefill (TTFT −3.85 s)** |
| **126K cold prefill** | ~`11,900 tok/s` | **`9.73 s` (`13,018 tok/s`, chunk peak `13,455 tok/s`)** | **+9.4%** |
| **Mid-126K 2× short subagent (`#41273` + `#43032`)** | ~`8–50+ s` HoL blocked | **TTFT `0.180 s`, total `0.335 s`** (exact `46` / `134`, `#new-seq: 3` at `#pending-token: 77712`, `2,903 MiB` free) | **>45× lower TTFT, 0 OOM** |
| **108K cold prefill (`ab_bench_1202`)** | `11,892.7 tok/s` (`9.37 s`) | **`12,677.8 tok/s`** (`8.52 s`) | **+6.6%** |
| **C4 warm 90K+4K (`ab_bench_1202`)** | TTFT `1.299 s` / dec `113.1 tok/s` | **TTFT `1.225 s` / dec `117.4 tok/s`** | **TTFT −5.7%, dec +3.8%** |
| **KV pool capacity** | `1,499,968` tokens | **`1,577,472` tokens** (`--max-total-tokens 1650000`, `mem_fraction=0.98`) | **+77,504 (+5.2%)** |
| `T=0.0` C1 / C3 / C12 / C16 | `314.8` / `608.9` / `1,339.7` / `1,661.8 tok/s` | **`316.4` (+0.5%) / `647.3` (+6.3%) / `1,371.9` (+2.4%) / `1,618.2 tok/s`** | parity / C3+C12 up |
| `T=0.7, top_p=0.95` C16 | `1,558.2 tok/s` (`2.81 s`) | **`1,554.3 tok/s`** (`2.80 s`) | parity (−0.3%) |
| Global `accept_length` | `2.831` | **`2.853`** (`accept_rate = 69.6%`) | lossless |
| Free VRAM (startup / post-stress min) | `4,115 / 3,357 MiB` | **`3,451 / 2,731 MiB`** (with +77.5K KV pool) | **pass (≥ 1,024 MiB)** |

All functional checks (math, Chinese, OpenAI `get_weather` tool call, Anthropic `/v1/messages` `thinking` HTTP 200), `qfuse` 49/49 layer self-checks (`moe.tc_verified=49, moe.verified=49, rejected=0`), and 0 container runtime errors verified.
