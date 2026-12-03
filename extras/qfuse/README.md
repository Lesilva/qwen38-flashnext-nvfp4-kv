# qfuse (out-of-tree fused decode kernels)

Out-of-tree fused decode kernels for Qwen3.8 Flash-Next on Pennyroyal 3.1.5 / 3.1.7 (RTX PRO 6000, SM120), plus the loader that lets them survive Pennyroyal upgrades without file merges.

**Status: `moe` is in production since 2026-11-29 (upgraded on 2026-12-02 to hybrid `qf_moe<8>` + SM120 Native FP4 Tensor-Core `qf_moe_tc` on Pennyroyal 3.1.7)** (`QFUSE_KERNELS=moe`, `QFUSE_MOE_MAX_T=8`, `QFUSE_MOE_TC=1`, `QFUSE_MOE_TC_MIN_T=9`, `QFUSE_MOE_TC_MAX_T=64`).
- `T = 1..8` (C1–C2): runs the 2-kernel fused `qf_moe.cu` (`MAXT=8`), fastest for small batches.
- `T = 9..64` (C3–C16): runs **`qf_moe_tc.cu`** (adapted from NVIDIA's SGLang `#53370` SM120 `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` hardware FP4 Tensor-Core grouped GEMM for `E=512, H=2560, I=640, top_k=10` with row-major 100 KB activation scales, single-CTA `O(1)` `tile_desc`, `kMaxRows=8`, `8 warps / kTileM=128`, `L2::256B`, and 6-kernel PDL chaining). **`qf_moe_tc` is 100.0% bit-for-bit identical (`rel_l2 = 0.000000`, `torch.equal == True`) to FlashInfer CUTLASS**, runs **1.15×–1.20× faster than CUTLASS on 192 MB L2-flushed cold HBM**, and reduces startup VRAM usage by **+888 MiB** (`3,227 → 4,115 MiB` free) by avoiding CUTLASS's decode workspaces across C3–C16 CUDA graphs. Both paths are verified on all 49 FP4 MoE layers on first non-capturing call before CUDA graph capture (`moe.verified=49, moe.tc_verified=49, rejected=0`). See [docs/results.md §14](../../docs/results.md). `ba` and `gate` stay off by default.

## Measured (2026-11-14, same-window A/B, 350 W cap)

| | Stock 3.1.5 | qfuse `moe` |
|---|---:|---:|
| Decode step period, 1 stream, short context | 9.96 ms | 9.56 ms (−4.1%) |
| Decode step period, 1 stream, 250K context | 10.69 ms | 10.34 ms (−3.3%) |
| Decode step period, 2 streams | 12.30 ms | 12.18 ms (−1.0%) |
| Decode step period, 4 streams | 16.16 ms | 16.29 ms (+0.8%) |
| Benchmark, 1 stream, geomean of 4 workloads | 1.000 | 1.048 |
| Benchmark, 2–16 streams, geomean of 28 cases | 1.000 | 1.001 |
| Benchmark, worst single case | | 0.953 |

- **Correctness**: `moe` differs from the FlashInfer CUTLASS runner by a relative L2 of 0.0045 (same W4A4 recipe, different rounding), deterministic across runs. `ba` and `gate` match the stock result to rounding (max relative L2 6e-4).
- **`ba` and `gate` do not help.** The 33 µs BF16 GEMM for `in_proj_ba` looked like an easy target, but it is slow only because it shares memory bandwidth with the `in_proj_qkvz` GEMV running on the other stream. My kernel takes 5.7 µs alone and 34 µs in place, and it slows the GEMV next to it. See [docs/decode-profile.md](../../docs/decode-profile.md).

## Kernels

| Name | Default | What it replaces | Source |
|---|---|---|---|
| `moe` | on | FlashInfer CUTLASS W4A4 expert MoE for 1–`QFUSE_MOE_MAX_T` rows (`8` default, `12` recommended on 512 experts, up to `16`) | `csrc/qf_moe.cu`, from [SSHdotCodes/qwen-3.8-flash-next-pro6000](https://github.com/SSHdotCodes/qwen-3.8-flash-next-pro6000) @ b19f075 (Apache-2.0), with explicit scratch pre-allocation and `MAXT ∈ {8, 16}` templating |
| `ba` | off | BF16 GEMM of `linear_attn.in_proj_ba` | `csrc/qf_gemv.cu` |
| `gate` | off | BF16 GEMM of the MoE router `mlp.gate` | `csrc/qf_gemv.cu` |

## How it loads

Nothing in the image is replaced on disk.

1. `boot/` goes on `PYTHONPATH`. Its `sitecustomize.py` does nothing unless `QFUSE` is `on` or `selftest`.
2. A post-import hook wraps a few functions once their module is imported: `_run_flashinfer_cutlass`, `Qwen3_5GatedDeltaNet._forward_input_proj`, `Qwen2MoeSparseMoeBlock._forward_router_experts`.
3. Each wrapper takes the fused path only for decode-size calls (1–8 rows, expected dtypes and shapes) and calls the original otherwise. Prefill and 3+ streams are untouched.
4. Every layer is compared once against the original result, outside CUDA-graph capture, before it turns fast. A layer that fails the comparison stays on the original path.

## Upgrade contract

Each wrapper is tied to a SHA-256 of the source it replaces (`qfuse/contracts.json`, with the source text in `qfuse/snapshots/`). At start-up a mismatch leaves that kernel off and serving is stock, so an upgrade cannot break serving; the worst case is no speed-up.

On a new Pennyroyal image:

```bash
docker run --rm -v $PWD/extras/qfuse:/opt/qfuse --entrypoint /opt/pennyroyal/.venv/bin/python <image> /opt/qfuse/csrc/build.py
```

```bash
docker run --rm -v $PWD/extras/qfuse:/opt/qfuse --entrypoint /opt/pennyroyal/.venv/bin/python <image> /opt/qfuse/tools/check.py
```

`check.py` prints `OK` or `CHANGED` per target, with a diff against the snapshot. If everything is `OK`, nothing needs to change. After reviewing a change, `check.py --update` rewrites the contract.

## Run

```bash
docker run ... \
  -v $PWD/extras/qfuse:/opt/qfuse:ro -v /some/writable/dir:/qfuse-out \
  -e PYTHONPATH=/opt/qfuse/boot -e QFUSE=on \
  <image> ...
```

| Variable | Values |
|---|---|
| `QFUSE` | `off` (default), `on`, `selftest` (always return the original result; run the fused path beside it outside graph capture and record the error; use with `--disable-cuda-graph`) |
| `QFUSE_KERNELS` | comma list of `moe`, `ba`, `gate`; default `moe` |
| `QFUSE_MOE_MAX_T` | max decode rows handled by `qf_moe.cu` (`8`–`16`, default `8`). Keep `8` when `QFUSE_MOE_TC=1` (covers C1–C2); set `12` if running without `qf_moe_tc` |
| `QFUSE_MOE_TC` | `1` (default) enables `qf_moe_tc.cu` (SM120 native FP4 Tensor-Core grouped MoE, bit-exact to CUTLASS) for `QFUSE_MOE_TC_MIN_T..QFUSE_MOE_TC_MAX_T` |
| `QFUSE_MOE_TC_MIN_T` / `QFUSE_MOE_TC_MAX_T` | token range for `qf_moe_tc.cu` (default `9`..`64`, covering C3–C16 with NEXTN 4-token verify) |
| `QFUSE_MOE_SPLIT` | `1` splits prefill-sized MoE calls (`>MAX_T` rows) into `MAX_T`-row `qf_moe` slices with a 4-vs-`MAX_T`-row bit-exact self-check; for offline KLD measurement only, never enable in serving |
| `QFUSE_OUT` | directory for `qfuse.log` and `state-<pid>.json` (counters, contract results, selftest statistics) |
| `QFUSE_STRICT` | `1` raises on a contract mismatch instead of disabling the kernel |

`tools/gpu_unit.py` is a few-second GPU test of the GEMV kernel against an exact reference.

## Limits

- Built and tested on Pennyroyal 3.1.5 and 3.1.7, SM120, with the OrcaRouter NVFP4 checkpoint (hidden 2560, 512 experts, top-10). `check.py` passes with zero contract changes between 3.1.5 and 3.1.7.
- `moe` keeps one shared scratch buffer, so it assumes decode batches are launched one at a time, which is how the scheduler runs them.
- `moe` changes logits at rounding level (relative L2 `0.0045` vs. FlashInfer CUTLASS); 24-doc KLD against an unquantized W4A16/BF16 reference (`0.0377 -> 0.0361`, paired diff `−0.0017 ± 0.0022`) and 24-window paired NLL at 8K/32K/128K showed no significant regression (see [docs/results.md §11](../../docs/results.md)).
