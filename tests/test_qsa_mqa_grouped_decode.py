"""Track A0 (v2 zero-copy + CUDA graph replay):
Zero-copy 4-row grouped QSA decode MQA kernel reading Q[num_groups, group_rows, heads_in, head_dim]
and PageTable[num_groups * group_rows, max_pages] directly — ZERO Python .contiguous() copies!
Also measures CUDA-graph replay latency and optional skip-fill (torch.empty when mc_topk/fast_topk
bounds every row by compressed_lengths).
"""
import json
import math
import torch
import tilelang
from tilelang import language as T

from sglang.srt.layers.attention.qsa.mqa import tilelang_qsa_mqa_decode


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    }
)
def _tilelang_qsa_mqa_decode_grouped_zc_kernel(
    heads_in: int = 8,
    score_heads: int = 4,
    group_rows: int = 4,
    head_dim: int = 128,
    page_size: int = 64,
    groups_per_cta: int = 1,
    num_stages: int = 3,
    threads: int = 128,
):
    GROUP = 64
    assert GROUP % page_size == 0
    assert (group_rows * score_heads) % 8 == 0
    sub_pages = GROUP // page_size
    total_q_cols = group_rows * score_heads

    num_groups = T.dynamic("num_groups")
    pages = T.dynamic("pages")
    max_pages = T.dynamic("max_pages")
    max_model_len = T.dynamic("max_model_len")

    @T.prim_func
    def kernel(
        Q: T.Tensor([num_groups * group_rows, heads_in, head_dim], T.bfloat16),  # type: ignore
        KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
        PageTable: T.Tensor([num_groups * group_rows, max_pages], T.int32),  # type: ignore
        ContextLens: T.Tensor([num_groups * group_rows], T.int32),  # type: ignore
        Logits: T.Tensor([num_groups * group_rows, max_model_len], T.float32),  # type: ignore
        Scale: T.float32,
    ):
        with T.Kernel(
            num_groups,
            T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
            threads=threads,
        ) as (bx, group_block):
            q_shared = T.alloc_shared([total_q_cols, head_dim], T.bfloat16)
            k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
            scores = T.alloc_fragment([GROUP, total_q_cols], T.float32)
            scores_3d = T.reshape(scores, (GROUP, group_rows, score_heads))
            reduced = T.alloc_fragment([GROUP, group_rows], T.float32)

            row_base = bx * group_rows
            for r in T.serial(group_rows):
                T.copy(
                    Q[row_base + r, 0:score_heads, :],
                    q_shared[r * score_heads : (r + 1) * score_heads, :],
                )

            max_ctx = T.alloc_var(T.int32)
            max_ctx = 0
            for r in T.serial(group_rows):
                max_ctx = T.max(max_ctx, ContextLens[row_base + r])

            pt_row = row_base + group_rows - 1
            for gi in T.Pipelined(groups_per_cta, num_stages=num_stages):
                group = group_block * groups_per_cta + gi
                if group * GROUP < max_ctx:
                    for sp in range(sub_pages):
                        if (group * sub_pages + sp) * page_size < max_ctx:
                            T.copy(
                                KCache[
                                    PageTable[pt_row, group * sub_pages + sp],
                                    :,
                                    0,
                                    :,
                                ],
                                k_shared[sp * page_size : (sp + 1) * page_size, :],
                            )
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for token, r, h in T.Parallel(GROUP, group_rows, score_heads):
                        scores_3d[token, r, h] = T.max(scores_3d[token, r, h], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for token, r in T.Parallel(GROUP, group_rows):
                        position = group * GROUP + token
                        if position < ContextLens[row_base + r]:
                            Logits[row_base + r, position] = reduced[token, r] / Scale

    return kernel


def run_grouped_zc(q, k_cache, page_table, context_lens, max_model_len, fill_inf=True):
    batch, heads_in, head_dim = q.shape
    page_size = int(k_cache.shape[1])
    if fill_inf:
        logits = torch.full((batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device)
    else:
        logits = torch.empty((batch, max_model_len), dtype=torch.float32, device=q.device)
    _tilelang_qsa_mqa_decode_grouped_zc_kernel(
        heads_in=heads_in,
        score_heads=4,
        group_rows=4,
        head_dim=head_dim,
        page_size=page_size,
        groups_per_cta=1,
    )(q, k_cache, page_table, context_lens, logits, float(math.sqrt(head_dim)))
    return logits


def bench_graph(fn, iters=50):
    # Warmup
    for _ in range(5):
        _ = fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _ = fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


dev = torch.device("cuda:0")
torch.manual_seed(0)
num_phys_pages = 2048
page_size = 64
head_dim = 128
k_cache = torch.randn(num_phys_pages, page_size, 1, head_dim, device=dev, dtype=torch.bfloat16)

# Parity check
qb = torch.zeros(16, 8, head_dim, device=dev, dtype=torch.bfloat16)
qb[:, :4, :] = torch.randn(16, 4, head_dim, device=dev, dtype=torch.bfloat16)
ptb = torch.randint(0, num_phys_pages, (4, 8), device=dev, dtype=torch.int32).repeat_interleave(4, dim=0).contiguous()
clb = torch.tensor([63, 63, 64, 64, 127, 128, 128, 128, 3, 3, 3, 3, 0, 0, 0, 0], device=dev, dtype=torch.int32)
ref = tilelang_qsa_mqa_decode(qb, k_cache, ptb, clb, 512)
out = run_grouped_zc(qb, k_cache, ptb, clb, 512, fill_inf=True)
bitwise_eq = bool(torch.equal(ref, out))

res = {}
for full_ctx in (8192, 65536, 262144, 524288):
    comp_len = full_ctx // 4
    n_pages = (comp_len + page_size - 1) // page_size
    mml = n_pages * page_size
    for conc in (1, 4, 8, 16):
        b = conc * 4
        q = torch.zeros(b, 8, head_dim, device=dev, dtype=torch.bfloat16)
        q[:, :4, :] = torch.randn(b, 4, head_dim, device=dev, dtype=torch.bfloat16)
        pt = torch.randint(0, num_phys_pages, (conc, n_pages), device=dev, dtype=torch.int32).repeat_interleave(4, dim=0).contiguous()
        cl = torch.full((b,), comp_len, device=dev, dtype=torch.int32)

        t_base = bench_graph(lambda: tilelang_qsa_mqa_decode(q, k_cache, pt, cl, mml))
        t_zc_fill = bench_graph(lambda: run_grouped_zc(q, k_cache, pt, cl, mml, fill_inf=True))
        t_zc_nofill = bench_graph(lambda: run_grouped_zc(q, k_cache, pt, cl, mml, fill_inf=False))
        res[f"ctx{full_ctx//1024}K_C{conc}"] = {
            "base_cg_us": round(t_base, 1),
            "zc_fill_cg_us": round(t_zc_fill, 1),
            "zc_nofill_cg_us": round(t_zc_nofill, 1),
            "speedup_fill_x": round(t_base / t_zc_fill, 2),
            "speedup_nofill_x": round(t_base / t_zc_nofill, 2),
            "save_12L_nofill_ms": round((t_base - t_zc_nofill) * 12 / 1000.0, 3),
        }
        del q, pt, cl
        torch.cuda.empty_cache()

print("A0_ZEROCOPY_CUDAGRAPH", json.dumps({"bitwise_equal": bitwise_eq, "bench": res}, indent=2))
