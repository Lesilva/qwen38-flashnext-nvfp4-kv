// qfuse Track M1 (2026-12-02): SM120 Native Block-Scaled FP4 Tensor-Core Low-M MoE (T=1..64, E<=512, H=2560, I=640, top_k=10).
// Adapted from NVIDIA SGLang PR #53370 (inkling2/moe_lowm_sm120.cuh, Apache-2.0) for standard ModelOpt NVFP4:
//   - Hardware mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 (100.0% bit-exact to FlashInfer CUTLASS)
//   - Single-CTA O(1) tile_desc precomputation (eliminates binary search + prefix scan in GEMM1/GEMM2)
//   - kMaxRows=8, 8 warps (kTileM=128), kUnrollK=3, ld.global.nc.L1::no_allocate.L2::256B, PDL-chained 6-kernel pipeline
//   - Row-major contiguous activation scales (~100 KB vs 10.5 MB swizzled); total persistent workspace ~6.0 MiB.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

constexpr int32_t H = 2560;
constexpr int32_t I = 640;
constexpr int32_t W13_ROWS = 2 * I;  // 1280 = [up; gate]
constexpr int32_t TOPK = 10;
constexpr int32_t MAX_EXPERTS = 512;
constexpr int32_t MAX_T = 64;
constexpr int32_t MAX_ROWS = MAX_T * TOPK;  // 640

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint8_t to_e4m3(float v, float& back) {
    const __nv_fp8_e4m3 t = __nv_fp8_e4m3(v);
    back = static_cast<float>(t);
    return t.__x;
}

__device__ __forceinline__ uint4 ld_w_l2(void const* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_sf_nc(void const* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void transpose_4x4(
        uint4 v, int32_t tid_g, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    int32_t const odd = tid_g & 1;
    uint32_t const p0 = __shfl_xor_sync(0xFFFFFFFFu, odd ? v.x : v.y, 1);
    uint32_t const p1 = __shfl_xor_sync(0xFFFFFFFFu, odd ? v.z : v.w, 1);
    uint32_t const u0 = odd ? p0 : v.x;
    uint32_t const u1 = odd ? v.y : p0;
    uint32_t const u2 = odd ? p1 : v.z;
    uint32_t const u3 = odd ? v.w : p1;
    int32_t const hi = (tid_g >> 1) & 1;
    uint32_t const q0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u0 : u2, 2);
    uint32_t const q1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u1 : u3, 2);
    r0 = hi ? q0 : u0;
    r1 = hi ? q1 : u1;
    r2 = hi ? u2 : q0;
    r3 = hi ? u3 : q1;
}

__device__ __forceinline__ void nvfp4_mma_m16n8k64(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t const zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(zero), "h"(zero),
          "r"(sfb), "h"(zero), "h"(zero));
#endif
}

__device__ __forceinline__ uint2 quant16_u8(const float (&v)[16], float gs, uint8_t& sf_code) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float sf_val;
    sf_code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
    const float out_scale = (amax != 0.f && sf_val != 0.f) ? rcp_approx(sf_val * rcp_approx(gs)) : 0.f;
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t packed = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float a = v[h * 8 + 2 * p] * out_scale;
            const float b = v[h * 8 + 2 * p + 1] * out_scale;
            uint16_t r;
            asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}"
                : "=h"(r) : "f"(a), "f"(b));
            packed |= (uint32_t)(r & 0xFF) << (8 * p);
        }
        w[h] = packed;
    }
    return make_uint2(w[0], w[1]);
}

__global__ void __launch_bounds__(512) route_meta_o1_tc_kernel(
        int32_t const* __restrict__ topk_ids,
        int32_t* __restrict__ offsets,
        int32_t* __restrict__ src2dst,
        int32_t* __restrict__ dst_token,
        int32_t* __restrict__ dst_expert,
        uint32_t* __restrict__ tile_desc,
        int32_t* __restrict__ total_ntiles_p,
        int32_t n_slots,
        int32_t n_experts) {
    __shared__ int32_t s_cnt[MAX_EXPERTS];
    __shared__ int32_t s_warp_sum[16];
    __shared__ int32_t s_nt_warp_sum[16];

    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;

    s_cnt[tid] = 0;
    __syncthreads();
    pdl_wait();

    for (int32_t p = tid; p < n_slots; p += 512) {
        int32_t const e = topk_ids[p];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(n_experts)) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    int32_t const my_cnt = (tid < n_experts) ? s_cnt[tid] : 0;
    int32_t const my_nt = (my_cnt + 7) >> 3;

    int32_t val = my_cnt;
    int32_t nt_val = my_nt;
#pragma unroll
    for (int32_t s = 1; s < 32; s <<= 1) {
        int32_t const y = __shfl_up_sync(0xFFFFFFFFu, val, s);
        int32_t const ny = __shfl_up_sync(0xFFFFFFFFu, nt_val, s);
        if (lane >= s) { val += y; nt_val += ny; }
    }
    if (lane == 31) {
        s_warp_sum[warp] = val;
        s_nt_warp_sum[warp] = nt_val;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t wv = (lane < 16) ? s_warp_sum[lane] : 0;
        int32_t nwv = (lane < 16) ? s_nt_warp_sum[lane] : 0;
#pragma unroll
        for (int32_t s = 1; s < 16; s <<= 1) {
            int32_t const y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
            int32_t const ny = __shfl_up_sync(0xFFFFFFFFu, nwv, s);
            if (lane >= s) { wv += y; nwv += ny; }
        }
        if (lane < 16) {
            s_warp_sum[lane] = wv;
            s_nt_warp_sum[lane] = nwv;
        }
    }
    __syncthreads();

    int32_t const base = (warp > 0) ? s_warp_sum[warp - 1] : 0;
    int32_t const excl = base + val - my_cnt;
    int32_t const nt_base = (warp > 0) ? s_nt_warp_sum[warp - 1] : 0;
    int32_t const nt_excl = nt_base + nt_val - my_nt;

    if (tid < n_experts) offsets[tid] = excl;
    if (tid == n_experts - 1) {
        offsets[n_experts] = base + val;
        total_ntiles_p[0] = nt_base + nt_val;
    }
    for (int32_t lt = 0; lt < my_nt; ++lt) {
        int32_t const r_start = excl + lt * 8;
        int32_t const r_cnt = min(8, my_cnt - lt * 8);
        tile_desc[nt_excl + lt] = (static_cast<uint32_t>(tid) << 14) |
                                  (static_cast<uint32_t>(r_start) << 4) |
                                  static_cast<uint32_t>(r_cnt);
    }

    s_cnt[tid] = excl;
    __syncthreads();

    for (int32_t p = tid; p < n_slots; p += 512) {
        int32_t const e = topk_ids[p];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(n_experts)) {
            int32_t const dst = atomicAdd(&s_cnt[e], 1);
            src2dst[p] = dst;
            dst_token[dst] = p / TOPK;
            dst_expert[dst] = e;
        } else {
            src2dst[p] = -1;
        }
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(160) quant_act1_tc_kernel(
        __nv_bfloat16 const* __restrict__ x,
        int32_t const* __restrict__ offsets,
        int32_t const* __restrict__ dst_token,
        int32_t const* __restrict__ dst_expert,
        float const* __restrict__ a1_gs,
        int32_t a1_stride,
        int32_t n_experts,
        uint8_t* __restrict__ act_q,
        uint8_t* __restrict__ act_sf) {
    pdl_wait();
    int32_t const r = blockIdx.x;
    if (r >= offsets[n_experts]) {
        pdl_trigger();
        return;
    }
    int32_t const b = threadIdx.x;
    int32_t const t = dst_token[r];
    int32_t const e = dst_expert[r];
    float const gs = a1_gs[e * a1_stride];

    __nv_bfloat16 const* src = x + static_cast<int64_t>(t) * H + b * 16;
    uint4 const u0 = __ldg(reinterpret_cast<uint4 const*>(src));
    uint4 const u1 = __ldg(reinterpret_cast<uint4 const*>(src) + 1);
    __nv_bfloat162 const* h0 = reinterpret_cast<__nv_bfloat162 const*>(&u0);
    __nv_bfloat162 const* h1 = reinterpret_cast<__nv_bfloat162 const*>(&u1);
    float v[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 const a = __bfloat1622float2(h0[i]);
        float2 const c = __bfloat1622float2(h1[i]);
        v[2 * i] = a.x; v[2 * i + 1] = a.y;
        v[8 + 2 * i] = c.x; v[8 + 2 * i + 1] = c.y;
    }
    uint8_t sf_code;
    uint2 const q = quant16_u8(v, gs, sf_code);
    *reinterpret_cast<uint2*>(act_q + static_cast<int64_t>(r) * (H / 2) + b * 8) = q;
    uint32_t const s0 = static_cast<uint32_t>(sf_code);
    uint32_t const s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    uint32_t const s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    uint32_t const s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if ((b & 3) == 0) {
        uint32_t const s4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        *reinterpret_cast<uint32_t*>(act_sf + static_cast<int64_t>(r) * (H / 16) + b) = s4;
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256, 2) nvfp4_gemm_tc_8w_kernel(
        uint8_t const* __restrict__ A_acts,
        uint8_t const* __restrict__ B_weights,
        uint8_t const* __restrict__ SFA_rowmajor,
        uint8_t const* __restrict__ SFB_swizzled,
        __nv_bfloat16* __restrict__ D_out,
        uint32_t const* __restrict__ tile_desc,
        int32_t const* __restrict__ total_ntiles_p,
        float const* __restrict__ g_alpha,
        int32_t n,
        int32_t k) {
    constexpr int32_t kTileM = 128;
    constexpr int32_t kThreads = 256;
    constexpr int32_t kUnrollK = 3;

    __shared__ alignas(16) __nv_bfloat16 s_out[8][kTileM + 8];

    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const grp = lane >> 2;
    int32_t const tid_g = lane & 3;
    bool const load_sfa = (tid_g < 2);

    pdl_wait();

    int32_t const total_ntiles = total_ntiles_p[0];
    int32_t const m_tiles_per_n = n / kTileM;
    int32_t const total_tiles = total_ntiles * m_tiles_per_n;
    int32_t const k_bytes = k >> 1;
    int32_t const sf_n = ((n + 127) >> 7) << 7;
    int32_t const sf_k = k >> 4;
    int32_t const sf_k_div4 = sf_k >> 2;
    int32_t const num_k128 = k >> 7;

    for (int32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int32_t const ntile_global = tile_id / m_tiles_per_n;
        int32_t const m_tile = tile_id - ntile_global * m_tiles_per_n;

        uint32_t const desc = __ldg(tile_desc + ntile_global);
        int32_t const rows_this_tile = static_cast<int32_t>(desc & 0xFu);
        int32_t const row_start_global = static_cast<int32_t>((desc >> 4) & 0x3FFu);
        int32_t const e = static_cast<int32_t>(desc >> 14);
        int32_t const m_base = m_tile * kTileM + warp * 16;

        uint8_t const* W_e = B_weights + static_cast<int64_t>(e) * n * k_bytes;
        uint8_t const* SFW_e = SFB_swizzled + static_cast<int64_t>(e) * sf_n * sf_k;

        uint8_t const* W_row0 = W_e + static_cast<int64_t>(m_base + grp) * k_bytes + tid_g * 16;
        uint8_t const* W_row1 = W_e + static_cast<int64_t>(m_base + grp + 8) * k_bytes + tid_g * 16;
        int32_t const sf_r = m_base + grp + (lane & 1) * 8;
        int64_t const sfa_base =
            (static_cast<int64_t>(sf_r >> 7) * sf_k_div4) * 512 + (sf_r & 31) * 16 + ((sf_r >> 5) & 3) * 4;

        bool const b0_valid = (grp < rows_this_tile);
        int32_t const b0_global = row_start_global + (b0_valid ? grp : 0);
        uint8_t const* B0_ptr = A_acts + static_cast<int64_t>(b0_global) * k_bytes + tid_g * 16;
        uint32_t const* SFB0_u32 = reinterpret_cast<uint32_t const*>(SFA_rowmajor + static_cast<int64_t>(b0_global) * sf_k);

        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

        int32_t ks = 0;
        for (; ks + kUnrollK <= num_k128; ks += kUnrollK) {
            uint4 w0_buf[kUnrollK], w1_buf[kUnrollK], b0_buf[kUnrollK];
            uint32_t sfa0_buf[kUnrollK], sfa1_buf[kUnrollK];
            uint32_t sfb0_0_buf[kUnrollK], sfb0_1_buf[kUnrollK];

#pragma unroll
            for (int32_t u = 0; u < kUnrollK; ++u) {
                int32_t const kb = (ks + u) * 64;
                int32_t const blk = (ks + u) * 2;
                w0_buf[u] = ld_w_l2(W_row0 + kb);
                w1_buf[u] = ld_w_l2(W_row1 + kb);
                sfa0_buf[u] = load_sfa ? ld_sf_nc(SFW_e + sfa_base + static_cast<int64_t>(blk) * 512) : 0u;
                sfa1_buf[u] = load_sfa ? ld_sf_nc(SFW_e + sfa_base + static_cast<int64_t>(blk + 1) * 512) : 0u;
                b0_buf[u] = b0_valid ? __ldg(reinterpret_cast<uint4 const*>(B0_ptr + kb)) : make_uint4(0, 0, 0, 0);
                sfb0_0_buf[u] = b0_valid ? ld_sf_nc(SFB0_u32 + blk) : 0u;
                sfb0_1_buf[u] = b0_valid ? ld_sf_nc(SFB0_u32 + blk + 1) : 0u;
            }

#pragma unroll
            for (int32_t u = 0; u < kUnrollK; ++u) {
                uint32_t const sfa0 = __shfl_sync(0xFFFFFFFFu, sfa0_buf[u], (lane & ~2));
                uint32_t const sfa1 = __shfl_sync(0xFFFFFFFFu, sfa1_buf[u], (lane & ~2));
                uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1, b0_0, b1_0, b0_1, b1_1;
                transpose_4x4(w0_buf[u], tid_g, a0_0, a2_0, a0_1, a2_1);
                transpose_4x4(w1_buf[u], tid_g, a1_0, a3_0, a1_1, a3_1);
                transpose_4x4(b0_buf[u], tid_g, b0_0, b1_0, b0_1, b1_1);
                nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0_0_buf[u]);
                nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sfb0_1_buf[u]);
            }
        }
        for (; ks < num_k128; ++ks) {
            int32_t const kb = ks * 64;
            int32_t const blk = ks * 2;
            uint4 const w0 = ld_w_l2(W_row0 + kb);
            uint4 const w1 = ld_w_l2(W_row1 + kb);
            uint32_t const sfa0_r = load_sfa ? ld_sf_nc(SFW_e + sfa_base + static_cast<int64_t>(blk) * 512) : 0u;
            uint32_t const sfa1_r = load_sfa ? ld_sf_nc(SFW_e + sfa_base + static_cast<int64_t>(blk + 1) * 512) : 0u;
            uint32_t const sfa0 = __shfl_sync(0xFFFFFFFFu, sfa0_r, (lane & ~2));
            uint32_t const sfa1 = __shfl_sync(0xFFFFFFFFu, sfa1_r, (lane & ~2));
            uint4 const b0 = b0_valid ? __ldg(reinterpret_cast<uint4 const*>(B0_ptr + kb)) : make_uint4(0, 0, 0, 0);
            uint32_t const sfb0_0 = b0_valid ? ld_sf_nc(SFB0_u32 + blk) : 0u;
            uint32_t const sfb0_1 = b0_valid ? ld_sf_nc(SFB0_u32 + blk + 1) : 0u;
            uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1, b0_0, b1_0, b0_1, b1_1;
            transpose_4x4(w0, tid_g, a0_0, a2_0, a0_1, a2_1);
            transpose_4x4(w1, tid_g, a1_0, a3_0, a1_1, a3_1);
            transpose_4x4(b0, tid_g, b0_0, b1_0, b0_1, b1_1);
            nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0_0);
            nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sfb0_1);
        }

        float const alpha = __ldg(g_alpha + e);
        int32_t const n0 = tid_g * 2;
        int32_t const n1 = tid_g * 2 + 1;
        if (n0 < rows_this_tile) {
            s_out[n0][warp * 16 + grp] = __float2bfloat16_rn(d0 * alpha);
            s_out[n0][warp * 16 + grp + 8] = __float2bfloat16_rn(d2 * alpha);
        }
        if (n1 < rows_this_tile) {
            s_out[n1][warp * 16 + grp] = __float2bfloat16_rn(d1 * alpha);
            s_out[n1][warp * 16 + grp + 8] = __float2bfloat16_rn(d3 * alpha);
        }
        __syncthreads();

        constexpr int32_t kU4PerRow = kTileM / 8;  // 16 uint4s = 128 bf16s
        int32_t const total_u4 = rows_this_tile * kU4PerRow;
        for (int32_t idx = tid; idx < total_u4; idx += kThreads) {
            int32_t const r = idx / kU4PerRow;
            int32_t const c = (idx - r * kU4PerRow) * 8;
            *reinterpret_cast<uint4*>(D_out + static_cast<int64_t>(row_start_global + r) * n + m_tile * kTileM + c) =
                *reinterpret_cast<uint4 const*>(&s_out[r][c]);
        }
        __syncthreads();
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(64) swiglu_quant_act2_tc_kernel(
        __nv_bfloat16 const* __restrict__ w13_out,
        int32_t const* __restrict__ offsets,
        int32_t const* __restrict__ dst_expert,
        float const* __restrict__ a2_gs,
        int32_t a2_stride,
        int32_t n_experts,
        uint8_t* __restrict__ act2_q,
        uint8_t* __restrict__ act2_sf) {
    pdl_wait();
    int32_t const r = blockIdx.x;
    if (r >= offsets[n_experts]) {
        pdl_trigger();
        return;
    }
    int32_t const b = threadIdx.x;
    uint8_t sf_code = 0;
    if (b < (I / 16)) {
        int32_t const e = dst_expert[r];
        float const gs = a2_gs[e * a2_stride];
        __nv_bfloat16 const* up_p = w13_out + static_cast<int64_t>(r) * W13_ROWS + b * 16;
        __nv_bfloat16 const* gt_p = up_p + I;
        uint4 const up0 = __ldg(reinterpret_cast<uint4 const*>(up_p));
        uint4 const up1 = __ldg(reinterpret_cast<uint4 const*>(up_p) + 1);
        uint4 const gt0 = __ldg(reinterpret_cast<uint4 const*>(gt_p));
        uint4 const gt1 = __ldg(reinterpret_cast<uint4 const*>(gt_p) + 1);
        __nv_bfloat162 const* uh0 = reinterpret_cast<__nv_bfloat162 const*>(&up0);
        __nv_bfloat162 const* uh1 = reinterpret_cast<__nv_bfloat162 const*>(&up1);
        __nv_bfloat162 const* gh0 = reinterpret_cast<__nv_bfloat162 const*>(&gt0);
        __nv_bfloat162 const* gh1 = reinterpret_cast<__nv_bfloat162 const*>(&gt1);
        float v[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 const u_a = __bfloat1622float2(uh0[i]);
            float2 const g_a = __bfloat1622float2(gh0[i]);
            float2 const u_b = __bfloat1622float2(uh1[i]);
            float2 const g_b = __bfloat1622float2(gh1[i]);
            auto silu_mul = [](float g, float u) {
                return __bfloat162float(__float2bfloat16_rn(g * (1.f / (1.f + __expf(-g))) * u));
            };
            v[2 * i] = silu_mul(g_a.x, u_a.x);
            v[2 * i + 1] = silu_mul(g_a.y, u_a.y);
            v[8 + 2 * i] = silu_mul(g_b.x, u_b.x);
            v[8 + 2 * i + 1] = silu_mul(g_b.y, u_b.y);
        }
        uint2 const q = quant16_u8(v, gs, sf_code);
        *reinterpret_cast<uint2*>(act2_q + static_cast<int64_t>(r) * (I / 2) + b * 8) = q;
    }
    uint32_t const s0 = static_cast<uint32_t>(sf_code);
    uint32_t const s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    uint32_t const s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    uint32_t const s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (b < (I / 16) && (b & 3) == 0) {
        uint32_t const s4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        *reinterpret_cast<uint32_t*>(act2_sf + static_cast<int64_t>(r) * (I / 16) + b) = s4;
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(320) combine_top10_tc_kernel(
        __nv_bfloat16 const* __restrict__ down_bf16,
        int32_t const* __restrict__ src2dst,
        float const* __restrict__ topk_w,
        __nv_bfloat16* __restrict__ out,
        int32_t T,
        int32_t max_rows) {
    int32_t const t = blockIdx.x;
    if (t >= T) return;
    pdl_wait();
    __shared__ int32_t s_dst[TOPK];
    __shared__ float s_w[TOPK];
    if (threadIdx.x < TOPK) {
        s_dst[threadIdx.x] = src2dst[t * TOPK + threadIdx.x];
        s_w[threadIdx.x] = topk_w[t * TOPK + threadIdx.x];
    }
    __syncthreads();

    int32_t const col = threadIdx.x * 8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        int32_t const d = s_dst[k];
        if (static_cast<uint32_t>(d) < static_cast<uint32_t>(max_rows)) {
            float const w = s_w[k];
            uint4 const raw = *reinterpret_cast<uint4 const*>(down_bf16 + static_cast<int64_t>(d) * H + col);
            __nv_bfloat162 const* h2 = reinterpret_cast<__nv_bfloat162 const*>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 const f = __bfloat1622float2(h2[i]);
                acc[2 * i] = fmaf(f.x, w, acc[2 * i]);
                acc[2 * i + 1] = fmaf(f.y, w, acc[2 * i + 1]);
            }
        }
    }
    __nv_bfloat162 out2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out2[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(t) * H + col) = *reinterpret_cast<uint4 const*>(out2);
    pdl_trigger();
}

struct TcWs {
    at::Tensor offsets, src2dst, dst_token, dst_expert, tile_desc, total_ntiles;
    at::Tensor act1_q, act1_sf, w13_out, act2_q, act2_sf, down_out;
    int32_t sm_count = 0;
};
static TcWs g_tc_ws;

template <typename KernelFn, typename... Args>
void launch_pdl(cudaStream_t s, dim3 grid, dim3 block, bool pdl, KernelFn fn, Args... args) {
    cudaLaunchAttribute lattr[1];
    lattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    lattr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = s;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

}  // namespace

bool nvfp4_moe_tc_prealloc(const at::Tensor& like) {
    if (g_tc_ws.offsets.defined() && g_tc_ws.offsets.device() == like.device()) return false;
    const c10::cuda::CUDAGuard guard(like.device());
    auto opts = like.options();
    g_tc_ws.offsets = at::empty({MAX_EXPERTS + 1}, opts.dtype(at::kInt));
    g_tc_ws.src2dst = at::empty({MAX_ROWS}, opts.dtype(at::kInt));
    g_tc_ws.dst_token = at::empty({MAX_ROWS}, opts.dtype(at::kInt));
    g_tc_ws.dst_expert = at::empty({MAX_ROWS}, opts.dtype(at::kInt));
    g_tc_ws.tile_desc = at::empty({MAX_ROWS}, opts.dtype(at::kInt));
    g_tc_ws.total_ntiles = at::empty({1}, opts.dtype(at::kInt));
    g_tc_ws.act1_q = at::empty({MAX_ROWS, H / 2}, opts.dtype(at::kByte));
    g_tc_ws.act1_sf = at::empty({MAX_ROWS, H / 16}, opts.dtype(at::kByte));
    g_tc_ws.w13_out = at::empty({MAX_ROWS, W13_ROWS}, opts.dtype(at::kBFloat16));
    g_tc_ws.act2_q = at::empty({MAX_ROWS, I / 2}, opts.dtype(at::kByte));
    g_tc_ws.act2_sf = at::empty({MAX_ROWS, I / 16}, opts.dtype(at::kByte));
    g_tc_ws.down_out = at::empty({MAX_ROWS, H}, opts.dtype(at::kBFloat16));
    cudaDeviceGetAttribute(&g_tc_ws.sm_count, cudaDevAttrMultiProcessorCount, like.get_device());
    return true;
}

at::Tensor nvfp4_moe_tc_decode(
        const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
        const at::Tensor& w13, const at::Tensor& w13_sf, const at::Tensor& g1_alpha,
        const at::Tensor& a1_gs, const at::Tensor& w2, const at::Tensor& w2_sf,
        const at::Tensor& g2_alpha, const at::Tensor& a2_gs, bool pdl) {
    int32_t const T = x.size(0);
    int32_t const E = w13.size(0);
    int32_t const n_slots = T * TOPK;
    TORCH_CHECK(T >= 1 && T <= MAX_T && x.size(1) == H && x.scalar_type() == at::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.size(0) == T && topk_ids.size(1) == TOPK && topk_ids.is_contiguous());
    TORCH_CHECK(topk_w.scalar_type() == at::kFloat && topk_w.is_contiguous());
    TORCH_CHECK(E >= 1 && E <= MAX_EXPERTS && w13.size(1) == W13_ROWS && w13.size(2) == H / 2 && w2.size(1) == H && w2.size(2) == I / 2);
    TORCH_CHECK(g_tc_ws.offsets.defined() && g_tc_ws.offsets.device() == x.device(), "nvfp4_moe_tc_prealloc() not called");

    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    auto out = at::empty({T, H}, x.options());

    int32_t const a1_stride = (a1_gs.numel() == 1) ? 0 : 1;
    int32_t const a2_stride = (a2_gs.numel() == 1) ? 0 : 1;
    auto td = reinterpret_cast<uint32_t const*>(g_tc_ws.tile_desc.data_ptr<int32_t>());
    auto tn = g_tc_ws.total_ntiles.data_ptr<int32_t>();

    launch_pdl(s, dim3(1), dim3(512), pdl, route_meta_o1_tc_kernel,
               topk_ids.data_ptr<int32_t>(), g_tc_ws.offsets.data_ptr<int32_t>(),
               g_tc_ws.src2dst.data_ptr<int32_t>(), g_tc_ws.dst_token.data_ptr<int32_t>(),
               g_tc_ws.dst_expert.data_ptr<int32_t>(),
               reinterpret_cast<uint32_t*>(g_tc_ws.tile_desc.data_ptr<int32_t>()),
               tn, n_slots, E);

    launch_pdl(s, dim3(n_slots), dim3(160), pdl, quant_act1_tc_kernel,
               reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
               g_tc_ws.offsets.data_ptr<int32_t>(), g_tc_ws.dst_token.data_ptr<int32_t>(),
               g_tc_ws.dst_expert.data_ptr<int32_t>(), a1_gs.data_ptr<float>(), a1_stride, E,
               g_tc_ws.act1_q.data_ptr<uint8_t>(), g_tc_ws.act1_sf.data_ptr<uint8_t>());

    launch_pdl(s, dim3(g_tc_ws.sm_count * 2), dim3(256), pdl, nvfp4_gemm_tc_8w_kernel,
               g_tc_ws.act1_q.data_ptr<uint8_t>(), w13.data_ptr<uint8_t>(),
               g_tc_ws.act1_sf.data_ptr<uint8_t>(), reinterpret_cast<uint8_t const*>(w13_sf.data_ptr()),
               reinterpret_cast<__nv_bfloat16*>(g_tc_ws.w13_out.data_ptr()),
               td, tn, g1_alpha.data_ptr<float>(), W13_ROWS, H);

    launch_pdl(s, dim3(n_slots), dim3(64), pdl, swiglu_quant_act2_tc_kernel,
               reinterpret_cast<__nv_bfloat16 const*>(g_tc_ws.w13_out.data_ptr()),
               g_tc_ws.offsets.data_ptr<int32_t>(), g_tc_ws.dst_expert.data_ptr<int32_t>(),
               a2_gs.data_ptr<float>(), a2_stride, E,
               g_tc_ws.act2_q.data_ptr<uint8_t>(), g_tc_ws.act2_sf.data_ptr<uint8_t>());

    launch_pdl(s, dim3(g_tc_ws.sm_count * 2), dim3(256), pdl, nvfp4_gemm_tc_8w_kernel,
               g_tc_ws.act2_q.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(),
               g_tc_ws.act2_sf.data_ptr<uint8_t>(), reinterpret_cast<uint8_t const*>(w2_sf.data_ptr()),
               reinterpret_cast<__nv_bfloat16*>(g_tc_ws.down_out.data_ptr()),
               td, tn, g2_alpha.data_ptr<float>(), H, I);

    launch_pdl(s, dim3(T), dim3(320), pdl, combine_top10_tc_kernel,
               reinterpret_cast<__nv_bfloat16 const*>(g_tc_ws.down_out.data_ptr()),
               g_tc_ws.src2dst.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, n_slots);

    return out;
}
