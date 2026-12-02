// Modified for qfuse D2 (2026-12-01): templated MAXT in {8, 16} to extend decode-size NVFP4 W4A4 MoE
// from C1/C2 (T<=8) through C3/C4 (T=9..16), keeping T<=8 bit-identical to MAXT=8.
// Original: SSHdotCodes/qwen-3.8-flash-next-pro6000 serve/qwenfast/qf_moe.cu @ b19f075 (Apache-2.0).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace {

constexpr int H = 2560, I = 640, TOPK = 10;
constexpr int MAXT_CAP = 16;
constexpr int HB = H / 16, IB = I / 16;          // 160, 40 scale blocks per row
constexpr int HQ = HB / 4, IQ = IB / 4;          // 40, 10 quads (64 elements) per row
constexpr int W13_ROWS = 2 * I;                  // [up; gate]

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint8_t to_e4m3(float v, float & back) {
    const __nv_fp8_e4m3 t = __nv_fp8_e4m3(v);
    back = static_cast<float>(t);
    return t.__x;
}

__device__ __forceinline__ float e4m3_to_float(uint32_t code) {
    __nv_fp8_e4m3 t;
    t.__x = (uint8_t) code;
    return static_cast<float>(t);
}

__device__ __forceinline__ uint2 quant16(const float (&v)[16], float gs, float & sf_val) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float sf;
    const uint8_t code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf);
    (void) code;
    const float out_scale = amax != 0.f ? rcp_approx(sf * rcp_approx(gs)) : 0.f;
    sf_val = sf;
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t packed = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float a = v[h * 8 + 2 * p] * out_scale, b = v[h * 8 + 2 * p + 1] * out_scale;
            uint16_t r;
            asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}" : "=h"(r) : "f"(a), "f"(b));
            packed |= (uint32_t) (r & 0xFF) << (8 * p);
        }
        w[h] = packed;
    }
    return make_uint2(w[0], w[1]);
}

__device__ __forceinline__ int2 fp4x8_to_i8(uint32_t q) {
    constexpr uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t s = q >> (16 * i);
        const uint32_t lo = __byte_perm(t0, t1, s);
        const uint32_t hi = __byte_perm(t2, t3, s);
        tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}

__device__ __forceinline__ size_t sf_quad_offset(int row, int quad, int kq) {
    return ((size_t) (row >> 7) * kq + quad) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4;
}

constexpr int G1_THREADS = 128;

__device__ __forceinline__ void quant_x_block(const __nv_bfloat16 * __restrict__ src, float gs, int2 * dst8, float & sf) {
    const uint4 u0 = __ldg(reinterpret_cast<const uint4 *>(src)), u1 = __ldg(reinterpret_cast<const uint4 *>(src) + 1);
    float v[16];
    const __nv_bfloat162 * h0 = reinterpret_cast<const __nv_bfloat162 *>(&u0);
    const __nv_bfloat162 * h1 = reinterpret_cast<const __nv_bfloat162 *>(&u1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(h0[i]), c = __bfloat1622float2(h1[i]);
        v[2 * i] = a.x; v[2 * i + 1] = a.y; v[8 + 2 * i] = c.x; v[8 + 2 * i + 1] = c.y;
    }
    const uint2 q = quant16(v, gs, sf);
    dst8[0] = fp4x8_to_i8(q.x);
    dst8[1] = fp4x8_to_i8(q.y);
}

template <int MAXT>
__global__ void __launch_bounds__(G1_THREADS) moe_gemm1_kernel(
        const __nv_bfloat16 * __restrict__ x, int T, const int * __restrict__ ids,
        const uint8_t * __restrict__ w13, const uint8_t * __restrict__ w13_sf, const float * __restrict__ g1_alpha,
        const float * __restrict__ a1_gs_p, const float * __restrict__ a2_gs_p, int n_experts, int a1_stride, int a2_stride,
        uint32_t * __restrict__ hq, float * __restrict__ hsf) {
    constexpr int MAXSLOT = MAXT * TOPK;
    extern __shared__ int2 s_x[];
    __shared__ int s_ids[MAXSLOT];
    __shared__ unsigned s_mask;
    __shared__ float s_dot[32][MAXT];
    __shared__ float s_act[MAXT][16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = T * TOPK, pos = blockIdx.x / (I / 16), jt = blockIdx.x % (I / 16);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int idx = tid; idx < n; idx += G1_THREADS) s_ids[idx] = ids[idx];
    if (tid == 0) s_mask = 0;
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int e = s_ids[pos];
    if (e < 0 || e >= n_experts) return;
    bool dup = false;
    for (int idx = tid; idx < pos; idx += G1_THREADS) {
        if (s_ids[idx] == e) dup = true;
    }
    if (__syncthreads_or(dup)) return;

    const int r = warp * 8 + (lane >> 2), q0 = lane & 3;
    const int grow = (r < 16 ? 0 : I) + jt * 16 + (r & 15);
    const uint8_t * wrow = w13 + ((size_t) e * W13_ROWS + grow) * (H / 2);
    const uint8_t * sfe = w13_sf + (size_t) e * W13_ROWS * HB;
    uint4 wv[10][2];
    uint32_t sv[10];
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int q = q0 + 4 * i;
        const uint4 * p = reinterpret_cast<const uint4 *>(wrow + q * 32);
        wv[i][0] = __ldcs(p);
        wv[i][1] = __ldcs(p + 1);
        sv[i] = __ldg(reinterpret_cast<const unsigned int *>(sfe + sf_quad_offset(grow, q, HQ)));
    }
    for (int idx = tid; idx < n; idx += G1_THREADS) {
        if (s_ids[idx] == e) atomicOr(&s_mask, 1u << (idx / TOPK));
    }
    __syncthreads();
    const unsigned mask = s_mask;
    const int te = __popc(mask);
    float * s_xsf = reinterpret_cast<float *>(s_x + te * (H / 8));
    const float a1_gs = a1_gs_p[e * a1_stride];
    for (int c = tid; c < te * HB; c += G1_THREADS) {
        const int rk = c / HB, b = c % HB;
        unsigned m = mask;
        for (int k = 0; k < rk; ++k) m &= m - 1;
        const int t = __ffs(m) - 1;
        quant_x_block(x + (size_t) t * H + b * 16, a1_gs, s_x + rk * (H / 8) + b * 2, s_xsf[rk * HB + b]);
    }
    __syncthreads();

    float acc[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) acc[t] = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int q = q0 + 4 * i;
        int2 wi[8];
        const uint32_t * ww = reinterpret_cast<const uint32_t *>(&wv[i][0]);
#pragma unroll
        for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8(ww[k]);
        float wsf[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv[i] >> (8 * b)) & 0xFF);
#pragma unroll
        for (int rk = 0; rk < MAXT; ++rk) {
            if (rk >= te) break;
            float part = 0.f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int s = 0;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int2 xv = s_x[rk * (H / 8) + q * 8 + b * 2 + k];
                    s = __dp4a(wi[b * 2 + k].x, xv.x, s);
                    s = __dp4a(wi[b * 2 + k].y, xv.y, s);
                }
                part = fmaf((float) s, wsf[b] * s_xsf[rk * HB + q * 4 + b], part);
            }
            acc[rk] += part;
        }
    }
    const float alpha = g1_alpha[e] * 0.25f;
#pragma unroll
    for (int rk = 0; rk < MAXT; ++rk) {
        if (rk >= te) break;
        float v = acc[rk];
        v += __shfl_xor_sync(0xffffffff, v, 1);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        if (q0 == 0) s_dot[r][rk] = v * alpha;
    }
    __syncthreads();
    for (int c = tid; c < 16 * te; c += G1_THREADS) {
        const int j = c & 15, rk = c >> 4;
        const float up = __bfloat162float(__float2bfloat16(s_dot[j][rk]));
        const float gate = __bfloat162float(__float2bfloat16(s_dot[16 + j][rk]));
        s_act[rk][j] = __bfloat162float(__float2bfloat16(gate * (1.f / (1.f + __expf(-gate))) * up));
    }
    __syncthreads();
    if (tid < te) {
        const int rk = tid;
        unsigned m = mask;
        for (int k = 0; k < rk; ++k) m &= m - 1;
        const int t = __ffs(m) - 1;
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = s_act[rk][j];
        float sf;
        const uint2 q = quant16(v, a2_gs_p[e * a2_stride], sf);
        const size_t pair = (size_t) pos * MAXT + t;
        hq[pair * (I / 8) + 2 * jt] = q.x;
        hq[pair * (I / 8) + 2 * jt + 1] = q.y;
        hsf[pair * IB + jt] = sf;
    }
}

constexpr int G2_THREADS = 256, G2_ROWS = 128, G2_TILES = H / G2_ROWS;

template <int MAXT>
__global__ void __launch_bounds__(G2_THREADS) moe_gemm2_kernel(
        int T, const int * __restrict__ ids, const float * __restrict__ tw,
        const uint32_t * __restrict__ hq, const float * __restrict__ hsf,
        const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w2_sf, const float * __restrict__ g2_alpha,
        float * __restrict__ part_out, unsigned * __restrict__ done, __nv_bfloat16 * __restrict__ out, int n_experts) {
    constexpr int MAXSLOT = MAXT * TOPK;
    __shared__ int s_ids[MAXSLOT], s_fpos[MAXSLOT];
    __shared__ unsigned s_mask;
    __shared__ float s_w[MAXT];
    __shared__ int2 s_h[MAXT][I / 8];
    __shared__ float s_hsf[MAXT][IB];
    __shared__ bool s_last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = T * TOPK, pos = blockIdx.x / G2_TILES, tile = blockIdx.x % G2_TILES;
    if (tid < n) s_ids[tid] = ids[tid];
    if (tid == 0) s_mask = 0;
    __syncthreads();
    const int e = s_ids[pos];
    if (e < 0 || e >= n_experts) return;
    if (__syncthreads_or(tid < pos && s_ids[tid] == e)) return;

    const int row = warp * 16 + (lane >> 1), q0 = lane & 1;
    const int grow = tile * G2_ROWS + row;
    const uint8_t * wrow = w2 + ((size_t) e * H + grow) * (I / 2);
    const uint8_t * sfe = w2_sf + (size_t) e * H * IB;
    uint4 wv[5][2];
    uint32_t sv[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int q = q0 + 2 * i;
        const uint4 * p = reinterpret_cast<const uint4 *>(wrow + q * 32);
        wv[i][0] = __ldcs(p);
        wv[i][1] = __ldcs(p + 1);
        sv[i] = __ldg(reinterpret_cast<const unsigned int *>(sfe + sf_quad_offset(grow, q, IQ)));
    }
    int fp = -1;
    if (tid < n) {
        const int ej = s_ids[tid];
        if (ej >= 0 && ej < n_experts) {
            fp = tid;
            for (int k = 0; k < tid; ++k)
                if (s_ids[k] == ej) { fp = k; break; }
        }
        s_fpos[tid] = fp;
        if (ej == e) {
            atomicOr(&s_mask, 1u << (tid / TOPK));
            s_w[tid / TOPK] = tw[tid];
        }
    }
    const int n_active = __syncthreads_count(tid < n && fp == tid);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const unsigned mask = s_mask;
    const int te = __popc(mask);
    for (int c = tid; c < te * (I / 8); c += G2_THREADS) {
        const int rk = c / (I / 8), k = c % (I / 8);
        unsigned m = mask;
        for (int j = 0; j < rk; ++j) m &= m - 1;
        const int t = __ffs(m) - 1;
        s_h[rk][k] = fp4x8_to_i8(__ldcg(hq + ((size_t) pos * MAXT + t) * (I / 8) + k));
    }
    for (int c = tid; c < te * IB; c += G2_THREADS) {
        const int rk = c / IB, k = c % IB;
        unsigned m = mask;
        for (int j = 0; j < rk; ++j) m &= m - 1;
        const int t = __ffs(m) - 1;
        s_hsf[rk][k] = __ldcg(hsf + ((size_t) pos * MAXT + t) * IB + k);
    }
    __syncthreads();

    float part[MAXT];
#pragma unroll
    for (int rk = 0; rk < MAXT; ++rk) part[rk] = 0.f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int q = q0 + 2 * i;
        int2 wi[8];
        const uint32_t * ww = reinterpret_cast<const uint32_t *>(&wv[i][0]);
#pragma unroll
        for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8(ww[k]);
        float wsf[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv[i] >> (8 * b)) & 0xFF);
#pragma unroll
        for (int rk = 0; rk < MAXT; ++rk) {
            if (rk >= te) break;
            float p = 0.f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int s = 0;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int2 hv = s_h[rk][q * 8 + b * 2 + k];
                    s = __dp4a(wi[b * 2 + k].x, hv.x, s);
                    s = __dp4a(wi[b * 2 + k].y, hv.y, s);
                }
                p = fmaf((float) s, wsf[b] * s_hsf[rk][q * 4 + b], p);
            }
            part[rk] += p;
        }
    }
    const float alpha = g2_alpha[e] * 0.25f;
    unsigned m = mask;
#pragma unroll
    for (int rk = 0; rk < MAXT; ++rk) {
        if (rk >= te) break;
        const float v = part[rk] + __shfl_xor_sync(0xffffffff, part[rk], 1);
        const int t = __ffs(m) - 1;
        m &= m - 1;
        if (q0 == 0) part_out[((size_t) pos * MAXT + t) * H + grow] = v * alpha * s_w[t];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(done + tile, 1u) == (unsigned) n_active - 1;
    __syncthreads();
    if (s_last) {
        __threadfence();
        for (int c = tid; c < T * (G2_ROWS / 4); c += G2_THREADS) {
            const int t = c / (G2_ROWS / 4), r4 = (c % (G2_ROWS / 4)) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < TOPK; ++k) {
                const int p = s_fpos[t * TOPK + k];
                if (p < 0) continue;
                const float4 a = __ldcg(reinterpret_cast<const float4 *>(part_out + ((size_t) p * MAXT + t) * H + tile * G2_ROWS + r4));
                v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
            }
            __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
            uint2 packed;
            packed.x = *reinterpret_cast<uint32_t *>(&lo);
            packed.y = *reinterpret_cast<uint32_t *>(&hi);
            *reinterpret_cast<uint2 *>(out + (size_t) t * H + tile * G2_ROWS + r4) = packed;
        }
        if (tid == 0) done[tile] = 0;
    }
}

template <int MAXT>
void launch_moe_impl(
        const at::Tensor & x, int T, const at::Tensor & topk_ids, const at::Tensor & topk_w,
        const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
        const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
        const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl,
        at::Tensor & part_out, at::Tensor & done, at::Tensor & out, cudaStream_t s) {
    auto opts = x.options();
    auto hq = at::empty({(int64_t)T * TOPK * MAXT * (I / 8)}, opts.dtype(at::kInt));
    auto hsf = at::empty({(int64_t)T * TOPK * MAXT * IB}, opts.dtype(at::kFloat));
    const int g1_smem = T * ((H / 8) * (int) sizeof(int2) + HB * (int) sizeof(float));
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(moe_gemm1_kernel<MAXT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MAXT * ((H / 8) * (int) sizeof(int2) + HB * (int) sizeof(float)));
        attr_set = true;
    }
    cudaLaunchAttribute lattr[1];
    lattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    lattr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(T * TOPK * (I / 16));
        cfg.blockDim = dim3(G1_THREADS);
        cfg.dynamicSmemBytes = g1_smem;
        cfg.stream = s;
        cfg.attrs = lattr;
        cfg.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_gemm1_kernel<MAXT>, (const __nv_bfloat16 *) x.data_ptr(), T,
                                          (const int *) topk_ids.data_ptr<int>(), (const uint8_t *) w13.data_ptr(),
                                          (const uint8_t *) w13_sf.data_ptr(), (const float *) g1_alpha.data_ptr<float>(),
                                          (const float *) a1_gs.data_ptr<float>(), (const float *) a2_gs.data_ptr<float>(),
                                          (int) w13.size(0), a1_gs.numel() == 1 ? 0 : 1, a2_gs.numel() == 1 ? 0 : 1,
                                          reinterpret_cast<uint32_t *>(hq.data_ptr<int>()), hsf.data_ptr<float>()));
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(T * TOPK * G2_TILES);
    cfg.blockDim = dim3(G2_THREADS);
    cfg.stream = s;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_gemm2_kernel<MAXT>, T, (const int *) topk_ids.data_ptr<int>(),
                                      (const float *) topk_w.data_ptr<float>(),
                                      reinterpret_cast<const uint32_t *>(hq.data_ptr<int>()), hsf.data_ptr<float>(),
                                      (const uint8_t *) w2.data_ptr(), (const uint8_t *) w2_sf.data_ptr(),
                                      (const float *) g2_alpha.data_ptr<float>(), part_out.data_ptr<float>(),
                                      reinterpret_cast<unsigned *>(done.data_ptr<int>()),
                                      (__nv_bfloat16 *) out.data_ptr(), (int) w13.size(0)));
}

}  // namespace

static at::Tensor g_part_out, g_done;
static int g_maxt_alloc = 0;

bool nvfp4_moe_prealloc(const at::Tensor & like, int max_t) {
    max_t = (max_t <= 8) ? 8 : MAXT_CAP;
    if (g_part_out.defined() && g_part_out.device() == like.device() && g_maxt_alloc >= max_t) return false;
    auto opts = like.options();
    g_part_out = at::empty({(int64_t) max_t * TOPK * max_t * H}, opts.dtype(at::kFloat));
    g_done = at::zeros({G2_TILES}, opts.dtype(at::kInt));
    g_maxt_alloc = max_t;
    return true;
}

at::Tensor nvfp4_moe_decode(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                            const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                            const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                            const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl) {
    const int T = x.size(0);
    TORCH_CHECK(T >= 1 && T <= MAXT_CAP && x.size(1) == H && x.scalar_type() == at::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.size(0) == T && topk_ids.size(1) == TOPK && topk_ids.is_contiguous());
    TORCH_CHECK(topk_w.scalar_type() == at::kFloat && topk_w.is_contiguous());
    TORCH_CHECK(w13.size(1) == W13_ROWS && w13.size(2) == H / 2 && w2.size(1) == H && w2.size(2) == I / 2);
    TORCH_CHECK(w13_sf.numel() == w13.size(0) * W13_ROWS * HB && w2_sf.numel() == w2.size(0) * H * IB);
    TORCH_CHECK(w13.size(0) == w2.size(0) && g1_alpha.numel() == w13.size(0) && g2_alpha.numel() == w13.size(0));
    TORCH_CHECK(a1_gs.scalar_type() == at::kFloat && a2_gs.scalar_type() == at::kFloat && (a1_gs.numel() == 1 || a1_gs.numel() == w13.size(0)) && (a2_gs.numel() == 1 || a2_gs.numel() == w13.size(0)));
    TORCH_CHECK(g_part_out.defined() && g_part_out.device() == x.device() && g_maxt_alloc >= T, "nvfp4_moe_prealloc() insufficient or not called");
    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    auto out = at::empty({T, H}, x.options());
    if (T <= 8) {
        launch_moe_impl<8>(x, T, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, pdl, g_part_out, g_done, out, s);
    } else {
        launch_moe_impl<16>(x, T, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, pdl, g_part_out, g_done, out, s);
    }
    return out;
}
