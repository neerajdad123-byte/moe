// Decode kernels. Activations fp32, weights as stored (F16 dense, int4 gs64 experts).
#pragma once
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <algorithm>

// g_soft_ck set (graph capture, Engine::try_capture): CK records the first error there instead of exiting
inline cudaError_t* g_soft_ck = nullptr;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { if (g_soft_ck) { if (!*g_soft_ck) *g_soft_ck = e_; break; } \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Block-wide sum; every thread gets the result. blockDim.x multiple of 32, <= 1024.
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float s[32];
    v = warp_sum(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();  // s[] may still be read by a previous call
    if (l == 0) s[w] = v;
    __syncthreads();
    v = l < (blockDim.x >> 5) ? s[l] : 0.f;
    return warp_sum(v);
}

// Block-wide max; every thread gets the result. blockDim.x multiple of 32, <= 1024.
__device__ __forceinline__ float block_max(float v) {
    __shared__ float s[32];
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) s[w] = v;
    __syncthreads();
    v = l < (blockDim.x >> 5) ? s[l] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Set by wait_add_k when the GPU gave up waiting for the host in the whole-step decode graph: the kernels that change
// state the per-layer fallback needs (residual, KV cache, DeltaNet conv ring + state, MoE output, routing signal) then
// return at once for the rest of that graph launch. The host clears it before every step graph launch and fallback.
__device__ int g_skip;

// ---- K1: RMSNorm, Qwen3.5 style: y = x * rsqrt(mean(x^2)+eps) * (1 + w) ----
// One block per row. If `delta` is set, x += delta first (residual add) and x is written back.
__global__ void rmsnorm_k(float* __restrict__ x, const float* __restrict__ delta,
                          const half* __restrict__ w, float* __restrict__ y, int D, float eps) {
    if (g_skip) return;
    float* xr = x + (size_t)blockIdx.x * D;
    const float* dr = delta ? delta + (size_t)blockIdx.x * D : nullptr;
    float* yr = y + (size_t)blockIdx.x * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        if (dr) { v += dr[i]; xr[i] = v; }
        ss += v * v;
    }
    float r = rsqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * r * (1.f + __half2float(w[i]));
}

inline void rmsnorm(float* x, const float* delta, const half* w, float* y, int D, float eps,
                    int rows = 1, cudaStream_t st = 0) {
    rmsnorm_k<<<rows, 256, 0, st>>>(x, delta, w, y, D, eps);
}

// ---- K1b: Qwen4 hyper-connections. G residual streams of width D, normalized per stream. ----
__global__ void rmsnorm_hc_k(const float* __restrict__ x, const half* __restrict__ w, float* __restrict__ y,
                             int G, int D, float eps) {
    if (g_skip) return;
    const int g = blockIdx.x, t = blockIdx.y;
    const float* xr = x + ((size_t)t * G + g) * D;
    float* yr = y + ((size_t)t * G + g) * D;
    const half* wr = w + (size_t)g * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    float r = rsqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * r * (1.f + __half2float(wr[i]));
}
inline void rmsnorm_hc(const float* x, const half* w, float* y, int G, int D, float eps, int T, cudaStream_t st) {
    rmsnorm_hc_k<<<dim3(G, T), 256, 0, st>>>(x, w, y, G, D, eps);
}
__global__ void hc_silu_div_k(float* __restrict__ x, int n, float s) {  // x = silu(x / s)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i] / s; x[i] = v / (1.f + expf(-v)); }
}
__global__ void hc_sigmoid_k(float* __restrict__ x, int n, float s, float inv) {  // x = s * sigmoid(x * inv)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = s / (1.f + expf(-x[i] * inv));
}
__global__ void hc_mix_k(const float* __restrict__ hn, const float* __restrict__ w, float* __restrict__ out, int G, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    const float* b = hn + (size_t)t * G * D;
    const float* wb = w + (size_t)t * G * D;
    float s = 0.f;
    for (int i = 0; i < G; i++) s += wb[i * D + d] * b[i * D + d];
    out[(size_t)t * D + d] = s / G;
}
// One launch for the hc_pre chain's elementwise tail: silu(v/G) of the down part -> hout, and 2*sigmoid(v/G)
// of the G inject columns -> inj. Same float expressions as hc_silu_stride + hc_gather + hc_sigmoid (bitwise equal).
__global__ void hc_gate_silu_k(const float* __restrict__ x, float* __restrict__ hout, float* __restrict__ inj, int G, int dw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, W = dw + G;
    if (i >= W) return;
    const float v = x[(size_t)t * W + i];
    if (i < dw) {
        const float u = v / (float)G;
        hout[(size_t)t * dw + i] = u / (1.f + expf(-u));
    } else inj[(size_t)t * G + (i - dw)] = 2.f / (1.f + expf(-v * (1.f / (float)G)));
}
// hc_mix with the up path's sigmoid gate applied inline (same expression as hc_sigmoid_k(x, 1, 1) + hc_mix_k).
__global__ void hc_mix_sig_k(const float* __restrict__ hn, const float* __restrict__ wraw, float* __restrict__ out, int G, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    const float* b = hn + (size_t)t * G * D;
    const float* wb = wraw + (size_t)t * G * D;
    float s = 0.f;
    for (int i = 0; i < G; i++) s += (1.f / (1.f + expf(-wb[i * D + d]))) * b[i * D + d];
    out[(size_t)t * D + d] = s / G;
}
__global__ void hc_post_k(float* __restrict__ H, const float* __restrict__ o, const float* __restrict__ inj, int G, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    int i = idx / D, d = idx % D;
    if (i >= G) return;
    H[((size_t)t * G + i) * D + d] += inj[(size_t)t * G + i] * o[(size_t)t * D + d];
}
inline void hc_post(float* H, const float* o, const float* inj, int G, int D, int T, cudaStream_t st) {
    hc_post_k<<<dim3((G * D + 255) / 256, T), 256, 0, st>>>(H, o, inj, G, D);
}

// ---- Qwen4 hyper-connection scratch helpers for T-row chunks. The fused down|inject GEMM writes a row of
// 256+G values; these split it: the down part (256) for the up GEMM, the inject part (G) for hc_post. ----
__global__ void hc_silu_stride_k(float* __restrict__ x, int n, int stride, float s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* p = x + (size_t)blockIdx.y * stride + i;
    const float v = *p / s;
    *p = v / (1.f + expf(-v));
}
inline void hc_silu_stride(float* x, int T, int n, int stride, float s, cudaStream_t st) {
    hc_silu_stride_k<<<dim3((n + 255) / 256, T), 256, 0, st>>>(x, n, stride, s);
}
__global__ void hc_gather_k(float* __restrict__ dst, const float* __restrict__ src, int n, int src_stride, int src_off) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[(size_t)blockIdx.y * n + i] = src[(size_t)blockIdx.y * src_stride + src_off + i];
}
inline void hc_gather(float* dst, const float* src, int T, int n, int src_stride, int src_off, cudaStream_t st) {
    hc_gather_k<<<dim3((n + 255) / 256, T), 256, 0, st>>>(dst, src, n, src_stride, src_off);
}
// H[t][g] = rows[t], for every stream g: the round's token embeddings seed all hyper-connection streams.
__global__ void seed_hc_k(float* __restrict__ H, const float* __restrict__ rows, int G, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    H[((size_t)blockIdx.z * G + blockIdx.y) * D + i] = rows[(size_t)blockIdx.z * D + i];
}
inline void seed_hc(float* H, const float* rows, int T, int G, int D, cudaStream_t st) {
    seed_hc_k<<<dim3((D + 255) / 256, G, T), 256, 0, st>>>(H, rows, G, D);
}

// ---- K1c: Qwen4 PLE (layer 1). gate = sqrt(|sum key*query|/sqrt(D)) * sigmoid; value is a single D vector. ----
__global__ void ple_gate_k(const float* __restrict__ key, const float* __restrict__ query, float* __restrict__ gate, int G, int D) {
    const int i = threadIdx.x, t = blockIdx.y;
    if (i >= G) return;
    const float* k = key + ((size_t)t * G + i) * D;
    const float* q = query + ((size_t)t * G + i) * D;
    float s = 0.f;
    for (int d = 0; d < D; d++) s += k[d] * q[d];
    s /= sqrtf((float)D);
    s = sqrtf(fmaxf(fabsf(s), 1e-6f)) * (s < 0 ? -1.f : 1.f);
    gate[t * G + i] = 1.f / (1.f + expf(-s));
}
__global__ void ple_gated_k(const float* __restrict__ gate, const float* __restrict__ val, float* __restrict__ out, int G, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const int i = idx / D, d = idx % D;
    if (i >= G) return;
    out[((size_t)t * G + i) * D + d] = gate[t * G + i] * val[(size_t)t * D + d];
}
// dilated depthwise causal conv (kernel 4, dilation 3) + silu, with a 9-value per-channel state
__global__ void ple_conv_k(const float* __restrict__ g, const half* __restrict__ w, float* __restrict__ st,
                           float* __restrict__ out, int C, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float* s = st + (size_t)ch * 9;
    const half* wc = w + (size_t)ch * 4;
    for (int t = 0; t < T; t++) {
        const float v = g[(size_t)t * C + ch];
        float acc = 0.f;
        for (int k = 0; k < 4; k++) {
            const int off = 3 * k;
            acc += __half2float(wc[k]) * (off == 0 ? v : s[off - 1]);
        }
        for (int j = 8; j > 0; j--) s[j] = s[j - 1];
        s[0] = v;
        out[(size_t)t * C + ch] = acc / (1.f + expf(-acc));
    }
}
__global__ void ple_add_k(float* __restrict__ H, const float* __restrict__ g, const float* __restrict__ c, int G, int D, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (idx >= G * D) return;
    H[(size_t)t * G * D + idx] += g[(size_t)t * G * D + idx] + c[(size_t)t * G * D + idx];
}
__global__ void fill1_k(float* __restrict__ x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = 1.f; }

// ---- K2: dense GEMV, y[O] = W[O,I] (F16 row-major) . x[I] (fp32) ----
// One warp per row, 16-byte loads (8 halves) per lane. Requires I % 256 == 0. blockIdx.y: one of `rows` packed x / y.
template <int WARPS>
__global__ void gemv_f16_k(const half* __restrict__ W, const float* __restrict__ x,
                           float* __restrict__ y, int I, int O) {
    int row = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= O) return;
    x += (size_t)blockIdx.y * I; y += (size_t)blockIdx.y * O;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * I);
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.f;
    for (int c = lane; c < I / 8; c += 32) {
        uint4 u = __ldcs(wr + c);  // weights are streamed once per token: don't pollute L2
        const half2* h = reinterpret_cast<const half2*>(&u);
        float4 a = __ldg(xv + 2 * c), b = __ldg(xv + 2 * c + 1);
        float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]), f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
        acc += f0.x * a.x + f0.y * a.y + f1.x * a.z + f1.y * a.w + f2.x * b.x + f2.y * b.y + f3.x * b.z + f3.y * b.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

inline void gemv_f16(const half* W, const float* x, float* y, int I, int O, cudaStream_t st = 0, int rows = 1) {
    constexpr int WARPS = 8;
    gemv_f16_k<WARPS><<<dim3((O + WARPS - 1) / WARPS, rows), WARPS * 32, 0, st>>>(W, x, y, I, O);
}

// ---- K10: int8 dense GEMV, y[r] = s[r] * (Q[r,:] . x), per-row symmetric scale ----
// R rows per warp (their loads are issued together for memory-level parallelism), 16-byte loads
// (16 int8) per lane. Requires I % 512 == 0. NT vectors at once (x [NT][I], y [NT][O]): the weights are read once
// for all of them (the MTP round's 2 tokens).
template <int WARPS, int R, int NT = 1>
__global__ void gemv_i8_k(const int8_t* __restrict__ Q, const float* __restrict__ s, const float* __restrict__ x,
                          float* __restrict__ y, int I, int O) {
    int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
    if (row0 >= O) return;
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc[NT][R] = {};
#pragma unroll 2
    for (int c = lane; c < I / 16; c += 32) {
        uint4 u[R];
#pragma unroll
        for (int r = 0; r < R; r++) u[r] = row0 + r < O ? __ldcs(reinterpret_cast<const uint4*>(Q + (size_t)(row0 + r) * I) + c) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int t = 0; t < NT; t++) {
                float4 xx = __ldg(xv + (size_t)t * (I / 4) + 4 * c + j);
#pragma unroll
                for (int r = 0; r < R; r++) {
                    uint32_t w = (&u[r].x)[j];
                    acc[t][r] += (float)(int8_t)(w) * xx.x + (float)(int8_t)(w >> 8) * xx.y +
                                 (float)(int8_t)(w >> 16) * xx.z + (float)(int8_t)(w >> 24) * xx.w;
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int r = 0; r < R; r++) {
            float v = warp_sum(acc[t][r]);
            if (lane == 0 && row0 + r < O) y[(size_t)t * O + row0 + r] = v * s[row0 + r];
        }
}

template <int WARPS, int R, int NT = 1>
inline void gemv_i8(const int8_t* q, const float* s, const float* x, float* y, int I, int O, cudaStream_t st = 0) {
    int rows_per_block = WARPS * R;
    gemv_i8_k<WARPS, R, NT><<<(O + rows_per_block - 1) / rows_per_block, WARPS * 32, 0, st>>>(q, s, x, y, I, O);
}

// F16 [O,I] -> int8 [O,I] + f32 scale per row (absmax / 127). One block per row.
__global__ void quantize_rows_i8_k(const half* __restrict__ W, int8_t* __restrict__ Q, float* __restrict__ s, int I) {
    const half* wr = W + (size_t)blockIdx.x * I;
    float m = 0.f;
    for (int i = threadIdx.x; i < I; i += blockDim.x) m = fmaxf(m, fabsf(__half2float(wr[i])));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float red[32];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.f; for (int i = 0; i < (int)blockDim.x / 32; i++) m = fmaxf(m, red[i]);
    float sc = m > 0.f ? m / 127.f : 1.f;
    for (int i = threadIdx.x; i < I; i += blockDim.x)
        Q[(size_t)blockIdx.x * I + i] = (int8_t)__float2int_rn(__half2float(wr[i]) / sc);
    if (threadIdx.x == 0) s[blockIdx.x] = sc;
}

// Research (MOEX_FQ): quantize F16 rows to `bits` per `gs`-group and write the dequantized values back, so a format's
// quality can be measured end to end before it has a kernel. Symmetric: scale = absmax / (2^(bits-1) - 1); asymmetric:
// fp16 scale and zero point over [min, max]. One thread per group.
__global__ void fakequant_rows_k(half* __restrict__ W, int I, int bits, int gs, int asym) {
    half* wr = W + (size_t)blockIdx.x * I;
    for (int g = threadIdx.x; g < I / gs; g += blockDim.x) {
        half* w = wr + g * gs;
        float lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < gs; i++) { const float v = __half2float(w[i]); lo = fminf(lo, v); hi = fmaxf(hi, v); }
        if (asym) {
            const int qm = (1 << bits) - 1;
            const float sc = __half2float(__float2half(hi > lo ? (hi - lo) / qm : 1.f)), z = rintf(-lo / sc);
            for (int i = 0; i < gs; i++) {
                const float q = fminf((float)qm, fmaxf(0.f, rintf(__half2float(w[i]) / sc) + z));
                w[i] = __float2half((q - z) * sc);
            }
        } else {
            const int qm = (1 << (bits - 1)) - 1;
            const float m = fmaxf(-lo, hi), sc = m > 0.f ? m / qm : 1.f;
            for (int i = 0; i < gs; i++)
                w[i] = __float2half(sc * fminf((float)qm, fmaxf((float)-(qm + 1), rintf(__half2float(w[i]) / sc))));
        }
    }
}

// A dense matrix in whichever form it was loaded: F16 (exact), int8 + row scales, or int4 gs64 + group scales
// (the experts' format: low nibble first, s is [O][I/64]).
struct Mat {
    const half* f16 = nullptr;
    const int8_t* q = nullptr;
    const float* s = nullptr;
    const uint8_t* q4 = nullptr;
    const uint8_t *q6 = nullptr, *q6h = nullptr;  // int6 gs64: low 4 bits (q4's nibble layout) and high 2 bits planes
};

template <int WARPS>
__global__ void gemv_q4_k(const uint8_t* __restrict__ Q, const float* __restrict__ s, const float* __restrict__ x,
                          float* __restrict__ y, int I, int O);
inline int persistent_blocks();
template <int WARPS, int NT, bool GX = false>
__global__ void gemv_q6_k(const uint8_t* __restrict__ Q, const uint8_t* __restrict__ Qh, const float* __restrict__ s,
                          const float* __restrict__ x, float* __restrict__ y, int I, int O);
template <int WARPS, int NT>
__global__ void gemv_q4_multi_k(const uint8_t* __restrict__ Q, const float* __restrict__ s,
                                const float* __restrict__ x, float* __restrict__ y, int I, int O);
// x staged in shared memory when NT rows fit in Q6_SMEM (lm_head, 2048 wide: all 8 rows); wider inputs with more rows
// (dn_out, 4096 wide: 6 .. 8 rows would need up to 147 KB) read x from global / L1, measured faster than the int6 GEMM
// there but 1.3x slower than it on lm_head. Each row is summed exactly as the 1-row GEMV. gemv_q6_init() once first.
constexpr int Q6_SMEM = 96 * 1024;
template <int NT>
inline void gemv_q6(const Mat& m, const float* x, float* y, int I, int O, cudaStream_t st) {
    const int sm = NT * (I + I / 8) * 4, nb = std::min(persistent_blocks(), (O + 7) / 8);
    if (sm <= Q6_SMEM) gemv_q6_k<8, NT><<<nb, 256, sm, st>>>(m.q6, m.q6h, m.s, x, y, I, O);
    else gemv_q6_k<8, NT, true><<<nb, 256, 0, st>>>(m.q6, m.q6h, m.s, x, y, I, O);
}
template <int NT> inline void q6_attr() { CK(cudaFuncSetAttribute(gemv_q6_k<8, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q6_SMEM)); }
inline void gemv_q6_init() { q6_attr<1>(); q6_attr<2>(); q6_attr<3>(); q6_attr<4>(); q6_attr<5>(); q6_attr<6>(); q6_attr<7>(); q6_attr<8>(); }
// int4 dense, NT rows at once: same as gemv_q4_k but each weight is read once for all rows. Used by gemm() for the
// MTP round (S = 3..8); without it those rounds fell into the 64-token WMMA tile and ran 3.5x slower.
template <int NT>
inline void gemv_q4_multi(const Mat& m, const float* x, float* y, int I, int O, cudaStream_t st) {
    const int sm = NT * (I + I / 8) * 4, nb = std::min(persistent_blocks(), (O + 7) / 8);
    gemv_q4_multi_k<8, NT><<<nb, 256, sm, st>>>(m.q4, m.s, x, y, I, O);
}
template <int NT> inline void q4_attr() { CK(cudaFuncSetAttribute(gemv_q4_multi_k<8, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q6_SMEM)); }
inline void gemv_q4_init() { q4_attr<3>(); q4_attr<4>(); q4_attr<5>(); q4_attr<6>(); q4_attr<7>(); q4_attr<8>(); }

inline void gemv(const Mat& m, const float* x, float* y, int I, int O, cudaStream_t st = 0) {
    constexpr int WARPS = 8;
    if (m.q4) gemv_q4_k<WARPS><<<std::min(persistent_blocks(), (O + WARPS - 1) / WARPS), WARPS * 32, (I + I / 8) * 4, st>>>(m.q4, m.s, x, y, I, O);
    else if (m.q6) gemv_q6<1>(m, x, y, I, O, st);
    else if (m.q) gemv_i8<WARPS, 1>(m.q, m.s, x, y, I, O, st);
    else gemv_f16(m.f16, x, y, I, O, st);
}

// ---- K12: prefill GEMM, Y[S][O] = X[S][I] . W[O][I]^T (* row scale), on tensor cores ----
// Weights are int8 (exact in fp16: they are integers; the row scale is applied after the fp32 accumulation)
// or F16. Activations are rounded to fp16. Block tile 64 rows x 64 tokens x 32 K, 4 warps of 32x32.
// Requires I % 32 == 0.
template <typename WT, bool Q4 = false>
__global__ void gemm_wmma_k(const WT* __restrict__ W, const float* __restrict__ s, const float* __restrict__ X,
                            float* __restrict__ Y, int S, int I, int O) {
    using namespace nvcuda;
    constexpr int BM = 64, BN = 64, BK = 32, LD = BK + 8;  // +8 halves: no bank conflicts on fragment loads
    __shared__ __align__(32) half As[BM * LD], Bs[BN * LD];
    __shared__ __align__(32) float Cs[4][32 * 32];
    const int o0 = blockIdx.x * BM, s0 = blockIdx.y * BN, warp = threadIdx.x >> 5, wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::fill_fragment(c[i][j], 0.f);
    for (int k0 = 0; k0 < I; k0 += BK) {
        for (int e = threadIdx.x; e < BM * BK; e += blockDim.x) {
            int r = e / BK, k = e % BK, o = o0 + r, t = s0 + r;
            float wv = 0.f;
            if (o < O) {
                if constexpr (Q4) {  // int4 gs64: the group scale goes into the tile (no row scale afterwards)
                    size_t i = (size_t)o * I + k0 + k;
                    int b = reinterpret_cast<const uint8_t*>(W)[i >> 1], v = (i & 1) ? b >> 4 : b & 0xF;
                    wv = (float)(v - ((v & 8) << 1)) * s[(size_t)o * (I / 64) + ((k0 + k) >> 6)];
                } else wv = (float)W[(size_t)o * I + k0 + k];
            }
            As[r * LD + k] = __float2half(wv);
            Bs[r * LD + k] = t < S ? __float2half(X[(size_t)t * I + k0 + k]) : __float2half(0.f);
        }
        __syncthreads();
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b[2];
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], As + (wm + 16 * i) * LD + kk, LD);
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], Bs + (wn + 16 * j) * LD + kk, LD);
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
    float* cs = Cs[warp];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
        wmma::store_matrix_sync(cs + (16 * i) * 32 + 16 * j, c[i][j], 32, wmma::mem_row_major);
    __syncwarp();
    for (int e = threadIdx.x & 31; e < 32 * 32; e += 32) {
        int r = e / 32, n = e % 32, o = o0 + wm + r, t = s0 + wn + n;
        if (o < O && t < S) Y[(size_t)t * O + o] = cs[e] * (s && !Q4 ? s[o] : 1.f);
    }
}

// int8 weights, the common case: block tile 128 weight rows x 128 tokens x 32 K, 8 warps of 32 rows x 64 tokens,
// 16-byte loads, the next K step's loads in flight during the MMAs. Same operands as gemm_wmma_k (fp16, fp32 sums).
// Q6: W is the int6 low plane, Wh the high plane, s the group scales (applied while the tile is dequantized).
template <bool Q6 = false>
__global__ void __launch_bounds__(256) gemm_i8_k(const int8_t* __restrict__ W, const float* __restrict__ s,
                                                 const float* __restrict__ X, float* __restrict__ Y, int S, int I, int O,
                                                 const uint8_t* __restrict__ Wh = nullptr) {
    using namespace nvcuda;
    constexpr int BM = 128, BN = 128, BK = 32, LD = BK + 8;
    __shared__ __align__(32) half As[BM * LD], Bs[BN * LD];
    const int o0 = blockIdx.x * BM, s0 = blockIdx.y * BN, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64;
    const int wr = tid >> 1, wc = (tid & 1) * 16;  // this thread's 16 weights of the tile
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][4];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) wmma::fill_fragment(c[i][j], 0.f);
    uint4 wv; float4 xv[4];
    uint2 lv; uint32_t hv; float sv;  // Q6: 16 low nibbles, 16 x 2 high bits, the group scale
    auto load = [&](int k0) {
        if constexpr (Q6) {
            const bool in = o0 + wr < O;
            const size_t r = (size_t)(o0 + wr), k = (size_t)(k0 + wc);
            lv = in ? *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(W) + r * (I / 2) + k / 2) : make_uint2(0, 0);
            hv = in ? *reinterpret_cast<const uint32_t*>(Wh + r * (I / 4) + k / 4) : 0u;
            sv = in ? s[r * (I / 64) + k / 64] : 0.f;
        } else
        wv = o0 + wr < O ? *reinterpret_cast<const uint4*>(W + (size_t)(o0 + wr) * I + k0 + wc) : make_uint4(0, 0, 0, 0);
        for (int j = 0; j < 4; j++) {
            const int x = tid + 256 * j, r = x >> 3, k = (x & 7) * 4;
            xv[j] = s0 + r < S ? *reinterpret_cast<const float4*>(X + (size_t)(s0 + r) * I + k0 + k) : make_float4(0, 0, 0, 0);
        }
    };
    load(0);
    for (int k0 = 0; k0 < I; k0 += BK) {
        half2* a = reinterpret_cast<half2*>(As + wr * LD + wc);
        if constexpr (Q6) {
            const uint64_t lo = (uint64_t)lv.x | ((uint64_t)lv.y << 32);
            auto w6 = [&](int e) { return (float)((int)(((lo >> (4 * e)) & 15) | (((hv >> (2 * e)) & 3) << 4)) - 32) * sv; };
            for (int i = 0; i < 8; i++) a[i] = __floats2half2_rn(w6(2 * i), w6(2 * i + 1));
        } else {
            const int8_t* b = reinterpret_cast<const int8_t*>(&wv);
            for (int i = 0; i < 8; i++) a[i] = __halves2half2(__int2half_rn(b[2 * i]), __int2half_rn(b[2 * i + 1]));
        }
        for (int j = 0; j < 4; j++) {
            const int x = tid + 256 * j, r = x >> 3, k = (x & 7) * 4;
            half2* bp = reinterpret_cast<half2*>(Bs + r * LD + k);
            bp[0] = __floats2half2_rn(xv[j].x, xv[j].y); bp[1] = __floats2half2_rn(xv[j].z, xv[j].w);
        }
        __syncthreads();
        if (k0 + BK < I) load(k0 + BK);
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[4];
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(fa[i], As + (wm + 16 * i) * LD + kk, LD);
            for (int j = 0; j < 4; j++) wmma::load_matrix_sync(fb[j], Bs + (wn + 16 * j) * LD + kk, LD);
            for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) wmma::mma_sync(c[i][j], fa[i], fb[j], c[i][j]);
        }
        __syncthreads();
    }
    float* cs = reinterpret_cast<float*>(As) + warp * 256;  // the tiles are free now: a 16x16 scratch per warp
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) {
        wmma::store_matrix_sync(cs, c[i][j], 16, wmma::mem_col_major);  // cs[token][row]: lanes along O (coalesced)
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            const int o = o0 + wm + 16 * i + (e & 15), t = s0 + wn + 16 * j + (e >> 4);
            if (o < O && t < S) Y[(size_t)t * O + o] = Q6 ? cs[e] : cs[e] * s[o];
        }
        __syncwarp();
    }
}

// Y[S][O] = X[S][I] . W^T for a dense matrix in either form.
inline void gemm(const Mat& m, const float* X, float* Y, int S, int I, int O, cudaStream_t st = 0) {
    if (m.q && S <= 8) {  // MTP / draft rounds (and tiny prefill tails): one GEMV reads W once for all rows, each row
        switch (S) {         // summed exactly as decode's gemv
            case 1: gemv_i8<8, 1, 1>(m.q, m.s, X, Y, I, O, st); break; case 2: gemv_i8<8, 1, 2>(m.q, m.s, X, Y, I, O, st); break;
            case 3: gemv_i8<8, 1, 3>(m.q, m.s, X, Y, I, O, st); break; case 4: gemv_i8<8, 1, 4>(m.q, m.s, X, Y, I, O, st); break;
            case 5: gemv_i8<8, 1, 5>(m.q, m.s, X, Y, I, O, st); break; case 6: gemv_i8<8, 1, 6>(m.q, m.s, X, Y, I, O, st); break;
            case 7: gemv_i8<8, 1, 7>(m.q, m.s, X, Y, I, O, st); break; default: gemv_i8<8, 1, 8>(m.q, m.s, X, Y, I, O, st);
        }
        return;
    }
    if (m.q6 && S >= 3 && S <= 8) {  // draft rounds: one GEMV reads W once for all rows
        switch (S) {
            case 3: gemv_q6<3>(m, X, Y, I, O, st); break; case 4: gemv_q6<4>(m, X, Y, I, O, st); break;
            case 5: gemv_q6<5>(m, X, Y, I, O, st); break; case 6: gemv_q6<6>(m, X, Y, I, O, st); break;
            case 7: gemv_q6<7>(m, X, Y, I, O, st); break; default: gemv_q6<8>(m, X, Y, I, O, st);
        }
        return;
    }
    if (m.q4 && S >= 3 && S <= 8) {  // small row counts: one GEMV over the int4 weights for all rows
        const int sm = S * (I + I / 8) * 4;
        if (sm <= Q6_SMEM) {
            switch (S) {
                case 3: gemv_q4_multi<3>(m, X, Y, I, O, st); break; case 4: gemv_q4_multi<4>(m, X, Y, I, O, st); break;
                case 5: gemv_q4_multi<5>(m, X, Y, I, O, st); break; case 6: gemv_q4_multi<6>(m, X, Y, I, O, st); break;
                case 7: gemv_q4_multi<7>(m, X, Y, I, O, st); break; default: gemv_q4_multi<8>(m, X, Y, I, O, st);
            }
            return;
        }
    }
    if (S <= 2) {  // tensor-core tiles of 64 tokens would waste 62 of them
        if (S == 2 && m.q6) gemv_q6<2>(m, X, Y, I, O, st);
        else for (int t = 0; t < S; t++) gemv(m, X + (size_t)t * I, Y + (size_t)t * O, I, O, st);
        return;
    }
    dim3 grid((O + 63) / 64, (S + 63) / 64);
    if (m.q4) gemm_wmma_k<uint8_t, true><<<grid, 128, 0, st>>>(m.q4, m.s, X, Y, S, I, O);
    else if (m.q) gemm_i8_k<<<dim3((O + 127) / 128, (S + 127) / 128), 256, 0, st>>>(m.q, m.s, X, Y, S, I, O);
    else if (m.q6) gemm_i8_k<true><<<dim3((O + 127) / 128, (S + 127) / 128), 256, 0, st>>>((const int8_t*)m.q6, m.s, X, Y, S, I, O, m.q6h);
    else gemm_wmma_k<half><<<grid, 128, 0, st>>>(m.f16, nullptr, X, Y, S, I, O);
}

// ---- K3: router: softmax over E logits, top-K (ties -> lower index), raw probs (norm_topk_prob=false) ----
// One block of E threads (E <= 1024, multiple of 32).
__global__ void router_topk_k(const float* __restrict__ logits, int E, int K, int norm,
                              int* __restrict__ idx, float* __restrict__ w) {
    __shared__ float sv[32]; __shared__ int si[32];
    logits += (size_t)blockIdx.x * E; idx += blockIdx.x * K; w += blockIdx.x * K;  // token blockIdx.x of a chunk
    int e = threadIdx.x, lane = e & 31, wid = e >> 5, nw = blockDim.x >> 5;
    float l = logits[e];
    float m = l;  // block max
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) sv[wid] = m;
    __syncthreads();
    m = sv[0]; for (int i = 1; i < nw; i++) m = fmaxf(m, sv[i]);
    float p = __expf(l - m);
    p /= block_sum(p);
    float sel = p, total = 0.f;
    for (int k = 0; k < K; k++) {
        float bv = sel; int bi = e;
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __syncthreads();
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        bv = sv[0]; bi = si[0];
        for (int i = 1; i < nw; i++) if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        if (e == bi) sel = -1.f;
        if (e == 0) { idx[k] = bi; w[k] = bv; }
        total += bv;
    }
    if (norm) {  // uniform: every thread reaches the barrier (a barrier inside `e < K` is undefined behavior)
        __syncthreads();  // thread 0's w[] writes are visible
        if (e < K) w[e] /= total;
    }
}

// T tokens: logits [T][E] -> idx, w [T][K].
inline void router_topk(const float* logits, int E, int K, bool norm, int* idx, float* w, cudaStream_t st = 0, int T = 1) {
    router_topk_k<<<T, E, 0, st>>>(logits, E, K, norm, idx, w);
}

// ---- K4: routed experts, int4 gs64 symmetric ----
// Slot layout (= container): [gate IxH | up IxH | down HxI] packed int4 (low nibble first),
// then f32 scales [gate Ix(H/64) | up Ix(H/64) | down Hx(I/64)].
// Zero-point format (g_zp, a container whose expert .qs are U8): nibbles are unsigned u in [0, 15] and
// w = d * sc * u + dm * mn, with sc (uint8) and mn (int8) per 32 inputs and one (d, dm) half2 per 256 - the way GGUF
// Q4_K stores its scales, so Q4_K experts are held exactly, at 2.8% more than the symmetric format (AWQ and other
// asymmetric int4 fit too). Scale part: [sc, mn] per 32-chunk, then (d, dm) per 256, chunks in the same order.
// Every kernel reads 32 weights (one uint4) at a time, so g32 = row * (cols / 32) + c indexes both: f32 scale g32 / 2
// (symmetric) or chunk g32 (zero point).
constexpr int EH = 2048, EI = 512, EGS = 64, EGS_DENSE = 64;
constexpr size_t EXPERT_Q_BYTES = (size_t)3 * EH * EI / 2;                             // 1,572,864
constexpr size_t EXPERT_BYTES_SYM = EXPERT_Q_BYTES + (size_t)3 * EI * (EH / EGS) * 4;  // + 196,608
constexpr size_t EXPERT_CHUNKS = (size_t)3 * EI * EH / 32;                             // 98,304
constexpr size_t EXPERT_BYTES_ZP = EXPERT_Q_BYTES + EXPERT_CHUNKS * 2 + EXPERT_CHUNKS / 8 * 4;  // + 245,760
inline bool g_zp = false;                          // set once at load, before any expert is touched
inline size_t EXPERT_BYTES = EXPERT_BYTES_SYM;     // = EXPERT_BYTES_ZP with g_zp

// 16 bytes = 32 int4 values; dot with 32 consecutive fp32 x values.
// Dequant without int->float converts (low-throughput on Ada): u = nibble ^ 8 is v + 8 in [0,15], and the
// float with bits 0x4B000000 | u is exactly 2^23 + u, so subtracting 2^23 + 8 gives v exactly.
// x must be 16-byte aligned (read as 8 float4).
__device__ __forceinline__ float dot32_i4(uint4 u, const float* __restrict__ x) {
    const uint32_t q[4] = {u.x ^ 0x88888888u, u.y ^ 0x88888888u, u.z ^ 0x88888888u, u.w ^ 0x88888888u};
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float4 a = xv[2 * j], b = xv[2 * j + 1];
        const float xs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int n = 0; n < 8; n++)
            acc += (__int_as_float(0x4B000000u | ((q[j] >> (4 * n)) & 0xFu)) - 8388616.f) * xs[n];
    }
    return acc;
}

// Zero-point format: 32 unsigned nibbles . x, as s * sum(u x) + m * sum(x).
__device__ __forceinline__ float dot32_u4(uint4 u, const float* __restrict__ x, float2 sm) {
    const uint32_t q[4] = {u.x, u.y, u.z, u.w};
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.f, sx = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float4 a = xv[2 * j], b = xv[2 * j + 1];
        const float xs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int n = 0; n < 8; n++) {
            acc += (__int_as_float(0x4B000000u | ((q[j] >> (4 * n)) & 0xFu)) - 8388608.f) * xs[n];
            sx += xs[n];
        }
    }
    return sm.x * acc + sm.y * sx;
}
// The scale and zero point of 32-weight chunk g32 of an expert (sc = its scale part); symmetric: (s, 0).
template <bool Z>
__device__ __forceinline__ float2 ld_sm(const float* __restrict__ sc, size_t g32) {
    if constexpr (Z) {
        const uint8_t* b = reinterpret_cast<const uint8_t*>(sc);
        const float2 dd = __half22float2(reinterpret_cast<const __half2*>(b + EXPERT_CHUNKS * 2)[g32 >> 3]);
        return make_float2(dd.x * b[2 * g32], dd.y * (float)(int8_t)b[2 * g32 + 1]);
    } else return make_float2(sc[g32 >> 1], 0.f);
}
template <bool Z>
__device__ __forceinline__ float dotq(uint4 q, const float* __restrict__ x, float2 sm) {
    if constexpr (Z) return dot32_u4(q, x, sm);
    else return dot32_i4(q, x) * sm.x;
}

// Shared-memory layout for activations read 32 at a time per lane: lane c starts at element 32c, a 128-byte
// stride that puts every lane on the same banks. Padding 4 floats per 32 shifts each lane by one 16-byte bank group.
__device__ __forceinline__ int xpad(int i) { return i + (i >> 5) * 4; }
__host__ __device__ constexpr int xpad_size(int n) { return n + n / 8; }

// ---- K11: int4 gs64 dense GEMV. x in padded shared memory (loaded once per block of a persistent grid),
// one warp per row at a time; a 16-byte load is 32 weights = half a scale group. Requires I % 64 == 0.
template <int WARPS>
__global__ void gemv_q4_k(const uint8_t* __restrict__ Q, const float* __restrict__ s, const float* __restrict__ x,
                          float* __restrict__ y, int I, int O) {
    extern __shared__ __align__(16) float xs[];  // [xpad_size(I)]
    for (int i = threadIdx.x; i < I; i += blockDim.x) xs[xpad(i)] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, G = I / EGS_DENSE;
    for (int row = blockIdx.x * WARPS + (threadIdx.x >> 5); row < O; row += gridDim.x * WARPS) {
        const uint4* wr = reinterpret_cast<const uint4*>(Q + (size_t)row * (I / 2));
        const float* sr = s + (size_t)row * G;
        float acc = 0.f;
#pragma unroll 2
        for (int c = lane; c < I / 32; c += 32) acc += dot32_i4(__ldcs(wr + c), xs + 36 * c) * sr[c >> 1];
        acc = warp_sum(acc);
        if (lane == 0) y[row] = acc;
    }
}

template <int WARPS, int NT>
__global__ void gemv_q4_multi_k(const uint8_t* __restrict__ Q, const float* __restrict__ s,
                                const float* __restrict__ x, float* __restrict__ y, int I, int O) {
    extern __shared__ __align__(16) float xs[];  // NT x [xpad_size(I)]
    for (int t = 0; t < NT; t++)
        for (int i = threadIdx.x; i < I; i += blockDim.x) xs[t * xpad_size(I) + xpad(i)] = x[(size_t)t * I + i];
    __syncthreads();
    const int lane = threadIdx.x & 31, G = I / EGS_DENSE;
    for (int row = blockIdx.x * WARPS + (threadIdx.x >> 5); row < O; row += gridDim.x * WARPS) {
        const uint4* wr = reinterpret_cast<const uint4*>(Q + (size_t)row * (I / 2));
        const float* sr = s + (size_t)row * G;
        float acc[NT] = {};
#pragma unroll 2
        for (int c = lane; c < I / 32; c += 32) {
            const uint4 u = __ldcs(wr + c);
            const float sc = sr[c >> 1];
#pragma unroll
            for (int t = 0; t < NT; t++) acc[t] += dot32_i4(u, xs + (size_t)t * xpad_size(I) + 36 * c) * sc;
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * O + row] = v;
        }
    }
}

// ---- K11b: int6 gs64 dense GEMV (as K11, plus the high-bit plane: 8 bytes per 32 weights). NT vectors at once
// (the MTP round's 2 tokens: each weight read once). u = low nibble | high 2 bits << 4, weight = (u - 32) * scale.
__device__ __forceinline__ float dot32_q6(uint4 u, uint2 h, const float* __restrict__ x) {
    const uint32_t lo[4] = {u.x, u.y, u.z, u.w}, hw[4] = {h.x & 0xFFFFu, h.x >> 16, h.y & 0xFFFFu, h.y >> 16};
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float4 a = xv[2 * j], b = xv[2 * j + 1];
        const float xs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int n = 0; n < 8; n++)
            acc += (__int_as_float(0x4B000000u | ((lo[j] >> (4 * n)) & 0xFu) | (((hw[j] >> (2 * n)) & 3u) << 4)) - 8388640.f) * xs[n];
    }
    return acc;
}
template <int WARPS, int NT, bool GX>
__global__ void gemv_q6_k(const uint8_t* __restrict__ Q, const uint8_t* __restrict__ Qh, const float* __restrict__ s,
                          const float* __restrict__ x, float* __restrict__ y, int I, int O) {
    extern __shared__ __align__(16) float xs[];  // NT x [xpad_size(I)]; GX: unused, x read from global
    if (!GX) {
        for (int t = 0; t < NT; t++)
            for (int i = threadIdx.x; i < I; i += blockDim.x) xs[t * xpad_size(I) + xpad(i)] = x[(size_t)t * I + i];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31, G = I / 64;
    for (int row = blockIdx.x * WARPS + (threadIdx.x >> 5); row < O; row += gridDim.x * WARPS) {
        const uint4* wr = reinterpret_cast<const uint4*>(Q + (size_t)row * (I / 2));
        const uint2* hr = reinterpret_cast<const uint2*>(Qh + (size_t)row * (I / 4));
        const float* sr = s + (size_t)row * G;
        float acc[NT] = {};
#pragma unroll 2
        for (int c = lane; c < I / 32; c += 32) {
            const uint4 u = __ldcs(wr + c);
            const uint2 h = __ldcs(hr + c);
            const float sc = sr[c >> 1];
#pragma unroll
            for (int t = 0; t < NT; t++) acc[t] += dot32_q6(u, h, GX ? x + (size_t)t * I + 32 * c : xs + t * xpad_size(I) + 36 * c) * sc;
        }
#pragma unroll
        for (int t = 0; t < NT; t++) { const float v = warp_sum(acc[t]); if (lane == 0) y[(size_t)t * O + row] = v; }
    }
}
// F16 [O,I] -> int6 gs64 symmetric (scale = group absmax / 31, values in [-32, 31]; the same values as
// fakequant_rows_k(W, I, 6, 64, 0)). One thread per group.
__global__ void quantize_rows_q6_k(const half* __restrict__ W, uint8_t* __restrict__ Q, uint8_t* __restrict__ Qh,
                                   float* __restrict__ s, int I) {
    const half* wr = W + (size_t)blockIdx.x * I;
    for (int g = threadIdx.x; g < I / 64; g += blockDim.x) {
        float m = 0.f;
        for (int i = 0; i < 64; i++) m = fmaxf(m, fabsf(__half2float(wr[g * 64 + i])));
        const float sc = m > 0.f ? m / 31.f : 1.f;
        uint8_t* lo = Q + (size_t)blockIdx.x * (I / 2) + g * 32;
        uint8_t* hi = Qh + (size_t)blockIdx.x * (I / 4) + g * 16;
        int u[4];
        for (int i = 0; i < 64; i += 4) {
            for (int k = 0; k < 4; k++) u[k] = (int)fminf(31.f, fmaxf(-32.f, rintf(__half2float(wr[g * 64 + i + k]) / sc))) + 32;
            lo[i / 2] = (uint8_t)((u[0] & 15) | ((u[1] & 15) << 4));
            lo[i / 2 + 1] = (uint8_t)((u[2] & 15) | ((u[3] & 15) << 4));
            hi[i / 4] = (uint8_t)((u[0] >> 4) | ((u[1] >> 4) << 2) | ((u[2] >> 4) << 4) | ((u[3] >> 4) << 6));
        }
        s[(size_t)blockIdx.x * (I / 64) + g] = sc;
    }
}

// F16 [O,I] -> int4 gs64 symmetric (scale = group absmax / 7, values clamped to [-8,7]). One block per row,
// one thread per 64-element group.
__global__ void quantize_rows_q4_k(const half* __restrict__ W, uint8_t* __restrict__ Q, float* __restrict__ s, int I) {
    const half* wr = W + (size_t)blockIdx.x * I;
    for (int g = threadIdx.x; g < I / 64; g += blockDim.x) {
        float m = 0.f;
        for (int i = 0; i < 64; i++) m = fmaxf(m, fabsf(__half2float(wr[g * 64 + i])));
        float sc = m > 0.f ? m / 7.f : 1.f;
        uint8_t* qr = Q + (size_t)blockIdx.x * (I / 2) + g * 32;
        for (int i = 0; i < 64; i += 2) {
            int a = max(-8, min(7, __float2int_rn(__half2float(wr[g * 64 + i]) / sc)));
            int b = max(-8, min(7, __float2int_rn(__half2float(wr[g * 64 + i + 1]) / sc)));
            qr[i / 2] = (uint8_t)((a & 0xF) | ((b & 0xF) << 4));
        }
        s[(size_t)blockIdx.x * (I / 64) + g] = sc;
    }
}

// Persistent grid: enough blocks to fill the GPU once, each loading its shared inputs once and then
// looping over rows (a block per 8 rows re-read the 8-16 KB of inputs ~500 times per layer).
inline int persistent_blocks() {
    static int n = 0;
    if (!n) { int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0); n = sms * 4; }
    return n;
}

// act[k][I] = silu(gate_k . x) * (up_k . x). One warp per (expert, row) at a time; rows are 1024 B = 64 uint4.
// nh: optional device count of valid experts (<= K).
template <int WARPS, bool Z = false>
__global__ void expert_gate_up_k(const uint8_t* const* __restrict__ slots, int K, const int* __restrict__ nh,
                                 const float* __restrict__ x, float* __restrict__ act) {
    __shared__ __align__(16) float xs[xpad_size(EH)];
    for (int i = threadIdx.x; i < EH; i += blockDim.x) xs[xpad(i)] = x[i];
    __syncthreads();
    const int rows = (nh ? *nh : K) * EI, lane = threadIdx.x & 31;
    for (int r = blockIdx.x * WARPS + (threadIdx.x >> 5); r < rows; r += gridDim.x * WARPS) {
        int k = r / EI, row = r % EI;
        const uint8_t* s = slots[k];
        const uint4* g = reinterpret_cast<const uint4*>(s + (size_t)row * (EH / 2));
        const uint4* u = reinterpret_cast<const uint4*>(s + (size_t)(EI + row) * (EH / 2));
        const float* sc = reinterpret_cast<const float*>(s + EXPERT_Q_BYTES);
        float ag = 0.f, au = 0.f;
#pragma unroll
        for (int c = lane; c < EH / 32; c += 32) {  // uint4 c covers x[32c..32c+31]
            uint4 qg = __ldcs(g + c), qu = __ldcs(u + c);
            ag += dotq<Z>(qg, xs + 36 * c, ld_sm<Z>(sc, (size_t)row * (EH / 32) + c));
            au += dotq<Z>(qu, xs + 36 * c, ld_sm<Z>(sc, (size_t)(EI + row) * (EH / 32) + c));
        }
        ag = warp_sum(ag); au = warp_sum(au);
        if (lane == 0) act[r] = ag / (1.f + __expf(-ag)) * au;
    }
}

// out[H] = sum_k w[k] * (down_k . act_k). One warp per output row at a time; a down row is 256 B = 16 uint4,
// so a warp covers two experts per iteration.
template <int WARPS, bool Z = false>
__global__ void expert_down_k(const uint8_t* const* __restrict__ slots, const float* __restrict__ w, int K,
                              const int* __restrict__ nh, const float* __restrict__ act, float* __restrict__ out) {
    if (g_skip) return;
    if (nh) K = *nh;
    extern __shared__ __align__(16) float as[];  // [K][xpad_size(EI)]
    for (int i = threadIdx.x; i < K * EI; i += blockDim.x) as[(i / EI) * xpad_size(EI) + xpad(i % EI)] = act[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, half_ = lane >> 4, c = lane & 15;
    constexpr int KMAX = 8;  // = top-k; all of a row's loads are issued before any math (latency-bound otherwise)
    for (int d = blockIdx.x * WARPS + (threadIdx.x >> 5); d < EH; d += gridDim.x * WARPS) {
        uint4 q[KMAX / 2]; float2 sw[KMAX / 2];
#pragma unroll
        for (int i = 0; i < KMAX / 2; i++) {
            int k = 2 * i + half_;
            if (k < K) {
                const uint8_t* s = slots[k];
                q[i] = __ldcs(reinterpret_cast<const uint4*>(s + (size_t)2 * EI * (EH / 2) + (size_t)d * (EI / 2)) + c);
                const float2 sm = ld_sm<Z>(reinterpret_cast<const float*>(s + EXPERT_Q_BYTES), (size_t)2 * EI * (EH / 32) + d * (EI / 32) + c);
                sw[i] = make_float2(w[k] * sm.x, w[k] * sm.y);
            }
        }
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < KMAX / 2; i++) {
            int k = 2 * i + half_;
            if (k < K) acc += dotq<Z>(q[i], as + k * xpad_size(EI) + 36 * c, sw[i]);
        }
        acc = warp_sum(acc);
        if (lane == 0) out[d] = acc;
    }
}

// slots: device array of up to K slot pointers; w: device weights; act: scratch [K*EI].
// nh: optional device count of valid entries (<= K), so the GPU can decide hits without the host;
// with nh == 0 the output is all zeros.
inline void experts_forward(const uint8_t* const* slots, const float* w, int K, const float* x,
                            float* act, float* out, cudaStream_t st = 0, const int* nh = nullptr) {
    constexpr int WARPS = 8;
    int nb = persistent_blocks();
    if (g_zp) {
        expert_gate_up_k<WARPS, true><<<nb, WARPS * 32, 0, st>>>(slots, K, nh, x, act);
        expert_down_k<WARPS, true><<<nb, WARPS * 32, K * xpad_size(EI) * sizeof(float), st>>>(slots, w, K, nh, act, out);
        return;
    }
    expert_gate_up_k<WARPS><<<nb, WARPS * 32, 0, st>>>(slots, K, nh, x, act);
    expert_down_k<WARPS><<<nb, WARPS * 32, K * xpad_size(EI) * sizeof(float), st>>>(slots, w, K, nh, act, out);
}

// Batched slot-table writes, passed by value so each lands with the value it had when enqueued.
struct TableUpd {
    static constexpr int N = 32;
    int n = 0;
    int key[N];
    const uint8_t* ptr[N];
};
__global__ void table_k(const uint8_t** table, TableUpd u) {
    if ((int)threadIdx.x < u.n) table[u.key[threadIdx.x]] = u.ptr[threadIdx.x];
}

// ---- Prefill MoE: (token, expert) pairs grouped by expert, so each resident expert's weights are read once
// for all of its tokens. Pair p = t*K + rank; the host builds the work list.
struct PairItem { const uint8_t* slot; int start, count; };  // pairs[start, start+count) all use this expert
struct Pair { int t, p; float w; };

// act[p][row] = silu(gate . x_t) * (up . x_t) for every pair of item blockIdx.y. One warp per row; the row's
// weights stay in registers while the warp walks the item's tokens.
template <int WARPS, bool Z = false>
__global__ void pairs_gate_up_k(const PairItem* __restrict__ items, const Pair* __restrict__ pairs,
                                const float* __restrict__ X, float* __restrict__ act, const int* __restrict__ nitems = nullptr) {
    if (nitems && (int)blockIdx.y >= *nitems) return;  // MTP round graph: the item count is on the device
    const PairItem it = items[blockIdx.y];
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint4* g = reinterpret_cast<const uint4*>(it.slot + (size_t)row * (EH / 2));
    const uint4* u = reinterpret_cast<const uint4*>(it.slot + (size_t)(EI + row) * (EH / 2));
    const float* sc = reinterpret_cast<const float*>(it.slot + EXPERT_Q_BYTES);
    uint4 qg[2], qu[2]; float2 sg[2], su[2];
    for (int i = 0; i < 2; i++) {  // EH/32 = 64 uint4 per row: two per lane
        int c = lane + 32 * i;
        qg[i] = __ldcs(g + c); qu[i] = __ldcs(u + c);
        sg[i] = ld_sm<Z>(sc, (size_t)row * (EH / 32) + c); su[i] = ld_sm<Z>(sc, (size_t)(EI + row) * (EH / 32) + c);
    }
    for (int j = 0; j < it.count; j++) {
        const Pair pr = pairs[it.start + j];
        const float* x = X + (size_t)pr.t * EH;
        float ag = 0.f, au = 0.f;
        for (int i = 0; i < 2; i++) {
            int c = lane + 32 * i;
            ag += dotq<Z>(qg[i], x + 32 * c, sg[i]);
            au += dotq<Z>(qu[i], x + 32 * c, su[i]);
        }
        ag = warp_sum(ag); au = warp_sum(au);
        if (lane == 0) act[(size_t)pr.p * EI + row] = ag / (1.f + __expf(-ag)) * au;
    }
}

// ypair[p][d] = w_p * (down . act_p). One warp per output row; the row (256 B) is one uint4 per lane of a
// half-warp, and the two half-warps take alternate tokens.
template <int WARPS, bool Z = false>
__global__ void pairs_down_k(const PairItem* __restrict__ items, const Pair* __restrict__ pairs,
                             const float* __restrict__ act, float* __restrict__ ypair, const int* __restrict__ nitems = nullptr) {
    if (nitems && (int)blockIdx.y >= *nitems) return;
    const PairItem it = items[blockIdx.y];
    const int d = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31, half_ = lane >> 4, c = lane & 15;
    const uint4 q = __ldcs(reinterpret_cast<const uint4*>(it.slot + (size_t)2 * EI * (EH / 2) + (size_t)d * (EI / 2)) + c);
    const float2 s = ld_sm<Z>(reinterpret_cast<const float*>(it.slot + EXPERT_Q_BYTES), (size_t)2 * EI * (EH / 32) + d * (EI / 32) + c);
    for (int j0 = 0; j0 < it.count; j0 += 2) {
        int j = j0 + half_;
        float v = 0.f;
        Pair pr = pairs[it.start + (j < it.count ? j : j0)];
        if (j < it.count) v = dotq<Z>(q, act + (size_t)pr.p * EI + 32 * c, s);
        for (int o = 8; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);  // sum within each half-warp
        if (c == 0 && j < it.count) ypair[(size_t)pr.p * EH + d] = pr.w * v;
    }
}

// moe[t][d] = sum over ranks of ypair[t*K + r][d] (GPU pairs; others are zero) + ycpu[t][d] (CPU pairs), in rank order.
// use_cpu (optional, device): add ycpu only if *use_cpu (the MTP round graph: the host's flag said it wrote one)
__global__ void pairs_reduce_k(const float* __restrict__ ypair, const float* __restrict__ ycpu, float* __restrict__ moe, int K, int D,
                               const int* __restrict__ use_cpu = nullptr) {
    if (g_skip) return;
    if (use_cpu && !*use_cpu) ycpu = nullptr;
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.f;
    for (int r = 0; r < K; r++) acc += ypair[((size_t)t * K + r) * D + d];
    moe[(size_t)t * D + d] = acc + (ycpu ? ycpu[(size_t)t * D + d] : 0.f);
}

// items / pairs / count on the device (route_export_k): grid for up to max_items, the extra blocks return
inline void pairs_forward_dev(const PairItem* items, const int* nitems, int max_items, const Pair* pairs, const float* X,
                              float* act, float* ypair, cudaStream_t st) {
    constexpr int WARPS = 8;
    if (g_zp) {
        pairs_gate_up_k<WARPS, true><<<dim3(EI / WARPS, max_items), WARPS * 32, 0, st>>>(items, pairs, X, act, nitems);
        pairs_down_k<WARPS, true><<<dim3(EH / WARPS, max_items), WARPS * 32, 0, st>>>(items, pairs, act, ypair, nitems);
        return;
    }
    pairs_gate_up_k<WARPS><<<dim3(EI / WARPS, max_items), WARPS * 32, 0, st>>>(items, pairs, X, act, nitems);
    pairs_down_k<WARPS><<<dim3(EH / WARPS, max_items), WARPS * 32, 0, st>>>(items, pairs, act, ypair, nitems);
}
inline void pairs_forward(const PairItem* items, int n_items, const Pair* pairs, const float* X, float* act, float* ypair,
                          cudaStream_t st = 0) {
    constexpr int WARPS = 8;
    if (!n_items) return;
    if (g_zp) {
        pairs_gate_up_k<WARPS, true><<<dim3(EI / WARPS, n_items), WARPS * 32, 0, st>>>(items, pairs, X, act);
        pairs_down_k<WARPS, true><<<dim3(EH / WARPS, n_items), WARPS * 32, 0, st>>>(items, pairs, act, ypair);
        return;
    }
    pairs_gate_up_k<WARPS><<<dim3(EI / WARPS, n_items), WARPS * 32, 0, st>>>(items, pairs, X, act);
    pairs_down_k<WARPS><<<dim3(EH / WARPS, n_items), WARPS * 32, 0, st>>>(items, pairs, act, ypair);
}

// ---- PF1: the same prefill MoE on tensor cores (same work list, act and ypair as pairs_forward). A block
// takes 128 weight rows x 32 of an item's tokens; each K step is one int4 scale group (64 wide), dequantized
// to fp16 (v * scale, rounded once) in shared memory. Activations are rounded to fp16, accumulation is fp32.
// pairs_forward stays for the 2-token MTP round, where a GEMV reads each weight once for both rows.
constexpr int TC_BN = 32, TC_BK = 64, TC_LD = TC_BK + 8;  // +8 halves: no bank conflicts on fragment loads

// 32 int4 (low nibble first) times one scale -> 32 halves. Same int->float trick as dot32_i4.
__device__ __forceinline__ void dq32_i4(uint4 u, float s, half* __restrict__ dst) {
    const uint32_t q[4] = {u.x ^ 0x88888888u, u.y ^ 0x88888888u, u.z ^ 0x88888888u, u.w ^ 0x88888888u};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        half2* d2 = reinterpret_cast<half2*>(dst + 8 * j);
#pragma unroll
        for (int n = 0; n < 8; n += 2)
            d2[n / 2] = __floats2half2_rn((__int_as_float(0x4B000000u | ((q[j] >> (4 * n)) & 0xFu)) - 8388616.f) * s,
                                          (__int_as_float(0x4B000000u | ((q[j] >> (4 * n + 4)) & 0xFu)) - 8388616.f) * s);
    }
}
// Zero-point format: s * u + m.
__device__ __forceinline__ void dq32_u4(uint4 u, float2 sm, half* __restrict__ dst) {
    const uint32_t q[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        half2* d2 = reinterpret_cast<half2*>(dst + 8 * j);
#pragma unroll
        for (int n = 0; n < 8; n += 2)
            d2[n / 2] = __floats2half2_rn((__int_as_float(0x4B000000u | ((q[j] >> (4 * n)) & 0xFu)) - 8388608.f) * sm.x + sm.y,
                                          (__int_as_float(0x4B000000u | ((q[j] >> (4 * n + 4)) & 0xFu)) - 8388608.f) * sm.x + sm.y);
    }
}
template <bool Z>
__device__ __forceinline__ void dq32(uint4 u, float2 sm, half* __restrict__ dst) {
    if constexpr (Z) dq32_u4(u, sm, dst); else dq32_i4(u, sm.x, dst);
}

// C[128][16 * nj] (fp32, shared, aliasing As) = A rows . B^T over K = nk * TC_BK, nj = 1 or 2 token fragments.
// fetch(k0) loads one K step from global memory into the caller's registers, store() writes them (dequantized /
// rounded to fp16) into As[128][TC_LD] (row = local weight row) and Bs[TC_BN][TC_LD] (row = token). The next step's
// fetch is in flight while the tensor cores work on this one. 4 warps, 32 rows x 16 * nj tokens each.
template <class F, class S>
__device__ __forceinline__ void tc_tile(int nk, int nj, half* As, half* Bs, float* Cs, F fetch, S store) {
    using namespace nvcuda;
    const int warp = threadIdx.x >> 5;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::fill_fragment(c[i][j], 0.f);
    fetch(0);
    for (int kb = 0; kb < nk; kb++) {
        store();
        __syncthreads();
        if (kb + 1 < nk) fetch((kb + 1) * TC_BK);
#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], As + (warp * 32 + 16 * i) * TC_LD + kk, TC_LD);
            for (int j = 0; j < nj; j++) {
                wmma::load_matrix_sync(b, Bs + (16 * j) * TC_LD + kk, TC_LD);
                for (int i = 0; i < 2; i++) wmma::mma_sync(c[i][j], a[i], b, c[i][j]);
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < nj; j++)
        wmma::store_matrix_sync(Cs + (warp * 32 + 16 * i) * TC_BN + 16 * j, c[i][j], TC_BN, wmma::mem_row_major);
    __syncthreads();
}

// Shared memory of one tc block: As + Bs during the K loop, then Cs (16 KB) over As. 23 KB: 4 blocks per SM.
struct TcSmem {
    __align__(32) half ab[128 * TC_LD + TC_BN * TC_LD];
    __device__ half* As() { return ab; }
    __device__ half* Bs() { return ab + 128 * TC_LD; }
    __device__ float* Cs() { return reinterpret_cast<float*>(ab); }
};
static_assert(128 * TC_LD * sizeof(half) >= 128 * TC_BN * sizeof(float), "Cs must fit over As");

// act[p][r0..r0+63] = silu(gate . x_t) * (up . x_t). Block (r0 / 64, item): local rows 0-63 gate, 64-127 up.
template <bool Z = false>
__global__ void __launch_bounds__(128) tc_gate_up_k(const PairItem* __restrict__ items, const Pair* __restrict__ pairs,
                                                    const float* __restrict__ X, float* __restrict__ act) {
    __shared__ TcSmem sm;
    __shared__ int tok[TC_BN], pid[TC_BN];
    const PairItem it = items[blockIdx.y];
    const int r0 = blockIdx.x * 64, tid = threadIdx.x;
    const float* sc = reinterpret_cast<const float*>(it.slot + EXPERT_Q_BYTES);
    half *As = sm.As(), *Bs = sm.Bs();
    for (int j0 = 0; j0 < it.count; j0 += TC_BN) {
        const int nb = min(TC_BN, it.count - j0), nj = nb > 16 ? 2 : 1;
        if (tid < TC_BN) { const Pair pr = pairs[it.start + j0 + min(tid, nb - 1)]; tok[tid] = pr.t; pid[tid] = pr.p; }
        __syncthreads();
        uint4 ua[2]; float2 sa[2]; float xb[TC_BN * TC_BK / 128];
        tc_tile(EH / TC_BK, nj, As, Bs, sm.Cs(),
            [&](int k0) {  // 128 rows x 64 = two uint4 per row; gate row g is merged row g, up row g is EI + g
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int e = tid + 128 * i, r = e >> 1, h = e & 1, gr = r < 64 ? r0 + r : EI + r0 + r - 64;
                    ua[i] = __ldg(reinterpret_cast<const uint4*>(it.slot + (size_t)gr * (EH / 2) + (k0 + 32 * h) / 2));
                    sa[i] = ld_sm<Z>(sc, (size_t)gr * (EH / 32) + (k0 + 32 * h) / 32);
                }
#pragma unroll
                for (int i = 0; i < TC_BN * TC_BK / 128; i++) {
                    const int e = tid + 128 * i, n = e / TC_BK, k = e % TC_BK;
                    xb[i] = n < nb ? X[(size_t)tok[n] * EH + k0 + k] : 0.f;
                }
            },
            [&] {
#pragma unroll
                for (int i = 0; i < 2; i++) { const int e = tid + 128 * i; dq32<Z>(ua[i], sa[i], As + (e >> 1) * TC_LD + 32 * (e & 1)); }
#pragma unroll
                for (int i = 0; i < TC_BN * TC_BK / 128; i++) {
                    const int e = tid + 128 * i;
                    Bs[(e / TC_BK) * TC_LD + e % TC_BK] = __float2half(xb[i]);
                }
            });
        const float* Cs = sm.Cs();
        for (int e = tid; e < 64 * TC_BN; e += 128) {
            const int r = e & 63, n = e >> 6;
            if (n < nb) {
                const float g = Cs[r * TC_BN + n], u = Cs[(64 + r) * TC_BN + n];
                act[(size_t)pid[n] * EI + r0 + r] = g / (1.f + __expf(-g)) * u;
            }
        }
        __syncthreads();
    }
}

// ypair[p][d0..d0+127] = w_p * (down . act_p). Block (d0 / 128, item).
template <bool Z = false>
__global__ void __launch_bounds__(128) tc_down_k(const PairItem* __restrict__ items, const Pair* __restrict__ pairs,
                                                 const float* __restrict__ act, float* __restrict__ ypair) {
    __shared__ TcSmem sm;
    __shared__ int pid[TC_BN];
    __shared__ float wt[TC_BN];
    const PairItem it = items[blockIdx.y];
    const int d0 = blockIdx.x * 128, tid = threadIdx.x;
    const uint8_t* dq = it.slot + (size_t)2 * EI * (EH / 2);
    const float* sc = reinterpret_cast<const float*>(it.slot + EXPERT_Q_BYTES);
    half *As = sm.As(), *Bs = sm.Bs();
    for (int j0 = 0; j0 < it.count; j0 += TC_BN) {
        const int nb = min(TC_BN, it.count - j0), nj = nb > 16 ? 2 : 1;
        if (tid < TC_BN) { const Pair pr = pairs[it.start + j0 + min(tid, nb - 1)]; pid[tid] = pr.p; wt[tid] = pr.w; }
        __syncthreads();
        uint4 ua[2]; float2 sa[2]; float xb[TC_BN * TC_BK / 128];
        tc_tile(EI / TC_BK, nj, As, Bs, sm.Cs(),
            [&](int k0) {
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int e = tid + 128 * i, d = d0 + (e >> 1), h = e & 1;
                    ua[i] = __ldg(reinterpret_cast<const uint4*>(dq + (size_t)d * (EI / 2) + (k0 + 32 * h) / 2));
                    sa[i] = ld_sm<Z>(sc, (size_t)2 * EI * (EH / 32) + (size_t)d * (EI / 32) + (k0 + 32 * h) / 32);
                }
#pragma unroll
                for (int i = 0; i < TC_BN * TC_BK / 128; i++) {
                    const int e = tid + 128 * i, n = e / TC_BK, k = e % TC_BK;
                    xb[i] = n < nb ? act[(size_t)pid[n] * EI + k0 + k] : 0.f;
                }
            },
            [&] {
#pragma unroll
                for (int i = 0; i < 2; i++) { const int e = tid + 128 * i; dq32<Z>(ua[i], sa[i], As + (e >> 1) * TC_LD + 32 * (e & 1)); }
#pragma unroll
                for (int i = 0; i < TC_BN * TC_BK / 128; i++) {
                    const int e = tid + 128 * i;
                    Bs[(e / TC_BK) * TC_LD + e % TC_BK] = __float2half(xb[i]);
                }
            });
        const float* Cs = sm.Cs();
        for (int e = tid; e < 128 * TC_BN; e += 128) {
            const int r = e & 127, n = e >> 7;
            if (n < nb) ypair[(size_t)pid[n] * EH + d0 + r] = wt[n] * Cs[r * TC_BN + n];
        }
        __syncthreads();
    }
}

inline void pairs_forward_tc(const PairItem* items, int n_items, const Pair* pairs, const float* X, float* act, float* ypair,
                             cudaStream_t st = 0) {
    if (!n_items) return;
    if (g_zp) {
        tc_gate_up_k<true><<<dim3(EI / 64, n_items), 128, 0, st>>>(items, pairs, X, act);
        tc_down_k<true><<<dim3(EH / 128, n_items), 128, 0, st>>>(items, pairs, act, ypair);
        return;
    }
    tc_gate_up_k<<<dim3(EI / 64, n_items), 128, 0, st>>>(items, pairs, X, act);
    tc_down_k<<<dim3(EH / 128, n_items), 128, 0, st>>>(items, pairs, act, ypair);
}

// rows: out[t][i] = silu(gu[t][i]) * gu[t][SI + i]  (fused [gate; up] GEMM output -> compact [T][SI])
__global__ void silu_mul_rows_k(const float* __restrict__ gu, float* __restrict__ out, int SI) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < SI) { float g = gu[(size_t)t * 2 * SI + i]; out[(size_t)t * SI + i] = g / (1.f + __expf(-g)) * gu[(size_t)t * 2 * SI + SI + i]; }
}
// rows: out[t][d] += sigmoid(gl[t]) * sh[t][d]
__global__ void gated_add_rows_k(float* __restrict__ out, const float* __restrict__ sh, const float* __restrict__ gl, int D) {
    if (g_skip) return;
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) out[(size_t)t * D + d] += sh[(size_t)t * D + d] / (1.f + __expf(-gl[t]));
}

// Hits of this layer's routing, decided on the GPU from the device slot table (null = not resident).
// Writes the compacted slot pointers and weights, and their count. One warp.
__global__ void route_hits_k(const int* __restrict__ idx, const float* __restrict__ w, int K, int key_base,
                             const uint8_t* const* __restrict__ table, const uint8_t** __restrict__ slots,
                             float* __restrict__ hw, int* __restrict__ nh, unsigned* hmask = nullptr) {
    int j = threadIdx.x;
    const uint8_t* p = j < K ? table[key_base + idx[j]] : nullptr;
    unsigned m = __ballot_sync(0xffffffffu, p != nullptr);
    if (p) { int o = __popc(m & ((1u << j) - 1)); slots[o] = p; hw[o] = w[j]; }
    if (j == 0) { *nh = __popc(m); if (hmask) *hmask = m; }  // hmask (mapped host): which of the top-K the GPU takes
}

// ---- K5 helpers: shared expert ----
// a[i] = silu(a[i]) * b[i]
__global__ void silu_mul_k(float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float g = a[i]; a[i] = g / (1.f + __expf(-g)) * b[i]; }
}
// Routing for the host, written straight into mapped host memory: MoE input h, top-K ids and weights.
__global__ void export_route_k(const float* __restrict__ h, const int* __restrict__ idx, const float* __restrict__ w,
                               float* h_out, int* idx_out, float* w_out, int D, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) h_out[i] = h[i];
    if (i < K) { idx_out[i] = idx[i]; w_out[i] = w[i]; }
}

// Whole-step decode graph (one launch per token): the GPU hands each layer's routing to the host and waits for the
// host's CPU-expert result through mapped host memory flags instead of events and per-layer launches.
// export_signal_k: as export_route_k (one block), then flag = *seq once the data is visible to the host.
__global__ void export_signal_k(const float* __restrict__ h, const int* __restrict__ idx, const float* __restrict__ w,
                                float* h_out, int* idx_out, float* w_out, int D, int K, const int* __restrict__ seq, int* flag) {
    if (g_skip) return;
    for (int i = threadIdx.x; i < D; i += blockDim.x) h_out[i] = h[i];
    if (threadIdx.x < K) { idx_out[threadIdx.x] = idx[threadIdx.x]; w_out[threadIdx.x] = w[threadIdx.x]; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile int*)flag = *seq;
}
// MTP round graph, one layer's hand-off: the GPU's hits among the T x K top-K pairs (device slot table), grouped by
// expert for pairs_forward_dev (pairs in t order, as the host path), the hit mask and the routing to mapped host memory,
// then flag = *seq once all of it is visible to the host. One block; thread 0 does the grouping (<= 32 pairs).
__global__ void route_export_k(const float* __restrict__ h, const int* __restrict__ idx, const float* __restrict__ w,
                               int T, int K, int D, int key_base, const uint8_t* const* __restrict__ table,
                               PairItem* items, Pair* pairs, int* nitems, float* h_out, int* idx_out, float* w_out,
                               unsigned* hmask, const int* __restrict__ seq, int* flag) {
    if (g_skip) return;
    const int n = T * K;
    if (threadIdx.x == 0) {
        unsigned m[4] = {};  // T*K can be > 32 (a chain or a DFlash block): four 32-bit hit words
        int ni = 0, ie[128], cnt[128];
        const uint8_t* sp[128];
        for (int p = 0; p < n; p++) {
            const uint8_t* s = table[key_base + idx[p]];
            if (!s) continue;
            m[p >> 5] |= 1u << (p & 31);
            int i = 0;
            while (i < ni && ie[i] != idx[p]) i++;
            if (i == ni) { ie[ni] = idx[p]; sp[ni] = s; cnt[ni++] = 0; }
            cnt[i]++;
        }
        for (int i = 0, st = 0; i < ni; st += cnt[i++]) { items[i].slot = sp[i]; items[i].start = st; items[i].count = 0; }
        for (int p = 0; p < n; p++)
            if (m[p >> 5] >> (p & 31) & 1) {
                int i = 0;
                while (ie[i] != idx[p]) i++;
                pairs[items[i].start + items[i].count++] = {p / K, p, w[p]};
            }
        *nitems = ni;
        for (int q = 0; q < 4; q++) ((volatile unsigned*)hmask)[q] = m[q];
    }
    for (int i = threadIdx.x; i < T * D; i += blockDim.x) h_out[i] = h[i];
    for (int i = threadIdx.x; i < n; i += blockDim.x) { idx_out[i] = idx[i]; w_out[i] = w[i]; }
    // The barrier orders every block thread's copies; one system-scope fence then publishes them before the flag
    // (a block-wide __threadfence_system cost ~0.3 ms per layer on WDDM; this is the same release pattern, one thread).
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile int*)flag = *seq;
    }
}
// Spins until the host's flag = 2 * seq + (1 if it wrote a CPU result), then out += y (y: mapped host memory).
// Gives up after timeout_ns (a stalled host must not keep the GPU busy into a Windows TDR reset, 2 s): then y is not
// added, g_skip is set (layers l+1.. leave their state untouched) and *abort = seq tells the host
// to finish this token on the per-layer path. The last layer reports a normal pass in abort[1] = seq.
__global__ void wait_add_k(float* __restrict__ out, const float* y, const int* __restrict__ seq, const int* flag, int D,
                           int* abort, int l, int NL, long long timeout_ns,
                           long long* waited, int* use_out = nullptr) {  // waited: mapped host [NL], ns this layer's GPU waited
                                                                          // for the host; use_out: device, 1 if the host wrote y
    if (g_skip) return;
    __shared__ int f;
    if (threadIdx.x == 0) {
        const int want = *seq;
        long long t0, t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        int v;
        while (((v = *(const volatile int*)flag) >> 1) != want) {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            if (t - t0 > timeout_ns) {
                g_skip = 1;
                __threadfence_system();
                *(volatile int*)abort = want;
                v = 0;
                break;
            }
        }
        f = v;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        waited[l] = t - t0;
        if (use_out) *use_out = f & 1;
    }
    __syncthreads();
    if (f & 1)
        for (int i = threadIdx.x; i < D; i += blockDim.x) out[i] += ((const volatile float*)y)[i];
    if (l == NL - 1 && f && threadIdx.x == 0) { __threadfence_system(); *(volatile int*)(abort + 1) = *seq; }
}
// out[i] = y[i]
__global__ void copy_k(float* __restrict__ out, const float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = y[i];
}
// out[i] += y[i]
__global__ void add_k(float* __restrict__ out, const float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += y[i];
}
// out[d] += sigmoid(gate_logit[0]) * sh[d]
__global__ void gated_add_k(float* __restrict__ out, const float* __restrict__ sh,
                            const float* __restrict__ gate_logit, int n) {
    if (g_skip) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += sh[i] / (1.f + __expf(-gate_logit[0]));
}

// ---- K6: per-head RMSNorm(1+w) + partial RoPE, then append k/v to the cache ----
// q: [H][2*HD] (query ++ gate per head, from q_proj) -> query written to qo [H][HD].
// k, v: [KV][HD]. KV cache: int8 [KV][max_t][HD] + one f32 scale per (head, position), quantized when written
// (4x less VRAM than fp32: the difference goes to expert slots, and long contexts fit).
constexpr int AHD = 256;
// turbo (local, MOEX_KV=turbo): TurboQuant K 4-bit / V 3-bit as in llama.cpp's turbo4 / turbo3 (TheTom's fork). Each
// 128-value half of a head row is scaled to unit norm, rotated by a sign-randomized Walsh-Hadamard transform (WHT) and
// each value replaced by the nearest of 16 / 8 Lloyd-Max centroids for N(0, 1/128); the half keeps one norm, corrected so
// the dequantized half has the original norm. Queries get the same rotation (the dot products are unchanged), and the
// attention output the inverse one (turbo_out_k) before the gate. Layout per (kv head, position): K 128 bytes of
// nibbles (byte b*64 + j: dims b*128 + 2j, +1) + 2 f32 norms in ks; V 96 bytes (2-bit low parts of half b at b*32,
// 4 dims per byte; high bits at 64 + b*16, 8 dims per byte) + 2 f32 norms in vs. 240 bytes instead of int8's 520.
// The centroids are used rounded to multiples of max/127 everywhere, so the prefill kernel can widen them like int8.
struct KVCache { int8_t *k, *v; float *ks, *vs; int turbo = 0; };
constexpr int TQ_KB = 128, TQ_VB = 96;  // bytes per (head, position) row
__constant__ float TQ_S1[128] = {
    -1, 1, 1,-1,-1, 1,-1, 1,-1,-1, 1, 1, 1, 1, 1, 1, 1,-1, 1,-1, 1,-1,-1, 1, 1, 1,-1, 1, 1,-1,-1,-1,
    -1, 1, 1,-1, 1, 1,-1, 1,-1, 1, 1,-1,-1, 1,-1, 1, 1, 1, 1,-1,-1,-1,-1,-1, 1,-1, 1, 1, 1, 1,-1, 1,
    -1,-1, 1,-1,-1,-1, 1,-1,-1,-1, 1,-1,-1,-1, 1, 1, 1,-1,-1, 1, 1, 1,-1,-1, 1, 1,-1, 1, 1,-1, 1,-1,
    -1, 1, 1,-1, 1,-1, 1,-1, 1, 1, 1, 1,-1, 1,-1, 1, 1,-1, 1, 1,-1,-1,-1,-1,-1, 1, 1,-1, 1, 1,-1, 1};
__constant__ float TQ_S2[128] = {
     1, 1, 1, 1,-1, 1, 1,-1, 1,-1,-1,-1, 1,-1,-1,-1, 1, 1,-1,-1, 1,-1, 1,-1, 1,-1,-1, 1,-1, 1, 1, 1,
     1, 1,-1,-1,-1, 1,-1,-1,-1,-1,-1,-1, 1, 1, 1,-1, 1,-1, 1, 1, 1,-1,-1, 1,-1,-1,-1,-1,-1,-1, 1, 1,
     1,-1, 1,-1,-1,-1,-1, 1,-1, 1,-1, 1,-1,-1, 1, 1,-1, 1,-1, 1, 1,-1, 1,-1,-1,-1,-1, 1,-1,-1, 1,-1,
     1,-1, 1, 1, 1,-1,-1, 1,-1, 1,-1, 1, 1,-1,-1, 1,-1, 1,-1, 1, 1,-1, 1,-1, 1,-1,-1,-1,-1,-1, 1,-1};
// centroids as int8 codes (round(127 c / c_max)); value = code * TQ_K4 / TQ_K3
__constant__ int8_t TQ_I4[16] = {-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127};
__constant__ int8_t TQ_I3[8] = {-127, -79, -45, -14, 14, 45, 79, 127};
constexpr float TQ_K4 = 0.241529f / 127.f, TQ_K3 = 0.190207f / 127.f;
__constant__ float TQ_M4[15] = {-0.212203f, -0.162947f, -0.127026f, -0.097164f, -0.070671f, -0.046174f, -0.022824f, 0.f,
                                 0.022824f, 0.046174f, 0.070671f, 0.097164f, 0.127026f, 0.162947f, 0.212203f};
__constant__ float TQ_M3[7] = {-0.154496f, -0.092804f, -0.044243f, 0.f, 0.044243f, 0.092804f, 0.154496f};

// WHT of the two 128-value halves of a 256-thread block's row (thread d holds value d); dir 0 = forward
// (signs1, butterfly, 1/sqrt(128), signs2), 1 = inverse (signs2 ... signs1). sh: >= 256 floats of shared memory.
__device__ __forceinline__ float tq_wht(float x, float* sh, int dir) {
    const int d = threadIdx.x, j = d & 127, lane = d & 31;
    float v = x * (dir ? TQ_S2[j] : TQ_S1[j]);
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, h);
        v = (lane & h) ? o - v : v + o;
    }
    __syncthreads();  // sh may still be read by the caller's previous use
    sh[d] = v;
    __syncthreads();
    if (!(j & 32)) { const float a = sh[d], b = sh[d + 32]; sh[d] = a + b; sh[d + 32] = a - b; }
    __syncthreads();
    if (!(j & 64)) { const float a = sh[d], b = sh[d + 64]; sh[d] = a + b; sh[d + 64] = a - b; }
    __syncthreads();
    return sh[d] * 0.08838834764831845f * (dir ? TQ_S1[j] : TQ_S2[j]);
}
// sum over the 128-thread half of a 256-thread block; sh: >= 8 floats
__device__ __forceinline__ float tq_half_sum(float v, float* sh) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    const int b = (w >> 2) << 2;
    return sh[b] + sh[b + 1] + sh[b + 2] + sh[b + 3];
}
// TurboQuant code of value x (thread d of a 256-thread block holding one head row), BITS = 4 or 3; norm_out = the
// half's corrected norm (the same in every thread of the half). sh: >= 264 floats.
template <int BITS>
__device__ __forceinline__ int tq_quant(float x, float* sh, float& norm_out) {
    const float n = sqrtf(tq_half_sum(x * x, sh + 256));
    const float r = tq_wht(n > 1e-20f ? x / n : 0.f, sh, 0);
    int idx = 0;
    if (BITS == 4) { for (int i = 0; i < 15; i++) idx += r >= TQ_M4[i]; }
    else           { for (int i = 0; i < 7; i++)  idx += r >= TQ_M3[i]; }
    const float c = BITS == 4 ? TQ_I4[idx] * TQ_K4 : TQ_I3[idx] * TQ_K3;
    const float rn = sqrtf(tq_half_sum(c * c, sh + 256));
    norm_out = rn > 1e-20f ? n / rn : n;
    return idx;
}

// ---- QSA indexer keys (Qwen4) ----
// Qwen4's sparse attention scores blocks of IDX_POOL cells by one pooled indexer key each (llama.cpp qwen4exp):
// the mean of the block's raw keys (index_k_proj . block input), RMS-normed with index_k_norm (1 + w) and rotated
// to the position of the block's first member (RoPE as the attention: rot dims, rotate-half). A block is visible
// from its last member on. Raw keys live in a ring (pos % IDX_RING, fp16 like llama.cpp's indexer cache); the pooled
// keys in kpool[pos / IDX_POOL]. Positions come from *pos_d, so the kernel can be captured in a CUDA graph.
constexpr int IDX_D = 128, IDX_POOL = 4, IDX_RING = 1024, IDX_TMAX = 512;
// T rows at positions *pos_d + t: each row's raw key (kr, fp32 [T][IDX_D]) goes to the ring; a row that closes a block
// (pos % IDX_POOL == IDX_POOL - 1) pools it. Members inside this launch are read from kr (other blocks write their
// ring rows concurrently), earlier ones from the ring; T + IDX_POOL <= IDX_RING keeps the two apart.
__global__ void idx_pool_k(const float* __restrict__ kr, const half* __restrict__ kn, half* __restrict__ ring,
                           half* __restrict__ kpool, const int* __restrict__ pos_d, int rot, float theta, float eps) {
    if (g_skip) return;
    __shared__ float t[IDX_D];
    const int r = blockIdx.x, d = threadIdx.x, p0 = *pos_d, pos = p0 + r;
    const float x = kr[(size_t)r * IDX_D + d];
    ring[(size_t)(pos & (IDX_RING - 1)) * IDX_D + d] = __float2half(x);
    if ((pos & (IDX_POOL - 1)) != IDX_POOL - 1) return;  // uniform per block: the whole block leaves together
    const int first = pos - (IDX_POOL - 1);
    float s = 0.f;
    for (int m = first; m <= pos; m++)  // the cache's fp16 values, in the launch's own rows too
        s += m >= p0 ? __half2float(__float2half(kr[(size_t)(m - p0) * IDX_D + d]))
                     : __half2float(ring[(size_t)(m & (IDX_RING - 1)) * IDX_D + d]);
    s *= 1.f / IDX_POOL;
    const float rn = rsqrtf(block_sum(s * s) / IDX_D + eps);
    float y = s * rn * (1.f + __half2float(kn[d]));
    t[d] = y;
    __syncthreads();
    const int h2 = rot / 2;
    if (d < rot) {
        const int j = d < h2 ? d : d - h2;
        const float ang = (float)first * powf(theta, -2.f * j / rot);
        const float cs = cosf(ang), sn = sinf(ang);
        y = d < h2 ? t[d] * cs - t[d + h2] * sn : t[d] * cs + t[d - h2] * sn;
    }
    kpool[(size_t)(pos / IDX_POOL) * IDX_D + d] = __float2half(y);
}

// ---- QSA selection (Qwen4) ----
// Each token attends to the IDX_TOP blocks with the highest indexer score among the visible (complete) ones, plus the
// open block's cells up to itself (the tail): <= IDX_SELMAX cells, as llama.cpp qwen4exp. With <= IDX_TOP visible
// blocks that is every cell, and the selection says so with a count of -1 (dense: the attention keeps its own loop).
constexpr int IDX_H = 4, IDX_TOP = 512, IDX_SELMAX = IDX_TOP * IDX_POOL + IDX_POOL, IDX_SROWS = 32;
// The indexer queries of T rows: qr = index_q_proj . x ([T][IDX_H * IDX_D]), RMS norm per head with (1 + qn), RoPE at
// the row's position. Grid (IDX_H, T), IDX_D threads.
__global__ void idx_q_k(const float* __restrict__ qr, const half* __restrict__ qn, float* __restrict__ q,
                        const int* __restrict__ pos_d, int rot, float theta, float eps) {
    if (g_skip) return;
    __shared__ float t[IDX_D];
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x, pos = *pos_d + r;
    const size_t o = ((size_t)r * IDX_H + h) * IDX_D;
    float x = qr[o + d];
    x = x * rsqrtf(block_sum(x * x) / IDX_D + eps) * (1.f + __half2float(qn[d]));
    t[d] = x;
    __syncthreads();
    const int h2 = rot / 2;
    if (d < rot) {
        const int j = d < h2 ? d : d - h2;
        const float ang = (float)pos * powf(theta, -2.f * j / rot);
        const float cs = cosf(ang), sn = sinf(ang);
        x = d < h2 ? t[d] * cs - t[d + h2] * sn : t[d] * cs + t[d - h2] * sn;
    }
    q[o + d] = x;
}
// Block scores of rows r0 .. r0 + gridDim.y - 1: sc[r - r0][b] = sum_h max(0, q_h . kpool[b]) / sqrt(IDX_D) for the
// visible blocks b < (pos + 1) / IDX_POOL. One thread per block; the row's 4 queries in shared memory.
__global__ void idx_score_k(const float* __restrict__ q, const half* __restrict__ kpool, float* __restrict__ sc,
                            const int* __restrict__ pos_d, int r0, int ld) {
    if (g_skip) return;
    __shared__ __align__(16) float qs[IDX_H * IDX_D];
    const int r = r0 + blockIdx.y, nv = (*pos_d + r + 1) / IDX_POOL, b = blockIdx.x * blockDim.x + threadIdx.x;
    if ((int)(blockIdx.x * blockDim.x) >= nv) return;  // uniform: the whole block is past the visible ones
    for (int i = threadIdx.x; i < IDX_H * IDX_D; i += blockDim.x) qs[i] = q[(size_t)r * IDX_H * IDX_D + i];
    __syncthreads();
    if (b >= nv) return;
    const uint4* kr = reinterpret_cast<const uint4*>(kpool + (size_t)b * IDX_D);
    float a[IDX_H] = {};
    for (int c = 0; c < IDX_D / 8; c++) {
        const uint4 u = kr[c];
        const half2* hp = reinterpret_cast<const half2*>(&u);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 k = __half22float2(hp[j]);
#pragma unroll
            for (int h = 0; h < IDX_H; h++) a[h] += k.x * qs[h * IDX_D + c * 8 + 2 * j] + k.y * qs[h * IDX_D + c * 8 + 2 * j + 1];
        }
    }
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < IDX_H; h++) s += fmaxf(a[h], 0.f);
    sc[(size_t)blockIdx.y * ld + b] = s * rsqrtf((float)IDX_D);
}
// exclusive prefix sum over the block (blockDim.x = 1024); *tot = the block's total
__device__ __forceinline__ int block_excl_scan(int v, int* sh, int* tot) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int y = lane < (int)(blockDim.x >> 5) ? sh[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, y, o); if (lane >= o) y += z; }
        sh[lane] = y;  // inclusive per warp
    }
    __syncthreads();
    const int base = w ? sh[w - 1] : 0;
    *tot = sh[(blockDim.x >> 5) - 1];
    return base + x - v;
}
// The selection of rows r0 .. r0 + gridDim.x - 1 from their scores: the cells of the top IDX_TOP blocks (ties: the
// lower block index), ascending, then the tail. sel[r][..], seln[r] = count, or -1 when every cell is selected.
// Scores are sums of ReLUs (>= 0), so their float bits order like unsigned integers: a 4-pass radix select (8 bits
// per pass) finds the IDX_TOP-th largest. blockDim.x = 1024.
__global__ void __launch_bounds__(1024) idx_select_k(const float* __restrict__ sc, int* __restrict__ sel, int* __restrict__ seln,
                                                     const int* __restrict__ pos_d, int r0, int ld) {
    if (g_skip) return;
    __shared__ int hist[256], sh[32], s_bin, s_above;
    const int r = r0 + blockIdx.x, pos = *pos_d + r, nv = (pos + 1) / IDX_POOL, tid = threadIdx.x;
    if (nv <= IDX_TOP) { if (tid == 0) seln[r] = -1; return; }
    const uint32_t* key = reinterpret_cast<const uint32_t*>(sc + (size_t)blockIdx.x * ld);
    uint32_t prefix = 0, mask = 0;
    int want = IDX_TOP;  // how many still to take among keys matching prefix/mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int b = tid; b < nv; b += blockDim.x) {
            const uint32_t k = key[b];
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {  // the bin holding the want-th largest, scanning from the top
            int acc = 0, bin = 255;
            for (; bin > 0; bin--) { if (acc + hist[bin] >= want) break; acc += hist[bin]; }
            s_bin = bin; s_above = acc;
        }
        __syncthreads();
        want -= s_above;
        prefix |= (uint32_t)s_bin << shift; mask |= 255u << shift;
        __syncthreads();
    }
    const uint32_t thr = prefix;  // the IDX_TOP-th largest key; take every key > thr and the first `want` equal ones
    int* out = sel + (size_t)r * IDX_SELMAX;
    int taken = 0, ties = 0, tot;
    for (int c0 = 0; c0 < nv; c0 += blockDim.x) {
        const int b = c0 + tid;
        const uint32_t k = b < nv ? key[b] : 0;
        const int eq = b < nv && k == thr;
        const int trank = ties + block_excl_scan(eq, sh, &tot);
        ties += tot;
        const int take = b < nv && (k > thr || (eq && trank < want));
        const int at = taken + block_excl_scan(take, sh, &tot);
        if (take) for (int j = 0; j < IDX_POOL; j++) out[at * IDX_POOL + j] = b * IDX_POOL + j;
        taken += tot;
    }
    const int t0 = pos - pos % IDX_POOL, nt = pos % IDX_POOL == IDX_POOL - 1 ? 0 : pos - t0 + 1;  // the open block
    if (tid < nt) out[taken * IDX_POOL + tid] = t0 + tid;
    if (tid == 0) seln[r] = taken * IDX_POOL + nt;
}

inline void idx_keys(const float* kr, const half* kn, half* ring, half* kpool, const int* pos_d, int T, int rot,
                     float theta, float eps, cudaStream_t st) {
    idx_pool_k<<<T, IDX_D, 0, st>>>(kr, kn, ring, kpool, pos_d, rot, theta, eps);
}

__global__ void qk_norm_rope_k(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                               const half* __restrict__ qn, const half* __restrict__ kn,
                               float* __restrict__ qo, KVCache kv,
                               int H, int KV, const int* __restrict__ pos_d, int max_t, int rot, float theta, float eps, int ld) {
    if (g_skip) return;
    __shared__ float t[AHD];
    __shared__ float tq[AHD + 8];
    // token blockIdx.y of a chunk is at *pos_d + y (device-side so a captured CUDA graph sees each token's position)
    const int tok = blockIdx.y, pos = *pos_d + tok;
    q += (size_t)tok * ld; k += (size_t)tok * ld; v += (size_t)tok * ld; qo += (size_t)tok * H * AHD;
    int hh = blockIdx.x, d = threadIdx.x;  // blocks [0,H) query heads, [H,H+KV) key heads
    bool isq = hh < H;
    float x = isq ? q[hh * 2 * AHD + d] : k[(hh - H) * AHD + d];
    float r = rsqrtf(block_sum(x * x) / AHD + eps);
    x = x * r * (1.f + __half2float((isq ? qn : kn)[d]));
    t[d] = x;
    __syncthreads();
    int h2 = rot / 2;
    if (d < rot) {
        int j = d < h2 ? d : d - h2;
        float ang = (float)pos * powf(theta, -2.f * j / rot);
        float cs = cosf(ang), sn = sinf(ang);
        x = d < h2 ? t[d] * cs - t[d + h2] * sn : t[d] * cs + t[d - h2] * sn;
    }
    if (isq) qo[hh * AHD + d] = kv.turbo ? tq_wht(x, tq, 0) : x;  // turbo: the keys' rotation (the block is uniform)
    else if (kv.turbo) {  // K 4-bit, V 3-bit TurboQuant codes of this position (see KVCache)
        const size_t row = (size_t)(hh - H) * max_t + pos;
        const int j = d & 127, b = d >> 7, lane = d & 31;
        float nk, nv;
        const int ik = tq_quant<4>(x, tq, nk);
        const int iv = tq_quant<3>(v[(hh - H) * AHD + d], tq, nv);
        uint8_t* K = reinterpret_cast<uint8_t*>(kv.k) + row * TQ_KB;
        uint8_t* Vr = reinterpret_cast<uint8_t*>(kv.v) + row * TQ_VB;
        const int ik1 = __shfl_down_sync(0xffffffffu, ik, 1);
        if (!(j & 1)) K[b * 64 + j / 2] = (uint8_t)(ik | (ik1 << 4));
        const int lo = iv & 3;
        const int q4 = lo | (__shfl_down_sync(0xffffffffu, lo, 1) << 2) | (__shfl_down_sync(0xffffffffu, lo, 2) << 4) |
                       (__shfl_down_sync(0xffffffffu, lo, 3) << 6);
        if (!(j & 3)) Vr[b * 32 + j / 4] = (uint8_t)q4;
        const unsigned hb = __ballot_sync(0xffffffffu, iv & 4);
        if (!(j & 7)) Vr[64 + b * 16 + j / 8] = (uint8_t)(hb >> (lane & ~7));
        if (j == 0) { kv.ks[row * 2 + b] = nk; kv.vs[row * 2 + b] = nv; }
    } else {  // the whole block is a key head: quantize k and v of this position, one scale each
        const size_t row = (size_t)(hh - H) * max_t + pos, o = row * AHD + d;
        const float vv = v[(hh - H) * AHD + d];
        float mk = block_max(fabsf(x)), mv = block_max(fabsf(vv));
        float sk = mk > 0.f ? mk / 127.f : 1.f, sv = mv > 0.f ? mv / 127.f : 1.f;
        kv.k[o] = (int8_t)__float2int_rn(x / sk);
        kv.v[o] = (int8_t)__float2int_rn(vv / sv);
        if (d == 0) { kv.ks[row] = sk; kv.vs[row] = sv; }
    }
}

// ---- K7: decode attention (flash-decoding) ----
// ctx = softmax(q.K^T / sqrt(HD)) V over t in [0, T); out = ctx * sigmoid(gate).
// grid (H, tokens, ns): block s covers keys [s*L, (s+1)*L), L = ceil(T/ns), in tiles of ATILE scores with an online
// softmax, so shared memory is fixed and any context fits. ns > 1 (decode: H=16 blocks alone leave most SMs idle)
// writes partials {m, l, acc[HD]} to part, merged by attn_combine_k; ns == 1 (prefill chunks) writes out directly.
constexpr int ATILE = 2048;
__global__ void attn_decode_k(const float* __restrict__ qo, const float* __restrict__ q_gate,
                              KVCache kv, float* __restrict__ out, int H, int KV, const int* __restrict__ pos_d, int max_t, int ld,
                              float* __restrict__ part) {
    __shared__ float sc[ATILE];
    __shared__ __align__(16) float qs[AHD];
    __shared__ float c4[16], c3[8];  // turbo: the centroid values (a constant-memory lookup per lane would serialize)
    const int tok = blockIdx.y, T = *pos_d + tok + 1;  // causal: token tok sees positions up to its own
    const int ns = gridDim.z, L = (T + ns - 1) / ns, lo = blockIdx.z * L, hi = min(T, lo + L);
    qo += (size_t)tok * H * AHD; if (q_gate) q_gate += (size_t)tok * ld; out += (size_t)tok * H * AHD;
    int h = blockIdx.x, kvh = h / (H / KV), tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    qs[tid] = qo[h * AHD + tid];
    if (tid < 16) c4[tid] = TQ_I4[tid] * TQ_K4;
    if (tid < 8) c3[tid] = TQ_I3[tid] * TQ_K3;
    __syncthreads();
    const bool tb = kv.turbo;
    // turbo V: this thread's dim tid in its row: 2 low bits at byte vq (shift vsh), high bit at byte vg (bit vgb)
    const int vq = (tid >> 7) * 32 + ((tid & 127) >> 2), vsh = 2 * (tid & 3), vg = 64 + (tid >> 7) * 16 + ((tid & 127) >> 3), vgb = tid & 7;
    const int8_t* K = kv.k + (size_t)kvh * max_t * AHD;
    const int8_t* V = kv.v + (size_t)kvh * max_t * AHD;
    const float* Ks = kv.ks + (size_t)kvh * max_t;
    const float* Vs = kv.vs + (size_t)kvh * max_t;
    const float scale = rsqrtf((float)AHD);
    float m = -INFINITY, l = 0.f, acc = 0.f;
    for (int t0 = lo; t0 < hi; t0 += ATILE) {
        const int n = min(ATILE, hi - t0);
        for (int i = wid; i < n; i += blockDim.x / 32) {  // warp per key, 8 dims per lane
            const int t = t0 + i;
            const float4* qr = reinterpret_cast<const float4*>(qs) + lane * 2;
            float4 qa = qr[0], qb = qr[1];
            if (tb) {  // dims lane*8 .. +7: 4 bytes of half lane / 16's nibbles, times that half's norm
                const int hb = lane >> 4;
                const uint32_t u = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(kv.k) + ((size_t)kvh * max_t + t) * TQ_KB + hb * 64 + (lane & 15) * 4);
                float s = c4[u & 15] * qa.x + c4[(u >> 4) & 15] * qa.y + c4[(u >> 8) & 15] * qa.z + c4[(u >> 12) & 15] * qa.w +
                          c4[(u >> 16) & 15] * qb.x + c4[(u >> 20) & 15] * qb.y + c4[(u >> 24) & 15] * qb.z + c4[u >> 28] * qb.w;
                s = warp_sum(s * kv.ks[((size_t)kvh * max_t + t) * 2 + hb]);
                if (lane == 0) sc[i] = s * scale;
                continue;
            }
            uint2 u = *reinterpret_cast<const uint2*>(K + (size_t)t * AHD + lane * 8);
            float s = (float)(int8_t)(u.x) * qa.x + (float)(int8_t)(u.x >> 8) * qa.y + (float)(int8_t)(u.x >> 16) * qa.z + (float)(int8_t)(u.x >> 24) * qa.w +
                      (float)(int8_t)(u.y) * qb.x + (float)(int8_t)(u.y >> 8) * qb.y + (float)(int8_t)(u.y >> 16) * qb.z + (float)(int8_t)(u.y >> 24) * qb.w;
            s = warp_sum(s);
            if (lane == 0) sc[i] = s * Ks[t] * scale;
        }
        __syncthreads();
        float mt = -INFINITY;
        for (int i = tid; i < n; i += blockDim.x) mt = fmaxf(mt, sc[i]);
        const float mn = fmaxf(m, block_max(mt)), c = __expf(m - mn);  // m = -inf on the first tile: c = 0
        float s = 0.f;
        for (int i = tid; i < n; i += blockDim.x) { float e = __expf(sc[i] - mn); s += e; sc[i] = tb ? e : e * Vs[t0 + i]; }  // V's scale folded in
        l = l * c + block_sum(s);  // block_sum syncs, so sc[] is complete after it
        acc *= c;
        if (tb) {
            const uint8_t* Vt = reinterpret_cast<const uint8_t*>(kv.v) + ((size_t)kvh * max_t + t0) * TQ_VB;
            const float* vn = kv.vs + ((size_t)kvh * max_t + t0) * 2 + (tid >> 7);
            for (int i = 0; i < n; i++) {
                const uint8_t* r = Vt + (size_t)i * TQ_VB;
                acc += sc[i] * c3[((r[vq] >> vsh) & 3) | (((r[vg] >> vgb) & 1) << 2)] * vn[(size_t)i * 2];
            }
        } else
        for (int i = 0; i < n; i++) acc += sc[i] * (float)V[(size_t)(t0 + i) * AHD + tid];
        m = mn;
        __syncthreads();  // sc[] is overwritten by the next tile
    }
    if (ns == 1) {  // no gate (turbo): turbo_out_k rotates back, then gates
        out[h * AHD + tid] = q_gate ? acc / l / (1.f + __expf(-q_gate[h * 2 * AHD + AHD + tid])) : acc / l;
        return;
    }
    float* p = part + (((size_t)tok * H + h) * ns + blockIdx.z) * (AHD + 2);
    p[2 + tid] = acc;
    if (tid == 0) { p[0] = m; p[1] = l; }  // an empty split (T < ns) leaves m = -inf, l = 0, acc = 0
}

__global__ void attn_combine_k(const float* __restrict__ part, const float* __restrict__ q_gate,
                               float* __restrict__ out, int H, int ns, int ld) {
    const int tok = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const float* p = part + ((size_t)tok * H + h) * ns * (AHD + 2);
    float M = -INFINITY;
    for (int s = 0; s < ns; s++) M = fmaxf(M, p[s * (AHD + 2)]);  // split 0 is never empty, so M is finite
    float l = 0.f, acc = 0.f;
    for (int s = 0; s < ns; s++) {
        const float* q = p + s * (AHD + 2), w = __expf(q[0] - M);
        l += q[1] * w; acc += q[2 + tid] * w;
    }
    out[((size_t)tok * H + h) * AHD + tid] = q_gate ? acc / l / (1.f + __expf(-q_gate[(size_t)tok * ld + h * 2 * AHD + AHD + tid])) : acc / l;
}

// ---- K7P: prefill chunk attention (flash style, tensor cores, GQA) ----
// Block = (kv head, PR / G tokens): its G query heads x those tokens = PR query rows share every K/V tile of PK keys,
// read once. S = Q.K^T and O += P.V on wmma (fp16 operands: int8 K/V are exact; P carries V's row scale), online
// softmax in fp32, O in shared memory. Causal per row. Needs H / KV to divide PR.
constexpr int PR = 32, PK = 32, PLD = AHD + 8, PSL = PK + 4, PPL = PK + 8;
constexpr int ATTN_PF_SMEM = (PR + 2 * PK) * PLD * 2 + PR * PSL * 4 + PR * PPL * 2 + PR * PLD * 4 + 3 * PR * 4;
__global__ void __launch_bounds__(256) attn_prefill_k(const float* __restrict__ qo, const float* __restrict__ q_gate, KVCache kv,
                                                      float* __restrict__ out, int H, int KV, const int* __restrict__ pos_d,
                                                      int max_t, int ld, int T) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char sm[];
    half* Qs = reinterpret_cast<half*>(sm);     // [PR][PLD]
    half* Ks = Qs + PR * PLD;                    // [PK][PLD]
    half* Vs = Ks + PK * PLD;                    // [PK][PLD]
    float* Ss = reinterpret_cast<float*>(Vs + PK * PLD);  // [PR][PSL] scores
    half* Ps = reinterpret_cast<half*>(Ss + PR * PSL);    // [PR][PPL] probabilities * V scale
    float* Os = reinterpret_cast<float*>(Ps + PR * PPL);  // [PR][PLD]
    float *mrow = Os + PR * PLD, *lrow = mrow + PR, *crow = lrow + PR;
    const int G = H / KV, TT = PR / G, kvh = blockIdx.x, t0 = blockIdx.y * TT, tid = threadIdx.x, warp = tid >> 5;
    const int pos0 = *pos_d, nt = min(TT, T - t0), hi = pos0 + t0 + nt;  // keys [0, hi)
    for (int e = tid; e < PR * AHD; e += 256) {  // row r = token r / G, head kvh * G + r % G
        const int r = e / AHD, d = e % AHD, t = t0 + r / G;
        Qs[r * PLD + d] = __float2half(t < T ? qo[((size_t)t * H + kvh * G + r % G) * AHD + d] : 0.f);
        Os[r * PLD + d] = 0.f;
    }
    if (tid < PR) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
    const int8_t *K = kv.k + (size_t)kvh * max_t * AHD, *V = kv.v + (size_t)kvh * max_t * AHD;
    const float *Ksc = kv.ks + (size_t)kvh * max_t, *Vsc = kv.vs + (size_t)kvh * max_t;
    const float scale = rsqrtf((float)AHD);
    const int r_sm = tid >> 3, q_sm = tid & 7;  // softmax: 8 threads per row, 4 keys each
    const int rpos = pos0 + t0 + min(r_sm / G, nt - 1);  // padding rows copy the last token's position
    for (int k0 = 0; k0 < hi; k0 += PK) {
        __syncthreads();  // the previous tile is done with Ks / Vs / Ps
        {
            const int key = tid >> 3, c = (tid & 7) * 32, t = k0 + key;
            uint4 a[2] = {}, b[2] = {};
            if (t < hi) for (int u = 0; u < 2; u++) {
                a[u] = reinterpret_cast<const uint4*>(K + (size_t)t * AHD + c)[u];
                b[u] = reinterpret_cast<const uint4*>(V + (size_t)t * AHD + c)[u];
            }
            const int8_t *ka = reinterpret_cast<const int8_t*>(a), *vb = reinterpret_cast<const int8_t*>(b);
            for (int i = 0; i < 32; i++) { Ks[key * PLD + c + i] = __int2half_rn(ka[i]); Vs[key * PLD + c + i] = __int2half_rn(vb[i]); }
        }
        __syncthreads();
        if (warp < 4) {  // S [PR][PK]: 2 x 2 fragments
            const int i = warp >> 1, j = warp & 1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
            wmma::fill_fragment(s, 0.f);
            for (int kk = 0; kk < AHD; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, Qs + 16 * i * PLD + kk, PLD);
                wmma::load_matrix_sync(fb, Ks + 16 * j * PLD + kk, PLD);
                wmma::mma_sync(s, fa, fb, s);
            }
            wmma::store_matrix_sync(Ss + 16 * i * PSL + 16 * j, s, PSL, wmma::mem_row_major);
        }
        __syncthreads();
        {
            float sv[4], mx = -INFINITY;
            for (int u = 0; u < 4; u++) {
                const int kk = q_sm * 4 + u, t = k0 + kk;
                sv[u] = t <= rpos ? Ss[r_sm * PSL + kk] * Ksc[t] * scale : -INFINITY;
                mx = fmaxf(mx, sv[u]);
            }
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mo = mrow[r_sm], mn = fmaxf(mo, mx), c = __expf(mo - mn);  // key 0 is in tile 0: mn is finite
            float sum = 0.f;
            for (int u = 0; u < 4; u++) {
                const int kk = q_sm * 4 + u, t = k0 + kk;
                const float p = __expf(sv[u] - mn);
                sum += p;
                Ps[r_sm * PPL + kk] = __float2half(t < hi ? p * Vsc[t] : 0.f);
            }
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (q_sm == 0) { mrow[r_sm] = mn; lrow[r_sm] = lrow[r_sm] * c + sum; crow[r_sm] = c; }
        }
        __syncthreads();
        for (int e = tid; e < PR * AHD; e += 256) Os[(e / AHD) * PLD + e % AHD] *= crow[e / AHD];
        __syncthreads();
        for (int i = 0; i < 2; i++)  // O [PR][AHD] += P . V: warp w owns column tiles 2w, 2w+1
            for (int j = 2 * warp; j < 2 * warp + 2; j++) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> o;
                wmma::load_matrix_sync(o, Os + 16 * i * PLD + 16 * j, PLD, wmma::mem_row_major);
                for (int kk = 0; kk < PK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                    wmma::load_matrix_sync(fa, Ps + 16 * i * PPL + kk, PPL);
                    wmma::load_matrix_sync(fb, Vs + kk * PLD + 16 * j, PLD);
                    wmma::mma_sync(o, fa, fb, o);
                }
                wmma::store_matrix_sync(Os + 16 * i * PLD + 16 * j, o, PLD, wmma::mem_row_major);
            }
    }
    __syncthreads();
    for (int e = tid; e < PR * AHD; e += 256) {
        const int r = e / AHD, d = e % AHD, tl = r / G, t = t0 + tl, h = kvh * G + r % G;
        if (tl >= nt) continue;
        const float g = q_gate[(size_t)t * ld + h * 2 * AHD + AHD + d];
        out[((size_t)t * H + h) * AHD + d] = Os[r * PLD + d] / lrow[r] / (1.f + __expf(-g));
    }
}

inline void attn_prefill(const float* qo, const float* q, KVCache kv, float* out, int H, int KV, const int* pos_d, int max_t,
                         int ld, int T, cudaStream_t st) {
    static bool once = [] { CK(cudaFuncSetAttribute(attn_prefill_k, cudaFuncAttributeMaxDynamicSharedMemorySize, ATTN_PF_SMEM)); return true; }();
    (void)once;
    const int tt = PR / (H / KV);
    attn_prefill_k<<<dim3(KV, (T + tt - 1) / tt), 256, ATTN_PF_SMEM, st>>>(qo, q, kv, out, H, KV, pos_d, max_t, ld, T);
}

// ---- K7F (local): prefill chunk attention, FlashAttention-2 style on mma.sync, GQA 8 ----
// attn_prefill_k shares each K/V tile among 32 query rows (4 tokens), so a long context is read from VRAM once per 4
// prompt tokens and per kv head. Here a block = (kv head, FT = 16 tokens): its 8 query heads x 16 tokens = 128 rows,
// 8 warps x 16 rows, share every tile of FK = 64 keys. K and V stay int8 in shared memory (V transposed) and are
// widened to fp16 in registers; S and O live in registers (fp32), Q in shared memory (fp16). Row r of a warp's 16 is
// head r % 8 of the warp's token 2w + r / 8. The Q.K sums run over a permuted d, and the P.V sums over permuted keys,
// so that each fragment is one 32-bit shared load: the same permutation on both operands leaves the sums unchanged.
// Shared memory chunks are XOR-swizzled so a warp's fragment loads hit distinct banks.
constexpr int FT = 16, FK = 64, FA_ROWS = FT * 8, FA_THREADS = 256;
constexpr int FA_SMEM = FA_ROWS * AHD * 2 + FK * AHD + AHD * FK + 2 * FK * 4;  // Q fp16, K int8, V^T int8, 2 scale rows
constexpr int FA_SMEM_TQ = FA_SMEM + 2 * FK * 4 + 32;  // turbo: + K half ratio, second V scale row, code tables

__device__ __forceinline__ uint32_t fa_h2u(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
// 4 signed bytes -> two fp16x2 (bytes 0,1 and 2,3), exact: 0x64XX is 1024 + XX in fp16, minus 1024 + 128
__device__ __forceinline__ void fa_i8x4(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t u = w ^ 0x80808080u;
    uint32_t l = __byte_perm(u, 0x64646464u, 0x4140), h = __byte_perm(u, 0x64646464u, 0x4342);
    const uint32_t off = 0x64806480u;  // fp16x2 {1152, 1152}
    half2 lh = __hsub2(*reinterpret_cast<half2*>(&l), *reinterpret_cast<const half2*>(&off));
    half2 hh = __hsub2(*reinterpret_cast<half2*>(&h), *reinterpret_cast<const half2*>(&off));
    lo = fa_h2u(lh); hi = fa_h2u(hh);
}
// mma.sync m16n8k16 needs sm_80+. The sm_75 part of the fatbin compiles to a trap: attn_fa_k is never launched there
// (fa_supported() on the host; RTX 20 runs attn_prefill_k, or the per-token kernel with turbo KV).
__device__ __forceinline__ void fa_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    __trap();
#else
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
// K rows' 16-byte chunks are XORed with ksw(key): the 8 keys a fragment load reads (key 16i + 4(g/2) + g%2 + 2(j%2),
// g = 0..7) get 8 different values
__device__ __forceinline__ int fa_ksw(int key) { return (key & 1) | ((key >> 1) & 6); }

// TB (turbo KV): the tiles hold the centroids' int8 codes (TQ_I4 / TQ_I3), so the inner loops are int8's. A K row has
// one norm per half: S accumulates half 0 (d < 128), is multiplied by norm0 / norm1, then half 1 is added and the sum
// multiplied by norm1 (with the code scale). V's norm per half goes into two copies of P (dims < 128 and >= 128).
// No gate when q_gate is null (turbo: turbo_out_k rotates the output back first).
template <bool TB>
__global__ void __launch_bounds__(FA_THREADS, 1) attn_fa_k(const float* __restrict__ qo, const float* __restrict__ q_gate, KVCache kv,
                                                           float* __restrict__ out, int H, int KV, const int* __restrict__ pos_d,
                                                           int max_t, int ld, int T) {
    extern __shared__ __align__(16) unsigned char sm[];
    half* Qs = reinterpret_cast<half*>(sm);                       // [128][AHD], 8-half chunks XOR (row & 7)
    int8_t* Ks = reinterpret_cast<int8_t*>(Qs + FA_ROWS * AHD);  // [FK][AHD], 16-byte chunks XOR fa_ksw(key)
    int8_t* Vt = Ks + FK * AHD;                                   // [AHD][FK] (V transposed), 16-byte chunks XOR (dim >> 1) & 3
    float* Ksc = reinterpret_cast<float*>(Vt + AHD * FK);         // [FK] K scale * softmax scale * log2(e)
    float* Vsc = Ksc + FK;                                        // [FK] V scale (turbo: of dims < 128)
    float* Kr = Vsc + FK;                                         // [FK] turbo: K norm half 0 / half 1
    float* Vsc1 = Kr + FK;                                        // [FK] turbo: V scale of dims >= 128
    int8_t* ci4 = reinterpret_cast<int8_t*>(Vsc1 + FK);           // [16] + [8] turbo: code tables
    int8_t* ci3 = ci4 + 16;
    constexpr int G = 8;
    if (TB && threadIdx.x < 16) ci4[threadIdx.x] = TQ_I4[threadIdx.x];
    if (TB && threadIdx.x < 8) ci3[threadIdx.x] = TQ_I3[threadIdx.x];
    const int kvh = blockIdx.x, t0 = blockIdx.y * FT, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, tg = lane & 3;
    const int pos0 = *pos_d, nt = min(FT, T - t0), hi = pos0 + t0 + nt;  // keys [0, hi)
    for (int e = tid; e < FA_ROWS * AHD / 4; e += FA_THREADS) {  // Q, row r = token r / 8, head kvh * 8 + r % 8
        const int r = e / (AHD / 4), d = (e % (AHD / 4)) * 4, tl = r / G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tl < nt) v = *reinterpret_cast<const float4*>(qo + ((size_t)(t0 + tl) * H + kvh * G + r % G) * AHD + d);
        uint2 u;
        u.x = fa_h2u(__floats2half2_rn(v.x, v.y)); u.y = fa_h2u(__floats2half2_rn(v.z, v.w));
        *reinterpret_cast<uint2*>(Qs + r * AHD + (((d >> 3) ^ (r & 7)) << 3) + (d & 7)) = u;
    }
    const int8_t *Kg = kv.k + (size_t)kvh * max_t * (TB ? TQ_KB : AHD), *Vg = kv.v + (size_t)kvh * max_t * (TB ? TQ_VB : AHD);
    const float *Kscg = kv.ks + (size_t)kvh * max_t * (TB ? 2 : 1), *Vscg = kv.vs + (size_t)kvh * max_t * (TB ? 2 : 1);
    const float sl2 = rsqrtf((float)AHD) * 1.4426950408889634f;
    // this thread's two rows: A = head g of token 2w, B = head g of token 2w + 1 (padding tokens: the last real position)
    const int rA = 16 * w + g, rB = rA + 8;
    const int pA = min(pos0 + t0 + 2 * w, hi - 1), pB = min(pos0 + t0 + 2 * w + 1, hi - 1);
    float o[AHD / 8][4];
#pragma unroll
    for (int i = 0; i < AHD / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;  // lA, lB: this thread's part of the row sums
    for (int k0 = 0; k0 < hi; k0 += FK) {
        __syncthreads();  // Q is written (first tile) / the previous tile's readers are done
        if (!TB) for (int e = tid; e < FK * (AHD / 16); e += FA_THREADS) {  // K tile, 16-byte chunks
            const int key = e >> 4, c = e & 15, t = k0 + key;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < hi) v = *reinterpret_cast<const uint4*>(Kg + (size_t)t * AHD + c * 16);
            *reinterpret_cast<uint4*>(Ks + key * AHD + ((c ^ fa_ksw(key)) << 4)) = v;
        }
        if (TB) {  // turbo V rows, raw, into Ks (K is loaded after the transposition below)
            for (int e = tid; e < FK * (TQ_VB / 16); e += FA_THREADS) {
                const int key = e / (TQ_VB / 16), c = e % (TQ_VB / 16), t = k0 + key;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (t < hi) v = *reinterpret_cast<const uint4*>(Vg + (size_t)t * TQ_VB + c * 16);
                *reinterpret_cast<uint4*>(Ks + key * TQ_VB + c * 16) = v;
            }
            __syncthreads();
        }
        for (int e = tid; e < (FK / 4) * (AHD / 4); e += FA_THREADS) {  // V tile, 4 keys x 4 dims per item, transposed
            const int key = (e / (AHD / 4)) * 4, d4 = (e % (AHD / 4)) * 4;
            uint32_t r[4];
            if (TB) {  // turbo V: dims d4 .. d4 + 3 are one byte of 2-bit parts and a nibble of high bits
                const int bq = (d4 >> 7) * 32 + ((d4 & 127) >> 2), bg = 64 + (d4 >> 7) * 16 + ((d4 & 127) >> 3), gs = d4 & 4;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    r[i] = 0u;
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(Ks) + (key + i) * TQ_VB;  // staged above
                    const uint32_t qb = row[bq], gb = row[bg] >> gs;
#pragma unroll
                    for (int k = 0; k < 4; k++)
                        r[i] |= (uint32_t)(uint8_t)ci3[((qb >> (2 * k)) & 3) | (((gb >> k) & 1) << 2)] << (8 * k);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; i++) r[i] = k0 + key + i < hi ? *reinterpret_cast<const uint32_t*>(Vg + (size_t)(k0 + key + i) * AHD + d4) : 0u;
            }
            const uint32_t lo01 = __byte_perm(r[0], r[1], 0x5140), lo23 = __byte_perm(r[2], r[3], 0x5140);
            const uint32_t hi01 = __byte_perm(r[0], r[1], 0x7362), hi23 = __byte_perm(r[2], r[3], 0x7362);
            const uint32_t col[4] = {__byte_perm(lo01, lo23, 0x5410), __byte_perm(lo01, lo23, 0x7632),
                                     __byte_perm(hi01, hi23, 0x5410), __byte_perm(hi01, hi23, 0x7632)};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int dim = d4 + j;
                *reinterpret_cast<uint32_t*>(Vt + dim * FK + (((key >> 4) ^ ((dim >> 1) & 3)) << 4) + (key & 15)) = col[j];
            }
        }
        if (TB) __syncthreads();  // the raw V rows in Ks are read: the K tile goes there now
        if (TB) for (int e = tid; e < FK * (TQ_KB / 16); e += FA_THREADS) {  // turbo K: 16 nibble bytes -> 32 codes
            const int key = e >> 3, ci = e & 7, t = k0 + key;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < hi) v = *reinterpret_cast<const uint4*>(Kg + (size_t)t * TQ_KB + ci * 16);
            const uint32_t in[4] = {v.x, v.y, v.z, v.w};
            uint32_t o8[8];
#pragma unroll
            for (int wi = 0; wi < 4; wi++)
#pragma unroll
                for (int hw = 0; hw < 2; hw++) {  // 2 input bytes -> 4 codes
                    const uint32_t x = in[wi] >> (16 * hw);
                    o8[wi * 2 + hw] = (uint32_t)(uint8_t)ci4[x & 15] | ((uint32_t)(uint8_t)ci4[(x >> 4) & 15] << 8) |
                                      ((uint32_t)(uint8_t)ci4[(x >> 8) & 15] << 16) | ((uint32_t)(uint8_t)ci4[(x >> 12) & 15] << 24);
                }
            *reinterpret_cast<uint4*>(Ks + key * AHD + (((2 * ci) ^ fa_ksw(key)) << 4)) = make_uint4(o8[0], o8[1], o8[2], o8[3]);
            *reinterpret_cast<uint4*>(Ks + key * AHD + (((2 * ci + 1) ^ fa_ksw(key)) << 4)) = make_uint4(o8[4], o8[5], o8[6], o8[7]);
        }
        if (tid < FK) {
            const int t = k0 + tid;
            if (TB) {
                const float k0n = t < hi ? Kscg[(size_t)t * 2] : 0.f, k1n = t < hi ? fmaxf(Kscg[(size_t)t * 2 + 1], 1e-30f) : 1.f;
                Kr[tid] = k0n / k1n;
                Ksc[tid] = t < hi ? k1n * TQ_K4 * sl2 : 0.f;
                Vsc[tid] = t < hi ? Vscg[(size_t)t * 2] * TQ_K3 : 0.f;
                Vsc1[tid] = t < hi ? Vscg[(size_t)t * 2 + 1] * TQ_K3 : 0.f;
            } else {
                Ksc[tid] = t < hi ? Kscg[t] * sl2 : 0.f;
                Vsc[tid] = t < hi ? Vscg[t] : 0.f;
            }
        }
        __syncthreads();
        // S = Q.K^T for 8 n-tiles of 8 keys; tile j, column n is key 16(j/2) + 4(n/2) + n%2 + 2(j%2)
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll 2
        for (int ks = 0; ks < AHD / 16; ks++) {  // d = 16 ks + 4 tg .. + 3 for this thread's k-indices
            if (TB && ks == AHD / 32) {  // turbo: half 0 done, scale it by norm0 / norm1 (the end multiplies by norm1)
#pragma unroll
                for (int j = 0; j < 8; j++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const float rr = Kr[16 * (j >> 1) + 4 * tg + e + 2 * (j & 1)];
                        s[j][e] *= rr; s[j][2 + e] *= rr;
                    }
            }
            const int c = 2 * ks + (tg >> 1);
            const uint2 qa = *reinterpret_cast<const uint2*>(Qs + rA * AHD + ((c ^ (rA & 7)) << 3) + (tg & 1) * 4);
            const uint2 qb = *reinterpret_cast<const uint2*>(Qs + rB * AHD + ((c ^ (rB & 7)) << 3) + (tg & 1) * 4);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int key = 16 * (j >> 1) + 4 * (g >> 1) + (g & 1) + 2 * (j & 1);
                uint32_t b0, b1;
                fa_i8x4(*reinterpret_cast<const uint32_t*>(Ks + key * AHD + ((ks ^ fa_ksw(key)) << 4) + 4 * tg), b0, b1);
                fa_mma(s[j], qa.x, qb.x, qa.y, qb.y, b0, b1);
            }
        }
        // scale (K's row scale, 1/sqrt(d), log2 e), causal mask, online softmax in base 2
        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int kk = 16 * (j >> 1) + 4 * tg + e + 2 * (j & 1), t = k0 + kk;
                const float sc = Ksc[kk];
                s[j][e]     = t <= pA ? s[j][e] * sc     : -INFINITY;
                s[j][2 + e] = t <= pB ? s[j][2 + e] * sc : -INFINITY;
                mxA = fmaxf(mxA, s[j][e]); mxB = fmaxf(mxB, s[j][2 + e]);
            }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
        const float nA = fmaxf(mA, mxA), nB = fmaxf(mB, mxB);  // key 0 is in tile 0: finite from the first tile on
        const float cA = exp2f(mA - nA), cB = exp2f(mB - nB);  // first tile: exp2(-inf) = 0
        mA = nA; mB = nB;
        lA *= cA; lB *= cB;
#pragma unroll
        for (int i = 0; i < AHD / 8; i++) { o[i][0] *= cA; o[i][1] *= cA; o[i][2] *= cB; o[i][3] *= cB; }
        // per 16-key step p: P (times V's row scale) as an A fragment, then O += P.V for every n-tile i
        // (dims 8i .. 8i + 7; B column n = dim 8i + n, its k-indices = keys 16p + 4tg .. + 3)
#pragma unroll
        for (int p = 0; p < 4; p++) {
            uint32_t pa[4], pb[4];  // {row A keys +0,1}, {row B keys +0,1}, {row A keys +2,3}, {row B keys +2,3}; pb: turbo, dims >= 128
#pragma unroll
            for (int h = 0; h < 2; h++) {  // tile 2p + h: keys 16p + 4tg + 2h + {0, 1}
                const int j = 2 * p + h, kk = 16 * p + 4 * tg + 2 * h;
                const float a0 = exp2f(s[j][0] - nA), a1 = exp2f(s[j][1] - nA);
                const float b0 = exp2f(s[j][2] - nB), b1 = exp2f(s[j][3] - nB);
                lA += a0 + a1; lB += b0 + b1;
                const float v0 = Vsc[kk], v1 = Vsc[kk + 1];
                pa[2 * h]     = fa_h2u(__floats2half2_rn(a0 * v0, a1 * v1));
                pa[2 * h + 1] = fa_h2u(__floats2half2_rn(b0 * v0, b1 * v1));
                if (TB) {
                    const float w0 = Vsc1[kk], w1 = Vsc1[kk + 1];
                    pb[2 * h]     = fa_h2u(__floats2half2_rn(a0 * w0, a1 * w1));
                    pb[2 * h + 1] = fa_h2u(__floats2half2_rn(b0 * w0, b1 * w1));
                }
            }
#pragma unroll
            for (int i = 0; i < AHD / 8; i++) {
                const int dim = 8 * i + g;
                uint32_t b0, b1;
                fa_i8x4(*reinterpret_cast<const uint32_t*>(Vt + dim * FK + ((p ^ ((dim >> 1) & 3)) << 4) + 4 * tg), b0, b1);
                if (TB && i >= AHD / 16) fa_mma(o[i], pb[0], pb[1], pb[2], pb[3], b0, b1);
                else fa_mma(o[i], pa[0], pa[1], pa[2], pa[3], b0, b1);
            }
        }
    }
    lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    const int h = kvh * G + g;
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
        const int tl = 2 * w + rr;
        if (tl >= nt) continue;
        const size_t t = (size_t)(t0 + tl);
        const float il = 1.f / (rr ? lB : lA);
#pragma unroll
        for (int i = 0; i < AHD / 8; i++) {
            const int d = 8 * i + 2 * tg;
            float2 r;
            r.x = o[i][2 * rr] * il;
            r.y = o[i][2 * rr + 1] * il;
            if (q_gate) {
                const float2 gt = *reinterpret_cast<const float2*>(q_gate + t * ld + h * 2 * AHD + AHD + d);
                r.x /= 1.f + __expf(-gt.x);
                r.y /= 1.f + __expf(-gt.y);
            }
            *reinterpret_cast<float2*>(out + (t * H + h) * AHD + d) = r;
        }
    }
}

inline bool attn_fa_on() {  // MOEX_FA=0: the original attn_prefill_k (A/B; turbo KV always uses attn_fa_k, see attn_decode)
    static const bool on = !(getenv("MOEX_FA") && atoi(getenv("MOEX_FA")) == 0);
    return on;
}
// attn_fa_k needs mma.sync m16n8k16 and ~97 KB of shared memory per block: compute capability 8.0+ (RTX 30 and newer).
// Asked per call (cheap) so a process on several GPUs answers for the current one.
inline bool fa_supported() {
    static int cc[16] = {};  // major compute capability per device, 0 = not asked yet
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) return false;
    if (!cc[dev]) CK(cudaDeviceGetAttribute(&cc[dev], cudaDevAttrComputeCapabilityMajor, dev));
    return cc[dev] >= 8;
}
inline void attn_fa(const float* qo, const float* q, KVCache kv, float* out, int H, int KV, const int* pos_d, int max_t,
                    int ld, int T, cudaStream_t st) {
    if (!fa_supported()) {  // before sm_80: int8 -> attn_prefill_k; turbo (no attn_prefill_k path) -> the per-token kernel
        if (kv.turbo) attn_decode_k<<<dim3(H, T, 1), AHD, 0, st>>>(qo, q, kv, out, H, KV, pos_d, max_t, ld, nullptr);
        else attn_prefill(qo, q, kv, out, H, KV, pos_d, max_t, ld, T, st);
        return;
    }
    static bool once = [] {
        CK(cudaFuncSetAttribute(attn_fa_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, FA_SMEM));
        CK(cudaFuncSetAttribute(attn_fa_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, FA_SMEM_TQ));
        return true;
    }();
    (void)once;
    if (kv.turbo) attn_fa_k<true><<<dim3(KV, (T + FT - 1) / FT), FA_THREADS, FA_SMEM_TQ, st>>>(qo, q, kv, out, H, KV, pos_d, max_t, ld, T);
    else attn_fa_k<false><<<dim3(KV, (T + FT - 1) / FT), FA_THREADS, FA_SMEM, st>>>(qo, q, kv, out, H, KV, pos_d, max_t, ld, T);
}

// turbo: the attention output back from the WHT domain (V was stored rotated), then the gate. Block = (head, token).
__global__ void turbo_out_k(float* __restrict__ out, const float* __restrict__ q_gate, int H, int ld) {
    if (g_skip) return;
    __shared__ float sh[AHD];
    const int h = blockIdx.x, tok = blockIdx.y, d = threadIdx.x;
    float* o = out + ((size_t)tok * H + h) * AHD;
    const float x = tq_wht(o[d], sh, 1);
    o[d] = x / (1.f + __expf(-q_gate[(size_t)tok * ld + h * 2 * AHD + AHD + d]));
}

// ---- K7G: decode attention, GQA: one block per (kv head, token, split) for all 8 query heads of the group ----
// K and V are read once per kv head instead of once per query head. Keys in tiles of 256: thread i scores key i for
// all 8 heads, warp h runs head h's online softmax, thread d accumulates dim d of P.V for all 8 heads. Writes the same
// partials {m, l, acc[HD]} as attn_decode_k (merged by attn_combine_k). Needs H / KV == GQ.
constexpr int GQ = 8, GT = 256;
// sel / seln (QSA, optional): token tok attends to the cells sel[tok * IDX_SELMAX ..][0, seln[tok]) instead of 0 .. pos;
// seln[tok] = -1 keeps 0 .. pos (and the arithmetic of the dense path).
__global__ void __launch_bounds__(256) attn_gqa_k(const float* __restrict__ qo, KVCache kv, int H, int KV,
                                                  const int* __restrict__ pos_d, int max_t, float* __restrict__ part,
                                                  const int* __restrict__ sel = nullptr, const int* __restrict__ seln = nullptr) {
    __shared__ __align__(16) float qs[GQ][AHD];  // the group's queries
    __shared__ __align__(16) float ps[GT][GQ];   // scores, then probabilities * V scale, [key][head]
    __shared__ float cs[GQ], ms[GQ], ls[GQ];
    __shared__ float c4[16], c3[8];  // turbo: the centroid values
    const int nsel = sel ? seln[blockIdx.y] : -1;
    const int* cl = nsel >= 0 ? sel + (size_t)blockIdx.y * IDX_SELMAX : nullptr;  // the cells, or 0 .. pos
    const int tok = blockIdx.y, T = cl ? nsel : *pos_d + tok + 1, ns = gridDim.z, L = (T + ns - 1) / ns;
    const int lo = blockIdx.z * L, hi = min(T, lo + L), kvh = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (int h = 0; h < GQ; h++) qs[h][tid] = qo[((size_t)tok * H + kvh * GQ + h) * AHD + tid];
    if (tid < 16) c4[tid] = TQ_I4[tid] * TQ_K4;
    if (tid < 8) c3[tid] = TQ_I3[tid] * TQ_K3;
    const bool tb = kv.turbo;
    const int vq = (tid >> 7) * 32 + ((tid & 127) >> 2), vsh = 2 * (tid & 3), vg = 64 + (tid >> 7) * 16 + ((tid & 127) >> 3), vgb = tid & 7;
    const int8_t *K = kv.k + (size_t)kvh * max_t * AHD, *V = kv.v + (size_t)kvh * max_t * AHD;
    const float *Ks = kv.ks + (size_t)kvh * max_t, *Vs = kv.vs + (size_t)kvh * max_t;
    const float scale = rsqrtf((float)AHD);
    float acc[GQ] = {}, m = -INFINITY, l = 0.f;  // m, l: head wid's, the same in every lane
    __syncthreads();
    for (int t0 = lo; t0 < hi; t0 += GT) {
        const int n = min(GT, hi - t0);
        if (tid < n && tb) {  // turbo K: per half, the nibbles' centroids against the 8 queries, times the half's norm
            const size_t row = (size_t)kvh * max_t + (cl ? cl[t0 + tid] : t0 + tid);
            const uint4* kr = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(kv.k) + row * TQ_KB);
            float s[GQ] = {};
            for (int hb = 0; hb < 2; hb++) {
                float sb[GQ] = {};
                for (int c = 0; c < 4; c++) {  // 16 bytes = dims hb*128 + c*32 .. + 31
                    const uint4 u = kr[hb * 4 + c];
                    const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int wi = 0; wi < 4; wi++)
#pragma unroll
                        for (int k = 0; k < 8; k += 4) {  // 4 dims from 2 bytes
                            const uint32_t x = w4[wi] >> (4 * k);
                            const float k0 = c4[x & 15], k1 = c4[(x >> 4) & 15], k2 = c4[(x >> 8) & 15], k3 = c4[(x >> 12) & 15];
                            const int d = hb * 128 + c * 32 + wi * 8 + k;
#pragma unroll
                            for (int h = 0; h < GQ; h++) {
                                const float4 qv = *reinterpret_cast<const float4*>(&qs[h][d]);
                                sb[h] += k0 * qv.x + k1 * qv.y + k2 * qv.z + k3 * qv.w;
                            }
                        }
                }
                const float nb = kv.ks[row * 2 + hb];
#pragma unroll
                for (int h = 0; h < GQ; h++) s[h] += sb[h] * nb;
            }
            const float sc = scale;
            for (int h = 0; h < GQ; h++) ps[tid][h] = s[h] * sc;
        } else if (tid < n) {
            const uint4* kr = reinterpret_cast<const uint4*>(K + (size_t)(cl ? cl[t0 + tid] : t0 + tid) * AHD);
            float s[GQ] = {};
            for (int c = 0; c < AHD / 16; c++) {
                const uint4 u = kr[c];
                const int8_t* b = reinterpret_cast<const int8_t*>(&u);
#pragma unroll
                for (int j = 0; j < 16; j += 4)
#pragma unroll
                    for (int h = 0; h < GQ; h++) {
                        const float4 qv = *reinterpret_cast<const float4*>(&qs[h][c * 16 + j]);
                        s[h] += b[j] * qv.x + b[j + 1] * qv.y + b[j + 2] * qv.z + b[j + 3] * qv.w;
                    }
            }
            const float sc = Ks[cl ? cl[t0 + tid] : t0 + tid] * scale;
            for (int h = 0; h < GQ; h++) ps[tid][h] = s[h] * sc;
        }
        __syncthreads();
        {
            float mx = -INFINITY;
            for (int i = lane; i < n; i += 32) mx = fmaxf(mx, ps[i][wid]);
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mn = fmaxf(m, mx), c = __expf(m - mn);  // m = -inf on the first tile: c = 0
            float sum = 0.f;
            for (int i = lane; i < n; i += 32) { const float e = __expf(ps[i][wid] - mn); sum += e; ps[i][wid] = tb ? e : e * Vs[cl ? cl[t0 + i] : t0 + i]; }
            l = l * c + warp_sum(sum);
            m = mn;
            if (lane == 0) cs[wid] = c;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < GQ; h++) acc[h] *= cs[h];
        for (int i = 0; i < n; i++) {
            const size_t ci = cl ? cl[t0 + i] : t0 + i;
            const uint8_t* r = reinterpret_cast<const uint8_t*>(kv.v) + ((size_t)kvh * max_t + ci) * TQ_VB;
            const float* vn = kv.vs + ((size_t)kvh * max_t + ci) * 2 + (tid >> 7);
            const float v = tb ? c3[((r[vq] >> vsh) & 3) | (((r[vg] >> vgb) & 1) << 2)] * vn[0] : (float)V[ci * AHD + tid];
            const float4 p0 = *reinterpret_cast<const float4*>(&ps[i][0]), p1 = *reinterpret_cast<const float4*>(&ps[i][4]);
            acc[0] += p0.x * v; acc[1] += p0.y * v; acc[2] += p0.z * v; acc[3] += p0.w * v;
            acc[4] += p1.x * v; acc[5] += p1.y * v; acc[6] += p1.z * v; acc[7] += p1.w * v;
        }
        __syncthreads();  // ps is overwritten by the next tile
    }
    if (lane == 0) { ms[wid] = m; ls[wid] = l; }
    __syncthreads();
    for (int h = 0; h < GQ; h++) {  // an empty split (T < ns) leaves m = -inf, l = 0, acc = 0
        float* p = part + (((size_t)tok * H + kvh * GQ + h) * ns + blockIdx.z) * (AHD + 2);
        p[2 + tid] = acc[h];
        if (tid == 0) { p[0] = ms[h]; p[1] = ls[h]; }
    }
}

// pos_d: device int, the position of the first token, so the same launch can be replayed from a graph at any position.
// T tokens (a prefill chunk): q/k/v rows have stride ld; all K/V are appended before any token attends.
// ns > 1 needs part = T * H * ns * (AHD + 2) floats. Chunks of > 2 rows: attn_prefill_k (the MTP round's 2 rows and
// decode keep attn_decode_k).
inline void attn_decode(const float* q, const float* k, const float* v, const half* qn, const half* kn,
                        float* qo, KVCache kv, float* out, int H, int KV, const int* pos_d, int max_t,
                        int rot, float theta, float eps, int T, int ld, cudaStream_t st = 0, float* part = nullptr, int ns = 1) {
    qk_norm_rope_k<<<dim3(H + KV, T), AHD, 0, st>>>(q, k, v, qn, kn, qo, kv, H, KV, pos_d, max_t, rot, theta, eps, ld);
    const float* gate = kv.turbo ? nullptr : q;  // turbo: the output is gated after turbo_out_k rotates it back
    if (T > 2 && ns == 1 && H / KV == 8 && (attn_fa_on() || kv.turbo) && fa_supported()) attn_fa(qo, gate, kv, out, H, KV, pos_d, max_t, ld, T, st);
    else if (T > 2 && ns == 1 && PR % (H / KV) == 0 && !kv.turbo) attn_prefill(qo, q, kv, out, H, KV, pos_d, max_t, ld, T, st);
    else if (ns > 1 && H / KV == GQ) {
        attn_gqa_k<<<dim3(KV, T, ns), GT, 0, st>>>(qo, kv, H, KV, pos_d, max_t, part);
        attn_combine_k<<<dim3(H, T), AHD, 0, st>>>(part, gate, out, H, ns, ld);
    } else {
        attn_decode_k<<<dim3(H, T, ns), AHD, 0, st>>>(qo, gate, kv, out, H, KV, pos_d, max_t, ld, part);
        if (ns > 1) attn_combine_k<<<dim3(H, T), AHD, 0, st>>>(part, gate, out, H, ns, ld);
    }
    if (kv.turbo) turbo_out_k<<<dim3(H, T), AHD, 0, st>>>(out, q, H, ld);
}

// QSA attention (Qwen4): T rows over their selected cells (sel / seln from idx_select_k; -1 = all), ns splits.
// part = T * H * ns * (AHD + 2) floats.
inline void attn_sel(const float* q, const float* k, const float* v, const half* qn, const half* kn,
                     float* qo, KVCache kv, float* out, int H, int KV, const int* pos_d, int max_t,
                     int rot, float theta, float eps, int T, int ld, cudaStream_t st, float* part, int ns,
                     const int* sel, const int* seln) {
    qk_norm_rope_k<<<dim3(H + KV, T), AHD, 0, st>>>(q, k, v, qn, kn, qo, kv, H, KV, pos_d, max_t, rot, theta, eps, ld);
    const float* gate = kv.turbo ? nullptr : q;
    attn_gqa_k<<<dim3(KV, T, ns), GT, 0, st>>>(qo, kv, H, KV, pos_d, max_t, part, sel, seln);
    attn_combine_k<<<dim3(H, T), AHD, 0, st>>>(part, gate, out, H, ns, ld);
    if (kv.turbo) turbo_out_k<<<dim3(H, T), AHD, 0, st>>>(out, q, H, ld);
}

inline KVCache kv_alloc(int KV, int max_t, int turbo = 0) {
    KVCache c;
    c.turbo = turbo;
    const size_t kb = turbo ? TQ_KB : AHD, vb = turbo ? TQ_VB : AHD, ns = turbo ? 2 : 1;  // bytes per row, norms / scales per row
    CK(cudaMalloc(&c.k, (size_t)KV * max_t * kb)); CK(cudaMalloc(&c.v, (size_t)KV * max_t * vb));
    CK(cudaMalloc(&c.ks, (size_t)KV * max_t * ns * 4)); CK(cudaMalloc(&c.vs, (size_t)KV * max_t * ns * 4));
    return c;
}
inline size_t kv_bytes(int KV, int max_t, int turbo) {
    return (size_t)KV * max_t * (turbo ? TQ_KB + TQ_VB + 16 : 2 * AHD + 8);
}

__global__ void set_int_k(int* p, int v) { *p = v; }

// ---- K8: Gated DeltaNet decode ----
// Conv: causal depthwise conv (kernel CK) over C channels with a carried ring [C][CK-1], then SiLU.
// T tokens in order (T = 1 for decode, a chunk for prefill). qkv rows have stride ld; out is [T][C].
// ring0 (optional, T > 1): the ring after each token but the last (token t at ring0 + t * rstride), so the MTP round can
// drop the tokens after any accepted one (rejected drafts)
__global__ void dn_conv_k(const float* __restrict__ qkv, int ld, const half* __restrict__ w, float* __restrict__ ring,
                          float* __restrict__ out, int C, int CKn, int T, float* __restrict__ ring0 = nullptr, size_t rstride = 0) {
    if (g_skip) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* rg = ring + (size_t)c * (CKn - 1);
    const half* wc = w + (size_t)c * CKn;
    for (int t = 0; t < T; t++) {
        float x = qkv[(size_t)t * ld + c], acc = __half2float(wc[CKn - 1]) * x;
        for (int i = 0; i < CKn - 1; i++) acc += __half2float(wc[i]) * rg[i];
        for (int i = 0; i < CKn - 2; i++) rg[i] = rg[i + 1];
        rg[CKn - 2] = x;
        out[(size_t)t * C + c] = acc / (1.f + __expf(-acc));
        if (t < T - 1 && ring0) for (int i = 0; i < CKn - 1; i++) ring0[t * rstride + (size_t)c * (CKn - 1) + i] = rg[i];
    }
}

// Recurrence + gated RMSNorm over T tokens. One block per value head, thread = value column (DV threads);
// the state column S[:, v] lives in registers for the whole chunk: S is read once and written once per call.
// conv is [T][C]; z, a, b rows have stride ld; o is [T][VH*DNV].
constexpr int DNK = 128, DNV = 128;
__global__ void dn_recur_k(const float* __restrict__ conv, int C, const float* __restrict__ z,
                           const float* __restrict__ a, const float* __restrict__ b, int ld,
                           const half* __restrict__ A_log, const half* __restrict__ dt_bias,
                           const half* __restrict__ nw, float* __restrict__ S, float* __restrict__ o,
                           int VH, int KH, float eps, int T, float* __restrict__ S0 = nullptr,
                           bool sig_gate = false) {  // S0: the state after token 0; sig_gate: Qwen4's sigmoid output gate
    __shared__ float qs[DNK], ks[DNK];
    const int h = blockIdx.x, v = threadIdx.x, kh = h / (VH / KH);
    const float alog = expf(__half2float(A_log[h])), dtb = __half2float(dt_bias[h]), nwv = __half2float(nw[v]);
    float* Sh = S + (size_t)h * DNK * DNV;
    float col[DNK];
#pragma unroll
    for (int i = 0; i < DNK; i++) col[i] = Sh[i * DNV + v];
    for (int t = 0; t < T; t++) {
    if (g_skip) return;
        const float* cv = conv + (size_t)t * C;
        float qv = cv[kh * DNK + v], kv_ = cv[KH * DNK + kh * DNK + v];  // DNK == DNV == blockDim
        float vin = cv[2 * KH * DNK + h * DNV + v];
        float qn = sqrtf(block_sum(qv * qv) + 1e-6f), kn = sqrtf(block_sum(kv_ * kv_) + 1e-6f);  // also orders qs/ks reuse
        qs[v] = qv / qn * rsqrtf((float)DNK);
        ks[v] = kv_ / kn;
        float beta = 1.f / (1.f + __expf(-b[(size_t)t * ld + h]));
        float ax = a[(size_t)t * ld + h] + dtb;
        float sp = ax > 20.f ? ax : log1pf(expf(ax));
        float eg = expf(-alog * sp);
        __syncthreads();
        float kvs = 0.f;
#pragma unroll
        for (int i = 0; i < DNK; i++) { col[i] *= eg; kvs += ks[i] * col[i]; }
        float delta = (vin - kvs) * beta, out = 0.f;
#pragma unroll
        for (int i = 0; i < DNK; i++) { col[i] += ks[i] * delta; out += qs[i] * col[i]; }
        float r = rsqrtf(block_sum(out * out) / DNV + eps);
        float zz = z[(size_t)t * ld + h * DNV + v];
        const float gate = sig_gate ? 1.f / (1.f + __expf(-zz)) : zz / (1.f + __expf(-zz));
        o[(size_t)t * VH * DNV + h * DNV + v] = out * r * nwv * gate;
        if (t == 0 && S0) {
#pragma unroll
            for (int i = 0; i < DNK; i++) S0[(size_t)h * DNK * DNV + i * DNV + v] = col[i];
        }
    }
#pragma unroll
    for (int i = 0; i < DNK; i++) Sh[i * DNV + v] = col[i];
}

// T tokens through conv + recurrence. qkv, z, a, b: rows of stride ld (one fused projection row per token).
inline void deltanet_core(const float* qkv, const float* z, const float* a, const float* b, int ld,
                          const half* conv_w, const half* A_log, const half* dt_bias, const half* nw,
                          float* ring, float* S, float* conv_scratch, float* o,
                          int C, int CKn, int VH, int KH, float eps, int T = 1, cudaStream_t st = 0,
                          float* S0 = nullptr, float* ring0 = nullptr, size_t rstride = 0, bool sig_gate = false) {
    dn_conv_k<<<(C + 255) / 256, 256, 0, st>>>(qkv, ld, conv_w, ring, conv_scratch, C, CKn, T, ring0, rstride);
    dn_recur_k<<<VH, DNV, 0, st>>>(conv_scratch, C, z, a, b, ld, A_log, dt_bias, nw, S, o, VH, KH, eps, T, S0, sig_gate);
}

// ---- K19: sampling helpers ----
// Repetition penalty (llama.cpp semantics) on the logits of recent distinct tokens, passed by value.
struct TokList { static constexpr int N = 64; int n = 0; int id[N]; };
__global__ void repeat_penalty_k(float* __restrict__ logits, TokList h, float pen) {
    int i = threadIdx.x;
    if (i < h.n) { float l = logits[h.id[i]]; logits[h.id[i]] = l > 0.f ? l / pen : l * pen; }
}
// Candidates for sampling: every logit within `cut` of the maximum (*maxv), compacted (unordered).
struct Cand { int id; float v; };
__global__ void candidates_k(const float* __restrict__ logits, int n, const float* __restrict__ maxv, float cut,
                             Cand* __restrict__ out, int* __restrict__ count, int cap) {
    const float thr = *maxv - cut;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v >= thr) { int k = atomicAdd(count, 1); if (k < cap) out[k] = {i, v}; }
    }
}

// ---- K9: argmax over n floats (ties -> lower index), two passes ----
// xi: candidate indices for x (second pass), or null for x's own positions.
__global__ void argmax_k(const float* __restrict__ x, const int* __restrict__ xi, int n, float* __restrict__ pv, int* __restrict__ pi) {
    __shared__ float sv[32]; __shared__ int si[32];
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (x[i] > bv) { bv = x[i]; bi = xi ? xi[i] : i; }
    for (int o = 16; o; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < blockDim.x / 32; i++) if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        pv[blockIdx.x] = bv; pi[blockIdx.x] = bi;
    }
}
// dst row i = src row ids[i] (row_bytes each; one block per row)
__global__ void gather_rows_k(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, const int* __restrict__ ids, int row_bytes) {
    const uint8_t* s = src + (size_t)ids[blockIdx.x] * row_bytes;
    uint8_t* d = dst + (size_t)blockIdx.x * row_bytes;
    for (int i = threadIdx.x; i < row_bytes; i += blockDim.x) d[i] = s[i];
}
// part[block] = sum exp(x - *mx) over the block's share (softmax denominator; the host adds the ARGMAX_BLOCKS parts)
__global__ void sumexp_k(const float* __restrict__ x, int n, const float* __restrict__ mx, float* part) {
    const float m = *mx;
    float s = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += __expf(x[i] - m);
    s = block_sum(s);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}
// sv: scratch of ARGMAX_BLOCKS+1 floats, si: ARGMAX_BLOCKS ints; the winning index lands in out[0]
constexpr int ARGMAX_BLOCKS = 160;
inline void argmax(const float* x, int n, float* sv, int* si, int* out, cudaStream_t st = 0) {
    argmax_k<<<ARGMAX_BLOCKS, 256, 0, st>>>(x, nullptr, n, sv, si);
    argmax_k<<<1, 256, 0, st>>>(sv, si, ARGMAX_BLOCKS, sv + ARGMAX_BLOCKS, out);
}

// Shared expert added into `out`. gate+up fused [2*SI,H], down [H,SI], sgate F16 [1,H].
// scratch: >= 2*SI + H + 1 floats.
// gate_logit: the shared expert gate's logit, already computed (decode: with the router)
inline void shared_expert_add(const Mat& Wgu, const Mat& Wd, const float* gate_logit,
                              const float* x, float* out, float* scratch, int H, int SI, cudaStream_t st = 0) {
    float *g = scratch, *u = g + SI, *sh = u + SI;
    gemv(Wgu, x, g, H, 2 * SI, st);  // fused [gate; up] -> g, u
    silu_mul_k<<<(SI + 255) / 256, 256, 0, st>>>(g, u, SI);
    gemv(Wd, g, sh, SI, H, st);
    gated_add_k<<<(H + 255) / 256, 256, 0, st>>>(out, sh, gate_logit, H);
}
