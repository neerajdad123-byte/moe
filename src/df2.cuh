// DFlash2 block drafter for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0 weights; the reference
// implementation is Strata's dflash2.cu/.cpp, MIT). The math follows that reference:
//   context  taps [n][5][2048] -> fc (10240->2048) -> hidden_norm -> per layer K (norm + rope) and V -> ring slot pos % 2064
//   block    8 rows: embed(anchor), embed(mask) x 7; per layer
//              rms -> dynamic 2-tap conv (attn_conv_proj / attn_conv_base) -> q,k,v -> q/k norm + rope ->
//              attention over the ring + every block key -> o -> conv+residual -> rms -> conv -> gate/up -> silu*up ->
//              down -> conv+residual -> rms (next layer's input, or the final norm)
//   selector final normed rows 1..7 -> the target's lm_head -> top-16 -> a rank-256 walk between the previous pick and
//            each candidate (Q8_0 predecessor/successor codebooks in host (mapped) memory).
// Weights are stored in the engine's int8 + per-row-scale format and run on its gemv/gemm, so a block forward reads each
// matrix once for all 8 rows.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gguf.h"

constexpr int DF_L = 5, DF_N = 2048, DF_I = 6144, DF_NH = 16, DF_NKV = 2, DF_HD = 128;
constexpr int DF_ROWS = 8, DF_DRAFTS = DF_ROWS - 1, DF_RING = 2064, DF_GROUP = 16;
constexpr int DF_RANK = 256, DF_TOPK = 16;
constexpr int DF_TAPS[DF_L] = {19, 23, 27, 31, 35};
constexpr int DF_CTXMAX = 512;    // prefill: context rows per update (QCH)
constexpr int DF_RPOS = 16384;    // rope table positions

__device__ __forceinline__ float df2_q8_at(const uint8_t* row, int i) {  // ggml Q8_0 row: blocks of fp16 d + 32 int8
    const uint8_t* b = row + (size_t)(i >> 5) * 34;
    return (float)(int8_t)b[2 + (i & 31)] * __half2float(__ushort_as_half(*(const uint16_t*)b));
}

__global__ void df2_tap_rows_k(const float* __restrict__ R, float* __restrict__ out, int out_stride, int n, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= n) return;
    float s = 0.f;
    for (int c = 0; c < hc; ++c) s += R[((size_t)r * hc + c) * n + i];
    out[(size_t)r * out_stride + i] = s * (1.f / hc);
}

// y[r][d] = x[r][d] * rsqrt(mean(x^2)+eps) * w[d]  (plain RMSNorm, Qwen3 style: no (1+w))
__global__ void df2_rms_k(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int D, float eps) {
    const int r = blockIdx.x;
    const float* xp = x + (size_t)r * D;
    float* yp = y + (size_t)r * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xp[i] * xp[i];
    ss = block_sum(ss);
    const float sc = rsqrtf(ss / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yp[i] = xp[i] * sc * w[i];
}

// out[b][c] = sum_{o<2, b-o>=0} (base[o][c] + dyn[b*dyn_stride + o*groups + c/group]) * x[(b-o)][c] (+ resid)
__global__ void df2_conv_k(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                           const float* __restrict__ resid, float* __restrict__ out, int rows, int H, int group) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H, c = i - b * H, g = c / group, G = H / group;
    float acc = 0.f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t)b * dyn_stride + o * G + g];
        acc = fmaf(k, x[(size_t)(b - o) * H + c], acc);
    }
    out[i] = (resid ? resid[i] : 0.f) + acc;
}

__global__ void df2_swiglu_k(const float* __restrict__ gate, int gstride, float* __restrict__ out, int rows, int I) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * I) return;
    const int r = i / I;
    const float g = gate[(size_t)r * gstride + (i - r * I)];
    out[i] = g / (1.f + __expf(-g)) * gate[(size_t)r * gstride + I + (i - r * I)];
}

// per (row, head): out = rope(rmsnorm(in) * gamma); in rows are in_stride floats apart, out is [row][heads][128]
__global__ void df2_qk_norm_rope_k(const float* __restrict__ in, int in_stride, const float* __restrict__ gamma,
                                   const float* __restrict__ rope, float* __restrict__ out, int pos0, int heads, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float y[DF_HD];
    const float x = in[(size_t)r * in_stride + h * DF_HD + d];
    float ss = block_sum(x * x);
    const float v = x * rsqrtf(ss / (float)DF_HD + eps) * gamma[d];
    y[d] = v;
    __syncthreads();
    const int p = pos0 + r, i = d & 63;
    const float c = rope[(size_t)(p * 2 + 0) * 64 + i], s = rope[(size_t)(p * 2 + 1) * 64 + i];
    out[((size_t)r * heads + h) * DF_HD + d] = d < 64 ? v * c - y[d + 64] * s : v * c + y[d - 64] * s;
}

// one warp per (row, head): attention over the ring window [lo, s) then every block key (0..7)
__global__ void df2_attn_k(const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
                           const float* __restrict__ kblk, const float* __restrict__ vblk, float* __restrict__ out, int s0,
                           int lo0, int slots, int window, int NH, int NKV, int rows, int vblk_stride, int causal) {
    const int r = blockIdx.x, h = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const float* qp = q + ((size_t)r * NH + h) * DF_HD;
    const float qs = rsqrtf((float)DF_HD);
    const float q0 = qp[lane] * qs, q1 = qp[lane + 32] * qs, q2 = qp[lane + 64] * qs, q3 = qp[lane + 96] * qs;
    const int kvh = h / (NH / NKV), s = s0;  // every block row sees the ring up to the anchor, then all block keys
    int lo = s - window + 1;
    if (lo < lo0) lo = lo0;
    if (lo < 0) lo = 0;
    float m = -INFINITY, l = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    for (int j = lo; j < s; ++j) {
        const int slot = j % slots;
        const float* kp = kring + ((size_t)kvh * slots + slot) * DF_HD;
        float d = q0 * kp[lane] + q1 * kp[lane + 32] + q2 * kp[lane + 64] + q3 * kp[lane + 96];
        d = warp_sum(d);
        if (d > m) {
            const float e = __expf(m - d);
            l *= e; o0 *= e; o1 *= e; o2 *= e; o3 *= e;
            m = d;
        }
        const float p = __expf(d - m);
        l += p;
        const float* vp = vring + ((size_t)kvh * slots + slot) * DF_HD;
        o0 = fmaf(p, vp[lane], o0); o1 = fmaf(p, vp[lane + 32], o1);
        o2 = fmaf(p, vp[lane + 64], o2); o3 = fmaf(p, vp[lane + 96], o3);
    }
    const int jn = causal ? r + 1 : DF_ROWS;
    for (int j = 0; j < jn; ++j) {
        const float* kp = kblk + (size_t)j * NKV * DF_HD + kvh * DF_HD;
        float d = q0 * kp[lane] + q1 * kp[lane + 32] + q2 * kp[lane + 64] + q3 * kp[lane + 96];
        d = warp_sum(d);
        if (d > m) {
            const float e = __expf(m - d);
            l *= e; o0 *= e; o1 *= e; o2 *= e; o3 *= e;
            m = d;
        }
        const float p = __expf(d - m);
        l += p;
        const float* vp = vblk + (size_t)j * vblk_stride + kvh * DF_HD;
        o0 = fmaf(p, vp[lane], o0); o1 = fmaf(p, vp[lane + 32], o1);
        o2 = fmaf(p, vp[lane + 64], o2); o3 = fmaf(p, vp[lane + 96], o3);
    }
    float* op = out + ((size_t)r * NH + h) * DF_HD;
    const float inv = 1.f / l;
    op[lane] = o0 * inv; op[lane + 32] = o1 * inv; op[lane + 64] = o2 * inv; op[lane + 96] = o3 * inv;
}

// the context update's ring write: K (norm + rope) and V of `rows` rows at slot pos % slots
__global__ void df2_ring_kv_k(const float* __restrict__ kin, int in_stride, const float* __restrict__ g,
                              const float* __restrict__ rope, float* __restrict__ kring, float* __restrict__ vring,
                              int pos0, int heads, int slots, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float y[DF_HD];
    const float x = kin[(size_t)r * in_stride + (size_t)h * DF_HD + d];
    float ss = block_sum(x * x);
    const float v = x * rsqrtf(ss / (float)DF_HD + eps) * g[d];
    y[d] = v;
    __syncthreads();
    const int p = pos0 + r, i = d & 63;
    const float c = rope[(size_t)(p * 2 + 0) * 64 + i], s = rope[(size_t)(p * 2 + 1) * 64 + i];
    const size_t at = ((size_t)h * slots + (size_t)(p % slots)) * DF_HD + d;
    kring[at] = d < 64 ? v * c - y[d + 64] * s : v * c + y[d - 64] * s;
    vring[at] = kin[(size_t)r * in_stride + (size_t)heads * DF_HD + (size_t)h * DF_HD + d];
}

// exact top-16 per row of logits [rows][V]; one block per row, two-level merge (thread -> warp -> block)
__global__ void df2_topk16_k(const float* __restrict__ logits, int V, float* __restrict__ val, int* __restrict__ tok) {
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float* lp = logits + (size_t)r * V;
    __shared__ float sv[256][DF_TOPK];
    __shared__ int si[256][DF_TOPK];
    __shared__ float wv[8][DF_TOPK];
    __shared__ int wi[8][DF_TOPK];
    float lv[DF_TOPK];
    int li[DF_TOPK];
#pragma unroll
    for (int k = 0; k < DF_TOPK; k++) { lv[k] = -INFINITY; li[k] = -1; }
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = lp[i];
        if (v <= lv[DF_TOPK - 1]) continue;
        int p = DF_TOPK - 1;
        while (p > 0 && lv[p - 1] < v) { lv[p] = lv[p - 1]; li[p] = li[p - 1]; --p; }
        lv[p] = v; li[p] = i;
    }
#pragma unroll
    for (int k = 0; k < DF_TOPK; k++) { sv[tid][k] = lv[k]; si[tid][k] = li[k]; }
    __syncthreads();
    int hd = 0;
    for (int k = 0; k < DF_TOPK; k++) {
        const int t = w * 32 + lane;
        float bv = si[t][hd] >= 0 ? sv[t][hd] : -INFINITY;
        int bi = si[t][hd] >= 0 ? si[t][hd] : INT_MAX;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[w][k] = bv; wi[w][k] = bi == INT_MAX ? -1 : bi; }
        if (bi != INT_MAX && si[t][hd] == bi) ++hd;
        __syncwarp();
    }
    __syncthreads();
    if (w == 0) {
        int h2 = 0;
        for (int k = 0; k < DF_TOPK; k++) {
            float bv = -INFINITY;
            int bi = INT_MAX;
            if (lane < 8 && wi[lane][h2] >= 0) { bv = wv[lane][h2]; bi = wi[lane][h2]; }
#pragma unroll
            for (int o = 4; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { val[r * DF_TOPK + k] = bv; tok[r * DF_TOPK + k] = bi == INT_MAX ? 0 : bi; }
            if (lane < 8 && bi != INT_MAX && wi[lane][h2] == bi) ++h2;
            __syncwarp();
        }
    }
}

// the selector's walk, one block of 256 threads; Q8_0 codebooks (rank = 256)
__global__ void df2_select_k(const float* __restrict__ hp, const float* __restrict__ unary, const int* __restrict__ tok,
                             const uint8_t* __restrict__ pred, const uint8_t* __restrict__ succ, int rank, int rows, int anchor,
                             int* __restrict__ out_tok, float* __restrict__ out_prob, int plain) {
    __shared__ float vp[DF_RANK];
    __shared__ float sc[DF_TOPK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const size_t rb = (size_t)(rank / 32) * 34;
    if (plain) { for (int i = 0; i < rows; ++i) { int bj = 0; for (int j = 1; j < DF_TOPK; ++j) if (unary[i * DF_TOPK + j] > unary[i * DF_TOPK + bj]) bj = j; out_tok[i] = tok[i * DF_TOPK + bj]; out_prob[i] = 1.f; } return; }
    if (tid == 0) prev = anchor;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if (!plain) vp[tid] = df2_q8_at(pred + (size_t)prev * rb, tid) * hp[(size_t)i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * DF_TOPK + j];
            const uint8_t* row = succ + (size_t)t * rb;
            float acc = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(df2_q8_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            acc = warp_sum(acc);
            if (lane == 0) sc[j] = unary[i * DF_TOPK + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < DF_TOPK; ++j) if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.f;
            for (int j = 0; j < DF_TOPK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * DF_TOPK + bj];
            out_prob[i] = 1.f / z;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

#define DF2CHK() do { if (getenv("DF2_SYNC")) { fprintf(stderr, "[df2] L%d ", __LINE__); CK(cudaGetLastError()); CK(cudaStreamSynchronize(cs)); } } while (0)

// ---------------------------------------------------------------------------------------------------------------
struct Df2 {
    // weights (int8 + per-row scales on the engine's gemv/gemm; norms and conv bases f32 on device)
    Mat fc, qkv[DF_L], o[DF_L], gu[DF_L], down[DF_L], acp[DF_L], mcp[DF_L], selh, lm;
    float *enc_norm = nullptr, *out_norm = nullptr;
    float *attn_norm[DF_L] = {}, *ffn_norm[DF_L] = {}, *q_norm[DF_L] = {}, *k_norm[DF_L] = {};
    float *abase[DF_L] = {}, *mbase[DF_L] = {};
    const uint8_t *pred = nullptr, *succ = nullptr;   // Q8_0 codebooks, device-visible host memory
    uint8_t *pred_h = nullptr, *succ_h = nullptr;
    float* rope = nullptr;                            // [DF_RPOS][2][64]
    float *kring[DF_L] = {}, *vring[DF_L] = {};
    // scratch
    float *fcy = nullptr, *hctx = nullptr, *qkvc = nullptr;             // context, DF_CTXMAX rows
    float *h = nullptr, *xn = nullptr, *dyn = nullptr, *xc = nullptr, *qn = nullptr, *kb = nullptr, *attn = nullptr,
          *obuf = nullptr, *gbuf = nullptr, *mlp = nullptr, *fn = nullptr, *lg = nullptr, *hp = nullptr, *tval = nullptr;
    int *ttok = nullptr, *dtok = nullptr, *hout = nullptr;
    float *dprob = nullptr;
    float *ebufH = nullptr, *ebufD = nullptr;
    const half* embed = nullptr;
    int V = 0, nctx = 0;
    cudaStream_t cs = nullptr;
    bool ok = false;
    long long rounds = 0;
    int df_causal = 0, df_plain = 0;

    ~Df2() {
        if (pred_h) cudaFreeHost(pred_h);
        if (succ_h) cudaFreeHost(succ_h);
    }

    static Mat mk_i8(const std::vector<float>& W, int O, int I) {
        std::vector<int8_t> q((size_t)O * I);
        std::vector<float> s(O);
        for (int o = 0; o < O; o++) {
            const float* wr = W.data() + (size_t)o * I;
            float m = 0.f;
            for (int i = 0; i < I; i++) m = fmaxf(m, fabsf(wr[i]));
            const float sc = m > 0.f ? m / 127.f : 1.f;
            s[o] = sc;
            for (int i = 0; i < I; i++) q[(size_t)o * I + i] = (int8_t)lrintf(wr[i] / sc);
        }
        void* dq = nullptr;
        void* ds = nullptr;
        CK(cudaMalloc(&dq, (size_t)O * I));
        CK(cudaMalloc(&ds, (size_t)O * 4));
        CK(cudaMemcpy(dq, q.data(), (size_t)O * I, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ds, s.data(), (size_t)O * 4, cudaMemcpyHostToDevice));
        Mat M;
        M.q = (const int8_t*)dq;
        M.s = (const float*)ds;
        return M;
    }

    static std::vector<float> cat(Gguf& g, std::initializer_list<const char*> ns, int I, int* O) {
        size_t O2 = 0;
        for (auto n : ns) O2 += (size_t)g.at(n).ne[1];
        std::vector<float> W(O2 * (size_t)I);
        size_t off = 0;
        for (auto n : ns) {
            std::vector<float> v = g.all(n);
            memcpy(W.data() + off * I, v.data(), v.size() * 4);
            off += v.size() / (size_t)I;
        }
        if (O) *O = (int)O2;
        return W;
    }

    float* f32t(Gguf& g, const char* name) {
        std::vector<float> v = g.all(name);
        float* d = nullptr;
        CK(cudaMalloc(&d, v.size() * 4));
        CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return d;
    }

    void codebook(Gguf& g, const char* name, const uint8_t** dev, uint8_t** host) {
        const auto& t = g.at(name);
        const size_t bytes = (size_t)(t.n / t.ne[0]) * t.row_bytes;
        CK(cudaHostAlloc((void**)host, bytes, cudaHostAllocMapped));
        memcpy(*host, t.data, bytes);
        void* d = nullptr;
        CK(cudaHostGetDevicePointer(&d, *host, 0));
        *dev = (const uint8_t*)d;
    }

    bool load(const std::string& path, std::string& err) {
        try {
            Gguf g(path);
            const char* need[] = {"fc.weight", "enc.output_norm.weight", "output_norm.weight", "selector_hidden.weight",
                                  "selector_predecessor.weight", "selector_successor.weight", "blk.0.attn_q.weight"};
            for (const char* n : need)
                if (!g.has(n)) { err = std::string("dflash2: ") + path + " has no " + n; return false; }
            int O = 0;
            fc = mk_i8(cat(g, {"fc.weight"}, DF_N * DF_L, &O), DF_N, DF_N * DF_L);
            selh = mk_i8(g.all("selector_hidden.weight"), DF_RANK, DF_N);
            char nm[128];
            for (int l = 0; l < DF_L; l++) {
                const std::string p = "blk." + std::to_string(l) + ".";
                std::vector<float> qk = cat(g, {(p + "attn_q.weight").c_str(), (p + "attn_k.weight").c_str(), (p + "attn_v.weight").c_str()}, DF_N, &O);
                if (O != DF_NH * DF_HD + 2 * DF_NKV * DF_HD) { err = "dflash2: attn_qkv has an unexpected shape"; return false; }
                qkv[l] = mk_i8(qk, O, DF_N);
                o[l] = mk_i8(g.all(p + "attn_output.weight"), DF_N, DF_N);
                gu[l] = mk_i8(cat(g, {(p + "ffn_gate.weight").c_str(), (p + "ffn_up.weight").c_str()}, DF_N, &O), DF_I * 2, DF_N);
                down[l] = mk_i8(g.all(p + "ffn_down.weight"), DF_N, DF_I);
                acp[l] = mk_i8(g.all(p + "attn_conv_proj.weight"), 4 * (DF_N / DF_GROUP), DF_N);
                mcp[l] = mk_i8(g.all(p + "ffn_conv_proj.weight"), 4 * (DF_N / DF_GROUP), DF_N);
                attn_norm[l] = f32t(g, (p + "attn_norm.weight").c_str());
                ffn_norm[l] = f32t(g, (p + "ffn_norm.weight").c_str());
                q_norm[l] = f32t(g, (p + "attn_q_norm.weight").c_str());
                k_norm[l] = f32t(g, (p + "attn_k_norm.weight").c_str());
                abase[l] = f32t(g, (p + "attn_conv_base").c_str());
                mbase[l] = f32t(g, (p + "ffn_conv_base").c_str());
            }
            enc_norm = f32t(g, "enc.output_norm.weight");
            out_norm = f32t(g, "output_norm.weight");
            codebook(g, "selector_predecessor.weight", &pred, &pred_h);
            codebook(g, "selector_successor.weight", &succ, &succ_h);
            // rope table (double angles, as the reference)
            {
                std::vector<float> rt((size_t)DF_RPOS * 2 * 64);
                for (int p = 0; p < DF_RPOS; p++)
                    for (int i = 0; i < 64; i++) {
                        const double inv = pow(1e7, -(double)(2 * i) / (double)DF_HD);
                        const double two_pi = 6.283185307179586476925286766559;
                        double ang = (double)p * inv;
                        ang -= two_pi * rint(ang / two_pi);
                        const float c = cosf((float)ang), s = sinf((float)ang);
                        rt[((size_t)p * 2 + 0) * 64 + i] = c;
                        rt[((size_t)p * 2 + 1) * 64 + i] = s;
                    }
                CK(cudaMalloc(&rope, rt.size() * 4));
                CK(cudaMemcpy(rope, rt.data(), rt.size() * 4, cudaMemcpyHostToDevice));
            }
            auto al = [](void** p, size_t bytes) { CK(cudaMalloc(p, bytes)); };
            al((void**)&fcy, (size_t)DF_CTXMAX * DF_N * 4);
            al((void**)&hctx, (size_t)DF_CTXMAX * DF_N * 4);
            al((void**)&qkvc, (size_t)DF_CTXMAX * DF_NH * 4 * DF_HD);
            al((void**)&h, (size_t)DF_ROWS * DF_N * 4);
            al((void**)&xn, (size_t)DF_ROWS * DF_N * 4);
            al((void**)&dyn, (size_t)DF_ROWS * 4 * (DF_N / DF_GROUP) * 4);
            al((void**)&xc, (size_t)DF_ROWS * DF_N * 4);
            al((void**)&qn, (size_t)DF_ROWS * DF_NH * DF_HD * 4);
            al((void**)&kb, (size_t)DF_ROWS * DF_NKV * DF_HD * 4);
            al((void**)&attn, (size_t)DF_ROWS * DF_NH * DF_HD * 4);
            al((void**)&obuf, (size_t)DF_ROWS * DF_N * 4);
            al((void**)&gbuf, (size_t)DF_ROWS * 2 * DF_I * 4);
            al((void**)&mlp, (size_t)DF_ROWS * DF_I * 4);
            al((void**)&fn, (size_t)DF_ROWS * DF_N * 4);
            for (int l = 0; l < DF_L; l++) {
                al((void**)&kring[l], (size_t)DF_NKV * DF_RING * DF_HD * 4);
                al((void**)&vring[l], (size_t)DF_NKV * DF_RING * DF_HD * 4);
            }
            CK(cudaHostAlloc((void**)&ebufH, (size_t)DF_ROWS * DF_N * 4, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer((void**)&ebufD, ebufH, 0));
            al((void**)&lg, (size_t)DF_DRAFTS * (size_t)V * 4);
            al((void**)&hp, (size_t)DF_DRAFTS * DF_RANK * 4);
            al((void**)&tval, (size_t)DF_DRAFTS * DF_TOPK * 4);
            al((void**)&ttok, (size_t)DF_DRAFTS * DF_TOPK * 4);
            al((void**)&dtok, (size_t)DF_DRAFTS * 4);
            al((void**)&dprob, (size_t)DF_DRAFTS * 4);
            CK(cudaHostAlloc((void**)&hout, (size_t)DF_DRAFTS * 4, cudaHostAllocMapped));
            ok = true;
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }


    // the context update: rows [pos0, pos0+n) from the taps [n][5][DF_N]
    void context(const float* taps, int n, int pos0) {
        if (const char* nc = getenv("DF2_NOCTX")) if (atof(nc) != 0 || nc[0] == 0) return;
        if (n <= 0) return;
        if (n > DF_CTXMAX) n = DF_CTXMAX;
        DF2CHK();
        gemm(fc, taps, fcy, n, DF_N * DF_L, DF_N, cs); DF2CHK();
        df2_rms_k<<<n, 256, 0, cs>>>(fcy, enc_norm, hctx, DF_N, 1e-6f); DF2CHK();
        for (int l = 0; l < DF_L; l++) {
            gemm(qkv[l], hctx, qkvc, n, DF_N, DF_NH * DF_HD + 2 * DF_NKV * DF_HD, cs); DF2CHK();
            df2_ring_kv_k<<<dim3(n, DF_NKV), DF_HD, 0, cs>>>(qkvc + DF_NH * DF_HD, DF_NH * DF_HD + 2 * DF_NKV * DF_HD, k_norm[l],
                                                            rope, kring[l], vring[l], pos0, DF_NKV, DF_RING, 1e-6f);
            DF2CHK();
        }
        nctx += n;
    }

    // one round: the new context rows then the 8-row block anchored at position s (the anchor token's position)
    bool round(const float* taps, int n_new, int pos0, int anchor, int s, std::vector<int>& out) {
        if (!ok) return false;
        static const bool tm = getenv("DF2_TIME") != nullptr;
        cudaEvent_t ev[10] = {};
        if (tm) { for (int i = 0; i < 10; i++) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], cs); }
        if (n_new > 0) context(taps, n_new, pos0);
        rounds++;
        if (tm) cudaEventRecord(ev[1], cs);
        for (int r = 0; r < DF_ROWS; r++) {
            const int id = r ? 248077 : anchor;
            const half* e = embed + (size_t)id * DF_N;
            for (int i = 0; i < DF_N; i++) ebufH[r * DF_N + i] = __half2float(e[i]);
        }
        CK(cudaMemcpyAsync(h, ebufH, (size_t)DF_ROWS * DF_N * 4, cudaMemcpyHostToDevice, cs));
        df2_rms_k<<<DF_ROWS, 256, 0, cs>>>(h, attn_norm[0], xn, DF_N, 1e-6f); DF2CHK();
        float* xcur = xn;
        for (int l = 0; l < DF_L; l++) {
            gemm(acp[l], xcur, dyn, DF_ROWS, DF_N, 4 * (DF_N / DF_GROUP), cs); DF2CHK();
            df2_conv_k<<<(DF_ROWS * DF_N + 255) / 256, 256, 0, cs>>>(xcur, dyn, 4 * (DF_N / DF_GROUP), abase[l], nullptr, xc, DF_ROWS, DF_N, DF_GROUP); DF2CHK();
            gemm(qkv[l], xc, qkvc, DF_ROWS, DF_N, DF_NH * DF_HD + 2 * DF_NKV * DF_HD, cs); DF2CHK();
            df2_qk_norm_rope_k<<<dim3(DF_ROWS, DF_NH), DF_HD, 0, cs>>>(qkvc, DF_NH * DF_HD + 2 * DF_NKV * DF_HD, q_norm[l], rope, qn, s, DF_NH, 1e-6f);
            df2_qk_norm_rope_k<<<dim3(DF_ROWS, DF_NKV), DF_HD, 0, cs>>>(qkvc + DF_NH * DF_HD, DF_NH * DF_HD + 2 * DF_NKV * DF_HD, k_norm[l], rope, kb, s, DF_NKV, 1e-6f); DF2CHK();
            df2_attn_k<<<dim3(DF_ROWS, DF_NH / 4), 128, 0, cs>>>(qn, kring[l], vring[l], kb, qkvc + DF_NH * DF_HD + DF_NKV * DF_HD,
                                                               attn, s, 0, DF_RING, 2048, DF_NH, DF_NKV, DF_ROWS, DF_NH * DF_HD + 2 * DF_NKV * DF_HD, df_causal); DF2CHK();
            gemm(o[l], attn, obuf, DF_ROWS, DF_NH * DF_HD, DF_N, cs); DF2CHK();
            df2_conv_k<<<(DF_ROWS * DF_N + 255) / 256, 256, 0, cs>>>(obuf, dyn + 2 * (DF_N / DF_GROUP), 4 * (DF_N / DF_GROUP), abase[l] + 2 * DF_N, h, h, DF_ROWS, DF_N, DF_GROUP); DF2CHK();
            df2_rms_k<<<DF_ROWS, 256, 0, cs>>>(h, ffn_norm[l], xn, DF_N, 1e-6f); DF2CHK();
            gemm(mcp[l], xn, dyn, DF_ROWS, DF_N, 4 * (DF_N / DF_GROUP), cs); DF2CHK();
            df2_conv_k<<<(DF_ROWS * DF_N + 255) / 256, 256, 0, cs>>>(xn, dyn, 4 * (DF_N / DF_GROUP), mbase[l], nullptr, xc, DF_ROWS, DF_N, DF_GROUP); DF2CHK();
            gemm(gu[l], xc, gbuf, DF_ROWS, DF_N, 2 * DF_I, cs); DF2CHK();
            df2_swiglu_k<<<(DF_ROWS * DF_I + 255) / 256, 256, 0, cs>>>(gbuf, 2 * DF_I, mlp, DF_ROWS, DF_I); DF2CHK();
            gemm(down[l], mlp, obuf, DF_ROWS, DF_I, DF_N, cs); DF2CHK();
            df2_conv_k<<<(DF_ROWS * DF_N + 255) / 256, 256, 0, cs>>>(obuf, dyn + 2 * (DF_N / DF_GROUP), 4 * (DF_N / DF_GROUP), mbase[l] + 2 * DF_N, h, h, DF_ROWS, DF_N, DF_GROUP); DF2CHK();
            float* dst = l + 1 < DF_L ? xn : fn;
            df2_rms_k<<<DF_ROWS, 256, 0, cs>>>(h, l + 1 < DF_L ? attn_norm[l + 1] : out_norm, dst, DF_N, 1e-6f); DF2CHK();
            xcur = dst;
            if (tm) cudaEventRecord(ev[2 + l], cs);
        }
        gemm(lm, fn + DF_N, lg, DF_DRAFTS, DF_N, V, cs); DF2CHK();
        gemm(selh, fn + DF_N, hp, DF_DRAFTS, DF_N, DF_RANK, cs);
        if (tm) cudaEventRecord(ev[7], cs);
        df2_topk16_k<<<DF_DRAFTS, 256, 0, cs>>>(lg, V, tval, ttok); DF2CHK();
        if (tm) cudaEventRecord(ev[8], cs);
        df2_select_k<<<1, 256, 0, cs>>>(hp, tval, ttok, pred, succ, DF_RANK, DF_DRAFTS, anchor, dtok, dprob, df_plain); DF2CHK();
        if (tm) cudaEventRecord(ev[9], cs);
        CK(cudaMemcpyAsync(hout, dtok, DF_DRAFTS * 4, cudaMemcpyDeviceToHost, cs));
        CK(cudaStreamSynchronize(cs));
        if (tm) {
            float m9[9] = {};
            for (int i = 0; i < 9; i++) cudaEventElapsedTime(&m9[i], ev[i], ev[i + 1]);
            if ((rounds & 15) == 1) {
                fprintf(stderr, "[df2t] ctx %.2f | L%.2f %.2f %.2f %.2f %.2f | lm %.2f | topk %.2f | sel %.2f ms%c", m9[0],
                        m9[1], m9[2], m9[3], m9[4], m9[5], m9[6], m9[7], m9[8], 10);
            }
            for (int i = 0; i < 10; i++) cudaEventDestroy(ev[i]);
        }
        out.assign(hout, hout + DF_DRAFTS);
        return true;
    }
};
