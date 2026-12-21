// QSA (Qwen4): the indexer keys (idx_pool_k), the block selection (idx_score_k + idx_select_k) and the attention
// over the selected cells (attn_gqa_k with a cell list) vs CPU references (fp64), on random data.
//   build/test_qsa
// The kernel gets raw keys row by row in launches like moex's (decode steps, 512-row prefill chunks that start
// mid-block, MTP rounds whose later rows are rejected and re-run), keeps them in its ring and pools each block of 4
// cells when its last member arrives: mean of the 4 raw keys as stored (fp16), RMS norm with (1 + w), RoPE (rot 64,
// theta 1e7, rotate-half) at the block's first position. Every pooled block is checked against the CPU, using the raw
// keys a position ended up with (a rejected row's values must not survive), across block, chunk and ring boundaries.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <algorithm>
#include <vector>
#include "../src/kernels.cuh"

static int g_fail = 0;
constexpr int ROT = 64;
constexpr float THETA = 1e7f, EPS = 1e-6f;

struct Seq {
    std::vector<float> raw;   // [pos][IDX_D]: the values each position ended up with
    std::vector<half> kn;
    float* kr;
    half *ring, *pool;
    int* pos_d;
    int done = 0;             // positions processed so far (the blocks below done / 4 are pooled)
    std::mt19937 rng{7};
    std::uniform_real_distribution<float> u{-2.f, 2.f};
};

static void check(Seq& s, half* kn_d, const char* what) {
    const int nb = s.done / IDX_POOL;
    std::vector<half> got((size_t)nb * IDX_D);
    CK(cudaMemcpy(got.data(), s.pool, got.size() * 2, cudaMemcpyDeviceToHost));
    double worst = 0;
    int bad = -1;
    for (int b = 0; b < nb; b++) {
        double m[IDX_D], ss = 0;
        for (int d = 0; d < IDX_D; d++) {
            double a = 0;
            for (int k = 0; k < IDX_POOL; k++) a += __half2float(__float2half(s.raw[((size_t)b * IDX_POOL + k) * IDX_D + d]));
            m[d] = a / IDX_POOL; ss += m[d] * m[d];
        }
        const double rn = 1.0 / sqrt(ss / IDX_D + EPS);
        double y[IDX_D];
        for (int d = 0; d < IDX_D; d++) y[d] = m[d] * rn * (1.0 + __half2float(s.kn[d]));
        const int p = b * IDX_POOL, h2 = ROT / 2;
        double o[IDX_D];
        for (int d = 0; d < IDX_D; d++) {
            o[d] = y[d];
            if (d < ROT) {
                const int j = d < h2 ? d : d - h2;
                const double ang = (double)p * pow((double)THETA, -2.0 * j / ROT), c = cos(ang), sn = sin(ang);
                o[d] = d < h2 ? y[d] * c - y[d + h2] * sn : y[d] * c + y[d - h2] * sn;
            }
        }
        for (int d = 0; d < IDX_D; d++) {
            const double e = fabs(o[d] - __half2float(got[(size_t)b * IDX_D + d])) / (fabs(o[d]) + 0.05);
            if (e > worst) { worst = e; bad = b; }
        }
    }
    // fp16 output and float angles at positions up to ~5k: a few 1e-3 relative is the expected rounding
    const bool ok = worst < 1e-2;
    g_fail += !ok;
    printf("%-58s %5d blocks  worst rel %.2e (block %d)  %s\n", what, nb, worst, bad, ok ? "ok" : "FAIL");
    (void)kn_d;
}

// ---- selection: idx_score_k + idx_select_k vs an exact CPU top-IDX_TOP (ties: the lower block index) ----
// Random indexer queries and pooled keys; rows whose position leaves a tail of 0..3 cells, rows with <= IDX_TOP visible
// blocks (count -1: dense), and a row with many tied scores (keys that score 0 for every head).
static void select_tests() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    const int nb = 6000, R = 6;
    const int pos[R] = {2046, 2047, 15990, 15991, 15992, 23999};  // 511 / 512 visible blocks (dense), then tails 3, 0, 1, 0
    std::vector<float> q((size_t)R * IDX_H * IDX_D);
    for (auto& x : q) x = u(rng);
    std::vector<half> kp((size_t)nb * IDX_D);
    for (int b = 0; b < nb; b++)
        for (int d = 0; d < IDX_D; d++)  // every 7th block: the negated query direction of row 5's head 0 -> score 0 ties
            kp[(size_t)b * IDX_D + d] = __float2half(b % 7 == 0 ? -q[(size_t)5 * IDX_H * IDX_D + d] * 4.f : u(rng));
    float *dq, *dsc; half* dk; int *dsel, *dn, *dp;
    CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&dk, kp.size() * 2)); CK(cudaMalloc(&dsc, (size_t)nb * 4));
    CK(cudaMalloc(&dsel, (size_t)R * IDX_SELMAX * 4)); CK(cudaMalloc(&dn, R * 4)); CK(cudaMalloc(&dp, 4));
    CK(cudaMemcpy(dk, kp.data(), kp.size() * 2, cudaMemcpyHostToDevice));
    for (int r = 0; r < R; r++) {  // one row per launch: pos_d = the row's position, the row's own query at slot 0
        CK(cudaMemcpy(dq, q.data() + (size_t)r * IDX_H * IDX_D, IDX_H * IDX_D * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dp, &pos[r], 4, cudaMemcpyHostToDevice));
        idx_score_k<<<dim3((nb + 127) / 128, 1), 128>>>(dq, dk, dsc, dp, 0, nb);
        idx_select_k<<<1, 1024>>>(dsc, dsel + (size_t)r * IDX_SELMAX, dn + r, dp, 0, nb);
        CK(cudaDeviceSynchronize());
        int n; std::vector<int> got(IDX_SELMAX); std::vector<float> sc(nb);
        CK(cudaMemcpy(&n, dn + r, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got.data(), dsel + (size_t)r * IDX_SELMAX, IDX_SELMAX * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sc.data(), dsc, nb * 4, cudaMemcpyDeviceToHost));
        const int p = pos[r], nv = (p + 1) / IDX_POOL;
        double maxd = 0;
        std::vector<std::pair<double, int>> v;
        for (int b = 0; b < nv; b++) {
            double s = 0;
            for (int h = 0; h < IDX_H; h++) {
                double a = 0;
                for (int d = 0; d < IDX_D; d++) a += q[((size_t)r * IDX_H + h) * IDX_D + d] * (double)__half2float(kp[(size_t)b * IDX_D + d]);
                s += std::max(a, 0.0);
            }
            s /= sqrt((double)IDX_D);
            maxd = std::max(maxd, fabs(s - sc[b]) / (fabs(s) + 1e-3));
            v.push_back({sc[b], b});  // the top-k is checked on the kernel's own scores (exact ties included)
        }
        bool ok = maxd < 1e-4;
        int ties = 0;
        if (nv <= IDX_TOP) ok = ok && n == -1;
        else {
            std::stable_sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
            for (int i = 0; i < nv; i++) ties += v[i].first == v[IDX_TOP - 1].first;
            std::vector<int> want;
            for (int i = 0; i < IDX_TOP; i++) for (int j = 0; j < IDX_POOL; j++) want.push_back(v[i].second * IDX_POOL + j);
            std::sort(want.begin(), want.end());
            const int t0 = p - p % IDX_POOL;
            if (p % IDX_POOL != IDX_POOL - 1) for (int c = t0; c <= p; c++) want.push_back(c);
            ok = ok && n == (int)want.size() && std::equal(want.begin(), want.end(), got.begin());
        }
        g_fail += !ok;
        printf("select pos %5d: %4d visible blocks, %4d cells%s, score rel err %.1e%s  %s\n", p, nv, n,
               n < 0 ? " (dense)" : "", maxd, ties > 1 ? " (ties at the cut)" : "", ok ? "ok" : "FAIL");
    }
    CK(cudaFree(dq)); CK(cudaFree(dk)); CK(cudaFree(dsc)); CK(cudaFree(dsel)); CK(cudaFree(dn)); CK(cudaFree(dp));
}

// ---- attention over a cell list: attn_gqa_k (+ attn_combine_k) vs CPU softmax attention over the same cells ----
// int8 K/V with row scales (as kv_alloc), H = 16, KV = 2, 32 splits like decode; and a -1 list = the dense path.
static void attention_tests() {
    std::mt19937 rng(12);
    std::uniform_int_distribution<int> i8(-127, 127);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    const int H = 16, KV = 2, max_t = 8192, ns = 32;
    std::vector<int8_t> K((size_t)KV * max_t * AHD), V(K.size());
    for (auto& x : K) x = (int8_t)i8(rng);
    for (auto& x : V) x = (int8_t)i8(rng);
    std::vector<float> ks((size_t)KV * max_t), vs(ks.size()), qo((size_t)H * AHD);
    for (auto& x : ks) x = 0.002f + 0.002f * u(rng);
    for (auto& x : vs) x = 0.01f * u(rng);
    for (auto& x : qo) x = u(rng) - 0.5f;
    KVCache kv = kv_alloc(KV, max_t);
    CK(cudaMemcpy(kv.k, K.data(), K.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(kv.v, V.data(), V.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(kv.ks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(kv.vs, vs.data(), vs.size() * 4, cudaMemcpyHostToDevice));
    float *dq, *part, *out; int *dsel, *dn, *dp;
    CK(cudaMalloc(&dq, qo.size() * 4)); CK(cudaMalloc(&part, (size_t)H * ns * (AHD + 2) * 4)); CK(cudaMalloc(&out, (size_t)H * AHD * 4));
    CK(cudaMalloc(&dsel, IDX_SELMAX * 4)); CK(cudaMalloc(&dn, 4)); CK(cudaMalloc(&dp, 4));
    CK(cudaMemcpy(dq, qo.data(), qo.size() * 4, cudaMemcpyHostToDevice));
    for (int c = 0; c < 2; c++) {
        const int pos = c ? 1500 : 6000;
        std::vector<int> cells;
        if (c == 0) {  // a sparse list: random blocks, then the tail
            for (int b = 0; b <= pos / IDX_POOL - 1 && (int)cells.size() < IDX_TOP * IDX_POOL; b++)
                if (u(rng) < 0.33f) for (int j = 0; j < IDX_POOL; j++) cells.push_back(b * IDX_POOL + j);
            for (int t = pos - pos % IDX_POOL; t <= pos; t++) cells.push_back(t);
        } else for (int t = 0; t <= pos; t++) cells.push_back(t);  // -1: every cell
        const int n = c ? -1 : (int)cells.size();
        if (n > 0) CK(cudaMemcpy(dsel, cells.data(), n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dn, &n, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dp, &pos, 4, cudaMemcpyHostToDevice));
        attn_gqa_k<<<dim3(KV, 1, ns), GT>>>(dq, kv, H, KV, dp, max_t, part, dsel, dn);
        attn_combine_k<<<dim3(H, 1), AHD>>>(part, nullptr, out, H, ns, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> o((size_t)H * AHD);
        CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int h = 0; h < H; h++) {
            const int kvh = h / (H / KV);
            std::vector<double> s(cells.size());
            double m = -1e300, l = 0;
            for (size_t i = 0; i < cells.size(); i++) {
                double a = 0;
                for (int d = 0; d < AHD; d++) a += qo[(size_t)h * AHD + d] * K[((size_t)kvh * max_t + cells[i]) * AHD + d];
                s[i] = a * ks[(size_t)kvh * max_t + cells[i]] / sqrt((double)AHD);
                m = std::max(m, s[i]);
            }
            for (auto& x : s) { x = exp(x - m); l += x; }
            for (int d = 0; d < AHD; d++) {
                double a = 0;
                for (size_t i = 0; i < cells.size(); i++) a += s[i] * vs[(size_t)kvh * max_t + cells[i]] * V[((size_t)kvh * max_t + cells[i]) * AHD + d];
                a /= l;
                worst = std::max(worst, fabs(a - o[(size_t)h * AHD + d]) / (fabs(a) + 1e-3));
            }
        }
        const bool ok = worst < 1e-3;
        g_fail += !ok;
        printf("attention pos %5d over %5zu cells%s: worst rel %.1e  %s\n", pos, cells.size(), c ? " (list -1 = dense)" : "", worst, ok ? "ok" : "FAIL");
    }
    CK(cudaFree(dq)); CK(cudaFree(part)); CK(cudaFree(out)); CK(cudaFree(dsel)); CK(cudaFree(dn)); CK(cudaFree(dp));
}

// ---- the cell list on both K/V formats: int8 and TurboQuant (MOEX_KV=turbo) ----
// No CPU decoding of the codes needed: (a) the explicit list 0 .. pos must give exactly the -1 (dense) result, and
// (b) a sparse list must give exactly the dense result over a second cache holding only those rows, in that order.
static void list_vs_dense(int turbo) {
    std::mt19937 rng(13 + turbo);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    const int H = 16, KV = 2, max_t = 4096, ns = 32, pos = 3000;
    const size_t kb = turbo ? TQ_KB : AHD, vb = turbo ? TQ_VB : AHD, nsc = turbo ? 2 : 1;
    KVCache a = kv_alloc(KV, max_t, turbo), b = kv_alloc(KV, max_t, turbo);
    std::vector<uint8_t> K((size_t)KV * max_t * kb), V((size_t)KV * max_t * vb);
    for (auto& x : K) x = (uint8_t)byte(rng);
    for (auto& x : V) x = (uint8_t)byte(rng);
    std::vector<float> ks((size_t)KV * max_t * nsc), vs(ks.size()), qo((size_t)H * AHD);
    for (auto& x : ks) x = turbo ? 0.5f + u(rng) : 0.002f + 0.002f * u(rng);
    for (auto& x : vs) x = turbo ? 0.5f + u(rng) : 0.01f * u(rng);
    for (auto& x : qo) x = u(rng) - 0.5f;
    CK(cudaMemcpy(a.k, K.data(), K.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(a.v, V.data(), V.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(a.ks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(a.vs, vs.data(), vs.size() * 4, cudaMemcpyHostToDevice));
    std::vector<int> cells;  // random blocks, then the tail
    for (int c = 0; c + IDX_POOL <= pos - pos % IDX_POOL && (int)cells.size() < IDX_TOP * IDX_POOL; c += IDX_POOL)
        if (u(rng) < 0.5f) for (int j = 0; j < IDX_POOL; j++) cells.push_back(c + j);
    for (int t = pos - pos % IDX_POOL; t <= pos; t++) cells.push_back(t);
    const int n = (int)cells.size();
    {  // cache b: the selected rows at positions 0 .. n-1
        std::vector<uint8_t> K2(K.size()), V2(V.size());
        std::vector<float> ks2(ks.size()), vs2(vs.size());
        for (int h = 0; h < KV; h++)
            for (int i = 0; i < n; i++) {
                const size_t src = (size_t)h * max_t + cells[i], dst = (size_t)h * max_t + i;
                std::copy_n(K.begin() + src * kb, kb, K2.begin() + dst * kb);
                std::copy_n(V.begin() + src * vb, vb, V2.begin() + dst * vb);
                std::copy_n(ks.begin() + src * nsc, nsc, ks2.begin() + dst * nsc);
                std::copy_n(vs.begin() + src * nsc, nsc, vs2.begin() + dst * nsc);
            }
        CK(cudaMemcpy(b.k, K2.data(), K2.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(b.v, V2.data(), V2.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.ks, ks2.data(), ks2.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(b.vs, vs2.data(), vs2.size() * 4, cudaMemcpyHostToDevice));
    }
    float *dq, *part, *out; int *dsel, *dn, *dp;
    CK(cudaMalloc(&dq, qo.size() * 4)); CK(cudaMalloc(&part, (size_t)H * ns * (AHD + 2) * 4)); CK(cudaMalloc(&out, (size_t)H * AHD * 4));
    CK(cudaMalloc(&dsel, IDX_SELMAX * 4)); CK(cudaMalloc(&dn, 4)); CK(cudaMalloc(&dp, 4));
    CK(cudaMemcpy(dq, qo.data(), qo.size() * 4, cudaMemcpyHostToDevice));
    auto run = [&](KVCache& kv, int p, const int* sel, int nsel) {  // nsel: -1 = dense, 0 = no list at all
        std::vector<float> o((size_t)H * AHD);
        CK(cudaMemcpy(dp, &p, 4, cudaMemcpyHostToDevice));
        if (nsel > 0) CK(cudaMemcpy(dsel, sel, nsel * 4, cudaMemcpyHostToDevice));
        if (nsel != 0) CK(cudaMemcpy(dn, &nsel, 4, cudaMemcpyHostToDevice));
        attn_gqa_k<<<dim3(KV, 1, ns), GT>>>(dq, kv, H, KV, dp, max_t, part, nsel ? dsel : nullptr, nsel ? dn : nullptr);
        attn_combine_k<<<dim3(H, 1), AHD>>>(part, nullptr, out, H, ns, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
        return o;
    };
    std::vector<int> all(IDX_SELMAX);
    for (int i = 0; i < IDX_SELMAX; i++) all[i] = i;
    const int small = IDX_SELMAX - 1;  // a position whose whole history fits a list: 0 .. small - 1
    const auto o_none = run(a, small - 1, nullptr, 0), o_dense = run(a, small - 1, nullptr, -1), o_full = run(a, small - 1, all.data(), small);
    const auto o_list = run(a, pos, cells.data(), n), o_ref = run(b, n - 1, nullptr, 0);
    auto diff = [](const std::vector<float>& x, const std::vector<float>& y) { double d = 0; for (size_t i = 0; i < x.size(); i++) d = std::max(d, (double)fabs(x[i] - y[i])); return d; };
    const double d1 = std::max(diff(o_none, o_dense), diff(o_none, o_full)), d2 = diff(o_list, o_ref);
    const bool ok = d1 == 0 && d2 == 0;
    g_fail += !ok;
    printf("cell list on %s K/V: -1 / 0..pos / no list identical (max diff %.1e); %d listed cells = dense over those rows (max diff %.1e)  %s\n",
           turbo ? "turbo" : "int8", d1, n, d2, ok ? "ok" : "FAIL");
    CK(cudaFree(dq)); CK(cudaFree(part)); CK(cudaFree(out)); CK(cudaFree(dsel)); CK(cudaFree(dn)); CK(cudaFree(dp));
}

int main() {
    const int MAXP = 6000;
    Seq s;
    s.raw.assign((size_t)MAXP * IDX_D, 0.f);
    s.kn.resize(IDX_D);
    for (auto& x : s.kn) x = __float2half(s.u(s.rng) * 0.25f);
    half* kn_d;
    CK(cudaMalloc(&kn_d, IDX_D * 2)); CK(cudaMemcpy(kn_d, s.kn.data(), IDX_D * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&s.kr, (size_t)IDX_TMAX * IDX_D * 4));
    CK(cudaMalloc(&s.ring, (size_t)IDX_RING * IDX_D * 2)); CK(cudaMemset(s.ring, 0, (size_t)IDX_RING * IDX_D * 2));
    CK(cudaMalloc(&s.pool, (size_t)(MAXP / IDX_POOL + 1) * IDX_D * 2));
    CK(cudaMalloc(&s.pos_d, 4));
    // one launch of T rows at p0 ..: the first `keep` rows are real (their values stay), the rest are rows an MTP round
    // will reject (random values the kernel must not leave pooled)
    auto run = [&](int p0, int T, int keep = -1) {
        if (keep < 0) keep = T;
        std::vector<float> rows((size_t)T * IDX_D);
        for (auto& x : rows) x = s.u(s.rng);
        std::copy(rows.begin(), rows.begin() + (size_t)keep * IDX_D, s.raw.begin() + (size_t)p0 * IDX_D);
        CK(cudaMemcpy(s.kr, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s.pos_d, &p0, 4, cudaMemcpyHostToDevice));
        idx_keys(s.kr, kn_d, s.ring, s.pool, s.pos_d, T, ROT, THETA, EPS, 0);
        CK(cudaDeviceSynchronize());
        s.done = std::max(s.done, p0 + keep);
    };

    for (int p = 0; p < 13; p++) run(p, 1);  // decode steps across block ends (positions 3, 4, 5, 7, 8 ...)
    check(s, kn_d, "decode steps 0..12");
    run(13, 512);                            // a prefill chunk starting mid-block (13 % 4 = 1)
    run(525, 512);
    run(1037, 300);                          // past IDX_RING: the ring has wrapped
    check(s, kn_d, "prefill chunks from mid-block, past the ring size");
    // MTP rounds as moex runs them: 9 rows at p .., the first `acc` accepted (real), the rest rejected; the next round
    // starts at the first rejected position and rewrites it
    int p = s.done;
    for (int round = 0; round < 60; round++) {
        const int acc = 1 + round % 9;        // rows kept: the round's token and 0 .. 8 accepted drafts
        run(p, 9, acc);
        p += acc;
    }
    check(s, kn_d, "MTP rounds with rejected rows (accept 0..8)");
    for (int i = 0; i < 1200; i++) run(s.done, 1);  // long decode: the ring wraps again under single steps
    run(s.done, 3);                                  // a 3-row chunk ending inside a block
    check(s, kn_d, "decode past a second ring wrap, chunk ending mid-block");
    run(s.done, 512); run(s.done, 511);
    check(s, kn_d, "two more chunks (512, 511 rows)");
    select_tests();
    attention_tests();
    list_vs_dense(0);
    list_vs_dense(1);
    printf(g_fail ? "FAILED (%d)\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
