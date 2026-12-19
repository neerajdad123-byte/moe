// QSA indexer keys (Qwen4): idx_pool_k vs a CPU reference (fp64), on random raw keys.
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
    printf(g_fail ? "FAILED (%d)\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
