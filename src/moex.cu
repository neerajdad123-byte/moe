// MoEx v2 decode engine. Per MoE layer: resident experts run on the GPU, misses run on the CPU
// at the same time, and missed experts are copied into VRAM slots in the background (admission).
//   moex.exe --ids 760,6511,314 [--n 32] [--ctx 2048] [--stop 248044,248046] [--profile]
//   moex.exe --check ref/golden          logits vs the PyTorch reference at every golden position
//   --f16                                 keep dense weights F16 (exact); default is int8 per-row
//   --temp T --top-k K --top-p P --repeat-penalty R --seed S   sampling (default: greedy)
//   moex.exe --batch ids.txt [--trace routes.bin]   one prompt (comma ids) per line; expert cache stays warm
//     trace record: int16[12] = prompt, pos, layer, phase (0 prompt / 1 decode), 8 routed expert ids
//   --trace-ahead ahead.bin   per trace record: int16[5][16] = top-16 experts of layer l+k's router on layer l's
//     hidden state, k = 0..4 (-1 past the last layer); k = 0 reproduces the routing (a self-check)
// Generated token ids go to stdout one per line; stats go to stderr. Tokenizing is moex.py's job.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#ifdef _WIN32
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <cstdio>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <random>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "st.h"
#include "kernels.cuh"
#include "df2.cuh"
#include "cpu_expert.h"
#include "draft_rank.h"
#include "spec.h"
#include "dense_ovr.h"
#include <nvtx3/nvToolsExt.h>  // header-only; ranges show in Nsight Systems, no-ops otherwise
#ifdef _WIN32
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
static unsigned long page_faults() { PROCESS_MEMORY_COUNTERS c{}; GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c); return c.PageFaultCount; }
#else
static unsigned long page_faults() { rusage u{}; getrusage(RUSAGE_SELF, &u); return u.ru_minflt + u.ru_majflt; }
#endif

__global__ void copy_ids_k(const int* __restrict__ s, int* __restrict__ d) { d[threadIdx.x] = s[threadIdx.x]; }

// memcpy with non-temporal stores: no read-for-ownership of the destination, so the copy into the pinned ring takes
// 2 units of RAM traffic instead of 3 and leaves more bandwidth to the PCIe DMA reading it. d: 32-byte aligned, n % 32 == 0.
static void copy_nt(uint8_t* d, const void* s, size_t n) {
    const __m256i* sv = (const __m256i*)s;
    for (size_t i = 0; i < n / 32; i++) _mm256_stream_si256((__m256i*)d + i, _mm256_loadu_si256(sv + i));
    _mm_sfence();
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Qwen3.6-35B-A3B geometry (checked against the container shapes at load).
#ifndef MOEX_TOPK
#define MOEX_TOPK 8
#endif
constexpr int D = 2048, NL = 40, E = 256, TOPK = MOEX_TOPK, SI = 512, V = 248320;
constexpr int AH = 16, AKV = 2, ROT = 64, ASPLIT = 32;  // attention; ASPLIT: decode attention splits per kv head (test_kernels K7G)
constexpr int DC = 8192, DVH = 32, DKH = 16, CONVK = 4;  // DeltaNet
constexpr float EPS = 1e-6f, THETA = 1e7f;
// Top-8 router weights renormalized to sum to 1: the HF config omits norm_topk_prob, the Qwen3.5-MoE default is
// true, and llama.cpp normalizes for this architecture (colibri's converter wrote false into its meta).
static bool NORM_TOPK = !getenv("MOEX_NO_NORM_TOPK");
static bool PF_GEMV = getenv("MOEX_PF_GEMV") != nullptr;  // prefill experts on the old GEMV kernels (A/B tests)
static bool is_attn(int l) { return l % 4 == 3 || l == NL; }  // layer NL = the MTP head's layer
constexpr int NKEY = (NL + 1) * E;  // expert keys: 40 layers + the MTP layer
static const char* VERSION = "0.2.0";
// Qwen4 PLE: 16 n-gram heads, their prime vocabularies/offsets, and the 64-bit token multipliers (from GGUF metadata).
static const int64_t PLE_VOCAB[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                      10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
static const int64_t PLE_OFF[16] = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
                                    90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
static const int64_t PLE_MUL[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
static const int8_t KV_IQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// Too little RAM to lock every expert (the OS and other programs need ~5 GB): experts come from the SSD as needed.
static bool low_ram_machine() {
    MEMORYSTATUSEX ms{sizeof ms};
    GlobalMemoryStatusEx(&ms);
    return ms.ullTotalPhys < (size_t)NL * E * EXPERT_BYTES + (5ull << 30) || getenv("MOEX_LOW_RAM");
}
#ifdef _WIN32
// VRAM free on the whole card by NVIDIA's own count (NVML, part of the driver; what nvidia-smi shows), 0 = unknown.
// On Windows, cudaMemGetInfo's free leaves out ~1 GB the OS holds back for other programs. NVML counts what the
// display and other programs really use: on a hybrid laptop (display on the iGPU) that GB becomes expert slots (+10%
// MTP decode on the RTX 4050 6 GB); with the display on the NVIDIA GPU its memory still counts as used.
static size_t nvml_free() {
    struct Mem { unsigned long long total, free, used; };
    static HMODULE h = LoadLibraryA("nvml.dll");
    if (!h) return 0;
    auto init = (int (*)())GetProcAddress(h, "nvmlInit_v2");
    auto bybus = (int (*)(const char*, void**))GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2");
    auto mem = (int (*)(void*, Mem*))GetProcAddress(h, "nvmlDeviceGetMemoryInfo");
    char bus[32]; void* dev = nullptr; Mem m{};
    if (!init || !bybus || !mem || init() || cudaDeviceGetPCIBusId(bus, sizeof bus, 0) != cudaSuccess || bybus(bus, &dev) || mem(dev, &m)) return 0;
    return (size_t)m.free;
}
#else
static size_t nvml_free() { return 0; }  // Linux: cudaMemGetInfo's free is the real one
#endif

struct LayerW {
    half *in_ln, *post_ln, *router, *sh_gate, *qn, *kn, *conv, *nw, *alog, *dtb;  // small: F16 always
    // big: int8 unless --f16. Projections that share an input are one fused matrix (one launch, less tail):
    Mat sh_gu, sh_d, attn_qkv, o, dn_in, out;  // sh_gu=[gate;up], attn_qkv=[q;k;v], dn_in=[qkv;z;a;b]
    KVCache kv;
    float *ring, *S;                                          // state
    // Qwen4: 4-stream hyper-connections and the layer-1 n-gram PLE
    Mat hc_a_di, hc_a_up, hc_f_di, hc_f_up, pl_key, pl_value;
    half *hc_a_norm = nullptr, *hc_f_norm = nullptr;
    half *pl_nk = nullptr, *pl_nq = nullptr, *pl_nc = nullptr, *pl_conv = nullptr;
    // Qwen4 QSA indexer (attention layers): index_k_proj [IDX_D, D] and index_k_norm (F16), the raw-key ring and the
    // pooled keys (kernels.cuh idx_pool_k)
    half *ik_w = nullptr, *ik_n = nullptr, *ik_ring = nullptr, *ik_pool = nullptr;
    half *iq_w = nullptr, *iq_n = nullptr;  // index_q_proj [IDX_H * IDX_D, D], index_q_norm (the selection)
};

struct Engine {
    Container C;
    std::vector<LayerW> L;
    Mat lm_head;
    half* norm = nullptr;
    bool f16 = false;
    bool q4 = false;         // Qwen4: 4 hyper-connection streams + layer-1 PLE
    static constexpr int HCG = 4;
    std::string rootdir;
    float *H = nullptr, *HN = nullptr, *hmix = nullptr, *hinj = nullptr, *hdi = nullptr, *hup = nullptr;
    float *Hc = nullptr, *HNc = nullptr, *hmixc = nullptr, *hinjc_a = nullptr, *hinjc_f = nullptr, *hdnc = nullptr, *hupc = nullptr, *hdi_c = nullptr;
    float *Hm = nullptr, *Hcur = nullptr;  // MTP layer input / the active T-row stream buffer
    Mat mix_down, mix_up;
    float* idx_kr = nullptr;  // QSA: raw indexer keys of the rows in flight [IDX_TMAX][IDX_D]
    // QSA (Qwen4 sparse attention) is on when --ctx exceeds IDX_TOP * IDX_POOL cells (below that every cell is selected,
    // so the indexer is skipped entirely) and MTP is off (the MTP round's selection is not implemented yet)
    bool qsa = false;
    bool mtp_asked = false, ctx_asked = false;  // --mtp / MOEX_MTP, --ctx given (main): who wins past 2048 cells
    int qsa_hpos = -1;  // the prefill chunk's first position (host), -1 = unknown: decides dense FA vs selected cells
    float *idx_qr = nullptr, *idx_q = nullptr, *idx_sc = nullptr, *qsa_part = nullptr;
    int *idx_sel = nullptr, *idx_seln = nullptr;
    half* mix_norm = nullptr;
    float *ple_emb = nullptr, *ple_emb_c = nullptr, *ple_keyv = nullptr, *ple_valv = nullptr, *ple_gatev = nullptr,
          *ple_gn = nullptr, *ple_convv = nullptr, *ple_state = nullptr, *ple_state_c = nullptr;
    float *ple_keyc = nullptr, *ple_valc = nullptr, *ple_gatec = nullptr, *ple_gnc = nullptr, *ple_convc = nullptr;
    FILE* ple_f = nullptr;
    std::vector<float> ple_host;
    uint64_t ple_rows = 0;
    uint32_t ple_rb = 0, ple_dim = 0;
    std::vector<int> ple_hist;
    bool pin_async = false;  // chat/serve: lock the experts in RAM on a background thread (fast startup)
    std::thread pinner;
    half* qtmp = nullptr;  // F16 staging for quantization, freed after load
    const half* embed;  // mmapped, stays in RAM
    int ctx;
    // MOEX_KV=turbo (local): K 4-bit / V 3-bit TurboQuant KV cache (kernels.cuh, KVCache) instead of int8: 240 bytes per
    // (kv head, position) instead of 520, the difference becomes expert slots
    const int kv_turbo = getenv("MOEX_KV") && !strcmp(getenv("MOEX_KV"), "turbo");
    // MTP (multi-token prediction): the model's own draft head (mtp.safetensors from tools/fetch_mtp.py). Each decode
    // round runs [token, draft] through the model as one 2-token chunk; a right draft gives 2 tokens for ~1.3x the cost.
    bool has_mtp = false, want_mtp = false;
    Mat mtp_fc, mtp_mix_down, mtp_mix_up;
    half *mtp_ne = nullptr, *mtp_nh = nullptr, *mtp_norm = nullptr, *mtp_mix_norm = nullptr;
    float *mtp_cat = nullptr, *lg2 = nullptr, *snap = nullptr, *dlog = nullptr, *mtp_cat4 = nullptr, *mtp_hsrc = nullptr;
    uint8_t* vbuf = nullptr;  // the 2-token round's scratch (the prefill scratch lives in expert slots)
    int draft = -1;  // the MTP head's draft
    // MOEX_NGRAM=n (opt-in, n = 2..4): prompt-lookup drafts (src/spec.h). When the context's last n..4 tokens occurred
    // earlier in it, the round drafts up to MOEX_NGRAM_MAX (default 4, max VT - 1) continuation tokens instead of the
    // head's one; the length adapts to the recent acceptance (DraftLen). The head still runs every round (it keeps
    // its own KV rows filled) and drafts when there is no match. Greedy drafts the most frequent continuation;
    // sampling draws from the continuation counts. Every draft is verified with p/q speculative sampling.
    NgramDrafter ngram{getenv("MOEX_NGRAM") ? std::max(0, atoi(getenv("MOEX_NGRAM"))) : 0};
    DraftLen dlen{getenv("MOEX_NGRAM_MAX") ? std::max(1, std::min(VT - 1, atoi(getenv("MOEX_NGRAM_MAX")))) : 4};
    std::vector<int> drafts;                // this round's drafts
    std::vector<std::vector<TokP>> dqs;     // the distribution each was drawn from (one-hot: head, greedy, --check)
    // DFlash2 block drafter (MOEX_DFLASH=<gguf>): the target's 5 taps feed a 5-layer block model that drafts 7 tokens
    // per forward; every draft is verified by the target, so the output is the target's own greedy stream.
    std::unique_ptr<Df2> df2;
    bool df_on = false;
    int df_n = getenv("MOEX_DFLASH_N") ? std::clamp(atoi(getenv("MOEX_DFLASH_N")), 1, DF_DRAFTS) : 4;
    float* df_taps = nullptr;
    long long df_hist[DF_ROWS + 1] = {};  // drafts accepted per round
    long long ng_rounds = 0, ng_acc = 0, ng_drafted = 0, ng_gated = 0;
    bool ng_draft = false;
    // Per prompt (reset by prefill): n-gram drafts only while their tokens per ms of round beat the head's (DraftGate;
    // deterministic mode prices a round by its rows instead of its wall time, so the choice is repeatable)
    DraftGate gate;
    void choose_draft(int head, int last) {
        draft = head;
        if (ngram.nmin) ngram.chain(last, dlen.k(), samp.temp <= 0.f, rng, drafts, dqs); else drafts.clear();
        if (!drafts.empty() && !gate.use_ngram()) { drafts.clear(); ng_gated++; }
        if (!(ng_draft = !drafts.empty())) { drafts = {head}; dqs = {{{head, 1.0}}}; }
    }
    void set_drafts(const std::vector<int>& d) {  // --check: teacher-forced drafts
        drafts = d; dqs.clear(); ng_draft = false;
        for (int t : d) dqs.push_back({{t, 1.0}});
    }
    // scratch
    float *rlog, *x, *h, *tmp, *moe, *big, *q, *k, *v, *qo, *ag, *apart, *z, *a, *b, *conv, *o, *act, *scr, *logits, *rw, *amv;
    int *ridx, *ams;
    const uint8_t** slots_d;
    cudaStream_t cs, cp;  // compute, copy (both non-blocking: the legacy default stream would serialize them)
    // expert slot cache (LRU); a slot is usable once ready[] (its admission copy has finished)
    uint8_t* arena = nullptr;
    int nslots = 0;
    std::vector<int> slot_of, owner;
    std::vector<char> ready, inflight;
    std::vector<uint64_t> last;
    uint64_t clock = 0;
    long long hits = 0, misses = 0, admits = 0;
    double cpu_s = 0;
    double ht[4] = {};  // host time per phase: launch (poll+flush+graph), wait for routing, CPU misses, admissions
    // the same per layer, split by whether the layer had a CPU miss: [0] all experts in VRAM, [1] >= 1 miss; [.][4] = layers
    double hs[2][5] = {};
    std::vector<const uint8_t*> eq;  // mmapped expert blobs [NL*E]
    std::vector<const float*> es;    // and their scales
    // CPU side of the MoE
    // CPU expert threads: one per physical core (logical / 2), at most 8: the CPU experts are RAM-bandwidth-bound and
    // 12 / 16 threads measured no faster on the 14-core i7-13650HX. MOEX_CPU_THREADS overrides.
    CpuExperts cpu{getenv("MOEX_CPU_THREADS") ? atoi(getenv("MOEX_CPU_THREADS")) : std::clamp((int)std::thread::hardware_concurrency() / 2, 2, 8)};
    // Host buffers mapped into the GPU's address space (zero-copy): kernels write the routing straight to the
    // host and read the CPU experts' result straight from it, so a layer needs no memcpy operations
    // (each small async copy costs a separate DMA op, ~10-20 us on WDDM; ~10% of the decode timeline).
    float *h_h, *w_h, *y_h;           // host views
    float *h_hd, *w_hd, *y_hd;        // device views of the same memory
    int* ids_hd;
    int* ids_h;
    unsigned *hmask_h, *hmask_hd;  // the GPU's hits among this layer's top-K (route_hits_k), so host and GPU always agree
    float* hw_d;
    int *nh_d, *pos_d;
    cudaEvent_t ev_route;
    // Device copy of the slot table (key -> slot pointer, null = not resident), so the GPU picks its
    // hits without a host round trip. Updated in stream order on cs by table_k with values passed as
    // kernel arguments (a pinned-memory copy would read the host value at execution time, not enqueue time).
    const uint8_t** table_d;
    TableUpd upd;
    std::vector<int> new_jobs;
    void table_set(int key, const uint8_t* p) {
        if (upd.n == TableUpd::N) flush_table();
        upd.key[upd.n] = key; upd.ptr[upd.n++] = p;
    }
    void flush_table() {
        if (upd.n) { table_k<<<1, TableUpd::N, 0, cs>>>(table_d, upd); upd.n = 0; }
    }
    // admission: loader thread copies mmap -> pinned stage -> slot on the copy stream
    static constexpr int NSTAGE = 96;  // the step graph admits a whole token's misses at once (~75 at 1K)
    int nstage = NSTAGE;               // stages in use (load())
    struct Stage {
        uint8_t* buf; cudaEvent_t after_compute, done, back_done; int slot = -1, key = -1; int back_io = -1; uint8_t *back_q, *back_s;
        std::atomic<int> back_ready{0};  // the backer thread has enqueued this victim's copy-back (back_done recorded)
    };
    Stage stage[NSTAGE];
    std::vector<int> free_st;                 // main thread only
    std::deque<int> todo, flying, backs;      // guarded by mu
    std::mutex mu;
    std::thread loader, backer;
    cudaStream_t cb = nullptr;  // VRAM victim -> RAM copy-backs (own RAM cache, exclusive)
    bool stop_loader = false;
    FILE* trace = nullptr;
    FILE* trace_ahead = nullptr;
    float *ahead_h = nullptr, *ahead_d = nullptr;  // [D] normed hidden state, then [5][E] router scores
    int trace_prompt = 0, trace_phase = 0;
    // profile (synchronizing, so it perturbs the speed it measures)
    bool prof = false;
    double tp[8] = {};

    explicit Engine(const char* root, int ctx_) : C(root), ctx(ctx_), rootdir(root) {
        // the expert format, from the scales' type: F32 = int4 gs64 symmetric, U8 = scale and zero point per 32 inputs
        const StTensor& qs = C.at("model.layers.0.mlp.experts.0.qs");
        g_zp = qs.dtype == "U8";
        EXPERT_BYTES = g_zp ? EXPERT_BYTES_ZP : EXPERT_BYTES_SYM;
        if (qs.bytes != EXPERT_BYTES - EXPERT_Q_BYTES) { fprintf(stderr, "unexpected expert scales (%s, %llu bytes)\n", qs.dtype.c_str(), (unsigned long long)qs.bytes); exit(1); }
        cpu.zp = g_zp;
        RS = EXPERT_BYTES - EXPERT_Q_BYTES + 4096; RSLOT = RQ + RS;
    }
    ~Engine() {
        if (pinner.joinable()) pinner.join();
        { std::lock_guard<std::mutex> g(mu); stop_loader = true; }
        if (loader.joinable()) loader.join();
        if (backer.joinable()) backer.join();
    }

    void loader_main() {
        const uint8_t* lq = nullptr; const float* ls = nullptr;
        while (true) {
            int i = -1;
            {
                std::lock_guard<std::mutex> g(mu);
                if (stop_loader) return;
                if (!todo.empty()) { i = todo.front(); todo.pop_front(); }
                if (i >= 0) { rc_loader_key = stage[i].key; lq = eq[stage[i].key]; ls = es[stage[i].key]; }
            }
            if (i < 0) { std::this_thread::sleep_for(std::chrono::microseconds(50)); continue; }
            Stage& st = stage[i];
            prefetch_experts(&st.key, 1);
            memcpy(st.buf, lq, EXPERT_Q_BYTES);  // may page-fault from SSD: this thread absorbs it
            memcpy(st.buf + EXPERT_Q_BYTES, ls, EXPERT_BYTES - EXPERT_Q_BYTES);
            { std::lock_guard<std::mutex> g(mu); rc_loader_key = -1; }
            if (st.back_io >= 0) {  // the victim's copy-back (backer thread, on cb) must finish before the overwrite
                while (!st.back_ready.load(std::memory_order_acquire)) std::this_thread::yield();
                CK(cudaStreamWaitEvent(cp, st.back_done));
            }
            CK(cudaStreamWaitEvent(cp, st.after_compute));  // nothing still reads the victim slot
            CK(cudaMemcpyAsync(arena + (size_t)st.slot * EXPERT_BYTES, st.buf, EXPERT_BYTES, cudaMemcpyHostToDevice, cp));
            if (!deterministic) {  // the GPU may use it from the next layer on (the host follows the GPU's hit mask)
                uint8_t** pub = (uint8_t**)(st.buf + EXPERT_BYTES);  // pinned, untouched until st.done
                *pub = arena + (size_t)st.slot * EXPERT_BYTES;
                CK(cudaMemcpyAsync(table_d + st.key, pub, sizeof(void*), cudaMemcpyHostToDevice, cp));
            }
            CK(cudaEventRecord(st.done, cp));
            std::lock_guard<std::mutex> g(mu);
            flying.push_back(i);
        }
    }

    // Copy-backs get their own thread and stream: enqueued by the loader they queued behind its admissions (each may
    // wait on an SSD page fault), and the CPU often needs the evicted expert right away (PLAN.md, 2.18 ms/token).
    // The slot holds a finished expert (ready), so the copy needs no wait; the admission's H2D waits for back_done.
    void backer_main() {
        while (true) {
            int i = -1;
            {
                std::lock_guard<std::mutex> g(mu);
                if (!backs.empty()) { i = backs.front(); backs.pop_front(); }
                else if (stop_loader) return;  // drained first: the loader may be waiting on one of these
            }
            if (i < 0) { std::this_thread::sleep_for(std::chrono::microseconds(20)); continue; }
            Stage& st = stage[i];
            const uint8_t* src = arena + (size_t)st.slot * EXPERT_BYTES;
            CK(cudaMemcpyAsync(st.back_q, src, EXPERT_Q_BYTES, cudaMemcpyDeviceToHost, cb));
            CK(cudaMemcpyAsync(st.back_s, src + EXPERT_Q_BYTES, EXPERT_BYTES - EXPERT_Q_BYTES, cudaMemcpyDeviceToHost, cb));
            CK(cudaEventRecord(rc_io[st.back_io].ev, cb));
            CK(cudaEventRecord(st.back_done, cb));
            rc_issued[st.back_io].store(1, std::memory_order_release);
            st.back_ready.store(1, std::memory_order_release);
        }
    }

    // Low-RAM mode (all experts don't fit in RAM, e.g. 16 GB machines): experts stay memory-mapped and Windows'
    // file cache keeps the recently used ones. Replaying route traces (tools/ram_sim.py), that recency policy is
    // close to the best possible (8 GB of experts: 20 SSD reads/token; locking a fixed hot set: 41), so what matters
    // is how each read happens: page faults pull an expert in small pieces (~2.4 ms, K14) while one large read of
    // 1.77 MB takes ~0.3-0.5 ms on NVMe. So every layer's missing experts are requested together, as large
    // parallel reads, as soon as the routing is known.
    bool low_ram = false;
    void prefetch_experts(const int* keys, int n) {
        if (!low_ram || n <= 0) return;
        std::vector<WIN32_MEMORY_RANGE_ENTRY> r;
        for (int i = 0; i < n; i++) {
            r.push_back({(void*)eq[keys[i]], EXPERT_Q_BYTES});
            r.push_back({(void*)es[keys[i]], EXPERT_BYTES - EXPERT_Q_BYTES});
        }
        PrefetchVirtualMemory(GetCurrentProcess(), r.size(), r.data(), 0);  // a hint: failure only costs speed
    }
    // ---- Own RAM expert cache (low-RAM mode, on by default; PLAN.md "16 GB machines: router-ahead prefetch") ----
    // Pinned slots filled by direct (unbuffered, overlapped) SSD reads instead of Windows' file cache, LRU. Size: the
    // RAM free at load minus 2 GB, or MOEX_RAM_GB=N (0 = off: Windows' file cache). VRAM and RAM hold different experts
    // (an expert admitted to VRAM leaves RAM, one evicted from VRAM is copied back over PCIe; MOEX_VICTIM=0 = off).
    // Layer l's graph predicts layer l+k's top-8 experts by its router on layer l's hidden state; the host prefetches
    // them at layer l+1 (MOEX_AHEAD=k, default 3: two layers before they're needed; 0 = off).
    // An expert not in the cache is still read through the file map (slow, correct).
    // The file offsets aren't 4 KB aligned: each part is read as its aligned superset, so a slot is [Q+4K][S+4K].
    static constexpr size_t RQ = EXPERT_Q_BYTES + 4096;
    size_t RS = 0, RSLOT = 0;  // set with the expert format (constructor)
    int rc_n = 0, ahead_k = 0;
    bool rc_victim = false;
    uint8_t* rc_base = nullptr;
    std::vector<const uint8_t*> mapq; std::vector<const float*> maps;  // file-map pointers: the fallback
    std::vector<int> rc_slot, rc_key, rc_io_of;  // key -> slot; slot -> key; slot -> io record in flight (-1)
    std::vector<char> rc_pf;                     // slot filled by a prefetch, not used yet
    std::list<int> rc_lru; std::vector<std::list<int>::iterator> rc_pos;  // slots in use, front = least recent
    std::vector<int> rc_free, rc_drops;
    std::vector<HANDLE> rc_files; std::vector<int> rc_fi; std::vector<uint64_t> rc_oq, rc_os;
    struct RcIo { OVERLAPPED ov[2]; cudaEvent_t ev; int slot = -1; bool pf = false, d2h = false; };
    std::vector<RcIo> rc_io; std::vector<int> rc_io_free, rc_flying;
    std::unique_ptr<std::atomic<int>[]> rc_issued{new std::atomic<int>[64]};  // copy-back enqueued by the loader
    int rc_loader_key = -1, rc_pf_flying = 0;
    long long rc_demand = 0, rc_pf_n = 0, rc_pf_used = 0, rc_backs = 0;
    double rc_wait = 0, rc_submit = 0;  // waiting for reads; main-thread time inside ReadFile
    double rc_wk[3] = {};               // of the wait: for a copy-back, a prefetch still in flight, a demand read
    int* pidx_h = nullptr; int *pidx_hd = nullptr, *pa_idx = nullptr; float *pa_h = nullptr, *pa_s = nullptr, *pa_w = nullptr;

    uint8_t* rcq(int s) { return rc_base + (size_t)s * RSLOT; }
    uint8_t* rcs(int s) { return rc_base + (size_t)s * RSLOT + RQ; }
    void rc_setup() {
        const char* gb = getenv("MOEX_RAM_GB");
        if (!low_ram) return;
        if (has_mtp) { if (gb) fprintf(stderr, "[ram] MOEX_RAM_GB is not supported with MTP: ignored\n"); return; }
        // the dense weights went to VRAM through the file map: hand their pages back first, so they count as free
        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
        MEMORYSTATUSEX ms{sizeof ms};
        GlobalMemoryStatusEx(&ms);
        const double want = gb ? atof(gb) : ms.ullAvailPhys / 1e9 - 2.0;  // 2 GB: the OS and other programs
        if (want < 1.0) return;  // too little to beat the file cache
        rc_n = std::min((int)(want * 1e9 / RSLOT), NL * E);
        rc_base = (uint8_t*)VirtualAlloc(nullptr, (size_t)rc_n * RSLOT, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!rc_base) { fprintf(stderr, "[ram] cannot allocate %.1f GB\n", want); exit(1); }
        // pinned: async copy-back. The driver may pin less (WSL2 stops at a few GB): keep what it pinned, minus 1 GB
        // for the pinned buffers allocated later, instead of failing; the slots past that are never used
        const size_t step = (size_t)512 * RSLOT;
        for (size_t o = 0; o < (size_t)rc_n * RSLOT; o += step)
            if (cudaHostRegister(rc_base + o, std::min(step, (size_t)rc_n * RSLOT - o), cudaHostRegisterDefault) != cudaSuccess) {
                cudaGetLastError();  // clear it
                for (const size_t keep = o > (1ull << 30) ? o - (1ull << 30) : 0; o > keep;) { o -= step; CK(cudaHostUnregister(rc_base + o)); }
                rc_n = (int)(o / RSLOT);
                fprintf(stderr, "[ram] the driver pins only part of RAM: own expert cache cut to %d slots (%.1f GB)\n", rc_n, o / 1e9);
                break;
            }
        if (!rc_n) { fprintf(stderr, "[ram] nothing could be pinned: experts come through the file cache\n"); return; }
        rc_victim = !getenv("MOEX_VICTIM") || atoi(getenv("MOEX_VICTIM"));
        ahead_k = getenv("MOEX_AHEAD") ? atoi(getenv("MOEX_AHEAD")) : 3;
        mapq = eq; maps = es;
        rc_slot.assign(NKEY, -1); rc_key.assign(rc_n, -1); rc_io_of.assign(rc_n, -1); rc_pf.assign(rc_n, 0); rc_pos.resize(rc_n);
        for (int i = rc_n; i--;) rc_free.push_back(i);
        std::unordered_map<std::string, int> fidx;
        rc_fi.assign(NKEY, -1); rc_oq.assign(NKEY, 0); rc_os.assign(NKEY, 0);
        for (int k = 0; k < NL * E; k++) {
            std::string ep = "model.layers." + std::to_string(k / E) + ".mlp.experts." + std::to_string(k % E) + ".";
            const StTensor &tq = C.at(ep + "merged_weight"), &ts = C.at(ep + "qs");
            if (tq.file != ts.file) { fprintf(stderr, "[ram] expert %d spans two files\n", k); exit(1); }
            auto it = fidx.find(tq.file);
            if (it == fidx.end()) {
                HANDLE f = CreateFileA(tq.file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                       FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
                if (f == INVALID_HANDLE_VALUE) { fprintf(stderr, "[ram] cannot open %s\n", tq.file.c_str()); exit(1); }
                it = fidx.emplace(tq.file, (int)rc_files.size()).first; rc_files.push_back(f);
            }
            rc_fi[k] = it->second; rc_oq[k] = tq.off; rc_os[k] = ts.off;
        }
        rc_io.resize(64);
        for (int i = 0; i < 64; i++) {
            for (auto& o : rc_io[i].ov) o.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            CK(cudaEventCreateWithFlags(&rc_io[i].ev, cudaEventDisableTiming));
            rc_io_free.push_back(i);
        }
        if (ahead_k) {
            CK(cudaHostAlloc((void**)&pidx_h, 2 * TOPK * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&pidx_hd, pidx_h, 0));
            pa_h = falloc(D); pa_s = falloc(E); pa_w = falloc(TOPK); CK(cudaMalloc(&pa_idx, TOPK * 4));
        }
        fprintf(stderr, "[ram] own expert cache: %d slots (%.1f GB), direct SSD reads%s%s\n", rc_n, (double)rc_n * RSLOT / 1e9,
                rc_victim ? ", VRAM/RAM exclusive (victim copy-back)" : "", ahead_k ? (", prefetch " + std::to_string(ahead_k) + " layers ahead").c_str() : "");
    }
    // A slot for a new expert: a free one, else the least recently used one that is complete and not being copied.
    int rc_take() {
        if (!rc_free.empty()) { int s = rc_free.back(); rc_free.pop_back(); return s; }
        std::lock_guard<std::mutex> g(mu);  // vs the loader reading eq/es
        for (auto it = rc_lru.begin(); it != rc_lru.end(); ++it) {
            const int s = *it, k = rc_key[s];
            if (rc_io_of[s] >= 0 || k == rc_loader_key) continue;
            eq[k] = mapq[k]; es[k] = maps[k]; rc_slot[k] = -1; rc_key[s] = -1; rc_pf[s] = 0;
            rc_lru.erase(it);
            return s;
        }
        return -1;
    }
    void rc_use(int s) { rc_lru.erase(rc_pos[s]); rc_lru.push_back(s); rc_pos[s] = std::prev(rc_lru.end()); }
    int rc_start(int key, int& s) {  // io record + slot for key; -1 if none is free
        if (rc_io_free.empty() || (s = rc_take()) < 0) return -1;
        int i = rc_io_free.back(); rc_io_free.pop_back();
        rc_key[s] = key; rc_slot[key] = s; rc_io_of[s] = i;
        rc_lru.push_back(s); rc_pos[s] = std::prev(rc_lru.end());
        rc_io[i].slot = s; rc_flying.push_back(i);
        return i;
    }
    bool rc_read(int key, bool pf) {
        int s, i = rc_start(key, s);
        if (i < 0) return false;
        RcIo& io = rc_io[i]; io.pf = pf; io.d2h = false;
        const uint64_t off[2] = {rc_oq[key], rc_os[key]}, len[2] = {EXPERT_Q_BYTES, EXPERT_BYTES - EXPERT_Q_BYTES};
        uint8_t* dst[2] = {rcq(s), rcs(s)};
        const double t0 = now();
        for (int p = 0; p < 2; p++) {
            const uint64_t a0 = off[p] & ~4095ull, n = ((off[p] + len[p] + 4095) & ~4095ull) - a0;
            OVERLAPPED& o = io.ov[p];
            ResetEvent(o.hEvent); o.Internal = o.InternalHigh = 0; o.Offset = (DWORD)a0; o.OffsetHigh = (DWORD)(a0 >> 32);
            if (!ReadFile(rc_files[rc_fi[key]], dst[p], (DWORD)n, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) {
                fprintf(stderr, "[ram] direct read failed (%lu)\n", GetLastError()); exit(1);
            }
        }
        rc_submit += now() - t0;
        if (pf) { rc_pf_flying++; rc_pf_n++; }
        return true;
    }
    // VRAM victim -> RAM, on cp ahead of the admission that overwrites it: enqueued by the loader thread with that
    // admission (st), or right here (st = null: the prefill slot claim, which then waits for cp)
    void rc_copy_back(int key, int vslot, Stage* st) {
        if (rc_slot[key] >= 0) return;
        int s, i = rc_start(key, s);
        if (i < 0) return;
        RcIo& io = rc_io[i]; io.pf = false; io.d2h = true;
        uint8_t *dq = rcq(s) + (rc_oq[key] & 4095), *ds = rcs(s) + (rc_os[key] & 4095);
        if (st) { rc_issued[i].store(0); st->back_ready.store(0); st->back_io = i; st->back_q = dq; st->back_s = ds; }
        else {
            const uint8_t* src = arena + (size_t)vslot * EXPERT_BYTES;
            CK(cudaMemcpyAsync(dq, src, EXPERT_Q_BYTES, cudaMemcpyDeviceToHost, cp));
            CK(cudaMemcpyAsync(ds, src + EXPERT_Q_BYTES, EXPERT_BYTES - EXPERT_Q_BYTES, cudaMemcpyDeviceToHost, cp));
            CK(cudaEventRecord(io.ev, cp));
            rc_issued[i].store(1);
        }
        rc_backs++;
    }
    bool rc_done(int i, bool wait) {
        RcIo& io = rc_io[i];
        if (io.d2h) {
            if (!rc_issued[i].load(std::memory_order_acquire)) {  // the loader hasn't enqueued it yet
                if (!wait) return false;
                while (!rc_issued[i].load(std::memory_order_acquire)) std::this_thread::yield();
            }
            if (wait) CK(cudaEventSynchronize(io.ev));
            else if (cudaEventQuery(io.ev) != cudaSuccess) return false;
        } else {
            for (int p = 0; p < 2; p++) {
                if (!wait && !HasOverlappedIoCompleted(&io.ov[p])) return false;
                DWORD n;
                if (!GetOverlappedResult(rc_files[rc_fi[rc_key[io.slot]]], &io.ov[p], &n, TRUE)) {
                    fprintf(stderr, "[ram] direct read failed (%lu)\n", GetLastError()); exit(1);
                }
            }
        }
        const int s = io.slot, k = rc_key[s];
        {
            std::lock_guard<std::mutex> g(mu);
            eq[k] = rcq(s) + (rc_oq[k] & 4095); es[k] = (const float*)(rcs(s) + (rc_os[k] & 4095));
        }
        rc_io_of[s] = -1; rc_pf[s] = io.pf;
        if (io.pf) rc_pf_flying--;
        rc_io_free.push_back(i);
        rc_flying.erase(std::find(rc_flying.begin(), rc_flying.end(), i));
        return true;
    }
    void rc_poll() {
        for (size_t j = rc_flying.size(); j--;) if (j < rc_flying.size()) rc_done(rc_flying[j], false);
        for (int k : rc_drops) {  // exclusive: admitted to VRAM, so the RAM copy goes
            const int s = rc_slot[k];
            if (s < 0 || rc_io_of[s] >= 0 || slot_of[k] < 0 || !ready[slot_of[k]]) continue;
            std::lock_guard<std::mutex> g(mu);
            if (k == rc_loader_key) continue;
            eq[k] = mapq[k]; es[k] = maps[k]; rc_slot[k] = -1; rc_key[s] = -1; rc_pf[s] = 0;
            rc_lru.erase(rc_pos[s]); rc_free.push_back(s);
        }
        rc_drops.clear();
    }
    // A layer's CPU misses: read the ones not in RAM (all together), wait for those still in flight.
    void rc_need(const int* keys, int n) {
        double t0 = now();
        for (int j = 0; j < n; j++) {
            const int k = keys[j], s = rc_slot[k];
            if (s >= 0) { if (rc_pf[s]) { rc_pf_used++; rc_pf[s] = 0; } rc_use(s); continue; }
            while (!rc_read(k, false)) rc_done(rc_flying.front(), true);  // no free io record: finish the oldest
            rc_demand++;
        }
        for (int j = 0; j < n; j++) {
            const int s = rc_slot[keys[j]];
            if (s < 0 || rc_io_of[s] < 0) continue;
            const int i = rc_io_of[s], kind = rc_io[i].d2h ? 0 : rc_io[i].pf ? 1 : 2;  // copy-back, prefetch, demand
            const double w0 = now();
            rc_done(i, true);
            rc_wk[kind] += now() - w0;
        }
        rc_wait += now() - t0;
    }
    void rc_prefetch(int l) {  // the previous layer's prediction, for layer l - 1 + ahead_k
        if (q4) return;  // q4 does not produce the router-ahead prediction yet
        const int src = l - 1, lt = src + ahead_k;
        if (!ahead_k || src < 0 || lt >= NL) return;
        for (int j = 0; j < TOPK && rc_pf_flying < 8; j++) {
            const int k = lt * E + pidx_h[(src & 1) * TOPK + j];
            if (slot_of[k] >= 0 || rc_slot[k] >= 0) continue;
            if (!rc_read(k, true)) break;
        }
    }
    void rc_fill() {  // load: the most-used experts (not in VRAM, when exclusive) fill the cache
        if (!rc_n) return;
        double t0 = now();
        std::vector<int> keys;
        for (int k = 0; k < NL * E; k++) if (uses[k] && !(rc_victim && slot_of[k] >= 0)) keys.push_back(k);
        std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return uses[a] > uses[b]; });
        int n = 0;
        for (int k : keys) {
            if (n >= rc_n) break;
            while (!rc_read(k, false)) rc_done(rc_flying.front(), true);
            n++;
        }
        while (!rc_flying.empty()) rc_done(rc_flying.front(), true);
        rc_submit = 0;
        fprintf(stderr, "[ram] own cache filled with the %d most-used experts%s, %.1f s\n", n, rc_victim ? " not in VRAM" : "", now() - t0);
    }
    void rc_report(long long toks) {
        if (!rc_n) return;
        const double t = (double)std::max(toks, 1LL);
        fprintf(stderr, "[ram] per token: %.1f demand reads, %.1f prefetched (%.1f used), %.1f copied back from VRAM | waiting for reads %.2f ms (copy-backs %.2f, late prefetches %.2f, "
                        "demand %.2f), issuing reads %.2f ms\n",
                rc_demand / t, rc_pf_n / t, rc_pf_used / t, rc_backs / t, 1e3 * rc_wait / t, 1e3 * rc_wk[0] / t, 1e3 * rc_wk[1] / t,
                1e3 * rc_wk[2] / t, 1e3 * rc_submit / t);
    }

    // Fills Windows' file cache with the most-used experts that fit in free RAM (not locked: the cache then
    // follows what is actually used).
    void prewarm_file_cache() {
        MEMORYSTATUSEX ms{sizeof ms};
        GlobalMemoryStatusEx(&ms);
        const size_t margin = 3ull << 30;  // the OS, other programs, and this process's own buffers
        const int n = (int)std::min<size_t>(NL * E, ms.ullAvailPhys > margin ? (ms.ullAvailPhys - margin) / EXPERT_BYTES : 0);
        std::vector<int> keys(NL * E);
        for (int i = 0; i < NL * E; i++) keys[i] = i;
        const std::vector<uint32_t> u = uses;  // snapshot: runs on the pinner thread while decode updates uses
        std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return u[a] > u[b]; });
        double t0 = now();
        for (int i = 0; i < n; i += 256) prefetch_experts(keys.data() + i, std::min(256, n - i));
        fprintf(stderr, "[ram] %d of %d experts (%.1f GB) read into the file cache, %.1f s\n", n, NL * E, n * (double)EXPERT_BYTES / 1e9, now() - t0);
    }

    // A CPU miss on a mapped page this process hasn't touched costs ~2.4 ms vs ~0.06 ms touched
    // (measured, K14). So: read every expert into RAM up front, fault each page into the working
    // set once, and ask Windows to keep the working set that large.
    void pin_experts_in_ram() {
        double t0 = now();
        std::vector<WIN32_MEMORY_RANGE_ENTRY> r;
        size_t total = 0;
        for (int k = 0; k < NKEY; k++) {
            if (!eq[k]) continue;  // no MTP head
            r.push_back({(void*)eq[k], EXPERT_Q_BYTES});
            r.push_back({(void*)es[k], EXPERT_BYTES - EXPERT_Q_BYTES});
            total += EXPERT_BYTES;
        }
        MEMORYSTATUSEX ms{sizeof ms};
        GlobalMemoryStatusEx(&ms);
        if (low_ram) {
            if (ms.ullTotalPhys < total + (5ull << 30))
                fprintf(stderr, "[ram] %.1f GB of RAM is below the ~%.0f GB needed to keep all %.1f GB of experts in memory: "
                                "the most-used experts are cached in RAM and the rest are read from the SSD when needed (slower decode)\n",
                        ms.ullTotalPhys / 1e9, (total + (5ull << 30)) / 1e9, total / 1e9);
            else fprintf(stderr, "[ram] low-RAM mode forced by MOEX_LOW_RAM (for testing): experts are read from the SSD when needed\n");
            // tools/prefetch_sim.py: ~+2.3 tok/s per extra GB free for experts in the 6-10 GB range
            fprintf(stderr, "[ram] TIP: %.1f GB of RAM is free right now. Close browser tabs and other apps before starting moex:\n"
                            "      every extra GB of free RAM is about +2 tokens/s.\n", ms.ullAvailPhys / 1e9);
            // the dense weights (~4 GB) were read through the map and already live in VRAM: hand their pages back.
            // (A working-set minimum to stop re-faults was measured: 21 -> 17 tok/s under memory pressure.)
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
            if (!rc_n) prewarm_file_cache();  // else the own RAM cache is filled after load
            return;
        }
        // ask for the largest minimum working set Windows will grant, in 1 GB steps
        SIZE_T got = 0;
        for (SIZE_T mn = total + (1ull << 30); mn > (2ull << 30) && !got; mn -= 1ull << 30)
            if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), mn, mn + (2ull << 30), QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) got = mn;
        // Fill the file cache with big sequential reads (4 KB page faults on a cold map read at random-I/O
        // speed), then fault the now-cached pages into the working set; 4 threads, one layer file at a time.
        std::atomic<int> next{0};
        std::atomic<uint64_t> sum{0};
        auto work = [&] {
            std::vector<uint8_t> buf(16 << 20);
            for (int l; (l = next.fetch_add(1)) < NL;) {
                HANDLE f = CreateFileA(C.at("model.layers." + std::to_string(l) + ".mlp.experts.0.qs").file.c_str(), GENERIC_READ,
                                       FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                DWORD got_b = 0;
                while (f != INVALID_HANDLE_VALUE && ReadFile(f, buf.data(), (DWORD)buf.size(), &got_b, nullptr) && got_b) {}
                if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
                uint64_t s = 0;
                for (size_t i = (size_t)l * E * 2; i < (size_t)(l + 1) * E * 2; i++)
                    for (size_t o = 0; o < r[i].NumberOfBytes; o += 4096) s += ((const uint8_t*)r[i].VirtualAddress)[o];
                sum += s;
            }
        };
        std::vector<std::thread> ths;
        for (int i = 0; i < 4; i++) ths.emplace_back(work);
        for (auto& t : ths) t.join();
        static volatile uint64_t sink; sink = sum;
        // keep them there: the minimum working set is only a hint, and prefill (which touches every expert)
        // measured 156k soft faults per 512 tokens without locks
        size_t locked = 0;
        for (auto& x : r) if (VirtualLock(x.VirtualAddress, x.NumberOfBytes)) locked += x.NumberOfBytes;
        fprintf(stderr, "[ram] %.1f GB of experts locked in the working set\n", locked / 1e9);
        fprintf(stderr, "[ram] %.1f GB of experts faulted in, %.1f s; min working set %.1f GB%s\n", total / 1e9, now() - t0,
                got / 1e9, got >= total ? "" : " (below the expert total: some CPU misses will page-fault)");
    }

    // MOEX_DETERMINISTIC=1 (greedy gates): every admission started so far is finished and published at each poll, so
    // residency, and with it which experts run on the CPU (int8 activations, other rounding than the GPU), depends
    // only on the tokens, not on copy timing: the run-to-run splits in PLAN.md. The kernels and the CPU pool already
    // reduce in a fixed order (no float atomics; each output element is one work item's loop). Costs the overlap of
    // admission copies with compute. Not for the low-RAM mode (own RAM cache reads are timing-dependent too).
    const bool deterministic = getenv("MOEX_DETERMINISTIC") != nullptr;
    // Publish finished admissions (main thread).
    void poll_admissions() {
        if (deterministic) {
            while (true) {  // the loader has taken and enqueued every job: each started stage is on `flying`
                { std::lock_guard<std::mutex> g(mu); if (todo.empty() && free_st.size() + flying.size() == (size_t)nstage) break; }
                std::this_thread::yield();
            }
            CK(cudaStreamSynchronize(cp));
        }
        std::lock_guard<std::mutex> g(mu);
        for (size_t n = flying.size(); n--;) {
            int i = flying.front(); flying.pop_front();
            if (cudaEventQuery(stage[i].done) == cudaSuccess) {
                Stage& st = stage[i];
                if (owner[st.slot] == st.key) {
                    ready[st.slot] = 1;
                    if (deterministic) table_set(st.key, arena + (size_t)st.slot * EXPERT_BYTES);  // else published by the copy
                    if (rc_victim) rc_drops.push_back(st.key);
                }
                inflight[st.slot] = 0;
                free_st.push_back(i);
            } else flying.push_back(i);
        }
    }

    // Eviction score: decayed use count with a 10-token half-life (log domain). Measured on 80-prompt
    // traces (tools/sim.py): 82.0% hit vs 80.8% LRU; longer half-lives lose (tau 200: 69%).
    static constexpr double TAU = 10.0;
    std::vector<double> G = std::vector<double>(NKEY, -INFINITY);

    // Warm start (--load): use counts per expert, summed over past sessions in hot_file (moex_hot.bin in the
    // model folder; the release ships one from our test prompts for the first run). The hottest experts fill
    // the VRAM slots at load instead of arriving one miss at a time during the first replies.
    std::vector<uint32_t> uses = std::vector<uint32_t>(NKEY, 0);
    std::string hot_file;
    bool warm = false;
    bool quiet = false;  // chat/serve: no per-prefill stats line
    void load_hot(const std::vector<std::string>& paths) {
        for (auto& p : paths) {
            FILE* f = fopen(p.c_str(), "rb");
            if (!f) continue;
            std::vector<uint32_t> u(NL * E);
            bool ok = fread(u.data(), 4, u.size(), f) == u.size();
            fclose(f);
            if (ok) { std::copy(u.begin(), u.end(), uses.begin()); return; }
        }
    }
    void save_hot() {
        FILE* f = fopen(hot_file.c_str(), "wb");
        if (!f) return;  // read-only model folder: the counts just aren't kept
        fwrite(uses.data(), 4, uses.size(), f);
        fclose(f);
    }
    void warm_slots() {
        std::vector<int> keys(NL * E);
        for (int i = 0; i < NL * E; i++) keys[i] = i;
        std::sort(keys.begin(), keys.end(), [&](int a, int b) { return uses[a] > uses[b]; });
        const double mx = std::max(uses[keys[0]], 1u);
        std::vector<const uint8_t*> tab(NKEY, nullptr);
        int n = 0;
        for (; n < nslots - nres && uses[keys[n]]; n++) {  // the tail slots belong to prefill
            const int key = keys[n];
            uint8_t* dst = arena + (size_t)n * EXPERT_BYTES;
            memcpy(stage[0].buf, eq[key], EXPERT_Q_BYTES);
            memcpy(stage[0].buf + EXPERT_Q_BYTES, es[key], EXPERT_BYTES - EXPERT_Q_BYTES);
            CK(cudaMemcpy(dst, stage[0].buf, EXPERT_BYTES, cudaMemcpyHostToDevice));
            owner[n] = key; slot_of[key] = n; ready[n] = 1; tab[key] = dst;
            G[key] = log(uses[key] / mx);  // <= 0: ranked like recent uses, then decays as usual
        }
        CK(cudaMemcpy(table_d, tab.data(), tab.size() * sizeof(void*), cudaMemcpyHostToDevice));
        fprintf(stderr, "[load] %d most-used experts preloaded into VRAM\n", n);
    }
    long long tokens = 0;
    void touch(int key) {
        uses[key]++;
        double v = tokens / TAU, g = G[key];
        G[key] = g == -INFINITY ? v : std::max(g, v) + log1p(exp(-fabs(g - v)));
    }

    // Start copying expert `key` into the lowest-scoring slot not used this layer step; skipped when all stages are busy.
    // Admit only experts whose decayed use count (10-token half-life) is >= admit_min: an admission moves ~3x an
    // expert's bytes through RAM (mmap -> pinned -> PCIe) while a CPU miss reads it once, and the CPU experts are
    // RAM-bandwidth-bound. 2.5 measured best at 1K (raw 50.8 -> 56.0, MTP 58.7 -> 64.6; PLAN.md). Low-RAM mode
    // (own RAM cache, SSD reads) keeps 0 = admit every miss. MOEX_ADMIT_MIN overrides.
    double admit_min = 2.5;
    void admit(int key) {
        if (free_st.empty()) return;
        if (admit_min > 0 && exp(G[key] - tokens / TAU) < admit_min) return;
        int s = -1; double best = INFINITY;
        for (int i = 0; i < nslots; i++) {
            double sc = owner[i] < 0 ? -INFINITY : G[owner[i]];
            if (!inflight[i] && last[i] != clock && sc < best) { best = sc; s = i; }
        }
        if (s < 0) return;
        const int i = free_st.back();
        stage[i].back_io = -1;
        if (owner[s] >= 0 && ready[s] && rc_victim) rc_copy_back(owner[s], s, &stage[i]);
        if (owner[s] >= 0) { slot_of[owner[s]] = -1; if (ready[s]) table_set(owner[s], nullptr); }
        owner[s] = key; slot_of[key] = s; ready[s] = 0; inflight[s] = 1; last[s] = clock;
        free_st.pop_back();
        stage[i].slot = s; stage[i].key = key;
        admits++;
        new_jobs.push_back(i);
    }
    // After a layer's admit() calls: evictions reach the device table, then the copies may start
    // (each waits for everything enqueued on cs so far, which includes the last reads of its victim).
    void start_admissions() {
        if (new_jobs.empty()) return;
        flush_table();
        for (int i : new_jobs) CK(cudaEventRecord(stage[i].after_compute, cs));
        std::lock_guard<std::mutex> g(mu);
        for (int i : new_jobs) { todo.push_back(i); if (stage[i].back_io >= 0) backs.push_back(i); }
        new_jobs.clear();
    }

    // a then b, contiguous (decode reads the router and the shared-expert gate in one GEMV)
    half* wup2(const std::string& a, int64_t na, const std::string& b, int64_t nb) {
        if ((int64_t)C.at(a).bytes != na * 2 || (int64_t)C.at(b).bytes != nb * 2) { fprintf(stderr, "shape mismatch %s\n", a.c_str()); exit(1); }
        half* d; CK(cudaMalloc(&d, (na + nb) * 2));
        CK(cudaMemcpy(d, C.map(a), na * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d + na, C.map(b), nb * 2, cudaMemcpyHostToDevice));
        return d;
    }
    half* wup(const std::string& n, int64_t numel) {
        const StTensor& s = C.at(n);
        if ((int64_t)s.bytes != numel * 2) { fprintf(stderr, "shape mismatch %s\n", n.c_str()); exit(1); }
        half* d; CK(cudaMalloc(&d, s.bytes));
        CK(cudaMemcpy(d, C.map(n), s.bytes, cudaMemcpyHostToDevice));
        return d;
    }
    // Dense matrix groups stored int6 gs64 instead of int8 (--q6 groups, "none" = all int8; same names as --q4).
    // Default: the mix within the KL budget on eval1 + code1 + agent1 (PLAN.md "Step 1: 6-bit mix").
    std::string q6groups = "dn_out,lm_head,sh_d";
    bool is_q6(const char* g) const {
        std::string l = "," + q6groups + ",";
        return !f16 && l.find("," + std::string(g) + ",") != std::string::npos;
    }
    // Dense matrix groups stored int4 gs64 instead of int8 (--q4 dn_in,dn_out,attn_qkv,attn_o,sh_gu,sh_d,lm_head).
    std::string q4groups;
    bool is_q4(const char* g) const {
        std::string l = "," + q4groups + ",";
        return !f16 && l.find("," + std::string(g) + ",") != std::string::npos;
    }
    // MOEX_DENSE=dir (research): matrices found there in tools/quant_dense.py's packed formats (src/dense_ovr.h: int4 /
    // int6, gs 32 / 64, symmetric or with zero points, optional AWQ input scales) replace the container's; their group is
    // kept as F16 holding the dequantized values, so any packed file screens without a kernel.
    std::unique_ptr<Container> dense_ovr = getenv("MOEX_DENSE") ? std::make_unique<Container>(getenv("MOEX_DENSE")) : nullptr;
    Mat dense_override(std::initializer_list<std::pair<std::string, int64_t>> parts, int64_t I) {
        int64_t O = 0;
        for (auto& [n, rows] : parts) O += rows;
        std::vector<half> h((size_t)(O * I));
        int64_t off = 0;
        for (auto& [n, rows] : parts) {
            half* dst = h.data() + off * I;
            dequant_packed(*dense_ovr, n, rows, I, [&](int64_t k, float w) { dst[k] = __float2half(w); });
            off += rows;
        }
        half* f; CK(cudaMalloc(&f, h.size() * 2));
        CK(cudaMemcpy(f, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        return {f, nullptr, nullptr, nullptr};
    }
    // Row-concatenation of matrices with the same input width I, as F16, int8 + per-row scales, or int4 gs64.
    Mat wmat(std::initializer_list<std::pair<std::string, int64_t>> parts, int64_t I, const char* group) {
        if (dense_ovr && !f16 && dense_ovr->has(parts.begin()->first + ".s")) return dense_override(parts, I);
        // research: MOEX_FQ=group:bits:gs:asym,... keeps that group as F16 holding fake-quantized values
        int fq[3] = {0, 0, 0};
        if (const char* e = getenv("MOEX_FQ")) {
            std::string l = std::string(",") + e;
            size_t k = l.find("," + std::string(group) + ":");
            if (k != std::string::npos) sscanf(l.c_str() + k + 2 + strlen(group), "%d:%d:%d", &fq[0], &fq[1], &fq[2]);
        }
        if (fq[0] && !f16) {
            int64_t O = 0; for (auto& [n, rows] : parts) O += rows;
            half* f; CK(cudaMalloc(&f, O * I * 2));
            int64_t off = 0;
            for (auto& [n, rows] : parts) { CK(cudaMemcpy(f + off * I, C.map(n), rows * I * 2, cudaMemcpyHostToDevice)); off += rows; }
            fakequant_rows_k<<<(int)O, 64>>>(f, (int)I, fq[0], fq[1], fq[2]);
            CK(cudaGetLastError());
            return {f, nullptr, nullptr, nullptr};
        }
        const bool q4 = is_q4(group);
        if (is_q6(group) && !q4) {
            int64_t O = 0; for (auto& [n, rows] : parts) O += rows;
            uint8_t *lo, *hi; float* sc;
            CK(cudaMalloc(&lo, O * I / 2)); CK(cudaMalloc(&hi, O * I / 4)); CK(cudaMalloc(&sc, O * (I / 64) * 4));
            int64_t off = 0;
            for (auto& [n, rows] : parts) {  // the synchronous copy orders qtmp's reuse after the previous quantize
                CK(cudaMemcpy(qtmp, C.map(n), rows * I * 2, cudaMemcpyHostToDevice));
                quantize_rows_q6_k<<<(int)rows, 64>>>(qtmp, lo + off * I / 2, hi + off * I / 4, sc + off * (I / 64), (int)I);
                CK(cudaGetLastError());
                off += rows;
            }
            Mat m; m.s = sc; m.q6 = lo; m.q6h = hi;
            return m;
        }
        int64_t O = 0;
        for (auto& [n, rows] : parts) {
            if ((int64_t)C.at(n).bytes != rows * I * 2) { fprintf(stderr, "shape mismatch %s\n", n.c_str()); exit(1); }
            O += rows;
        }
        half* f = nullptr; int8_t* q = nullptr; float* sc = nullptr; uint8_t* p4 = nullptr;
        if (f16) CK(cudaMalloc(&f, O * I * 2));
        else if (q4) { CK(cudaMalloc(&p4, O * I / 2)); CK(cudaMalloc(&sc, O * (I / 64) * 4)); }
        else { CK(cudaMalloc(&q, O * I)); CK(cudaMalloc(&sc, O * 4)); }
        int64_t off = 0;
        for (auto& [n, rows] : parts) {
            if (f16) CK(cudaMemcpy(f + off * I, C.map(n), rows * I * 2, cudaMemcpyHostToDevice));
            else {  // the synchronous copy also orders qtmp's reuse after the previous quantize
                CK(cudaMemcpy(qtmp, C.map(n), rows * I * 2, cudaMemcpyHostToDevice));
                if (q4) quantize_rows_q4_k<<<(int)rows, 64>>>(qtmp, p4 + off * I / 2, sc + off * (I / 64), (int)I);
                else quantize_rows_i8_k<<<(int)rows, 256>>>(qtmp, q + off * I, sc + off, (int)I);
                CK(cudaGetLastError());
            }
            off += rows;
        }
        return {f, q, sc, p4};
    }
    static float* falloc(size_t n, bool zero = false) {
        float* d; CK(cudaMalloc(&d, n * 4)); if (zero) CK(cudaMemset(d, 0, n * 4)); return d;
    }

    void load() {
        double t0 = now();
        gemv_q6_init();
        gemv_q4_init();
        size_t vf[5], vtot; CK(cudaMemGetInfo(&vf[0], &vtot));  // VRAM audit: free before load, after weights, after the
                                                                // F16 staging is freed, after the scratch, after the cache
        q4 = C.has("model.layers.1.ple.key_proj.weight");
        embed = (const half*)C.map("model.embed_tokens.weight");
        if (!f16) CK(cudaMalloc(&qtmp, (size_t)V * D * 2));  // largest matrix
        lm_head = wmat({{"lm_head.weight", V}}, D, "lm_head");
        if (q4) {
            mix_norm = wup("hyper_connection_mixer.hc_norm.weight", HCG * D);
            mix_down = wmat({{"hyper_connection_mixer.input_mix_weight_down.weight", 256}}, HCG * D, "mix_down");
            mix_up = wmat({{"hyper_connection_mixer.input_mix_weight_up.weight", HCG * D}}, 256, "mix_up");
            const std::string pp = rootdir + "/ple-ngram.bin";
            ple_f = fopen(pp.c_str(), "rb");
            if (!ple_f) { fprintf(stderr, "missing %s\n", pp.c_str()); exit(1); }
            char magic[4]; uint64_t rows; uint32_t dim, rb;
            if (fread(magic, 1, 4, ple_f) != 4 || memcmp(magic, "PLET", 4) || fread(&rows, 8, 1, ple_f) != 1 ||
                fread(&dim, 4, 1, ple_f) != 1 || fread(&rb, 4, 1, ple_f) != 1) {
                fprintf(stderr, "bad %s\n", pp.c_str()); exit(1);
            }
            ple_rows = rows; ple_dim = dim; ple_rb = rb;
            if (dim != 128 || rb != 72) { fprintf(stderr, "PLE table is %llux%u (row %u B); expected 128 dims, 72 B rows\n", (unsigned long long)rows, dim, rb); exit(1); }
        } else {
            norm = wup("model.norm.weight", D);
        }
        // MTP: +7-10% on a 6 GB GPU with every expert in RAM (PLAN.md), so main() turns it on there by default; on
        // low-RAM machines the draft token's extra experts become extra SSD reads (and the own RAM cache needs it off)
        has_mtp = C.has("mtp.fc.weight") && (want_mtp || getenv("MOEX_MTP"));
        if (want_mtp && !has_mtp) fprintf(stderr, "[mtp] --mtp needs the MTP head (mtp.safetensors): run `moex download` once more\n");
        if (q4 && ctx > IDX_TOP * IDX_POOL) {  // Qwen4 past 2048 cells: QSA (sparse attention over selected blocks)
            if (!C.has("model.layers.3.self_attn.indexer.q_proj.weight")) {
                fprintf(stderr, "[qwen4] no QSA indexer in this container; clamping ctx %d -> %d\n", ctx, IDX_TOP * IDX_POOL);
                ctx = IDX_TOP * IDX_POOL;
            } else if (has_mtp && (mtp_asked || !ctx_asked)) {  // MTP asked for, or the default context: keep MTP
                fprintf(stderr, "[qwen4] QSA with MTP is not implemented yet; clamping ctx %d -> %d (--no-mtp for a longer context)\n", ctx, IDX_TOP * IDX_POOL);
                ctx = IDX_TOP * IDX_POOL;
            } else {
                if (has_mtp) {  // a --ctx past 2048 without --mtp: the context wins, MTP (on by default here) goes off
                    fprintf(stderr, "[qwen4] --ctx %d: MTP off for QSA (sparse attention past %d cells); --mtp keeps MTP and clamps to %d\n", ctx, IDX_TOP * IDX_POOL, IDX_TOP * IDX_POOL);
                    has_mtp = false;
                }
                qsa = true;
            }
        }
        L.resize(NL + has_mtp);
        for (int i = 0; i < NL + has_mtp; i++) {
            std::string p = i < NL ? "model.layers." + std::to_string(i) + "." : "mtp.layers.0.", m = p + "mlp.";
            LayerW& w = L[i];
            if (q4) {
                w.in_ln = w.post_ln = nullptr;
                w.hc_a_norm = wup(p + "attn_hyper_connection.hc_norm.weight", HCG * D);
                w.hc_a_di = wmat({{p + "attn_hyper_connection.input_mix_weight_down.weight", 256},
                                  {p + "attn_hyper_connection.block_inject_weight.weight", HCG}}, HCG * D, "hc_a_di");
                w.hc_a_up = wmat({{p + "attn_hyper_connection.input_mix_weight_up.weight", HCG * D}}, 256, "hc_a_up");
                w.hc_f_norm = wup(p + "mlp_hyper_connection.hc_norm.weight", HCG * D);
                w.hc_f_di = wmat({{p + "mlp_hyper_connection.input_mix_weight_down.weight", 256},
                                  {p + "mlp_hyper_connection.block_inject_weight.weight", HCG}}, HCG * D, "hc_f_di");
                w.hc_f_up = wmat({{p + "mlp_hyper_connection.input_mix_weight_up.weight", HCG * D}}, 256, "hc_f_up");
            } else {
                w.in_ln = wup(p + "input_layernorm.weight", D);
                w.post_ln = wup(p + "post_attention_layernorm.weight", D);
            }
            w.router = wup2(m + "gate.weight", (int64_t)E * D, m + "shared_expert_gate.weight", D);  // row E: the shared gate
            w.sh_gu = wmat({{m + "shared_expert.gate_proj.weight", SI}, {m + "shared_expert.up_proj.weight", SI}}, D, "sh_gu");
            w.sh_d = wmat({{m + "shared_expert.down_proj.weight", D}}, SI, "sh_d");
            w.sh_gate = w.router + (size_t)E * D;
            if (is_attn(i)) {
                std::string a = p + "self_attn.";
                w.attn_qkv = wmat({{a + "q_proj.weight", AH * 2 * AHD}, {a + "k_proj.weight", AKV * AHD}, {a + "v_proj.weight", AKV * AHD}}, D, "attn_qkv");
                w.o = wmat({{a + "o_proj.weight", D}}, AH * AHD, "attn_o");
                w.qn = wup(a + "q_norm.weight", AHD);
                w.kn = wup(a + "k_norm.weight", AHD);
                w.kv = kv_alloc(AKV, ctx, kv_turbo);
                if (qsa && C.has(a + "indexer.k_proj.weight")) {  // QSA indexer: keys and queries
                    w.ik_w = wup(a + "indexer.k_proj.weight", (int64_t)IDX_D * D);
                    w.ik_n = wup(a + "indexer.k_norm.weight", IDX_D);
                    w.iq_w = wup(a + "indexer.q_proj.weight", (int64_t)IDX_H * IDX_D * D);
                    w.iq_n = wup(a + "indexer.q_norm.weight", IDX_D);
                    CK(cudaMalloc(&w.ik_ring, (size_t)IDX_RING * IDX_D * 2)); CK(cudaMemset(w.ik_ring, 0, (size_t)IDX_RING * IDX_D * 2));
                    const size_t nb = (size_t)(ctx + IDX_POOL) / IDX_POOL + 1;  // the MTP layer runs one position ahead
                    CK(cudaMalloc(&w.ik_pool, nb * IDX_D * 2)); CK(cudaMemset(w.ik_pool, 0, nb * IDX_D * 2));
                    if (!idx_kr) {
                        idx_kr = falloc((size_t)IDX_TMAX * IDX_D);
                        idx_qr = falloc((size_t)IDX_TMAX * IDX_H * IDX_D); idx_q = falloc((size_t)IDX_TMAX * IDX_H * IDX_D);
                        idx_sc = falloc((size_t)IDX_SROWS * (nb + 1));  // nb >= the blocks of any position
                        CK(cudaMalloc(&idx_sel, (size_t)IDX_TMAX * IDX_SELMAX * 4)); CK(cudaMalloc(&idx_seln, IDX_TMAX * 4));
                        qsa_part = falloc((size_t)IDX_TMAX * AH * (AHD + 2));  // a prefill chunk's rows, one split each
                    }
                }
            } else {
                std::string a = p + "linear_attn.";
                w.dn_in = wmat({{a + "in_proj_qkv.weight", DC}, {a + "in_proj_z.weight", DVH * DNV},
                                {a + "in_proj_a.weight", DVH}, {a + "in_proj_b.weight", DVH}}, D, "dn_in");
                w.out = wmat({{a + "out_proj.weight", D}}, DVH * DNV, "dn_out");
                w.conv = wup(a + "conv1d.weight", (int64_t)DC * CONVK);
                w.nw = wup(a + "norm.weight", DNV);
                w.alog = wup(a + "A_log", DVH);
                w.dtb = wup(a + "dt_bias", DVH);
                w.ring = falloc((size_t)DC * (CONVK - 1), true);
                w.S = falloc((size_t)DVH * DNK * DNV, true);
            }
            if (q4 && i == 1) {
                w.pl_key = wmat({{p + "ple.key_proj.weight", HCG * D}}, D, "pl_key");
                w.pl_value = wmat({{p + "ple.value_proj.weight", D}}, D, "pl_value");
                w.pl_nk = wup(p + "ple.norm_key.weight", HCG * D);
                w.pl_nq = wup(p + "ple.norm_query.weight", HCG * D);
                w.pl_nc = wup(p + "ple.norm_conv.weight", HCG * D);
                w.pl_conv = wup(p + "ple.conv1d.weight", (int64_t)HCG * D * CONVK);
            }
        }
        if (has_mtp) {
            mtp_fc = wmat({{"mtp.fc.weight", D}}, 2 * D, "mtp_fc");
            mtp_ne = wup("mtp.pre_fc_norm_embedding.weight", D);
            if (q4) {
                mtp_nh = wup("mtp.pre_fc_norm_hidden.weight", HCG * D);
                mtp_mix_norm = wup("mtp.hyper_connection_mixer.hc_norm.weight", HCG * D);
                mtp_mix_down = wmat({{"mtp.hyper_connection_mixer.input_mix_weight_down.weight", 256}}, HCG * D, "mtp_mix_down");
                mtp_mix_up = wmat({{"mtp.hyper_connection_mixer.input_mix_weight_up.weight", HCG * D}}, 256, "mtp_mix_up");
            } else {
                mtp_nh = wup("mtp.pre_fc_norm_hidden.weight", D);
                mtp_norm = wup("mtp.norm.weight", D);
            }
        }
        CK(cudaMemGetInfo(&vf[1], &vtot));
        if (qtmp) { CK(cudaDeviceSynchronize()); CK(cudaFree(qtmp)); qtmp = nullptr; }
        CK(cudaMemGetInfo(&vf[2], &vtot));
        CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));
        x = falloc(D); h = falloc(D); tmp = falloc(D); moe = falloc(D);
        q = falloc(AH * 2 * AHD + 2 * AKV * AHD); k = q + AH * 2 * AHD; v = k + AKV * AHD; qo = falloc(AH * AHD); ag = falloc(AH * AHD);
        big = falloc(DC + DVH * DNV + 2 * DVH); z = big + DC; a = z + DVH * DNV; b = a + DVH;
        conv = falloc(DC); o = falloc(DVH * DNV);
        act = falloc(TOPK * EI); scr = falloc(2 * SI + D + 1); rlog = falloc(E + 1); logits = falloc(V); rw = falloc(TOPK);
        amv = falloc(ARGMAX_BLOCKS + 1);
        if (q4) {
            H = falloc(HCG * D); HN = falloc(HCG * D); hmix = falloc(D);
            hdi = falloc(256 + HCG); hinj = hdi + 256; hup = falloc(HCG * D);
            ple_emb = falloc(D); ple_keyv = falloc(HCG * D); ple_valv = falloc(D); ple_gatev = falloc(HCG);
            ple_gn = falloc(HCG * D); ple_convv = falloc(HCG * D); ple_state = falloc((size_t)HCG * D * 9, true);
            if (has_mtp) {  // the MTP round's T-row scratch (Hc is the main stream, Hm the MTP layer's)
                Hc = falloc((size_t)VT * HCG * D); HNc = falloc((size_t)VT * HCG * D);
                hmixc = falloc((size_t)VT * D); hdi_c = falloc((size_t)VT * (256 + HCG));
                hdnc = falloc((size_t)VT * 256); hupc = falloc((size_t)VT * HCG * D);
                hinjc_a = falloc((size_t)VT * HCG); hinjc_f = falloc((size_t)VT * HCG);
                Hm = falloc((size_t)VT * HCG * D); mtp_cat4 = falloc((size_t)VT * HCG * 2 * D);
                mtp_hsrc = falloc(HCG * D);
                ple_emb_c = falloc((size_t)VT * D); ple_keyc = falloc((size_t)VT * HCG * D);
                ple_valc = falloc((size_t)VT * D); ple_gatec = falloc((size_t)VT * HCG);
                ple_gnc = falloc((size_t)VT * HCG * D); ple_convc = falloc((size_t)VT * HCG * D);
                ple_state_c = falloc((size_t)VT * HCG * D * 9);
            }
        }
        CK(cudaMalloc(&ridx, TOPK * 4)); CK(cudaMalloc(&ams, ARGMAX_BLOCKS * 4));
        CK(cudaMalloc(&slots_d, TOPK * sizeof(void*)));
        apart = falloc(VT * AH * ASPLIT * (AHD + 2));  // decode, or the MTP round's rows
        alloc_prefill();
        if (has_mtp) {
            CK(cudaMalloc(&vbuf, carve_prefill(nullptr, VT, false)));
            mtp_cat = falloc((size_t)CH * 2 * D); lg2 = falloc((size_t)VT * V); dlog = falloc(V);
            build_draft_head();
            snap_rows = ngram.nmin ? dlen.kmax : mtp2 > 0 ? std::max(2, mtp_chain) : 1;
            if (getenv("MOEX_DFLASH")) snap_rows = std::max(snap_rows, df_n);  // the DFlash verify window is up to df_n + 1 rows
            CK(cudaHostAlloc((void**)&sexp_h, ARGMAX_BLOCKS * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&sexp_hd, sexp_h, 0));
            snap = falloc(NDN * DNS); rsnap = falloc((size_t)snap_rows * RSTRIDE);
            if (snap_rows > 1) {  // replay inputs for rows 1 .. kmax - 1 (~1 MB per draft row)
                rp_conv = falloc(NDN * (snap_rows - 1) * DC); rp_ab = falloc(NDN * (snap_rows - 1) * 2 * DVH);
                rp_out = falloc((size_t)(snap_rows - 1) * DVH * DNV);
            }
            snap_bytes = (NDN * DNS + (size_t)snap_rows * RSTRIDE + (snap_rows > 1 ? NDN * (snap_rows - 1) * (DC + 2 * DVH) + (size_t)(snap_rows - 1) * DVH * DNV : 0)) * 4;
        }
        if (const char* dfp = getenv("MOEX_DFLASH")) {  // the DFlash2 block drafter (~310 MB of VRAM, taken from the expert cache)
            if (dfp[0] && has_mtp && q4 && !f16) {
                df2 = std::make_unique<Df2>();
                std::string derr;
                const double d0 = now();
                df2->embed = embed;  // the target's pieces: load() sizes the head's logit buffer from V
                df2->lm = lm_head;
                df2->V = V;
                df2->cs = cs;
                if (df2->load(dfp, derr)) {
                    CK(cudaMalloc(&df_taps, (size_t)DF_CTXMAX * DF_L * D * 4));
                    const char* ec = getenv("DF2_CAUSAL"), * ep = getenv("DF2_PLAIN");
                    df2->df_causal = ec ? atoi(ec) : 0;
                    df2->df_plain = ep ? atoi(ep) : 0;
                    df_on = true;
                    fprintf(stderr, "[dflash] %s: %d drafts/block, loaded in %.1f s\n", dfp, df_n, now() - d0);
                } else fprintf(stderr, "[dflash] off: %s\n", derr.c_str());
            } else if (dfp[0]) fprintf(stderr, "[dflash] off: MOEX_DFLASH needs --mtp and the q4 model\n");
        }
        eq.assign(NKEY, nullptr); es.assign(NKEY, nullptr);
        for (int l = 0; l < NL + has_mtp; l++) for (int e = 0; e < E; e++) {
            std::string ep = (l < NL ? "model.layers." + std::to_string(l) + "." : std::string("mtp.layers.0.")) + "mlp.experts." + std::to_string(e) + ".";
            eq[l * E + e] = C.map(ep + "merged_weight");
            es[l * E + e] = (const float*)C.map(ep + "qs");
            if (C.at(ep + "qs").bytes != EXPERT_BYTES - EXPERT_Q_BYTES) { fprintf(stderr, "%sqs: not the model's expert format\n", ep.c_str()); exit(1); }
        }
        low_ram = low_ram_machine();
        admit_min = getenv("MOEX_ADMIT_MIN") ? atof(getenv("MOEX_ADMIT_MIN")) : low_ram ? 0.0 : admit_min;
        rc_setup();
        if (pin_async) pinner = std::thread([this] { pin_experts_in_ram(); });  // until done, misses may page-fault
        else pin_experts_in_ram();
        // every byte of VRAM left (minus headroom for the driver) becomes expert slots
        size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
        vf[3] = fr;  // the [vram] line's scratch is measured against CUDA's count
        if (!getenv("MOEX_CUDA_FREE")) fr = std::max(fr, std::min(nvml_free(), tot));  // MOEX_CUDA_FREE=1: CUDA's count (smaller cache)
        const size_t reserve = (getenv("MOEX_RESERVE_MB") ? atoi(getenv("MOEX_RESERVE_MB")) : 320) * (1ull << 20);  // env: testing smaller caches
        nslots = (int)((fr - std::min(fr, reserve) + (getenv("MOEX_EXTRA_MB") ? atoll(getenv("MOEX_EXTRA_MB")) << 20 : 0)) / EXPERT_BYTES);  // PROBE
        const size_t pfb = q4 ? carve_prefill(nullptr, QCH, true, true) : carve_prefill(nullptr);
        nslots = std::min(nslots, NKEY + (int)((pfb + EXPERT_BYTES - 1) / EXPERT_BYTES));  // big GPUs: every expert fits
        nres = (int)((pfb + EXPERT_BYTES - 1) / EXPERT_BYTES);
        if (nslots < 3 * nres) { nring = 2; nres = (int)((pfb + EXPERT_BYTES - 1) / EXPERT_BYTES); }  // small GPUs
        if (nslots < nres + 2 * TOPK) { fprintf(stderr, "only %d expert slots fit; need >= %d\n", nslots, 2 * TOPK); exit(1); }
        CK(cudaMalloc(&arena, (size_t)nslots * EXPERT_BYTES));
        CK(cudaMemGetInfo(&vf[4], &vtot));
        {
            const double MB = 1 << 20;
            const size_t kv = (size_t)(NL / 4 + has_mtp) * kv_bytes(AKV, ctx, kv_turbo);
            const size_t dn = (size_t)(NL - NL / 4) * ((size_t)DC * (CONVK - 1) + (size_t)DVH * DNK * DNV) * 4;
            const size_t lmh = f16 ? (size_t)V * D * 2 : is_q6("lm_head") ? (size_t)V * D * 3 / 4 + (size_t)V * (D / 64) * 4 : (size_t)V * D + (size_t)V * 4;
            const size_t router = (size_t)(NL + has_mtp) * E * D * 2;
            const size_t weights = vf[0] - vf[1] - (f16 ? 0 : (size_t)V * D * 2) - kv - dn;  // minus the F16 staging
            const size_t snapb = snap_bytes;
            fprintf(stderr, "[vram] total %.0f MB, in use before load %.0f (CUDA context, display, other apps) | lm_head %.0f | "
                            "dense + MTP head %.0f (incl. routers f16 %.0f) | KV cache %.0f (ctx %d%s) | DeltaNet state %.0f | "
                            "decode/MTP scratch %.0f (incl. MTP snapshot %.0f) | expert cache %d slots = %.0f MB (prefill borrows %d) | "
                            "free %.0f (reserve)\n",
                    vtot / MB, (vtot - vf[0]) / MB, lmh / MB, (weights - lmh) / MB, router / MB, kv / MB, ctx, kv_turbo ? ", turbo4/turbo3" : ", int8", dn / MB,
                    (vf[2] - vf[3]) / MB, snapb / MB, nslots, nslots * (double)EXPERT_BYTES / MB, nres, vf[4] / MB);
        }
        if (!q4) carve_prefill(arena + (size_t)(nslots - nres) * EXPERT_BYTES);
        slot_of.assign(NKEY, -1); owner.assign(nslots, -1); last.assign(nslots, 0);
        ready.assign(nslots, 0); inflight.assign(nslots, 0);
        auto mapped = [](auto** hp, auto** dp, size_t bytes) {
            CK(cudaHostAlloc((void**)hp, bytes, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer((void**)dp, *hp, 0));
        };
        mapped(&hmask_h, &hmask_hd, 16);  // 4 hit-mask words: T*K up to 72 (MTP chain / DFlash block)
        mapped(&h_h, &h_hd, D * 4); mapped(&y_h, &y_hd, D * 4); mapped(&w_h, &w_hd, TOPK * 4); mapped(&ids_h, &ids_hd, TOPK * 4);
        CK(cudaMalloc(&hw_d, TOPK * 4)); CK(cudaMalloc(&nh_d, 4));
        CK(cudaMalloc(&table_d, NKEY * sizeof(void*))); CK(cudaMemset(table_d, 0, NKEY * sizeof(void*)));
        CK(cudaEventCreateWithFlags(&ev_route, cudaEventDisableTiming));
        CK(cudaMalloc(&pos_d, 4));
        // the step and MTP round graphs start a whole token's / round's copies only after the graph: 96 stages; the
        // per-layer MTP path (MOEX_ROUND_GRAPH=0, or no graphs: low-RAM mode) admits per layer, where more stages only
        // add churn (32: -4% at 96)
        const bool round_graph_off = (getenv("MOEX_ROUND_GRAPH") && atoi(getenv("MOEX_ROUND_GRAPH")) == 0) || !graphs_possible();
        nstage = getenv("MOEX_NSTAGE") ? std::clamp(atoi(getenv("MOEX_NSTAGE")), 8, NSTAGE) : has_mtp && round_graph_off ? 32 : NSTAGE;
        for (int i = 0; i < nstage; i++) {
            CK(cudaMallocHost(&stage[i].buf, EXPERT_BYTES + 64));  // + the slot pointer the copy publishes
            CK(cudaEventCreateWithFlags(&stage[i].after_compute, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&stage[i].done, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&stage[i].back_done, cudaEventDisableTiming));
            free_st.push_back(i);
        }
        if (warm) warm_slots();
        rc_fill();
        loader = std::thread([this] { loader_main(); });
        if (rc_victim) { CK(cudaStreamCreateWithFlags(&cb, cudaStreamNonBlocking)); backer = std::thread([this] { backer_main(); }); }
        capture_graphs();
        fprintf(stderr, "[load] %.1f s, dense %s, %d expert slots (%.2f GB, %.1f%% of %d experts), ctx %d, %d CPU threads%s%s\n",
                now() - t0, f16 ? "F16" : ("int8" + (q6groups != "none" ? ", int6: " + q6groups : "") + (q4groups.empty() ? "" : ", int4: " + q4groups)).c_str(), nslots, nslots * (double)EXPERT_BYTES / 1e9, 100.0 * nslots / (NL * E), NL * E, ctx,
                cpu.pool.n_threads(), has_mtp ? ", MTP on" : "", deterministic ? ", deterministic" : "");
    }

    // New conversation: recurrent state back to zero (KV rows are overwritten position by position).
    void reset() {
        recent.clear(); ngram.reset();
        for (int l = 0; l < NL; l++) if (!is_attn(l)) {
            CK(cudaMemsetAsync(L[l].ring, 0, (size_t)DC * (CONVK - 1) * 4, cs));
            CK(cudaMemsetAsync(L[l].S, 0, (size_t)DVH * DNK * DNV * 4, cs));
        }
        if (q4) {
            ple_hist.clear();
            CK(cudaMemsetAsync(ple_state, 0, (size_t)HCG * D * 9 * 4, cs));
        }
    }

    // ---- prompt checkpoints (local) ----
    // A changed history (a client re-tokenizing a reply, editing or trimming messages, a regenerated answer) used to
    // restart the prompt at position 0: the DeltaNet state cannot be rewound. A checkpoint is that state (conv ring and
    // recurrent S of the 30 linear-attention layers, 63 MB) at one position, in host memory. K/V rows need no copy (a
    // position's rows never change, later ones are overwritten), and the MTP layer is attention only. Session::generate
    // restores the latest checkpoint inside the unchanged prefix and reads only the rest.
    // MOEX_CKPT=N checkpoints kept (default 4, 0 = off); MOEX_CKPT_EVERY=N: one at the first chunk end past every
    // multiple of N prompt positions (default 8192), plus one before every prompt's last token (Session::generate).
    struct Ckpt { int pos; std::vector<float> st; std::vector<float> ple; std::vector<int> hist; std::vector<half> idx; };
    std::vector<Ckpt> ckpts;   // sorted by pos; each holds the state after positions [0, pos)
    std::vector<float> ckpt_spare;  // an evicted checkpoint's buffer, reused by the next save
    const int ckpt_max = getenv("MOEX_CKPT") ? std::max(0, atoi(getenv("MOEX_CKPT"))) : 4;
    const int ckpt_every = getenv("MOEX_CKPT_EVERY") ? std::max(0, atoi(getenv("MOEX_CKPT_EVERY"))) : 8192;
    static constexpr size_t CKPT_RING = (size_t)DC * (CONVK - 1);
    void ckpt_save(int pos) {
        if (ckpt_max <= 0 || pos <= 0) return;
        Ckpt c{pos, std::move(ckpt_spare)};
        ckpt_spare.clear();
        c.st.resize(NDN * (CKPT_RING + (size_t)DVH * DNK * DNV));
        CK(cudaStreamSynchronize(cs));
        size_t o = 0;
        for (int l = 0; l < NL; l++) if (!is_attn(l)) {
            CK(cudaMemcpyAsync(c.st.data() + o, L[l].ring, CKPT_RING * 4, cudaMemcpyDeviceToHost, cs)); o += CKPT_RING;
            CK(cudaMemcpyAsync(c.st.data() + o, L[l].S, (size_t)DVH * DNK * DNV * 4, cudaMemcpyDeviceToHost, cs)); o += (size_t)DVH * DNK * DNV;
        }
        if (q4) {
            c.ple.resize((size_t)HCG * D * 9);
            CK(cudaMemcpyAsync(c.ple.data(), ple_state, c.ple.size() * 4, cudaMemcpyDeviceToHost, cs));
            c.hist = ple_hist;
        }
        // QSA: the raw indexer keys of the last IDX_POOL positions up to pos: the main layers' partial block
        // [pos & ~3, pos) and the MTP layer's, which runs one position ahead (pos included). Later positions of an
        // abandoned history may wrap the ring over them. Pooled keys of complete blocks need no copy (like K/V rows).
        c.idx.clear();
        {
            size_t nl = 0, o = 0;
            for (auto& w : L) nl += w.ik_ring != nullptr;
            c.idx.resize(nl * IDX_POOL * IDX_D);  // sized once: the copies below are asynchronous
            for (auto& w : L) if (w.ik_ring)
                for (int r = 0; r < IDX_POOL; r++, o += IDX_D) {
                    const int q = pos - (IDX_POOL - 1) + r;
                    if (q >= 0) CK(cudaMemcpyAsync(c.idx.data() + o, w.ik_ring + (size_t)(q & (IDX_RING - 1)) * IDX_D, IDX_D * 2, cudaMemcpyDeviceToHost, cs));
                }
        }
        CK(cudaStreamSynchronize(cs));
        auto it = std::lower_bound(ckpts.begin(), ckpts.end(), pos, [](const Ckpt& a, int p) { return a.pos < p; });
        if (it != ckpts.end() && it->pos == pos) { ckpt_spare = std::move(it->st); it->st = std::move(c.st); }
        else ckpts.insert(it, std::move(c));
        while ((int)ckpts.size() > ckpt_max) {  // drop the one closest to its predecessor (never the newest position)
            size_t best = 0;
            for (size_t i = 1; i + 1 < ckpts.size(); i++)
                if (ckpts[i].pos - ckpts[i - 1].pos < ckpts[best].pos - (best ? ckpts[best - 1].pos : 0)) best = i;
            ckpt_spare = std::move(ckpts[best].st);
            ckpts.erase(ckpts.begin() + best);
        }
    }
    // the latest checkpoint at or before position limit, or nullptr
    const Ckpt* ckpt_find(int limit) const {
        const Ckpt* r = nullptr;
        for (const Ckpt& c : ckpts) if (c.pos <= limit) r = &c;
        return r;
    }
    // state back to checkpoint c; toks[0..c.pos) are the context's tokens (the repetition penalty / n-gram history)
    void ckpt_restore(const Ckpt& c, const int* toks) {
        size_t o = 0;
        for (int l = 0; l < NL; l++) if (!is_attn(l)) {
            CK(cudaMemcpyAsync(L[l].ring, c.st.data() + o, CKPT_RING * 4, cudaMemcpyHostToDevice, cs)); o += CKPT_RING;
            CK(cudaMemcpyAsync(L[l].S, c.st.data() + o, (size_t)DVH * DNK * DNV * 4, cudaMemcpyHostToDevice, cs)); o += (size_t)DVH * DNK * DNV;
        }
        if (q4 && c.ple.size() == (size_t)HCG * D * 9) {
            CK(cudaMemcpyAsync(ple_state, c.ple.data(), c.ple.size() * 4, cudaMemcpyHostToDevice, cs));
            ple_hist = c.hist;
        }
        {
            size_t nl = 0, o = 0;
            for (auto& w : L) nl += w.ik_ring != nullptr;
            if (c.idx.size() != nl * IDX_POOL * IDX_D) {  // a partial copy would leave stale raw keys: refuse it
                fprintf(stderr, "[ckpt] checkpoint at %d holds %zu QSA indexer values, expected %zu\n", c.pos, c.idx.size(), nl * IDX_POOL * IDX_D);
                exit(1);
            }
            for (auto& w : L) if (w.ik_ring)
                for (int r = 0; r < IDX_POOL; r++, o += IDX_D) {
                    const int q = c.pos - (IDX_POOL - 1) + r;
                    if (q >= 0) CK(cudaMemcpyAsync(w.ik_ring + (size_t)(q & (IDX_RING - 1)) * IDX_D, c.idx.data() + o, IDX_D * 2, cudaMemcpyHostToDevice, cs));
                }
        }
        recent.clear(); ngram.reset();
        for (int i = ngram.nmin ? 0 : std::max(0, c.pos - (int)TokList::N); i < c.pos; i++) note(toks[i]);
    }
    // checkpoints past position pos belong to a history that was just abandoned
    void ckpt_drop_after(int pos) {
        while (!ckpts.empty() && ckpts.back().pos > pos) { ckpt_spare = std::move(ckpts.back().st); ckpts.pop_back(); }
    }

    void mark(int i, double& t) { if (prof) { CK(cudaStreamSynchronize(cs)); double n = now(); tp[i] += n - t; t = n; } }

    // All of layer l's GPU work: mixer, post norm, router (+ routing to the host, ev_route), then the
    // Qwen4 hyper-connections: mix the 4 streams into one D-wide block input and apply the block's output back.
    void hc_pre(const Mat& di, const Mat& up, const half* nrm, const float* src,
                float* hn, float* hd, float* hu, float* hm, int T) {
        if (T != 1) { fprintf(stderr, "hc_pre: only one row is supported\n"); exit(1); }  // scratch is one row
        rmsnorm_hc(src, nrm, hn, HCG, D, EPS, T, cs);
        if (T == 1) gemv(di, hn, hd, HCG * D, 256 + HCG, cs);  // fused down|inject
        else gemm(di, hn, hd, T, HCG * D, 256 + HCG, cs);
        hc_silu_div_k<<<(T * 256 + 255) / 256, 256, 0, cs>>>(hd, T * 256, (float)HCG);
        if (T == 1) gemv(up, hd, hu, 256, HCG * D, cs);
        else gemm(up, hd, hu, T, 256, HCG * D, cs);
        hc_sigmoid_k<<<(T * HCG * D + 255) / 256, 256, 0, cs>>>(hu, T * HCG * D, 1.f, 1.f);
        hc_mix_k<<<dim3((D + 255) / 256, T), 256, 0, cs>>>(hn, hu, hm, HCG, D);
        hc_sigmoid_k<<<(T * HCG + 255) / 256, 256, 0, cs>>>(hd + 256, T * HCG, 2.f, 1.f / (float)HCG);
        if (getenv("MOEX_Q4_HCMEAN")) {  // debug: plain mean input, unit injection
            fill1_k<<<(T * HCG * D + 255) / 256, 256, 0, cs>>>(hu, T * HCG * D);
            fill1_k<<<(T * HCG + 255) / 256, 256, 0, cs>>>(hd + 256, T * HCG);
        }
    }
    void hc_final(const float* src, float* out) {
        rmsnorm_hc(src, mix_norm, HN, HCG, D, EPS, 1, cs);
        gemv(mix_down, HN, hdi, HCG * D, 256, cs);
        hc_silu_div_k<<<1, 256, 0, cs>>>(hdi, 256, (float)HCG);
        gemv(mix_up, hdi, hup, 256, HCG * D, cs);
        hc_sigmoid_k<<<(HCG * D + 255) / 256, 256, 0, cs>>>(hup, HCG * D, 1.f, 1.f);
        if (getenv("MOEX_Q4_HCMEAN")) fill1_k<<<(HCG * D + 255) / 256, 256, 0, cs>>>(hup, HCG * D);
        hc_mix_k<<<dim3((D + 255) / 256, 1), 256, 0, cs>>>(HN, hup, out, HCG, D);
    }
    // PLE: 16 hashed n-gram rows -> 2048 floats. The table rows are IQ4_NL; the history is the last two tokens (EOS resets).
    void ple_prepare(int tok, int row = -1) {
        const uint32_t t0 = (uint32_t)tok;
        const uint32_t t1 = ple_hist.size() > 0 ? (uint32_t)ple_hist.back() : 248044u;
        const uint32_t t2 = ple_hist.size() > 1 ? (uint32_t)ple_hist[ple_hist.size() - 2] : 248044u;
        const uint64_t m2u = (uint64_t)t0 * (uint64_t)PLE_MUL[0] ^ (uint64_t)t1 * (uint64_t)PLE_MUL[1];
        const uint64_t m3u = m2u ^ (uint64_t)t2 * (uint64_t)PLE_MUL[2];
        const int64_t m2 = (int64_t)m2u, m3 = (int64_t)m3u;  // torch int64 wraps signed; remainder is floor-mod
        ple_host.resize(D);
        for (int h = 0; h < 16; h++) {
            const int64_t d = PLE_VOCAB[h];
            int64_t r = (h < 8 ? m2 : m3) % d;
            if (r < 0) r += d;
            const uint64_t id = (uint64_t)PLE_OFF[h] + (uint64_t)r;
            if (id >= ple_rows) { fprintf(stderr, "PLE row %llu out of range\n", (unsigned long long)id); exit(1); }
            uint8_t row[72];
            _fseeki64(ple_f, 20 + (int64_t)id * ple_rb, SEEK_SET);
            if (fread(row, 1, ple_rb, ple_f) != ple_rb) { fprintf(stderr, "PLE table read failed\n"); exit(1); }
            for (int b = 0; b < 4; b++) {
                half dh; memcpy(&dh, row + b * 18, 2);
                const float dsc = __half2float(dh);
                const uint8_t* q = row + b * 18 + 2;
                for (int j = 0; j < 16; j++) {
                    ple_host[h * 128 + b * 32 + j] = dsc * KV_IQ4[q[j] & 0xF];
                    ple_host[h * 128 + b * 32 + 16 + j] = dsc * KV_IQ4[q[j] >> 4];
                }
            }
        }
        CK(cudaMemcpyAsync(row >= 0 ? ple_emb_c + (size_t)row * D : ple_emb, ple_host.data(), sizeof(float) * D, cudaMemcpyHostToDevice, cs));
        if (tok == 248044) ple_hist.clear();
        else { ple_hist.push_back(tok); if (ple_hist.size() > 2) ple_hist.erase(ple_hist.begin()); }
    }
    void ple_add_decode(LayerW& w) {
        gemv(w.pl_key, ple_emb, ple_keyv, D, HCG * D, cs);
        rmsnorm_hc(ple_keyv, w.pl_nk, ple_convv, HCG, D, EPS, 1, cs);  // separate buffer: rmsnorm_hc is __restrict__
        gemv(w.pl_value, ple_emb, ple_valv, D, D, cs);
        rmsnorm_hc(H, w.pl_nq, ple_gn, HCG, D, EPS, 1, cs);
        ple_gate_k<<<1, HCG, 0, cs>>>(ple_convv, ple_gn, ple_gatev, HCG, D);
        ple_gated_k<<<(HCG * D + 255) / 256, 256, 0, cs>>>(ple_gatev, ple_valv, ple_keyv, HCG, D);
        rmsnorm_hc(ple_keyv, w.pl_nc, ple_gn, HCG, D, EPS, 1, cs);
        ple_conv_k<<<(HCG * D + 255) / 256, 256, 0, cs>>>(ple_gn, w.pl_conv, ple_state, ple_convv, HCG * D, 1);
        ple_add_k<<<(HCG * D + 255) / 256, 256, 0, cs>>>(H, ple_keyv, ple_convv, HCG, D, 1);
    }

    // T-row variants for Qwen4's MTP round: the same math as hc_pre/ple_add_decode, batched over the round's rows.
    void hc_pre_rows(const Mat& di, const Mat& up, const half* nrm, const float* src, float* hm, float* inj, int T) {
        rmsnorm_hc(src, nrm, HNc, HCG, D, EPS, T, cs);
        gemm(di, HNc, hdi_c, T, HCG * D, 256 + HCG, cs);  // fused down | inject, row stride 256 + HCG
        hc_gate_silu_k<<<dim3((256 + HCG + 255) / 256, T), 256, 0, cs>>>(hdi_c, hdnc, inj, HCG, 256);
        gemm(up, hdnc, hupc, T, 256, HCG * D, cs);
        hc_mix_sig_k<<<dim3((D + 255) / 256, T), 256, 0, cs>>>(HNc, hupc, hm, HCG, D);
    }
    void hc_mix_w(const float* src, const half* nrm, const Mat& down, const Mat& up, float* out) {
        rmsnorm_hc(src, nrm, HNc, HCG, D, EPS, 1, cs);
        gemv(down, HNc, hdi_c, HCG * D, 256, cs);
        hc_silu_div_k<<<1, 256, 0, cs>>>(hdi_c, 256, (float)HCG);
        gemv(up, hdi_c, hupc, 256, HCG * D, cs);
        hc_sigmoid_k<<<(HCG * D + 255) / 256, 256, 0, cs>>>(hupc, HCG * D, 1.f, 1.f);
        hc_mix_k<<<dim3((D + 255) / 256, 1), 256, 0, cs>>>(HNc, hupc, out, HCG, D);
    }
    void ple_add_rows(LayerW& w, int T, bool verify) {
        if (getenv("MOEX_Q4_NOPLE")) return;
        gemm(w.pl_key, ple_emb_c, ple_keyc, T, D, HCG * D, cs);
        rmsnorm_hc(ple_keyc, w.pl_nk, ple_convc, HCG, D, EPS, T, cs);  // separate buffer: rmsnorm_hc is __restrict__
        gemm(w.pl_value, ple_emb_c, ple_valc, T, D, D, cs);
        rmsnorm_hc(Hcur, w.pl_nq, ple_gnc, HCG, D, EPS, T, cs);
        ple_gate_k<<<dim3(1, T), HCG, 0, cs>>>(ple_convc, ple_gnc, ple_gatec, HCG, D);
        ple_gated_k<<<dim3((HCG * D + 255) / 256, T), 256, 0, cs>>>(ple_gatec, ple_valc, ple_keyc, HCG, D);
        rmsnorm_hc(ple_keyc, w.pl_nc, ple_gnc, HCG, D, EPS, T, cs);
        for (int t = 0; t < T; t++) {  // the conv state is sequential: one row at a time, snapshotting it for rollback
            ple_conv_k<<<(HCG * D + 255) / 256, 256, 0, cs>>>(ple_gnc + (size_t)t * HCG * D, w.pl_conv, ple_state,
                                                             ple_convc + (size_t)t * HCG * D, HCG * D, 1);
            if (verify) CK(cudaMemcpyAsync(ple_state_c + (size_t)t * HCG * D * 9, ple_state,
                                          sizeof(float) * HCG * D * 9, cudaMemcpyDeviceToDevice, cs));
        }
        ple_add_k<<<dim3((HCG * D + 255) / 256, T), 256, 0, cs>>>(Hcur, ple_keyc, ple_convc, HCG, D, T);
    }

    // MOEX_QSA_DUMP=file (debug): after each prompt, the pooled indexer keys of the complete blocks before position npos,
    // to compare with llama.cpp's indexer_k: "QSAK", int32 layers, blocks, dim, the layers' indices, then fp16
    // [layers][blocks][dim]. Every indexer layer, the MTP layer (NL) last when loaded (it runs one position ahead).
    void qsa_dump(int npos) {
        const char* f = getenv("MOEX_QSA_DUMP");
        if (!f) return;
        std::vector<int> ls;
        for (int l = 0; l < (int)L.size(); l++) if (L[l].ik_pool) ls.push_back(l);
        const int nb = npos / IDX_POOL;
        std::vector<half> h((size_t)ls.size() * nb * IDX_D);
        CK(cudaStreamSynchronize(cs));
        for (size_t i = 0; i < ls.size(); i++)
            CK(cudaMemcpy(h.data() + i * nb * IDX_D, L[ls[i]].ik_pool, (size_t)nb * IDX_D * 2, cudaMemcpyDeviceToHost));
        FILE* fo = fopen(f, "wb");
        if (!fo) { fprintf(stderr, "[qsa] cannot write %s\n", f); return; }
        const int hd[3] = {(int)ls.size(), nb, IDX_D};
        const bool ok = fwrite("QSAK", 1, 4, fo) == 4 && fwrite(hd, 4, 3, fo) == 3 && fwrite(ls.data(), 4, ls.size(), fo) == ls.size() &&
                        fwrite(h.data(), 2, h.size(), fo) == h.size();
        if (fclose(fo) != 0 || !ok) { fprintf(stderr, "[qsa] writing %s failed: the dump is incomplete\n", f); remove(f); return; }
        fprintf(stderr, "[qsa] %zu layers x %d blocks of pooled indexer keys -> %s\n", ls.size(), nb, f);
    }

    // MOEX_QSA_DENSE=1 (debug): every row attends to every cell, through the same kernels (QSA's effect vs quantization)
    const bool qsa_dense = getenv("MOEX_QSA_DENSE") != nullptr;
    // MOEX_QSA_SELDUMP=file MOEX_QSA_SELPOS=p1,p2,.. (debug): the blocks each layer selects for prompt rows at those
    // positions, written after the prompt as "QSAS", int32 layers, rows, IDX_TOP, positions, layers, then int32
    // [layers][rows][IDX_TOP] (block indices, ascending; -1 pads a row that selected everything)
    std::map<std::pair<int, int>, std::vector<int>> seldump;
    void idx_seldump(int l, int T) {
        const char* f = getenv("MOEX_QSA_SELDUMP"), *ps = getenv("MOEX_QSA_SELPOS");
        if (!f || !ps || qsa_hpos < 0) return;
        for (const char* c = ps; *c; ) {
            const int p = atoi(c);
            if (p >= qsa_hpos && p < qsa_hpos + T) {
                const int r = p - qsa_hpos;
                int n; std::vector<int> cells(IDX_SELMAX);
                CK(cudaStreamSynchronize(cs));
                CK(cudaMemcpy(&n, idx_seln + r, 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(cells.data(), idx_sel + (size_t)r * IDX_SELMAX, IDX_SELMAX * 4, cudaMemcpyDeviceToHost));
                std::vector<int> b(IDX_TOP, -1);
                for (int i = 0; n >= 0 && i < IDX_TOP && i * IDX_POOL < n - (n % IDX_POOL); i++) b[i] = cells[(size_t)i * IDX_POOL] / IDX_POOL;
                seldump[{l, p}] = b;
            }
            while (*c && *c != ',') c++;
            if (*c) c++;
        }
    }
    void idx_seldump_write() {
        const char* f = getenv("MOEX_QSA_SELDUMP");
        if (!f || seldump.empty()) return;
        std::vector<int> ls, rs;
        for (auto& [k, v] : seldump) { if (std::find(ls.begin(), ls.end(), k.first) == ls.end()) ls.push_back(k.first);
                                       if (std::find(rs.begin(), rs.end(), k.second) == rs.end()) rs.push_back(k.second); }
        std::sort(ls.begin(), ls.end()); std::sort(rs.begin(), rs.end());
        FILE* fo = fopen(f, "wb");
        if (!fo) { fprintf(stderr, "[qsa] cannot write %s\n", f); return; }
        const int hd[3] = {(int)ls.size(), (int)rs.size(), IDX_TOP};
        bool ok = fwrite("QSAS", 1, 4, fo) == 4 && fwrite(hd, 4, 3, fo) == 3 && fwrite(rs.data(), 4, rs.size(), fo) == rs.size() &&
                  fwrite(ls.data(), 4, ls.size(), fo) == ls.size();
        for (int l : ls) for (int r : rs) { auto it = seldump.find({l, r}); std::vector<int> v = it != seldump.end() ? it->second : std::vector<int>(IDX_TOP, -1);
                                            ok = ok && fwrite(v.data(), 4, v.size(), fo) == v.size(); }
        if (fclose(fo) != 0 || !ok) { fprintf(stderr, "[qsa] writing %s failed\n", f); remove(f); return; }
        fprintf(stderr, "[qsa] %zu layers x %zu rows of selected blocks -> %s\n", ls.size(), rs.size(), f);
    }
    // QSA selection of T rows of block input x (after idx_rows: the blocks a row closes are visible to it): the indexer
    // queries, the block scores (IDX_SROWS rows at a time) and each row's cells -> idx_sel / idx_seln.
    void idx_select(const LayerW& w, const float* x, int T) {
        if (qsa_dense) { CK(cudaMemsetAsync(idx_seln, 0xff, (size_t)T * 4, cs)); return; }  // -1: all cells
        gemv_f16(w.iq_w, x, idx_qr, D, IDX_H * IDX_D, cs, T);
        idx_q_k<<<dim3(IDX_H, T), IDX_D, 0, cs>>>(idx_qr, w.iq_n, idx_q, pos_d, ROT, THETA, EPS);
        const int nb = (ctx + IDX_POOL) / IDX_POOL + 1;
        for (int r0 = 0; r0 < T; r0 += IDX_SROWS) {
            const int R = std::min(IDX_SROWS, T - r0);
            idx_score_k<<<dim3((nb + 127) / 128, R), 128, 0, cs>>>(idx_q, w.ik_pool, idx_sc, pos_d, r0, nb);
            idx_select_k<<<R, 1024, 0, cs>>>(idx_sc, idx_sel, idx_seln, pos_d, r0, nb);
        }
    }

    // QSA indexer keys of T rows of block input x at positions *pos_d.. (raw keys to the ring, pooled keys of the
    // blocks they close). A block is pooled when its last member is processed and always overwritten: rows an MTP
    // round rejects are processed again before their block can close, so a rejected token never stays pooled.
    void idx_rows(const LayerW& w, const float* x, int T) {
        if (T > IDX_TMAX) { fprintf(stderr, "idx_rows: %d rows > %d\n", T, IDX_TMAX); exit(1); }
        gemv_f16(w.ik_w, x, idx_kr, D, IDX_D, cs, T);
        idx_keys(idx_kr, w.ik_n, w.ik_ring, w.ik_pool, pos_d, T, ROT, THETA, EPS, cs);
    }

    // resident experts and the shared expert. Host-independent, so it is captured once as a CUDA graph:
    // ~18 launches at ~7 us each on WDDM become one graph launch.
    void enqueue_layer(int l, bool full = false) {
        LayerW& w = L[l];
        if (q4) {
            if (l == 1 && !getenv("MOEX_Q4_NOPLE")) ple_add_decode(w);
            hc_pre(w.hc_a_di, w.hc_a_up, w.hc_a_norm, H, HN, hdi, hup, hmix, 1);
            if (is_attn(l)) {
                if (w.ik_w) { idx_rows(w, hmix, 1); idx_select(w, hmix, 1); }
                gemv(w.attn_qkv, hmix, q, D, AH * 2 * AHD + 2 * AKV * AHD, cs);
                if (w.ik_w) attn_sel(q, k, v, w.qn, w.kn, qo, w.kv, ag, AH, AKV, pos_d, ctx, ROT, THETA, EPS, 1, 0, cs, apart, ASPLIT, idx_sel, idx_seln);
                else attn_decode(q, k, v, w.qn, w.kn, qo, w.kv, ag, AH, AKV, pos_d, ctx, ROT, THETA, EPS, 1, 0, cs, apart, ASPLIT);
                gemv(w.o, ag, tmp, AH * AHD, D, cs);
            } else {
                gemv(w.dn_in, hmix, big, D, DC + DVH * DNV + 2 * DVH, cs);
                deltanet_core(big, z, a, b, DC + DVH * DNV + 2 * DVH, w.conv, w.alog, w.dtb, w.nw, w.ring, w.S, conv, o, DC, CONVK, DVH, DKH, EPS, 1, cs, nullptr, nullptr, 0, true);
                gemv(w.out, o, tmp, DVH * DNV, D, cs);
            }
            hc_post(H, tmp, hinj, HCG, D, 1, cs);
            hc_pre(w.hc_f_di, w.hc_f_up, w.hc_f_norm, H, HN, hdi, hup, hmix, 1);
            gemv_f16(w.router, hmix, rlog, D, E + 1, cs);
            router_topk(rlog, E, TOPK, NORM_TOPK, ridx, rw, cs);
            route_hits_k<<<1, 32, 0, cs>>>(ridx, rw, TOPK, l * E, table_d, slots_d, hw_d, nh_d, hmask_hd);
            if (full) export_signal_k<<<1, 256, 0, cs>>>(hmix, ridx, rw, h_hd, ids_hd, w_hd, D, TOPK, seq_d, rflag_hd + l);
            else {
                export_route_k<<<(D + 255) / 256, 256, 0, cs>>>(hmix, ridx, rw, h_hd, ids_hd, w_hd, D, TOPK);
                cudaStreamCaptureStatus cst;
                CK(cudaStreamIsCapturing(cs, &cst));
                if (cst == cudaStreamCaptureStatusActive) CK(cudaEventRecordWithFlags(ev_route, cs, cudaEventRecordExternal));
                else CK(cudaEventRecord(ev_route, cs));
            }
            experts_forward(slots_d, hw_d, TOPK, hmix, act, moe, cs, nh_d);
            shared_expert_add(w.sh_gu, w.sh_d, rlog + E, hmix, moe, scr, D, SI, cs);
            if (full) {
                wait_add_k<<<1, 256, 0, cs>>>(moe, y_hd, seq_d, dflag_hd + l, D, abort_hd, l, NL, spin_ns, waited_hd);
                hc_post(H, moe, hinj, HCG, D, 1, cs);
            }
            return;
        }
        rmsnorm(x, l ? moe : nullptr, w.in_ln, h, D, EPS, 1, cs);  // folds in the previous layer's MoE output
        if (is_attn(l)) {
            gemv(w.attn_qkv, h, q, D, AH * 2 * AHD + 2 * AKV * AHD, cs);  // -> q, k, v
            attn_decode(q, k, v, w.qn, w.kn, qo, w.kv, ag, AH, AKV, pos_d, ctx, ROT, THETA, EPS, 1, 0, cs, apart, ASPLIT);
            gemv(w.o, ag, tmp, AH * AHD, D, cs);
        } else {
            gemv(w.dn_in, h, big, D, DC + DVH * DNV + 2 * DVH, cs);  // -> qkv, z, a, b
            deltanet_core(big, z, a, b, DC + DVH * DNV + 2 * DVH, w.conv, w.alog, w.dtb, w.nw, w.ring, w.S, conv, o, DC, CONVK, DVH, DKH, EPS, 1, cs);
            gemv(w.out, o, tmp, DVH * DNV, D, cs);
        }
        rmsnorm(x, tmp, w.post_ln, h, D, EPS, 1, cs);
        gemv_f16(w.router, h, rlog, D, E + 1, cs);  // router logits + the shared expert's gate logit (rlog[E])
        router_topk(rlog, E, TOPK, NORM_TOPK, ridx, rw, cs);
        // hits from the device slot table (the host runs exactly the others: hmask), then the hand-off
        route_hits_k<<<1, 32, 0, cs>>>(ridx, rw, TOPK, l * E, table_d, slots_d, hw_d, nh_d, hmask_hd);
        if (full) export_signal_k<<<1, 256, 0, cs>>>(h, ridx, rw, h_hd, ids_hd, w_hd, D, TOPK, seq_d, rflag_hd + l);
        else {
            export_route_k<<<(D + 255) / 256, 256, 0, cs>>>(h, ridx, rw, h_hd, ids_hd, w_hd, D, TOPK);
            cudaStreamCaptureStatus cst;  // External: host-visible even from a graph (only valid while capturing)
            CK(cudaStreamIsCapturing(cs, &cst));
            if (cst == cudaStreamCaptureStatusActive) CK(cudaEventRecordWithFlags(ev_route, cs, cudaEventRecordExternal));
            else CK(cudaEventRecord(ev_route, cs));
        }
        // resident experts + shared expert, no host in the loop
        experts_forward(slots_d, hw_d, TOPK, h, act, moe, cs, nh_d);
        shared_expert_add(w.sh_gu, w.sh_d, rlog + E, h, moe, scr, D, SI, cs);
        if (full) wait_add_k<<<1, 256, 0, cs>>>(moe, y_hd, seq_d, dflag_hd + l, D, abort_hd, l, NL, spin_ns, waited_hd);
        // Router-ahead prediction for the own RAM cache's prefetch: after this layer's GPU work, while the GPU waits for
        // the CPU's misses (x is still this layer's pre-MoE residual). The host reads it after the next layer's routing
        // event; double-buffered so the next layer's prediction can't overwrite it first.
        if (ahead_k && l + ahead_k < NL) {
            rmsnorm(x, nullptr, L[l + ahead_k].post_ln, pa_h, D, EPS, 1, cs);
            gemv_f16(L[l + ahead_k].router, pa_h, pa_s, D, E, cs);
            router_topk(pa_s, E, TOPK, NORM_TOPK, pa_idx, pa_w, cs);
            copy_ids_k<<<1, TOPK, 0, cs>>>(pa_idx, pidx_hd + (l & 1) * TOPK);
        }
    }

    std::vector<cudaGraphExec_t> graphs;
    // Whole-step graph (all NL layers, one launch per token; step_full). Not on low-RAM machines (per-layer SSD
    // prefetch, own RAM cache, router-ahead need the host between layers; a page fault would stall a spinning GPU) or MOEX_STEP_GRAPH=0.
    cudaGraphExec_t step_graph = nullptr;
    int *seq_d = nullptr, *rflag_h, *rflag_hd, *dflag_h, *dflag_hd, *abort_h, *abort_hd;
    int seq = 0;
    int* skip_d = nullptr;          // &g_skip
    long long spin_ns = 200000000;  // MOEX_SPIN_MS (default 200): the GPU's longest wait for one layer's CPU result
    long long fallbacks = 0;        // tokens finished on the per-layer path after such a timeout
    long long *waited_h, *waited_hd;  // per layer, ns the GPU waited for the host's CPU result (GPU clock)
    double gpu_wait_s = 0;            // their sum over tokens
    // Captures enqueue()'s work into a graph. A CUDA error (a GPU / driver the graphs don't work on) returns nullptr
    // instead of exiting, and the caller keeps the path without that graph. Test: MOEX_TEST_GRAPH_FAIL=<part of the name>.
    template <class F> cudaGraphExec_t try_capture(const char* what, F enqueue) {
        cudaError_t err = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        if (!err) {  // never enqueue uncaptured: the work would run now
            g_soft_ck = &err;
            enqueue();
            CK(cudaGetLastError());
            g_soft_ck = nullptr;
            const cudaError_t e2 = cudaStreamEndCapture(cs, &gr);
            if (!err) err = e2;
            if (!err && getenv("MOEX_TEST_GRAPH_FAIL") && strstr(what, getenv("MOEX_TEST_GRAPH_FAIL"))) err = cudaErrorNotSupported;
            if (!err) err = cudaGraphInstantiate(&ex, gr, 0);
            if (gr) cudaGraphDestroy(gr);
        }
        if (!err) return ex;
        cudaGetLastError();
        if (ex) cudaGraphExecDestroy(ex);
        static const char* told = nullptr;  // once per graph kind (40 layer graphs)
        if (told != what && (told = what)) fprintf(stderr, "[graph] %s: CUDA %s while capturing it: using the path without it (slower)\n", what, cudaGetErrorString(err));
        return nullptr;
    }
    // Runtime watchdog of the step / round graph: spin timeouts in 3 rounds in a row (a host or driver that can't keep
    // up with the GPU's waits) turn that graph off for the rest of the run.
    static void graph_watch(bool timed_out, int& streak, bool& off, const char* what) {
        streak = timed_out ? streak + 1 : 0;
        if (streak >= 3 && !off) { off = true; fprintf(stderr, "[graph] %s: 3 spin timeouts in a row: using the per-layer path\n", what); }
    }
    bool sgraph_off = false, rgraph_off = false;
    int sgraph_streak = 0, rgraph_streak = 0;
    // the step / round graphs need every expert in RAM (low-RAM mode's own cache and SSD reads are per-layer host work)
    bool graphs_possible() const { return !low_ram && !rc_n && !ahead_k && !(getenv("MOEX_STEP_GRAPH") && atoi(getenv("MOEX_STEP_GRAPH")) == 0); }
    void capture_graphs() {
        if (graphs_possible()) {
            CK(cudaMalloc(&seq_d, 4)); CK(cudaMemset(seq_d, 0, 4));
            CK(cudaHostAlloc((void**)&rflag_h, NL * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&rflag_hd, rflag_h, 0));
            CK(cudaHostAlloc((void**)&dflag_h, NL * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&dflag_hd, dflag_h, 0));
            CK(cudaHostAlloc((void**)&waited_h, NL * 8, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&waited_hd, waited_h, 0));
            CK(cudaHostAlloc((void**)&abort_h, 8, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&abort_hd, abort_h, 0));
            memset(rflag_h, 0, NL * 4); memset(dflag_h, 0, NL * 4); abort_h[0] = abort_h[1] = 0;
            if (getenv("MOEX_SPIN_MS")) spin_ns = (long long)(atof(getenv("MOEX_SPIN_MS")) * 1e6);
            CK(cudaGetSymbolAddress((void**)&skip_d, g_skip));
            step_graph = try_capture("decode step graph", [&] { for (int l = 0; l < NL; l++) enqueue_layer(l, true); });
        }
        graphs.resize(NL);
        for (int l = 0; l < NL; l++) {
            graphs[l] = try_capture("layer graph", [&] { enqueue_layer(l); });
        }
    }

    // One token at position `pos`. If want_logits, logits[] is filled and the greedy id returned.
    // ---- prefill: the prompt in chunks of CH tokens; every weight is read once per chunk ----
#ifndef MOEX_CH
#define MOEX_CH 2048
#endif
    static constexpr int CH = MOEX_CH;  // prompt tokens per prefill chunk (-DMOEX_CH=N; 2048 measured best: ~24% faster prompts than 1024, 4096 slower)
    static constexpr int QCH = 512;    // Qwen4's chunk: its extra T-row HC/PLE/MTP scratch lives in the arena's prefill slots
    float *Xc, *hc, *tmpc, *moec, *qkvc, *bigc, *convc, *oc, *qoc, *agc, *lgc, *rwc, *actp, *ypair, *shgu, *sha, *shs, *shl;
    int* ridxc;
    float *rows_h, *rows_d, *rwc_h, *rwc_d, *ycpu_h, *ycpu_d;  // mapped host memory (zero-copy)
    int *ridxc_h, *ridxc_d;
    PairItem *items_h, *items_d;
    Pair *pairs_h, *pairs_d;
    std::vector<float> ypair_cpu;
    std::vector<std::vector<Pair>> per = std::vector<std::vector<Pair>>(E);
    long long streamed_n = 0;
    // Prefill streams non-resident experts to a VRAM staging area: worker threads copy them from the file map into
    // a pinned host ring, and each batch goes over PCIe as one DMA, double-buffered. (Page-locking the map itself
    // for direct DMA was measured: 12.2 GB/s, but on WDDM it comes out of the GPU's shared-memory budget, and
    // locking/unlocking layers evicted the pages from the working set: decode CPU misses went 3 -> 79 ms/token.)
    static constexpr int SB = 24;   // experts per staging batch
    static constexpr int NB = 8;    // staging batches in VRAM: the streamer runs up to NB batches (~1 layer) ahead
    int nring = NB;                 // batches in use: 2 on GPUs whose cache would be small
    static constexpr int STREAM_MIN = 3;  // experts with <= 2 rows are cheaper on the CPU than 1.77 MB over PCIe (sweep: PLAN.md S5)
    uint8_t* stage_p = nullptr;   // VRAM, NB * SB slots
    uint8_t* hstage = nullptr;    // pinned host, 2 * SB slots
    CpuPool cpool{4, false};      // staging copies, concurrent with the CPU experts on cpu.pool; sleeps when idle
    cudaEvent_t ev_hfree[2], ev_dma0[2];  // a pinned half's DMA: start / end (timed: H2D busy time)
    cudaStream_t cpp;
    cudaEvent_t ev_copied[NB], ev_free[NB];
    // Streamer thread (one per prefill): takes expert lists in the order chunk_layer consumes them and stages them
    // batch by batch into the VRAM ring (global batch b -> ring batch b % nring). In chunks of >= AHEAD_T rows, layer
    // l also runs layer l+1's router on its residual (normed with l+1's post norm) and queues the non-resident experts
    // predicted for >= STREAM_MIN rows right after l's routing, so they stream under l's experts and l+1's GEMMs.
    // Real routing decides: unpredicted experts with >= STREAM_MIN rows are queued on demand, the rest go to the CPU.
    static constexpr int AHEAD_T = 256;
    std::thread streamer;
    std::mutex st_mu;
    std::deque<std::pair<int, std::vector<int>>> st_q;  // (layer, experts), guarded by st_mu
    bool st_stop = false;
    std::atomic<long long> st_copied{0}, st_freed{0};  // batches whose H2D copy is enqueued / whose compute is enqueued
    long long main_b = 0;                              // main thread's next batch
    std::vector<int> pred_list;                        // main thread: the next layer's predicted list (queued)
    bool pred_set = false;
    int *predi_h, *predi_d;                            // mapped: predicted top-8 of the next layer, [CH][TOPK]
    double st_wait = 0, st_memcpy = 0, st_dma = 0;     // streamer: waiting for a free pinned half, host memcpy; H2D busy
    long long st_rows[6] = {};                         // streamed experts by the rows they got: 0, 1, 2, 3, 4, 5+
    void stream_push(int l, const std::vector<int>& v) { std::lock_guard<std::mutex> g(st_mu); st_q.push_back({l, v}); }
    void streamer_main() {
        for (long long b = 0;;) {
            std::pair<int, std::vector<int>> job;
            while (true) {
                { std::lock_guard<std::mutex> g(st_mu); if (!st_q.empty()) { job = std::move(st_q.front()); st_q.pop_front(); break; } if (st_stop) return; }
                std::this_thread::yield();
            }
            const int n = (int)job.second.size();
            for (int k0 = 0; k0 < n; k0 += SB, b++) {
                while (b >= nring && st_freed.load() <= b - nring) std::this_thread::yield();  // ring batch b % nring still in use
                const int hb = b & 1, nb = std::min(SB, n - k0);
                uint8_t* hbase = hstage + (size_t)hb * SB * EXPERT_BYTES;
                double q0 = now();
                CK(cudaEventSynchronize(ev_hfree[hb]));  // the DMA out of this pinned half is done
                if (b >= 2) { float ms; CK(cudaEventElapsedTime(&ms, ev_dma0[hb], ev_hfree[hb])); st_dma += ms / 1e3; }
                double q1 = now();
                std::function<void(int)> cp = [&](int i) {
                    int key = job.first * E + job.second[k0 + i];
                    copy_nt(hbase + (size_t)i * EXPERT_BYTES, eq[key], EXPERT_Q_BYTES);
                    copy_nt(hbase + (size_t)i * EXPERT_BYTES + EXPERT_Q_BYTES, es[key], EXPERT_BYTES - EXPERT_Q_BYTES);
                };
                cpool.parallel_for(nb, cp);
                st_wait += q1 - q0; st_memcpy += now() - q1;
                if (b >= nring) CK(cudaStreamWaitEvent(cpp, ev_free[b % nring]));  // its previous batch is computed
                CK(cudaEventRecord(ev_dma0[hb], cpp));
                CK(cudaMemcpyAsync(stage_p + (size_t)(b % nring) * SB * EXPERT_BYTES, hbase, (size_t)nb * EXPERT_BYTES, cudaMemcpyHostToDevice, cpp));
                CK(cudaEventRecord(ev_hfree[hb], cpp));
                CK(cudaEventRecord(ev_copied[b % nring], cpp));
                st_copied.store(b + 1);
            }
        }
    }
    template <class T> static void mapped_alloc(T** hp, T** dp, size_t n) {
        CK(cudaHostAlloc((void**)hp, n * sizeof(T), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**)dp, *hp, 0));
    }
    // Prefill's device scratch and staging slots live in the last nres slots of the expert arena: during decode
    // they are ordinary cache slots, a prefill evicts them first (measured: as separate allocations they cost
    // ~90 slots and decode 54 -> 52 tok/s). base == nullptr only measures.
    int nres = 0;
    static constexpr int VT = 9;  // rows of the MTP round's scratch: the token + up to 8 drafts
    size_t carve_prefill(uint8_t* base, int ch = CH, bool stage = true, bool q4ch = false) {
        const int LQ = AH * 2 * AHD + 2 * AKV * AHD, LB = DC + DVH * DNV + 2 * DVH;
        size_t off = 0;
        auto f = [&](float*& p, size_t n) { if (base) p = (float*)(base + off); off += (n * 4 + 255) & ~(size_t)255; };
        f(Xc, (size_t)ch * D); f(hc, (size_t)ch * D); f(tmpc, (size_t)ch * D); f(moec, (size_t)ch * D);
        f(qkvc, (size_t)ch * LQ); f(bigc, (size_t)ch * LB); f(convc, (size_t)ch * DC); f(oc, (size_t)ch * DVH * DNV);
        f(qoc, (size_t)ch * AH * AHD); f(agc, (size_t)ch * AH * AHD); f(lgc, (size_t)ch * E); f(rwc, (size_t)ch * TOPK);
        f(actp, (size_t)ch * TOPK * EI); f(ypair, (size_t)ch * TOPK * D);
        f(shgu, (size_t)ch * 2 * SI); f(sha, (size_t)ch * SI); f(shs, (size_t)ch * D); f(shl, ch);
        float* ri; f(ri, (size_t)ch * TOPK); if (base) ridxc = (int*)ri;
        if (stage) { if (base) stage_p = base + off; off += (size_t)nring * SB * EXPERT_BYTES; }
        if (q4ch) {  // Qwen4's T-row HC/PLE (and, with MTP, the MTP layer's input) for this chunk
            auto fq = [&](float*& p, size_t n) { if (base) p = (float*)(base + off); off += (n * 4 + 255) & ~(size_t)255; };
            fq(Hc, (size_t)ch * HCG * D); fq(HNc, (size_t)ch * HCG * D); fq(hupc, (size_t)ch * HCG * D);
            fq(hmixc, (size_t)ch * D); fq(hdi_c, (size_t)ch * (256 + HCG)); fq(hdnc, (size_t)ch * 256);
            fq(hinjc_a, (size_t)ch * HCG); fq(hinjc_f, (size_t)ch * HCG);
            fq(ple_emb_c, (size_t)ch * D); fq(ple_keyc, (size_t)ch * HCG * D); fq(ple_valc, (size_t)ch * D);
            fq(ple_gatec, (size_t)ch * HCG); fq(ple_gnc, (size_t)ch * HCG * D); fq(ple_convc, (size_t)ch * HCG * D);
            if (has_mtp) { fq(Hm, (size_t)ch * HCG * D); fq(mtp_cat4, (size_t)ch * HCG * 2 * D); }
        }
        return off;
    }
    void claim_prefill_slots() {
        while (true) {  // no admission copy may still be on its way into these slots
            { std::lock_guard<std::mutex> g(mu); if (todo.empty()) break; }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        CK(cudaStreamSynchronize(cp));
        poll_admissions();
        for (int s = nslots - nres; s < nslots; s++) {
            if (owner[s] >= 0 && ready[s] && rc_victim) rc_copy_back(owner[s], s, nullptr);
            if (owner[s] >= 0) { slot_of[owner[s]] = -1; if (ready[s]) table_set(owner[s], nullptr); owner[s] = -1; }
            ready[s] = 0; inflight[s] = 1;  // admit() skips them until released
        }
        if (rc_victim) { CK(cudaStreamSynchronize(cp)); rc_poll(); }
        flush_table();
    }
    void release_prefill_slots() {
        for (int s = nslots - nres; s < nslots; s++) { inflight[s] = 0; last[s] = 0; }
    }
    void alloc_prefill() {
        mapped_alloc(&rows_h, &rows_d, (size_t)CH * D); mapped_alloc(&rwc_h, &rwc_d, (size_t)CH * TOPK);
        mapped_alloc(&ycpu_h, &ycpu_d, (size_t)CH * D); mapped_alloc(&ridxc_h, &ridxc_d, (size_t)CH * TOPK);
        mapped_alloc(&items_h, &items_d, (size_t)E); mapped_alloc(&predi_h, &predi_d, (size_t)CH * TOPK); mapped_alloc(&pairs_h, &pairs_d, (size_t)CH * TOPK);
        ypair_cpu.resize((size_t)CH * TOPK * D);
        CK(cudaMallocHost(&hstage, (size_t)2 * SB * EXPERT_BYTES));
        CK(cudaStreamCreateWithFlags(&cpp, cudaStreamNonBlocking));
        for (int i = 0; i < NB; i++) {
            CK(cudaEventCreateWithFlags(&ev_copied[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_free[i], cudaEventDisableTiming));
        }
        for (int i = 0; i < 2; i++) {
            CK(cudaEventCreate(&ev_hfree[i])); CK(cudaEventCreate(&ev_dma0[i]));
            CK(cudaEventRecord(ev_hfree[i], cpp));
        }
    }
    // Runs prompt tokens ids[0..n) at positions pos0.. and returns the greedy next token (logits[] filled).
    // Same math as step() except dense projections (fp16 activations on tensor cores) and summation order.
    // follow >= 0 (local, prompt checkpoints): the prompt goes on with token `follow` (the caller reads it next), so no
    // token is picked (returns -1) and the MTP layer's last row gets the real next token; checkpoints are saved at chunk
    // ends every ckpt_every positions either way.
    int prefill(const int* ids, int n, int pos0, int follow = -1) {
        // Qwen4: the same chunked streaming prefill as Qwen3.6, with the T-row HC/PLE path and the MTP layer's prompt
        // KV rows over each chunk. Its scratch is carved in the arena's prefill slots (decode cache untouched).
        if (q4) {
            if (pos0 == 0) {
                ple_hist.clear();
                CK(cudaMemsetAsync(ple_state, 0, (size_t)HCG * D * 9 * sizeof(float), cs));
            }
            gate.reset();
            float *sHc = Hc, *sHNc = HNc, *shmix = hmixc, *shdi = hdi_c, *shdn = hdnc, *shup = hupc, *shia = hinjc_a,
                  *shif = hinjc_f, *spe = ple_emb_c, *spk = ple_keyc, *spv = ple_valc, *spg = ple_gatec, *spn = ple_gnc,
                  *spc = ple_convc, *sHm = Hm, *smc = mtp_cat4, *sHcur = Hcur;
            claim_prefill_slots();
            carve_prefill(arena + (size_t)(nslots - nres) * EXPERT_BYTES, QCH, true, true);
            Hcur = Hc;
            cpool.spin = true;
            st_copied = st_freed = 0; main_b = 0; st_stop = false; st_wait = st_memcpy = st_dma = 0;
            std::fill(st_rows, st_rows + 6, 0LL);
            streamer = std::thread([this] { streamer_main(); });
            const double pt0 = now();
            double pt[5] = {};
            int next = -1;
            for (int c0 = 0; c0 < n; c0 += QCH) {
                const int T = std::min(QCH, n - c0);
                tokens += T;
                for (int t = 0; t < T; t++) note(ids[c0 + t]);
                for (int t = 0; t < T; t++)
                    for (int i = 0; i < D; i++) rows_h[(size_t)t * D + i] = __half2float(embed[(size_t)ids[c0 + t] * D + i]);
                if (!getenv("MOEX_Q4_NOPLE"))
                    for (int t = 0; t < T; t++) ple_prepare(ids[c0 + t], t);  // layer 1 consumes these rows
                seed_hc(Hc, rows_d, T, HCG, D, cs);
                set_int_k<<<1, 1, 0, cs>>>(pos_d, pos0 + c0);
                qsa_hpos = pos0 + c0;
                for (int l = 0; l < NL; l++) chunk_layer(l, T, pt, false);
                qsa_hpos = -1;
                if (df_on) {
                    df2->context(df_taps, T, pos0 + c0);  // the drafter's K/V ring for this chunk's rows
                    if (getenv("DF2_DUMP") && c0 == 0) {
                        CK(cudaStreamSynchronize(cs));
                        std::vector<float> tv((size_t)2 * DF_L * D), hv(D);
                        CK(cudaMemcpy(tv.data(), df_taps, tv.size() * 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(hv.data(), df2->hctx, D * 4, cudaMemcpyDeviceToHost));
                        auto nrm = [](const float* p, int n) { double s = 0; for (int i = 0; i < n; i++) s += (double)p[i] * p[i]; return sqrt(s); };
                        for (int r = 0; r < 2; r++) {
                            fprintf(stderr, "[df2dump] row %d tap norms:", r);
                            for (int t = 0; t < DF_L; t++) fprintf(stderr, " %.2f", nrm(tv.data() + ((size_t)r * DF_L + t) * D, D));
                            fprintf(stderr, " | v0 %.3f %.3f %.3f | hctx norm %.2f  v0 %.3f %.3f\n", tv[r * DF_L * D], tv[r * DF_L * D + 1], tv[r * DF_L * D + 2], nrm(hv.data(), D), hv[0], hv[1]);
                        }
                    }
                }
                const bool last = c0 + T == n;
                if (last && follow < 0) {
                    hc_final(Hc + (size_t)(T - 1) * HCG * D, h);
                    gemv(lm_head, h, logits, D, V, cs);
                    next = pick_token();
                }
                if (has_mtp && !df_on) {  // the MTP layer's rows for this chunk: prompt KV, and the first draft from the last chunk
                    const int last_tok = !last ? ids[c0 + T] : (follow >= 0 ? follow : next);
                    draft = mtp_forward_q4(ids + c0 + 1, T, last_tok, pos0 + c0 + 1, pt, false);
                    if (last && follow < 0) choose_draft(draft, next);
                }
                const int pe = pos0 + c0 + T;
                if (ckpt_max > 0 && ckpt_every > 0 && c0 + T < n && pe / ckpt_every != (pos0 + c0) / ckpt_every) ckpt_save(pe);
            }
            { std::lock_guard<std::mutex> g(st_mu); st_stop = true; }
            streamer.join();
            release_prefill_slots();
            cpool.spin = false;
            Hc = sHc; HNc = sHNc; hmixc = shmix; hdi_c = shdi; hdnc = shdn; hupc = shup; hinjc_a = shia; hinjc_f = shif;
            ple_emb_c = spe; ple_keyc = spk; ple_valc = spv; ple_gatec = spg; ple_gnc = spn; ple_convc = spc;
            Hm = sHm; mtp_cat4 = smc; Hcur = sHcur;
            if (df_on) {  // the first block: the prompt is in the ring, the anchor is the first token to generate
                const int ft = follow >= 0 ? follow : next;
                std::vector<int> d;
                if (ft >= 0 && df2->round(nullptr, 0, 0, ft, pos0 + n, d)) {
                    drafts.clear(); dqs.clear();
                    for (int t : d) { drafts.push_back(t); dqs.push_back({{t, 1.0}}); }
                }
            }
            if (!quiet) fprintf(stderr, "[prefill] %d tok in %.2f s = %.1f tok/s (Qwen4 chunk %d)\n", n, now() - pt0, n / (now() - pt0), QCH);
            qsa_dump(pos0 + n);
            idx_seldump_write();
            return follow >= 0 ? follow : next;
        }
        const int LQ = AH * 2 * AHD + 2 * AKV * AHD, LB = DC + DVH * DNV + 2 * DVH;
        int next = -1;
        nvtxRangePushA("prefill");
        gate.reset();  // a new prompt: n-gram vs head is judged afresh
        claim_prefill_slots();
        cpool.spin = true;  // the copy pool is hot for the length of the prefill
        double pt0 = now(), pt[5] = {};
        unsigned long pf0 = page_faults();
        long long sn0 = streamed_n;
        std::fill(cl[0], cl[0] + 10, 0.0);
        st_copied = st_freed = 0; main_b = 0; st_stop = false; st_wait = st_memcpy = st_dma = 0;
        std::fill(st_rows, st_rows + 6, 0LL);
        streamer = std::thread([this] { streamer_main(); });
        for (int c0 = 0; c0 < n; c0 += CH) {
            const int T = std::min(CH, n - c0);
            tokens += T;
            for (int t = 0; t < T; t++) note(ids[c0 + t]);
            for (int t = 0; t < T; t++)
                for (int i = 0; i < D; i++) rows_h[(size_t)t * D + i] = __half2float(embed[(size_t)ids[c0 + t] * D + i]);
            copy_k<<<(T * D + 255) / 256, 256, 0, cs>>>(Xc, rows_d, T * D);
            set_int_k<<<1, 1, 0, cs>>>(pos_d, pos0 + c0);
            for (int l = 0; l < NL; l++) chunk_layer(l, T, pt, false);
            const bool pick = c0 + T == n && follow < 0;  // this chunk's last row picks the first generated token
            if (has_mtp) {  // fill the MTP layer's cache for these positions; the last chunk also makes the first draft
                rmsnorm(Xc, moec, norm, hc, D, EPS, T, cs);  // Xc = final hidden of every row, hc = normed
                calib("lm_head", -1, hc, T, D);
                if (pick) { gemv(lm_head, hc + (size_t)(T - 1) * D, logits, D, V, cs); next = pick_token(); }
                draft = mtp_forward(ids + c0 + 1, T, c0 + T < n ? ids[c0 + T] : pick ? next : follow, pos0 + c0 + 1, pt, false);
                if (pick) choose_draft(draft, next);
            } else if (calib_dir) {  // every row's normed final hidden state: lm_head's calibration input
                rmsnorm(Xc, moec, norm, hc, D, EPS, T, cs);
                calib("lm_head", -1, hc, T, D);
                if (pick) { gemv(lm_head, hc + (size_t)(T - 1) * D, logits, D, V, cs); next = pick_token(); }
            } else if (pick) {  // the last prompt token: its logits pick the first generated token
                rmsnorm(Xc + (size_t)(T - 1) * D, moec + (size_t)(T - 1) * D, norm, h, D, EPS, 1, cs);
                gemv(lm_head, h, logits, D, V, cs);
                next = pick_token();
            }
            // a periodic checkpoint at this chunk's end (not the prompt's: the caller saves before its last token)
            const int pe = pos0 + c0 + T;
            if (ckpt_max > 0 && ckpt_every > 0 && c0 + T < n && pe / ckpt_every != (pos0 + c0) / ckpt_every) ckpt_save(pe);
        }
        { std::lock_guard<std::mutex> g(st_mu); st_stop = true; }
        streamer.join();
        for (int i = 0; i < 2; i++) { float ms; CK(cudaEventSynchronize(ev_hfree[i])); if (st_copied.load() > i && cudaEventElapsedTime(&ms, ev_dma0[i], ev_hfree[i]) == cudaSuccess) st_dma += ms / 1e3; }
        pt[3] = st_wait; pt[4] = st_memcpy;
        release_prefill_slots();
        cpool.spin = false;
        if (!quiet) fprintf(stderr, "[prefill] %d tok in %.2f s = %.1f tok/s | host: gpu-wait %.2f  streaming-wait %.2f  cpu-experts %.2f s | streamed %lld experts"
                " | copier: wait-dma %.2f  memcpy %.2f s | page faults %lu\n",
                n, now() - pt0, n / (now() - pt0), pt[0], pt[1], pt[2], streamed_n - sn0, pt[3], pt[4], page_faults() - pf0);
        if (!quiet) print_cl(0, 1.0, "s", "prefill chunk-layers, host s");
        if (!quiet) fprintf(stderr, "    streamed %.1f GB, H2D busy %.2f s (%.1f GB/s) | streamed experts by rows used: 0: %lld  1: %lld  2: %lld  3: %lld  4: %lld  5+: %lld\n",
                            (streamed_n - sn0) * (double)EXPERT_BYTES / 1e9, st_dma, (streamed_n - sn0) * (double)EXPERT_BYTES / 1e9 / std::max(st_dma, 1e-9),
                            st_rows[0], st_rows[1], st_rows[2], st_rows[3], st_rows[4], st_rows[5]);
        nvtxRangePop();
        return next;
    }

    // DFlash2: after a tap layer's MoE lands in Hcur's 4 streams, keep the mean stream for the drafter's context.
    void df_tap(int l, int T) {
        if (!df_on || !df_taps) return;
        int idx = -1;
        for (int i = 0; i < DF_L; i++) if (DF_TAPS[i] == l) { idx = i; break; }
        if (idx < 0) return;
        df2_tap_rows_k<<<dim3((D + 255) / 256, T), 256, 0, cs>>>(Hcur, df_taps + (size_t)idx * D, DF_L * D, D, HCG);
        if (getenv("DF2_SYNC")) CK(cudaGetLastError());
    }
    // Qwen4's layer over T rows of Hcur (the 4 hyper-connection streams). The MoE tail (shared expert, hc_post) runs
    // in chunk_layer, like decode's enqueue_layer.
    void pre_layer_q4(int l, int T, bool verify, bool ev) {
        const int LQ = AH * 2 * AHD + 2 * AKV * AHD, LB = DC + DVH * DNV + 2 * DVH;
        LayerW& w = L[l];
        if (l == 1) ple_add_rows(w, T, verify);
        hc_pre_rows(w.hc_a_di, w.hc_a_up, w.hc_a_norm, Hcur, hmixc, hinjc_a, T);
        if (is_attn(l)) {
            // QSA: a chunk that ends within the budget attends densely (FlashAttention, as without QSA); past it, every row
            // attends to its selected cells
            const bool sparse = w.ik_w && (qsa_hpos < 0 || qsa_hpos + T > IDX_TOP * IDX_POOL);
            if (w.ik_w) { idx_rows(w, hmixc, T); if (sparse) { idx_select(w, hmixc, T); idx_seldump(l, T); } }
            gemm(w.attn_qkv, hmixc, qkvc, T, D, LQ, cs);
            if (sparse)
                attn_sel(qkvc, qkvc + AH * 2 * AHD, qkvc + AH * 2 * AHD + AKV * AHD, w.qn, w.kn, qoc, w.kv, agc,
                         AH, AKV, pos_d, ctx, ROT, THETA, EPS, T, LQ, cs, qsa_part, 1, idx_sel, idx_seln);
            else
                attn_decode(qkvc, qkvc + AH * 2 * AHD, qkvc + AH * 2 * AHD + AKV * AHD, w.qn, w.kn, qoc, w.kv, agc,
                            AH, AKV, pos_d, ctx, ROT, THETA, EPS, T, LQ, cs, verify ? apart : nullptr, verify ? ASPLIT : 1);
            gemm(w.o, agc, tmpc, T, AH * AHD, D, cs);
        } else {
            gemm(w.dn_in, hmixc, bigc, T, D, LB, cs);
            deltanet_core(bigc, bigc + DC, bigc + DC + DVH * DNV, bigc + DC + DVH * DNV + DVH, LB, w.conv, w.alog, w.dtb, w.nw,
                          w.ring, w.S, convc, oc, DC, CONVK, DVH, DKH, EPS, T, cs,
                          verify ? snap_S(l) : nullptr, verify ? ring_S(l) : nullptr, RSTRIDE, true);  // Qwen4's gate is sigmoid
            if (verify && T > 2) {
                CK(cudaMemcpyAsync(rp_c(l), convc + DC, (size_t)(T - 2) * DC * 4, cudaMemcpyDeviceToDevice, cs));
                CK(cudaMemcpy2DAsync(rp_a(l), 2 * DVH * 4, bigc + LB + DC + DVH * DNV, LB * 4, 2 * DVH * 4, T - 2, cudaMemcpyDeviceToDevice, cs));
            }
            gemm(w.out, oc, tmpc, T, DVH * DNV, D, cs);
        }
        hc_post(Hcur, tmpc, hinjc_a, HCG, D, T, cs);
        hc_pre_rows(w.hc_f_di, w.hc_f_up, w.hc_f_norm, Hcur, hc, hinjc_f, T);
        gemv_f16(w.router, hc, lgc, D, E, cs, T);  // shared expert's gate comes from sh_gate in shared_rows
        router_topk(lgc, E, TOPK, NORM_TOPK, ridxc, rwc, cs, T);
        if (ev) export_route_k<<<(T * D + 255) / 256, 256, 0, cs>>>(hc, ridxc, rwc, rows_d, ridxc_d, rwc_d, T * D, T * TOPK);
        if (verify) {  // signal the routing, then overlap the shared expert with the host's CPU pairs
            if (ev) CK(cudaEventRecordWithFlags(ev_route, cs, cudaEventRecordExternal));
            shared_rows(w, T);
        }
    }

    // One layer over the T rows in Xc (positions *pos_d..). verify: the MTP round (2 rows, private scratch): no
    // streaming, misses run on the CPU and are admitted to VRAM as in step(); otherwise prefill (streaming).
    // Layer l over T rows of Xc up to the routing (+ the shared expert in the MTP round). ev = false (the MTP round
    // graph): no routing export / event, route_export_k hands the routing to the host instead.
    void pre_layer(int l, int T, bool verify, bool ev = true) {
                if (q4) { pre_layer_q4(l, T, verify, ev); return; }
                const int LQ = AH * 2 * AHD + 2 * AKV * AHD, LB = DC + DVH * DNV + 2 * DVH;
                LayerW& w = L[l];
                rmsnorm(Xc, l % NL ? moec : nullptr, w.in_ln, hc, D, EPS, T, cs);  // layers 0 and NL (MTP) start fresh
                if (is_attn(l)) {
                    calib("attn_qkv", l, hc, T, D);
                    gemm(w.attn_qkv, hc, qkvc, T, D, LQ, cs);
                    attn_decode(qkvc, qkvc + AH * 2 * AHD, qkvc + AH * 2 * AHD + AKV * AHD, w.qn, w.kn, qoc, w.kv, agc,
                                AH, AKV, pos_d, ctx, ROT, THETA, EPS, T, LQ, cs, verify ? apart : nullptr, verify ? ASPLIT : 1);  // MTP round: split like decode
                    calib("attn_o", l, agc, T, AH * AHD);
                    gemm(w.o, agc, tmpc, T, AH * AHD, D, cs);
                } else {
                    calib("dn_in", l, hc, T, D);
                    gemm(w.dn_in, hc, bigc, T, D, LB, cs);
                    deltanet_core(bigc, bigc + DC, bigc + DC + DVH * DNV, bigc + DC + DVH * DNV + DVH, LB, w.conv, w.alog, w.dtb, w.nw,
                                  w.ring, w.S, convc, oc, DC, CONVK, DVH, DKH, EPS, T, cs,
                                  verify ? snap_S(l) : nullptr, verify ? ring_S(l) : nullptr, RSTRIDE);  // state after row 0, ring after each row
                    if (verify && T > 2) {  // rows 1 .. T-2: the inputs a rollback past row 0 replays
                        CK(cudaMemcpyAsync(rp_c(l), convc + DC, (size_t)(T - 2) * DC * 4, cudaMemcpyDeviceToDevice, cs));
                        CK(cudaMemcpy2DAsync(rp_a(l), 2 * DVH * 4, bigc + LB + DC + DVH * DNV, LB * 4, 2 * DVH * 4, T - 2, cudaMemcpyDeviceToDevice, cs));
                    }
                    calib("dn_out", l, oc, T, DVH * DNV);
                    gemm(w.out, oc, tmpc, T, DVH * DNV, D, cs);
                }
                rmsnorm(Xc, tmpc, w.post_ln, hc, D, EPS, T, cs);
                gemv_f16(w.router, hc, lgc, D, E, cs, T);  // fp32 routing, as decode
                router_topk(lgc, E, TOPK, NORM_TOPK, ridxc, rwc, cs, T);
                if (ev) export_route_k<<<(T * D + 255) / 256, 256, 0, cs>>>(hc, ridxc, rwc, rows_d, ridxc_d, rwc_d, T * D, T * TOPK);
                if (!verify && T >= AHEAD_T && l + 1 < NL) {  // predict layer l+1's routing (fp16 GEMM: only a prediction)
                    rmsnorm(Xc, nullptr, L[l + 1].post_ln, tmpc, D, EPS, T, cs);
                    Mat r; r.f16 = L[l + 1].router;
                    gemm(r, tmpc, lgc, T, D, E, cs);
                    router_topk(lgc, E, TOPK, NORM_TOPK, predi_d, rwc, cs, T);
                }
                if (verify) {  // the host only needs the routing: signal it, then the shared expert overlaps the CPU work
                    if (ev) CK(cudaEventRecordWithFlags(ev_route, cs, cudaEventRecordExternal));
                    shared_rows(w, T);
                }
    }
    void chunk_layer(int l, int T, double* pt, bool verify) {
                const int LQ = AH * 2 * AHD + 2 * AKV * AHD, LB = DC + DVH * DNV + 2 * DVH;
                LayerW& w = L[l];
                if (verify) { poll_admissions(); flush_table(); clock++; }
                double ct = now(), cv[9];  // chunk_layer host timeline (cl[] below)
                auto lap = [&](int i) { double n = now(); cv[i] = n - ct; ct = n; };
                // everything up to the routing (+ the shared expert, which doesn't depend on it). In the MTP round the
                // shapes and buffers are fixed, so it is captured once per (layer, rows) and replayed as one graph launch.
                auto pre = [&] { pre_layer(l, T, verify); };
                if (verify) {
                    cudaGraphExec_t& g = vgraph[T - 1][l];
                    if (!g) {
                        vcaptured = true;  // a new row count: this round's time is not representative (DraftGate)
                        cudaGraph_t gr;
                        CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
                        pre();
                        CK(cudaStreamEndCapture(cs, &gr));
                        CK(cudaGraphInstantiate(&g, gr, 0));
                        CK(cudaGraphDestroy(gr));
                    }
                    CK(cudaGraphLaunch(g, cs));
                } else pre();
                lap(0);
                if (verify && md_pending) {  // the previous layer's deferred CPU pairs, while the GPU runs this layer's mixer
                    const double m0 = now();
                    std::fill(md_y.begin(), md_y.begin() + (size_t)md_T * D, 0.f);
                    cpu.run_pairs_small(md_jobs, md_rows.data(), md_T, md_yp.data());
                    for (auto& jb : md_jobs)
                        for (size_t k = 0; k < jb.pids.size(); k++)
                            for (int d = 0; d < D; d++) md_y[(size_t)jb.toks[k] * D + d] += md_yp[(size_t)jb.pids[k] * D + d];
                    cpu_s += now() - m0; pt[2] += now() - m0;
                }
                double w0 = now();
                if (verify) CK(cudaEventSynchronize(ev_route)); else CK(cudaStreamSynchronize(cs));
                pt[0] += now() - w0;
                lap(1);
                const double hb0 = now();
                const bool vs_on = verify && T >= 2 && l < NL;  // every draft round (T - 1 drafts)
                // group the chunk's (token, expert) pairs by expert: resident -> GPU, non-resident with
                // >= STREAM_MIN tokens -> streamed to the GPU, the rest -> CPU
                for (auto& v : per) v.clear();
                for (int t = 0; t < T; t++)
                    for (int r = 0; r < TOPK; r++) {
                        int e = ridxc_h[t * TOPK + r];
                        per[e].push_back({t, t * TOPK + r, rwc_h[t * TOPK + r]});
                        touch(l * E + e);
                    }
                int nitems = 0, npairs = 0, job_of[E];
                std::fill(job_of, job_of + E, -1);
                std::vector<CpuExperts::Job> jobs;
                std::vector<int> streamed, ondemand;  // queued when l-1 predicted l / now, in the streamer's order
                if (!verify && pred_set) { streamed = std::move(pred_list); pred_set = false; }
                char listed[E] = {};
                for (int e : streamed) listed[e] = 1;
                auto add_item = [&](int e, const uint8_t* slot) {
                    items_h[nitems] = {slot, npairs, (int)per[e].size()};
                    for (auto& pr : per[e]) pairs_h[npairs++] = pr;
                    nitems++;
                };
                char fskip[VT * TOPK] = {};  // MTP round: pairs MOEX_FAST dropped
                for (int e = 0; e < E; e++) {
                    if (per[e].empty()) continue;
                    int key = l * E + e, sl = slot_of[key];
                    if (verify && sl >= 0) last[sl] = clock;  // protects this layer's experts (incl. in-flight) from eviction
                    if (vs_on) vs[0]++;
                    if (sl >= 0 && ready[sl]) { add_item(e, arena + (size_t)sl * EXPERT_BYTES); hits += per[e].size(); if (vs_on) vs[1]++; continue; }
                    if (vs_on) { const bool t0 = per[e][0].t == 0; vs[t0 && per[e].size() > 1 ? 4 : t0 ? 2 : 3]++; }  // pairs are in t order
                    misses += per[e].size();
                    if (verify && sl < 0) admits_todo.push_back(key);
                    if (listed[e]) continue;
                    if (!verify && (int)per[e].size() >= STREAM_MIN) { ondemand.push_back(e); continue; }
                    job_of[e] = (int)jobs.size();
                    jobs.push_back({eq[key], es[key], {}, {}, {}});
                    for (auto& pr : per[e]) {
                        if (verify && fast_w > 0 && pr.p % TOPK >= FAST_RANK && pr.w < fast_w) { fskip[pr.p] = 1; fast_skipped++; continue; }
                        jobs.back().toks.push_back(pr.t); jobs.back().pids.push_back(pr.p); jobs.back().ws.push_back(pr.w);
                    }
                    if (jobs.back().pids.empty()) { jobs.pop_back(); job_of[e] = -1; }
                }
                if (!ondemand.empty()) stream_push(l, ondemand);
                if (!verify && T >= AHEAD_T && l + 1 < NL) {  // after l's own list: the streamer's order is consumption order
                    int cnt[E] = {};
                    pred_list.clear();
                    for (int i = 0; i < T * TOPK; i++) cnt[predi_h[i]]++;
                    for (int e = 0; e < E; e++) { int sl = slot_of[(l + 1) * E + e]; if (cnt[e] >= STREAM_MIN && !(sl >= 0 && ready[sl])) pred_list.push_back(e); }
                    if (!pred_list.empty()) stream_push(l + 1, pred_list);
                    pred_set = true;
                }
                lap(2);
                {
                    std::vector<int> pk;
                    for (int e = 0; e < E; e++) if (job_of[e] >= 0) pk.push_back(l * E + e);
                    for (int e : streamed) pk.push_back(l * E + e);
                    for (int e : ondemand) pk.push_back(l * E + e);
                    prefetch_experts(pk.data(), (int)pk.size());
                }
                lap(3);
                // GPU: resident experts and the shared expert first (all async)
                CK(cudaMemsetAsync(ypair, 0, (size_t)T * TOPK * D * 4, cs));
                const int nres = nitems;
                // prefill: tensor cores over each expert's rows; the 2-row MTP round: GEMV (each weight read once)
                auto moe_pairs = [&](const PairItem* it, int n) {
                    if (verify || PF_GEMV) pairs_forward(it, n, pairs_d, hc, actp, ypair, cs);
                    else pairs_forward_tc(it, n, pairs_d, hc, actp, ypair, cs);
                };
                moe_pairs(items_d, nres);
                if (verify) {  // GPU-wait meter: the GPU's MoE work is done here; the CPU result is enqueued at ev_mb[l]
                    if (!ev_ma[l]) { CK(cudaEventCreate(&ev_ma[l])); CK(cudaEventCreate(&ev_mb[l])); }
                    else if (ev_set[l]) { float ms; if (cudaEventElapsedTime(&ms, ev_ma[l], ev_mb[l]) == cudaSuccess) mtp_gwait += ms / 1e3; }
                    CK(cudaEventRecord(ev_ma[l], cs)); ev_set[l] = 0;
                }
                if (!verify) shared_rows(w, T);  // the MTP round's pre_layer does this (inside its graph)
                // streamed experts: items point at their ring slot; batch k of this list is global batch b0 + k
                const long long b0 = main_b;
                std::vector<int> bi;  // item index at each batch's start, then the end
                for (auto* v : {&streamed, &ondemand}) {  // two lists: batches don't span lists
                    for (int k = 0; k < (int)v->size(); k++) {
                        const int e = (*v)[k];
                        if (k % SB == 0) bi.push_back(nitems);
                        if (!per[e].empty()) add_item(e, stage_p + ((size_t)((main_b + k / SB) % nring) * SB + k % SB) * EXPERT_BYTES);
                        st_rows[std::min((int)per[e].size(), 5)]++;
                    }
                    main_b += (v->size() + SB - 1) / SB;
                }
                const int nbat = (int)(main_b - b0);
                bi.push_back(nitems);
                int launched = 0;
                auto launch_streamed = [&](bool wait) {  // each batch's experts once its copy is enqueued
                    for (; launched < nbat; launched++) {
                        const long long b = b0 + launched;
                        if (!wait && st_copied.load() <= b) return;
                        while (st_copied.load() <= b) std::this_thread::yield();
                        CK(cudaStreamWaitEvent(cs, ev_copied[b % nring]));
                        if (bi[launched + 1] > bi[launched]) moe_pairs(items_d + bi[launched], bi[launched + 1] - bi[launched]);
                        CK(cudaEventRecord(ev_free[b % nring], cs));
                        st_freed.store(b + 1);
                    }
                };
                launch_streamed(false);
                streamed_n += streamed.size() + ondemand.size();
                lap(4);
                // CPU: non-resident experts, each read once for all of its tokens, overlapped with the above
                double c1 = now();
                if (vs_on) vt[0] += c1 - hb0;
                // MOEX_MTP_DEFER=k: pairs at router rank >= k run during the next layer's GPU work (not the last layer)
                char dpair[VT * TOPK] = {};
                std::vector<CpuExperts::Job> djobs;
                if (verify && (mtp_defer > 0 || mtp_defer_all) && l + 1 < NL) {
                    for (auto& jb : jobs) {
                        CpuExperts::Job u{jb.q, jb.sc, {}, {}, {}}, dj{jb.q, jb.sc, {}, {}, {}};
                        for (size_t k = 0; k < jb.pids.size(); k++) {
                            CpuExperts::Job& to = (mtp_defer_all || jb.pids[k] % TOPK >= mtp_defer) ? dj : u;
                            to.toks.push_back(jb.toks[k]); to.pids.push_back(jb.pids[k]); to.ws.push_back(jb.ws[k]);
                        }
                        for (int p : dj.pids) dpair[p] = 1;
                        if (!dj.pids.empty()) djobs.push_back(std::move(dj));
                        jb = std::move(u);
                    }
                    jobs.erase(std::remove_if(jobs.begin(), jobs.end(), [](const CpuExperts::Job& j) { return j.pids.empty(); }), jobs.end());
                }
                if (verify) cpu.run_pairs_small(jobs, rows_h, T, ypair_cpu.data());  // the MTP round: int8 kernel, as decode
                else cpu.run_pairs(jobs, rows_h, T, T * TOPK, ypair_cpu.data());
                lap(5);
                for (int t = 0; t < T; t++) {
                    float* y = ycpu_h + (size_t)t * D;
                    std::fill(y, y + D, 0.f);
                    for (int r = 0; r < TOPK; r++) {
                        int e = ridxc_h[t * TOPK + r];
                        if (job_of[e] < 0 || (verify && (dpair[t * TOPK + r] || fskip[t * TOPK + r]))) continue;  // verify rows only (T <= VT)
                        const float* yp = ypair_cpu.data() + (size_t)(t * TOPK + r) * D;
                        for (int d = 0; d < D; d++) y[d] += yp[d];
                    }
                    if (md_pending) for (int d = 0; d < D; d++) y[d] += md_y[(size_t)t * D + d];  // the previous layer's deferred part
                }
                md_pending = false;
                if (!djobs.empty()) {  // run at the start of the next layer (rows_h is overwritten by its routing export)
                    md_jobs = std::move(djobs);
                    memcpy(md_rows.data(), rows_h, (size_t)T * D * 4);
                    md_T = T; md_pending = true;
                }
                cpu_s += now() - c1;
                pt[2] += now() - c1;
                lap(6);
                double j0 = now();
                launch_streamed(true);
                pt[1] += now() - j0;  // time the main thread waited on the streaming
                lap(7);
                if (verify) { CK(cudaEventRecord(ev_mb[l], cs)); ev_set[l] = 1; }  // read in the next round (completed by then)
                pairs_reduce_k<<<dim3((D + 255) / 256, T), 256, 0, cs>>>(ypair, ycpu_d, moec, TOPK, D);
                gated_add_rows_k<<<dim3((D + 255) / 256, T), 256, 0, cs>>>(moec, shs, shl, D);
                if (q4) { hc_post(Hcur, moec, hinjc_f, HCG, D, T, cs); df_tap(l, T); }  // the block's output back into the 4 streams
                if (verify) { for (int key : admits_todo) admit(key); admits_todo.clear(); start_admissions(); }
                if (vs_on) vt[1] += now() - j0;
                lap(8);
                double* c = cl[verify ? 1 + !jobs.empty() : 0];
                for (int i = 0; i < 9; i++) c[i] += cv[i];
                c[9]++;
    }
    // chunk_layer host time [prefill | MTP round, layer without CPU miss | with]: enqueue up to routing, wait for the
    // routing, group pairs, prefetch, launch resident + shared + copier start, CPU experts, CPU sum, wait copier, tail; count
    double cl[3][10] = {};
    void print_cl(int which, double per, const char* unit, const char* tag) {
        static const char* nm[] = {"enqueue", "gpu-wait", "group", "prefetch", "launch", "cpu-experts", "cpu-sum", "copier-wait", "tail"};
        const double* c = cl[which];
        double tot = 0; for (int i = 0; i < 9; i++) tot += c[i];
        fprintf(stderr, "    %s (%.0f layer runs, %.2f %s):", tag, c[9], tot / per, unit);
        for (int i = 0; i < 9; i++) fprintf(stderr, " %s %.2f", nm[i], c[i] / per);
        fprintf(stderr, "\n");
    }
    // MTP round profile, main layers only: unique experts needed, hits, misses used by the real token only, the draft
    // only, both; host time building the work before the CPU starts, and after it (launches + admissions)
    double vs[5] = {}, vt[2] = {};
    // MOEX_MTP_DEFER=k (opt-in, approximate): the MTP round's CPU pairs at router rank >= k are computed during the next
    // layer's GPU work and enter the residual one layer late (as MOEX_DEFER in decode)
    int mtp_defer = getenv("MOEX_MTP_DEFER") ? atoi(getenv("MOEX_MTP_DEFER")) : 0;  // set_fast() switches it between prompts
    // MOEX_MTP_DEFER_ALL=1: every CPU pair runs one layer late (the strongest overlap; approximate)
    bool mtp_defer_all = getenv("MOEX_MTP_DEFER_ALL") && atoi(getenv("MOEX_MTP_DEFER_ALL")) != 0;
    // MOEX_FAST=w (default 0.05, 0 = off; approximate): a CPU miss at router rank >= FAST_RANK with routing weight < w is
    // skipped. 0.05 is the largest weight within the KL budget (+0.25e-3, top-1 unchanged; 0.1: +3.3e-3, -1.2 pt).
    static constexpr int FAST_RANK = 6;
    const double fast_w = getenv("MOEX_FAST") ? atof(getenv("MOEX_FAST")) : 0.05;
    long long fast_skipped = 0;
    std::vector<CpuExperts::Job> md_jobs;
    std::vector<float> md_rows = std::vector<float>((size_t)VT * D), md_y = std::vector<float>((size_t)VT * D),
                       md_yp = std::vector<float>((size_t)VT * TOPK * D);
    bool md_pending = false;
    int md_T = 0;
    std::vector<int> admits_todo;
    cudaGraphExec_t vgraph[VT][NL + 1] = {};  // MTP round: per (rows - 1, layer), see chunk_layer
    // MOEX_CALIB=dir (research): prefill appends each dense matrix's input rows (fp16) to dir/<group>.L<layer>.f16
    // (lm_head: dir/lm_head.f16), the calibration data of tools/quant_dense.py; MOEX_CALIB_EVERY=n keeps every n-th
    // prompt token (the same rows at every site; ~0.7 MB per kept row over all files). Chunks of <= 2 rows (the MTP
    // round, possibly inside a graph capture) are skipped. Run with --no-mtp: the MTP layer isn't dumped.
    const char* calib_dir = getenv("MOEX_CALIB");
    const int calib_every = getenv("MOEX_CALIB_EVERY") ? std::max(1, atoi(getenv("MOEX_CALIB_EVERY"))) : 1;
    void calib(const char* group, int l, const float* X, int T, int I) {
        if (!calib_dir || T <= 2 || l >= NL) return;
        std::vector<float> x((size_t)T * I);
        CK(cudaMemcpyAsync(x.data(), X, x.size() * 4, cudaMemcpyDeviceToHost, cs));
        CK(cudaStreamSynchronize(cs));
        std::vector<half> h;
        for (int t = 0; t < T; t++)  // row t is prompt token tokens - T + t (prefill counts the chunk first)
            if ((tokens - T + t) % calib_every == 0)
                for (int i = 0; i < I; i++) h.push_back(__float2half(x[(size_t)t * I + i]));
        const std::string p = std::string(calib_dir) + "/" + group + (l < 0 ? "" : ".L" + std::to_string(l)) + ".f16";
        FILE* f = fopen(p.c_str(), "ab");
        if (!f || fwrite(h.data(), 2, h.size(), f) != h.size()) { fprintf(stderr, "cannot write %s\n", p.c_str()); exit(1); }
        fclose(f);
    }
    void shared_rows(LayerW& w, int T) {  // shared expert over T rows of hc -> shs, gate logits -> shl
        const int l = int(&w - L.data());
        calib("sh_gu", l, hc, T, D);
        gemm(w.sh_gu, hc, shgu, T, D, 2 * SI, cs);
        silu_mul_rows_k<<<dim3((SI + 255) / 256, T), 256, 0, cs>>>(shgu, sha, SI);
        calib("sh_d", l, sha, T, SI);
        gemm(w.sh_d, sha, shs, T, SI, D, cs);
        gemv_f16(w.sh_gate, hc, shl, D, 1, cs, T);
    }

    // The MTP layer over T rows: row t gets the token at position pos+t (toks[t], the last row `last`) and the main
    // model's final hidden state at pos+t-1 (Xc). Returns the draft for the token after the last row (greedy).
    // conf (optional): the draft's probability under the head (softmax max), for MOEX_MTP2
    int mtp_forward(const int* toks, int T, int last, int pos, double* pt, bool verify, double* conf = nullptr) {
        for (int t = 0; t < T; t++) {
            const int tok = t < T - 1 ? toks[t] : last;
            for (int i = 0; i < D; i++) rows_h[(size_t)t * D + i] = __half2float(embed[(size_t)tok * D + i]);
        }
        copy_k<<<(T * D + 255) / 256, 256, 0, cs>>>(tmpc, rows_d, T * D);
        rmsnorm(tmpc, nullptr, mtp_ne, hc, D, EPS, T, cs);
        rmsnorm(Xc, nullptr, mtp_nh, tmpc, D, EPS, T, cs);
        CK(cudaMemcpy2DAsync(mtp_cat, 2 * D * 4, hc, D * 4, D * 4, T, cudaMemcpyDeviceToDevice, cs));        // [embedding | hidden]
        CK(cudaMemcpy2DAsync(mtp_cat + D, 2 * D * 4, tmpc, D * 4, D * 4, T, cudaMemcpyDeviceToDevice, cs));
        gemm(mtp_fc, mtp_cat, Xc, T, 2 * D, D, cs);
        set_int_k<<<1, 1, 0, cs>>>(pos_d, pos);
        chunk_layer(NL, T, pt, verify);
        rmsnorm(Xc + (size_t)(T - 1) * D, moec + (size_t)(T - 1) * D, mtp_norm, h, D, EPS, 1, cs);
        // the draft scores only draft_v vocab rows: the first ones, or the MOEX_DRAFT_RANK list's (the full lm_head
        // verifies, so the output does not change)
        gemv(draft_map.empty() ? lm_head : draft_head, h, dlog, D, draft_v, cs);  // own buffer: logits[] holds the real model's scores
        argmax(dlog, draft_v, amv, ams, ids_hd, cs);
        if (conf) sumexp_k<<<ARGMAX_BLOCKS, 256, 0, cs>>>(dlog, draft_v, amv + ARGMAX_BLOCKS, sexp_hd);
        CK(cudaStreamSynchronize(cs));
        if (conf) { double s = 0; for (int i = 0; i < ARGMAX_BLOCKS; i++) s += sexp_h[i]; *conf = 1.0 / s; }
        return draft_map.empty() ? ids_h[0] : draft_map[ids_h[0]];
    }
    // Qwen4's MTP layer: e_norm (embedding) repeated per stream, h_norm (the main model's 4-stream hidden) over 8192,
    // per-stream [e_norm | h_norm] -> mtp_fc, then the layer-40 block and the head mixer. hsrc defaults to the round's
    // main hidden (Hc rows 0..T-1); the chained second draft passes its own saved 4-stream row.
    int mtp_forward_q4(const int* toks, int T, int last, int pos, double* pt, bool verify, double* conf = nullptr,
                       float* hsrc = nullptr) {
        for (int t = 0; t < T; t++) {
            const int tok = t < T - 1 ? toks[t] : last;
            for (int i = 0; i < D; i++) rows_h[(size_t)t * D + i] = __half2float(embed[(size_t)tok * D + i]);
        }
        copy_k<<<(T * D + 255) / 256, 256, 0, cs>>>(tmpc, rows_d, T * D);
        rmsnorm(tmpc, nullptr, mtp_ne, Xc, D, EPS, T, cs);  // e_norm
        if (!hsrc) hsrc = Hc;
        rmsnorm(hsrc, nullptr, mtp_nh, HNc, HCG * D, EPS, T, cs);  // h_norm over the 4 streams
        for (int s = 0; s < HCG; s++) {
            CK(cudaMemcpy2DAsync(mtp_cat4 + (size_t)s * 2 * D, (size_t)HCG * 2 * D * 4, Xc, (size_t)D * 4,
                                 (size_t)D * 4, T, cudaMemcpyDeviceToDevice, cs));
            CK(cudaMemcpy2DAsync(mtp_cat4 + (size_t)s * 2 * D + D, (size_t)HCG * 2 * D * 4, HNc + (size_t)s * D,
                                 (size_t)HCG * D * 4, (size_t)D * 4, T, cudaMemcpyDeviceToDevice, cs));
        }
        gemm(mtp_fc, mtp_cat4, Hm, T * HCG, 2 * D, D, cs);
        set_int_k<<<1, 1, 0, cs>>>(pos_d, pos);
        float* prev = Hcur;
        Hcur = Hm;
        chunk_layer(NL, T, pt, verify);
        Hcur = prev;
        hc_mix_w(Hm + (size_t)(T - 1) * HCG * D, mtp_mix_norm, mtp_mix_down, mtp_mix_up, h);
        gemv(draft_map.empty() ? lm_head : draft_head, h, dlog, D, draft_v, cs);
        argmax(dlog, draft_v, amv, ams, ids_hd, cs);
        if (conf) sumexp_k<<<ARGMAX_BLOCKS, 256, 0, cs>>>(dlog, draft_v, amv + ARGMAX_BLOCKS, sexp_hd);
        CK(cudaStreamSynchronize(cs));
        if (conf) { double s = 0; for (int i = 0; i < ARGMAX_BLOCKS; i++) s += sexp_h[i]; *conf = 1.0 / s; }
        return draft_map.empty() ? ids_h[0] : draft_map[ids_h[0]];
    }
    // MOEX_MTP2=theta (default 0.5, 0 = off; greedy): a second draft per round by running the MTP layer once more on the
    // first draft (fed its own output state); proposed only when the head gives it probability >= theta, verified as a
    // 3-row round. Teacher-forced checks with 2 drafts (and forced rollbacks to rows 0 / 1) match 1-draft KL (PLAN.md).
    const double mtp2 = getenv("MOEX_MTP2") ? atof(getenv("MOEX_MTP2")) : 0.5;
    // MOEX_MTP_CHAIN=N: chain N drafts from the MTP head's own output state (all verified, so still exact).
    const int mtp_chain = std::clamp(getenv("MOEX_MTP_CHAIN") ? atoi(getenv("MOEX_MTP_CHAIN")) : (mtp2 > 0 ? 2 : 1), 1, VT - 1);
    // The MTP draft head scores draft_v vocabulary rows (default 32768; MOEX_DRAFT_VOCAB=N, V = the full lm_head): the
    // ids the model generates most (src/draft_rank.h, or MOEX_DRAFT_RANK=file from tools/draft_rank.py), then the rest
    // in id order, gathered from lm_head at load (54 MB). Exact: the full lm_head verifies. Measured: draft layer
    // 3.1 -> 1.06 ms/round, acceptance 91.0 -> 88.9%, MTP 63.4 -> 66.8 tok/s (PLAN.md).
    const int draft_v = getenv("MOEX_DRAFT_VOCAB") ? std::clamp(atoi(getenv("MOEX_DRAFT_VOCAB")), 1024, V) : 32768;
    Mat draft_head;
    std::vector<int> draft_map;  // draft row -> token id
    void build_draft_head() {
        const char* f = getenv("MOEX_DRAFT_RANK");
        if (draft_v >= V || f16 || lm_head.q4) return;
        std::vector<char> seen(V, 0);
        auto add = [&](int t) { if ((int)draft_map.size() < draft_v && t >= 0 && t < V && !seen[t]) { seen[t] = 1; draft_map.push_back(t); } };
        if (!f) for (int t : DRAFT_RANK) add(t);
        else if (FILE* fp = fopen(f, "r")) { for (int t; fscanf(fp, "%d", &t) == 1;) add(t); fclose(fp); }
        else { fprintf(stderr, "[mtp] cannot read %s: full draft vocabulary\n", f); return; }
        for (int t = 0; (int)draft_map.size() < draft_v; t++) if (!seen[t]) draft_map.push_back(t);
        int* ids_d; CK(cudaMalloc(&ids_d, draft_v * 4)); CK(cudaMemcpy(ids_d, draft_map.data(), draft_v * 4, cudaMemcpyHostToDevice));
        auto take = [&](const void* src, int row_bytes) {
            uint8_t* d; CK(cudaMalloc(&d, (size_t)draft_v * row_bytes));
            gather_rows_k<<<draft_v, 256>>>((const uint8_t*)src, d, ids_d, row_bytes); CK(cudaGetLastError());
            return d;
        };
        if (lm_head.q6) { draft_head.q6 = take(lm_head.q6, D / 2); draft_head.q6h = take(lm_head.q6h, D / 4); draft_head.s = (const float*)take(lm_head.s, D / 64 * 4); }
        else { draft_head.q = (const int8_t*)take(lm_head.q, D); draft_head.s = (const float*)take(lm_head.s, 4); }
        CK(cudaDeviceSynchronize()); CK(cudaFree(ids_d));
        if (!quiet) fprintf(stderr, "[mtp] draft head: %d ranked rows of lm_head (%s)\n", draft_v, f ? f : "built-in ranking");
    }
    float *sexp_h = nullptr, *sexp_hd = nullptr;
    long long m2_tried = 0, m2_used = 0;

    // Rollback state of the MTP round (written by the kernels as they go): per linear-attention layer, the DeltaNet
    // state after row 0 (snap, 2 MB: the only full copy), the conv ring after every row but the last (rsnap, 96 KB per
    // row), and for rows 1 .. K-1 the recurrence's inputs (rp_c: conv output, rp_a: a | b; ~32 KB per row). Keeping rows
    // 0 .. r: the state after row 0 is copied back, rows 1 .. r are replayed by the same kernel (same order: the same
    // state, bit for bit), the ring after row r copied back. Full per-row states would cost ~66 MB per draft token.
    static constexpr size_t NDN = NL - NL / 4, DNS = (size_t)DVH * DNK * DNV, RSTRIDE = NDN * DC * (CONVK - 1);
    int snap_rows = 1;
    size_t snap_bytes = 0;
    float *rsnap = nullptr, *rp_conv = nullptr, *rp_ab = nullptr, *rp_out = nullptr;
    static size_t dn_of(int l) { return (size_t)(l - (l + 1) / 4); }
    float* snap_S(int l) { return snap + dn_of(l) * DNS; }
    float* ring_S(int l, int r = 0) { return rsnap + r * RSTRIDE + dn_of(l) * DC * (CONVK - 1); }
    float* rp_c(int l) { return rp_conv + dn_of(l) * (snap_rows - 1) * DC; }
    float* rp_a(int l) { return rp_ab + dn_of(l) * (snap_rows - 1) * 2 * DVH; }
    void dn_rollback(int r) {
        for (int l = 0; l < NL; l++) if (!is_attn(l)) {
            CK(cudaMemcpyAsync(L[l].S, snap_S(l), DNS * 4, cudaMemcpyDeviceToDevice, cs));
            CK(cudaMemcpyAsync(L[l].ring, ring_S(l, r), (size_t)DC * (CONVK - 1) * 4, cudaMemcpyDeviceToDevice, cs));
            if (r > 0)  // z = the conv rows (any readable memory: the outputs are not kept)
                dn_recur_k<<<DVH, DNV, 0, cs>>>(rp_c(l), DC, rp_c(l), rp_a(l), rp_a(l) + DVH, 2 * DVH, L[l].alog, L[l].dtb, L[l].nw,
                                                L[l].S, rp_out, DVH, DKH, EPS, r);
        }
        CK(cudaGetLastError());
    }

    // The MTP round's 40 layers as one graph per row count T (like step_full for decode): the GPU decides its hits and
    // groups them by expert (route_export_k), hands each layer's routing + hit mask to the host through mapped memory,
    // and waits for the host's CPU pairs (wait_add_k, with the spin timeout); the host only polls, runs the CPU pairs
    // (MOEX_FAST / MOEX_MTP_DEFER as in chunk_layer) and admits misses mid-round (their copies wait for the graph).
    // A timeout finishes the round on the per-layer path. MOEX_ROUND_GRAPH=0: per-layer path.
    cudaGraphExec_t rgraph[VT + 1] = {};
    PairItem* r_items = nullptr; Pair* r_pairs = nullptr; int *r_nitems = nullptr, *r_use = nullptr;
    long long *rwait_h = nullptr, *rwait_hd = nullptr;
    long long round_fallbacks = 0;
    // Layer l's MoE output when its graph wait timed out (ycpu_h holds the CPU part). The skipped layers' graph nodes
    // that ignore g_skip (memsets, GEMMs) may have overwritten ypair and the shared expert's buffers, so both are
    // recomputed; their inputs survive (hc: rmsnorm skips; r_items: route_export_k skips).
    void round_tail(int l) {
        const int T = rows_T;
        set_int_k<<<1, 1, 0, cs>>>(skip_d, 0);
        CK(cudaMemsetAsync(ypair, 0, (size_t)T * TOPK * D * 4, cs));
        pairs_forward_dev(r_items, r_nitems, T * TOPK, r_pairs, hc, actp, ypair, cs);
        shared_rows(L[l], T);
        pairs_reduce_k<<<dim3((D + 255) / 256, T), 256, 0, cs>>>(ypair, ycpu_d, moec, TOPK, D);
        gated_add_rows_k<<<dim3((D + 255) / 256, T), 256, 0, cs>>>(moec, shs, shl, D);
        if (q4) hc_post(Hcur, moec, hinjc_f, HCG, D, T, cs);
    }
    int rows_T = 1;
    // test: MOEX_TEST_STALL=layer:ms:every (the host stalls before that layer's done flag)
    static const char* stall_env() { return getenv("MOEX_TEST_STALL"); }
    static int stall_layer() { static const int v = stall_env() ? atoi(stall_env()) : -1; return v; }
    static int stall_ms() { static const int v = stall_env() && strchr(stall_env(), ':') ? atoi(strchr(stall_env(), ':') + 1) : 0; return v; }
    static int stall_every() { static const int v = stall_env() && strrchr(stall_env(), ':') != strchr(stall_env(), ':') ? std::max(1, atoi(strrchr(stall_env(), ':') + 1)) : 1; return v; }
    bool round_layers(int T, double* pt) {  // false: the round graph didn't run (the caller runs the per-layer path)
        rows_T = T;
        if (!r_items) {
            CK(cudaMalloc(&r_items, VT * TOPK * sizeof(PairItem))); CK(cudaMalloc(&r_pairs, VT * TOPK * sizeof(Pair)));
            CK(cudaMalloc(&r_nitems, 4)); CK(cudaMalloc(&r_use, 4));
            CK(cudaHostAlloc((void**)&rwait_h, NL * 8, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&rwait_hd, rwait_h, 0));
        }
        cudaGraphExec_t& g = rgraph[T];
        if (!g) {
            vcaptured = true;
            g = try_capture("MTP round graph", [&] { for (int l = 0; l < NL; l++) {
                pre_layer(l, T, true, false);
                route_export_k<<<1, 256, 0, cs>>>(hc, ridxc, rwc, T, TOPK, D, l * E, table_d, r_items, r_pairs, r_nitems,
                                                  rows_d, ridxc_d, rwc_d, hmask_hd, seq_d, rflag_hd + l);
                CK(cudaMemsetAsync(ypair, 0, (size_t)T * TOPK * D * 4, cs));
                pairs_forward_dev(r_items, r_nitems, T * TOPK, r_pairs, hc, actp, ypair, cs);
                wait_add_k<<<1, 256, 0, cs>>>(nullptr, nullptr, seq_d, dflag_hd + l, 0, abort_hd, l, NL, spin_ns, rwait_hd, r_use);
                pairs_reduce_k<<<dim3((D + 255) / 256, T), 256, 0, cs>>>(ypair, ycpu_d, moec, TOPK, D, r_use);
                gated_add_rows_k<<<dim3((D + 255) / 256, T), 256, 0, cs>>>(moec, shs, shl, D);
                if (q4) { hc_post(Hcur, moec, hinjc_f, HCG, D, T, cs); df_tap(l, T); }
            } });
            if (!g) { rgraph_off = true; return false; }
        }
        poll_admissions();
        flush_table();
        set_int_k<<<1, 1, 0, cs>>>(seq_d, ++seq);
        set_int_k<<<1, 1, 0, cs>>>(skip_d, 0);
        if (cudaGraphLaunch(g, cs) != cudaSuccess) {  // nothing of it ran
            cudaGetLastError(); rgraph_off = true;
            fprintf(stderr, "[graph] MTP round graph: launch failed: using the per-layer path\n");
            return false;
        }
        std::vector<int> adm;
        for (int l = 0; l < NL; l++) {
            const double w0 = now();
            while (*(volatile int*)&rflag_h[l] != seq) {
                if (*(volatile int*)abort_h == seq) {  // the GPU gave up waiting on layer l - 1
                    round_fallbacks++;
                    graph_watch(true, rgraph_streak, rgraph_off, "MTP round graph");
                    round_tail(l - 1);
                    for (int key : adm) if (slot_of[key] < 0) admit(key);
                    start_admissions();
                    for (int l2 = l; l2 < NL; l2++) chunk_layer(l2, T, pt, true);
                    return true;
                }
                if (now() - w0 > 10.0) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "mtp: layer %d's routing never arrived\n", l); exit(1); }
                _mm_pause();
            }
            const double w1 = now();
            pt[0] += w1 - w0;
            clock++;
            unsigned m[4];
            for (int q = 0; q < 4; q++) m[q] = ((volatile unsigned*)hmask_h)[q];
            for (auto& v : per) v.clear();
            char cpu_pair[VT * TOPK] = {};
            for (int p = 0; p < T * TOPK; p++) {
                const int e = ridxc_h[p], key = l * E + e, sl = slot_of[key];
                touch(key);
                if (sl >= 0) last[sl] = clock;
                if (m[p >> 5] >> (p & 31) & 1) { hits++; continue; }
                misses++;
                if (fast_w > 0 && p % TOPK >= FAST_RANK && rwc_h[p] < fast_w) { fast_skipped++; continue; }
                if (per[e].empty() && sl < 0) adm.push_back(key);
                per[e].push_back({p / TOPK, p, rwc_h[p]});
            }
            if (T >= 2) {  // the [mtp] experts-needed line, as chunk_layer's vs_on
                unsigned char rows_of[E] = {}, hit_e[E] = {};  // bit t: row t needs e
                for (int p = 0; p < T * TOPK; p++) { rows_of[ridxc_h[p]] |= 1 << p / TOPK; hit_e[ridxc_h[p]] |= m[p >> 5] >> (p & 31) & 1; }
                for (int e = 0; e < E; e++) {
                    if (!rows_of[e]) continue;
                    vs[0]++;
                    vs[hit_e[e] ? 1 : rows_of[e] == 1 ? 2 : rows_of[e] & 1 ? 4 : 3]++;
                }
            }
            std::vector<CpuExperts::Job> jobs, djobs;
            const bool can_defer = mtp_defer > 0 && l + 1 < NL;
            for (int e = 0; e < E; e++) {
                if (per[e].empty()) continue;
                CpuExperts::Job u{eq[l * E + e], es[l * E + e], {}, {}, {}}, dj = u;
                for (auto& pr : per[e]) {
                    CpuExperts::Job& to = can_defer && (mtp_defer_all || pr.p % TOPK >= mtp_defer) ? dj : u;
                    to.toks.push_back(pr.t); to.pids.push_back(pr.p); to.ws.push_back(pr.w);
                    if (&to == &u) cpu_pair[pr.p] = 1;
                }
                if (!u.pids.empty()) jobs.push_back(std::move(u));
                if (!dj.pids.empty()) djobs.push_back(std::move(dj));
            }
            const double c0 = now();
            if (T >= 2) vt[0] += c0 - w1;
            if (!jobs.empty()) cpu.run_pairs_small(jobs, rows_h, T, ypair_cpu.data());
            for (int t = 0; t < T; t++) {  // rank order per row, as chunk_layer
                float* y = ycpu_h + (size_t)t * D;
                std::fill(y, y + D, 0.f);
                for (int r = 0; r < TOPK; r++) {
                    if (!cpu_pair[t * TOPK + r]) continue;
                    const float* yp = ypair_cpu.data() + (size_t)(t * TOPK + r) * D;
                    for (int d = 0; d < D; d++) y[d] += yp[d];
                }
                if (md_pending) for (int d = 0; d < D; d++) y[d] += md_y[(size_t)t * D + d];
            }
            const bool has = !jobs.empty() || md_pending;
            md_pending = false;
            if (!djobs.empty()) { md_jobs = std::move(djobs); memcpy(md_rows.data(), rows_h, (size_t)T * D * 4); md_T = T; md_pending = true; }
            cpu_s += now() - c0; pt[2] += now() - c0;
            const double a0 = now();
            if (l == stall_layer() && mtp_rounds % stall_every() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(stall_ms()));
            std::atomic_thread_fence(std::memory_order_seq_cst);  // ycpu_h before the flag
            *(volatile int*)&dflag_h[l] = 2 * seq + has;
            if (!deterministic && !adm.empty()) {  // copies wait for this graph (see step_full)
                poll_admissions();
                for (int key : adm) if (slot_of[key] < 0) admit(key);
                adm.clear();
                start_admissions();
            }
            if (md_pending) {  // the deferred pairs, while the GPU runs layer l + 1
                const double m0 = now();
                std::fill(md_y.begin(), md_y.begin() + (size_t)T * D, 0.f);
                cpu.run_pairs_small(md_jobs, md_rows.data(), T, md_yp.data());
                for (auto& jb : md_jobs)
                    for (size_t k = 0; k < jb.pids.size(); k++)
                        for (int d = 0; d < D; d++) md_y[(size_t)jb.toks[k] * D + d] += md_yp[(size_t)jb.pids[k] * D + d];
                cpu_s += now() - m0; pt[2] += now() - m0;
            }
            if (T >= 2) vt[1] += now() - a0;
        }
        for (const double w0 = now(); ((volatile int*)abort_h)[1] != seq && ((volatile int*)abort_h)[0] != seq; _mm_pause())
            if (now() - w0 > 10.0) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "mtp: the round graph never finished\n"); exit(1); }
        const bool timed_out = ((volatile int*)abort_h)[0] == seq;
        graph_watch(timed_out, rgraph_streak, rgraph_off, "MTP round graph");
        if (timed_out) { round_fallbacks++; round_tail(NL - 1); }
        else for (int l = 0; l < NL; l++) mtp_gwait += ((volatile long long*)rwait_h)[l] * 1e-9;
        for (int key : adm) if (slot_of[key] < 0) admit(key);
        start_admissions();
        return true;
    }

    // One MTP decode round: feeds y at position p and the K drafts at p+1.. together (K = 1: the head's draft). Returns
    // the new tokens: the accepted drafts (fed), then one more (not yet fed): the residual draw at the first rejection
    // or the token after the last draft.
    long long mtp_rounds = 0, mtp_acc = 0, mtp_drafted = 0;  // rounds, drafts accepted, drafts verified
    double vpt[2] = {};  // in the 40 layers: waiting for the GPU's routing, CPU experts
    double mt[6] = {};  // MTP round time: snapshot, 40 layers, lm_head, mtp layer, rollback (+ replay), pick
    long long picks = 0;  // token_dist calls in rounds
    bool vcaptured = false;  // this round captured a layer graph
    long long rb_n[2] = {};  // rollbacks: to row 0 (copy only), past row 0 (copy + replay)
    cudaEvent_t ev_ma[NL + 1] = {}, ev_mb[NL + 1] = {};  // MTP round per layer: GPU MoE done / CPU result enqueued
    char ev_set[NL + 1] = {};
    double mtp_gwait = 0;  // s the GPU idled between the two (rounds before the last)
    double rb_t[2] = {};
    std::vector<int> mtp_round(int y, int p) {
        if (drafts.empty()) {
            if (df_on) {  // no round filled them (a resumed position): draft from the ring as it is
                std::vector<int> d;
                if (df2->round(nullptr, 0, 0, y, p, d)) for (int t : d) { drafts.push_back(t); dqs.push_back({{t, 1.0}}); }
            }
            if (drafts.empty()) set_drafts({draft});
        }
        // snap holds kmax rows; the KV cache ends at ctx
        const int K = std::max(0, std::min({(int)drafts.size(), ngram.nmin ? dlen.kmax : (df_on ? df_n : mtp_chain), ctx - 1 - p})), T = K + 1;
        drafts.resize(K); dqs.resize(K);
        double pt[5] = {}, t0 = now();
        const double tr = t0;
        std::vector<std::vector<int>> hist_after;  // Qwen4 PLE history after each row, for the rollback
        vcaptured = false;
        mtp_rounds++;
        nvtxRangePushA("mtp round");
        carve_prefill(vbuf, VT, false);
        for (int t = 0; t < T; t++) {
            const int tok = t ? drafts[t - 1] : y;
            for (int i = 0; i < D; i++) rows_h[(size_t)t * D + i] = __half2float(embed[(size_t)tok * D + i]);
        }
        if (q4) {
            if (!getenv("MOEX_Q4_NOPLE")) {
                for (int t = 0; t < T; t++) {
                    ple_prepare(t ? drafts[t - 1] : y, t);  // the layer-1 PLE add consumes these rows
                    hist_after.push_back(ple_hist);
                }
            }
            Hcur = Hc;
            seed_hc(Hc, rows_d, T, HCG, D, cs);
        } else copy_k<<<(T * D + 255) / 256, 256, 0, cs>>>(Xc, rows_d, T * D);
        set_int_k<<<1, 1, 0, cs>>>(pos_d, p);
        if (!(step_graph && !prof && !trace && !rgraph_off && !(getenv("MOEX_ROUND_GRAPH") && atoi(getenv("MOEX_ROUND_GRAPH")) == 0) && round_layers(T, pt)))
            for (int l = 0; l < NL; l++) chunk_layer(l, T, pt, true);
        CK(cudaStreamSynchronize(cs)); mt[1] += now() - t0; t0 = now();
        vpt[0] += pt[0]; vpt[1] += pt[2];
        if (q4) {  // per-row final mixer, then the real lm_head for verification
            for (int t = 0; t < T; t++) hc_final(Hc + (size_t)t * HCG * D, hmixc + (size_t)t * D);
            gemm(lm_head, hmixc, lg2, T, D, V, cs);
        } else {
            rmsnorm(Xc, moec, norm, hc, D, EPS, T, cs);  // Xc = final hidden at p .. p+K
            gemm(lm_head, hc, lg2, T, D, V, cs);
        }
        CK(cudaStreamSynchronize(cs)); mt[2] += now() - t0; t0 = now();
        // greedy: p and q one-hot, a draft is kept iff it is its row's argmax
        auto row_dist = [&](int r) { picks++; float* sv = logits; logits = lg2 + (size_t)r * V; auto d = token_dist(); logits = sv; return d; };
        const std::vector<int> out = spec_verify(drafts, dqs, row_dist, rng);
        mt[5] += now() - t0; t0 = now();
        const int a = (int)out.size() - 1;  // drafts accepted
        if (df_on) df_hist[std::min(a, DF_DRAFTS)]++;
        if (df_on && getenv("MOEX_DFLASH_DEBUG") && mtp_rounds <= 10) {  // drafts vs the target's own argmax per row
            std::vector<float> lgd((size_t)T * V);
            CK(cudaMemcpy(lgd.data(), lg2, (size_t)T * V * 4, cudaMemcpyDeviceToHost));
            fprintf(stderr, "  [df] p=%d a=%d/T%d drafts:", p, a, T);
            for (int t = 0; t < K; t++) fprintf(stderr, " %d", drafts[t]);
            fprintf(stderr, " | target row argmax:");
            for (int r = 0; r < T; r++) {
                const float* row = lgd.data() + (size_t)r * V;
                int bi = 0;
                for (int i = 1; i < V; i++) if (row[i] > row[bi]) bi = i;
                fprintf(stderr, " %d", bi);
            }
            fprintf(stderr, " ");
            fprintf(stderr, "%c", 10);
        }
        mtp_acc += a; mtp_drafted += K;
        if (ng_draft) { ng_rounds++; ng_acc += a; ng_drafted += K; dlen.update(K, a); }
        tokens += a + 1; note(y);
        for (int t = 0; t < a; t++) note(drafts[t]);
        if (a < K) {  // keep rows 0..a (KV rows after p+a hold rejected drafts; they are overwritten when fed)
            dn_rollback(a);
            if (q4 && !getenv("MOEX_Q4_NOPLE")) {  // PLE's conv state and history follow the same accepted prefix
                CK(cudaMemcpyAsync(ple_state, ple_state_c + (size_t)a * HCG * D * 9, sizeof(float) * HCG * D * 9,
                                   cudaMemcpyDeviceToDevice, cs));
                ple_hist = hist_after[a];
            }
            CK(cudaStreamSynchronize(cs));
            rb_n[a > 0]++; rb_t[a > 0] += now() - t0;
            mt[4] += now() - t0; t0 = now();
        }
        if (!vcaptured) (ng_draft ? gate.ng : gate.head).add(a + 1, deterministic ? 1.0 + 0.1 * (T - 2) : now() - tr);
        const std::vector<int> kept(drafts.begin(), drafts.begin() + a);
        if (df_on) {  // the committed rows' taps (positions p..p+a) enter the ring; the block anchors at p+a+1
            std::vector<int> d;
            drafts.clear(); dqs.clear();
            if (df2->round(df_taps, a + 1, p, out.back(), p + a + 1, d))
                for (int t : d) { drafts.push_back(t); dqs.push_back({{t, 1.0}}); }
        } else {
            choose_draft(q4 ? mtp_forward_q4(kept.data(), a + 1, out.back(), p + 1, pt, true)
                            : mtp_forward(kept.data(), a + 1, out.back(), p + 1, pt, true), out.back());
            if (mtp2 > 0 && !ng_draft && samp.temp <= 0.f && mtp_chain > 1) {  // chain the head's own output state
                if (q4)  // the chained input is the MTP block's 4-stream output for row a (before its head mixer)
                    CK(cudaMemcpyAsync(mtp_hsrc, Hm + (size_t)a * HCG * D, (size_t)HCG * D * 4, cudaMemcpyDeviceToDevice, cs));
                else
                    CK(cudaMemcpyAsync(Xc, Xc + (size_t)a * D, D * 4, cudaMemcpyDeviceToDevice, cs));
                int cur = draft;
                for (int i = 1; i < mtp_chain && p + a + 1 + i < ctx; i++) {
                    double c = 0;
                    int nxt;
                    if (q4) {
                        nxt = mtp_forward_q4(nullptr, 1, cur, p + a + 1 + i, pt, true, &c, mtp_hsrc);
                        CK(cudaMemcpyAsync(mtp_hsrc, Hm, (size_t)HCG * D * 4, cudaMemcpyDeviceToDevice, cs));
                    } else nxt = mtp_forward(nullptr, 1, cur, p + a + 1 + i, pt, true, &c);
                    m2_tried++;
                    if (c < mtp2) break;
                    drafts.push_back(nxt); dqs.push_back({{nxt, 1.0}});
                    m2_used++;
                    cur = nxt;
                }
            }
        }
        mt[3] += now() - t0;
        if (!q4) carve_prefill(arena + (size_t)(nslots - nres) * EXPERT_BYTES);
        nvtxRangePop();
        return out;
    }

    // ---- token choice: greedy (GPU argmax) or sampled (temperature / top-k / top-p), repetition penalty ----
    struct Sampling { float temp = 0.f, top_p = 1.f, rep = 1.f; int top_k = 0; uint64_t seed = 0; };
    Sampling samp;
    std::mt19937_64 rng;
    std::deque<int> recent;  // last TokList::N tokens of the context, for the repetition penalty
    static constexpr int CAND_CAP = 8192;
    Cand *cand_d = nullptr, *cand_h = nullptr;
    int *cnt_d = nullptr, *cnt_h = nullptr;
    void note(int tok) {
        recent.push_back(tok); if ((int)recent.size() > TokList::N) recent.pop_front();
        if (ngram.nmin) ngram.push(tok);
    }
    // logits[] is being computed on cs; returns the next token.
    int pick_token() {
        std::vector<TokP> p = token_dist();
        // audit (MOEX_GAPLOG=file, greedy): per picked token "top-1 id, top-2 id, logit gap" (near-tie checks)
        static FILE* gl = getenv("MOEX_GAPLOG") ? fopen(getenv("MOEX_GAPLOG"), "w") : nullptr;
        if (gl && samp.temp <= 0.f) {
            std::vector<float> lg(V);
            CK(cudaMemcpy(lg.data(), logits, V * 4, cudaMemcpyDeviceToHost));
            int a = 0, b = -1;
            for (int i = 1; i < V; i++) if (lg[i] > lg[a]) { b = a; a = i; } else if (b < 0 || lg[i] > lg[b]) b = i;
            fprintf(gl, "%d %d %.6f\n", a, b, lg[a] - lg[b]); fflush(gl);
        }
        return samp.temp <= 0.f ? p[0].id : sample_from(p, rng);
    }
    // The distribution the next token is drawn from: greedy {argmax: 1}; sampled: the candidates top-k / top-p keep,
    // renormalized.
    std::vector<TokP> token_dist() {
        if (samp.rep != 1.f && !recent.empty()) {
            TokList tl;
            for (int t : recent) if (std::find(tl.id, tl.id + tl.n, t) == tl.id + tl.n) tl.id[tl.n++] = t;
            repeat_penalty_k<<<1, TokList::N, 0, cs>>>(logits, tl, samp.rep);
        }
        argmax(logits, V, amv, ams, ids_hd, cs);  // the greedy id lands in mapped host memory; the max in amv[BLOCKS]
        if (samp.temp <= 0.f) { CK(cudaStreamSynchronize(cs)); return {{ids_h[0], 1.0}}; }
        if (!cand_d) {
            CK(cudaMalloc(&cand_d, CAND_CAP * sizeof(Cand))); CK(cudaMallocHost(&cand_h, CAND_CAP * sizeof(Cand)));
            CK(cudaMalloc(&cnt_d, 4)); CK(cudaMallocHost(&cnt_h, 4));
            rng.seed(samp.seed ? samp.seed : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
        }
        // tokens more than 20 * temp below the top have probability < e^-20 of it: dropping them changes nothing
        CK(cudaMemsetAsync(cnt_d, 0, 4, cs));
        candidates_k<<<ARGMAX_BLOCKS, 256, 0, cs>>>(logits, V, amv + ARGMAX_BLOCKS, 20.f * samp.temp, cand_d, cnt_d, CAND_CAP);
        CK(cudaMemcpyAsync(cnt_h, cnt_d, 4, cudaMemcpyDeviceToHost, cs));
        CK(cudaMemcpyAsync(cand_h, cand_d, CAND_CAP * sizeof(Cand), cudaMemcpyDeviceToHost, cs));
        CK(cudaStreamSynchronize(cs));
        std::vector<Cand> c(cand_h, cand_h + std::min(*cnt_h, CAND_CAP));
        if (*cnt_h > CAND_CAP) {  // a very flat distribution: take the whole vocabulary (rare)
            std::vector<float> lg(V); CK(cudaMemcpy(lg.data(), logits, V * 4, cudaMemcpyDeviceToHost));
            c.clear(); for (int i = 0; i < V; i++) c.push_back({i, lg[i]});
        }
        std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) { return a.v > b.v || (a.v == b.v && a.id < b.id); });
        if (samp.top_k > 0 && (int)c.size() > samp.top_k) c.resize(samp.top_k);
        std::vector<double> p(c.size());
        double z = 0; for (size_t i = 0; i < c.size(); i++) z += p[i] = exp((c[i].v - c[0].v) / samp.temp);
        size_t keep = c.size(); double cum = 0;
        for (size_t i = 0; i < c.size(); i++) { cum += p[i] / z; if (cum >= samp.top_p) { keep = i + 1; break; } }
        std::vector<TokP> d(keep);
        for (size_t i = 0; i < keep; i++) d[i] = {c[i].id, p[i] / z / (cum >= samp.top_p ? cum : 1.0)};
        return d;
    }

    // Router-ahead prediction study: layer l+k's router on layer l's residual stream (normed with l+k's post norm),
    // the cheap predictor a layer-ahead SSD prefetch would use. x is still layer l's pre-MoE residual here.
    void write_ahead(int l) {
        constexpr int KA = 5, TOP = 16;
        if (!ahead_d) { CK(cudaMalloc(&ahead_d, (D + KA * E) * 4)); CK(cudaMallocHost(&ahead_h, KA * E * 4)); }
        for (int k = 0; k < KA && l + k < NL; k++) {
            rmsnorm(x, nullptr, L[l + k].post_ln, ahead_d, D, EPS, 1, cs);
            gemv_f16(L[l + k].router, ahead_d, ahead_d + D + k * E, D, E, cs);
        }
        CK(cudaMemcpyAsync(ahead_h, ahead_d + D, KA * E * 4, cudaMemcpyDeviceToHost, cs));
        CK(cudaStreamSynchronize(cs));
        int16_t rec[KA][TOP];
        for (int k = 0; k < KA; k++) {
            int idx[E]; for (int e = 0; e < E; e++) idx[e] = e;
            const float* sc = ahead_h + k * E;
            std::partial_sort(idx, idx + TOP, idx + E, [&](int a, int b) { return sc[a] > sc[b]; });
            for (int j = 0; j < TOP; j++) rec[k][j] = l + k < NL ? (int16_t)idx[j] : -1;
        }
        fwrite(rec, sizeof rec, 1, trace_ahead);
    }

    // step() as one graph launch: the host only polls each layer's routing flag, runs the CPU misses and raises the
    // layer's done flag. Residency is frozen for the token (slot table flushed before the launch, admissions decided
    // after the last layer), so the GPU's hits and the host's misses always partition the top-8.
    std::vector<int> adm_keys;
    // MOEX_DEFER=k (opt-in, approximate, 1..7): CPU misses at router rank >= k of layer l are computed while the GPU
    // runs layer l + 1 and enter the residual one layer late (with layer l + 1's MoE output). Never the last layer.
    int defer_rank = getenv("MOEX_DEFER") ? atoi(getenv("MOEX_DEFER")) : 0;
    void set_fast(bool on) { defer_rank = mtp_defer = on ? 6 : 0; }  // = --fast; between prompts (nothing deferred is pending then)
    std::vector<float> yd = std::vector<float>(D), hd = std::vector<float>(D);  // deferred result / its MoE input copy
    bool yd_pending = false;
    bool y_pending = false;  // the last layer's CPU result, in case the GPU timed out before adding it
    int step_full(int tok, int pos, bool want_logits) {
        struct Range { Range() { nvtxRangePushA("decode"); } ~Range() { nvtxRangePop(); } } range;
        tokens++;
        note(tok);
        double h0 = now();
        poll_admissions();
        flush_table();
        for (int i = 0; i < D; i++) h_h[i] = __half2float(embed[(size_t)tok * D + i]);
        if (q4) {
            for (int s = 0; s < HCG; s++) copy_k<<<(D + 255) / 256, 256, 0, cs>>>(H + s * D, h_hd, D);
            if (!getenv("MOEX_Q4_NOPLE")) ple_prepare(tok);
        } else {
            copy_k<<<(D + 255) / 256, 256, 0, cs>>>(x, h_hd, D);
        }
        set_int_k<<<1, 1, 0, cs>>>(pos_d, pos);
        set_int_k<<<1, 1, 0, cs>>>(seq_d, ++seq);
        set_int_k<<<1, 1, 0, cs>>>(skip_d, 0);
        CK(cudaGraphLaunch(step_graph, cs));
        ht[0] += now() - h0;
        adm_keys.clear();
        static const int stall_l = getenv("MOEX_TEST_STALL") ? atoi(getenv("MOEX_TEST_STALL")) : -1;  // test: "layer:ms:every"
        static const int stall_ms = getenv("MOEX_TEST_STALL") && strchr(getenv("MOEX_TEST_STALL"), ':') ? atoi(strchr(getenv("MOEX_TEST_STALL"), ':') + 1) : 0;
        static const int stall_every = getenv("MOEX_TEST_STALL") && strrchr(getenv("MOEX_TEST_STALL"), ':') != strchr(getenv("MOEX_TEST_STALL"), ':') ? atoi(strrchr(getenv("MOEX_TEST_STALL"), ':') + 1) : 1;
        for (int l = 0; l < NL; l++) {
            const double w0 = now();
            while (*(volatile int*)&rflag_h[l] != seq) {
                if (*(volatile int*)abort_h == seq) {  // the GPU gave up waiting on layer l - 1: finish on the per-layer path
                    fallbacks++;
                    graph_watch(true, sgraph_streak, sgraph_off, "decode step graph");
                    set_int_k<<<1, 1, 0, cs>>>(skip_d, 0);  // after the rest of the graph, before the per-layer kernels
                    if (yd_pending) { for (int i = 0; i < D; i++) y_h[i] = (y_pending ? y_h[i] : 0.f) + yd[i]; y_pending = true; yd_pending = false; }
                    if (y_pending) add_k<<<(D + 255) / 256, 256, 0, cs>>>(moe, y_hd, D);
                    for (int key : adm_keys) if (slot_of[key] < 0) admit(key);
                    start_admissions();
                    return step(tok, pos, want_logits, l);
                }
                if (now() - w0 > 10.0) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "decode: layer %d's routing never arrived\n", l); exit(1); }
                _mm_pause();
            }
            const double w1 = now();
            ht[1] += w1 - w0;
            clock++;
            int nm = 0, nd = 0;
            const uint8_t *mq[TOPK], *dq[TOPK]; const float *msc[TOPK], *dsc[TOPK]; float mw[TOPK], dw[TOPK];
            const bool can_defer = defer_rank > 0 && defer_rank < TOPK && l + 1 < NL;
            for (int j = 0; j < TOPK; j++) {
                int key = l * E + ids_h[j], sl = slot_of[key];
                touch(key);
                if (sl >= 0) last[sl] = clock;
                if (*(volatile unsigned*)hmask_h >> j & 1) hits++;
                else if (fast_w > 0 && j >= FAST_RANK && w_h[j] < fast_w) fast_skipped++;  // MOEX_FAST: dropped
                else {
                    if (can_defer && j >= defer_rank) { dw[nd] = w_h[j]; dq[nd] = eq[key]; dsc[nd++] = es[key]; }
                    else { mw[nm] = w_h[j]; mq[nm] = eq[key]; msc[nm++] = es[key]; }
                    misses++; if (sl < 0) adm_keys.push_back(key);
                }
            }
            if (nm) {
                cpu.run(nm, mq, msc, mw, h_h, y_h);
                cpu_s += now() - w1; ht[2] += now() - w1; hs[1][2] += now() - w1;
                if (yd_pending) for (int i = 0; i < D; i++) y_h[i] += yd[i];
            } else if (yd_pending) memcpy(y_h, yd.data(), D * 4);
            const bool has_y = nm || yd_pending;
            yd_pending = false;
            if (nd) memcpy(hd.data(), h_h, D * 4);  // the GPU overwrites h_h at the next layer's hand-off
            if (l == stall_l && stall_ms && tokens % stall_every == 0) std::this_thread::sleep_for(std::chrono::milliseconds(stall_ms));
            std::atomic_thread_fence(std::memory_order_seq_cst);  // y_h before the flag
            *(volatile int*)&dflag_h[l] = 2 * seq + has_y;
            y_pending = has_y;
            if (nd) {  // deferred misses: computed while the GPU runs layer l + 1, added with layer l + 1's MoE output
                const double d0 = now();
                cpu.run(nd, dq, dsc, dw, hd.data(), yd.data());
                yd_pending = true;
                cpu_s += now() - d0; ht[2] += now() - d0;
            }
            hs[nm > 0][1] += w1 - w0; hs[nm > 0][4]++;
            // Admit this layer's misses now (the GPU already has its flag): the loader's slow mmap -> pinned copies start
            // half a token earlier than at the token's end (hit rate 60% -> per-layer path's ~67%). Safe mid-graph: the
            // H2D copies wait for this graph (after_compute is recorded behind it on cs), a victim's table entry is
            // cleared on cs before the next graph, and the host follows the GPU's hit mask, so a victim the GPU still
            // takes later in this token stays consistent. Deterministic mode admits at the token's end (its poll waits
            // for every copy, which would wait for this graph).
            if (!deterministic && !adm_keys.empty()) {
                const double a1 = now();
                poll_admissions();
                for (int key : adm_keys) if (slot_of[key] < 0) admit(key);
                adm_keys.clear();
                start_admissions();
                ht[3] += now() - a1;
            }
        }
        // the last layer's wait: passed, or timed out (then its CPU result is added here)
        for (const double w0 = now(); ((volatile int*)abort_h)[1] != seq && ((volatile int*)abort_h)[0] != seq; _mm_pause())
            if (now() - w0 > 10.0) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "decode: the step graph never finished\n"); exit(1); }
        graph_watch(((volatile int*)abort_h)[0] == seq, sgraph_streak, sgraph_off, "decode step graph");
        if (((volatile int*)abort_h)[0] == seq) { fallbacks++; set_int_k<<<1, 1, 0, cs>>>(skip_d, 0); if (y_pending) add_k<<<(D + 255) / 256, 256, 0, cs>>>(moe, y_hd, D); }
        else for (int l = 0; l < NL; l++) gpu_wait_s += ((volatile long long*)waited_h)[l] * 1e-9;
        if (q4) hc_final(H, h);
        else rmsnorm(x, moe, norm, h, D, EPS, 1, cs);
        if (want_logits) gemv(lm_head, h, logits, D, V, cs);
        const double a0 = now();  // admissions overlap the lm_head; their copies wait for this token's graph
        poll_admissions();  // frees the stages of finished copies (their table updates land before the next graph)
        for (int key : adm_keys) if (slot_of[key] < 0) admit(key);
        start_admissions();
        ht[3] += now() - a0;
        return want_logits ? pick_token() : -1;
    }

    // from > 0: the rest of a token whose whole-step graph stopped before layer `from` (step_full)
    int step(int tok, int pos, bool want_logits, int from = 0) {
        if (!from && step_graph && !sgraph_off && !prof && !trace && !trace_ahead) return step_full(tok, pos, want_logits);
        struct Range { Range() { nvtxRangePushA("decode"); } ~Range() { nvtxRangePop(); } } range;
        double t = now();
        if (!from) {
            tokens++;
            note(tok);
            for (int i = 0; i < D; i++) h_h[i] = __half2float(embed[(size_t)tok * D + i]);
            if (q4) {
                for (int s = 0; s < HCG; s++) copy_k<<<(D + 255) / 256, 256, 0, cs>>>(H + s * D, h_hd, D);
                if (!getenv("MOEX_Q4_NOPLE")) ple_prepare(tok);
            } else {
                copy_k<<<(D + 255) / 256, 256, 0, cs>>>(x, h_hd, D);  // zero-copy from the mapped host row
            }
            set_int_k<<<1, 1, 0, cs>>>(pos_d, pos);
        }
        for (int l = from; l < NL; l++) {
            double h0 = now();
            poll_admissions();
            flush_table();  // the GPU's view of residency for this layer == the host's ready[] below
            if (prof || graphs.empty() || !graphs[l]) enqueue_layer(l); else CK(cudaGraphLaunch(graphs[l], cs));
            double h1 = now();
            CK(cudaEventSynchronize(ev_route));  // host needs the routing only for the misses
            double h2 = now();
            ht[0] += h1 - h0; ht[1] += h2 - h1;
            mark(0, t);
            if (trace) {
                int16_t rec[12] = {(int16_t)trace_prompt, (int16_t)pos, (int16_t)l, (int16_t)trace_phase};
                for (int j = 0; j < TOPK; j++) rec[4 + j] = (int16_t)ids_h[j];
                fwrite(rec, sizeof rec, 1, trace);
            }
            if (trace_ahead && !q4) write_ahead(l);
            clock++;
            int nm = 0, mkey[TOPK], mall[TOPK];
            const uint8_t* mq[TOPK]; const float* msc[TOPK]; float mw[TOPK];
            for (int j = 0; j < TOPK; j++) {
                int key = l * E + ids_h[j], sl = slot_of[key];
                touch(key);
                if (sl >= 0) last[sl] = clock;  // protects this step's experts (incl. in-flight) from eviction
                if (*(volatile unsigned*)hmask_h >> j & 1) hits++;
                else if (fast_w > 0 && j >= FAST_RANK && w_h[j] < fast_w) fast_skipped++;  // MOEX_FAST: dropped
                else { mw[nm] = w_h[j]; mall[nm] = key; mkey[nm++] = sl < 0 ? key : -1; misses++; }
            }
            if (rc_n) { rc_poll(); rc_prefetch(l); rc_need(mall, nm); }
            else prefetch_experts(mall, nm);
            for (int j = 0; j < nm; j++) { mq[j] = eq[mall[j]]; msc[j] = es[mall[j]]; }
            // CPU: misses, overlapped with the GPU's experts + shared expert
            if (nm) {
                double c0 = now();
                cpu.run(nm, mq, msc, mw, h_h, y_h);
                double c1 = now();
                cpu_s += c1 - c0; ht[2] += c1 - c0;
                add_k<<<(D + 255) / 256, 256, 0, cs>>>(moe, y_hd, D);  // reads the host buffer over PCIe
                for (int j = 0; j < nm; j++) if (mkey[j] >= 0) admit(mkey[j]);
                start_admissions();
                ht[3] += now() - c1;
                hs[1][2] += c1 - c0; hs[1][3] += now() - c1;
            }
            if (q4) hc_post(H, moe, hinj, HCG, D, 1, cs);
            hs[nm > 0][0] += h1 - h0; hs[nm > 0][1] += h2 - h1; hs[nm > 0][4]++;
            mark(1, t);
        }
        if (q4) {
            hc_final(H, h);
            if (!want_logits) return -1;
            gemv(lm_head, h, logits, D, V, cs);
            int next = pick_token();
            mark(2, t);
            return next;
        }
        const float* pending = moe;
        // the last MoE output is folded into x here, or by the next token's first norm
        rmsnorm(x, pending, norm, h, D, EPS, 1, cs);
        if (!want_logits) return -1;
        gemv(lm_head, h, logits, D, V, cs);
        int next = pick_token();
        mark(2, t);
        return next;
    }
};

#include "session.h"
#include "serve.h"
#include "download.h"
#include "gguf.h"
#include "bench.h"

// One line of user input as UTF-8 (the Windows console delivers non-ASCII input correctly only as UTF-16).
static bool read_line(std::string& out) {
#ifndef _WIN32
    if (!std::getline(std::cin, out)) return false;
    if (!out.empty() && out.back() == '\r') out.pop_back();
    return true;
#else
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (!GetConsoleMode(in, &mode)) { if (!std::getline(std::cin, out)) return false; if (!out.empty() && out.back() == '\r') out.pop_back(); return true; }
    std::wstring w; wchar_t buf[512]; DWORD got;
    while (true) {
        if (!ReadConsoleW(in, buf, 512, &got, nullptr) || got == 0) return false;
        w.append(buf, got);
        if (!w.empty() && w.back() == L'\n') break;
    }
    while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    out.assign(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), out.data(), n, nullptr, nullptr);
    return true;
#endif
}

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    for (size_t p = 0; p < s.size();) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); if (q > p) v.push_back(std::stoi(s.substr(p, q - p))); p = q + 1; }
    return v;
}

static std::vector<float> read_f32(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return {};
    _fseeki64(f, 0, SEEK_END); size_t n = _ftelli64(f) / 4; _fseeki64(f, 0, SEEK_SET);
    std::vector<float> v(n); fread(v.data(), 4, n, f); fclose(f);
    return v;
}

// The CPU expert kernels are AVX2 (every x86 CPU since ~2013); say so instead of crashing on an illegal instruction.
static bool has_avx2() {
#ifndef _WIN32
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    int r[4];
    __cpuid(r, 1);
    bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1, fma = (r[2] >> 12) & 1;
    if (!osxsave || !avx || !fma || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;
#endif
}

int main(int argc, char** argv) {
#ifdef _WIN32
    // double-clicked (a console window of its own): only the help, kept open to be read; moex is a terminal program
    DWORD cps[2];
    if (argc == 1 && GetConsoleProcessList(cps, 2) == 1) atexit([] { fprintf(stderr, "\nPress Enter to close this window."); getchar(); });
#endif
    if (!has_avx2()) { fprintf(stderr, "moex needs a CPU with AVX2 and FMA (Intel Haswell / AMD Zen or newer).\n"); return 1; }
#ifdef _WIN32
    if (const char* pr = getenv("MOEX_PRIORITY")) {  // decode is CPU-miss bound: high wins a noisy desktop's cores
        DWORD pc = HIGH_PRIORITY_CLASS;
        if (!strcmp(pr, "above")) pc = ABOVE_NORMAL_PRIORITY_CLASS;
        else if (!strcmp(pr, "normal") || !strcmp(pr, "0")) pc = 0;
        else if (strcmp(pr, "high") && strcmp(pr, "1")) pc = 0;
        if (pc) SetPriorityClass(GetCurrentProcess(), pc);
    }
#endif
    std::string model = default_model_dir(), only;
    std::string mode, system_prompt;
    bool think = false, samp_set = false, n_set = false, warm = false;
    int mtp = -1;  // --mtp 1, --no-mtp 0, else on where it was measured faster
    std::string host = "127.0.0.1";
    std::vector<std::string> allow_origins;  // serve: web pages (Origin) besides localhost ones that may call
    int port = 8765;
    if (argc > 1 && argv[1][0] != '-') { mode = argv[1]; argv++; argc--; }  // moex chat | moex serve
    std::string import_src, out_dir;
    if (mode == "import" && argc > 1 && argv[1][0] != '-') { import_src = argv[1]; argv++; argc--; }  // moex import FILE.gguf
    std::vector<int> ids, stop;
    int n = 32, ctx = 2048;
    bool ctx_set = false;  // --ctx given: chat/serve/bench keep it, even 2048
    std::string check, batch, trace_path, ahead_path;
    bool prof = false, f16 = false, use_prefill = true;
    std::string q4groups, q6groups;
    Engine::Sampling samp;  // default greedy
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&] { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", s.c_str()); exit(2); } return std::string(argv[++i]); };
        if (s == "--ids") ids = parse_ids(next());
        else if (s == "--n") { n = std::stoi(next()); n_set = true; }
        else if (s == "--model") model = next();
        else if (s == "--only") only = next();
        else if (s == "--out") out_dir = next();
        else if (s == "--system") system_prompt = next();
        else if (s == "--think") think = true;
        else if (s == "--load") warm = true;
        else if (s == "--mtp") mtp = 1;
        else if (s == "--no-mtp") mtp = 0;
        else if (s == "-v" || s == "--version") mode = "version";
        else if (s == "--host") host = next();
        else if (s == "--allow-origin") allow_origins.push_back(next());
        else if (s == "--port") port = std::stoi(next());
        else if (s == "--ctx") { ctx = std::stoi(next()); ctx_set = true; }
        else if (s == "--stop") stop = parse_ids(next());
        else if (s == "--check") check = next();
        else if (s == "--profile") prof = true;
        else if (s == "--f16") f16 = true;
        else if (s == "--no-prefill") use_prefill = false;
        else if (s == "--fast") {  // approximate, faster: late low-rank CPU experts (decode and MTP), unless set already
#ifdef _WIN32
            if (!getenv("MOEX_DEFER")) _putenv_s("MOEX_DEFER", "6");
            if (!getenv("MOEX_MTP_DEFER")) _putenv_s("MOEX_MTP_DEFER", "6");
#else
            setenv("MOEX_DEFER", "6", 0); setenv("MOEX_MTP_DEFER", "6", 0);
#endif
        }
        else if (s == "--q4") q4groups = next();
        else if (s == "--q6") q6groups = next();
        else if (s == "--temp") { samp.temp = std::stof(next()); samp_set = true; }
        else if (s == "--top-k") samp.top_k = std::stoi(next());
        else if (s == "--top-p") samp.top_p = std::stof(next());
        else if (s == "--repeat-penalty") samp.rep = std::stof(next());
        else if (s == "--seed") samp.seed = std::stoull(next());
        else if (s == "--batch") batch = next();
        else if (s == "--trace") trace_path = next();
        else if (s == "--trace-ahead") ahead_path = next();
        else if (s == "-h" || s == "--help") mode = "help";
        else { fprintf(stderr, "unknown argument: %s\n\n", s.c_str()); mode = "badarg"; break; }
    }
    if (!check.empty()) {  // ids come from the golden run's meta.json
        FILE* f = fopen((check + "/meta.json").c_str(), "rb");
        if (!f) { fprintf(stderr, "no %s/meta.json\n", check.c_str()); return 1; }
        std::string m(1 << 16, '\0'); m.resize(fread(m.data(), 1, m.size(), f)); fclose(f);
        size_t a = m.find('[', m.find("\"ids\"")) + 1, b = m.find(']', a);
        ids = parse_ids(m.substr(a, b - a));
    }
    if (mode == "version") { printf("moex %s\n", VERSION); return 0; }
    const bool bad = !mode.empty() && mode != "help" && mode != "download" && mode != "chat" && mode != "serve" && mode != "install" && mode != "bench" && mode != "import";
    if (bad && mode != "badarg") fprintf(stderr, "unknown command: %s\n\n", mode.c_str());
    if (bad || mode == "help" || (mode.empty() && ids.empty() && batch.empty())) {  // unknown input: the help page, exit 2
        fprintf(mode == "help" ? stdout : stderr,
                "moex %s - Qwen3.6-35B-A3B on a consumer NVIDIA GPU\n\n"
                "Commands:\n"
                "  moex download          download the model (~22 GB, resumable: run again if it stops)\n"
                "  moex chat              chat in this terminal (/reset new conversation, /exit quit)\n"
                "  moex serve             OpenAI-compatible API on http://127.0.0.1:8765/v1\n"
                "  moex bench             measure speed on this PC (~2-4 min): MTP off / on / --fast, specs, a line to share\n"
                "  moex import FILE.gguf  convert a Qwen3.5/3.6-35B-A3B GGUF (or a finetune) once to run it (~24 GB; --out DIR)\n"
                "  moex install           put moex on your PATH, so `moex` works in any terminal\n"
                "  moex help | -h | --help, moex --version\n\n"
                "Options:\n"
                "  --load                 load everything before the prompt (~30 s), then every reply is full speed\n"
                "  --system \"TEXT\"        system prompt (chat)\n"
                "  --think                let the model reason before answering\n"
                "  --temp T --top-p P --top-k K --repeat-penalty R --seed N   sampling (chat: 0.7 / 0.8 / 20)\n"
                "  --ctx N                context length in tokens (chat/serve default 8192)\n"
                "  --port N --host H      server address (serve; default 8765, 127.0.0.1 = this PC only)\n"
                "  --allow-origin URL     serve: let web pages from URL call moex (default: localhost pages only; * = any)\n"
                "  --model DIR            model folder (default %s; or set MOEX_MODEL)\n"
                "  --no-mtp               no multi-token prediction (on by default when RAM holds every expert: 20-35%% faster on the test laptop)\n"
                "  --fast                 2-9%% faster, slightly approximate: low-ranked CPU experts finish one layer late\n\n"
                "Developer: --ids 1,2,3 [--n N] | --batch ids.txt | --check ref/eval1 | --f16 | --profile\n",
                VERSION, model.c_str());
        return mode == "help" ? 0 : 2;
    }
    if (mode == "install") return install_moex();
    if (mode == "serve") {  // before the 20 s load: a mistyped --host fails right away
        uint8_t ip[4];
        if (!parse_host(host, ip)) { fprintf(stderr, "--host %s is not an IPv4 address (e.g. 127.0.0.1, or 0.0.0.0 to open moex to your network)\n", host.c_str()); return 2; }
    }
    if ((mode == "chat" || mode == "bench") && !samp_set) { samp.temp = 0.7f; samp.top_p = 0.8f; samp.top_k = 20; }  // Qwen non-thinking defaults
    if (mode == "chat" && think && !samp_set) { samp.temp = 1.0f; samp.top_p = 0.95f; samp.top_k = 20; }  // thinking defaults
    if ((mode == "chat" || mode == "serve" || mode == "bench") && !ctx_set) ctx = 8192;
    if (mode == "bench") { warm = true; if (!samp.seed) samp.seed = 1; }  // what `moex chat --load` gets, same text every run
    if (mode == "download") return download_model(model, only);
    if (mode == "import") {
        if (import_src.empty()) { fprintf(stderr, "usage: moex import FILE.gguf [--out DIR]\n"); return 2; }
        return import_gguf(import_src, out_dir);
    }
    std::string ext = std::filesystem::path(model).extension().string();
    for (auto& ch : ext) ch = (char)tolower((unsigned char)ch);
    if (ext == ".gguf") {
        fprintf(stderr, "moex runs its own model format. Convert this GGUF once (~24 GB of disk, a few minutes):\n"
                        "  moex import \"%s\"\nthen pass the folder it prints to --model.\n", model.c_str());
        return 1;
    }
    if (!std::filesystem::exists(std::filesystem::path(model) / "config.json")) {
        fprintf(stderr, "No model at %s.\nRun `moex download` first (or pass --model DIR).\n", model.c_str());
        return 1;
    }

    {  // the only thing moex needs besides itself: an NVIDIA GPU with a recent driver
        int ndev = 0;
        cudaError_t e = cudaGetDeviceCount(&ndev);
        if (e == cudaErrorInsufficientDriver || e == cudaErrorNoDevice || ndev == 0) {
            fprintf(stderr, e == cudaErrorInsufficientDriver
                ? (CUDART_VERSION >= 13000
                    ? "Your NVIDIA driver is too old for this moex (it needs driver 580 or newer). Either install the latest driver\n"
                      "(free, ~700 MB): https://www.nvidia.com/Download/index.aspx\n"
                      "or use the CUDA 12 build, which runs on older drivers: moex-windows-x64-cuda12.zip from\n"
                      "  https://github.com/neerajdad123-byte/moe/releases/latest\n"
                    : "Your NVIDIA driver is too old for moex. Install the latest one (free, ~700 MB):\n  https://www.nvidia.com/Download/index.aspx\n")
                : "moex needs an NVIDIA GPU (RTX 20 series or newer, 6 GB+ VRAM) with its driver installed:\n  https://www.nvidia.com/Download/index.aspx\n");
            return 1;
        }
    }
    const bool interactive = mode == "chat" || mode == "serve" || mode == "bench";
    if (interactive) mem_report("before load");
    Engine eng(model.c_str(), ctx);
    const bool mtp_head = std::filesystem::exists(std::filesystem::path(model) / "mtp.safetensors");
    eng.f16 = f16; eng.q4groups = q4groups; eng.samp = samp;
    if (!q6groups.empty()) eng.q6groups = q6groups;
    eng.want_mtp = mtp == 1 || (mtp < 0 && interactive && mtp_head && !low_ram_machine());
    eng.mtp_asked = mtp == 1 || getenv("MOEX_MTP");
    eng.ctx_asked = ctx_set;
    eng.warm = warm || interactive;
    eng.quiet = interactive;
    eng.pin_async = interactive && !warm;  // --load waits for every expert to be in RAM before the prompt
    eng.hot_file = model + "/moex_hot.bin";
    eng.load_hot({eng.hot_file, exe_dir() + "/moex_hot.bin"});  // counts accumulate across sessions
    eng.load();
    if (interactive) mem_report("after load");
    if (interactive && mtp < 0 && !mtp_head && !eng.low_ram)  // every expert fits in RAM: the case where MTP was measured faster
        fprintf(stderr, "[tip] run `moex download` once more to get the MTP head: multi-token prediction is ~5%% faster on this PC\n");

    if (mode == "bench") {
        Tokenizer tk(model + "/tokenizer.json");
        return run_bench(eng, tk, model);
    }
    if (mode == "serve") {
        Tokenizer tk(model + "/tokenizer.json");
        Session ss(eng, tk);
        ss.load_template(model);
        ss.think = think;  // the default for requests that don't say (chat_template_kwargs.enable_thinking, reasoning_effort)
        serve(ss, tk, host, port, "qwen3.6-35b-a3b", allow_origins);
        return 0;
    }
    if (mode == "chat") {
#ifdef _WIN32
        SetConsoleOutputCP(CP_UTF8);
#endif
        Tokenizer tk(model + "/tokenizer.json");
        Session ss(eng, tk);
        ss.load_template(model);
        ss.think = think;
        std::vector<ChatMsg> msgs;
        if (!system_prompt.empty()) msgs.push_back({"system", system_prompt});
        const int max_new = n_set ? n : 2048;
        fprintf(stderr, warm ? "\nNow the stage is yours. (moex chat - Qwen3.6-35B-A3B. /reset starts over, /exit quits.)\n"
                             : "\nmoex chat - Qwen3.6-35B-A3B. /reset starts over, /exit quits.\n"
                               "(experts are still loading into RAM for ~20 s: the first reply can be slower; `moex chat --load` waits instead)\n");
        std::string line;
        while (true) {
            fprintf(stdout, "\n> "); fflush(stdout);
            if (!read_line(line) || line == "/exit") break;
            if (line.empty()) continue;
            if (line == "/reset") { msgs.resize(system_prompt.empty() ? 0 : 1); ss.ctx.clear(); fprintf(stderr, "(new conversation)\n"); continue; }
            msgs.push_back({"user", line});
            auto prompt = ss.render(msgs);
            if ((int)prompt.size() + 1 >= eng.ctx) {  // generate() would return nothing; an empty reply in msgs would break every later turn
                msgs.pop_back();
                fprintf(stderr, "(the conversation is longer than --ctx %d: /reset starts a new one, or restart with a larger --ctx)\n", eng.ctx);
                continue;
            }
            Utf8Stream us; std::string reply;
            double t0 = now(), t1 = 0; int ntok = 0;
            if (ss.think) { fputs("<think>\n", stdout); fflush(stdout); }  // the prompt ends with it (Qwen3.6 template)
            auto out = ss.generate(prompt, max_new, [&](int t) {
                if (!ntok++) t1 = now();
                std::string txt = us.push(tk.piece(t));
                fputs(txt.c_str(), stdout); fflush(stdout);
                reply += txt;
                return true;
            });
            fputs(us.held.c_str(), stdout); fflush(stdout);  // an incomplete UTF-8 sequence at the end (cut off by --n)
            reply += us.held;
            ss.remember(reply, out);
            eng.save_hot();
            msgs.push_back({"assistant", reply});
            double t2 = now();
            fprintf(stderr, "\n[%d tokens, %.1f tok/s, first token %.2f s, context %zu]\n", ntok,
                    ntok > 1 ? (ntok - 1) / (t2 - t1) : 0.0, t1 - t0, ss.ctx.size());
        }
        return 0;
    }

    if (!check.empty()) {
        int pos = 0, tok = ids[0], bad = 0, scored = 0; double worst = 0, worst_kl = 0, sum_kl = 0;
        int np = (int)ids.size();  // teacher forcing: every id in meta.json is fed; the prompt part is prefilled
        {
            FILE* f = fopen((check + "/meta.json").c_str(), "rb");
            std::string m(1 << 20, 0); m.resize(fread(m.data(), 1, m.size(), f)); fclose(f);
            size_t k = m.find("\"n_prompt\"");
            if (k != std::string::npos) np = std::stoi(m.substr(m.find(':', k) + 1));
        }
        if (use_prefill) pos = np - 1;  // the prompt runs as one prefill; compare from its last position on
        // MTP: the logits of an accepted round's later rows, for the next positions (pend_pos, pend_pos + 1, ..)
        std::vector<std::vector<float>> pend; std::vector<int> pend_id;
        int pend_pos = -1;
        // teacher-forced drafts per round: 1 (the head's slot), or MOEX_NGRAM_MAX with MOEX_NGRAM set (multi-token rounds)
        const int KCHK = eng.ngram.nmin ? eng.dlen.kmax : eng.mtp_chain;  // MOEX_MTP2/MOEX_MTP_CHAIN
        // MOEX_CHECK_DUMP=1: write this run's logits as the reference files (with --f16: a reference for new prompts)
        const bool dump = getenv("MOEX_CHECK_DUMP") != nullptr;
        for (;; pos++) {
            const std::string rpath = check + "/p" + std::string(pos < 10 ? "00" : pos < 100 ? "0" : "") + std::to_string(pos) + "_logits.bin";
            auto ref = dump ? std::vector<float>() : read_f32(rpath);
            if (dump ? pos >= (int)ids.size() : ref.empty()) break;
            std::vector<float> got(V);
            int id;
            if (pend_pos >= 0 && pos - pend_pos < (int)pend.size()) { got = pend[pos - pend_pos]; id = pend_id[pos - pend_pos]; }
            else if (eng.has_mtp && pos > np - 1 && pos + 1 < (int)ids.size()) {
                // MTP rounds, teacher-forced: the true next tokens are the drafts, so every row up to the model's first
                // disagreement is checked; a disagreement exercises the rollback
                {
                    std::vector<int> dr(ids.begin() + pos + 1, ids.begin() + std::min(pos + 1 + KCHK, (int)ids.size()));
                    // MOEX_CHECK_WRONG=j: draft j is made wrong every round, so each round rolls back to row j (replays rows 1..j)
                    if (const char* w = getenv("MOEX_CHECK_WRONG")) if (atoi(w) < (int)dr.size()) dr[atoi(w)] = (dr[atoi(w)] + 1) % V;
                    eng.set_drafts(dr);
                    auto ts = eng.mtp_round(tok, pos);
                    CK(cudaMemcpy(got.data(), eng.lg2, V * 4, cudaMemcpyDeviceToHost));
                    id = ts[0];
                    pend.assign(ts.size() - 1, std::vector<float>(V)); pend_id.assign(ts.begin() + 1, ts.end()); pend_pos = pos + 1;
                    for (size_t r = 1; r < ts.size(); r++) CK(cudaMemcpy(pend[r - 1].data(), eng.lg2 + r * V, V * 4, cudaMemcpyDeviceToHost));
                }
            } else {
                id = use_prefill && pos == np - 1 ? eng.prefill(ids.data(), np, 0) : eng.step(tok, pos, true);
                CK(cudaMemcpy(got.data(), eng.logits, V * 4, cudaMemcpyDeviceToHost));
            }
            if (dump) { ref = got; FILE* fo = fopen(rpath.c_str(), "wb"); if (!fo) { fprintf(stderr, "cannot write %s\n", rpath.c_str()); return 1; } fwrite(ref.data(), 4, V, fo); fclose(fo); }
            double mx = 0, err = 0;
            for (int i = 0; i < V; i++) { mx = std::max(mx, (double)fabsf(ref[i])); err = std::max(err, (double)fabsf(got[i] - ref[i])); }
            int rid = int(std::max_element(ref.begin(), ref.end()) - ref.begin());
            // KL(ref || got) of the next-token distributions
            double mr = ref[rid], mg = *std::max_element(got.begin(), got.end()), zr = 0, zg = 0, kl = 0;
            for (int i = 0; i < V; i++) { zr += exp(ref[i] - mr); zg += exp(got[i] - mg); }
            for (int i = 0; i < V; i++) { double lp = ref[i] - mr - log(zr), lq = got[i] - mg - log(zg); kl += exp(lp) * (lp - lq); }
            worst = std::max(worst, err / mx); worst_kl = std::max(worst_kl, kl); bad += id != rid;
            sum_kl += kl; scored++;
            fprintf(stderr, "  pos %2d tok %6d  logits rel %.3e  KL %.2e  argmax %6d ref %6d %s\n", pos, tok, err / mx, kl, id, rid, id == rid ? "" : "MISMATCH");
            tok = pos + 1 < (int)ids.size() ? ids[pos + 1] : id;
        }
        // Judged statistically: mean KL and top-1 agreement (a quantized model legitimately flips a near-tie now and
        // then). The KV cache is int8 in every mode, so F16 dense weights are no longer exact: measured mean KL ~5e-4
        // from the KV cache alone (it was 7e-13 with an fp32 cache), held to a 5x tighter bar than int8 weights.
        const double mean_kl = scored ? sum_kl / scored : 1e9, agree = scored ? 1.0 - (double)bad / scored : 0;
        bool ok = scored > 0 && (f16 ? mean_kl < 1e-3 && agree >= 0.97 : mean_kl < 5e-3 && agree >= 0.97);
        fprintf(stderr, "[check] %s, %d positions, mean KL %.2e, worst KL %.2e, worst logits rel %.3e, top-1 agreement %.1f%% (%d mismatch) -> %s\n",
                f16 ? "F16 (int8 KV)" : q4groups.empty() ? "int8" : ("int8 + int4 " + q4groups).c_str(), scored, mean_kl, worst_kl, worst,
                100 * agree, bad, ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    struct Stats { int dec = 0; double sec = 0; long long hits = 0, misses = 0, admits = 0; double cpu = 0, ht[4] = {}, ttft = 0, gwait = 0; };
    // Prompt token-by-token, then up to n greedy tokens. Returns decode-phase stats.
    auto generate = [&](const std::vector<int>& p, std::vector<int>& out, bool stream) {
        Stats st;
        if ((int)p.size() + n > ctx) { fprintf(stderr, "prompt + n exceeds --ctx %d\n", ctx); exit(2); }
        eng.trace_phase = 0;
        double t0 = now();
        int pos = 0, tok = -1;
        if (use_prefill && !eng.trace) { tok = eng.prefill(p.data(), (int)p.size(), 0); pos = (int)p.size(); }
        else for (; pos < (int)p.size(); pos++) tok = eng.step(p[pos], pos, pos + 1 == (int)p.size());
        long long h0 = eng.hits, m0 = eng.misses, a0 = eng.admits; double c0 = eng.cpu_s, gw0 = eng.gpu_wait_s + eng.mtp_gwait, t1 = now();
        double ht0[4]; for (int i = 0; i < 4; i++) ht0[i] = eng.ht[i];
        eng.trace_phase = 1;
        const bool mtp = eng.has_mtp && use_prefill && !eng.trace;
        auto emit = [&](int t) {  // false: stop
            out.push_back(t);
            if (stream) { printf("%d\n", t); fflush(stdout); }
            return std::find(stop.begin(), stop.end(), t) == stop.end() && (int)out.size() < n;
        };
        for (bool more = emit(tok); more;) {
            if (mtp) {
                auto ts = eng.mtp_round(tok, pos);
                pos += (int)ts.size();
                for (int t : ts) { st.dec++; if (!(more = emit(t))) break; }
                tok = ts.back();
            } else {
                tok = eng.step(tok, pos++, true);
                st.dec++;
                more = emit(tok);
            }
        }
        st.ttft = t1 - t0;
        st.sec = now() - t1; st.hits = eng.hits - h0; st.misses = eng.misses - m0; st.admits = eng.admits - a0; st.cpu = eng.cpu_s - c0; st.gwait = eng.gpu_wait_s + eng.mtp_gwait - gw0;  // decode step graph + MTP rounds
        for (int i = 0; i < 4; i++) st.ht[i] = eng.ht[i] - ht0[i];
        return st;
    };
    auto report = [&](const char* tag, const Stats& st) {
        int dec = std::max(st.dec, 1);
        fprintf(stderr, "[%s] %d tok in %.2f s = %.2f tok/s | expert hit %.1f%% | %.1f misses/tok on CPU = %.1f ms/tok | %lld admitted\n",
                tag, st.dec, st.sec, st.dec / std::max(st.sec, 1e-9), 100.0 * st.hits / std::max(st.hits + st.misses, 1LL),
                (double)st.misses / dec, 1e3 * st.cpu / dec, st.admits);
        fprintf(stderr, "    host ms/tok: launch %.2f  wait-routing %.2f  cpu-misses %.2f  admissions %.2f | TTFT %.2f s | step graph %s, fallbacks %lld, GPU waited on CPU %.2f ms/tok\n",
                1e3 * st.ht[0] / dec, 1e3 * st.ht[1] / dec, 1e3 * st.ht[2] / dec, 1e3 * st.ht[3] / dec, st.ttft, eng.step_graph ? "on" : "off", eng.fallbacks, 1e3 * st.gwait / dec);
        if (eng.has_mtp && eng.mtp_rounds) {
            const double r = (double)eng.mtp_rounds;
            fprintf(stderr, "    mtp: %lld rounds, draft accepted %.1f%%, %.2f tokens/round%s | ms/round: layers %.1f lm_head %.1f mtp_layer %.1f rollback %.1f pick %.1f\n",
                    eng.mtp_rounds, 100.0 * eng.mtp_acc / std::max(1LL, eng.mtp_drafted), 1.0 + eng.mtp_acc / r,
                    eng.round_fallbacks ? " (round graph fallbacks)" : "",
                    1e3 * eng.mt[1] / r, 1e3 * eng.mt[2] / r, 1e3 * eng.mt[3] / r, 1e3 * eng.mt[4] / r, 1e3 * eng.mt[5] / r);
            fprintf(stderr, "    round host: build %.2f ms, tail %.2f ms per round\n", 1e3 * eng.vt[0] / r, 1e3 * eng.vt[1] / r);
            if (eng.df_on) {
                fprintf(stderr, "    dflash accepted/round:");
                for (int i = 0; i <= DF_DRAFTS; i++) fprintf(stderr, " %d:%.0f%%", i, 100.0 * eng.df_hist[i] / std::max(1LL, eng.mtp_rounds));
                fprintf(stderr, "\n");
            }
        }
    };
    if (!trace_path.empty() && !(eng.trace = fopen(trace_path.c_str(), "wb"))) { fprintf(stderr, "cannot write %s\n", trace_path.c_str()); return 1; }
    if (!ahead_path.empty() && (trace_path.empty() || !(eng.trace_ahead = fopen(ahead_path.c_str(), "wb")))) {
        fprintf(stderr, "--trace-ahead needs --trace and a writable %s\n", ahead_path.c_str()); return 1;
    }

    if (!batch.empty()) {
        FILE* f = fopen(batch.c_str(), "rb");
        if (!f) { fprintf(stderr, "no %s\n", batch.c_str()); return 1; }
        std::vector<std::vector<int>> prompts;
        std::vector<char> line(1 << 24);  // one prompt per line, up to ~2M tokens
        while (fgets(line.data(), (int)line.size(), f)) { auto v = parse_ids(line.data()); if (!v.empty()) prompts.push_back(v); }
        fclose(f);
        Stats tot;
        for (size_t i = 0; i < prompts.size(); i++) {
            eng.reset();
            eng.trace_prompt = (int)i;
            const long long mr0 = eng.mtp_rounds, ma0 = eng.mtp_acc, md0 = eng.mtp_drafted;
            std::vector<int> out;
            Stats st = generate(prompts[i], out, false);
            for (size_t j = 0; j < out.size(); j++) printf(j ? ",%d" : "%d", out[j]);
            printf("\n"); fflush(stdout);
            char tag[32]; snprintf(tag, sizeof tag, "prompt %zu", i);
            report(tag, st);
            if (eng.mtp_rounds > mr0)
                fprintf(stderr, "    mtp: %lld rounds, draft accepted %.1f%%, %.2f tokens/round\n", eng.mtp_rounds - mr0,
                        100.0 * (eng.mtp_acc - ma0) / (eng.mtp_drafted - md0), 1.0 + (double)(eng.mtp_acc - ma0) / (eng.mtp_rounds - mr0));
            if (eng.ngram.nmin) fprintf(stderr, "    n-gram drafts (run so far): %lld rounds (%.1f%%), %.2f drafts/round, accepted %.1f%%, draft length now %d,"
                                        " gated off %lld | this prompt, tokens per ms: n-gram %.4f (%d rounds), head %.4f (%d)\n",
                                        eng.ng_rounds, 100.0 * eng.ng_rounds / std::max(1LL, eng.mtp_rounds), (double)eng.ng_drafted / std::max(1LL, eng.ng_rounds),
                                        100.0 * eng.ng_acc / std::max(1LL, eng.ng_drafted), eng.dlen.k(), eng.ng_gated,
                                        eng.gate.ng.r() / 1e3, eng.gate.ng.n, eng.gate.head.r() / 1e3, eng.gate.head.n);
            tot.dec += st.dec; tot.sec += st.sec; tot.hits += st.hits; tot.misses += st.misses; tot.admits += st.admits; tot.cpu += st.cpu; tot.gwait += st.gwait;
            for (int k = 0; k < 4; k++) tot.ht[k] += st.ht[k];
        }
        report("batch total", tot);
        for (int m = 0; m < 2; m++) if (eng.hs[m][4]) {
            const double* s = eng.hs[m]; const double nl = s[4];
            fprintf(stderr, "    decode layers %s: %.0f (%.1f%%) | us/layer: launch %.0f  wait-routing %.0f  cpu-misses %.0f  admissions %.0f\n",
                    m ? "with a CPU miss " : "all hits in VRAM", nl, 100 * nl / (eng.hs[0][4] + eng.hs[1][4]),
                    1e6 * s[0] / nl, 1e6 * s[1] / nl, 1e6 * s[2] / nl, 1e6 * s[3] / nl);
        }
        for (int m = 1; m < 3; m++) if (eng.cl[m][9]) eng.print_cl(m, eng.cl[m][9] / 1e6, "us/layer", m == 1 ? "MTP layers, all hits in VRAM" : "MTP layers, with a CPU miss ");
        eng.rc_report(tot.dec);
        if (eng.cpu.calls) {
            const CpuExperts& c = eng.cpu; const double t = std::max(tot.dec, 1);
            fprintf(stderr, "    cpu experts (%s): %.1f calls/tok, %.1f items/call | wall ms/tok: quantize x %.2f  gate+up phase %.2f  down phase %.2f"
                            " | item CPU ms/tok: gate+up %.2f  act+requant %.2f  down %.2f\n", c.vnni ? "AVX-VNNI" : "AVX2",
                    c.calls / t, (double)c.items / c.calls, 1e3 * c.t_quant / t, 1e3 * c.t_par / t, 1e3 * c.t_red / t,
                    c.ns_gu / 1e6 / t, c.ns_act / 1e6 / t, c.ns_dn / 1e6 / t);
        }
        if (eng.mtp_rounds) {
            const double r = (double)eng.mtp_rounds;
            fprintf(stderr, "[mtp] %lld rounds, %.2f drafts/round, accepted %.1f%% | ms/round: 40 layers %.2f  lm_head %.2f  pick %.2f (%.3f per row, %.2f rows)"
                            "  mtp layer %.2f  rollback %.2f | layers: gpu-wait %.2f  cpu-experts %.2f | GPU waited on CPU %.2f\n",
                    eng.mtp_rounds, eng.mtp_drafted / r, 100.0 * eng.mtp_acc / eng.mtp_drafted, 1e3 * eng.mt[1] / r, 1e3 * eng.mt[2] / r,
                    1e3 * eng.mt[5] / r, 1e3 * eng.mt[5] / std::max(1LL, eng.picks), eng.picks / r, 1e3 * eng.mt[3] / r, 1e3 * eng.mt[4] / r,
                    1e3 * eng.vpt[0] / r, 1e3 * eng.vpt[1] / r, 1e3 * eng.mtp_gwait / r);
            fprintf(stderr, "[mtp] rollbacks: to row 0 %lld x %.3f ms (state copy) | past row 0 %lld x %.3f ms (state copy + replay)\n",
                    eng.rb_n[0], 1e3 * eng.rb_t[0] / std::max(1LL, eng.rb_n[0]), eng.rb_n[1], 1e3 * eng.rb_t[1] / std::max(1LL, eng.rb_n[1]));
            if (eng.mtp2 > 0) fprintf(stderr, "[mtp] second draft (theta %.2f): proposed in %lld of %lld rounds\n", eng.mtp2, eng.m2_used, eng.m2_tried);
            if (eng.r_items) fprintf(stderr, "[mtp] round graph: %lld spin-timeout fallbacks\n", eng.round_fallbacks);
            const double* v = eng.vs;
            fprintf(stderr, "[mtp] per round, 40 layers: %.0f experts needed, %.0f in VRAM | CPU misses: real token only %.0f, draft only %.0f, both %.0f"
                            " | host: before CPU %.2f ms, after CPU %.2f ms\n",
                    v[0] / r, v[1] / r, v[2] / r, v[3] / r, v[4] / r, 1e3 * eng.vt[0] / r, 1e3 * eng.vt[1] / r);
        }
        if (getenv("MOEX_SAVE_HOT")) { eng.hot_file = getenv("MOEX_SAVE_HOT"); eng.save_hot(); }  // makes the shipped moex_hot.bin
        if (eng.trace) fclose(eng.trace);
        if (eng.trace_ahead) fclose(eng.trace_ahead);
        return 0;
    }

    eng.prof = prof;
    std::vector<int> out;
    Stats st = generate(ids, out, true);
    report("decode", st);
    if (prof) {
        const char* nm[] = {"layers (gpu)", "misses (cpu)", "lm_head+argmax"};
        double tot = 0; for (int i = 0; i < 3; i++) tot += eng.tp[i];
        for (int i = 0; i < 3; i++) fprintf(stderr, "  %-15s %7.2f ms/tok  %5.1f%%\n", nm[i], 1e3 * eng.tp[i] / std::max(st.dec, 1), 100 * eng.tp[i] / tot);
    }
    if (eng.trace) fclose(eng.trace);
    return 0;
}
