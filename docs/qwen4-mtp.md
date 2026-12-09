# Qwen4-35B-A3B: native MTP and the lossless speed ceiling

Machine: RTX 4050 Laptop 6 GB (188 GB/s measured in PLAN.md), i7-13650HX (20 threads),
24 GB DDR5. Model: `Qwen4-35B-A3B-Q4_K_M` imported natively (int4 gs64 experts, int8
dense, int6 `dn_out`/`lm_head`/`sh_d`), 6.14 GB VRAM total, 18.6 GB of experts locked in RAM.

Prompt for the numbers below: the first 256 tokens of `models/q4_256.ids` (English capitals
list), greedy, `--ctx 2048`. "tok/s" is decode only; TTFT is reported separately.

**Measurement caveat:** every number here was taken on a desktop with a video player and many
browser tabs running. The run-to-run spread is large (the same config gave 39–58 tok/s), so
these values are indicative comparisons, not best-case or maximum numbers. Close the other
GPU/CPU apps and re-measure on a quiet machine before setting expectations.

## TL;DR

| config | tok/s | notes |
|---|---|---|
| no-MTP, **strict lossless** (`MOEX_FAST=0`) | **41.1** | 6.5 ms CPU misses, GPU idle 4.6 ms/tok |
| MTP, per-layer round | 44.7 | +8% |
| **MTP + q4 whole-round graph + high priority** | **51.0–51.4** (loaded) / **55.7–58.2** (quiet) | 75.8% acceptance, 2.40 tokens/round |
| MTP + round graph, short 5-token prompt | 50.6 | 83.3% acceptance, 2.55 tokens/round |
| Chunked q4 prefill, 256-token prompt | 1.07–1.34 s TTFT (190–238 tok/s prefill) | was 6.30–6.88 s; decode after 39–58, load-dependent |

MTP + the round graph is **+24% over the strict-lossless baseline**. The round graph output
is bit-identical to the per-layer MTP output (token-for-token diff empty).

**Lossless caveat:** MTP verifies every draft against the target model's own argmax, and the
round graph reproduces the per-layer round exactly. The emitted stream can still differ from
`--no-mtp` on a near-tie because the round sums the MoE in a different order (one article in
255 tokens here: "the Philippines" vs "Philippines"). That is floating-point ordering, not a
model-quality change; the same property exists in the Qwen3.6 MTP.

## Run table

All runs had `MOEX_FAST=0 MOEX_DEFER=0 MOEX_MTP_DEFER=0`. `hit` = VRAM expert hit rate.

| run | prompt | tok/s | hit | miss/tok | CPU ms/tok | GPU wait ms/tok | acceptance | log |
|---|---|---|---|---|---|---|---|---|
| int8 no-MTP | long | 41.52 / 41.06 (high) | 87.3% | 40.7 | 6.5–6.7 | 4.7 | — | `E2_int8_long`, `H0_nomtp_long` |
| MTP container no-MTP | long | 37.67 | 87.3% | 40.7 | 8.8 | 7.0 | — | `E4_mtpno-mtp_long` |
| MTP per-layer | long | 44.74 | 87.6% | 49.0 | 8.4 | 5.8 | 74.9% | `E4_mtpmtp_long` |
| MTP round graph | long | 50.98 / 51.00 / 51.36 / 50.67 / 47.23 | 87.4% | 49.8 | 6.3–8.2 | 3.2–3.4 | 75.8% | `E6_*`, `H1_*`, `FINAL_*` |
| MTP round graph | short | 46.93 / 50.61 (high) | 81.5% | 73.5 | 5.4–8.0 | 5.4 | 83.3% | `E7_*`, `H2_*` |
| MTP + q6 all dense | long | 45.74 | 87.6% | 47.2 | 8.7 | 5.3 | 80.2% | `E9b_*` (rejected) |
| q6 all dense no-MTP | long | 43.18 | 87.5% | 40.1 | 5.8 | — | — | `E3_*` (rejected) |
| MTP2=0 (one draft) | long | 48.09 | 86.3% | 49.9 | 7.1 | — | 80.3% | `E10_*` (rejected) |
| MTP2=0.7 | long | 46.50 | 87.6% | 46.9 | 9.0 | — | 80.5% | `E10_*` (rejected) |
| MTP + n-gram drafts | long | 41.66 | 88.0% | 48.9 | 9.8 | — | 70.2% | `E12_*` (rejected) |
| 10/12 CPU threads | long | 37.47 / 36.60 | 87.6% | 49.0 | 14.2 / 14.7 | — | 74.9% | `T10`, `T12` (rejected) |
| 16/20 CPU threads | long | 20.69 / 20.33 | — | 37.3 | 32.4 / 33.3 | 30.6 | — | `L2_*` (rejected) |
| reserve 128 vs 320 | long | 44.5 vs 44.5 | 88.3% | 37.3 | 6.2 | — | — | `L4_*` (no change) |

## What moved the needle

1. **q4 native MTP** (T-row verify, q4 DeltaNet sigmoid gate, per-row PLE/DeltaNet rollback,
   MTP-layer prompt KV fill, q4 MTP forward and head mixer). 44.7 tok/s vs 37.7 for the same
   container without MTP.
2. **q4 whole-round graph** (`round_layers` now captures the q4 HC pre/post + shared expert +
   `hc_post`, with the PLE precomputed per round). 44.7 -> 51.0 tok/s. The graph and per-layer
   paths produce identical tokens.
3. **High process priority** (`MOEX_PRIORITY=high`, or `start /high`). The CPU miss path is the
   critical path; priority removes most of the desktop-load variance: 47–51 before, 51.0–51.4
   after.
4. **MTP accepts 76–83%** with 2.4–2.55 tokens/round. The prompt-KV fill added to q4 prefill is
   what makes this work (without it, the MTP layer's attention had no prompt rows).

## Rejected (measured, not guesses)

- **q6 on all dense matrices.** Coherent but slower: 43.2 no-MTP (vs 41.5 int8) and 45.7 MTP
  (vs 51.0). The wide int6 matrices (`dn_in` 12288, `attn_qkv` 9216) fall to the global-x GEMV
  at 2–3 rows, costing more than the bytes saved. The earlier 44.5 tok/s q6 run was a
  prompt-specific cache effect (Chinese word-list prompt), not a real gain.
  *Fixed along the way:* `gemv_q6` forced the dynamic-shared-memory path for 1–2 rows even when
  the tile exceeded `Q6_SMEM` (96 KB), so `--q6 dn_in` + MTP failed CUDA capture with invalid
  shared memory. It now uses the global-x variant when the tile does not fit, and sets the
  attribute for NT=1/2.
- **More CPU threads.** 10/12/16/20 threads give 14.2/14.7/32.4/33.3 ms of CPU time per token
  (37/37/21/20 tok/s); 8 (the engine's default cap) is the P-core sweet spot on this CPU. The
  extra threads contend, they do not add bandwidth.
- **Smaller VRAM reserve** (320 -> 128 MB): +72 slots, no speed change (44.5 vs 44.5).
- **n-gram drafts**: 70.2% acceptance, 2.30 tokens/round, slower than the MTP head here.
- **MTP2 0 / 0.7**: 48.1 / 46.5 vs 51.0 at the default 0.5.

## Where the time goes

Strict lossless at 41 tok/s: GPU compute 12.7 ms/token, CPU misses 6.5 ms (partly overlapped),
GPU idle waiting on the CPU 4.6 ms. The expert cache holds 1897 of 10240 slots (18.5%) and
hits 87%; the 41 misses/token are memory-bound in the int8/VNNI CPU kernel. MTP amortizes the
dense weights and the q6 `lm_head` over 2.4 tokens per round, which is most of its win.

Roofline: about 2.64 GB of VRAM traffic per strict token (lm_head 0.41, DeltaNet 0.96, QSA
0.27, HC 0.34, routers 0.04, shared 0.12, resident experts 0.49) against 188 GB/s = 14 ms,
so 41 tok/s is ~58% of the raw bandwidth ceiling; the round graph is what recovers most of
the rest.

## Chunked q4 prefill (done)

Qwen4 now uses the Qwen3.6 chunked streaming prefill. Its extra T-row HC/PLE (and, with MTP, MTP
layer input) scratch is carved into the arena's borrowed prefill slots (`QCH=512`), so the
decode expert cache is unchanged. The MTP layer runs over each chunk, which fills its prompt KV
rows and makes the first draft.

| prompt | prefill | TTFT | note |
|---|---|---|---|
| 256 tokens, no-MTP | 192 tok/s | 1.33 s | was 6.30 s |
| 256 tokens, MTP | 191–238 tok/s | 1.07–1.34 s | was 6.88 s |

Decode after the chunked prefill: 39–58 tok/s across runs, driven by background load. The
chunked path streams experts for the GEMM without admitting them to the cache, so the first
decode tokens refill it; the quiet repeats reached 55.7/58.2 tok/s (83.7% hit, 2.6 ms CPU),
the loaded ones 39–46. The continuation matched the per-token prefill in the tested case.

## Round graph beyond 32 pairs (fixed) and the MTP chain sweep (2026-12-09)

`route_export_k` (the whole-round graph's GPU routing) used a single 32-bit hit mask and
`ie[32]/cnt[32]/sp[32]` arrays. T=3 (24 pairs) fit; T=5 (40) overflowed -> CUDA misaligned
address. Fixed: four mask words (up to 128 pairs) and 128-entry arrays; the temporary T>3
per-layer fallback is gone. This is what a DFlash 8-token block (T=9) needs.

The same fix let me measure real MTP chain lengths (strict, high priority, loaded desktop):

| chain | tok/s | tokens/round | layers ms/round | lm_head | mtp layer | rollback |
|---|---|---|---|---|---|---|
| 2 | 46.7 | 2.41 | 44.5 | 2.8 | 3.6 | 0.4 |
| 4 | 43.1 | 3.04 | 60.7 | 2.9 | 6.1 | 0.6 |
| 8 | 38.1 | 3.61 | 79.6 | 4.0 | 8.4 | 0.7 |

Longer chains **lose**: the target-layer cost grows with every extra verify row and each extra
draft adds <1 token. The MTP chain beyond 2 is dead; the target's 40 layers dominate the round
(44–80 ms). See `docs/qwen4-perf.svg`.

**Display VRAM:** the dGPU is at **0 MiB** with no engine loaded; the display is on the iGPU.
The 1.06 GB "in use before load" is the CUDA/WDDM context, not freeable display memory. That
lever is a no-op on this laptop.

**Int4 dense:** the q4 dense ran 3.5x slower because `gemm` sent S=3 into the 64-token WMMA
tile. A multi-row int4 GEMV (`gemv_q4_multi`, weights read once for 3–8 rows) is now in. It is
not enabled by default (no quantization in the low-KL path yet).

## Round scheduling wins: deferred pairs, a lighter fence, 6 CPU threads (2026-12-09)

Three measured changes to the MTP round, all token-identical where the math is unchanged:

1. **MOEX_MTP_DEFER=1** (defer every pair at router rank >= 1, i.e. 75% of the CPU pairs, one layer): the CPU-miss
   path leaves the critical path. Measured back to back, 192 tokens, loaded desktop: 62.7 / 62.1 tok/s vs
   56.4 / 49.6 exact (layers 31.4-31.7 vs 36.3-41.8 ms) at the same 76-78% acceptance. Fidelity measured: on two prompts the
   deferred stream diverges from the exact greedy stream at token 22 and token 5, with 75.8% and 79% of tokens
   different (128- and 24-token runs). Both continuations stay coherent and factual ("Spain is Madrid" vs "the
   United States is Washington, D.C."), but this is a different trajectory, not a bitwise-equivalent speedup; with no
   Qwen4 golden logits available here its KL is unmeasured. Use it where output fidelity matters less; the strict
   path is the model's own stream. Deferring *every* rank
   (`MOEX_MTP_DEFER_ALL=1`) is worse (52.4 tok/s): the md work then runs on the same host thread that must service
   the next layer's routing, so the host itself stalls.
2. **Fence cost in route_export_k.** The kernel's block-wide `__threadfence_system()` measured ~0.3 ms/layer on
   WDDM. It is now one system fence in thread 0 after a barrier (the release pattern); tokens are byte-identical.
3. **6 CPU expert threads beat 8** once the pair work is deferred (65.5 vs 64.9 tok/s; layers 29.4 vs 31.6).
   4 threads: 62.9.

Best config measured: **65.5 tok/s**, 2.35 tokens/round, 78.5% acceptance, layers 29.4 ms + lm_head 2.8 + MTP 3.4.
`MOEX_MTP_DEFER=1 MOEX_CPU_THREADS=6`, top-4 build with the round graph.

Expert-cache sizing under deferral (tested, negative): with the CPU pairs deferred it looked plausible to shrink
the cache and let the (overlapped) CPU take more experts. It is worse - 1085 slots 50.2 tok/s, 1381 slots 50.9, vs
1676 slots ~65 - because the deferred work still runs on the host thread that services the next layer, so more
misses stall the host (round tail 20.5 / 18.0 ms vs 7.8). `MOEX_EXTRA_MB=+512` (1971 slots, free 0) collapsed to
9.7 tok/s in this run (VRAM oversubscribed); leave the cache sizing alone.

### Where the round's time goes (nsys, graph node tracing; corrected)

Profiling with `--cuda-graph-trace=node` gives ~1,700 kernels per round. The classes, per round:

| class | ms/round | note |
|---|---:|---|
| int8 dense GEMVs (`gemv_i8_k`) | ~12 | 2.1 GB at ~178 GB/s - at the bandwidth roofline |
| int6 dense + lm_head (`gemv_q6_k`) | ~5.6 | lm_head alone ~2.5-2.8; dn_out/sh_d ~1.2 |
| GPU hit-expert GEMVs (`pairs_*`, `tc_*`) | ~5-8 | the one class with real headroom (24-77 GB/s) |
| deferred-pair wait (`wait_add_k`) | ~1.6 | the remaining CPU exposure at defer=1 |
| DeltaNet recurrence | ~1.6 | |
| HC / PLE / norms / router | ~3-4 | |
| host build + tail (overlapped) | 0.14 + 7.8 | the tail is the deferred CPU work; it overlaps the GPU |

An earlier estimate that the round was dominated by graph-node dispatch was wrong: fusing 240 launches out of the
round (the HC pre chain, bitwise-identical tokens) changed nothing measurable, which puts the per-launch gap at
~2 us. The int8 dense is at ~95% of the measured bandwidth, so it cannot be improved without fewer bytes; the
expert GEMVs run well below bandwidth and are the remaining GPU headroom (~2-4 ms if they reached ~100 GB/s).

Consequence for the goal: with these bytes and 2.35 tokens/round the GPU work is ~27-30 ms, so the design's floor
is ~78-88 tok/s. 100 needs fewer bytes per token (int4 dense measured 60% acceptance - rejected) or more verified
tokens per round, i.e. a drafter that accepts 5-6 of 7 on this quantized target; the public DFlash2 accepts ~2.3-3.3
of 7 here because it was trained on the bf16 model's taps.

### DFlash block breakdown (DF2_TIME) and why it is not the path here

Measured stages of one block forward (top-4 build, 4 drafts, T=5): context update 0.01-0.33 ms, the five block
layers 1.06-2.35 ms each (~5.4 ms total for 245 MB, ~46 GB/s), the 7-row lm_head 4.6 ms (the int6 lm_head at 89 GB/s
for 7 rows), top-k 0.6 ms, selector 0.1 ms. Even replacing the lm_head with the engine's 32k draft head (~4 ms
saved) would not win: with 4 drafts the target's verify rows cost 50.2 ms (vs 35.8 for the MTP chain 4 at the same
T=5) because the weaker drafts route more distinct experts, so the round lands at ~46 tok/s; at T=3 the block is
12.7 ms against the MTP layer's 3.3. The drafter's cost is not its block - it is the verify rows its drafts force.

## Top-2/top-3 and where the round's 40 ms goes (2026-12-09)

Top-2 (very lossy, `MOEX_TOPK=2`): chain 2 - 55.0 tok/s, layers 30.2 ms, 2.02 tokens/round (acceptance fell to 64%),
so it is not faster than top-4; the text degrades ("Mekes", "Bloemaf", phrase repetitions). Chains 4/8 at top-2
collapse (17%/32% acceptance). Lower k cuts the CPU expert work but loses more acceptance than it saves.

A measured budget of the best round (top-4, MTP chain 2, T=3; 47.9 ms/round at 47.8 tok/s in this loaded run):

| term | ms/round | note |
|---|---:|---|
| GPU: dense + attention/DeltaNet/HC + hit experts + graph | 28.2 | weights read once for the 3 rows |
| CPU expert misses, exposed | 12.6 | GPU spins on the host flag per layer |
| lm_head (int6, 3 rows) | 2.6 | |
| MTP layer + head | 3.4 | |
| rollback + pick | 0.3 | |

The round moves ~2.8 GB of weights; at the measured 188 GB/s that is 14.9 ms. The engine therefore runs at about
**one third of the bandwidth roofline**, and the missing two thirds are exposed CPU-miss time plus per-layer latency,
not memory. 100 tok/s with 2.4+ tokens/round needs a ~24 ms round, 1.6x the roofline (~62% of peak bandwidth): the CPU misses
hidden behind the GPU and the per-layer handshake cost gone. That is a scheduling rework of the round (the misses
are on the layer's critical path because layer l+1 needs layer l's complete MoE sum), not a configuration knob.
`docs/qwen4-round-budget.svg` draws this budget.

## DFlash2 block drafter - ported and measured (2026-12-09)

The public Qwen4 DFlash2 drafter (Apache-2.0, Q8_0 GGUF 411 MB) is now in the engine (`MOEX_DFLASH=<gguf>`), after
the reference implementation (Strata's MIT `dflash2.cu/.cpp`): the target's 5 taps (the mean of the 4 HC streams
after layers 19/23/27/31/35) -> fc (10240->2048) -> `enc.output_norm` -> per-layer K/V ring (2064 slots); an 8-row
block (anchor + 7 masks) with the grouped dynamic 2-tap conv (`*_conv_proj` + `*_conv_base`), per-head q/k RMS +
neox rope, attention over the ring and all block keys, and the selector (the target lm_head -> top-16 -> the
rank-256 predecessor/successor walk). The drafter's matrices run int8 + per-row scales on the engine's multi-row
GEMV; the codebooks stay in mapped host memory. Every draft is verified by the target, so the emitted stream is
the target's own greedy stream (checked: "The capital of France is" -> " Paris.", "... Italy is" -> " Rome.").

Measured (128-token prompt, greedy, `MOEX_FAST=0`, high priority, loaded desktop):

| target | drafter | drafts/round | tok/s | tokens/round | accepted/draft | target layers ms | drafter block ms |
|---|---|---|---:|---:|---:|---:|---:|
| top-8 | MTP head (chain 2) | 2 | 42.5-46.7 | 2.39-2.41 | 74-77% | 44.5-48.1 | 3.6-3.8 |
| top-8 | DFlash2 | 4 | 29.1 | 2.77 | 44.1% | 75.5 | 13.3 |
| top-8 | DFlash2 | 7 | 20.4 | 2.83 | 26.1% | 115.5 | 13.8 |
| top-4 | MTP head (chain 2) | 2 | 55.4-60.3 | 2.44 | 77% | 33.9-37.1 | 3.6 |
| top-4 | DFlash2 | 2 | 44.5 | 2.40 | 69.8% | 38.6 | 11.6 |
| top-4 | DFlash2 | 4 | 38.0 | 2.95 | 48.8% | 61.3 | 12.4 |
| top-4 | DFlash2 | 7 | 30.5 | 3.28 | 32.6% | 87.9 | 12.5 |

Per-position acceptance (top-8, n=7): 0 accepted 22%, 1 39%, 2 9%, 3 2%, 4 24%, 5-6 2% each; at n=2 it is 0:8%,
1:42%, 2:50%. So the first draft is right 78-92% depending on the run, the second ~50%, later drafts rarely. On a 32 GB B70 the same drafter takes Q4_K_M from 78.6 to
105-112 tok/s (n=2-4), i.e. nearly 2/2 accepted at n=2.

Why it loses on this box:

- **The verify row is expensive here.** Every extra target row routes its own 4-8 experts; on the 6 GB card the
  misses run on the CPU and sit on the round's critical path. T=3 -> 8 rows: 34-38 -> 88-116 ms per round (top-4 to
  top-8). A round pays only if it verifies more tokens per extra row than the CPU misses cost.
- **The drafter's hidden state drifts.** It was trained on the bf16 target's taps; this engine runs q4 experts +
  int8 KV + int8 dense, so the first draft stays at 92% but the second halves. The model's own MTP head, trained
  for this model, still wins at n=2 (77% at the same T=3).
- **The drafter costs VRAM.** ~310 MB (int8 weights, rings, logits), i.e. ~200 of the 1.67k expert slots; the hit
  rate drops 79 -> 76%, which alone adds ~10-13 ms to a T=3 round. The block itself costs 11.6-13.8 ms/round
  (0.47 GB of drafter + head weights read per block).
- Dropping the context ring entirely drops acceptance to 0% over 63 rounds: the taps and the ring are what make
  the drafts work, and with them only the syntax tokens (". The capital of") are reliable, not the content.

**Consequence:** the best measured decode remains MTP chain 2 with the round graph: **60.3 tok/s at top-4**
(lossy) and **51-58 tok/s at top-8** (strict; 55.7-58.2 quiet). DFlash2 is opt-in (`MOEX_DFLASH`, `MOEX_DFLASH_N`)
and does not beat the MTP head on this machine. The measured per-row costs cap any speculative scheme at ~80-90
tok/s even with a perfect drafter at n=7/top-4, and 100+ would need the per-row verify cost (CPU-miss bound) to
fall about 2x: a 12-16 GB card, or 2.5-3-bit QAT weights. On a 32 GB card the same port is the ~1.4x path.

## Top-k and int4 dense (very-lossy byte cut) — 2026-12-09

`MOEX_TOPK` is now a build define (`-DMOEX_TOPK=4`; default 8). Measured, strict, chain 2,
loaded desktop:

| config | tok/s | tokens/round | layers ms/round | CPU misses |
|---|---|---|---|---|
| top-8, int8 dense | 46.7 | 2.41 | 44.5 | 8.0 ms |
| **top-4, int8 dense** | **60.3** | 2.45 | **33.9** | 4.3 ms |
| top-4, int4 dense | 56.6 | 2.26 | 33.5 | 6.1 ms |

- Top-4 is a real **+29%** (fewer expert misses + layer time); quality degrades: the output is
  still coherent capitals prose but with factual errors ("former yugoslavia").
- **The int4 dense adds nothing**: layers 33.9 → 33.5; acceptance 2.45 → 2.26; net -6%. The 40
  layers at T=3 cost ~34 ms, of which dense bytes are only ~10 ms; attention/DeltaNet/launch and
  the CPU path are the rest. The multi-row int4 kernel works; the dense is not the wall.
- Consequence: 100 tok/s cannot come from further quantization. With the top-4 layer time
  (~34 ms at T=3, ~45 ms at T=5), it needs **more tokens per round**: the DFlash2 block's 5.5
  verified tokens/round at T=5 gives ~5.5 / 0.050 s ≈ **110 tok/s** — the drafter port runs (see below) but the verify economics on this card do not support it.

## Next

- **Warm the expert cache after a chunked prefill** (admit the prompt's most-used experts into
  the freed prefill slots) so the first decode tokens are not cold.
- **Re-measure on a quiet machine.** The video/tabs load moves the same config by 5–30%.
- **A Qwen4 draft rank.** `DRAFT_RANK` is Qwen3.6's vocabulary ranking; regenerate it for the
  248k Qwen4 vocabulary (draft-only, zero quality risk).
- **CPU affinity** to the P-cores (8 logical) if Windows still schedules the pool on E-cores.
- **On a 12-16 GB card** the DFlash2 port is ready (`MOEX_DFLASH=<gguf>`, `MOEX_DFLASH_N=3..4`); a drafter distilled
  on this engine's quantized taps is the other way to recover its acceptance at n=2-3.

## Reproduce

Run from the workspace root (the folder holding `repo/` and `models/`); `$P` is the
256-token prompt from the run table.

```powershell
$env:MOEX_FAST="0"; $P = (Get-Content .\models\q4_256.ids) -join ","

# strict lossless baseline
.\repo\build\moex.exe --model .\models\q4-moex --ids $P --n 256 --ctx 2048

# best lossless: native MTP + round graph + high priority
$env:MOEX_PRIORITY="high"
.\repo\build\moex.exe --model .\models\q4-moex-mtp --mtp --ids $P --n 256 --ctx 2048
```

`--no-mtp` on the MTP container is the control. `MOEX_MTP2`, `MOEX_NGRAM`, `MOEX_CPU_THREADS`,
`MOEX_RESERVE_MB` are the tuning knobs tried above; leave them at their defaults.

Raw logs: `models/E*.log`, `models/H*.log`, `models/L*.log` (not committed; decode stats are
stderr, token ids stdout — `repo/tools/toktool.exe <tokenizer.json> dec` prints them as text).
