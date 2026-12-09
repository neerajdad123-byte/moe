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

## DFlash2 — the low-KL path to 100+ (research + plan)

The Qwen4 DFlash2 drafter is public: **Apache-2.0** weights (`RadixArk/Qwen4-35B-A3B-Dflash2`,
Q8_0 GGUF 411 MB) with an **MIT** CUDA implementation in the Strata PR (`dflash2.cu/.cpp/.hpp`,
draft policy, packer). Architecture (Qwen4 variant): 5 layers, hidden 2048, 16 heads / 2 KV,
FFN 6144, **block of 8 (anchor + 7 masks)**, 5 target taps = the **mean of the 4 HC streams
after layers 19/23/27/31/35**, tap→fc(10240→2048)→per-layer K/V ring, selector top-16, **n=3–4
draft length optimal** on a 256-expert top-8 MoE, all drafts verified (output exact).

Evidence: on a 32 GB B70, Q4_K_M goes 78.6 plain → **105–112 tok/s** with DFlash2 n=2–4; on
RTX 3090 sm_86, +15.5% code / +5.6% rename / +3.1% refactor over MTP at draft 4 (prose -4.6%).

Plan for moex: capture the 5 taps per accepted row in `pre_layer_q4`; the drafter's context
ring; the 8-row block; the selector; draft n=4; target verify T=5 (the fixed round graph);
~0.8 GB VRAM for the Q8 drafter + ring, which costs expert slots on the 6 GB card. Expected on
the 4050: ~80 tok/s with DFlash2 alone, ~95–100 with the multi-row int4 dense (measured KL
still pending). The 100 on this 6 GB laptop is at the edge; a 12–16 GB card or 2.5–3-bit QAT
weights is the comfortable path.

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
  verified tokens/round at T=5 gives ~5.5 / 0.050 s ≈ **110 tok/s** — the port is the 100 path.

## Next

- **Port the DFlash2 drafter** (the model, the taps, the block, the selector, the n=4 verify).
- **Warm the expert cache after a chunked prefill** (admit the prompt's most-used experts into
  the freed prefill slots) so the first decode tokens are not cold.
- **Re-measure on a quiet machine.** The video/tabs load moves the same config by 5–30%.
- **A Qwen4 draft rank.** `DRAFT_RANK` is Qwen3.6's vocabulary ranking; regenerate it for the
  248k Qwen4 vocabulary (draft-only, zero quality risk).
- **CPU affinity** to the P-cores (8 logical) if Windows still schedules the pool on E-cores.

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
