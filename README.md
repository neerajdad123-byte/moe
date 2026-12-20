# moex — Qwen4 branch

Qwen4-35B-A3B converted to moex's int4-gs64 quant and run by this engine. The engine support is
**under development / not deployed yet**; `main` is untouched.

**The converted quant is published:** [Neeraj651498/qwen4-35b-a3b-moex-i4-gs64](https://huggingface.co/Neeraj651498/qwen4-35b-a3b-moex-i4-gs64) —
36.4 GB, 51 files, MTP included. Download it and run; no conversion.

## Results

Real runs, strict lossless (`MOEX_FAST=0`), greedy, 256-token English prompt.
Test box: RTX 4050 Laptop (**6 GB VRAM**), i7-13650HX (20 threads), **24 GB RAM**.
Container 34 GB; 18.6 GB of experts locked in RAM; ~1.6–1.8k int4 experts cached in VRAM (~2.9–3.1 GB);
2048-token context cap.

| | |
|---|---|
| decode, no MTP | ~41 tok/s |
| decode, MTP + q4 round graph | **51–58 tok/s** |
| decode, MTP + deferred pairs (`MOEX_MTP_DEFER=1`, top-4; different-but-coherent trajectory) | **62–65 tok/s** |
| draft acceptance | 75–83% (~2.4 tokens/round) |
| TTFT, 256-token prompt | ~1.1 s |

A video player and ~20 browser tabs were open during these runs; the same config moved between 39 and
58 tok/s. These are a floor, not a maximum — re-measure on a quiet machine. Anyone can update this
table with their own numbers: PR to this branch.

### DFlash2 block drafter (ported, measured)

The public Qwen4 DFlash2 8-token block drafter is ported (`MOEX_DFLASH=<drafter.gguf>`), with every draft verified by
the target. On this 6 GB laptop it does **not** beat the model's own MTP head: the drafter block costs 12-14 ms/round,
its ~310 MB displaces ~200 expert slots, and each extra verify row costs 5-9 ms of CPU expert misses. Measured
30-44 tok/s against 60.3 for MTP chain 2 at top-4. On a 32 GB card the same drafter takes Q4_K_M from 78.6 to
105-112 tok/s. Full tables and the per-position acceptance breakdown: [docs/qwen4-mtp.md](docs/qwen4-mtp.md).

## Run it

### Use the published quant (no conversion)

```powershell
pip install -U huggingface_hub
hf download Neeraj651498/qwen4-35b-a3b-moex-i4-gs64 --local-dir qwen4-moex
cd qwen4-moex
.\run.ps1
```

`run.ps1` sets `MOEX_PRIORITY=high`, `MOEX_FAST=0` and starts `chat --mtp --ctx 2048 --load`. Use
`--no-mtp` if RAM is tight.

### Or convert the GGUF yourself

Prebuilt engine (no build): [`dist/moex.exe`](dist/moex.exe) — Windows x64, NVIDIA driver only, unsigned
(SmartScreen: More info → Run anyway). Linux: build from source.

1. Download the **Qwen4-35B-A3B Q4_K_M GGUF** (3 shards) and `mtp-Qwen4-35B-A3B-Q4_0.gguf`; keep the MTP
   file next to the first shard.
2. Convert once (34 GB, a few minutes):
   ```powershell
   .\moex.exe import .\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --out .\q4-moex-mtp
   ```
3. Chat:
   ```powershell
   $env:MOEX_PRIORITY="high"; $env:MOEX_FAST="0"
   .\moex.exe chat --model .\q4-moex-mtp --mtp --ctx 2048 --load
   ```

For the fastest decode measured on a 6 GB card, build with `MOEX_TOPK=4` and run with the deferred-pair mode. It is
**approximate**: 75% of the CPU expert contributions are applied one layer late, and it measurably changes the output
trajectory (76-79% of greedy tokens differ on two test prompts, while the text stays coherent). Use the strict
command above when output fidelity matters.

```powershell
$env:MOEX_MTP_DEFER="1"; $env:MOEX_CPU_THREADS="6"
.\moex.exe chat --model .\q4-moex-mtp --mtp --ctx 2048 --load
```

That measured 65.5-66.1 tok/s (2.35 tokens/round, coherent text); the strict default is 51-58 tok/s.
Tuning log, profiling and caveats: [`docs/qwen4-mtp.md`](docs/qwen4-mtp.md).

### Longer context: QSA (no MTP yet)

Qwen4's sparse attention (QSA) is implemented for decode and prefill: each token attends to the 512 blocks of 4 cells
with the highest indexer score plus its own open block, as llama.cpp's `qwen4exp`. It turns on by itself when `--ctx`
is above 2048 **and MTP is off**; with MTP, the context stays clamped to 2048 for now. Below 2049 cells every block is
selected, so the output is the dense path's.

```powershell
$env:MOEX_FAST="0"
.\moex.exe serve --model .\q4-moex-mtp --no-mtp --ctx 65536
```

Measured on an RTX 4050 Laptop 6 GB with **16 GB RAM** (low-RAM mode: experts partly read from the SSD), `MOEX_FAST=0`,
no MTP, a 128-token decode after the prompt:

| context | KV cache | expert slots | prefill | decode |
|---|---|---|---|---|
| 1,500 (`--ctx 2048`, dense) | 20 MB | 1,699 | 110 tok/s | 29.2 tok/s |
| 4,000 | 45 MB | 1,636 | 164 tok/s | 28.2 tok/s |
| 8,000 | 84 MB | 1,611 | 164 tok/s | 27.3 tok/s |
| 16,000 | 164 MB | 1,562 | 168 tok/s | 26.6 tok/s |
| 32,000 | 322 MB | 1,486 | 156 tok/s | 25.4 tok/s |
| 64,000 | 640 MB | 1,286 | 149 tok/s | 24.8 tok/s |

QSA's own buffers take ~50 MB (~3 MB per attention layer plus ~20 MB shared); the KV cache grows ~10 MB per 1,000
tokens. Three needles at 5 %, 50 % and 92 % of a 36,546-token prompt (`--ctx 65536`) were all retrieved.
Debug: `MOEX_QSA_DENSE=1` attends to every cell through the same kernels, `MOEX_QSA_DUMP=file` writes the pooled
indexer keys and `MOEX_QSA_SELDUMP=file MOEX_QSA_SELPOS=p1,p2` the selected blocks after a prompt.
