# moex — Qwen4 branch

Qwen4-35B-A3B support for moex. **Under development / not deployed yet** — `main` is untouched.

## Results

Real runs, strict lossless (`MOEX_FAST=0`), greedy, 256-token English prompt.
Test box: RTX 4050 Laptop (**6 GB VRAM**), i7-13650HX (20 threads), **24 GB RAM**.
Container 34 GB; 18.6 GB of experts locked in RAM; ~1.6–1.8k int4 experts cached in VRAM (~2.9–3.1 GB);
2048-token context cap.

| | |
|---|---|
| decode, no MTP | ~41 tok/s |
| decode, MTP + q4 round graph | **51–58 tok/s** |
| draft acceptance | 75–83% (~2.4 tokens/round) |
| TTFT, 256-token prompt | ~1.1 s |

A video player and ~20 browser tabs were open during these runs; the same config moved between 39 and
58 tok/s. These are a floor, not a maximum — re-measure on a quiet machine. Anyone can update this
table with their own numbers: PR to this branch.

## Run it

Prebuilt (no build): [`dist/moex.exe`](dist/moex.exe) — Windows x64, NVIDIA driver only, unsigned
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

Use `--no-mtp` if RAM is tight.

A pre-converted, no-import container is coming up (no date). Until then, download the GGUF and convert it
yourself as above. Tuning log and caveats: [`docs/qwen4-mtp.md`](docs/qwen4-mtp.md).
