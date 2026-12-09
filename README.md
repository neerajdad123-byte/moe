<div align="center">

# moex

**Run Qwen3.6-35B-A3B at 68 tokens/s on a 6 GB laptop GPU.**<br>
A 35-billion-parameter model, ~1.9x faster than tuned llama.cpp and ik_llama.cpp, with nothing to install but the NVIDIA driver.<br>
<sub>moex with multi-token prediction (its default) vs llama.cpp / ik_llama.cpp without speculative decoding.</sub>

[![Release](https://img.shields.io/github/v/release/neerajdad123-byte/moe?label=download&color=2a78d6)](https://github.com/neerajdad123-byte/moe/releases/latest)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-555)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX%2020%2B%20%C2%B7%206%20GB%2B-76b900)
[![License](https://img.shields.io/badge/license-MIT-555)](LICENSE)

<img src="docs/speed.svg" alt="Decode speed at 1K-token prompts: moex 67.8 tokens/s with multi-token prediction vs ik_llama.cpp 36.0 and llama.cpp 33.3 tokens/s (both hand-tuned, no speculative decoding), 1.9x faster" width="760">

<img src="docs/demo.gif" alt="moex chat in a terminal answering three messages in real time: an HTML explanation at 77.8 tokens/s, a leg-stretching routine of 1,204 tokens at 78.3 tokens/s, and a short reply at 68.6 tokens/s, on an RTX 4050 Laptop 6 GB" width="760"><br>
<sub>Real time, RTX 4050 Laptop 6 GB, v0.2.0: <code>moex chat</code> at 68-78 tokens/s.</sub>

</div>

## What's new: prompt checkpoints, FlashAttention-2 prefill, 2048-token chunks, TurboQuant KV

Four changes on top of moex v0.2.0 (`8148499`), measured on an RTX 5050 Laptop 8 GB, Core 7 240H, 32 GB RAM, with
Qwen3.6-35B-A3B **UD-Q4_K_XL** imported via `moex import`. They are mainly for long prompts and agent use, where a
client resends a slightly different history every turn.

| Change | What it does | Impact (measured) |
|---|---|---|
| **Prompt checkpoints** (`src/session.h`, `src/moex.cu`) | The DeltaNet state can't be rewound, so a changed history (a client re-tokenizing a reply, an edited message, a regenerate) used to re-read the whole prompt. A checkpoint is a host-RAM copy of that state (63 MB). One is saved every `MOEX_CKPT_EVERY` prompt tokens (default 8192), plus one where the reply's turn starts (the last `<\|im_start\|>`) when the turn added 256+ tokens. On a mismatch, the latest checkpoint inside the unchanged prefix is restored. K/V rows need no copy. `MOEX_CKPT=N` keeps N (default 4, 0 = off). | 21.8k-token chat. Edited history: **18.7 s → 0.63 s** to first token (re-reads 77 tokens). Regenerate: **18.6 s → 0.28 s**. A turn adding 256+ tokens pays ~0.14 s more to first token for its checkpoint; shorter turns (and `moex bench`) are unchanged. |
| **FlashAttention-2 prefill kernel** (`attn_fa_k` in `src/kernels.cuh`) | `mma.sync` m16n8k16 kernel. Each K/V tile of 64 keys is shared by 16 tokens × 8 query heads, instead of 4 tokens in `attn_prefill_k`. K/V stay int8 in shared memory and are widened to fp16 in registers. S and O live in registers. Checked against an fp64 reference in `tests/test_fa.cu`. `MOEX_FA=0` = the old kernel (int8 KV only, see below). **Needs compute capability 8.0+ (RTX 30 / 40 / 50)**: on RTX 20 moex keeps `attn_prefill_k`. | Attention **2.4–2.5× faster** (6.7 → ~16 TFLOPS) at 0–260k context on the RTX 5050 (sm_120); 2.8–3× on an RTX 4050 (sm_89), also measured on an RTX 4050 (sm_89). 252k-token prompt: **~21 min → ~9 min**. |
| **Prefill chunk 1024 → 2048** (`MOEX_CH`, compile time) | Each expert streamed over PCIe during a prompt serves 2× more tokens. | 21.8k-token prompt: **26.4 s → 19.8 s (~1,100 tok/s)**, with FlashAttention. 4096 measured slower. |
| **TurboQuant KV cache (experimental, opt-in)** (`MOEX_KV=turbo`) | K 4-bit / V 3-bit, as llama.cpp's turbo4 / turbo3. Each 128-value half-row is rotated with a sign-randomized Walsh-Hadamard transform and quantized to Lloyd-Max centroids. Queries get the same rotation, and the output is rotated back before the gate. 240 bytes per (kv head, position) instead of 520. The freed VRAM becomes expert slots automatically. | KV **−54%**. At 262k context: expert slots **1,060 → 1,939 (+83%)**, decode 53/54 → 57/62 tok/s. At 90k: +14% slots, decode unchanged within noise. Accuracy cost depends on the setup: on an RTX 4050 with i4_gs64 weights, `--check` mean KL went from 3.6e-3 (int8) to 1.2e-2 and top-1 agreement from 100% to 97%. Long-context quality (100k+) is not validated yet. |

Decode with a 21.8k-token prompt is ~57–62 tok/s, vs ~47–49 for the best tuned llama.cpp setup on the same machine.

Worth knowing:
- **FlashAttention needs sm_80+.** The release fatbin still targets RTX 20 (sm_75): there `fa_mma` compiles to a trap that
  is never reached. `fa_supported()` checks the compute capability at run time and keeps `attn_prefill_k` for int8 KV.
  With `MOEX_KV=turbo` on RTX 20, prompts fall back to the per-token decode kernel, which is much slower. Use int8 KV on
  those cards.
- **`MOEX_FA=0` does not turn FlashAttention off with `MOEX_KV=turbo`.** `attn_prefill_k` reads int8 KV only, so turbo
  prompts always take `attn_fa_k` (or the per-token kernel before sm_80).
- **Turbo KV costs some prefill at long context.** Per 2048-token chunk at 260k: 469 → 537 ms (+15%) on an RTX 4050,
  548 → 565 ms (+3%) on the RTX 5050. That trades against the expert slots it frees.
- **Prompt checkpoints use host RAM**: about 63 MB each, 4 kept by default (`MOEX_CKPT=0` turns them off).

New tests and switches:
- `tests/test_fa.cu` (built by `build.bat` / `build.sh`) checks the FlashAttention kernel against fp64, the turbo
  paths against each other, and times both kernels.
- `tools/test_ckpt.py [exe] [model]` starts `moex serve` itself (`MOEX_DETERMINISTIC=1`). It checks that a changed
  history restored from a checkpoint, a regenerate, and two full re-reads give identical greedy tokens, and that the
  checkpoint paths reach their first token in under half the re-read's time. The question asks to copy lines from the
  start of a ~10k-token prompt. A free-form answer would not do: moex does not reproduce a full re-read bit for bit
  (CPU vs GPU expert placement moves with the cache), so late near-ties flip between any two runs, re-read or not.
- `MOEX_FA=0`, `MOEX_KV=turbo`, `MOEX_CKPT`, `MOEX_CKPT_EVERY`.
- On Windows, set `MOEX_CUDA_FREE=1` if loading runs out of VRAM. The NVML free count can exceed what CUDA can
  allocate under WDDM.

## Qwen4-35B-A3B — experimental, on this branch

**Qwen4 support is under active development on `feat/qwen4-native`. `main` is deliberately unchanged.**
Expect rough edges and a changing container/CLI. It is native support (no runtime GGUF requant): int4 gs64
experts, int8 dense (with `dn_out`/`sh_d`/`lm_head` int6), the IQ4_NL PLE table, the MTP head, chunked
streaming prefill and a whole-round CUDA graph. The new path currently caps context at **2048** tokens.

### Current best results (strict lossless, `MOEX_FAST=0`)

RTX 4050 Laptop 6 GB / i7-13650HX / 24 GB RAM, greedy, 256-token English prompt:

| configuration | decode | MTP acceptance | TTFT |
|---|---|---|---|
| `--mtp`, `MOEX_PRIORITY=high` | **51–58 tok/s** | 75–83%, ~2.4 tokens/round | ~1.1 s |
| no MTP | ~41 tok/s | — | ~1.3 s |

These were measured with a video player and many browser tabs running; the same config ranged 39–58 tok/s.
Treat them as a floor, **not a maximum**. This table is community-editable: open a PR to this branch with your
GPU, RAM, flags and median (the run format and full observations are in [`docs/qwen4-mtp.md`](docs/qwen4-mtp.md)).

### Use it now (prebuilt binary, no build)

1. Download [`dist/moex.exe`](dist/moex.exe) — Windows x64, built from this branch, NVIDIA driver only
   (unsigned; SmartScreen may need *More info → Run anyway*). Linux: build from source below.
2. Download the **Qwen4-35B-A3B Q4_K_M GGUF** (3 shards) and the `mtp-Qwen4-35B-A3B-Q4_0.gguf` head; keep the
   MTP file next to the first shard.
3. Convert once (~34 GB, a few minutes) — this is the current path; **a pre-converted container is coming up**:
   ```powershell
   .\moex.exe import .\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --out .\q4-moex-mtp
   ```
   It auto-loads the sibling shards and the MTP head, and extracts the 11 GB PLE table.
4. Run:
   ```powershell
   $env:MOEX_PRIORITY="high"; $env:MOEX_FAST="0"
   .\moex.exe chat --model .\q4-moex-mtp --mtp --ctx 2048 --load
   ```
   Use `--no-mtp` if RAM is tight (the draft needs the extra layer-40 experts).

**A pre-converted, no-import container is coming up** (no date yet). Until then, download the GGUF and convert
it yourself with `moex import`, as above. Details and the tuning log: [`docs/qwen4-mtp.md`](docs/qwen4-mtp.md).

## Get started in 3 steps

You need: Windows 10/11, an NVIDIA RTX 20 series or newer GPU with 6 GB+ VRAM, NVIDIA driver 580 or newer (older
driver? use the CUDA 12 build, see below), 22 GB of free disk and ideally 24 GB of RAM (16 GB works, more slowly).
No CUDA toolkit, no Python.

**1. Install moex.** Pick one:

- **Installer (recommended): `moex` works in every terminal, from any folder.** In PowerShell:

  ```powershell
  irm https://raw.githubusercontent.com/neerajdad123-byte/moe/main/install.ps1 | iex
  ```

  It puts `moex` (~20 MB) in `%LOCALAPPDATA%\Programs\moex` and on your PATH, no admin rights needed. Open a **new**
  terminal afterwards. Run the same line again to update.

- **Zip:** download [`moex-windows-x64.zip`](https://github.com/neerajdad123-byte/moe/releases/latest), unzip it
  anywhere, and open a terminal in that folder. There, PowerShell needs `.\` in front: `.\moex download`,
  `.\moex chat`. To use plain `moex` from anywhere later, run `.\moex install` once. On a driver older than 580
  (check with `nvidia-smi`), take `moex-windows-x64-cuda12.zip` instead (the installer does this by itself).

- **Linux (x86-64, new; from the next release on):** `curl -fsSL https://raw.githubusercontent.com/neerajdad123-byte/moe/main/install.sh | sh`
  puts moex in `~/.local/share/moex` and links `~/.local/bin/moex` to it, no sudo. Or by hand: download
  `moex-linux-x64.tar.gz` (driver 580+) or `moex-linux-x64-cuda12.tar.gz` (driver 570+) from the
  [releases](https://github.com/neerajdad123-byte/moe/releases/latest), then
  `tar -xzf moex-linux-x64.tar.gz && cd moex && ./moex download && ./moex chat --load`. Needs only the NVIDIA driver
  (no CUDA toolkit) and glibc 2.35+ (Ubuntu 22.04 or newer). Until a release has the tarball: build from source
  (below). Tested under WSL2 (Ubuntu 24.04) on the RTX 4050 laptop, not yet on a native Linux install.

**2. Download the model.** In any terminal:

```bat
moex download
```

This fetches the model (22 GB, from Hugging Face) and the MTP head (0.5 GB, see `--no-mtp`) into `models\` next to
`moex.exe`. It resumes where it left off: if your connection drops, run it again.

**3. Chat.**

```bat
moex chat --load
```

```text
[before load] RAM 18.8 GB free of 25.5 GB | VRAM 5.3 GB free of 6.4 GB
[load] 1496 most-used experts preloaded into VRAM
[after load] RAM 0.3 GB free of 25.5 GB | VRAM 0.3 GB free of 6.4 GB  (by design: free VRAM became expert slots, RAM holds the experts)

Now the stage is yours.

> Explain in 3 sentences why the sky is blue.
Sunlight reaches Earth's atmosphere and is scattered in all directions by the gases and particles in the air. Blue
light is scattered more than other colors because it travels in shorter, smaller waves. This phenomenon, known as
Rayleigh scattering, is why we see a blue sky most of the time.
[60 tokens, 44.5 tok/s, first token 0.43 s, context 84]
```

`--load` takes about 30 seconds, then every reply runs at full speed. Without it the prompt appears in ~7 seconds, but
the first replies are slower while the model finishes loading into RAM. RAM and VRAM look full after loading on
purpose: free VRAM becomes expert cache, and the experts stay in RAM so the CPU never waits on the disk.

<details>
<summary><b>Other ways to get the model</b></summary>

The model is [Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64](https://huggingface.co/Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64)
on Hugging Face. You can also download it with the Hugging Face CLI, or file by file from the website, into any folder:

```bat
hf download Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64 --local-dir D:\models\qwen36
moex chat --load --model D:\models\qwen36
```

`--model DIR` (or the `MOEX_MODEL` environment variable) tells moex where the model is. `moex download --model DIR`
downloads to that folder instead.

</details>

## Commands

| Command | What it does |
|---|---|
| `moex download` | download or resume the model |
| `moex chat` | chat in the terminal |
| `moex serve` | OpenAI-compatible API for other apps |
| `moex bench` | measure speed on your PC (~2-4 min, one model load): MTP off, MTP on and --fast tok/s, your PC's specs, a line to share |
| `moex import FILE.gguf` | convert a Qwen3.5/3.6-35B-A3B GGUF you already have (or a finetune of it) to run it, see below |
| `moex install` | put moex on your PATH (for zip users) |
| `moex help`, `-h`, `--help` | all commands and options |
| `moex --version`, `-v` | the version |

Uninstall: delete `%LOCALAPPDATA%\Programs\moex` (and your model folder), and remove that folder from your PATH
(Windows search: "Edit environment variables for your account").

## Chat options

Type a message and press Enter. `/reset` starts a new conversation, `/exit` quits. Speed is shown after every reply.

| Option | What it does |
|---|---|
| `--load` | preload your most-used experts into VRAM and all experts into RAM before the prompt |
| `--no-mtp` | turn off multi-token prediction (the model drafts the next tokens and checks them in one pass: 20-35% faster on the test laptop, on by default when your RAM holds every expert) |
| `--fast` | 2-9% faster, slightly approximate: the least important CPU experts finish one layer late (mean KL 3.1e-3 instead of 2.6e-3, see Accuracy). Off by default |
| `--system "You are ..."` | system prompt |
| `--think` | let the model reason step by step before it answers |
| `--temp 0.7 --top-p 0.8 --top-k 20` | sampling (these are the defaults; `--temp 0` always picks the likeliest token) |
| `--seed N` | the same answer every time for the same input |
| `--ctx 8192` | context length in tokens; long contexts work (26,500 tested), each 1,000 tokens costs ~10 MB of VRAM |
| `--model DIR` | model folder (default: `models\` next to `moex.exe`) |

## Use a GGUF you already have

Already downloaded a GGUF for llama.cpp, LM Studio or Ollama? Convert it once, then run it like the default model:

```bat
moex import C:\models\Qwen3.6-35B-A3B-Q4_K_M.gguf
moex chat --model C:\models\Qwen3.6-35B-A3B-Q4_K_M-moex
```

- **Which files:** any GGUF of **Qwen3.5-35B-A3B / Qwen3.6-35B-A3B** and their finetunes (llama.cpp architecture
  `qwen35moe`). Other models are refused with the reason.

| Model (GGUF) | Status |
|---|---|
| Qwen3.6-35B-A3B (ggml-org, Unsloth, bartowski, LM Studio, ...) | tested: ggml-org Q4_K_M imported and checked against llama.cpp |
| Ornith-1.5-35B-A3B | tested: Q4_K_M with its MTP layer, checked against llama.cpp, 68.8 tok/s |
| Qwen3.5-35B-A3B, Qwen3.8-35B-A3B-Distill, Tiel-Coder, Cyber-Tiel-Coder, Qwopus3.6-Coder, Holo-3.1, Qwen-AgentWorld, uncensored / abliterated builds (HauhauCS, huihui, Genesis-Hermes, APEX) | same architecture and quant types (file headers checked), not run yet |
| MiniCPM-V-4.7-35B-A3B | not supported (different vocabulary) |

- **Which quants:** Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, Q4_0/1, Q5_0/1, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, MXFP4, BF16,
  F16 (any mix, e.g. Unsloth's UD files). Not IQ2 / IQ1.
- **Disk and time:** a ~24 GB folder next to the GGUF (`--out DIR` to choose), ~2-5 minutes. The GGUF is not
  changed or needed afterwards.
- **Accuracy:** Q4_K experts are carried over bit for bit; moex runs them in its own format (a scale and a zero point
  per 32 weights). Other quant types are refit to 4 bits. Against llama.cpp running the same file (`--check` on
  prose / code / agent text, mean KL and top-1 agreement): Qwen3.6 Q4_K_M 0.005 / 0.0003 / 0.005, 97-99%; Ornith-1.5
  Q4_K_M 0.009 / 0.003 / 0.031, 92-100% (its 6-bit layers become 4-bit in moex).
- **Speed:** these experts take 2.8% more memory than the default model's: Ornith-1.5 ran at 68.8 tok/s with MTP
  on the test laptop (default model 73.4 in the same run).
- **MTP:** files with the MTP layer (`-MTP` in the name, `nextn` in llama.cpp) keep it; files without run without
  multi-token prediction.
- **Chat format:** the GGUF's own chat template is kept and honored (Qwen's, Unsloth's and Ornith's variants are
  checked token for token). A template moex does not know (e.g. Tiel-Coder's) falls back to Qwen3.6's format.

## Use it from other apps

```bat
moex serve --load
```

This starts an API at `http://127.0.0.1:8765/v1` that speaks both OpenAI's and Anthropic's formats, and prints how to
use it. Point any OpenAI-compatible app at it (Open WebUI, editor plugins, agents, the `openai` Python package, ...):
model `qwen3.6-35b-a3b`, any API key. Apps built for Anthropic's API use the base URL `http://127.0.0.1:8765`.

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | chat, streaming with `"stream": true`, tool calling (`tools` in, `tool_calls` out) |
| `POST /v1/messages` | Anthropic Messages API: system, tools (`tool_use` / `tool_result`), thinking, streaming |
| `POST /v1/messages/count_tokens` | prompt size in tokens (Anthropic format) |
| `POST /v1/completions` | raw text completion without the chat template (editor autocomplete) |
| `GET /v1/models` | the model id |
| `GET /api` | what the server offers, with examples (open it in a browser) |
| `GET /health` | `{"status":"ok"}` |

**Coding agents and tools:** tool calls are parsed from the model's own format and returned in each API's standard
form, with argument types taken from your tool's JSON schema. Prompts are built exactly as Qwen3.6's official chat
template builds them (checked token for token by [`tools/check_template.py`](tools/check_template.py)), and the
official `openai` and `anthropic` Python SDKs run a full call -> result -> answer loop
([`tools/test_tools.py`](tools/test_tools.py)). Agents send long system prompts and tool lists, so give them room:
`moex serve --load --ctx 32768` (each 1,000 tokens of context costs ~10 MB of VRAM).

From PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8765/v1/chat/completions -Method Post -ContentType application/json -Body '{"model":"qwen3.6-35b-a3b","messages":[{"role":"user","content":"Hello!"}]}'
```

From Python (`pip install openai`):

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="none")
for chunk in client.chat.completions.create(model="qwen3.6-35b-a3b", stream=True,
                                            messages=[{"role": "user", "content": "Hello!"}]):
    print(chunk.choices[0].delta.content or "", end="")
```

Supported: streaming (with `stream_options.include_usage`), `temperature`, `top_p`, `top_k`, `seed`, `stop`,
`max_tokens` (default: until the reply ends or the context is full), `tools`, `tool_choice: "none"`. Not supported:
`n` > 1, `logprobs`, enforced JSON output (`response_format`). Thinking: `moex serve --think`
turns it on for every request; a request can still choose with `chat_template_kwargs.enable_thinking` or
`reasoning_effort` (`"none"` = off). The thinking arrives as `reasoning_content` and the answer as `content`, so Open WebUI
and other apps show it as a separate thinking section. Apps that resend the whole conversation each turn only pay for
the new message.
It listens on your machine only; `--host 0.0.0.0 --port N` changes that (there is no API key, so only on networks you
trust). Web pages can't use it unless they are served from localhost: a site you visit can't send your model
requests or read its replies. To let a web app on another address call moex, start it with `--allow-origin URL`.

## Speed

| engine | decode 1K | decode 8K | prompt reading 1K | prompt reading 8K | VRAM |
|---|---|---|---|---|---|
| **moex** (default) | **67.8** | **64.5** | **733** | **764** | 5.6 GB |
| **moex --fast** | **69.2** | **67.5** | 725 | 765 | 5.6 GB |
| ik_llama.cpp 565f08d1, hand-tuned | 36.0 | 35.1 | 333 | 336 | 5.9 GB |
| llama.cpp b11756, hand-tuned | 33.3 | 32.8 | 202 | 189 | 5.9 GB |

Tokens per second. moex vs the fastest llama engine: decode **1.8-1.9x**, prompt reading **2.2-2.3x**. moex's decode
numbers use its default multi-token prediction (Qwen3.6's own draft head; without it, ~57 tok/s on short prompts);
the llama engines run without speculative decoding.

- Same laptop for all (RTX 4050 Laptop 6 GB, i7-13650HX, 24 GB DDR5), each engine as its own OpenAI-compatible server,
  the same prompts sent as the same token ids (4 of 1,030 tokens and 2 of 8,030), 128 output tokens, greedy, one
  client timing all of them the same way.
- The llama engines run the official ggml-org Q4_K_M GGUF, with the fastest flags found for this card
  (`--n-cpu-moe`, threads, batch sizes, flash attention). moex runs with no flags: it picks threads and cache size itself.
- Exact commands, every flag tried and the RAM numbers: [BENCH_COMPARE.md](BENCH_COMPARE.md). Every measurement is
  logged in [PLAN.md](PLAN.md).
- Short everyday prompts: ~78 tokens/s greedy (`--fast`: 82-85); `moex bench`, which samples at temperature 0.7 like
  `moex chat`, prints ~72 (`--fast` ~75, no MTP ~60). First token after Enter: under 1 s for short prompts.

**A bigger GPU makes it faster, automatically.** moex turns all free VRAM into expert cache. A 6 GB card holds ~2,050
of the 10,240 experts (20%), an 8 GB card ~2,700 (26%), a 12 GB card about half, and a 24 GB card all of them. Every
expert in VRAM is one the CPU doesn't have to compute. Tested on a laptop that runs its display on the integrated GPU
(the default on most laptops); not yet in the "GPU only" display mode some laptops offer.

**Tested machines** (v0.1.1, `moex chat`; v0.2.0 numbers welcome, see below):

| GPU | CPU | RAM | decode |
|---|---|---|---|
| RTX 4050 Laptop, 6 GB | i7-13650HX | 24 GB | ~46 tokens/s |
| RTX 4060 Laptop, 8 GB | i7-13th gen HX | 24 GB | ~60 tokens/s |

Ran it on something else? Run `moex bench` (3 everyday questions per setting, ~2-4 minutes) and paste the line it prints into a
[benchmark report](https://github.com/neerajdad123-byte/moe/issues/new?template=benchmark.yml).

## How it works

<div align="center">
<img src="docs/how.svg" alt="How moex runs one layer: the router picks 8 of 256 experts; cached ones run on the GPU while missing ones run on the CPU at the same time; missing ones are copied into VRAM in the background" width="760">
</div>

Qwen3.6-35B-A3B is a mixture-of-experts model: 35B parameters in total, but each token uses only 8 of the 256 experts
in each of its 40 layers, about 3B parameters per token. The trick is keeping the right experts close.

- **An expert cache in VRAM.** Experts are cached one at a time, not whole layers, so the 6 GB go to the experts that
  are actually being used right now.
- **Choosing what stays.** Each expert's score is how often it was used, with older uses fading out (half-life of 10
  tokens); the lowest score is evicted. Picked by replaying real routing traces against the alternatives
  ([`tools/sim.py`](tools/sim.py)): it beat LRU, half-lives from 3 to 80 tokens, and predicting the next layer's experts
  (which added nothing). About 70% of the experts each token needs are already in VRAM.
- **Misses on the CPU, in parallel.** For one conversation it is faster to compute a missing expert on the CPU (AVX2,
  and AVX-VNNI int8 where the CPU has it) than to copy it over PCIe. The GPU and CPU work at the same time, and missing
  experts are copied into VRAM in the background for next time.
- **Multi-token prediction.** Qwen3.6's own draft head guesses up to two next tokens; the main model checks them in
  one pass, so most steps produce more than one token (~88% of drafts accepted).
- **Warm start.** moex remembers which experts you use most (`moex_hot.bin` in the model folder; the release ships
  counts from 80 test prompts), and `--load` puts those in VRAM before you type.
- **Everything else on the GPU in int8 / int6.** Attention, the linear-attention (DeltaNet) layers and the output head
  live in VRAM, in int8, with the three largest dense matrices (output head, DeltaNet output, shared-expert down) in
  int6. The KV cache is int8 too (4x smaller), and attention reads each KV head once for its 8 query heads, so long
  conversations stay fast.
- **One launch per token.** The GPU looks up its cached experts itself, results cross PCIe through mapped memory, and a
  whole token (or a whole draft-check round) is a single CUDA graph, with a safe fallback if a graph can't run.
- **Prompts in chunks.** Long prompts are processed 1,024 tokens at a time on tensor cores, streaming each needed expert
  to the GPU once per chunk, ahead of time, while rarely used experts run on the CPU.

## Accuracy

moex runs the published int4 experts as they are, and every release is checked against a PyTorch reference
implementation on three test sets (`moex --check ref/eval1`, `ref/code1`, `ref/agent1`: prose, code and an agent
conversation, 330 positions):

| | mean KL divergence | top-1 token agrees |
|---|---|---|
| default | 0.0024-0.0026 | 99.4-99.7% |
| default, with multi-token prediction | 0.0026-0.0028 | 99.1-99.4% |
| `--fast` | 0.0029-0.0031 | 99.1-99.7% |

KL 0.0025 means the next-token probabilities are nearly identical to the reference's; the top-1 column is how often
both pick the same next token. With full-precision dense weights (`--f16`) the int8 KV cache is the only difference
left: mean KL 0.0005-0.0006. The model file itself is an int4 quantization of Qwen3.6-35B-A3B made by others (see
Credits), so it is not identical to the original BF16 weights.

## Supported today

| | |
|---|---|
| Model | **Qwen3.6-35B-A3B** (int4 gs64 weights from `moex download`). **GGUFs** of Qwen3.5/3.6-35B-A3B and their finetunes (Ornith-1.5, Qwen3.8-Distill, Tiel-Coder, Qwopus, Holo, AgentWorld, ...) via `moex import`, see [Use a GGUF you already have](#use-a-gguf-you-already-have). Text only. |
| GPU | NVIDIA RTX 20 / 30 / 40 / 50 series and newer datacenter cards, 6 GB VRAM or more |
| OS | Windows 10/11; Linux x86-64 (tested under WSL2 Ubuntu 24.04; native Linux not tested yet) |
| RAM | 24 GB recommended. 16 GB works: moex keeps its own RAM cache of experts and reads the rest straight from the SSD (~25-34 tokens/s on the test laptop, +20% since v0.1.3); moex prints a tip to free RAM |
| Use | one conversation at a time, one GPU |

## Roadmap

- **Linux:** a test on a native (non-WSL) Linux install; the release tarball ships with the next release.
- **More models:** other mixture-of-experts families (Qwen, DeepSeek, GLM, gpt-oss), and converters for the other
  downloads people have (FP8, GPTQ / AutoRound, AWQ, NVFP4). GGUFs of the Qwen3.5/3.6-35B-A3B family: `moex import`.
- **More speed:** further lossless experiments, and opt-in modes that trade a little accuracy for speed, measured
  and labelled like `--fast`.
- **A chat page** in the browser, served by `moex serve`.
- Keeping agents' side requests from evicting the main conversation's cache, and several conversations at once in
  `moex serve`.

More plans will be announced soon.

## Building from source

Visual Studio 2026 (C++) and CUDA 13.x. `build.bat` builds `build\moex.exe` for RTX 20-50 series plus the test programs
(`build.bat dev` builds for your GPU only, faster; `build.bat cuda12` builds the older-driver version with CUDA 12.8);
`package.bat` makes the release zips.

Linux: the CUDA toolkit (12.8 or newer) and g++, then `./build.sh` (or `./build.sh dev`) builds `build/moex` and the
test programs (`./build.sh moex`: moex only). Get the model with `build/moex download`, then `build/moex chat --load`.
`tools/test_linux.sh cpu` runs the checks below that need no GPU; `tools/test_linux.sh gpu MODEL_DIR` runs all of them.
Under WSL2: install the CUDA toolkit for WSL inside Ubuntu (never a Linux display driver: WSL uses the Windows one).
WSL2 gets half the PC's RAM by default and pins only part of it, so moex runs in its low-RAM mode there (on the RTX
4050 laptop with `memory=20GB` in `.wslconfig`: ~37-41 tokens/s in `moex bench`, vs ~68-78 on Windows itself).

| Check | Command |
|---|---|
| every kernel vs reference outputs | `build\test_kernels.exe` (first: `python ref/qwen36_ref.py "The capital of France is" --n 8 --dump ref/golden`) |
| the whole model vs the reference | `build\moex.exe --check ref/eval1` |
| the tokenizer vs Hugging Face's | `python tools/check_tokenizer.py` |
| the API | `moex serve`, then `python tools/test_server.py` |
| tool calling with the official SDKs | `moex serve`, then `python tools/test_tools.py` (`pip install openai anthropic`) |
| prompts vs Qwen's chat template | `MOEX_DUMP_PROMPT=build\prompt_ids.txt moex serve`, then `python tools/check_template.py` |
| server security and robustness | `moex serve`, then `python tools/test_security.py` and `python tools/test_robust.py` |
| `/reset` in chat | `python tools/test_reset.py` |
| GGUF reader: dequantization vs llama.cpp's reference, import pieces (no GPU) | `build	est_gguf.exe` |
| prompts vs a chat template without the model (no GPU) | `python tools/check_template.py --offline [MODEL_DIR]` |
| download and PATH helpers (no GPU) | `build\test_download.exe`, `build\test_userenv.exe` |
| the release benchmark | `python tools/bench.py` (1K / 8K prompts, MTP and `--fast`, prompt reading, VRAM, KL) |

The release zips hold only what you need to run moex (`moex.exe`, `moex_hot.bin`, README, LICENSE); every test above
is in this repository. CI builds both zips on every push and runs the checks that need no GPU.

## License and credits

moex is MIT licensed ([LICENSE](LICENSE)). The model has its own license (Apache-2.0).

- Model: [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) by the Qwen team.
- int4 gs64 weights: [Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64](https://huggingface.co/Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64),
  in the format of the [colibri](https://github.com/JustVugg/colibri) project.
- MTP head: converted from the official Qwen weights by [`tools/fetch_mtp.py`](tools/fetch_mtp.py), hosted as the
  [`weights-mtp-1`](https://github.com/neerajdad123-byte/moe/releases/tag/weights-mtp-1) release (Apache-2.0).
- [llama.cpp](https://github.com/ggml-org/llama.cpp), the reference point for speed.
