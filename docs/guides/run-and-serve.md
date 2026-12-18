# Run and serve

`nslm-chat` runs one prompt. `nslm-serve` is an OpenAI-compatible HTTP server.

## Start from a release

The [releases](https://github.com/mbarnson/NanoSeedLM/releases) have built engines for Windows x64 and Linux x64
(CUDA 12.8), and for macOS on Apple Silicon (Metal). The first one is
[v0.1.0](https://github.com/mbarnson/NanoSeedLM/releases/tag/v0.1.0). You do not need a build.

1. Download the archive for your machine, and unpack it.
2. On Windows, double-click `START-HERE.bat`. On Linux or macOS, run `./start-here.sh`.
3. Choose the model. Qwen3.8-Flash-Next then offers TCQ4, TCQ3-D4 and TCQ3. Enter a pack and the model folder.
   Enter takes the recommended Qwen pack. With a pack as the first argument, the script skips both menus. For
   example: `START-HERE.bat TCQ3-D4 D:\models` or `./start-here.sh TCQ4 ~/models`.

`NemoChonk` is the Mistral NemoChonk-Nano-95B-A7B-Preview base checkpoint. It needs 128 GB of RAM and about 64 GB of
disk. On a Mac it needs 128 GB of unified memory.

The script checks the GPU, the driver, the RAM and the disk. It downloads the pack from Hugging Face and checks the
SHA-256 of each file. It asks before a download of more than 1 GB. Then it runs one short chat, writes `run-PACK.bat`
(or `run-PACK.sh`) and starts `nslm-serve` on port 8080. If the download stops, run the script again. It continues
the files that are not complete.

The download gets 8 files at the same time (`NSLM_DL_JOBS`). It works in one of these ways:

- If `hf` (`pip install -U huggingface_hub`) is installed, `hf download` gets the files. It uses Hugging Face's Xet
  transfers. The script then checks each file. curl gets each file that `hf` does not get.
- Else curl gets the files. The script tells you how to install `hf`.

Both use your Hugging Face token: `HF_TOKEN`, or the token that `hf auth login` saved. A signed-in download has higher
rate limits. A model folder of `~/DIR` is the folder `DIR` in your home folder.

Each pack carries its PLE n-gram table at 8 bits (57.6 GB, MLX's form, group 32, from Qwen's BF16 table). The engines
memory-map it, so it stays on the disk, and the page cache keeps the rows that a session reads. `Q4E_PLE_GGUF=FILE`
reads another table from an Unsloth engram GGUF instead ([the 8-bit table](../results/2026-11-07-ple8-encoding.md)).

On a PC, the engines need an NVIDIA GPU of sm_80 or newer and driver 570 or newer. On a Mac, they need Apple Silicon and
macOS 15 or newer. On a Mac, the smallest pack needs 32 GB of unified memory. On a PC, it needs 64 GB of RAM.

### Start from a source checkout

Run `start/start-here.sh` (Linux, macOS) or `start\START-HERE.bat` (Windows) from a clone of the repository. The
script uses the checkout as the engine folder. It gets the engine in one of these ways:

- If the engine source is the source of the release that `VERSION` names, the script downloads that release's engine.
  The macOS engine is signed and notarized. The script checks the SHA-256 against the release's `SHA256SUMS`.
- If the engine source is different, the script builds `nslm-chat` and `nslm-serve`. It uses `make` on a Mac,
  CMake on Linux and `win\build.bat` on Windows. Later runs build again only when the source changes.
- If no compiler is available, or the build fails, the script downloads the release engine. It tells you that this
  engine comes from an earlier source.

The engine source is `engine/`, `harness/`, `nslm/`, `win/`, `Makefile` and `CMakeLists.txt`. The model packs go to
`models/`, and the script writes `run-PACK.sh` (or `run-PACK.bat`) in the checkout. Git ignores the three.
`git clean -x` deletes them.

On macOS and Linux, the shell launcher checks the Hugging Face cache before it asks for a model folder. `hf download
REPO` without `--local-dir` stores the snapshot there. The launcher uses the pinned revision and does not download
the weights again.

## Get a model folder

Download a model from [the model list](../reference/models.md), or make one. Read
[Make a model folder](make-a-model.md). The folder holds `config.json`, the tokenizer files and the safetensors
shards.

## Run a prompt

```bash
out/bin/nslm-chat --model MODEL_DIR "Why do tide pools matter?"          # macOS
build\bin\nslm-chat --model MODEL_DIR "Why do tide pools matter?"        # Windows
```

| Option | Use |
|---|---|
| `--effort E` | The length of the reasoning: low, medium or high (K2), low, medium or xhigh (Qwen3.8-Flash-Next), low, high or max (Mistral Large 5) |
| `--no-think` | Qwen3.8-Flash-Next: no reasoning block |
| `--temp`, `--seed` | Sampling |
| `--prompt-file FILE` | A long prompt from a file |

### NemoChonk multi-token prediction

Both `nslm-chat` and `nslm-serve` use multi-token prediction (MTP) on CUDA and Metal when the head fits.
The head proposes up to three tokens. The target sampler verifies them in order and chooses each output token.
Each request measures cycle time and acceptance. It can pause drafts and try them again as the context changes.

| Option | Effect |
|---|---|
| `--mtp on` or `--mtp auto` | Require MTP and select zero to three drafts per step |
| `--no-mtp` or `--mtp off` | Load only the target and free more memory for its cache |
| `--mtp 1`, `--mtp 2`, `--mtp 3` | Use a fixed depth up to the remaining token budget |

To change the server setting, restart the server with the new option.
For a launcher, set [`ML5_MTP`](../reference/env.md) before you start it.
An explicit option takes priority. With no setting, the engine can open the target alone if the head cannot load.
The startup message gives the active mode.

```bash
nslm-chat --model MODEL_DIR --mtp on "Explain how a trie works."
nslm-serve --model MODEL_DIR --no-mtp --port 8080
```

## Serve

```bash
out/bin/nslm-serve --model MODEL_DIR --port 8080
```

Example request:

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"low"}'
```

### API

- Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`. The server supports streaming (SSE).
- **Tool calls.** Send `tools`. The answer has OpenAI `tool_calls`. The server supports parallel calls.
- **Chat template.** The server renders the chat template of the model in C. The output is the same as the Hugging
  Face output, byte for byte (`tests/data/template_golden.json`).
- **Template options** go in `chat_template_kwargs`:
  - `tool_presentation_format`: `markdown` or `json`.
  - `tool_call_format`: `xml`, `json` or `xml_typed`.
- **Reasoning.** `reasoning_effort` is `low`, `medium` or `high` for K2-Horizon and `low`, `high` or `max` for Mistral
  Large 5. The default is `high`. The model always thinks first. The reasoning text is in `reasoning_content`.
- **Reasoning budget.** `reasoning_budget_tokens` sets a limit on private reasoning in chat requests.
  - At the limit, the server forces the thinking-close token, and the model continues with the answer.
  - Missing or `0` sets no limit.
  - The closing token counts toward `max_tokens`. The server clamps the budget to leave a slot for it.
  - Raw completions reject a positive budget.
- **Sampling.** The defaults are `temperature` 1.0 and `top_p` 0.95, as IFM recommends. For Mistral Large 5, `top_p`
  defaults to 1.0 and `min_p` to 0.005 from the model card. `temperature` 0 gives greedy decode. `top_k`, `min_p`
  and `seed` are per request.

### Access

By default the server listens on 127.0.0.1, and only programs on this machine can use it.

- **No key (the default).** The server takes a request only with a Host header of `localhost`, `127.0.0.1` or `[::1]`.
  So a web page cannot reach it through DNS rebinding.
- **Browser pages.** The server refuses a request with an `Origin` header, so a page in your browser cannot use it.
  For a web UI on this machine, give its origin: `--allow-origin http://localhost:3000`.
- **Other machines.** To listen on a LAN address or 0.0.0.0, set an API key. Without one, the server does not start.
  Set the key in `NSLM_API_KEY`, not in `--api-key`: other users of the machine can read the command line. Clients
  send `Authorization: Bearer KEY`. With a key, the server takes any Host header.

```bash
NSLM_API_KEY=$(openssl rand -hex 24) out/bin/nslm-serve --model MODEL_DIR --host 0.0.0.0 --port 8080
```

- Use TLS from a reverse proxy (for example Caddy or nginx) when the server is reachable from a network that you do not
  control. The server itself speaks plain HTTP.
- `tools/serve_guard_check.sh URL [KEY [ORIGIN]]` checks these rules against a running server.

### Continuous batching

Requests that arrive at the same time share the GPU.

- Each request gets one of `--max-seqs` sequence slots of `--ctx` tokens. The default number of slots is the number
  that fits in half of the memory left after the weights, up to 16. Other requests wait in a queue.
- The server computes prompts in chunks of 256 tokens between decode steps. Thus a new prompt does not stop the other
  requests.
- The tokens of a request do not depend on the other requests. With a `seed`, or with greedy decode, a request gets the
  same answer alone or with others, bit for bit, on Metal and CUDA.
- Decode steps run in forwards of up to 8 slots.
- Experimental (Metal): `NSLM_BATCH_GEMM=32` runs steps of 32 or more slots through the prompt GEMMs. This is faster at
  large batches (M4 Max, q8mx: 171 tok/s at 64 streams, against about 112). It gives up bit-for-bit equality.

### Prefix reuse

A request takes the free slot whose cache shares the longest prefix with its prompt. The server does not compute
repeated system prompts, tools and earlier turns again.

### Cold cache on disk

When a request ends with at least `--kv-disk-min` (2048) cached tokens, the server saves its cache to disk in
256-token blocks. A later request with the same prefix reads the blocks back. It does not compute them again.

| Option | Default | Use |
|---|---|---|
| `--kv-disk` | `~/.cache/nslm/kv` | The folder for the blocks |
| `--kv-disk-gb` | 32 | The maximum size. The server deletes the least recently used blocks first. 0 turns the cache off |
| `--kv-disk-days` | 30 | The server deletes blocks that it did not read or write for this number of days |
| `--kv-disk-min` | 2048 | The minimum number of cached tokens to save |

The key of each block is made from the tokens and the model weights. Thus a different model or quantization never
uses the blocks of another model.

The cold cache needs an engine that can save its context. K2-Horizon-MoVA does. Qwen3.8-Flash-Next and Mistral
NemoChonk-Nano keep recurrent state and do not save their cache to disk. They print `nslm-serve: cold cache off
(the engine cannot save its cache)` at startup.

### Context and the KV cache

- `--ctx` sets the context of each slot (prompt and output). On a 32 GB Mac, 4096 fits. On a larger Mac, use a larger
  value, for example `--ctx 32768`.
- On macOS 26.4 or later, the Metal engine pages the KV cache. It reserves `--ctx` for each slot, but it commits
  memory only for positions that it writes. Thus only the contexts in use take memory. `NSLM_KV_DENSE=1` commits all
  memory at the start.
- `--kv q8` keeps a GQA cache in 8 bits on both engines. MLA models take `--kv fp8` or `--kv fp4`. Read
  [The KV cache](../concepts/kv-cache.md).
- On a CUDA GPU, read [NVIDIA GPUs](cuda.md) for where the engine keeps the cache.

## Qwen3.8-Flash-Next on CUDA

`nslm-chat` and `nslm-serve` run Qwen3.8-Flash-Next. They take the engine from the model's `config.json`. The
server holds one sequence slot for this model. It does not save caches to disk.

```bash
build/bin/nslm-chat --model Qwen3.8-Flash-Next-NanoSeedLM-P3 --effort low "Why do tide pools matter?"
build/bin/nslm-serve --model Qwen3.8-Flash-Next-NanoSeedLM-P3 --ctx 32768
```

- `--effort` takes xhigh (the default), medium or low. `--no-think` turns the reasoning block off.
- In a request, `reasoning_effort: high` means xhigh. `chat_template_kwargs` takes `enable_thinking` and
  `preserve_thinking`.
- Tool calls come back as OpenAI `tool_calls`, typed by the tools' schemas.
- Send each reply back with its `reasoning_content`. Then the next turn keeps the cache. Without it, the engine starts the
  prompt again: its DeltaNet state cannot go back.
- The expert cache takes the free VRAM. `NSLM_EXPERT_VRAM_MB` sets its size. The `Q4E_*` variables set the other
  engine options ([Environment variables](../reference/env.md)).
- `Q4E_DRAFTS=K` makes `nslm-chat` and `nslm-serve` draft K tokens a forward with the MTP head (1 to 3), as
  `nslm-qwen4-gen --drafts K` does. Each token keeps the distribution of the sampler. At temperature 0 the text does not
  change. Drafts are off by default, and you choose K. `nslm-serve` drafts while one request decodes, and its log line
  counts the drafts that it kept.
- The gain depends on the text and the machine. On the M4 Max, 2 drafts make code 46% faster, and 3 drafts make a short
  chat answer 13% slower than no drafts ([results](../results/2026-11-05-qwen38-mtp-chat-m4max.md)). On an RTX 4080,
  drafts in `nslm-serve` break even ([the gates](../results/2026-11-06-draft-gates-4080.md)). On the M4 Max, 2 drafts
  with `Q4E_DRAFT_MIN_P=0.3` make `nslm-serve` 32% faster at temperature 0 and 16% faster at 1.0
  ([the gates](../results/2026-11-06-draft-gates-m4max.md)). So the start script turns them on in `run-PACK.sh` on a Mac.

`nslm-qwen4-gen` runs one prompt through the engine, with greedy decoding and the options below.

```bash
build/bin/nslm-qwen4-gen --model Qwen3.8-Flash-Next-NanoSeedLM-P4 --prompt "Why do tide pools matter?"
```

| Option | Use |
|---|---|
| `--vram-experts` | Keep the routed experts in VRAM. The default keeps them in mapped host memory |
| `--expert-cache-gb N` | Cache N GB of the host experts in VRAM (least recently used), at least one layer's. -1: all free VRAM. The cache leaves `NSLM_VRAM_RESERVE_MB` free (1024 on a GPU that drives a display) |
| `--stream-experts` | With a cache: read the missing experts from the model files. Use it when RAM is smaller than the experts |
| `--ple-gguf FILE` | Read the PLE table from an Unsloth engram GGUF (BF16, Q8_0, Q5_1 or IQ4_NL) |
| `--prompt-file FILE` | Read the prompt from a file. Use it for prompts too long for the command line (about 32,000 characters on Windows) |
| `--ctx N` | Context positions (4096) |
| `--prompt-rows N` | Prompt rows of one forward: 4096, or 16384 on GPUs of 64 GB or more, at most the context. A row takes about 0.25 MB of VRAM |
| `--drafts K` | The MTP head drafts K tokens (1 to 3), and one forward verifies them. The text does not change. VRAM: 115 MB a draft, and the head's routed experts share the expert cache (else 1.4 GB). On an RTX 4080 it is not faster ([results](../results/2026-11-05-qwen38-mtp-4080-rerun.md)) |
| `--tail-skip R` | Lossy, with an expert cache: a missed expert that every decode row ranks at R or later (rank 0 is the top choice) is not copied or computed. 0, the default, turns it off. It fails its KL gate at R = 7 to 9 ([results](../results/2026-11-05-qwen38-tail-hf.md)) |
| `--cpu-tail N` | With an expert cache, pinned P = 3 experts and a Clang build: the CPU computes up to N missed experts a decode layer (lowest rank first) beside the PCIe copies. Exact up to the order of sums, so the text can change at the rounding level. 0, the default, turns it off. Not faster on an RTX PRO 6000 ([results](../results/2026-11-05-qwen38-tail-hf.md)) |
| `--effort xhigh\|medium\|low` | The template's reasoning effort (xhigh) |
| `--no-think` | The template's `enable_thinking=False`: no reasoning block |
| `--raw` | No chat template. Otherwise the prompt is one user turn through the model's chat template |

## See also

- [Command-line tools](../reference/tools.md)
- [Environment variables](../reference/env.md)
