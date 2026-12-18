# NanoSeedLM

NanoSeedLM runs language models locally on Apple Silicon with Metal and on NVIDIA GPUs with CUDA.
Use `nslm-chat` for one prompt or `nslm-serve` for an OpenAI-compatible HTTP server.
The engine can run mixture-of-experts models whose weights exceed GPU memory.
The project also includes tools to compress model weights and MLX loaders for selected models.

## Supported models

| Model family | What the engine loads | Metal | CUDA |
|---|---|---|---|
| [Mistral NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Original checkpoint with MXFP4 routed experts and BF16 weights | Yes | Yes |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Trellis packs (TCQ4, TCQ3-D4, TCQ3) and seed packs (P4, P3) | Yes | Yes |
| [K2-Horizon-MoVA-36B-A4B](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B) | Seed packs with original attention or multi-head latent attention (MLA) | Yes | Use p4mx-q4v. See the [MLA limits](docs/reference/models.md#runtimes). |
| [K2-Horizon-0.9B](https://huggingface.co/IFM/K2-Horizon-0.9B) | Seed pack for oMLX only | No | No |

Both `nslm-chat` and `nslm-serve` support the first three families. See [Models](#models) for downloads and MLX options.

## Get started

### Start NemoChonk from a checkout

The engine reads Mistral's checkpoint directly. You can [use an existing download](#use-an-existing-model-folder)
or let the launcher download it. Use the source on `main` for NemoChonk. The `v0.1.1` binaries predate this model.

Allow about 64 GB of disk space. The launcher uses these memory requirements for NemoChonk.

| Platform | Memory | Build tools |
|---|---|---|
| macOS on Apple Silicon | 128 GB unified memory | Xcode command-line tools and the Metal compiler |
| Windows on NVIDIA Ampere or newer | 128 GB RAM and 16 GB VRAM | Visual Studio 2022 Build Tools (C++), CUDA Toolkit, CMake and Ninja |
| Linux on NVIDIA Ampere or newer | 128 GB RAM and 16 GB VRAM | GCC or Clang, ICU, CUDA Toolkit, CMake and Ninja |

Check the [build requirements](docs/guides/build.md#requirements) first. For a new checkout, run these commands.

```bash
git clone https://github.com/mbarnson/NanoSeedLM.git
cd NanoSeedLM
```

Run the command for your platform from the repository root. If the launcher selects an older binary,
[build the engine from source](docs/guides/build.md#build).

**Windows PowerShell**

```powershell
.\start\START-HERE.bat NemoChonk
```

**macOS or Linux**

```bash
./start/start-here.sh NemoChonk
```

The launcher checks the model files, runs a short chat and starts the server at
`http://127.0.0.1:8080/v1`. Use `run-NemoChonk.bat` or `./run-NemoChonk.sh` for later starts.
Run the launcher without arguments to choose a model first. Qwen3.8-Flash-Next then offers TCQ4, TCQ3-D4 or
TCQ3. K2-Horizon-MoVA and Mistral NemoChonk-Nano have one pack each.

### Use an existing model folder

[Build the engine](docs/guides/build.md#build) and replace `MODEL_DIR` with your model folder.
For NemoChonk, use the snapshot folder that contains `params.json`, `tekken.json` and the consolidated safetensors shards.
This avoids a second download. Run the following NemoChonk examples from the repository root.

**Windows PowerShell**

```powershell
.\build\bin\nslm-chat.exe --model "MODEL_DIR" --effort low --max-tokens 32 "Reply with only the word Hello."
.\build\bin\nslm-serve.exe --model "MODEL_DIR" --model-id NemoChonk-Nano-95B-A7B-Preview --ctx 32768 --port 8080
```

**macOS or Linux**

```bash
bin=build/bin
[ "$(uname -s)" != Darwin ] || bin=out/bin
"$bin/nslm-chat" --model "MODEL_DIR" --effort low --max-tokens 32 "Reply with only the word Hello."
"$bin/nslm-serve" --model "MODEL_DIR" --model-id NemoChonk-Nano-95B-A7B-Preview --ctx 32768 --port 8080
```

### Connect an OpenAI-compatible client

Use `http://127.0.0.1:8080/v1` as the base URL. Get the model ID from `GET /v1/models`.
For a short test, send this JSON to `POST /v1/chat/completions`.

```json
{
  "model": "NemoChonk-Nano-95B-A7B-Preview",
  "messages": [{"role": "user", "content": "What is 2+2? Reply only with the digit."}],
  "reasoning_effort": "low",
  "temperature": 0,
  "max_completion_tokens": 128
}
```

NemoChonk defaults to `high` reasoning effort. Use `low`, `high` or `max` with `reasoning_effort` or the chat command's `--effort` option.
Reasoning and the final answer share the output token budget.
Set `--ctx` large enough for both the prompt and the output. NemoChonk processes one request at a time and queues the rest.
See [Run and serve](docs/guides/run-and-serve.md#api) for streaming, tool calls and access settings.

### Control NemoChonk multi-token prediction

Metal and CUDA enable adaptive multi-token prediction (MTP) by default when the draft head fits.
The engine uses recent acceptance rates and elapsed time to choose zero to three drafts per step.
The target sampler verifies each proposal. Extra drafts can slow some requests.

| Option for `nslm-chat` or `nslm-serve` | Effect |
|---|---|
| `--mtp on` or `--mtp auto` | Require adaptive MTP |
| `--no-mtp` or `--mtp off` | Disable MTP and save memory |
| `--mtp 1`, `--mtp 2`, `--mtp 3` | Select a fixed draft depth |

For the launcher, set [`ML5_MTP`](docs/reference/env.md) to `on` or `off` before you start it.
Restart the server to change modes. The startup message shows the active mode.
For Qwen, use [`Q4E_DRAFTS`](docs/reference/env.md).

## Models

- **NemoChonk.** Use the [original Mistral checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) for text chat and completions.
- **Qwen3.8-Flash-Next.** Choose [TCQ4](https://huggingface.co/txgsync/Qwen3.8-Flash-Next-NanoSeedLM-TCQ4),
  [TCQ3-D4](https://huggingface.co/txgsync/Qwen3.8-Flash-Next-NanoSeedLM-TCQ3-D4) or
  [TCQ3](https://huggingface.co/txgsync/Qwen3.8-Flash-Next-NanoSeedLM-TCQ3) for trellis experts.
  The launcher recommends a pack based on memory. The engines map the PLE n-gram table from disk.
  The system caches the rows that each session reads.
- **K2-Horizon-MoVA.** Use [p4mx-q4v](https://huggingface.co/txgsync/K2-Horizon-MoVA-36B-A4B-NSLM-p4mx-q4v)
  for the original attention or [MLA P4](https://huggingface.co/txgsync/K2-Horizon-MoVA-36B-A4B-MLA-NanoSeedLM-P4)
  for a smaller KV cache on a Mac.

The [model catalog](docs/reference/models.md) lists the K2 and Qwen packs, sizes and runtime compatibility.
For K2 in [oMLX](https://github.com/jundot/omlx), select **Trust Remote Code** for a pack you trust.
For Qwen, see the [MLX loader guide](docs/guides/mlx.md) and the [oMLX compatibility notes](docs/reference/models.md#runtimes).
This example uses mlx-vlm 0.7.12 or later.

```bash
python -m mlx_vlm.generate --model txgsync/Qwen3.8-Flash-Next-NanoSeedLM-P4 --trust-remote-code --prompt "Why do tide pools matter?"
```

## How it works

The project explores how to fit larger models and longer contexts in memory.
If speed or quality matters most, compare a seed pack with an affine quantization of the same model.

- **[SeedLM](docs/concepts/seedlm.md).** A seed and a few coefficients represent a block of weights.
  The GPU reconstructs the weights during each matrix multiply. This can reduce file size at the cost of slower decoding.
- **[Trellis coding](docs/concepts/trellis.md).** Adjacent Qwen expert weights share bits in a stream.
  The GPU reads a short window of bits to reconstruct each weight.
- **[Multi-head latent attention](docs/concepts/mla.md).** The K2 MLA models store a compressed representation of each token in the
  [KV cache](docs/concepts/kv-cache.md). This makes room for longer contexts.
  The conversion can reduce quality and increase repetition in long answers.
- **Expert memory.** CUDA can keep routed experts in system RAM and cache recently used experts in VRAM.
  Transfers can limit decoding speed. Metal reads NemoChonk experts directly from the mapped checkpoint.

The C99 engine shares a common API and reference tests across platforms.
See [Metal and CUDA parity](docs/concepts/parity.md) for differences between backends.

## Documentation

Start with the [documentation index](docs/index.md), the [experiment log](docs/log.md) or [llms.txt](llms.txt).

## Related work

- [SeedLM](https://arxiv.org/abs/2410.10714), Shafipour et al., ICLR 2025.
- [TransMLA](https://arxiv.org/abs/2502.07864), Meng, Yao and Zhang, 2025.
- [More related work](docs/reference/related-work.md).

## License

MIT. See [LICENSE](LICENSE). The model weights have their own licenses.
