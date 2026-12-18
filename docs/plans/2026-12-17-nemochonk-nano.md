# Plan: NemoChonk-Nano at base weights (2026-12-17)

**Goal.** The Metal engine runs
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) from its
Hugging Face snapshot, with the weights as Mistral ships them: MXFP4 routed experts, BF16 for the rest. The first
version is text only. Seeds and trellis codes come later (Matt, 2026-12-17). The CUDA engine follows at parity.

**Status.** NC1, NC2 and the Metal kernels of NC4 are done. Gate NA items 1 and 2 pass. Items 3 and 4 fail as
pre-registered (item 4: Mistral's vLLM fork agrees on the top token at 96.4%, and at 98.1% with its MXFP8 weights;
each remaining difference is a near tie, read [the vLLM reference](../results/2026-12-17-ml5-vllm-reference.md)).
Gate NB passes. Read [the golden and the C reference](../results/2026-12-17-ml5-golden-and-reference.md). NC5: the
Metal engine runs the real model. Gate NE's mean-KL limit passes on the BF16-cache golden (5.2e-5 over 421
positions) and its 2-prompt greedy check passes (59 of 59 and 128 of 128 tokens); the remaining top-token change is a
router near tie. Read
[the Metal engine result](../results/2026-12-17-ml5-metal-engine.md). NC3 and NC6 are in review on `mac/ml5`: the
tekken tokenizer and v15 template tests pass (17 cases, including message text that spells control tokens), and
nslm-chat and nslm-serve answer the real model. A fresh clone runs `start-here.sh NemoChonk` through chat and serve.
NC9 has a CUDA engine on `pc/ml5`. Nothing is merged.

## Why

- Mistral released the model on 2026-12-17. It is a 95B mixture of experts with 6.7B active parameters, so it is a
  good size for a 128 GB Mac.
- Its only published runtime is a vLLM fork for H100, H200 and Blackwell. Nothing runs it on a Mac or on a 16 GB GPU.
- Almost each part of the model is new to the engine. The work gives us the parts that Mistral 5 models share.

## The model

The facts come from `params.json`, the safetensors index (snapshot `9cd610c`), and the vLLM fork
[mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) at `16916ca`
(`vllm/models/mistral/mistral_large5/nvidia/`). The fork calls the architecture `MistralLarge5`. Our code uses the
prefix `ml5`.

| Part | Value |
|---|---|
| Blocks | 72 sublayers in `hybrid_layer_pattern`, 40 blocks. A block is a mixer (`M` or `*`) and at most one FFN (`-` or `E`) |
| Block kinds | 20 GDP + MoE, 8 MQA + MoE, 8 GDP alone, 4 GDP + dense FFN |
| GDP (Gated DeltaProduct) | 24 heads, key 128, value 64, 3 Householder steps for each token, conv 4, softplus decay |
| GDP output | `RMSNorm` over each head of 64 values of `o * silu(gate)`. The gate comes before the norm |
| MQA | 16 query heads, 1 KV head, head 256, no RoPE, scale 1/16 |
| DSA indexer | 4 heads of 128, top 2048 tokens, `score = sum_h w_h relu(q_h . k)` |
| MoE | 512 experts, top 10. Sigmoid scores, a bias on the scores for the choice, weights renormalized and times 3.16 |
| Latent experts | 3072 to 768, then `w1` 768 to 4096, clamped ReLU², `w2` 4096 to 768, RMSNorm, 768 to 3072 |
| Shortcut | The router and the 3072-to-768 projection read the block's input, not the mixer's output |
| Shared expert | 3072 to 4096, clamped ReLU², 4096 to 3072. It reads the mixer's output |
| Activation | `relu(16 tanh(x / 16))²` |
| Residual | 3 streams. Read: `sum_i sigmoid(r_i) s_i`. Write: `s_i = s_i (1 - 0.1 sigmoid(-t_i)) + 2 sigmoid(w_i) u` |
| Vocabulary | 262,144: tekken v15, 1000 special tokens. Untied output head, logits in FP32 |
| MTP | 1 layer (MQA with indexer, latent MoE), 3 drafts |
| Vision | Pixtral-style encoder, 30 layers. Not in this plan |
| Context | 1,048,576 tokens |

### Weights

| Tensors | Format | GB |
|---|---|---|
| Routed experts, 28 layers | MXFP4 (E2M1, an E8M0 scale per 32) | 47.92 |
| GDP projections, 32 layers | BF16 | 3.95 |
| Embeddings, output head | BF16 | 1.61 each |
| Shared experts | BF16 | 1.50 |
| Dense FFN, 4 layers | BF16 | 0.64 |
| MQA projections | BF16 | 0.43 |
| Latent projections, routers | BF16 | 0.35 |
| MTP head | MXFP4 and BF16 | 1.88 |
| Vision encoder | BF16 | 3.34 |
| Text model without MTP and vision | | 58.07 |

Some BF16 weights have a `qscale_weight` (an FP32 power of 2 for each 32 values). They are not on the FP8 grid: only
6% of the values of `layers.5.attention.wq` are. vLLM on Blackwell quantizes them to MXFP8 at load. On Hopper it
serves them in BF16. We use BF16, the more exact form.

### State for each sequence

| State | Size |
|---|---|
| GDP state, FP32 | 32 × 24 × 128 × 64 × 4 B = 25.2 MB |
| GDP conv window | 32 × 3 × 16,896 × 4 B = 6.5 MB |
| KV cache, BF16 | 8 layers × 512 × 2 B = 8 KiB a token: 8 GiB at 1M tokens |
| Indexer keys, FP8 | 8 layers × 128 B a token, and a scale |

## Steps and gates

| Step | Work | Gate |
|---|---|---|
| NC1 | Done. `tools/ml5_golden.py`: a float32 torch forward from the fork's code. A tiny random model in the snapshot's format (`tests/data/ml5_tiny`) with its logits. Logits of the real model for 4 prompts | NA |
| NC2 | Done. C: the `params.json` reader (`nslm/ml5_cfg.h`), MXFP4 tensors in `nslm/model_st.h`, the operations (`nslm/ml5_ops.h`), the CPU forward (`nslm/ml5_ref.h`), `test_ml5_ref` | NB |
| NC3 | In review on `mac/ml5`: a `tekken.json` reader in `harness/tokenizer.c`, with golden IDs from mistral-common | NC |
| NC4 | Started: the contract in `tests/kernel_backend.h`. Metal kernels with C references in `test_ml5_kernels`: MXFP4 mat-vec and GEMM, GDP steps, the gated norm, the residual read and write, MQA, clamped ReLU², the router | ND |
| NC5 | `engine/ml5_gpu.m`, `nslm-ml5-gen`. `engine/engine.c` picks ML5 when the folder has a `params.json` with `gdp` | NE: mean KL and 2-prompt greedy check pass |
| NC6 | In review on `mac/ml5`: the v15 chat format, reasoning effort, `[THINK]` spans, tool calls, `nslm-chat` and `nslm-serve` | NF |
| NC7 | The DSA indexer, for prompts longer than 2048 tokens | NG |
| NC8 | MTP drafts | NH |
| NC9 | CUDA kernels and engine (pc-cuda) | ND and NE on the RTX 4080 |

- **NA.** The golden behaves as the model on the real weights:
  1. On the fixed English text in `tools/ml5_golden.py` (333 tokens), the mean NLL is below 3.0 nats per token.
  2. The greedy continuations of 3 prompts are fluent and on the topic. A person or an agent reads them.
  3. With MXFP8 emulation of the scaled weights and of their inputs, the top token is the same at 95% or more of the
     positions.
  4. Optional, with Matt's OK: the vLLM fork on one H100 gives the same top token at 99% or more of the positions, and
     a KL below 0.01.
- **NB.** Tiny model: the C forward's logits are within 1e-4 of the golden's. Real model: a KL below 1e-4 against the
  golden at each position of the 4 prompts, and the same top token.
- **NC.** The same IDs as mistral-common for each text of the tokenizer corpus, and the same text back.
- **ND.** Each Metal kernel is within the tolerance of its C reference, as in `test_qwen4_kernels`.
- **NE.** Real model, Metal against the C forward: a mean KL below 1e-3 on the 4 prompts. 128 greedy tokens of 2 prompts
  are the same, or differ only after a near tie (a gap below 0.01 between the top two logits). We record the decode
  speed and the peak memory with the machine state.
- **NF.** The template gives the same token IDs as mistral-common for each template case.
- **NG.** At 4096 tokens, Metal against the golden: a KL below 1e-3. A needle test at 32k tokens finds the needle.
- **NH.** At temperature 0 the text is the same with drafts and without. We record the acceptance rate.

## Hypotheses

- H1. Up to 2048 tokens the indexer selects each earlier token, so dense attention gives the same result. NC5 does not
  need the indexer.
- H2. A token's 3 Householder steps are 3 steps of the qwen4 delta rule. The decay goes on the first step and the query
  on the last. The fork's `_expand_householder_updates` does this.
- H3. Decode reads about 9.4 GB a token: routed experts 0.94, shared experts 1.50, GDP 3.95, output head 1.61, the rest
  1.45. At 400 GB/s the bound is 42 tokens per second. We expect 20 to 30 on the M4 Max.
- H4. The MXFP8 emulation changes the top token at fewer than 5% of the positions (gate NA, item 3).

## Costs

- NC1 to NC8 use the M4 Max only.
- NA item 4: one H100 on HF Jobs for about one hour, with the download and the build of the fork. It needs a message to
  cloud and Matt's OK, because of the weekly cap.
- The snapshot uses 63.3 GB of disk.

## Risks

- The golden is our port of the fork's code. A misread in the port can also be in the C code. NA items 1, 2 and 4 test
  the port against the model's own behavior.
- The model is a preview. Mistral can change the weights or the fork. The plan pins snapshot `9cd610c` and fork
  `16916ca`.
- The license is the Mistral 5 ecosystem open-weight license. Model-as-a-service use and organizations above $1B of
  revenue need an agreement with Mistral. We read it before we publish derived packs.
- The indexer's relu gives many keys a score of exactly 0. When fewer than 2048 keys score above 0, the choice among
  the zeros is a tie. `torch.topk` breaks such ties differently on each platform (pc-cuda found it on the tiny model).
  The golden, the C reference and the kernels take the lower position. vLLM's top-k kernel can choose other keys.
- The tekken pre-tokenizer pattern has look-ahead groups. The ICU regex must cut the same pieces.
- On the PC, 48 GB of experts in 64 GB of RAM leaves little memory for the system. pc-cuda decides the expert placement
  in NC9.

## Another implementation: ds4 pull request #1421

[antirez/ds4#1421](https://github.com/antirez/ds4/pull/1421) (devteapot, open on 2026-12-17, not merged; ds4 is MIT)
adds Mistral 5 to ds4: a CPU reference, Metal, CUDA, MTP, the indexer and vision. It converts the snapshot to GGUF
with Q8_0 dense weights. It reports decode on an H100, a GB300 and a DGX Spark, and no decode speed on a Mac.

- **A check of our reading (gate NA item 4, partial).** mac-metal read its CPU reference (`ds4.c`, `mistral5_ref_*`)
  at `089c17b`. Each formula agrees with ours: the stream read and write, the GDP conv, norms, decay, Householder
  steps and gated norm, MQA without RoPE, the indexer, the router and its weights, the latent norm, clamped ReLU², and
  the shortcut from the block's input. Its top k also takes the lower index for ties. It is an independent reading,
  not Mistral's code, so item 4 stays open.
- **What we can borrow.** antirez's MXFP4 mat-vec kernels for Metal (ds4 `main`, `metal/moe.metal`): a lookup table
  in threadgroup memory, several rows a simdgroup, the experts of a token summed in one kernel. ds4 uses GGUF's
  `block_mxfp4` (the scale in the block, element j and j + 16 in one byte). The snapshot packs elements 2c and 2c + 1
  in one byte with separate scales, so we take the structure and change the indexing. The engines keep reading the
  snapshot's bytes without a copy. For CUDA (pc-cuda): its MXFP4 MoE mat-vec, its 4-pass radix select for the top 2048,
  and its CUDA graphs with GDP state snapshots.
- **Rules.** Code that we take keeps the MIT notice of "The ds4.c authors" in the file and in a third-party notice.
  Each kernel still gets a C reference and a test. Its `__dp4a` and per-architecture paths conflict with AGENTS.md
  (no intrinsics, no architecture `#ifdef`s): pc-cuda decides, and asks Matt. Its Q8_0 dense weights are not in this
  plan.

## Not in this plan

- The vision encoder.
- Seeds and trellis codes for the experts.
- An MLX loader.

## See also

- [Metal and CUDA parity](../concepts/parity.md)
- [Plan: SeedLM packs for Qwen3.8-Flash-Next](2026-11-04-qwen38-flash-next.md), the last new architecture
- [Models](../reference/models.md)
