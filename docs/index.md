# NanoSeedLM documentation

This is the catalog of all pages. Each line gives a link and one sentence about the page. The
[README](../README.md) gives the purpose and the trade-offs. [log.md](log.md) gives the history.

## Concepts

What the methods are, how they work, and their current numbers.

- [SeedLM](concepts/seedlm.md): weights as seeds of an LFSR, the seed search, the kernels, and why seeds are slower.
- [Trellis-coded experts](concepts/trellis.md): experts as a bit stream read through a computed code, the Viterbi
  search, the decode cost, and the KL at 3 and 4 bits.
- [Multi-head latent attention](concepts/mla.md): the conversion from GQA to MLA, the cache, the attention modes, and
  the quality cost.
- [The KV cache](concepts/kv-cache.md): cache sizes, the q8 and rq4 caches of the MLX loader, the fp8 and fp4 caches
  of the engine, and the longest context for each Mac.
- [Metal and CUDA parity](concepts/parity.md): how the two engines stay the same, where they differ, and a feature
  matrix.

## Guides

How to do a task.

- [Build and test](guides/build.md): requirements, build commands and tests for macOS, Windows and Linux.
- [Run and serve](guides/run-and-serve.md): `nslm-chat`, and the `nslm-serve` API, batching and caches.
- [The MLX loader](guides/mlx.md): how to run the models in oMLX and mlx-lm, and how to set long contexts.
- [NVIDIA GPUs](guides/cuda.md): how the CUDA engine fits the model on a small GPU.
- [Make a model folder](guides/make-a-model.md): calibration, seed search and packing.

## Reference

Facts to look up.

- [Models](reference/models.md): the published models, their lineage, and which runtimes load them.
- [Command-line tools](reference/tools.md): each tool and its use.
- [Environment variables](reference/env.md): each variable, its default and its use.
- [The model folder format](reference/model-folder.md): tensor encodings, shard layout and MLA entries.
- [Source layout](reference/source-layout.md): the folders of the repository.
- [Related work](reference/related-work.md): papers and projects on seeds and computed weights.

## Plans

Work that is not done yet, with its gates and hypotheses.

- [2026-12-17: NemoChonk-Nano at base weights](plans/2026-12-17-nemochonk-nano.md): draft. Mistral's 95B MoE with
  MXFP4 experts in the Metal engine, then CUDA. Gated DeltaProduct, sparse MQA, a latent MoE and 3 residual streams.
- [2026-11-04: SeedLM packs for Qwen3.8-Flash-Next](plans/2026-11-04-qwen38-flash-next.md): steps, gates, costs and
  the PLE table choice, for a PC with a 16 GB GPU.
- [2026-11-04: MTP drafts in the CUDA engine](plans/2026-11-04-qwen38-mtp.md): draft. The model's MTP head drafts
  tokens, and one main forward verifies them (+31% on code on the M4 Max).
- [2026-11-05: Trellis-coded experts at 2 to 3 bits](plans/2026-11-05-trellis-experts.md): a QTIP-style trellis code for
  the experts, against Unsloth's quality curve. Gate TA passes at 3 bits.
- [2026-11-05: Qwen3.8-Flash-Next decode on the RTX 4080 near Strata's speed](plans/2026-11-05-qwen38-decode-4080.md):
  draft. Cheaper decode rows: the MTP head in the cache, a matvec by expert, the tail skip, and the CPU for misses.
- [2026-11-05: Trellis-coded dense weights](plans/2026-11-05-trellis-dense.md): draft. The dense weights in the trellis,
  with more bits where the KL needs them, and a KL of each pack as shipped.
- [2026-11-05: An LFSR code for the trellis](plans/2026-11-05-lfsr-trellis.md): draft. The trellis with NanoSeedLM's
  LFSR as its code generator in place of 1MAD, tested on KL and decode speed.
- [2026-11-05: The trellis family on Hugging Face](plans/2026-11-05-release-family.md): current. Three public packs (TCQ4,
  TCQ3-D4, TCQ3) that one `hf download` gets and the engines run, each with its KL as shipped.
- [2026-11-04: A high seed tier that follows the routing](plans/2026-11-04-qwen38-adaptive-tiers.md): draft. The
  engine keeps the session's hot experts in P4 and the rest in S3 or P3.
- [2026-11-04: Three seed packs of Qwen3.8-Flash-Next by RAM size](plans/2026-11-04-qwen38-ram-tiers.md): packs for
  64, 96 and 128 GB of RAM and a 12 GB GPU. Each must match an Unsloth V3.1 pack.
- [2026-11-05: Prompt attention that loads each key tile once for several rows](plans/2026-11-05-qwen38-shared-tile-attention.md):
  stopped: 2.7 times fewer key loads, but 1.7 times slower.
- [2026-11-06: The KV cache of Qwen3.8-Flash-Next in BF16](plans/2026-11-06-qwen4-kv-bf16.md): done on CUDA and Metal.

## Results

Dated measurements. Each page gives the result, its status, the setup and the data.

- [2026-12-17 NemoChonk-Nano CUDA expert staging](results/2026-12-17-ml5-cuda-staging.md)
  compares one and four CPU threads for the first pass and an immediate repeat on the RTX 4080.
- [2026-12-17: NemoChonk-Nano, the Metal engine and the prompt 2 near tie](results/2026-12-17-ml5-metal-engine.md):
  mean KL 5.2e-5 over 421 positions, same greedy text on 2 prompts, and a router near tie at layer 12.
- [2026-12-17: NemoChonk-Nano, the tekken tokenizer and the v15 chat template](results/2026-12-17-ml5-tokenizer-and-v15-template.md):
  the tokenizer and template match mistral-common, and `nslm-chat` and `nslm-serve` answer the real model.
- [2026-12-17: NemoChonk-Nano, Mistral's vLLM fork against our golden](results/2026-12-17-ml5-vllm-reference.md): the
  top token agrees at 96.4% (98.1% with vLLM's MXFP8 weights); each remaining difference is a near tie.
- [2026-12-17: NemoChonk-Nano, the golden and the C reference](results/2026-12-17-ml5-golden-and-reference.md): the torch
  golden has an NLL of 1.34 nats on English, and the C reference matches it to a KL below 1e-9.
- [2026-11-06: MTP drafts in nslm-serve, with sampling](plans/2026-11-06-serve-drafts.md): draft. Speculative sampling with
  the MTP head's drafts, so the server drafts at any temperature with its sampler's distribution.
- [2026-11-06: An nslm-serve that a stranger cannot use](plans/2026-11-06-server-hardening.md): done for v0.1.1. An API key
  off loopback, no wildcard CORS, a loopback Host, sanitizers in CI, hardening flags.
- [2026-11-07: Trellis experts in safetensors shards](plans/2026-11-07-tcq-safetensors.md): done for v0.1.2. The packs
  carry their routed experts in `model-tcq-*` shards, not in `.blkt` bank files, with the same bytes.
- [2026-11-07: An 8-bit PLE table in each pack](plans/2026-11-07-ple-8bit.md): done for v0.1.1. One 8-bit table for
  every runtime, made from Qwen's BF16 table.
- [2026-11-06: MTP drafts that the sampler keeps more often](plans/2026-11-06-draft-acceptance.md): draft. Drafts sampled
  from the head's distribution, as Strata does, and a confidence gate. For the RTX 4080's bar of 60 tokens per second.
- [2026-10-06: GQA seed model against BF16 and Q4](results/2026-10-06-gqa-seed-model.md): seeded experts against
  affine Q4 experts on the original model.
- [2026-10-07: CUDA and Metal measured side by side](results/2026-10-07-cuda-vs-metal.md): RTX 4080 against M4 Max.
- [2026-10-08: MLA kernels on Metal and CUDA](results/2026-10-08-mla-kernels.md): MLA attention speed against GQA.
- [2026-10-08: MLA projections in BF16, Q8, Q4 and seeds](results/2026-10-08-mla-projections.md): encodings for the
  MLA projections, GPTQ, and `v_up`.
- [2026-10-08: Engine KV cache codes](results/2026-10-08-engine-kv-codes.md): `--kv q8`, `fp8` and `fp4`.
- [2026-10-10: Seeds against affine quantization (R-02)](results/2026-10-10-seeds-vs-affine.md): P4 and P3 seeds
  against oMLX oQe, on GQA and MLA, with pre-registered hypotheses.
- [2026-10-11: A fused MLA prompt kernel in the MLX loader](results/2026-10-11-mla-fused-prefill.md): prompt speed at
  32K to 256K, memory, and accuracy, on MLA and hybrid models.
- [2026-11-04: Hadamard rotation and P = 4 seeds on Qwen3.8-Flash-Next](results/2026-11-04-qwen38-rotation-probe.md):
  weight error of 4 experts, with and without rotation and activation weighting.
- [2026-11-04: The seed search over the Qwen3.8-Flash-Next experts](results/2026-11-04-qwen38-seed-search.md): P = 4
  and P = 3 on 4 RTX PRO 6000 GPUs, errors, costs and pack sizes.
- [2026-11-04: The Qwen3.8-Flash-Next seed packs against the 4-bit MLX model](results/2026-11-04-qwen38-kld-vs-4bit.md):
  KL divergence, top-1 agreement and perplexity on wikitext-2.
- [2026-11-04: Qwen3.8-Flash-Next-NanoSeedLM-P3 on the RTX 4080](results/2026-11-04-qwen38-4080-p3.md): decode speed
  with experts in host memory, a VRAM expert cache, and streamed experts.
- [2026-11-04: Qwen3.8-Flash-Next-NanoSeedLM-P3 in mlx-vlm on the M4 Max](results/2026-11-04-qwen38-m4max-mlx-p3.md):
  decode speed and peak memory against a 4-bit affine quantization.
- [2026-11-04: The prompt time of Qwen3.8-Flash-Next on the CUDA engine, by stage](results/2026-11-04-qwen38-prompt-profile.md):
  the PLE prefetch and the grouped expert GEMMs. 1,024 tokens take 7.5 s, not 15.4 s.
- [2026-11-04: Prompt rows of 1,024 and a decode expert prediction](results/2026-11-04-qwen38-prompt-rows-and-prediction.md):
  151 to 541 tokens per second on a 3,703-token prompt. The prediction made decode 4% slower.
- [2026-11-04: CUDA graphs for Qwen3.8-Flash-Next decode](results/2026-11-04-qwen38-cuda-graphs.md): P3 decode 10.6%
  faster on an RTX PRO 6000, with the same text.
- [2026-11-04: Expert cache policies for Qwen3.8-Flash-Next decode](results/2026-11-04-qwen38-cache-policies.md): LRU
  beats LFU and a hot set. The optimum would halve the misses.
- [2026-11-04: Expert cache misses of MTP verify windows](results/2026-11-04-qwen38-verify-windows.md): verify windows
  of 2 to 4 tokens do not reduce the misses for each token.
- [2026-11-04: Qwen3.8-Flash-Next decode with affine, P4 and P3 experts](results/2026-11-04-qwen38-decode-by-format.md):
  P3 46.1, affine 42.4, P4 40.0 tokens per second on one GPU.
- [2026-11-04: Layer-major prompt passes for Qwen3.8-Flash-Next](results/2026-11-04-qwen38-prompt-passes.md): 549 to
  977 tokens per second on a 15,922-token prompt.
- [2026-11-04: Seed layouts against Unsloth's tensors on one layer](results/2026-11-04-qwen38-seed-probe.md): 3-bit
  seeds have 16% more weighted error than IQ3_XXS. Gate G6 fails.
- [2026-11-04: Expert use by text domain](results/2026-11-04-qwen38-routing-domains.md): a hot third of the experts
  serves 80% to 93% of its own text's router choices, and 20% to 63% of another domain's.
- [2026-11-04: Seed packs and Unsloth packs against BF16](results/2026-11-04-qwen38-kld-vs-bf16.md): P4 0.0408 at
  4.50 bits is on Unsloth's curve. P3 0.0600 at 4.00 bits is 18% above it. Gate G5 passes.
- [2026-11-04: Hybrid P3 / P4 seed packs](results/2026-11-04-qwen38-hybrid-tiers.md): at 4.17 bits, 0.054 with a
  random or `down_proj` third in P4, 0.0450 with the in-domain hot third.
- [2026-11-04: 3-bit seeds (S3) for the 64 GB class](results/2026-11-04-qwen38-s3-tier.md): S3 alone 0.142, twice
  UD-IQ3_XXS. With the text's own hot third in P3, 0.0765 at 3.35 bits.
- [2026-11-04: Long-prompt prefill by stage](results/2026-11-04-qwen38-prefill-stages.md): 1,026 to 1,234 tokens per
  second on a 15,922-token prompt (RTX PRO 6000), from the attention kernel and one pass for the context.
- [2026-11-04: A high seed tier that follows the routing](results/2026-11-04-qwen38-tier-sim.md): a simulation. At
  10.4 GB the tier serves 64% to 71% of router choices and loads 3 to 5 experts for each token.
- [2026-11-05: Prefill with larger chunks and an expert prefetch](results/2026-11-05-qwen38-prefill-chunks.md): 1,343
  to 2,801 tokens per second on a 15,922-token prompt (RTX PRO 6000), 1,571 on an A100 at 29,120 tokens.
- [2026-11-05: cp.async attention, merged GEMMs and a register router](results/2026-11-05-qwen38-merged-gemms.md):
  2,801 to 3,403 tokens per second on 15,922 tokens, 3,423 at 29,120, and decode 44.0 to 54.2 (RTX PRO 6000).
- [2026-11-05: One-pass prompt attention and the same quality](results/2026-11-05-qwen38-one-pass-attention.md): 3,660
  tokens per second at 29,120 tokens (RTX PRO 6000), 1,879 on an A100. KL against the 4-bit model unchanged.
- [2026-11-05: Prompt chunks of 16,384 rows on large GPUs](results/2026-11-05-qwen38-rows-by-vram.md): 4,222 tokens
  per second at 29,120 tokens and 4,165 at 15,922 (RTX PRO 6000), the default on GPUs of 64 GB or more.
- [2026-11-05: P3 against llama.cpp UD-Q3_K_XL](results/2026-11-05-qwen38-vs-llamacpp.md): experts in host memory,
  4,222 and 53.8 tokens per second against 793 and 9.9. All in VRAM, 4,418 and 87.6 against 5,130 and 114.
- [2026-11-05: Faster decode norms and RoPE; the expert copy is PCIe-bound](results/2026-11-05-qwen38-decode-small-kernels.md):
  P3 decode 54.6 to 56.5 tokens per second (8 GB cache, RTX PRO 6000), the same text. More copy blocks do not help.
- [2026-11-05: Long-context decode 34% faster](results/2026-11-05-qwen38-long-context-decode.md): after 15,975
  tokens, P3 decode 43.8 to 58.8 tokens per second (split-key attention, 8-bit QSA top-k). Decode-row KL unchanged.
- [2026-11-05: Prompt attention over 4 rows' shared key tiles is slower](results/2026-11-05-qwen38-shared-tile-attention.md):
  480 to 805 ms at 15,922 tokens with 2.7 times fewer key loads. Reverted.
- [2026-11-05: MTP drafts on the RTX 4080: the same text, not faster](results/2026-11-05-qwen38-mtp-4080.md): P3 code
  29.7 tokens per second without drafts, 27.6 to 28.9 with 1 to 3. Each verify row pays its expert copies again.
- [2026-11-05: The RTX 4080 PC: CPU seed rate and streamed experts](results/2026-11-05-qwen38-4080-cpu-and-streamed.md):
  P3 on the 5800X3D at 20.7 G weights/s, so a CPU share saves at most about 6 of 34 ms a token. Streamed decode 14.7 to 19.8.
- [2026-11-05: PLE rows on a thread pool](results/2026-11-05-qwen38-4080-ple-pool.md): P3 decode on the RTX 4080 30.30
  to 33.17 tokens per second, and 37.69 with the automatic cache and the display reserve.
- [2026-11-05: MTP drafts on the M4 Max](results/2026-11-05-qwen38-mtp-m4max.md): P3 code 31% to 37% faster with 1 to 3
  drafts, chat 1% to 20%, the same text.
- [2026-11-05: MTP drafts on the M4 Max, again](results/2026-11-05-qwen38-mtp-m4max-rerun.md): after the day's Metal
  kernels, P3 code 48.9 -> 61.5 tokens per second with 1 draft, chat 47.2 -> 57.5, the same text.
- [2026-11-05: MTP drafts on the RTX 4080, again](results/2026-11-05-qwen38-mtp-4080-rerun.md): after the PLE and RAM
  fixes, drafts are 14% to 27% slower. Each verify row pays the PCIe copies of its missed experts.
- [2026-11-05: Strata on the RTX 4080 PC](results/2026-11-05-strata-4080-probe.md): IQ3_S at 85 tokens per second with
  MTP and 57 without. A step costs 10.5 ms + 7.1 ms a row, against our 9 ms + 25 ms.
- [2026-11-05: P3H, the MTP head with P = 3 seed experts](results/2026-11-05-qwen38-p3h-head.md): on the RTX 4080 the
  head joins the expert cache. Code with drafts is 8% to 9% faster, but drafts still lose there. No gain on the M4 Max.
- [2026-11-05: MTP drafts in nslm-chat on the M4 Max](results/2026-11-05-qwen38-mtp-chat-m4max.md): `Q4E_DRAFTS=2`
  decodes P3 code at 69.6 tokens per second, against 47.8 without drafts, with the same text. Chat: +8.5% at 1 draft, -13% at 3.
- [2026-11-05: The tail skip and the CPU tail on an RTX PRO 6000](results/2026-11-05-qwen38-tail-hf.md): the tail skip
  fails gate DL at R = 7 to 9. The CPU tail keeps the KL but halves decode there: one P3 expert is 1.6 ms of one core.
- [2026-11-05: The CPU tail on the RTX 4080](results/2026-11-05-qwen38-cpu-tail-4080.md): 14% and 27% slower at 1 and 2
  CPU experts a layer. A CPU expert costs more than the PCIe 4 copy it saves.
- [2026-11-05: Trellis-coded experts: weight error](results/2026-11-05-trellis-probe.md): at 3.1 and 4.1 bits a trellis
  has less weighted error than ggml's IQ3_S (3.44 bits) and IQ4_XS (4.25 bits). It saves about 0.4 to 0.5 bits a weight.
- [2026-11-05: Trellis-coded experts against BF16: KL](results/2026-11-05-trellis-kld.md): at 4.125 bits the KL is
  0.0398, 16% below Unsloth's curve and below P4's. At 3.125 bits it is 0.0765, near the curve. A Q8_0 PLE table adds no KL.
- [2026-11-05: Trellis packs at 2 to 4 bits and Unsloth's curve, corrected](results/2026-11-05-trellis-mixes.md): 16%
  and 17% below the curve at 3.125 and 4.125 bits. `down_proj` at K = 4 gives 0.0619 at 3.46 bits.
- [2026-11-05: Trellis experts on the RTX 4080: decode and prompt against P3](results/2026-11-05-trellis-speed-4080.md):
  the mix with P3's KL decodes 27% faster and reads prompts 22% faster. K = 3 is 43% and 61% faster.
- [2026-11-05: Trellis experts on the M4 Max: decode and prompt against P3](results/2026-11-05-trellis-speed-m4max.md):
  about 2% faster than P3, prompts at its speed. K = 4 has a third less KL at P3's speed.
- [2026-11-05: The VRAM reserve on the RTX 4080](results/2026-11-05-vram-reserve-4080.md): 1,024 MB instead of 2,560 on
  a display GPU gives the expert cache about 20% more slots and decode 8% to 9% more speed.
- [2026-11-05: Trellis K = 3 on the M4 Max: the pages that a session uses](results/2026-11-05-trellis-ple-working-set-m4max.md):
  K = 3 needs 51.2 GB of resident weights. The 32 GB PLE table stays on the SSD, and 13,000 tokens read 5.0 GB of it.
- [2026-11-05: The LFSR code against 1MAD at L = 12](results/2026-11-05-lfsr-trellis-probe.md): weight error within
  0.6% at K = 3, and 1.5% higher for `down_proj` at K = 4.
- [2026-11-05: MTP drafts with trellis experts on the RTX 4080](results/2026-11-05-drafts-trellis-head-4080.md): with
  the head in trellis banks, drafts break even (-2% to +5%), against -6% to -12% before.
- [2026-11-05: Trellis codes from tables on the M4 Max](results/2026-11-05-table-code-metal.md): slower than the
  computed 1MAD. An LFSR code through two tables makes the gathers about 60% slower.
- [2026-11-05: Packs as shipped](results/2026-11-05-dense-as-shipped.md): the 4-bit MLX dense weights triple the KL
  (P3 0.182, the trellis mix 0.185, against 0.060 and 0.062 with Q8_0 dense weights).
- [2026-11-05: The release packs as shipped](results/2026-11-05-release-as-shipped.md): with 8-bit dense weights, KL
  0.0415 (TQ4), 0.0638 (TQ3-D4) and 0.0778 (TQ3), 2% to 4% above Q8_0 dense weights.
- [2026-11-06: The release packs from the Hub on the RTX 4080](results/2026-11-06-release-downloads-4080.md): the same
  text in two runs. TQ3-D4 decodes at 39.6 tokens per second with 8-bit dense weights (54.4 with 4-bit), TQ3 at 43.
- [2026-11-06: VRAM that grows with the context on the RTX 4080](results/2026-11-06-context-vram-4080.md): passes of
  8,192 rows at 32K give 474 more cache slots, decode +8% and prompts +43% to +47%. The default under 32 GB of VRAM.
- [2026-11-06: The release packs from the Hub on the M4 Max](results/2026-11-06-release-downloads-m4max.md): TQ4 at 38
  to 42 tokens per second, 67 to 69 with 2 drafts. oMLX 49, and 81 to 84 with MTP. The macOS archive passes gate RE.
- [2026-11-06: The KV cache of Qwen3.8-Flash-Next in BF16](results/2026-11-06-qwen4-kv-bf16.md): +379 slots and decode
  +5.7% on the RTX 4080 at 32K, a 15K prompt +5% to +6% on the M4 Max. The KL change is at the noise floor.
- [2026-11-06: The KL of the 4-bit PLE table](results/2026-11-06-ple-table-kld.md): 0.0060 more than Unsloth's Q8_0
- [2026-11-06: P4 as shipped against BF16](results/2026-11-06-p4-as-shipped-kld.md): KL 0.169, most of it from the 4-bit dense weights
- [2026-11-07: The 8-bit PLE table](results/2026-11-07-ple8-encoding.md): 0.88 times Q8_0's row error, the 4-bit table 15 times
- [2026-11-07: Trellis experts in safetensors shards](results/2026-11-07-tcq-safetensors.md): the same text as the `.blkt`
  packs in the Metal engine and mlx-vlm, the same logits on CUDA, decode within 0.7%
- [2026-11-07: The 8-bit PLE table in the CUDA engine](results/2026-11-07-ple8-engine-kl-4080.md): 35% closer to the Q8_0 table's run than the 4-bit table
  table (0.0199 to 0.0259 on Q8_0). The start scripts take the Q8_0 table by default.
- [2026-11-06: The PLE rows on a host pool on the M4 Max](results/2026-11-06-ple-pool-m4max.md): the same text, no speed
  beyond the noise. The host reads the rows of 256 tokens in 5 to 17 ms.
- [2026-11-06: MTP drafts in nslm-serve on the M4 Max](results/2026-11-06-draft-gates-m4max.md): 2 drafts at a limit of 0.3
  are 32% faster at temperature 0, with the same text, and 16% faster at 1.0.
- [2026-11-06: MTP drafts in nslm-serve on the RTX 4080](results/2026-11-06-draft-gates-4080.md): sampled drafts keep 63%
  to 84%, but decode only breaks even. Gates SC and GB fail, GA passes.
- [2026-11-06: TCQ3 on a 12 GB GPU](results/2026-11-06-tcq3-12gb.md): emulated on the RTX 4080, 27 tokens per second.
- [2026-11-06: Long decode and long prompts on the M4 Max](results/2026-11-06-long-bench-m4max.md): TCQ4 on the stock
  path decodes about 39 tokens per second to 30K of context. The Q8_0 PLE table costs 0% to 4%.
- [2026-11-06: Long decode and long prompts on the RTX 4080](results/2026-11-06-long-bench-4080.md): 4,096 tokens
  at 44 (TCQ3), 38 (TCQ3-D4) and 31 (TCQ4) tokens per second, and 42, 36 and 30 after 30K tokens.

## For contributors and agents

- [AGENTS.md](../AGENTS.md): the rules for this documentation and for the code.
- [llms.txt](../llms.txt): a short entry point for AI agents.
