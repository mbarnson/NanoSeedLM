# NemoChonk-Nano: Mistral's vLLM fork against our golden (2026-12-17)

**Result.** Mistral's vLLM fork on one H200 and our float32 golden agree on the top token at 96.4% of 421 positions.
The gate asked for 99%, so gate NA item 4 fails as pre-registered. vLLM on Hopper serves the scaled projections with
MXFP8 weights. With the same weights, the golden agrees at 98.1%, with a median KL of 0.0005 or less. Each remaining
difference is a near tie.

**Status.** Current.

## Setup

- vLLM: [mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) at `16916ca`,
  installed with precompiled binaries on the image `vllm/vllm-openai:nightly-5443de9e` (Python 3.14, torch 2.14.0,
  CUDA 13.2). One H200 on HF Jobs (flavor `h200`), `enforce_eager`, text only, `max_model_len` 4096.
- vLLM's kernels on Hopper (from its log): BF16 for the GDP projections and the embeddings,
  `HummingMxfp8LinearKernel` (MXFP8 weights, inputs not quantized) for the 88 scaled projections, and
  `HummingIndexedExperts` (MXFP4 weights, inputs not quantized) for the routed experts.
- Model: snapshot `9cd610c`, the 4 prompts of [the golden and the C reference](2026-12-17-ml5-golden-and-reference.md)
  (3 chats of 27 to 31 tokens and an English text of 333 tokens), as token IDs.
- vLLM gives the top 20 log-probs at each position, and 160 greedy tokens of each chat. The KL below is over vLLM's
  top 20 only, so it is an approximation (it can be slightly below 0).
- Code: `mac/ml5`, `tools/hf_ml5_vllm.py` and `tools/ml5_golden.py --w8`.

```sh
python tools/hf_ml5_vllm.py run out/ml5/prompts.json --flavor h200 --timeout 90m
hf jobs logs JOB > out/ml5/vllm.log
python tools/ml5_golden.py logits $SNAP out/ml5/prompts.json out/ml5/golden_w8.safetensors --w8
python tools/hf_ml5_vllm.py compare out/ml5/vllm.log out/ml5/golden.safetensors out/ml5/greedy.txt
python tools/hf_ml5_vllm.py compare out/ml5/vllm.log out/ml5/golden_w8.safetensors
```

## Results

| Golden | Same top token | Median KL by prompt | Mean KL by prompt |
|---|---|---|---|
| BF16 weights (the default) | 406 of 421 (96.4%) | 0.0013 to 0.0021 | 0.0034 to 0.0615 |
| MXFP8 for the scaled weights (`--w8`) | 413 of 421 (98.1%) | 0.0000 to 0.0005 | -0.0001 to 0.0082 |

The mean KL of 0.0615 comes from one position of chat 3, where vLLM's top 20 hold 20% of the mass.

| Position (`--w8` golden) | vLLM's top token, gap to its second | The golden's top token, gap to its second |
|---|---|---|
| Chat 2, row 18 | `".` 0.002 nats | `"` 0.003 nats |
| Chat 2, row 26 | ` a` 0.069 | ` ha` 0.039 |
| Chat 2, row 27 | ` over` 0.505 | ` under` 0.131 |
| Text, row 40 | ` slow` 0.184 | ` have` 0.348 |
| Text, row 279 | ` during` 0.043 | ` by` 0.029 |
| Text, row 281 | ` Moon` 0.047 | ` lunar` 0.052 |
| Text, row 298 | ` which` 0.065 | ` maria` 0.157 |
| Text, row 330 | `.` 0.147 | ` plains` 0.010 |

| Chat | Greedy tokens the same as the golden's |
|---|---|
| 1, the capital of France | The first 42 of 58. Both answer "The capital of France is Paris." and end |
| 2, a haiku | The first 20 of 160. Both count syllables in the `[THINK]` span |
| 3, mixture of experts | The first 28 of 160. Both draft three sentences on routers and sparse experts |

| Job | GPU time (from its log) | Outcome |
|---|---|---|
| `6b2442d6` (cpu-basic) | Seconds | Probe: the job's command replaces the image's entrypoint |
| `6b24432a` | 57 s | The fork reads the shards from a local folder, not a repository name |
| `6b24445b` | 124 s | The script started vLLM's engine without a `__main__` guard |
| `6b244578` | 293 s | Done: model download 56 s, load 244 s, scoring 14 s |

The 3 H200 runs took about 8 minutes of GPU time, about $0.80 at $5.00 per hour.

## Notes

- Item 4 fails as pre-registered: 96.4%, not 99%. The KL part of the gate passes (the mean over the 421 positions is
  0.008 with the BF16 golden).
- The failure comes mostly from the MXFP8 weights of vLLM's Hopper path. With the same weights, the differences
  fall from 15 to 8. Each of the 8 that stay is a near tie in both models, and each model gives the other's top token
  almost the same log-prob (for example -1.18 against -1.16). vLLM computes in BF16 and the golden in float32, which can
  explain differences of this size.
- A misread of the architecture would give large KLs at most positions and different text. The greedy texts agree in
  content, and the medians are below 0.002.
- This is the only check against Mistral's own code. With [ds4's reading](../plans/2026-12-17-nemochonk-nano.md), it
  supports our C reference.
- The engines keep BF16 weights. vLLM serves MXFP8 for the scaled weights on Hopper and Blackwell. A `--w8` path in the
  engines would follow vLLM more closely and read half the bytes of those weights. The plan can test it later.
- HF's job logs cut lines at 16,384 characters and can add an empty line in a cut record. `compare` joins the pieces.
