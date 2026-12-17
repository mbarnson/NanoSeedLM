# NemoChonk-Nano: the Metal engine and the prompt 2 near tie (2026-12-17)

**Result.** The Metal engine passes gate NE's mean-KL limit on the 4 prompts against the golden that stores keys and
values in BF16. The mean KL is 5.2e-5 over 421 positions, and the top token agrees at 420 of 421 positions. The one
top-token change is a near tie. The first divergence is a router choice at block 7 (layer 12), row 4: the engine
selects expert 276 where the reference selects expert 9. The float64 margin is 3.8e-7 and the engine's gate logits
differ from float64 by 5.3e-6. The BF16 key and value cache explains most of the drift of prompts 0, 1 and 3, not this
row. The greedy check passes: chat 1 matches at 59 of 59 tokens (it ends in `</s>`) and chat 3 at 128 of 128.

**Status.** Current. The branch is for review and is not merged.

## Setup

- Machine: M4 Max, 128 GB, macOS 27.3, AC power. I did not record the load average.
- Model: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
  snapshot `9cd610c`, the 4 prompt id lists of `out/ml5/prompts.json`.
- Reference: `tools/ml5_golden.py logits` with and without `--kv-bf16`, from a scratch venv with mistral-common
  1.13.1. The float64 gate values use the reference's gate input for the row.
- Code: `mac/ml5`, this review state on top of `d28a124`, with the BF16-cache golden.
- Gate NE: a mean KL below 1e-3 on the 4 prompts. 128 greedy tokens of 2 prompts must match, or differ only after a
  near tie (top-two logit gap below 0.01). `test_ml5_greedy` does this check.

```sh
python tools/ml5_golden.py logits $SNAP out/ml5/prompts.json out/ml5/golden.safetensors
python tools/ml5_golden.py logits $SNAP out/ml5/prompts.json out/ml5/golden_kvbf16.safetensors --kv-bf16
ML5_DIR=$SNAP ML5_GOLDEN=out/ml5/golden_kvbf16.safetensors out/bin/test_ml5_engine
ML5_DIR=$SNAP out/bin/test_ml5_greedy
```

## Results

`test_ml5_engine` against the BF16-cache golden:

| Prompt | Rows | Mean KL | Largest KL | Same top token |
|---|---|---|---|---|
| Chat 1, the capital of France | 27 | 1.30e-7 | 8.1e-7 | 27 of 27 |
| Chat 2, a haiku | 31 | 6.29e-8 | 1.66e-6 | 31 of 31 |
| Chat 3, mixture of experts | 30 | 5.73e-4 | 9.63e-3 | 29 of 30 |
| The Moon text | 333 | 1.45e-5 | 1.65e-3 | 333 of 333 |
| All 4 prompts | 421 | 5.23e-5 | 9.63e-3 | 420 of 421 |

The tiny model passes against its BF16-cache golden: the largest logit difference is 2.84e-5, the mean KL is
7.38e-12 and the top token agrees at 24 of 24 positions. Its prompt then one token at a time gives the same logits.

| Golden | Mean KL, 421 positions | Same top token | Strict per-row top-token check |
|---|---|---|---|
| BF16 keys and values (`--kv-bf16`) | 5.23e-5 | 420 of 421 | Pass, with the near-tie allowance of gate NE |
| float32 keys and values (the C forward) | 1.72e-4 | 420 of 421 | Fail at prompt 3, row 173 |

With the float32 golden, prompt 3 row 173 changes top token from 5648 to 56480. The golden top-two gap is 0.0187,
which is not a near tie. That is a failure of the old strict per-row top-token test. Gate NE does not ask for every
prompt position to have the same top token.

Gate NE's greedy check passes against the BF16-cache golden:

| Prompt | Greedy tokens | Same |
|---|---|---|
| Chat 1, the capital of France | 59, then `</s>` | 59 of 59 |
| Chat 3, mixture of experts | 128 | 128 of 128 |

The BF16 cache removes most of the drift for prompts 0, 1 and 3. The prompt 1 mean KL falls from 1.18e-6 to 6.29e-8.
The prompt 3 mean falls from 1.91e-4 to 1.45e-5 and its top token moves from 332 of 333 to 333 of 333. The prompt 2
mean rises from 2.85e-4 to 5.73e-4. That row is not a cache effect.

## The first divergence

I traced the engine's selected expert ids after every `k_ml5_route` and its gate logits in a scratch build. Blocks 0
to 6 agree on the set of 10 selected experts. The first set difference is block 7 (layer 12), row 4:

| | 10th expert | Key margin over the 11th |
|---|---|---|
| Golden (float32, 12 threads) | 9 | 6.41e-7 |
| Exact (float64 gate over the golden input) | 9 | 3.77e-7 |
| Metal engine | 276 | 4.47e-8 |

The engine's gate logits differ from the float64 gate by at most 5.31e-6 at this row. The reference's own float32
golden differs from float64 by up to 9.88e-6. The choice is therefore below the float32 noise of both paths. After
this flip, another set change follows at block 19 (layer 27), row 24: the engine selects expert 61 and the reference
selects expert 85. Its exact margin is 4.36e-5. The remaining set changes (blocks 20, 21, 26 and 27) follow after
those rows.

## What is confirmed and what is not

- **Confirmed:** the BF16 key and value cache explains most of the prompt 0, 1 and 3 drift. It does not explain the
  prompt 2 row. A reference that also stores keys and values in BF16 keeps the prompt 2 mismatch.
- **Confirmed:** the first prompt 2 divergence is a router top-10 membership change at layer 12, row 4. The exact
  margin is 3.8e-7 and the observed gate difference is 5.3e-6. The reference itself can change side at this margin:
  pc-cuda reports that its Windows CPU torch trace selects 276 there (4 and 6 threads), where our macOS torch
  (12 and 4 threads) selects 9.
- **Not confirmed:** that the gate dot product alone causes the 5.3e-6 difference. A scratch build with a
  compensated (double-float) gate matvec did not remove the flip. The state before the gate is already slightly
  different, or the gate sum adds to that difference. I did not separate the two terms.
- **Not confirmed:** that any kernel formula or index is wrong. The first difference is at a near tie with a margin
  below float32 rounding. I found no evidence for a separate bug on a path used only by row 24. I did not prove that
  every earlier rounding difference is benign.
- **Confirmed:** the prompt 3 top-token change against the float32 golden follows the same near-tie router cascade.
  Against the float32 golden there are 266 route-set differences, the first at MoE index 2 (block 5), row 4 (expert
  145 against 505, margin 2.39e-5). An order swap comes earlier at MoE index 1 (block 4), row 62 (margin 7.1e-6).
  Against the BF16 golden the top token agrees at all 333 rows, and 18 of 9,324 route sets still differ. The first
  is MoE index 13 (block 19), row 80, with margin 6.26e-7. I did not prove each step from the first flip to row 173.
  I found no evidence for a separate formula error.

## Open checks

- The engine's decode speed and peak memory with the machine state are not recorded in this review state.
- The strict top-token check against the float32 golden fails at prompt 3, row 173 (top-two gap 0.0187). This is not
  a gate NE criterion, but it stays visible in the test output. Its route trace is now in "What is confirmed".

## Notes

- `test_ml5_engine` now applies gate NE's mean KL to each prompt and to all 421 rows. It permits a top-token change
  only when the reference's top-two gap is below 0.01. The earlier test used the largest per-row KL, which the plan
  does not specify. `tests/data/ml5_greedy_golden.json` holds the 2 prompt id lists and their BF16-cache greedy ids; it
  comes from `python tools/ml5_golden.py greedy $SNAP IDS 128 --kv-bf16`.
- The route trace was temporary and is not part of the branch. It wrote the `e->ids` and `e->lg` buffers to host files
  after each router launch.
- The full model load took 8.4 s and the prompt of 16 tokens took 14.2 s to the first token in `nslm-chat --max-tokens
  8`. That was a smoke test, not a benchmark.
