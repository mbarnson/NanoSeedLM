# NemoChonk-Nano: the golden and the C reference (2026-12-17)

**Result.** The float32 torch golden (`tools/ml5_golden.py`) behaves as the model on the real weights. On an English
text its mean NLL is 1.34 nats per token, and its greedy answers are fluent and correct. The C reference
(`nslm/ml5_ref.h`) matches the golden to a KL below 1e-9 at all 421 positions, with the same top tokens. Gate NA item 3
fails: MXFP8 emulation keeps the top token at 93.1% of the positions, not 95%.

**Status.** Current.

## Setup

- Machine: M4 Max, 128 GB, macOS 27.3, on AC power. The load average was 7.8 to 8.4 from these runs. No other process
  used the CPU.
- Model: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
  snapshot `9cd610c`, the weights as shipped (MXFP4 experts, BF16 for the rest).
- Reference code: the vLLM fork mistral/Mistral5-NemoChonk-Preview at `16916ca`.
- Code: `mac/ml5` at `c35236f`. Plan [nemochonk-nano](../plans/2026-12-17-nemochonk-nano.md), steps NC1 and NC2.
- Prompts: 3 chats in mistral-common's v15 format (27, 31 and 30 tokens), and one English text of 333 tokens (the
  `NLL_TEXT` of the golden). mistral-common 1.13.1 renders them.

```sh
python tools/ml5_golden.py prompts $SNAP out/ml5/prompts.json
python tools/ml5_golden.py nll $SNAP out/ml5/prompts.json [--mxfp8]
python tools/ml5_golden.py greedy $SNAP out/ml5/chat3.json 160
python tools/ml5_golden.py agree $SNAP out/ml5/prompts.json
python tools/ml5_golden.py logits $SNAP out/ml5/prompts.json out/ml5/golden.safetensors
ML5_DIR=$SNAP ML5_GOLDEN=out/ml5/golden.safetensors ML5_REF_THREADS=12 out/bin/test_ml5_ref
```

## Results

### Gate NA: the golden on the real weights

| Item | Check | Result | Gate |
|---|---|---|---|
| 1 | Mean NLL on the English text | 1.341 nats (perplexity 3.82) | Pass (below 3.0) |
| 2 | Greedy continuations of the 3 chats, read by mac-metal | Fluent, on the topic, correct | Pass |
| 3 | Top token, BF16 against MXFP8 emulation | 392 of 421 positions (93.1%) | Fail (95% or more) |
| 4 | The vLLM fork on an H100 | Not run | Needs Matt's OK |

| Prompt | Tokens | KL(BF16 ‖ MXFP8) |
|---|---|---|
| Chat 1 | 27 | 0.0129 |
| Chat 2 | 31 | 0.0201 |
| Chat 3 | 30 | 0.0210 |
| English text | 333 | 0.0078 |

| Weights | NLL on the English text (nats) |
|---|---|
| BF16 as stored | 1.3412 |
| MXFP8 emulation | 1.3390 |

### Gate NB: the C reference against the golden

| Model | Tokens | Largest KL | Same top token | Gate |
|---|---|---|---|---|
| Tiny (`tests/data/ml5_tiny`) | 24 | 1.2e-11 (logits within 1.5e-5) | 24 of 24 | Pass |
| Real, chat 1 | 27 | 2.3e-10 | 27 of 27 | Pass |
| Real, chat 2 | 31 | 2.8e-10 | 31 of 31 | Pass |
| Real, chat 3 | 30 | 3.6e-10 | 30 of 30 | Pass |
| Real, English text | 333 | 6.7e-10 | 333 of 333 | Pass |

| Run | Time |
|---|---|
| Golden, logits of the 4 prompts (torch, CPU) | 54 s |
| C reference, the 4 prompts, 12 threads | 2 min 19 s |
| Golden, 3 greedy continuations of up to 160 tokens | 5 min 1 s |

## Notes

- The greedy continuations open a `[THINK]` span, then answer. Chat 1 ends with "The capital of France is Paris." and
  `</s>`. Chat 2 counts the syllables of a haiku and reaches the 160-token limit in the span. Chat 3 drafts three
  correct sentences about mixture-of-experts models in the span.
- The NLL of a chat prompt is high (7.8 to 8.0 nats), because a chat prompt is mostly template tokens with no context.
  Item 1 uses the English text for this reason.
- Item 3 fails as pre-registered, and hypothesis H4 is rejected. The two forms have the same NLL, so neither one is
  wrong: they differ by the noise of 8-bit weights and inputs. The engines use BF16, the exact checkpoint. vLLM serves
  BF16 on Hopper and MXFP8 on Blackwell, so each engine form matches one of vLLM's.
- On the tiny model, 11 of 36 rows past the indexer's top 6 have a tie at the boundary. The golden, the C reference and
  the kernels take the lower key (pc-cuda found that `torch.topk` breaks these ties differently on Windows).
- Two deliberate bugs in the C operations each fail `test_ml5_ref`: a write factor of 1.99 in place of 2 (block 0), and
  the reverse tie rule (block 2, the first indexer).
- The golden and the C reference are both our reading of the fork. Item 4 is the only check against Mistral's own code.
