# NemoChonk-Nano: the tekken tokenizer and the v15 chat template (2026-12-17)

**Result.** The C tokenizer matches mistral-common's Tekkenizer on 29 texts and 25,480 token ids, and it decodes the
ids back to the text. The v15 chat template matches mistral-common on 17 cases, in text and in token ids. The cases cover system and
developer messages, reasoning effort, `[THINK]` chunks, content chunks, consecutive messages, tools, tool results and
tool calls. Three cases put control-token spellings in message text. `nslm-chat` and `nslm-serve` both answer the
real model through these paths.

**Status.** Current for review. Not merged.

## Setup

- Machine: M4 Max, 128 GB, macOS 27.3, AC power. The tokenizer and template tests do not use the GPU.
- Model: snapshot `9cd610c` of
  [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and
  its `tekken.json` (version v15).
- Reference: mistral-common 1.13.1 in a scratch venv.
- Code: `mac/ml5`, this review state on top of `d28a124`.

```sh
ML5_DIR=$SNAP out/bin/test_ml5_tokenizer
ML5_DIR=$SNAP out/bin/test_ml5_template
out/bin/test_tool_calls
```

The golden files come from `tools/ml5_tokenizer_golden.py $SNAP/tekken.json` and
`tools/ml5_template_golden.py $SNAP/tekken.json`.

## Results

| Test | Cases | Result |
|---|---|---|
| `test_ml5_tokenizer` | 29 texts, 25,480 ids, 4 threads x 3 rounds | PASS |
| `test_ml5_template` | 17 chat requests, text and ids | PASS |
| `test_tool_calls` Mistral cases | 5 | PASS |

| Real-model smoke | Result |
|---|---|
| `nslm-chat --model $SNAP --max-tokens 8 "Hi"` | 16 prompt ids, 8 generated tokens, 31.8 tokens a second |
| `nslm-serve` `POST /v1/chat/completions` | 16 prompt tokens, 8 completion tokens, `reasoning_content` set |
| the same request with `stream: true`, 4 tokens | SSE chunks with `reasoning_content`, then `[DONE]` |

The chat smoke loaded the model in 8.4 s and reached the first token in 14.2 s. The server smoke used `--ctx 256` and
reached its first token in 0.31 s after load. These are smoke tests, not benchmarks.

## Notes

- `tok_encode` matches `Tekkenizer.encode`. It treats the special-token strings of the file as ordinary bytes, as
  tiktoken does. `tok_encode_chat` maps the files special-token strings at a lower level. The v15 renderer records the
  spans of the markers it inserts (`ct_render_mistral_spans`, `CtSpan`), and `cm_encode` maps only those spans to
  control ids. A message that spells `[/INST]`, `[SYSTEM_PROMPT]`, `[TOOL_CALLS]` or `<s>` stays text. That closes the
  early-turn and fake-system prompt injection that a whole-prompt `tok_encode_chat` allowed. `tok_open_model` tries
  `tokenizer.json`, then `tekken.json`.
- The v15 renderer follows the generated template. It includes the per-request `[MODEL_SETTINGS]` reasoning effort,
  tools at the first user turn, consecutive-message merging, `[THINK]` chunks, `[TOOL_CALLS]name[ARGS]{json}` and
  `[TOOL_RESULTS]`.
- `cm_open` selects Mistral when `params.json` loads as an ML5 configuration. Its stop token is `</s>`. The thinking
  tag is `[/THINK]` and the tool-call parser is `tc_parse_mistral`.
- **Gaps:** the C options do not carry v15 `response_format` or `json_schema`. Images and audio are out of scope for
  this text-only step. I did not test `reasoning_budget_tokens` or more than one sequence slot on the real model.
- The start scripts now offer `NemoChonk` (snapshot `9cd610c`) and name K2-Horizon-MoVA, Qwen3.8-Flash-Next and
  Mistral NemoChonk-Nano in the banner. `tests/test_start_here.sh` passes. I also ran `start/start-here.sh NemoChonk`
  from a fresh clone of `mac/ml5` at `7c5c587`. It built the engine and the ML5 Metal library, checked the snapshot
  files against the HF listing (4 small files downloaded again), loaded the model, ran the greeting chat, wrote
  `run-NemoChonk.sh` and started the server on port 8080. The server answered a 16-token completion at 31.4 tokens a
  second. I repeated the run at `5b155b4`: the greeting printed `Hello` and stopped at 16 tokens, and the API
  answered. The 63 GB shards were already present, so I did not test their download again. The Windows start script
  is not run.
- The NemoChonk greeting in both launchers now uses `--effort low --max-tokens 32` and the text
  `Reply with only the word Hello.`. On the Mac, `nslm-chat` printed `Hello` and stopped after 16 tokens. The Qwen
  path keeps its 64-token `--no-think` greeting.
- `nslm-serve` now uses the model card's ML5 sampling defaults: `top_p` 1.0 and `min_p` 0.005. Its
  `temperature` default stays 1.0. The other models keep `top_p` 0.95 and `min_p` 0.
- The old HF `tokenizer.json` path is unchanged. Its regression test needs an HF tokenizer that matches
  `tests/data/tokenizer_golden.json`; the local Qwen pack symlinks are stale, so this check did not run.
