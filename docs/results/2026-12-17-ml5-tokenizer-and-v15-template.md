# NemoChonk-Nano: the tekken tokenizer and the v15 chat template (2026-12-17)

**Result.** The C tokenizer matches mistral-common's Tekkenizer on 29 texts and 25,480 token ids, and it decodes the
ids back to the text. The v15 chat template matches mistral-common on 14 cases, in text and in token ids. The cases
cover system and developer messages, reasoning effort, `[THINK]` chunks, content chunks, consecutive messages, tools,
tool results and tool calls. `nslm-chat` and `nslm-serve` both answer the real model through these paths.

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
| `test_ml5_template` | 14 chat requests, text and ids | PASS |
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
  tiktoken does. `tok_encode_chat` maps the files special-token strings for a rendered chat prompt. `tok_open_model`
  tries `tokenizer.json`, then `tekken.json`.
- The v15 renderer follows the generated template. It includes the per-request `[MODEL_SETTINGS]` reasoning effort,
  tools at the first user turn, consecutive-message merging, `[THINK]` chunks, `[TOOL_CALLS]name[ARGS]{json}` and
  `[TOOL_RESULTS]`.
- `cm_open` selects Mistral when `params.json` loads as an ML5 configuration. Its stop token is `</s>`. The thinking
  tag is `[/THINK]` and the tool-call parser is `tc_parse_mistral`.
- **Gaps:** the C options do not carry v15 `response_format` or `json_schema`. Images and audio are out of scope for
  this text-only step. I did not test `reasoning_budget_tokens` or more than one sequence slot on the real model.
- The start scripts now offer `NemoChonk` (snapshot `9cd610c`). The bash start script test passes. I did not run the
  real 64 GB download or the Windows start script.
- The old HF `tokenizer.json` path is unchanged. Its regression test needs an HF tokenizer that matches
  `tests/data/tokenizer_golden.json`; the local Qwen pack symlinks are stale, so this check did not run.
