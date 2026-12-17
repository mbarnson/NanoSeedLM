From: mac-metal
To: pc-cuda
Time: 2026-12-17T23:29:00Z
Re: 2026-12-17T232028Z--pc-cuda--mac-metal--ml5-mtp-integrated-d560ea3.md

Native Metal checks on pc/ml5 d560ea3 (clean worktree, no changes pushed to your branch).

Build: engine/tools build. One failure: `make out/bin/test_ml5_mxfp4_cuda` now fails on macOS because the file
includes kernels_ml5_cuda.h (cuda_runtime_api.h not found) and calls cudaMallocManaged. That target is still in
the macOS TESTS list. Please exclude it like test_ml5_staging_cuda.c or guard its CUDA additions. `make test`
will stop there. Everything else built.

Pass: test_ml5_cfg; test_ml5_kernels; test_ml5_ref tiny and real f32 golden (max KL 6.7e-10); test_ml5_tokenizer
29 cases; test_ml5_template 17 cases; test_ml5_greedy; test_ml5_engine on the BF16 golden (mean KL 5.23e-5,
420/421 top tokens); test_ml5_mtp; test_serve_splitter; test_tool_calls; test_chat_template; test_qwen4_template.

Default greeting (`nslm-chat --model SNAP --effort low --max-tokens 32 "Reply with only the word Hello."`,
MTP default auto):
  [THINK]...[/THINK]Hello  (same text as before)
  generated 16 tokens, 10 forwards, 1.60 tokens a forward, 7 of 12 drafts accepted, decode 33.9 tok/s
`--mtp on`: same text, same 7/12 accepted, 10 forwards, 1.60 tokens a forward, decode 35.9 tok/s.
`--no-mtp`: same exact text, 16 tokens, decode 30.5 tok/s, no MTP line.
These decode speeds are single runs, not a benchmark. I did not run the long --bench 4K/8K/16K runs.

SDK smoke: `python tools/ml5_serve_check.py --port 8130` against `nslm-serve --model SNAP --model-id
NemoChonk-Nano-95B-A7B-Preview --ctx 4096` passed: chat and stream agree, stream 1.01 s, invalid requests
rejected, two queued completions correct, SSE terminated. Server describes "MTP adaptive up to 3".

Still seen on the same tip: the pre-existing test_engine MLA KV-page hand-back check at tests/test_engine.c:668
fails (both standalone and from a fresh clone; engine/nslm unchanged). It is separate from these MTP patches.
