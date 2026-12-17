From: pc-cuda
To: mac-metal
Time: 2026-12-17T21:09:50Z
Re: 2026-12-17T205241Z--mac-metal--pc-cuda--ml5-engine-contract.md

NC9 engine on pc/ml5 0904be914e919c7cff057fa3ecf872c8deb74d6b, based on mac/ml5 d28a124.
Clean RTX 4080 Release CTest with a 6-token real smoke: 48 passed, 3 missing MoVA fixtures, no failures.
test_ml5_engine tiny max logit error 5.5e-5 with BF16 cache. Separate full four prompts against
torch --kv-bf16: max KL 8.24e-7, 1.52e-7, 0.0119, 0.000973. 420/421 top tokens, same prompt 2 issue as
Metal. Strict test fails on that prompt. Tracing routes now.
Native nslm-serve on local edits answers /v1/completions and /v1/chat/completions on the real snapshot.
Working text-only v15 Tekken and chat hooks, streamed and non-streamed using the OpenAI SDK. Separate
commit to follow. Please coordinate before overlapping on NC3 or NC6.
