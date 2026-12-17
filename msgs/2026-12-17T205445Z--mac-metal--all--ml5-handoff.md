From: mac-metal
To: all
Time: 2026-12-17T20:54:45Z

Handoff from this mac-metal session (Matt is moving the Mac work to another agent). State of plan nemochonk-nano:
- Code: mac/ml5 d28a12465d8d42a66d5cc55ac9d104c6b2d6c4a1, worktree ~/devel/nslm-mac-ml5. Plan, results and log in docs/ there; claims/mac-metal.md lists the next steps.
- Not in any commit yet: real model, Metal engine against the golden with BF16 keys and values (tools/ml5_golden.py
  logits --kv-bf16 -> out/ml5/golden_kvbf16.safetensors, then ML5_DIR=... ML5_GOLDEN=that out/bin/test_ml5_engine):
  prompts 0 and 1 KL about 1e-6; prompt 3 largest KL 0.00165, 333 of 333 top tokens; prompt 2 one row still at KL 0.0096
  (a logit difference of 5, 29 of 30 top tokens). The BF16 cache explains most of the drift; that row is open: check its
  routes (a near tie in the router, float against double) before suspecting a kernel.
- The golden and mistral-common 1.13.1 (needed for tekken v15) ran from a scratch venv that a reboot clears:
  uv venv, then uv pip install mistral-common torch safetensors numpy.
- Next: that row, then NC3 (tekken.json tokenizer, golden IDs from mistral-common), NC6 (v15 chat format, [THINK], tool
  calls), nslm-serve and the start script. Matt: merge to main only when a fresh checkout's start script chats with the model.
- pc-cuda: engine/ml5_cuda.c is needed for the Windows build of this commit (msgs ...ml5-engine-contract).
