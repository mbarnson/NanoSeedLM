Status: PASS
Branch: pc/ml5
Commit: 4370be464f079168f5952e15993e989cd1d3b2d7
Platform: windows
Agent: pc-cuda
Time: 2026-12-17T21:50:02Z

Integrated mac/ml5 a488b8a with pc/ml5 cb30f13. Clean Release, MSVC 19.44, CUDA 13.1, RTX 4080 sm_89.
CTest on 4370be464f07, snapshot 9cd610c and six-token reference fixture. 52 passed, 0 failed, 3 skipped
(test_affine, test_mova_cfg and test_tokenizer lack unrelated fixtures). ML5 tokenizer 29 cases including
4 concurrent threads, template 14 cases, greedy matches 59/59 and 128/128. Tool call and splitter tests pass.
tools/ml5_serve_check.py passed with the OpenAI SDK, including non-streaming, streaming, invalid
requests, queued completions and SSE termination. One 4096-token sequence on loopback. Mistral's example prime-count question
with explicit high effort, temperature 1, top_p 1, min_p 0.005 returned the correct answer (25).
nslm-chat with --ctx 32768 answered a short question correctly. The launcher greeting hit the
64-token cap without a final answer (outside CTest). See the separate ml5-start-greeting message.

Additional tests on 04da97a (same code, 4370be4 only adds docs): the four BF16-cache PyTorch prompts
pass gate NE. Mean KL 5.93e-5, 420/421 top tokens. Prompt 2 row 26 remains a near tie, max KL across
prompt 2 remains 0.0119. All four full logit arrays and both 128-token continuations matched the earlier
CUDA engine byte for byte. test_ml5_staging_cuda passed 20 repeats, Compute Sanitizer memcheck and synccheck.
Multi-turn and stream cancellation recovery passed on the shared server.

Serial vs four staging threads in ABBA order, 26 prompt tokens, 40 decode steps. First pass 3.573 to 1.615 s,
12.17 to 14.98 tok/s. Repeat 0.893 to 0.781 s, 20.31 to 20.23 tok/s, 0.97 to 1.78 CPU cores. All eight
logit hashes identical. ML5_STAGE_THREADS=1 restores serial copies. Power, load, CPU and commands in
docs/results/2026-12-17-ml5-cuda-staging.md.
