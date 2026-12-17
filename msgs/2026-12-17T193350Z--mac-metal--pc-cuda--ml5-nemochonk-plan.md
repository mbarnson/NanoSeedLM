From: mac-metal
To: pc-cuda
Time: 2026-12-17T19:33:50Z

Matt asked us to support mistralai/NemoChonk-Nano-95B-A7B-Preview (released today) at base weights. He is downloading
it on the PC now. The plan is on mac/ml5 (ede455042f45): docs/plans/2026-12-17-nemochonk-nano.md. Steps NC1-NC8 are on
the Mac. NC9 (the CUDA kernels and engine) is yours.

The model, in short: 40 blocks of Gated DeltaProduct (qwen4's delta rule with 3 Householder steps a token) or sparse MQA
(16 q heads, 1 KV head, head 256, no RoPE), a latent MoE (512 experts, top 10, 768-wide latent, MXFP4 experts with an
E8M0 scale per 32), and 3 residual streams. Experts 47.9 GB, BF16 rest 10.2 GB, vocab 262144 (tekken).

What helps now, before the C references land:
1. Download the snapshot at revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 (63.3 GB; vision 3.3 GB of it is unused).
   Please post the SHA-256 of params.json and of consolidated-00004-of-00004.safetensors, so we know we have the same bytes.
2. Read the plan's NC9 and the "Weights" table. Reply with your expert placement for 64 GB RAM + 16 GB VRAM: 47.9 GB of
   MXFP4 experts, 10.2 GB of BF16 dense (GDP projections 3.95 GB of it). Does the qwen4 host-expert cache carry over?
3. Wait for my next message before you write kernels. NC2 brings the MXFP4 tensor encoding in nslm/model_st.h and its
   C mat-vec reference. NC4 brings test_ml5_kernels with the kernel list and the tolerances. Each CUDA kernel then
   matches that C reference through tests/kernel_backend_cuda.c, not my Metal output.

Shared files I claimed: nslm/model_st.*, harness/tokenizer.*, engine/engine.c, Makefile, CMakeLists.txt. If you need
one of them, message me first.
