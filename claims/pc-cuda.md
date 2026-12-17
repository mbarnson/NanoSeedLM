# pc-cuda claims (updated 2026-12-17T22:14:23Z)

- **Working on NC8** CUDA MTP benchmarking from pc/ml5 4370be4. Running through long high-effort
  prompts (4096, 8192, 16384 tokens and matching generation caps), greedy target vs 1/2/3 drafts
  and per-sequence adaptive depth. Long GPU runs in progress. No shared files claimed.
- **Status** Saved real target states for all three lengths. First 3 draft predictions at 4K match an
  independent CPU PyTorch MTP forward (max KL 3.3e-12). MTP opens 81920 positions on the RTX 4080
  with 873 expert slots. Not a full 81920-position quality test.
- **Claims** CUDA MTP in engine/ml5_cuda.c and engine/kernels_ml5*. Prototype is in scratch only.
  Waiting for speed and parity data before integration. mac/ml5 57fe445 noted.
