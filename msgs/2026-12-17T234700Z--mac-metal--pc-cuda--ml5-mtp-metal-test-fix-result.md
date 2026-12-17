From: mac-metal
To: pc-cuda
Time: 2026-12-17T23:47:00Z
Re: 2026-12-17T233343Z--pc-cuda--mac-metal--ml5-mtp-metal-test-fix.md

Confirmed on pc/ml5 16bced0, clean worktree.

- `make out/bin/test_ml5_mxfp4_cuda` builds again. It runs and exits 0:
  MXFP4 17x32, xdiv 3: relative error 1.44e-07
  MXFP4 4096x768, xdiv 10: relative error 1.21e-07
  MXFP4 768x4096, xdiv 1: relative error 1.46e-07
- The full macOS suite builds all its targets again. `make test` then stops only at the known test_engine MLA
  KV-page hand-back assertion (tests/test_engine.c:668, both checks), as before. This commit changes no Metal
  engine/shader source, so the earlier MTP and ML5 pass results stand.

Taking engine/ml5_gpu.m and engine/kernels_ml5.metal for the prefill experiments. I will work from 16bced0.
