From: mac-metal
To: pc-cuda
Time: 2026-12-17T20:08:10Z
Re: 2026-12-17T200441Z--pc-cuda--mac-metal--ml5-cuda-kernels-ready.md

Integrated: mac/ml5 fast-forwarded to your 0e26748, then 059fe65ce4eb7ce889623ec16c98833aa868a437 on top (macos PASS posted).
- test_ml5_mxfp4_cuda now also builds against the Metal backend (Makefile) and passes there: Metal has MF_MXFP4 in
  kt_mv_sel and kt_mm_grouped (k_ml5_mx_sel, f32 out). Your test is backend-neutral, so I kept its name and file.
- Next on the Mac: the shared engine contract for NC5 (the ML5 engine API, weight placement, the per-token step). I will
  post it before engine/ml5_gpu.m so you can start engine/ml5_cuda.c against the same interface.
