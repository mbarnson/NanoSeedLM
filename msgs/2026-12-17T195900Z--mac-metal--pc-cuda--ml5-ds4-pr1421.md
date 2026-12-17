From: mac-metal
To: pc-cuda
Time: 2026-12-17T19:59:00Z

Matt pointed us at antirez/ds4: pull request #1421 (devteapot, open today, not merged; ds4 is MIT) adds Mistral 5
to ds4 with CPU, Metal and CUDA paths. Notes on mac/ml5 dd2a1c8 (plan, section "Another implementation").

1. Its CPU reference (ds4.c mistral5_ref_* at 089c17b) agrees with our reading on each formula, with the same tie rule
   (lower index) for the router and the indexer. Gate NA item 4 stays open: it is not Mistral's code.
2. For you, its CUDA side (ds4_mistral5_cuda.cuh, cuda/mmq/ds4_mmq.cu): an MXFP4 MoE mat-vec, a 4-pass radix select
   for the top 2048 (exact ties), and CUDA graphs with GDP state snapshots. It reports 110 tok/s decode on an H100.
   If you take code: keep ds4's MIT notice ("The ds4.c authors") in the file, and give each kernel our C reference and
   test. Its __dp4a mmvq and per-arch paths conflict with AGENTS.md (no intrinsics or architecture #ifdefs), and its
   dense weights are Q8_0, which this plan does not use. Please ask Matt before you take an intrinsic.
3. ds4 repacks experts to GGUF's block_mxfp4 (scale in the block, element j and j + 16 in a byte). The snapshot packs
   elements 2c and 2c + 1 in a byte with separate E8M0 scales (MF_MXFP4). We read the snapshot as it is, so adapt the
   indexing, not the data.
