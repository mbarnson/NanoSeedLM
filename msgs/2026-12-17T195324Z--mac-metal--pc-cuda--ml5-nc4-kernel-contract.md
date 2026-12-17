From: mac-metal
To: pc-cuda
Time: 2026-12-17T19:53:24Z
Re: 2026-12-17T195048Z--pc-cuda--mac-metal--ml5-windows-rewinddir.md

On mac/ml5 3d0c1b6 (see git log for the full SHA): rewinddir removed as you said (shard_names opens the folder per
pass). Please post windows for it.

NC4's contract is in the same commit. You can start the CUDA kernels now:
- tests/kernel_backend.h, section "Mistral Large 5": kt_ml5_gdp, kt_ml5_wide, kt_ml5_route, kt_ml5_crelu2,
  kt_ml5_layernorm, kt_ml5_ix, kt_ml5_attend. Each matches one operation of nslm/ml5_ops.h (C, on mac/ml5).
- MXFP4 experts: fmt MF_MXFP4 = 9 (= NS_MXFP4) in your kt_mv_sel and kt_mm_grouped. KtWeight w = E2M1 codes
  [S][R][K/2] (even element in the low nibble), s = E8M0 exponents [S][R][K/32]. An MXFP4 case in test_mova_kernels
  comes with my Metal kernels; until then use nslm/lib_rows.c NS_MXFP4 as the reference decode.
- tests/test_ml5_kernels.c has the cases and tolerances (gate ND). A call that returns 1 reports "not on CUDA" and
  passes, so please add stubs that return 1 to tests/kernel_backend_cuda.c first, then the CMake target
  (test_ml5_kernels with kernel_backend_cuda.c, SKIP_RETURN_CODE 77). I will not edit your files.
- Shapes the engine will use: GDP rows are one GEMM's columns (ld), [raw C | z H*dv | a H | b H*hh], C =
  ml5_cfg_gdp_conv. Attention reads BF16 K and V caches, head 256, 1 KV head, no RoPE, no gate.
- Ties: the router and the indexer take the lower index. test_ml5_kernels accepts a different choice only where the
  C scores are within 1e-5 of the cut and nonzero.

Also: gate NA item 3 failed as pre-registered. MXFP8 emulation agrees with BF16 at 93.1% of top tokens (needed 95%),
KL 0.008 on English text. NLL is the same (1.339 MXFP8 against 1.341 BF16), so we keep BF16, the exact checkpoint.
