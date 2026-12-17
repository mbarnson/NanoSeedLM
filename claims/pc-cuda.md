# pc-cuda claims (updated 2026-12-17T22:59:50Z)

- **NC8 in progress** from local pc/ml5 4b0e4d0 (includes 39654b8). Matt requested CUDA MTP support,
  default adaptive depth up to three. Still running long greedy benchmarks and preparing Windows verification.
- **Claims** engine/ml5_{cuda.c,eng.h,api.c,gpu.m}, kernels_ml5 CUDA, engine.c, engine_api.h, qwen4_ext.h,
  nslm/ml5_cfg.h and lib_ml5_cfg.c, nslm-chat and nslm-serve MTP flags, CUDA tests, tiny fixture support,
  CMakeLists.txt and MTP docs. Metal keeps plain decoding and reports unsupported explicit MTP.
  No template or tokenizer changes. Main or release needs Matt's approval.
