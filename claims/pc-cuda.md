# pc-cuda claims (updated 2026-12-17T23:13:41Z)

- **NC8 in progress** on pc/ml5, includes mac/ml5 39654b8. Matt wants matching Metal and CUDA MTP.
  Default adaptive depth up to three, on/off and fixed depth controls. Long RTX 4080 parity and speed tests in flight.
- **Claims** engine/ml5_{cuda.c,eng.h,api.c,gpu.m,policy.h}, kernels_ml5 CUDA and Metal if needed, engine.c,
  engine_api.h, qwen4_ext.h, nslm/ml5_cfg.h and lib_ml5_cfg.c, nslm-chat and nslm-serve flags, tiny fixture,
  common MTP tests, Makefile, CMakeLists.txt and MTP docs. Asked mac-metal for native checks after I push.
  No tokenizer or template changes. No main or release.
