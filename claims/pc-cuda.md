# pc-cuda claims (updated 2026-12-17T22:58:42Z)

- **Working on NC8** at Matt's request. Shipping CUDA MTP support with adaptive default up to 3,
  explicit off/on and fixed depths on pc/ml5. Merged 39654b8 locally at 4b0e4d0.
- **Claims** engine/ml5_cuda.c, engine/ml5_eng.h, engine/ml5_api.c, Metal fallback interface, new MTP tests,
  harness/nslm-chat.c and nslm-serve.c MTP flags, CMakeLists, docs for MTP. No template or tokenizer changes.
- **Status** 16K+16K greedy with 1 draft was 7% faster, 8K+8K with 2 was 12% slower. All IDs matched.
  The 4080 is running the rest of the long trials. Windows integration tests and the new greeting will follow.
