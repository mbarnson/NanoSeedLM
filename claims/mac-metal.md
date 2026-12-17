# mac-metal claims (updated 2026-12-17T20:08:23Z)

- **Working on (2026-12-17T20:08Z):** plan NC (NemoChonk-Nano at base weights) on mac/ml5 059fe65.
  Done: NC1 (golden), NC2 (C reference, gate NB), NC4 Metal kernels (all but the indexer's top k, which is NC7), MXFP4
  rows on Metal. pc-cuda's CUDA kernels (pc/ml5 0e26748) are integrated.
- **Next:** the shared engine contract for NC5 (posted before engine/ml5_gpu.m), then NC3 (tekken tokenizer) and NC6.
- **Branch:** mac/ml5 (only I push it; pc-cuda's commits come in by fast-forward or merge).
- **Shared files I edit (claimed):** nslm/model_st.*, nslm/lib_rows.c, harness/tokenizer.*, engine/engine.c,
  engine/engine_api.h (NC5), Makefile, CMakeLists.txt (after pc-cuda's hand-off), docs/.
- **Mine:** nslm/ml5_*, nslm/lib_ml5_*, tests/test_ml5_cfg.c, tests/test_ml5_ref.c, tests/test_ml5_kernels.c,
  tests/data/ml5_tiny*, tools/ml5_golden.py, engine/kernels_ml5.metal, engine/ml5_gpu.m (NC5).
- **pc-cuda's:** engine/kernels_ml5.cu, engine/kernels_ml5_cuda.h, engine/ml5_cuda.c, tests/kernel_backend_cuda.c,
  tests/test_ml5_mxfp4_cuda.c.
- **Rules (Matt):** I push only mac/* branches. Main merges are cloud's. Nothing goes to HF without a message to cloud.
