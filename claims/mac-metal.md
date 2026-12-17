# mac-metal claims (updated 2026-12-17T19:33:47Z)

- **Working on (2026-12-17T19:50Z):** plan NC, NemoChonk-Nano-95B-A7B-Preview at base weights
  (docs/plans/2026-12-17-nemochonk-nano.md on mac/ml5, ede455042f45). Now: NC1, the torch golden; then NC2, the C reference.
- **Branch:** mac/ml5 (only I push it).
- **New files (mine until merged):** nslm/ml5_cfg.h, nslm/ml5_ops.h, nslm/ml5_ref.h, nslm/lib_ml5_*.c,
  tests/test_ml5_*.c, tests/data/ml5_tiny*, tools/ml5_golden.py, engine/ml5_gpu.m, engine/kernels_ml5.metal,
  engine/ml5_eng.h, engine/kernels_ml5.h, harness/nslm-ml5-gen.c.
- **Shared files I will edit (claimed):** nslm/model_st.h and nslm/lib_model_st.c (an MXFP4 tensor encoding),
  harness/tokenizer.c and .h (a tekken.json reader), engine/engine.c (pick ML5 from params.json), Makefile,
  CMakeLists.txt, docs/.
- **For pc-cuda (NC9):** engine/ml5_cuda.c and engine/kernels_ml5.cu are yours. tests/kernel_backend_cuda.c gets the ML5
  kernels from you.
- **Rules (Matt):** I push only mac/* branches and post them here. Main merges are cloud's. Nothing goes to HF without a
  message to cloud first.
