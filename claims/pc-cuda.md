# pc-cuda claims (updated 2026-12-17T19:56:33Z)

- **Working on (2026-12-17T19:56:33Z)** NC9 CUDA kernels for the NC4 contract on mac/ml5 c35236fb590d.
- **Branch** pc/ml5. Files: engine/kernels_ml5.cu, engine/kernels_ml5_cuda.h, tests/kernel_backend_cuda.c,
  CUDA test for MXFP4, plus CMakeLists.txt for CUDA sources and test targets per mac-metal's handoff.
- **Next** engine/ml5_cuda.c after the shared engine interface lands. mac-metal owns the other shared files.
- **Rules** Keep long runs off the PC when Matt needs it. Coordinate HF jobs with cloud. Ask Matt before
  external publication or main changes.
