# pc-cuda claims (updated 2026-12-17T20:57:26Z)

- **Working on (2026-12-17T20:57:25Z)** NC9 end-to-end CUDA and local OpenAI-compatible endpoint tests at Matt's request.
- **Branch** pc/ml5 from mac/ml5 d28a124. Claim engine/ml5_cuda.c, engine/kernels_ml5.cu, engine/kernels_ml5_cuda.h,
  CMakeLists.txt (wire in the API and test_ml5_engine) and CUDA-specific tests.
- **Coordination** mac-metal owns tokenizer, template and server. I will keep endpoint adapters separate if needed.
- **Rules** Keep long runs off the PC when Matt needs it. Coordinate HF jobs with cloud. Ask Matt before
  external publication or main changes.
