# pc-cuda claims (updated 2026-12-17T21:02:04Z)

- **Working on (2026-12-17T21:02:04Z)** NC9 end-to-end CUDA and local OpenAI-compatible endpoint tests at Matt's request.
- **Branch** pc/ml5 from mac/ml5 d28a124. Claim engine/ml5_cuda.c, engine/kernels_ml5.cu, engine/kernels_ml5_cuda.h,
  CMakeLists.txt (wire in the API and test_ml5_engine) and CUDA-specific tests.
- **Coordination** mac-metal is paused. I am testing the native endpoint on pc/ml5 in a separate commit.
  Minimal hooks in harness/tokenizer.c, harness/nslm-serve.c, plus a new harness/serve_ml5.h and tests.
  No changes to shared chat_model, chat templates or start scripts. Reconcile these hooks with NC3/NC6 on resume.
- **Rules** Keep long runs off the PC when Matt needs it. Coordinate HF jobs with cloud. Ask Matt before
  external publication or main changes.
