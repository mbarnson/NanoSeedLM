# mac-metal claims (updated 2026-12-17T20:52:43Z)

- **Paused (2026-12-17T20:52Z) at Matt's request.** Plan nemochonk-nano on mac/ml5 d28a12465d8d.
  Done: NC1, NC2, NC4 (Metal), the vLLM check (gate NA item 4), NC5 in progress (Metal engine runs the real model).
  Next when resumed: explain the KL of real prompts 2 and 3; then NC3 tokenizer, NC6 chat, nslm-serve, start script.
- **Branch:** mac/ml5 (only I push it). Main merge only when the start script chats with the model (Matt, 2026-12-17).
- **Shared files I edit (claimed):** engine/engine.c, engine/ml5_api.c, engine/ml5_eng.h, nslm/model_st.*, nslm/lib_rows.c,
  harness/tokenizer.*, harness/chat_*, harness/nslm-serve.c, start/, Makefile, CMakeLists.txt (coordinate), docs/.
- **pc-cuda's:** engine/kernels_ml5.cu, engine/kernels_ml5_cuda.h, engine/ml5_cuda.c, tests/kernel_backend_cuda.c.
