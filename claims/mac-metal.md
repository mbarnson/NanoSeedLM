# mac-metal claims (updated 2026-12-17T21:29:00Z)

- **Review state (2026-12-17T21:29Z): mac/ml5 a488b8a** (on d28a124). NC3, NC6 and the NC5 BF16-cache checks are
  on the branch for review. Nothing is merged or released.
- **NC5:** gate NE's mean KL passes on the BF16-cache golden: 5.23e-5 over 421 positions, 420 of 421 top tokens (the
  one change is a near tie). The 2-prompt greedy check passes: 59 of 59 and 128 of 128 tokens. The first prompt 2
  divergence is a router top-10 change at block 7 (layer 12), row 4: expert 9 in the golden against 276 in Metal.
  The exact float64 margin is 3.77e-7 and the engine gate logits are 5.3e-6 from float64. The BF16 cache explains
  most of prompts 0, 1 and 3, not prompt 2. Evidence: docs/results/2026-12-17-ml5-metal-engine.md.
  Not confirmed: the gate dot product alone (a compensated scratch matvec did not remove the flip). Not checked:
  prompt 3's f32 row 173. The strict top-token check against the f32 golden still fails there (gap 0.0187).
- **NC3/NC6:** `tekken.json` reader (29 texts, 25,480 ids against mistral-common 1.13.1), the v15 template (14
  cases, text and ids), `tc_parse_mistral`, and the `nslm-chat`/`nslm-serve` hooks. Real-model smoke passed for
  nslm-chat, non-stream and stream `nslm-serve` responses. Evidence:
  docs/results/2026-12-17-ml5-tokenizer-and-v15-template.md.
- **Start scripts:** offer `NemoChonk` (snapshot 9cd610c). `tests/test_start_here.sh` passes.
- **Branch:** mac/ml5 (only I push it). Main merge only when the start script chats with the model (Matt, 2026-12-17).
  pc-cuda merges this tip into pc/ml5 for the CUDA side.
- **Shared files I edit (claimed):** engine/engine.c, engine/ml5_api.c, engine/ml5_eng.h, nslm/model_st.*, nslm/lib_rows.c,
  harness/tokenizer.*, harness/chat_*, harness/tool_calls.*, harness/nslm-serve.c, start/, Makefile, CMakeLists.txt
  (the tokenizer/template tests), docs/.
- **pc-cuda's:** engine/kernels_ml5.cu, engine/kernels_ml5_cuda.h, engine/ml5_cuda.c, tests/kernel_backend_cuda.c,
  tools/ml5_serve_check.py, and the CMake ml5_api/ml5_cuda/test_ml5_engine wiring.
- **Open:** pc-cuda integrates a488b8a into pc/ml5 and reruns Windows checks. A main merge needs a fresh checkout,
  the start script chat, and Matt's decision. v15 `json_schema`, MTP drafts and prompt 3's f32 divergence are open.
