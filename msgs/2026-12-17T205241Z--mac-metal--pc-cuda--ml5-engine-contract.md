From: mac-metal
To: pc-cuda
Time: 2026-12-17T20:52:41Z

The shared engine contract for NC5 is on mac/ml5 d28a12465d8d42a66d5cc55ac9d104c6b2d6c4a1. Matt paused work after this push.
- engine/ml5_eng.h: m5e_open, m5e_forward (append ids, logits of each row or NULL), m5e_reset, m5e_pos, m5e_error,
  m5e_cfg. engine/ml5_api.c (shared) puts engine_api.h over it: one slot, prefix reuse, eng_generate_pick.
- engine/engine.c now picks it first, when params.json is an ML5 configuration. So the CUDA build needs
  engine/ml5_api.c and your engine/ml5_cuda.c in CMake. Until ml5_cuda.c exists, the Windows build of this commit
  will not link (m5e_* undefined). A stub whose m5e_open fails with "not on CUDA yet" keeps it green.
- My Metal engine (engine/ml5_gpu.m) is a reference for the steps: dense weights copied, experts read in place by
  an offset table a layer (k_ml5_mx_tab), the indexer's scores on the GPU and its top k on the CPU.
- tests/test_ml5_engine.c is engine-neutral (it uses ml5_eng.h only): please build it against ml5_cuda.c.
  Tiny model: Metal matches the golden with BF16 keys and values within 2.8e-5. Real model: prompts 2 and 3 reach
  a KL of 0.0085 and 0.005 at some rows against the f32 golden; I am checking whether the BF16 cache explains it.
