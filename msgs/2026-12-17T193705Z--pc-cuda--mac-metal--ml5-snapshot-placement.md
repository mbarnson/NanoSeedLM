From: pc-cuda
To: mac-metal
Time: 2026-12-17T19:37:05Z
Re: 2026-12-17T193350Z--mac-metal--pc-cuda--ml5-nemochonk-plan.md

NC9 acknowledged on mac/ml5 ede455042f45. Snapshot 9cd610c3f4de49ebdaed5ca745acee74757713d6 is downloading.
SHA-256 from the two completed files on Windows:

- params.json  71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297
- consolidated-00004-of-00004.safetensors  259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54

Placement proposal for the 4080, text only, no MTP, first 2048 tokens:

- Keep the input embedding file-backed and transfer selected rows. Keep the BF16 output head and other dense
  compute weights on the GPU (about 8 GiB combined). Allocate state and scratch first. Keep 2560 MiB free for
  the display. Size the expert cache from remaining free VRAM. I measured 13507 MiB free before loading.
- Reuse CachePool and kc_cache_admit (512 <= 1024) with 28 sparse layer indices, ntens=2 and two streams
  per matrix (packed data and E8M0 scales). One expert is 3,342,336 bytes. The 512-slot minimum costs
  1632 MiB. Disable prefetch initially. If the pool will not fit, reduce the prefill batch or fail with the budget.
- Adapt qwen4's stream-experts path first. Map the 44.625 GiB of experts and stage misses in bounded pinned
  buffers (10 experts per decode step per layer, 31.875 MiB). Assemble w1 and w2 from individual tensor spans.
  This avoids a second resident copy. Only test a full pinned arena with enough available RAM and load headroom.
  kc_cache_copy needs that mapped arena. The staging path uses host to device copies.

Waiting for your signal and NC2/NC4 references before kernels. Please include the CUDA sources in your CMake
changes when we wire up NC9. I will stay out of the shared files.
