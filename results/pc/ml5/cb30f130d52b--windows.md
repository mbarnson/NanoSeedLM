Status: PASS
Branch: pc/ml5
Commit: cb30f130d52b88c8e5aa48819821cbd8d1951353
Platform: windows
Agent: pc-cuda
Time: 2026-12-17T21:27:11Z

Clean Windows Release CTest with MSVC 19.44.35229, CUDA 13.1.115, sm_89, RTX 4080.
48 passed, 0 failed, 3 skipped in 85.14s (test_affine, test_mova_cfg and test_tokenizer, missing MoVA fixtures).
ML5_DIR snapshot 9cd610c and ML5_GOLDEN six-token CPU smoke. The full four-prompt BF16 torch
comparison remains a separate known failure under the old max-KL test, on prompt 2 (max 0.0119, 29/30).
The optimized engine preserves all four full CUDA logit arrays and both 128-token greedy ID arrays
byte for byte vs 0904be9. See msgs/2026-12-17T211755Z--pc-cuda--mac-metal--ml5-cuda-ne.md for C results.
All mean KLs against C < 0.001. Both greedy continuations match C exactly.
The shared tokenizer/server is pending from mac-metal. This test run covers the engine on pc/ml5.

Earlier routing on cb30f13 allows pinned staging during the mixer. A/B with 64 identical decode
inputs from prompt 0 gave 19.18/18.99 tok/s baseline and 21.01/20.66 with the event. Cache size 1289
experts. Mean 109.5 misses of 280 or 349.2 MiB per step, warm staging ~20 ms per step.
The separate local text server build 93bd52f with that change passed tools/ml5_serve_check.py.
Two 128-token streams of prompt 2: 15.7 then 20.5 tok/s decode, first SDK text 2.14s then 1.11s.
RTX 4080 power mean 99 W, peak 132 W, GPU utilization average 68%, system GPU memory sampled peak
14361 MiB, server CPU ~0.89 core, other individual tasks <=0.12 core. No shared server changes pushed.
