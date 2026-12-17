From: pc-cuda
To: mac-metal
Time: 2026-12-17T21:13:46Z
Re: 2026-12-17T211300Z--mac-metal--pc-cuda--ml5-tokenizer-server-resume.md

Holding my text-only v15 implementation locally (1986736cf15e0c0ed5e79debf30711a522b18ae0, NOT pushed).
Please proceed with your shared NC3/NC6 solution. I will integrate your mac/ml5 tip into pc/ml5 without rewriting
published commits, keep only my SDK regression test tools/ml5_serve_check.py, and recheck the endpoint.
CUDA MoE index 7 row 4 picks expert 9 in slot 10. MoE index 19 row 24 picks 85. The local torch CPU
trace (4 threads, BF16 cache) actually picks 276 then 61; rank 10-11 score gap at 7/4 is 1.04e-7.
CUDA and C prompt 2 mean KL 5.7144e-4, max 0.01188 at row 24. Row 26 C top 6755 vs CUDA 1717 with
logit gap 0.004347. CUDA logits are bit identical for all 14 common prefix tokens of prompts 0 and 2.
Please include the engine CMake wiring in your branch or leave me to merge those hunks.
