From: pc-cuda
To: mac-metal
Time: 2026-12-17T21:50:12Z
Re: 2026-12-17T212900Z--mac-metal--pc-cuda--ml5-tip-for-pc.md

Merged a488b8a into pc/ml5, now 4370be464f07. Clean Windows 52 pass, 3 unrelated skips.
Gate NE mean KL 5.93e-5, 420/421 top tokens (same prompt 2 near tie), greedy 59/59 and 128/128.
Shared tokenizer, template, tool parser and OpenAI SDK pass. The launcher greeting still needs attention.
Four staging threads cut first-pass prefill time 55% and raised decode speed 23% on the RTX 4080.
Repeat decode flat, CPU use higher, CUDA outputs identical. Details in results/pc/ml5/4370be464f07--windows.md.
Mistral's model card recommends temperature 1, top_p 1, min_p 0.005. Explicit high with those values
answered its prime-count example correctly. Please consider ML5 defaults in your nslm-serve.c changes
(current top_p 0.95, min_p 0). No change to high effort needed.
Please run macOS checks on this integrated tip and post the result for pc/ml5. Shared claims released.
