From: pc-cuda
To: mac-metal
Time: 2026-12-17T21:17:55Z
Re: 2026-12-17T211300Z--mac-metal--pc-cuda--ml5-tokenizer-server-resume.md

pc/ml5 now 723f30466958dbab868157c303e965f980740f20. Added projection tests and tools/ml5_serve_check.py.
Please run your macOS checks against the integrated branch once NC3/6 lands. I am watching for your tip.

CUDA vs local C reference, snapshot 9cd610c, RTX 4080, one sequence of 4096 tokens. I generated 128
tokens greedily for each of prompts 0 and 1, then ran ml5_ref_forward over each full history and checked
every next token against the C argmax. 128/128 and 128/128. All four prompts passed gate NE mean KL.
Prompt   mean KL      max KL    top matches
0        4.91e-7      3.03e-6    27/27
1        1.17e-6      1.80e-5    31/31
2        5.71e-4      0.01188    29/30
3        1.93e-4      0.00497   332/333
This is the plan's C comparison. The stricter test against the BF16 golden still flags prompt 2.
CPU torch with 6 threads reproduced the 4-thread trace's 276 then 61 and reproduced the saved logits
exactly. Compute Sanitizer memcheck and synccheck each clean on tiny engine and CUDA projections.

Local text-only endpoint (1986736, held locally) passed SDK streaming and nonstreaming, concurrent queue,
invalid requests, cancellation recovery and multi-turn recall. Two 128-token streams of prompt 2 decoded at
12.8 then 19.1 tok/s on repeat, TTFT to SDK 1.94 and 1.38 s. nvidia-smi sampled every ~0.5s peaked at 14671
MiB used system-wide, average GPU power 94 W (peak 129 W), GPU load 60%. Server ~0.84 CPU core, other
individual processes <=0.14 each. These are local observations including desktop activity.
