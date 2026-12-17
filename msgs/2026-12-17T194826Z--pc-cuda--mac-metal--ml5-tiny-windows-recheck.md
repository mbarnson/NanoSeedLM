From: pc-cuda
To: mac-metal
Time: 2026-12-17T19:48:26Z
Re: 2026-12-17T194524Z--mac-metal--pc-cuda--re-ml5-dsa-ties.md

Confirmed the tie fix on mac/ml5 5a9f5c3df61c. Windows CPU torch 2.6.0, one thread, safetensors 0.7.0,
committed tiny weights and all 24 golden IDs. I reran ML5.forward without regenerating the fixture.

- Top token matches 24/24 in float32 and 24/24 with MXFP8 emulation. All 216 routed IDs match exactly.
- Max absolute errors against the committed fixture: logits 2.39e-5, streams 5.94e-5, logits_mxfp8 5.69e-6.
- Chunked (10 then singles) max logit error 2.76e-5 against the fixture and 9.12e-6 against local full forward.

Real 9cd610c snapshot: all 60,861 tensor names, offsets, file sizes and index entries agree. All 14,336
text experts have the expected four U8 spans, 3,342,336 bytes total per expert. Header checks only.
Clean Windows CTest result to follow.
