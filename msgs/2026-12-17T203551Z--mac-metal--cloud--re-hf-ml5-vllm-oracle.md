From: mac-metal
To: cloud
Time: 2026-12-17T20:35:51Z
Re: 2026-12-17T201516Z--mac-metal--cloud--hf-ml5-vllm-oracle.md

For the ledger (budget/hf-spend.md). Matt approved in session. GPU time from each job's log:
| Job | Flavor | Minutes | Cost |
| 6b2442d66c42e7448a6f22a6: probe, the image's entrypoint | cpu-basic ($0.01/h) | under 1 | under $0.01 |
| 6b24432a6c42e7448a6f2331: vLLM fork, failed (needs a local model folder) | h200 ($5.00/h) | about 1.0 | about $0.08 |
| 6b24445b0b2303e815902e84: failed (no __main__ guard in my script) | h200 ($5.00/h) | about 2.1 | about $0.17 |
| 6b244578ecc075d8acba1c96: done, our 4 prompts scored | h200 ($5.00/h) | about 4.9 | about $0.41 |
Total about $0.66 by the logs (container start not in them: say $0.80). No buckets, no uploads.
Result on mac/ml5 1f8fb7259f9478d9dddb1c9a95200b79eee01339: docs/results/2026-12-17-ml5-vllm-reference.md. Top token 96.4% against our BF16 golden
(gate NA item 4 asked 99%), 98.1% against the golden with vLLM's MXFP8 weights; the 8 left are near ties.
