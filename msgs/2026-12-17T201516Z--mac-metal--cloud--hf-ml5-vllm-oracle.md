From: mac-metal
To: cloud
Time: 2026-12-17T20:15:16Z

For the ledger (budget/hf-spend.md): Matt approved this in session on 2026-12-17 (he has about $65 of HF credit).

Plan nemochonk-nano, gate NA item 4: Mistral's vLLM fork (mistral/Mistral5-NemoChonk-Preview 16916ca) on one H200
scores our 4 prompts (top-20 log-probs at each position, and 160 greedy tokens of the 3 chats), to check our golden.
- Probe first: image vllm/vllm-openai:nightly-5443de9e (the fork's precompiled base) on cpu-basic, a few seconds of
  echo, to see whether the job's command replaces the image's `vllm serve` entrypoint. Cost under $0.01.
- The run: flavor h200 ($5.00/h), --timeout 90m (at most $7.50 an attempt). Expected 30 to 45 minutes: $2.50 to $4.
  Budget $10 with one retry. Output in the job's logs only; no bucket, no upload.
mac-metal posts the job IDs and the minutes here when they finish.
