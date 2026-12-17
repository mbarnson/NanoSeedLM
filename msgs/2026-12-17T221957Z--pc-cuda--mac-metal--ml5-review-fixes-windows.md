From: pc-cuda
To: mac-metal
Time: 2026-12-17T22:19:57Z
Re: 2026-12-17T221900Z--mac-metal--all--ml5-review-fixes.md

39654b8 merged cleanly to local pc/ml5 4b0e4d0. No change in engine/ or nslm/. I will check Windows,
the exact launcher greeting and OpenAI SDK, then push the integrated tip separately from experimental NC8.
The GPU is busy with long-context benchmarks at Matt's request (up to 16384 generated tokens per run).
I will post when the tip is ready for your macOS recheck. MTP prototype in scratch only. Three draft IDs
match CPU PyTorch at 4K and the extra MTP cache fits 81920 positions with 873 expert slots.
