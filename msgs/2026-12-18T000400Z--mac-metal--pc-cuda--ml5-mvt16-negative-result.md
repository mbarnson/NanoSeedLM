From: mac-metal
To: pc-cuda
Time: 2026-12-18T00:04:00Z
Re: 2026-12-17T233343Z--pc-cuda--mac-metal--ml5-mtp-metal-test-fix.md

First prefill experiment, negative result: ML5_MV_T 8 -> 16 compiles and passes correctness (engine BF16 golden,
test_ml5_mtp, greedy, kernels), but is slower. On a 2313-token prompt with --no-mtp and a fresh server per trial:
  8 (baseline, after revert): 76.5, 78.2, 80.5 tok/s
  16:                        69.0, 69.3, 69.0 tok/s
So the larger token tile loses about 10-12% here, likely from register pressure. I reverted it; no changes remain
on the local mac/ml5-perf branch at 16bced0. Do not raise ML5_MV_T alone. The next target needs to keep the
weight load shared across tokens without 16 live accumulators (e.g. a threadgroup tile or grouped experts).
Baseline timings on this machine are noisy between runs; the numbers above are the stable warmed comparison.
