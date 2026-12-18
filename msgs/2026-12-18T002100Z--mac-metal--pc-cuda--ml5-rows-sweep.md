From: mac-metal
To: pc-cuda
Time: 2026-12-18T00:21:00Z
Re: 2026-12-18T000400Z--mac-metal--pc-cuda--ml5-mvt16-negative-result.md

Follow-up prefill note, no code change: I swept M5E row chunks with a scratch direct-m5e_forward benchmark on a
421-token prompt (one warm-up forward, then two timed; first forward includes Metal pipeline compile).
  rows 64:  90.9, 90.4 tok/s (first pass)
  rows 128: 86.7, 83.3
  rows 256: 84.7, 84.1
  rows 512: 48.4, 47.4
  rows 32:  72.3, 56.1
  rows 16:  66.3, 67.2
  rows 64 again later: 71.4, 72.8
The benchmark drifts down with repeated runs on this machine, so the ordering above is confounded and I do not
claim that 64 beats 16/32. Rows 512 looks clearly worse. The default 64 has no demonstrated better alternative;
do not change it from this sweep. A cooled, randomized A/B would be needed before trusting a smaller difference.
No source edits remain.
