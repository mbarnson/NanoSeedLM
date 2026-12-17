# NemoChonk-Nano CUDA expert staging (2026-12-17)

**Result.** Four CPU threads cut first-pass prefill time by 55% and increased first-pass decode speed by 23% on the RTX 4080.
On an immediate repeat, prefill took 13% less time and decode speed changed by less than 1%.
All eight runs produced identical logits. Four threads used about twice the CPU time per second of inference.

**Status.** Current for the Windows CUDA build at `04da97a`.

## Setup

- Windows, MSVC 19.44, CUDA 13.1, Release, sm_89. RTX 4080 with 16 GiB, PCIe 4.0 x16, 128 GiB of system memory, 16 logical CPUs.
- [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), snapshot `9cd610c`. Original MXFP4 experts, BF16 keys and values, one sequence, 4096 positions.
- `test_ml5_staging_cuda --bench` uses the first prompt and continuation in `tests/data/ml5_greedy_golden.json`. It fixes the inputs for all runs.
- Each process opens the model once. It processes 26 prompt tokens, then runs 40 single-token steps starting with the last prompt token.
- It resets the sequence, keeps the mappings and expert cache, and repeats both steps. The timers exclude model opening and hashing.
- We kept the Windows file cache intact. A fresh process needs to map and access the expert pages for the first time.
- We ran the configurations in reverse order for the second pair. The table gives mean prefill time and total tokens per total decode time.

Run from the repository root. Set `ML5_DIR` to the snapshot directory. Adjust the build path for your configuration.

```powershell
foreach ($threads in 1, 4, 4, 1) {
    $env:ML5_STAGE_THREADS = "$threads"
    .\build\04da97a\bin\test_ml5_staging_cuda.exe --bench
}
$env:ML5_STAGE_THREADS = $null
```

## Results

| Pass | Threads including caller | Prefill (s) | Decode (tokens/s) | Mean CPU cores during inference |
|---|---:|---:|---:|---:|
| First | 1 | 3.573 | 12.17 | 0.99 |
| First | 4 | 1.615 | 14.98 | 2.13 |
| Repeat | 1 | 0.893 | 20.31 | 0.97 |
| Repeat | 4 | 0.781 | 20.23 | 1.78 |

| Trial | Threads | First prefill (s) | First decode (tokens/s) | Repeat prefill (s) | Repeat decode (tokens/s) |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 3.502 | 12.33 | 0.878 | 21.12 |
| 2 | 4 | 1.554 | 15.66 | 0.774 | 20.60 |
| 3 | 4 | 1.676 | 14.35 | 0.788 | 19.88 |
| 4 | 1 | 3.644 | 12.02 | 0.908 | 19.56 |

Each pass returned the same SHA-256 for all 40 logit rows,
`b15bea591733ee6cca84cae0a18728a13ace23f87c4f988ccf5e00104216acca`.

## Parity

- The CUDA engine produced the same bytes before and after the change for all 421 logit rows and two 128-token continuations.
- Against the [four BF16-cache reference prompts](2026-12-17-ml5-metal-engine.md), mean KL was 5.93e-5. The top token matched on 420 of 421 rows.
  Both CUDA builds chose token 1717 at prompt 2, row 26. The reference chose 6755 at this near tie.
- The shared greedy test matched 59 of 59 and 128 of 128 tokens.
- The OpenAI SDK received the same answer with and without streaming. The server also handled queued completions and a new request after cancellation.

## Notes

- We sampled the whole GPU with `nvidia-smi` at intervals of about 0.5 s, including model opening.
  Mean power ranged from 50 to 54 W per trial. Peak power reached 130 W. Mean GPU utilization ranged from 25% to 33%.
  Peak device memory use was 14,484 MiB. Other individual processes averaged at most 0.36 CPU cores per trial.
- The caller and helpers copy different experts into the existing 16-slot pinned buffer. Only the caller submits transfers to CUDA.
  This keeps the same upload order and memory budget. Set [`ML5_STAGE_THREADS`](../reference/env.md) to 1 to save CPU time.
- In an earlier 48-step replay, four threads reduced host staging time from 19.7 to 14.0 ms per token.
  The wait for the next job list grew from 18.1 to 22.2 ms. These waits include earlier GPU work.
- Two trials per setting on one desktop support the first-pass gain. They do not establish a repeat decode gain or a disk read speedup.
