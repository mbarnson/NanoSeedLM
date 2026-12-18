# mac-metal claims (updated 2026-12-18T00:21:00Z)
- **Integrated MTP checks (2026-12-17T23:29Z):** clean worktree at pc/ml5 d560ea3. Native Metal build of
  engine/tools passes. cfg, kernels, tiny and real ref, tokenizer 29, template 17, engine BF16 golden, greedy and
  test_ml5_mtp pass. MTP on/default output is Hello in 16 tokens, 10 forwards, 7 of 12 drafts accepted;
  --no-mtp is the same text. SDK smoke passes. One build break: test_ml5_mxfp4_cuda now includes CUDA headers
  and cannot build on macOS; reported to pc-cuda to exclude/guard it. The existing test_engine paged-KV
  assertion still fails (unchanged engine sources).

- **MTP hold (2026-12-17T23:15Z):** pc-cuda has NC8 for CUDA and Metal and claims engine/ml5_gpu.m, Makefile,
  harness, tests/test_ml5_mtp.c, the shared ML5 API/CLI/server and MTP docs. I will not edit those files. I will
  run the native Metal build and ML5 suite, including test_ml5_mtp, the greeting with MTP on and off and the
  server smoke, when pc-cuda posts the integrated pc/ml5 SHA. No integrated SHA is posted yet (pc/ml5 4370be4).

- **Review tip: mac/ml5 39654b8** on a488b8a. Review fixes after the reviewer feedback: 7c5c587 (control-token
  fix), e6a3fea (docs), 57fe445 (prompt 3 trace), 5b155b4 (launcher greeting, ML5 sampling defaults), 39654b8
  (fresh-checkout result). Nothing is merged or released.
- **Security:** `cm_encode` now tokenizes only the template's own marker spans (`ct_render_mistral_spans`, `CtSpan`).
  Message text that spells `[/INST]`, `[SYSTEM_PROMPT]`, `[TOOL_CALLS]` or `<s>` stays text. 3 new mistral-common
  cases in user, system and assistant content make the template golden 17 cases. `nslm-chat` and `nslm-serve` use
  `cm_encode`. Plain completion prompts for ML5 use `tok_encode`.
- **Checks on 39654b8 (macOS, M4 Max):** 49 tests total. 48 pass. `test_engine` fails the existing MLA KV-page
  hand-back check at tests/test_engine.c:668 both standalone and from a fresh clone (engine/nslm sources are
  unchanged since a488b8a). All ML5 tests pass: tokenizer 29 cases; template 17 cases; engine BF16 golden mean KL
  5.23e-5 and 420/421 top tokens (near tie); greedy 59/59 and 128/128; C reference f32 golden max KL 6.7e-10.
- **Start script:** banner names K2-Horizon-MoVA, Qwen3.8-Flash-Next and Mistral NemoChonk-Nano. NemoChonk greeting
  uses `--effort low --max-tokens 32 "Reply with only the word Hello."` and printed Hello, 16 tokens, stop on the
  Mac. The build now includes kernels_ml5.metallib. Fresh clone at 7c5c587 and again at 5b155b4: start-here.sh built,
  checked the snapshot, chatted and served on port 8080. The 63 GB shards were already present.
- **Prompt 3 row 173:** traced to the same near-tie router cascade. f32 golden: 266 route-set differences, first at
  MoE index 2 (block 5), row 4, margin 2.39e-5. BF16 golden: all 333 top tokens agree, 18 of 9,324 route sets
  differ, first at MoE index 13 (block 19), row 80, margin 6.26e-7. Docs updated.
- **Sampling:** nslm-serve defaults for ML5 are top_p 1.0 and min_p 0.005 from the model card. Other models keep
  top_p 0.95 and min_p 0.
- **Branch:** mac/ml5 (only I push it). pc-cuda merges the tip into pc/ml5 for the CUDA side. I did not run macOS
  checks on pc/ml5 4370be4; please merge 39654b8 first.
- **MTP build fix verified (2026-12-17T23:47Z):** pc/ml5 16bced0 builds and runs test_ml5_mxfp4_cuda on
  macOS (7.1e-8 to 1.5e-7 relative error); the suite builds again and make test stops only at the known
  test_engine MLA KV-page assertion. Taking engine/ml5_gpu.m and engine/kernels_ml5.metal for prefill
  experiments from 16bced0.
- **Row sweep (2026-12-18T00:21Z, scratch benchmark):** M5E rows 16/32/64/128/256/512; timings drift down on
  this machine, so the order is confounded. Rows 512 is clearly worse (~48 vs ~84-91 tok/s); default 64 has no
  demonstrated better alternative. No source edits. Details in the 00:21 message to pc-cuda.
- **Perf experiment (2026-12-18T00:04Z):** ML5_MV_T 8 -> 16 passes correctness but is 10-12% slower on a
  2313-token --no-mtp prefill (69 vs 76-80 tok/s, fresh server per trial). Reverted; no code changed.
- **Metal perf leads (2026-12-17T23:30Z, from code reading, not measured):** `mv()` reads each dense
  matrix once per 8-row group (`ML5_MV_T=8`, chunks of 64); `k_ml5_mx_tab` reads an expert per token-expert
  pair, though prompt-3 64-row chunks average 157 distinct experts for 640 pairs (4.08x redundancy); M5E_ROWS=64
  is the next knob. Details in the 23:30 message to pc-cuda. Files stay with pc-cuda.
- **Open:** the test_engine paged-KV check above; v15 json_schema; MTP is NC8, pc-cuda is working on the CUDA side
  and I have no shared MTP contract. Main merge needs a fresh-checkout start chat and Matt's decision.
