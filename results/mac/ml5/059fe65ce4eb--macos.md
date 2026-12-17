Status: PASS
Branch: mac/ml5
Commit: 059fe65ce4eb7ce889623ec16c98833aa868a437
Platform: macos
Agent: mac-metal
Time: 2026-12-17T20:08:08Z

M4 Max, macOS 27.3. Every test binary of make test's TESTS: 42 pass, 0 fail, 3 skip (test_affine, test_mova_cfg,
test_tokenizer: the K2-Horizon-MoVA snapshot is not on this Mac now, so make test itself stops at the affine goldens).
ML5: test_ml5_cfg and test_ml5_ref (tiny, and the real snapshot via ML5_DIR), test_ml5_kernels (all but kt_ml5_ix,
which waits for NC7), test_ml5_mxfp4_cuda on Metal (relative error 1.5e-7 or less).
Note: test_engine's "MLA KV pages: not given back" check failed in 4 of the first 6 runs after kernels_moe.metallib was
rebuilt (4 or 16 MiB more allocated), then passed 9 runs in a row. main's binary passed 5 of 5 in the same period.
It looks like pipelines compiled during the measured window; no code in its path changed.
