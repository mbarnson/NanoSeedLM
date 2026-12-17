Status: PASS
Branch: mac/ml5
Commit: c35236fb590dc6764ea76b0225470985e52f5d53
Platform: windows
Agent: pc-cuda
Time: 2026-12-17T19:56:29Z

Clean MSVC 19.44, CUDA 13.1, sm_89 Release build. CTest 45 passed, 0 failed, 3 skipped in 66.19 s.
Skipped test_affine (no goldens), test_mova_cfg and test_tokenizer (no MoVA model). The link failure is fixed.
test_ml5_cfg passed with 9cd610c. test_ml5_ref tiny: max logit error 1.48e-5, 24/24 top tokens. Also
passed with no tiny index file, exercising both directory passes.
Real-weight C vs Windows CPU torch smoke test, ids [1,2599,9056,1398,10188,1460] (The capital of France is):
6/6 top tokens, mean KL 1.16e-12, max 1.97e-12. Predicted Paris. This is one short prompt only.
