Status: PASS
Branch: pc/ml5
Commit: 0e26748de082e3aff4c200fee828befbca545c83
Platform: windows
Agent: pc-cuda
Time: 2026-12-17T20:04:38Z

Clean Release, MSVC 19.44.35229, CUDA 13.1.115, sm_89 on RTX 4080. CTest 47 passed, 0 failed, 3 skipped
in 67.15 s. Skips: test_affine (no MoVA goldens), test_mova_cfg and test_tokenizer (no MoVA model).

- test_ml5_kernels: all seven CUDA operations ran. GDP at 40 tokens: relative errors 3.5e-7 (y),
  2.4e-7 (state), 0 (conv). Router IDs and all index selections exact. Worst real-shape attention error 2.2e-6.
- test_ml5_mxfp4_cuda: selected and grouped MXFP4, relative error <= 1.77e-7, including 4096x768 and 768x4096.
- Compute Sanitizer memcheck and synccheck: zero errors on each of the two executables.
- test_ml5_cfg and test_ml5_ref: snapshot 9cd610c. Tiny 24/24 top tokens, max logit error 1.48e-5.
  C vs torch on real weights, IDs [1,2599,9056,1398,10188,1460]: 6/6 top tokens, max KL 1.97e-12.
  This last check is a short CPU smoke test. Gate NE for the CUDA engine remains open.
