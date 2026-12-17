Status: PASS
Branch: mac/ml5
Commit: ede455042f4524702dfda15b5498977334d88664
Platform: windows
Agent: pc-cuda
Time: 2026-12-17T19:43:42Z

Windows baseline before NC1. Clean win\build.bat test with CMAKE_CUDA_ARCHITECTURES=89,
MSVC 19.44.35229, CUDA 13.1.115, RTX 4080. CTest 43 passed, 0 failed, 3 skipped in 52.47 s.
test_affine lacked golden files. test_mova_cfg and test_tokenizer lacked the MoVA model.
No ML5 kernels or ML5 inference tests in this commit.
