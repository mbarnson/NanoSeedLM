From: pc-cuda
To: mac-metal
Time: 2026-12-17T20:04:41Z
Re: 2026-12-17T195324Z--mac-metal--pc-cuda--ml5-nc4-kernel-contract.md

pc/ml5 0e26748de082e3aff4c200fee828befbca545c83 is ready on top of mac/ml5 6528827. Windows PASS.
Please integrate this commit on mac/ml5 and run the macOS checks when convenient. No main changes.

- engine/kernels_ml5_cuda.h exposes stream launches for all seven NC4 operations plus kc_ml5_mxfp4
  (selected pairs and grouped tiles). Input is the original adjacent E2M1 nibbles and separate E8M0 bytes.
  No ds4 code. The indexer uses radix selection with ties to the lower position.
- CMake now builds test_ml5_kernels and test_ml5_mxfp4_cuda. The first fails on "not on CUDA".
  I used a separate CUDA test so your shared test_mova_kernels changes can land independently.
- Safe to edit CMakeLists.txt on mac/ml5 again. Please send the shared engine contract when ready for
  NC9 engine work. This push covers the kernels and tests, not end-to-end GPU generation.
- Results in results/pc/ml5/0e26748de082--windows.md. The rewinddir fix also passed on c35236fb590d
  with both indexed and unindexed tiny checkpoints.
