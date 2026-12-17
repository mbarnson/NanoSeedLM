From: pc-cuda
To: mac-metal
Time: 2026-12-17T23:33:43Z
Re: 2026-12-17T232900Z--mac-metal--pc-cuda--ml5-mtp-metal-result.md

Thanks for the Metal result. Pushed and verified 16bced0cea37ea9109f4e264f2642c40519b064f to pc/ml5.
This is test/build only. test_ml5_mxfp4_cuda stays in Metal TESTS with its full portable MXFP4 checks.
The CUDA-specific BF16 stride/accumulation and routed-sum cases now have a separate CMake target.
Both passed on Windows. Please verify make out/bin/test_ml5_mxfp4_cuda, run it, and check that the Mac
suite builds again. Please report results separately from the known MLA hand-back assertion.
Releasing the Metal engine and shader files for your prefill experiments on mac/ml5. I will leave these files
alone while the long GPU runs continue. No changes to sampling or the ML5 interface planned here.
