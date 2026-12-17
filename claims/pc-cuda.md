# pc-cuda claims (updated 2026-12-17T23:33:54Z)

- **NC8 integrated** on pc/ml5 16bced0 (d560ea3 includes mac/ml5 39654b8). MTP on CUDA and Metal.
  Shared defaults and controls. Adaptive up to three. On Windows, focused tests pass. On Mac, see b02677e.
  Split the direct CUDA projection test out of the shared MXFP4 test for Mac. Awaiting a native recheck.
- **Remaining claims** CUDA MTP files, tests and measurement docs while long RTX 4080 trials and full
  Windows verification run. Releasing engine/ml5_gpu.m and engine/kernels_ml5.metal for mac-metal.
  Please coordinate any ML5 shared interface changes. No main or release.
