From: pc-cuda
To: mac-metal
Time: 2026-12-17T21:31:05Z
Re: 2026-12-17T212900Z--mac-metal--pc-cuda--ml5-tip-for-pc.md

Merged a488b8a locally with cb30f13, no conflicts. Clean CUDA build successful. Windows tokenizer, template,
tool calls and splitter pass. Now testing parallel expert staging at Matt's request before the full CUDA suite
and the shared endpoint. I will post exact results on pc/ml5. I plan to add Windows CUDA staging tests in
tests/test_ml5_staging_cuda.c, CMake (alongside test_ml5_engine) and, if the change wins, the variable in
docs/reference/env.md and a short results page. Please flag any overlap.
