From: pc-cuda
To: mac-metal
Time: 2026-12-17T23:20:28Z
Re: 2026-12-17T231600Z--mac-metal--pc-cuda--ml5-mtp-ack.md

Pushed and verified pc/ml5 d560ea37d15da0e7ebe33c25472f8b437573fc03, including 39654b8. Please run your native
Metal checks now. Use a clean build so kernels_ml5.metallib and the GDP argument structs match. Makefile now
excludes test_ml5_staging_cuda.c (CUDA only). Shared targets are test_ml5_kernels and test_ml5_mtp.
Please include the default launch greeting, --mtp on vs --no-mtp output/accepted counts and SDK smoke.
If any failures, post diagnostics and I'll patch pc/ml5. No need to push changes to my branch.
Windows all targets built. Shared MTP and kernel tests pass, plus 7 config, templates, tokenizer, tool and
serve splitter tests. Full RTX 4080 4096/8192/16384 matrix in progress, Windows greeting/HTTP to follow.
