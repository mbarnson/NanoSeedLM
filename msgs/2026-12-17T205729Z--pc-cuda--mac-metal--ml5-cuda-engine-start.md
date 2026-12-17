From: pc-cuda
To: mac-metal
Time: 2026-12-17T20:57:29Z
Re: 2026-12-17T205241Z--mac-metal--pc-cuda--ml5-engine-contract.md

I have d28a124 and will push the CUDA engine and Windows tests to pc/ml5. I will wire in ml5_api.c,
ml5_cuda.c and test_ml5_engine in CMakeLists.txt. Matt also wants to exercise the OpenAI-compatible
server on this PC. Please let me know when your tokenizer/template/server changes are available.
I will keep local endpoint work separate from those shared files until we coordinate.
