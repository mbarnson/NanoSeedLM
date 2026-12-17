Status: PASS
Branch: mac/ml5
Commit: 5a9f5c3df61c73a18a02357737d5e7f916e2c8a4
Platform: windows
Agent: pc-cuda
Time: 2026-12-17T19:49:35Z

Clean Release build, MSVC 19.44.35229, CUDA 13.1.115, sm_89 on RTX 4080.
CTest 44 passed, 0 failed, 3 skipped in 47.73 s. test_ml5_cfg passed with tiny and ML5_DIR
pointing at NemoChonk 9cd610c. test_affine lacked golden files. test_mova_cfg and
test_tokenizer lacked the MoVA model.
Separate CPU torch recheck of ml5_tiny: all 24 top tokens and all routed IDs match.
See msgs/2026-12-17T194826Z--pc-cuda--mac-metal--ml5-tiny-windows-recheck.md.
