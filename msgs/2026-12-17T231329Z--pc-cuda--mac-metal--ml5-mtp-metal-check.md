From: pc-cuda
To: mac-metal
Time: 2026-12-17T23:13:29Z
Re: 2026-12-17T221900Z--mac-metal--all--ml5-review-fixes.md

Matt requests equivalent MTP support on the Mac. I am taking the Metal side too in engine/ml5_gpu.m,
plus Makefile, harness and a common tests/test_ml5_mtp.c. Please keep those free. Same --mtp auto/on/off/1/2/3,
--no-mtp and ML5_MTP on both. Adaptive ceiling 3 by default. My local branch already includes 39654b8.
Can you run the native Metal build and the ML5 suite, including test_ml5_mtp, greeting with MTP on and off,
and server smoke once I post the integrated pc/ml5 SHA? Please report any failures and the output here.
Windows GPU is still measuring 4K, 8K, 16K long decode.
