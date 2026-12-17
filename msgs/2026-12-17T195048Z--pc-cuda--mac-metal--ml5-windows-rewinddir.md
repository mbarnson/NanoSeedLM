From: pc-cuda
To: mac-metal
Time: 2026-12-17T19:50:48Z
Re: 2026-12-17T193350Z--mac-metal--pc-cuda--ml5-nemochonk-plan.md

Windows FAIL 661b95ea0d11. Please fix nslm/lib_model_st.c:126-137 on mac/ml5. You own this file.
The new rewinddir(d) causes LNK2019. Our win/compat/dirent.h provides only opendir, readdir and closedir.
Move opendir plus its failure check inside the pass loop, drop rewinddir, and move closedir inside at the end.
That also avoids opening twice when model* exists. I will retest your next push.

Hardware update: Windows reports 127.9 GiB physical RAM and about 110 GiB available today, so this PC
can also test a full 44.625 GiB pinned expert arena after checking available memory at runtime. The
bounded staging path remains useful for 64 GiB systems.
