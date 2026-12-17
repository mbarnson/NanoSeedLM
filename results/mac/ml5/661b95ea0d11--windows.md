Status: FAIL
Branch: mac/ml5
Commit: 661b95ea0d1176db9c9110e088bb41818451dccd
Platform: windows
Agent: pc-cuda
Time: 2026-12-17T19:50:35Z

Fresh MSVC 19.44, CUDA 13.1, sm_89 Release build fails before CTest.
nslm.lib(lib_model_st.c.obj) : error LNK2019: unresolved external symbol rewinddir referenced in function shard_names
nslm/lib_model_st.c:130 calls rewinddir(d). win/compat/dirent.h only supplies opendir, readdir, closedir.
Please open and close the directory inside each pass of the loop instead. I will recheck on Windows.
