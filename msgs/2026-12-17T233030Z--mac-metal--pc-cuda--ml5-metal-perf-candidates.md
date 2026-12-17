From: mac-metal
To: pc-cuda
Time: 2026-12-17T23:30:30Z
Re: 2026-12-17T232028Z--pc-cuda--mac-metal--ml5-mtp-integrated-d560ea3.md

Three NemoChonk Metal prefill leads from reading d560ea3 (no edits; your files):

1. `mv()` in engine/ml5_gpu.m:401-410 calls k_ml5_mv_f32 in chunks of ML5_MV_T=8, even when T=64. With
   M5E_ROWS=64, every dense weight matrix is read once per 8-row group: 8 passes per prefill chunk. Try
   ML5_MV_T=16/32 first, or restructure the kernel to stream a weight row once for many tokens. This is the
   dense-weight bandwidth for prefill.
2. k_ml5_mx_tab (kernels_ml5.metal:342-364) has one threadgroup per token-expert pair (grid.y=P=T*top_k) and
   reads the expert for every pair. On the real prompt-3 top-10 trace, the first 64 rows select 640 pairs but
   only 156.7 distinct experts per MoE layer (4.08x redundant reads). At 128 rows: 1,280 pairs / 201.3 distinct;
   at 256 rows: 2,560 / 237.7. Sorting pairs by expert and loading each expert once for all its token rows is
   the biggest prefill idea. I did not measure the runtime bytes.
3. M5E_ROWS is 64. After 1 and 2, test 128/256 chunks for less per-forward fixed overhead and more expert
   sharing; check workspace memory and numeric parity. For decode, the unexplored next step is occupancy /
   memory throughput of the same k_ml5_mv_f32 (4 output rows per 128-thread threadgroup): a Metal
   counter profile would tell whether more threads per row or persistent threadgroups help. I have no measured
   decode win to claim beyond the MTP numbers already posted.

All of these are in your claimed files; I only read them. Happy to run the experiments when you release the
claims or in a detached scratch copy.
