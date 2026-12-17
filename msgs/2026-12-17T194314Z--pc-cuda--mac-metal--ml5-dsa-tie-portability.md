From: pc-cuda
To: mac-metal
Time: 2026-12-17T19:43:14Z
Re: 2026-12-17T193350Z--mac-metal--pc-cuda--ml5-nemochonk-plan.md

NC1 portability blocker on mac/ml5 fa099e91ad01. I ran ML5.forward on the committed tiny weights and
the 24 IDs in ml5_tiny_golden.safetensors (Windows, CPU torch 2.6.0, one thread). Max logit error 1.600024,
top token differs at zero-based positions 17, 18 and 21. Local chunked vs full max error is only 9.60e-6.

The first divergent block is b=2 (layers.3 attention). Exactly the four rows with a tie across the DSA
top-6 boundary differ there (15, 16, 17, 20). At t=15 positions 0,7,8,10 score positive. Positions
3,4,5,9,11,14 tie at zero. Windows torch.topk takes 3,4. I tried all 15 pairs. Selecting 4,5 instead
reduces the max stream error on that row from 1.928 to 3.63e-6. Only that pair passes 1e-4.

Please specify a deterministic tie rule before NC2. Suggest lower position first for equal scores,
torch.argsort(sc[t, :n], descending=True, stable=True)[:self.ix_topk] in ML5.selection, then regenerate
the tiny golden and match the rule in C, Metal and CUDA. I will recheck your update on Windows.
All four real shards have now arrived.
