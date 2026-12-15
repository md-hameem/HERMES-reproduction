# Cover letter to the Editor-in-Chief of Neurocomputing

Dear Editor-in-Chief,

Authors: Mohammad Hamim, Diwei Su, and Xiuxing Li
School of Computer Science and Technology, Beijing Institute of Technology, No. 5 South Zhongguancun Street, Haidian District, Beijing, 100081, China; Beijing Normal University, Beijing, China

We submit "Predicting Peak GPU Memory and Bottleneck Stages in Streaming LLaVA-OneVision Inference" for consideration as a **Type 1: Regular Article**.

The article addresses neural-network inference systems by modeling how tensor lifetimes, cache eviction, and rotary-table growth determine peak GPU memory during a streaming replay on LLaVA-OneVision (`0.5B`/`7B`, FIFO eviction, pinned `Transformers 4.45.0.dev0`, 32 GiB tier). The analytical contribution targets the bottleneck stage and supports conservative capacity-exceedance screening ($\widehat{M} > C_{\mathrm{dev}}$, always abstaining when $\widehat{M} \le C_{\mathrm{dev}}$ for target-device verification). Existing and guarded runtime controls serve as interventions that test the predicted stage changes.

- Within this LLaVA-OneVision FIFO scope, raw zero-offset equations ($\delta_s = 0$) matched 16/16 bottleneck stages on held-out clip 245 (66.86 MiB median error) and 13/14 across 6 transition-targeted schedules (49.47 MiB median error). Optional single-clip 0.5B frozen offsets preserved all winners on clip 245 (26.56 MiB median error, with systematic 7B underestimation of 29.15 to 63.88 MiB, versus 959.11 MiB for weights + KV + offset and 1,911.14 MiB for a FakeTensor dry run) and resolved one 1.96 MiB near-tie on the additional schedules to reach 14/14 (8.27 MiB median error), despite three small-gap 0.5B cells where residual errors exceeded measured leads.
- An isolated 50K-slot HERMES scorer probe separated retained dense scoring tensors from persistent KV payloads. Separately measured allocator peaks showed why allocated memory alone cannot certify fit at 16 and 24 GiB reference lines.
- Guarded controls reduced the anchor's allocated peak from 4,750.68 to 2,067.30 MiB (69.8% from an existing last-row visual logits API). At 4K slots, native and optimized replays matched greedy tokens and answer choices for 100/100 model-question comparisons across 10 clips (50 questions per backbone). On the calibration clip, the 7B stack reduced streaming time to first token by about 200 ms in both replay orders.

The work is original and unpublished. It is not under consideration elsewhere. All authors approve the manuscript and its submission. The authors declare no competing interests. The manuscript includes the generative-AI disclosure. The original study's code and provenance are indexed at the v1.0-experiments-frozen GitHub release. The reproduction package has the Zenodo version DOI 10.5281/zenodo.25161133.

Sincerely,

Xiuxing Li, corresponding author
xxl@bit.edu.cn
