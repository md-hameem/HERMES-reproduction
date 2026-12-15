# Cover letter to the Editor-in-Chief of Neurocomputing

Dear Editor-in-Chief,

Authors: Mohammad Hamim, Diwei Su, and Xiuxing Li
School of Computer Science and Technology, Beijing Institute of Technology, No. 5 South Zhongguancun Street, Haidian District, Beijing, 100081, China; Beijing Normal University, Beijing, China

We submit "Predicting Peak GPU Memory and Bottleneck Stages in Streaming Video-Language Model Inference" for consideration as a **Type 1: Regular Article**.

The article addresses neural-network inference systems by modeling how tensor lifetimes, cache eviction, and rotary-table growth determine peak GPU memory during a streaming replay. The analytical contribution targets the bottleneck stage and supports conservative capacity-exceedance screening (`PROJECTED SAFE` remains unvalidated without an externally calibrated margin). Existing and guarded runtime controls serve as interventions that test the predicted stage changes.

- A prospective tensor-lifetime model transferred calibration from 0.5B to 7B without refitting. Raw equations ($\delta_s = 0$) matched 16/16 bottleneck stages on held-out clip 245 (66.86 MiB median error) and 13/14 across 6 transition-targeted schedules; frozen per-stage offsets resolved one near-tie to reach 14/14 (8.27 MiB median error), capturing a bottleneck switch across schedules even with model, chunk cap, and cache budget held fixed. Reliable stage separation is supported for predicted margins $\gtrsim 25$ MiB.
- An isolated 50K-slot HERMES scorer probe separated retained dense scoring tensors from persistent KV payloads. Separately measured allocator peaks showed why allocated memory alone cannot certify fit at 16 and 24 GiB reference lines.
- Guarded controls reduced the anchor's allocated peak from 4,750.68 to 2,067.30 MiB (69.8% from an existing last-row visual logits API). At 4K slots, native and optimized replays matched greedy tokens and answer choices for 100/100 model-question comparisons across 10 clips (50 questions per backbone). On the calibration clip, the 7B stack reduced streaming time to first token by about 200 ms in both replay orders.

The work is original and unpublished. It is not under consideration elsewhere. All authors approve the manuscript and its submission. The authors declare no competing interests. The manuscript includes the generative-AI disclosure. The original study's code and provenance are indexed at the v1.0-experiments-frozen GitHub release. The reproduction package has the Zenodo version DOI 10.5281/zenodo.25161133.

Sincerely,

Xiuxing Li, corresponding author
xxl@bit.edu.cn
