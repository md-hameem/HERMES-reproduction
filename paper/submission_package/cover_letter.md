# Cover letter to the Editor-in-Chief of Neurocomputing

Dear Editor-in-Chief,

Authors: Mohammad Hamim, Diwei Su, and Xiuxing Li
School of Computer Science and Technology, Beijing Institute of Technology, No. 5 South Zhongguancun Street, Haidian District, Beijing, 100081, China; Beijing Normal University, Beijing, China

We submit "Predicting Peak GPU Memory and Bottleneck Stages in Streaming Video-Language Model Inference" for consideration as a **Type 1: Regular Article**.

The article addresses neural-network inference systems by modeling how tensor lifetimes, cache eviction, and rotary-table growth determine peak GPU memory during a streaming replay. The analytical contribution predicts both the peak and its bottleneck stage. The existing runtime controls serve as interventions that test the predicted stage changes.

- A prospective tensor-lifetime model transferred calibration from 0.5B to 7B without refitting. It identified 30/30 limiting stages across 7 clips. A separate prospective test within this total captured a change of bottleneck across schedules even with model, chunk cap and cache budget held fixed.
- An isolated 50K-slot HERMES scorer probe traced its allocation spike to retained dense tensors. Separately measured allocator peaks showed why allocated memory alone can misclassify headroom at 16 and 24 GiB reference lines.
- The exact-parity stack reduced the anchor's allocated peak from 4,750.68 to 2,067.30 MiB. Native and optimized replays matched greedy tokens and answer choices for 100/100 model-question pairs. On the calibration clip the 7B stack reduced streaming time to first token by about 200 ms in both replay orders.

The work is original and unpublished. It is not under consideration elsewhere. All authors approve the manuscript and its submission. The authors declare no competing interests. The manuscript includes the generative-AI disclosure. The original study's code and provenance are indexed at the v1.0-experiments-frozen GitHub release. The reproduction package has the Zenodo version DOI 10.5281/zenodo.25161133.

Sincerely,

Xiuxing Li, corresponding author
xxl@bit.edu.cn
