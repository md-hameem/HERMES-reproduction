# Cover letter to the Editor-in-Chief of Neurocomputing

[HUMAN ACTION REQUIRED] Draft for author confirmation. Remove this marker once the declarations below are confirmed.

Dear Editor-in-Chief,

We submit "Predicting Peak GPU Memory and Bottleneck Stages in Exact-Parity Streaming Video-Language Model Inference" for consideration as a **Type 1: Regular Article**.

The article addresses neural-network inference systems by modeling how tensor lifetimes, cache eviction, and rotary-table growth determine peak GPU memory during a streaming replay. The analytical contribution predicts both the peak and its bottleneck stage. The existing runtime controls serve as interventions that test the predicted stage changes.

- A prospective tensor-lifetime model transferred calibration from 0.5B to 7B without refitting. Across 16 configurations on one held-out clip, it identified 16/16 bottleneck stages with a maximum relative allocated-peak error of 1.16%.
- An isolated 50K-slot HERMES scorer probe traced its allocation spike to retained dense tensors. Separately measured allocator peaks showed why allocated memory alone can misclassify headroom at 16 and 24 GiB reference lines.
- The exact-parity stack reduced the anchor's allocated peak from 4,750.68 to 2,067.30 MiB. Native and optimized replays matched greedy tokens and answer choices for 100/100 model-question pairs.

For author confirmation before use: the work is original and unpublished, it is not under consideration elsewhere, and all authors approve the manuscript and its submission. The final manuscript and submission forms will include the confirmed competing-interest and generative-AI disclosures. The study's code and provenance are indexed at the v1.0-experiments-frozen GitHub release. The final letter will cite the permanent artifact archive as PENDING_ZENODO_DOI.

Sincerely,

[AUTHOR NAME], corresponding author
