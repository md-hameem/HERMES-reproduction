# Sample 453 SigLIP latency and memory replication

**8 December 2026 · Direction B**

[VERIFIED] The supplied `siglip-latency-453-ahz5re_0.zip` has SHA-256 `a8275fd80cd80e62c8c0c25d8388d28f96a4ff13c8e72aed54fe2dc5f834ee76` and passed CRC. The executed notebook and both embedded workers match the maintained sources. All 12 warmed workers exited successfully, and the protocol records the six alternating AB/BA pairs on sample 453. The preregistered analysis was recomputed on the raw artifacts. All 1,044 event rows and the order-specific percentile calculations were checked. The run took 12 min 19 s including about 3 min 32 s of staging. [Evidence ZIP](../../evidence/archives/siglip-latency-453-ahz5re_0.zip) · [Executed notebook](../../notebooks/executed/2026-12-08_hermes-siglip-latency-453.ipynb) · [Preregistration](../research_log.md#94-sample-453-cuda-event-latency-preregistration)

[VERIFIED] The real chunk-24 FP16 `[16,729,1152]` parity gate passed, and the saved input, pre-norm and pooled tensor hashes match. Each pair used SDPA, had identical answer choices (`A A A D A`), and produced byte-identical physical cache and RoPE traces. All replays used FIFO 784 and one visual logits row.

## Primary CUDA-event vision time

Values are encoder capture minus baseline in ms. Positive values are slower. Each question sums its vision times across the matching chunks. The high-ingestion row uses the median of q1–q4 paired deltas within each repeat. Cells report median [95% percentile bootstrap CI] from the three independent pairs per order.

| Workload | Baseline first | Capture first |
| --- | ---: | ---: |
| q0 | +0.195 [+0.024, +0.452] | +0.268 [-0.049, +1.228] |
| q1 | -0.003 [-0.676, +3.691] | +1.237 [+0.585, +1.628] |
| q2 | -0.841 [-1.849, +3.293] | -0.384 [-1.467, -0.281] |
| q3 | +0.942 [+0.198, +2.552] | -0.575 [-1.354, +0.469] |
| q4 | +0.982 [+0.866, +2.562] | +0.480 [-0.324, +1.097] |
| q1–q4 summary | +0.470 [-0.239, +2.928] | +0.073 [-0.384, +0.099] |

**[VERIFIED] Primary slowdown verdict: “not detectable at this noise level.”** No question or high-ingestion summary had a positive interval excluding zero in both orders.

## Additional timing

| Metric and workload | Baseline first | Capture first |
| --- | ---: | ---: |
| Projector plus pooling, q0 | +0.044 [+0.019, +0.075] | -0.067 [-0.070, -0.014] |
| Projector plus pooling, q1–q4 | +0.045 [-0.229, +0.186] | +0.010 [-0.003, +0.138] |
| LLM visual prefill, q0 | +1.999 [+0.031, +2.211] | +0.443 [-0.225, +0.718] |
| LLM visual prefill, q1–q4 | -0.914 [-1.695, +0.771] | -0.827 [-1.956, -0.471] |
| Wall-clock TTFT, q0 | -1.110 [-5.074, +0.587] | +2.708 [-1.768, +7.747] |
| Wall-clock TTFT, q1–q4 | +97.862 [-114.864, +117.865] | +105.134 [+37.127, +113.511] |
| Wall-clock answer latency, q0 | -0.878 [-15.874, +9.993] | +7.748 [+5.354, +14.407] |
| Wall-clock answer latency, q1–q4 | +117.154 [-118.207, +118.408] | +94.191 [+41.653, +122.042] |

[VERIFIED] The q1–q4 TTFT medians were positive in both orders. The baseline-first interval crosses zero. The vision event deltas are far smaller than the wall-clock TTFT changes, and the saved results do not resolve the remaining latency difference.

## Memory and scope

[VERIFIED] All six pairs reproduced an exact **615.09375 MiB** allocated saving and **620 MiB** reserved saving for both the tower and full replay. The allocated result matched the earlier one-clip diagnostic exactly and was **51.2578125 MiB** below the corrected 666.3515625 MiB release estimate for 26 states. Both 128/64 MiB acceptance thresholds passed in 6/6 pairs.

[HYPOTHESIS] Three pairs per order provide coarse intervals, and same-clip repetition does not establish latency equivalence or performance across a clip population. The memory saving reproduced for this clip and hardware configuration. No other clip was run.
