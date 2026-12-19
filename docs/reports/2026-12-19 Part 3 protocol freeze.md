# Part 3 protocol freeze, 19 December 2026

The [pre-GPU review](https://app.notion.com/p/43a293c21861812cbf6bc781eb98fd88) motivated a correction to the model contract and a prospective test of timing at fixed prompt length. The [manifest](../part3_preregistration.json) and [eight-cell notebook](../../notebooks/hermes-part3-run.ipynb) define the experiment. The commit introducing this manifest identifies the preregistration. Use the whole checkout, including the original archives.

## Evidence before launch

[VERIFIED] Manifest SHA-256 is `62c4e6ce3a9b4173b54abb287a0d0c8463e019b312c590962d4430b302ae8dcc`. The source cutoffs are the last annotated question times, which lower-bound duration. Media availability and usable frame counts require offline verification. G1 and G4 exclude the earlier memory-study cohorts and the prior 50-video subset. The earlier 498-video policy study covers these videos, so unseen refers to memory transfer only.

| Suite | Sample IDs in execution order | Design |
| --- | --- | --- |
| G1 | 84, 370, 177, 306, 34, 283, 107, 492 | Eight fixed schedules per clip, plus separate 2 by 2 blocks on 245 and 408 |
| G4 | 349, 5, 330, 490, 328, 12, 109, 493 | Four models by four settings per clip, following 12 development traces on 453 |

[VERIFIED] Each G1 content replicate has the same input geometry under each controlled schedule. All eight give the following CPU predictions in MiB. The calibrated endpoints differ by up to 0.013565 MiB from the requested rounded targets. The original offsets remain unchanged.

| Contrast | Raw CP minus VT | Calibrated CP minus VT | Raw / calibrated winner |
| --- | ---: | ---: | --- |
| 322, 344 seconds | 28.286376953125 | 7.096435546875 | CP / CP |
| 326, 344 seconds | 12.40087890625 | -8.7890625 | CP / VT |
| Either timing null | 12.40087890625 | -8.7890625 | CP / VT |

The first gap minus the second is 15.885498046875 MiB. Placement predicts calibrated CP at 2418.601806640625 MiB and QD at 2454.6136474609375 MiB. Both saturated arms predict the latter peak. Both timing nulls predict VT at 1952.73779296875 MiB. Neither duplicated geometry nor predicted signs establish a measured effect. Report clip-level signs, both controls and missing blocks. The 1 MiB null tolerance was chosen before launch.

## Offline execution and stopping conditions

Use the repository root on exp/path-c-v3 and set PART3_ROOT if the AutoDL root differs from /root/autodl-tmp. Pre-stage gate0_venv, venv_modern, local snapshots with revision metadata, and the media listed by cell 1. The runner does not download assets. Keep the original evidence under version control unchanged. Use a fresh output directory under evidence/archives/part3_2026_12. Preserve any failed receipts and started markers. Inspect failures before considering a separately documented rerun.

1. Run cell 1, then the pinned CPU comparison. Fit the fake offsets on the five 453 arms before evaluating 102 other cells. The cold process includes imports. Hot timing measures a dictionary lookup. Unsupported operators stop progression.
2. Run the randomized interventions, paired allocator probes and synthetic maximum-shape comparator. The pre-init reading uses nvidia-smi because a CUDA memory query initializes the context. The largest inactive block is a same-stream, same-pool candidate. A snapshot after an operator can miss transient internal allocations. An OOM outside dispatch has no ATen operator label. Interpret censored peaks separately.
3. Inspect the development trace addresses, shapes and live blocks before entering the digest in cell 7. The IV3 vision increment is a working hypothesis. If inspection motivates a different equation, issue another preregistration before testing. Cell 8 checks each receipt and archive. No evidence ZIP is created by the local dry run.

[HYPOTHESIS] Actual device outcomes, operator-specific allocation lifetimes, pinned FakeTensor compatibility, and the proposed context and rounding mechanisms remain unverified. Defer figure revisions until Step 3C.
