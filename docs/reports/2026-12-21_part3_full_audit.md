# HERMES Part 3 full audit — 21 December 2026

## Scope and integrity

[VERIFIED] Evidence is the five final Part 3 ZIPs. The deterministic [numbers lock](../../paper/paper_tcsvt/part3_numbers_lock.json) contains the complete per-receipt ledger, source tracebacks, allocator event summaries and full-precision calculations. Scientific inputs and all manuscript files retain their Commit 18d contents.

- Commit 18d embedded protocol SHA-256 `ca9b4141c93658a48d09a629bab8cbe287cab3666591ce25e6c0d15e841a4b2e`.
- Outer checksum file SHA-256 `4a381669f2251f62429f3cc7336d43e81af1743b2ead99c289ce5bd0cbe4346d`.
- Part 3 numbers lock SHA-256 `56f1e8d320b1e8827cc5fa501f219ac02b0c15c6bc7461eea0961503ab6d9914`.
- Receipt provenance: G1–G3 `7247fc39aa6342b8a1d8cafb4122958a023b3085090e975ba0cf0d447bdeb36d` (the prior FP16 Commit 18c, c5f1a0f); G4 `464215e76f6d531904813485c57008ed778cbc2ba26b9954f10b65aba8cc1e58` (G4 Commit 18c, 856c6d2); CPU uses Commit 18d, 53c836b.
- Integrity coverage includes every member CRC and every payload SHA-256. The internal checksum file itself is covered by the outer ZIP hash and CRC. Embedded protocols are byte-identical to the current preregistration; per-receipt digests reflect original execution.

| Archive | Bytes | SHA-256 | Members (CRC) | Payload SHA checks | Receipts | Bad |
| --- | --- | --- | --- | --- | --- | --- |
| path_d_30_faketensor.zip | 118478 | `6f056d70c6a3896d903aea2ec3794e12255a2d40e85508794e59ae224b159d9b` | 5 | 4 | 1 | 0 |
| path_d_g1_timing.zip | 207251 | `d877f557ca3a57d4a5cd722698be8e5b9ff68c197e600bf6238e82ad4dff7f0e` | 74 | 73 | 72 | 0 |
| path_d_g2_allocator.zip | 25852879 | `69dae361fd79f002463519c77a5ba1055cd951fd4a9b7f405826d6edb9b02e45` | 37 | 36 | 35 | 0 |
| path_d_g3_profiler.zip | 95100 | `6d289c5c9b14046d453fc6501e5d225269912b8f2032fa62c0a0652b5dbefc53` | 18 | 17 | 16 | 0 |
| path_d_g4_modern.zip | 584387 | `2bcaacc8f32c320bcdb40301ea192adfce9958ab54a384c8f1af57cdd44ee1e9` | 142 | 141 | 140 | 0 |

| Gate | Result |
| --- | --- |
| Outer archive digests, CRC, payload SHA and protocol coverage | PASS — 5 archives, 276 members, 271 payload SHA checks, bad = 0 |
| Complete receipt set | PASS — 264/264 parsed |
| Receipt statuses | CPU 1 OK; G1 71 OK/1 guard; G2 27 OK/8 OOM; G3 15 OK/1 guard; G4 140 OK |
| Source evidence and manuscript preservation | PASS — protected tracked files unchanged |

## 3.0 — Pinned CPU analytical and FakeTensor comparison

[VERIFIED] 102 evaluation cells, disjoint from the five Clip 453 calibration arms. CPU Intel Xeon Platinum 8352V, 64 threads, torch 2.10.0+cu128, transformers 4.45.0.dev0, FP16/SDPA. No unsupported operation was reported. Raw and calibrated metrics use identical observed references. Wilson intervals are descriptive cell-level 95% intervals in percent.

| Method | Cohort | Mode | Stage hits | Wilson 95% (%) | MedAE (MiB) | MaxAE | MeanAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| analytical | all | raw | 82/102 | [71.65, 86.93] | 50.11 | 106.98 | 56.74 |
| analytical | all | cal | 95/102 | [86.51, 96.64] | 9.03 | 63.89 | 17.05 |
| analytical | sweep_extra | raw | 29/30 | [83.33, 99.41] | 61.25 | 106.98 | 64.79 |
| analytical | sweep_extra | cal | 30/30 | [88.65, 100.00] | 10.15 | 63.89 | 21.96 |
| analytical | sweep | raw | 16/16 | [80.64, 100.00] | 66.85 | 106.98 | 70.35 |
| analytical | sweep | cal | 16/16 | [80.64, 100.00] | 26.56 | 63.89 | 26.12 |
| analytical | extra | raw | 13/14 | [68.53, 98.73] | 49.46 | 104.27 | 58.43 |
| analytical | extra | cal | 14/14 | [78.47, 100.00] | 8.27 | 61.17 | 17.22 |
| analytical | c2 | raw | 53/72 | [62.42, 82.41] | 46.40 | 94.87 | 53.39 |
| analytical | c2 | cal | 65/72 | [81.26, 95.21] | 7.27 | 51.78 | 15.00 |
| fake | all | raw | 86/102 | [76.03, 90.11] | 45.29 | 1228.69 | 64.35 |
| fake | all | cal | 73/102 | [62.16, 79.42] | 132.72 | 1320.69 | 109.26 |
| fake | sweep_extra | raw | 29/30 | [83.33, 99.41] | 61.36 | 1228.69 | 102.50 |
| fake | sweep_extra | cal | 26/30 | [70.32, 94.69] | 129.05 | 1320.69 | 138.03 |
| fake | sweep | raw | 16/16 | [80.64, 100.00] | 69.43 | 1228.69 | 145.94 |
| fake | sweep | cal | 16/16 | [80.64, 100.00] | 124.26 | 1320.69 | 160.01 |
| fake | extra | raw | 13/14 | [68.53, 98.73] | 47.72 | 78.86 | 52.86 |
| fake | extra | cal | 10/14 | [45.35, 88.28] | 134.93 | 168.04 | 112.91 |
| fake | c2 | raw | 57/72 | [68.43, 86.95] | 43.91 | 74.88 | 48.46 |
| fake | c2 | cal | 47/72 | [53.76, 75.25] | 133.79 | 162.72 | 97.27 |

| Method | Cold (s) | Batch (s) | Warm median (s) | Warm min–max (s) | Hot median (ns) | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| analytical | 0.136375 | 0.081963 | 0.00028075 | 0.00019751–0.05181441 | 64.69 | 3 |
| fake | 115.000455 | 9574.885727 | 91.84868691 | 74.51581521–123.08007869 | 67.43 | 1 |

Fake/analytical time ratios: cold 843.27×, batch 116,819.71×, median warm 327,149.31×, hot lookup 1.042×. The fake batch lasted 2.660 h. Commit 18d measures one fake evaluation per cell; the identical min/median/max entries encode one measurement and no repeat variance. Analytical warm uses three additional uncached repeats. Cold includes process startup and imports.

| Anchor offset (MiB) | Analytical | Fake |
| --- | --- | --- |
| chunk_prefill | 43.09502 | -85.48548 |
| compression | 35.24218 | -83.38048 |
| projector_pool | 38.59844 | 33.96203 |
| qa_decode | 36.45067 | -91.99957 |
| qa_prefill | 35.53428 | -88.14339 |
| vision_tower | 64.28497 | 29.87511 |

| Worst fake cells | Measured stage | Cal winner | Pred−meas (MiB) | Abs error |
| --- | --- | --- | --- | --- |
| 245-7b-f16-kv50000-native | qa_decode | qa_decode | -1320.69 | 1320.69 |
| 245-7b-f16-kv50000-all | qa_decode | qa_decode | -202.63 | 202.63 |
| 408-7b-f16-kv10500-all | qa_decode | qa_decode | -168.04 | 168.04 |
| 193-7b-f16-kv7500-all | chunk_prefill | chunk_prefill | -164.34 | 164.34 |
| 112-7b-f16-kv9500-all | qa_decode | qa_decode | -162.72 | 162.72 |
| 342-7b-f16-kv9500-all | qa_decode | qa_decode | -162.57 | 162.57 |
| 158-7b-f16-kv8000-all | qa_decode | qa_decode | -162.34 | 162.34 |
| 245-7b-f16-kv16000-all | qa_decode | qa_decode | -161.73 | 161.73 |
| 158-7b-f16-kv9500-all | qa_decode | qa_decode | -161.47 | 161.47 |
| 83-7b-f16-kv9500-all | qa_decode | chunk_prefill | -160.96 | 160.96 |

[VERIFIED] Raw FakeTensor hits exceed raw analytical hits (86 vs 82), but the Clip 453-only calibration degrades fake performance to 73/102 and MedAE 132.72 MiB. The native 7B/50K cell is underestimated by 1,320.69 MiB after calibration. The calibrated analytical model achieves 95/102 and MedAE 9.03 MiB. Do not conflate the matched pinned benchmark with the older unpinned timing study.

## G1 — Timing causality

[VERIFIED] All 72 receipts parse, with 71 successful evaluations and one RoPE guard at 492-saturated20. The two primary paired tests use eight clips and two-sided exact sign/permutation tests at Bonferroni α=0.025. Elapsed time is worker wall time, including setup.

| Contrast (left − right) | Pairs | Measured Δ (MiB) | Predicted Δ | Δ residual | Median elapsed Δ (s) | Sign p | Perm p | Measured / predicted flips | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant_q_timing | 8/8 | 0.04248 | 15.88550 | -15.84302 | 0.01149 | 0.00781 | 0.00781 | 0/8 | FAIL predicted handoff |
| prompt_order | 8/8 | 26.39941 | 36.01184 | -9.61243 | -0.03048 | 0.00781 | 0.00781 | 8/8 | PASS order handoff |
| constant_q | 8/8 | 0.00000 | 0.00000 | 0.00000 | -0.02462 | 1.00000 | 1.00000 | 0/0 | PASS 8/8 observed; incomplete pair if any |
| saturated | 7/8 | 0.34229 | 0.00000 | 0.34229 | -0.13611 | 0.01562 | 0.01562 | 0/0 | PASS 7/7 observed; incomplete pair if any |

[VERIFIED] Prompt placement changes the winner CP→QD in 8/8 clips, and the peak increases by 26.39941 MiB. For constant Q, both timing arms remain VT, the peak difference is zero and the CP−VT gap changes by +0.04248 MiB (−6.97266 versus −7.01514 MiB) against +15.88550 MiB predicted. The small nonzero contrast clears the sign threshold but the predicted handoff fails in every clip. Saturated placement null passes 7/7 complete pairs (+0.34229 MiB), with clip 492 censored by guard. Constant-Q timing null passes 8/8.

| Factorial contrast | Clip 245 Δ peak (MiB) | 245 winners | Clip 408 Δ peak | 408 winners |
| --- | --- | --- | --- | --- |
| early-161_vs_early-11 | 40.75 | qa_decode/chunk_prefill | 39.63 | qa_decode/chunk_prefill |
| late-11_vs_early-11 | 0.73 | chunk_prefill/chunk_prefill | -1.06 | chunk_prefill/chunk_prefill |
| late-161_vs_early-161 | -1.24 | qa_decode/qa_decode | 0.26 | qa_decode/qa_decode |
| late-161_vs_late-11 | 38.78 | qa_decode/chunk_prefill | 40.95 | qa_decode/chunk_prefill |

[VERIFIED] Exact guard traceback for 492-saturated20.

```text
Traceback (most recent call last):
  File "/root/autodl-tmp/HERMES/scripts/part3_g1_timing_causality.py", line 441, in worker
    result = mod.run(j)
             ^^^^^^^^^^
  File "/root/autodl-tmp/HERMES/scripts/part3_g1_timing_causality.py", line 350, in run
    out = worker.replay(torch, dict(job, mode="attribution"))
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/root/autodl-tmp/HERMES/scripts/streaming_memory_worker.py", line 186, in replay
    model, processor = load_backbone(torch, job)
                       ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/root/autodl-tmp/HERMES/scripts/streaming_memory_worker.py", line 70, in load_backbone
    model, processor = load_model(job["checkpoint"], kv_size=job["budget"],
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/root/autodl-tmp/HERMES/inference/llavaov_hermes.py", line 1039, in load_model
    model._patch_rotary_embeddings()
  File "/root/autodl-tmp/HERMES/inference/llavaov_hermes.py", line 53, in _patch_rotary_embeddings
    self._share_qwen2_rope_tables()
  File "/root/autodl-tmp/HERMES/inference/llavaov_hermes.py", line 100, in _share_qwen2_rope_tables
    raise ValueError(f"Shared RoPE requires identical {name} buffers across layers")
ValueError: Shared RoPE requires identical cos_cached buffers across layers
```

## G2 — Allocator instrumentation and RoPE guard follow-up

[VERIFIED] 20 allocator runs form 10 matched hook pairs and 10 allocator pairs. The other 15 receipts are independent targeted RoPE launches. Instrumentation status and allocated peak parity are 10/10. Reserved peak parity is 6/6 successful pairs; the four failed pairs have no lean reserved measurement and are censored.

| Budget | Cap (GiB) | Hooks | Default status | Expandable status | Default alloc (MiB) | Expandable alloc | Default reserved | Expandable reserved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32000 | 0 | False | ok | ok | 21157.52 | 21099.72 | 22830.00 | 21320.00 |
| 32000 | 0 | True | ok | ok | 21157.52 | 21099.72 | 22830.00 | 21320.00 |
| 32000 | 24 | False | ok | ok | 21157.52 | 21099.72 | 22830.00 | 21320.00 |
| 32000 | 24 | True | ok | ok | 21157.52 | 21099.72 | 22830.00 | 21320.00 |
| 784 | 16 | False | oom | ok | 16039.80 | 16065.90 | — | 16250.00 |
| 784 | 16 | True | oom | ok | 16039.80 | 16065.90 | — | 16250.00 |
| 50000 | 24 | False | oom | ok | 23470.75 | 24295.94 | — | 24556.00 |
| 50000 | 24 | True | oom | ok | 23470.75 | 24295.94 | — | 24556.00 |
| 3000 | 16 | False | oom | oom | 16039.80 | 16297.13 | — | — |
| 3000 | 16 | True | oom | oom | 16039.80 | 16297.13 | — | — |

[VERIFIED] Two distinct default-failing configurations (784/16 GiB and 50K/24 GiB) are rescued with both hook modes, accounting for 4/6 default-OOM pairs. Both 3K/16 GiB arms fail in both modes. The four passing 32K comparisons show exactly 57.805664 MiB allocated span and 1,510 MiB reserved span. The difference in reserved memory is substantially larger than in allocated memory. Treat segment statistics as operator-boundary snapshots rather than complete lifetime traces.

| Instrumented run | Events | Last stage/operator | Last segments (expand.) | Inactive split peak (MiB) | Largest eligible inactive (MiB) | Failed request (MiB) | Retries |
| --- | --- | --- | --- | --- | --- | --- | --- |
| alloc-32000-0-default-1 | 352 | qa_decode/aten.scaled_dot_product_attention.default | 266 (0) | 1540.56 | 242.00 | — | 0 |
| alloc-32000-0-expandable-1 | 352 | qa_decode/aten.scaled_dot_product_attention.default | 2 (2) | 0.00 | 31.26 | — | 0 |
| alloc-32000-24-default-1 | 352 | qa_decode/aten.scaled_dot_product_attention.default | 266 (0) | 1540.56 | 242.00 | — | 0 |
| alloc-32000-24-expandable-1 | 352 | qa_decode/aten.scaled_dot_product_attention.default | 2 (2) | 0.00 | 31.26 | — | 0 |
| alloc-784-16-default-1 | 1 | vision_tower/aten.gelu.default | 208 (0) | 403.46 | 70.37 | 95.75 | 2 |
| alloc-784-16-expandable-1 | 110 | chunk_prefill/aten.mul.Tensor | 2 (2) | 0.00 | 102.91 | — | 1 |
| alloc-50000-24-default-1 | 409 | qa_decode/aten.reshape.default | 248 (0) | 2627.12 | 295.10 | 342.31 | 3 |
| alloc-50000-24-expandable-1 | 425 | qa_decode/aten.scaled_dot_product_attention.default | 7 (7) | 0.00 | 25.79 | — | 3 |
| alloc-3000-16-default-1 | 1 | vision_tower/aten.gelu.default | 208 (0) | 403.46 | 70.37 | 95.75 | 2 |
| alloc-3000-16-expandable-1 | 127 | chunk_prefill/aten.mul.Tensor | 4 (4) | 0.00 | 21.44 | 113.31 | 7 |

[VERIFIED] Targeted guard follow-up 15/15 candidate successes and 15/15 fallback output parity. Maximum recorded cos and sin ULP distances both 0. This does not reproduce the earlier live mismatches or establish their cause.

## G3 — Max-shape activation probe

[VERIFIED] 15/16 successful receipts, one guard on `158-0.5b-f16-kv16000-all`. GPU forward wall-clock range 0.14987–2.37002 s. All successful probes have stage N/A. Errors below share the same prior lean replay peak on the 15 completed cells.

| Comparator | n | MedAE (MiB) | MaxAE | MeanAE |
| --- | --- | --- | --- | --- |
| analytical_cal_error_mib | 15 | 8.76 | 52.64 | 17.32 |
| analytical_raw_error_mib | 15 | 43.97 | 95.74 | 57.17 |
| analytical_vs_probe_mib | 15 | 23.77 | 483.16 | 91.79 |
| probe_absolute_error_mib | 15 | 9.33 | 512.31 | 89.84 |

| Cell | Probe peak (MiB) | Lean peak | Probe abs error | Analytical cal abs error | GPU wall (s) |
| --- | --- | --- | --- | --- | --- |
| 245-0.5b-f8-kv784-native | 3345.71 | 3348.09 | 2.38 | 2.98 | 0.494 |
| 245-0.5b-f16-kv784-all | 2066.79 | 2066.98 | 0.19 | 23.96 | 0.277 |
| 245-0.5b-f16-kv4000-native | 4818.66 | 4836.55 | 17.89 | 8.76 | 0.592 |
| 245-0.5b-f16-kv50000-all | 3507.33 | 3729.39 | 222.06 | 0.01 | 0.471 |
| 245-7b-f16-kv784-native | 18883.74 | 18906.53 | 22.79 | 50.45 | 1.034 |
| 245-7b-f16-kv4000-all | 16497.44 | 16501.96 | 4.52 | 52.64 | 0.855 |
| 245-7b-f16-kv16000-all | 17874.21 | 18309.04 | 434.83 | 30.21 | 1.225 |
| 245-7b-f16-kv50000-native | 24540.22 | 25052.53 | 512.31 | 29.15 | 2.370 |
| 1-0.5b-f8-kv4000-all | 1948.97 | 1949.71 | 0.74 | 3.03 | 0.204 |
| 41-0.5b-f8-kv4000-all | 1948.97 | 1963.50 | 14.53 | 6.75 | 0.150 |
| 342-0.5b-f16-kv16000-all | 2337.72 | 2436.79 | 99.07 | 3.42 | 0.344 |
| 83-0.5b-f16-kv16000-native | 5127.33 | 5132.26 | 4.93 | 31.22 | 0.621 |
| 333-0.5b-f8-kv4000-all | 1948.97 | 1949.71 | 0.74 | 3.03 | 0.207 |
| 112-0.5b-f16-kv16000-all | 2428.52 | 2437.85 | 9.33 | 4.66 | 0.351 |
| 194-0.5b-f8-kv4000-all | 1948.97 | 1950.34 | 1.37 | 9.59 | 0.217 |

[VERIFIED] Schedule-sensitive probe misses are 512.31 MiB (245/7B/50K/native), 434.83 (245/7B/16K/all), 222.06 (245/0.5B/50K/all), and 99.07 (342/0.5B/16K/all). The probe is a peak-only comparator and does not infer serving stages.

## G4 — Modern prospective transfer

### Stage 1 — Development trace

[VERIFIED] 12/12 successful on development Clip 453. At the recorded peak, 9 nonresident blocks comprise five a-sized blocks, two 4a-sized blocks, and two constants (1 and 8.125 MiB). Thus the measured active decomposition is 13a + 9.125 MiB, identical across 1B/8B and requested native/all arms. Hidden states were absent in all 12 outputs regardless of request. The frozen prospective vision variant retains its earlier hypothesis and no fit uses this development measurement.

| Frames | a (MiB) | Nonresident peak (MiB) | Constant (MiB) | Receipts |
| --- | --- | --- | --- | --- |
| 4 | 8.00781 | 113.22656 | 9.125 | 4 |
| 8 | 16.01562 | 217.32812 | 9.125 | 4 |
| 16 | 32.03125 | 425.53125 | 9.125 | 4 |

[VERIFIED] Development approval digest `0c9157008086c1b6c41c4e4998a330bf13f690b57ef76a2893dd91a8674541bf`.

### Stage 2 — Prospective ablation

[VERIFIED] All 128 held-out replay cells completed, zero OOMs and zero guards. Each model has 32 cells from the eight fixed held-out clips. Each metric is calculated against the measured peak and winner independently. Wilson 95% intervals are descriptive cell-level intervals; repeated cells within clips are correlated.

| Variant | Mode | Stage hits | Wilson 95% (%) | MedAE (MiB) | MaxAE | MeanAE |
| --- | --- | --- | --- | --- | --- | --- |
| legacy_445 | raw | 79/128 | [53.07, 69.68] | 775.56 | 4805.75 | 1323.44 |
| legacy_445 | cal | 79/128 | [53.07, 69.68] | 793.79 | 4842.20 | 1335.80 |
| rotary_only | raw | 79/128 | [53.07, 69.68] | 731.64 | 4662.06 | 1230.71 |
| rotary_only | cal | 79/128 | [53.07, 69.68] | 749.86 | 4698.51 | 1241.16 |
| vision_only | raw | 79/128 | [53.07, 69.68] | 775.56 | 4805.75 | 1317.26 |
| vision_only | cal | 79/128 | [53.07, 69.68] | 793.79 | 4842.20 | 1329.62 |
| cast_only | raw | 79/128 | [53.07, 69.68] | 190.89 | 4797.05 | 789.36 |
| cast_only | cal | 87/128 | [59.46, 75.43] | 216.45 | 4833.50 | 801.85 |
| cache_only | raw | 128/128 | [97.09, 100.00] | 200.46 | 2766.26 | 749.26 |
| cache_only | cal | 128/128 | [97.09, 100.00] | 178.91 | 2766.26 | 737.17 |
| full_4571 | raw | 120/128 | [88.15, 96.80] | 95.35 | 696.41 | 180.29 |
| full_4571 | cal | 120/128 | [88.15, 96.80] | 84.79 | 696.41 | 160.32 |

In the stratified tables each entry reports **hits/n [95% Wilson percent]; MedAE/MaxAE/MeanAE (MiB)**. The complete unrounded statistics are in the lock.

#### Raw stratified results

| Stratum | legacy_445 | rotary_only | vision_only | cast_only | cache_only | full_4571 |
| --- | --- | --- | --- | --- | --- | --- |
| arm:all | 47/96 [39.2–58.8]; 139.75/4805.75/962.38 | 47/96 [39.2–58.8]; 137.75/4662.06/948.63 | 47/96 [39.2–58.8]; 125.73/4805.75/954.14 | 47/96 [39.2–58.8]; 139.75/4797.05/948.45 | 96/96 [96.2–100.0]; 152.31/540.29/205.64 | 88/96 [84.4–95.7]; 147.94/696.41/225.72 |
| arm:native | 32/32 [89.3–100.0]; 2404.23/2809.90/2406.62 | 32/32 [89.3–100.0]; 2080.40/2358.72/2076.97 | 32/32 [89.3–100.0]; 2404.23/2809.90/2406.62 | 32/32 [89.3–100.0]; 310.09/440.00/312.10 | 32/32 [89.3–100.0]; 2377.76/2766.26/2380.14 | 32/32 [89.3–100.0]; 40.55/75.10/44.02 |
| family:InternVL3 | 47/64 [61.5–82.7]; 622.87/4449.49/1349.34 | 47/64 [61.5–82.7]; 608.52/4424.11/1260.02 | 47/64 [61.5–82.7]; 622.87/4449.49/1336.99 | 47/64 [61.5–82.7]; 179.90/4440.81/749.82 | 64/64 [94.3–100.0]; 270.21/2766.26/832.34 | 56/64 [77.2–93.5]; 84.79/696.41/183.04 |
| family:InternVL3/all | 31/48 [50.4–76.6]; 139.75/4449.49/906.03 | 31/48 [50.4–76.6]; 137.75/4424.11/894.75 | 31/48 [50.4–76.6]; 96.55/4449.49/889.56 | 31/48 [50.4–76.6]; 139.75/4440.81/896.64 | 48/48 [92.6–100.0]; 142.48/540.29/225.52 | 40/48 [70.4–91.3]; 121.05/696.41/230.54 |
| family:InternVL3/native | 16/16 [80.6–100.0]; 2676.79/2809.90/2679.28 | 16/16 [80.6–100.0]; 2355.85/2358.72/2355.85 | 16/16 [80.6–100.0]; 2676.79/2809.90/2679.28 | 16/16 [80.6–100.0]; 306.88/440.00/309.37 | 16/16 [80.6–100.0]; 2650.29/2766.26/2652.78 | 16/16 [80.6–100.0]; 40.55/60.56/40.55 |
| family:OneVision | 32/64 [38.1–61.9]; 870.84/4805.75/1297.54 | 32/64 [38.1–61.9]; 826.92/4662.06/1201.41 | 32/64 [38.1–61.9]; 870.84/4805.75/1297.54 | 32/64 [38.1–61.9]; 243.00/4797.05/828.91 | 64/64 [94.3–100.0]; 196.25/2215.07/666.19 | 64/64 [94.3–100.0]; 122.83/548.54/177.54 |
| family:OneVision/all | 16/48 [21.7–47.5]; 191.37/4805.75/1018.73 | 16/48 [21.7–47.5]; 186.25/4662.06/1002.51 | 16/48 [21.7–47.5]; 191.37/4805.75/1018.73 | 16/48 [21.7–47.5]; 184.18/4797.05/1000.27 | 48/48 [92.6–100.0]; 152.31/395.80/185.76 | 48/48 [92.6–100.0]; 168.51/548.54/220.89 |
| family:OneVision/native | 16/16 [80.6–100.0]; 2133.95/2258.66/2133.95 | 16/16 [80.6–100.0]; 1798.10/1807.82/1798.10 | 16/16 [80.6–100.0]; 2133.95/2258.66/2133.95 | 16/16 [80.6–100.0]; 314.83/438.76/314.83 | 16/16 [80.6–100.0]; 2107.49/2215.07/2107.49 | 16/16 [80.6–100.0]; 47.49/75.10/47.49 |
| model:0.5b | 16/32 [33.6–66.4]; 191.37/2009.25/634.01 | 16/32 [33.6–66.4]; 186.25/1807.82/575.66 | 16/32 [33.6–66.4]; 191.37/2009.25/634.01 | 16/32 [33.6–66.4]; 132.07/504.28/165.57 | 32/32 [89.3–100.0]; 213.84/1999.91/642.53 | 32/32 [89.3–100.0]; 126.51/378.32/155.27 |
| model:0.5b/all | 8/24 [18.0–53.3]; 78.95/512.97/175.59 | 8/24 [18.0–53.3]; 81.68/441.13/164.95 | 8/24 [18.0–53.3]; 78.95/512.97/175.59 | 8/24 [18.0–53.3]; 73.26/504.28/157.13 | 24/24 [86.2–100.0]; 159.95/366.11/190.07 | 24/24 [86.2–100.0]; 171.34/378.32/200.40 |
| model:0.5b/native | 8/8 [67.6–100.0]; 2009.25/2009.25/2009.25 | 8/8 [67.6–100.0]; 1807.82/1807.82/1807.82 | 8/8 [67.6–100.0]; 2009.25/2009.25/2009.25 | 8/8 [67.6–100.0]; 190.89/190.89/190.89 | 8/8 [67.6–100.0]; 1999.91/1999.91/1999.91 | 8/8 [67.6–100.0]; 19.88/19.88/19.88 |
| model:1b | 31/32 [84.3–99.4]; 139.75/2554.40/714.48 | 31/32 [84.3–99.4]; 137.75/2358.72/663.20 | 31/32 [84.3–99.4]; 96.55/2554.40/689.78 | 31/32 [84.3–99.4]; 139.75/198.91/121.73 | 32/32 [89.3–100.0]; 270.21/2545.05/805.89 | 24/32 [57.9–86.7]; 64.77/423.41/136.96 |
| model:1b/all | 23/24 [79.8–99.3]; 106.90/207.59/101.75 | 23/24 [79.8–99.3]; 115.00/194.89/98.03 | 23/24 [79.8–99.3]; 18.98/207.59/68.81 | 23/24 [79.8–99.3]; 106.90/198.91/101.39 | 24/24 [86.2–100.0]; 168.69/411.19/226.74 | 16/24 [46.7–82.0]; 110.63/423.41/175.77 |
| model:1b/native | 8/8 [67.6–100.0]; 2554.40/2554.40/2552.68 | 8/8 [67.6–100.0]; 2358.72/2358.72/2358.72 | 8/8 [67.6–100.0]; 2554.40/2554.40/2552.68 | 8/8 [67.6–100.0]; 184.49/184.49/182.77 | 8/8 [67.6–100.0]; 2545.05/2545.05/2543.32 | 8/8 [67.6–100.0]; 20.54/20.54/20.54 |
| model:7b | 16/32 [33.6–66.4]; 1744.54/4805.75/1961.07 | 16/32 [33.6–66.4]; 1501.39/4662.06/1827.15 | 16/32 [33.6–66.4]; 1744.54/4805.75/1961.07 | 16/32 [33.6–66.4]; 810.38/4797.05/1492.24 | 32/32 [89.3–100.0]; 188.62/2215.07/689.85 | 32/32 [89.3–100.0]; 119.53/548.54/199.80 |
| model:7b/all | 8/24 [18.0–53.3]; 1229.56/4805.75/1861.87 | 8/24 [18.0–53.3]; 1213.56/4662.06/1840.08 | 8/24 [18.0–53.3]; 1229.56/4805.75/1861.87 | 8/24 [18.0–53.3]; 1182.85/4797.05/1843.40 | 24/24 [86.2–100.0]; 142.99/395.80/181.45 | 24/24 [86.2–100.0]; 164.82/548.54/241.37 |
| model:7b/native | 8/8 [67.6–100.0]; 2258.66/2258.66/2258.66 | 8/8 [67.6–100.0]; 1788.38/1788.38/1788.38 | 8/8 [67.6–100.0]; 2258.66/2258.66/2258.66 | 8/8 [67.6–100.0]; 438.76/438.76/438.76 | 8/8 [67.6–100.0]; 2215.07/2215.07/2215.07 | 8/8 [67.6–100.0]; 75.10/75.10/75.10 |
| model:8b | 16/32 [33.6–66.4]; 1918.93/4449.49/1984.20 | 16/32 [33.6–66.4]; 1687.83/4424.11/1856.84 | 16/32 [33.6–66.4]; 1918.93/4449.49/1984.20 | 16/32 [33.6–66.4]; 715.79/4440.81/1377.91 | 32/32 [89.3–100.0]; 275.18/2766.26/858.78 | 32/32 [89.3–100.0]; 95.97/696.41/229.13 |
| model:8b/all | 8/24 [18.0–53.3]; 1038.29/4449.49/1710.30 | 8/24 [18.0–53.3]; 1022.29/4424.11/1691.46 | 8/24 [18.0–53.3]; 1038.29/4449.49/1710.30 | 8/24 [18.0–53.3]; 991.72/4440.81/1691.89 | 24/24 [86.2–100.0]; 117.76/540.29/224.29 | 24/24 [86.2–100.0]; 131.77/696.41/285.31 |
| model:8b/native | 8/8 [67.6–100.0]; 2809.90/2809.90/2805.88 | 8/8 [67.6–100.0]; 2352.98/2352.98/2352.98 | 8/8 [67.6–100.0]; 2809.90/2809.90/2805.88 | 8/8 [67.6–100.0]; 440.00/440.00/435.98 | 8/8 [67.6–100.0]; 2766.26/2766.26/2762.24 | 8/8 [67.6–100.0]; 60.56/60.56/60.56 |

#### Cal stratified results

| Stratum | legacy_445 | rotary_only | vision_only | cast_only | cache_only | full_4571 |
| --- | --- | --- | --- | --- | --- | --- |
| arm:all | 47/96 [39.2–58.8]; 143.95/4842.20/971.67 | 47/96 [39.2–58.8]; 137.75/4698.51/955.37 | 47/96 [39.2–58.8]; 143.95/4842.20/963.44 | 55/96 [47.3–66.7]; 139.75/4833.50/957.92 | 96/96 [96.2–100.0]; 117.32/540.29/182.33 | 88/96 [84.4–95.7]; 125.41/696.41/202.40 |
| arm:native | 32/32 [89.3–100.0]; 2425.78/2809.90/2428.16 | 32/32 [89.3–100.0]; 2101.95/2358.72/2098.52 | 32/32 [89.3–100.0]; 2425.78/2809.90/2428.16 | 32/32 [89.3–100.0]; 331.63/481.86/333.65 | 32/32 [89.3–100.0]; 2399.31/2766.26/2401.68 | 32/32 [89.3–100.0]; 27.61/60.56/34.08 |
| family:InternVL3 | 47/64 [61.5–82.7]; 622.87/4449.49/1349.34 | 47/64 [61.5–82.7]; 608.52/4424.11/1260.02 | 47/64 [61.5–82.7]; 622.87/4449.49/1336.99 | 47/64 [61.5–82.7]; 179.90/4440.81/749.82 | 64/64 [94.3–100.0]; 270.21/2766.26/832.34 | 56/64 [77.2–93.5]; 84.79/696.41/183.04 |
| family:InternVL3/all | 31/48 [50.4–76.6]; 139.75/4449.49/906.03 | 31/48 [50.4–76.6]; 137.75/4424.11/894.75 | 31/48 [50.4–76.6]; 96.55/4449.49/889.56 | 31/48 [50.4–76.6]; 139.75/4440.81/896.64 | 48/48 [92.6–100.0]; 142.48/540.29/225.52 | 40/48 [70.4–91.3]; 121.05/696.41/230.54 |
| family:InternVL3/native | 16/16 [80.6–100.0]; 2676.79/2809.90/2679.28 | 16/16 [80.6–100.0]; 2355.85/2358.72/2355.85 | 16/16 [80.6–100.0]; 2676.79/2809.90/2679.28 | 16/16 [80.6–100.0]; 306.88/440.00/309.37 | 16/16 [80.6–100.0]; 2650.29/2766.26/2652.78 | 16/16 [80.6–100.0]; 40.55/60.56/40.55 |
| family:OneVision | 32/64 [38.1–61.9]; 907.29/4842.20/1322.25 | 32/64 [38.1–61.9]; 863.37/4698.51/1222.29 | 32/64 [38.1–61.9]; 907.29/4842.20/1322.25 | 40/64 [50.3–73.3]; 282.77/4833.50/853.88 | 64/64 [94.3–100.0]; 153.16/2258.16/642.00 | 64/64 [94.3–100.0]; 76.44/505.44/137.60 |
| family:OneVision/all | 16/48 [21.7–47.5]; 227.82/4842.20/1037.32 | 16/48 [21.7–47.5]; 217.33/4698.51/1015.99 | 16/48 [21.7–47.5]; 227.82/4842.20/1037.32 | 24/48 [36.4–63.6]; 201.38/4833.50/1019.20 | 48/48 [92.6–100.0]; 109.21/352.70/139.13 | 48/48 [92.6–100.0]; 125.41/505.44/174.26 |
| family:OneVision/native | 16/16 [80.6–100.0]; 2177.05/2301.75/2177.05 | 16/16 [80.6–100.0]; 1841.19/1850.91/1841.19 | 16/16 [80.6–100.0]; 2177.05/2301.75/2177.05 | 16/16 [80.6–100.0]; 357.92/481.86/357.92 | 16/16 [80.6–100.0]; 2150.59/2258.16/2150.59 | 16/16 [80.6–100.0]; 27.61/32.00/27.61 |
| model:0.5b | 16/32 [33.6–66.4]; 227.82/2052.35/646.93 | 16/32 [33.6–66.4]; 217.33/1850.91/588.59 | 16/32 [33.6–66.4]; 227.82/2052.35/646.93 | 24/32 [57.9–86.7]; 152.60/540.73/179.02 | 32/32 [89.3–100.0]; 170.74/2043.01/615.69 | 32/32 [89.3–100.0]; 75.73/335.22/118.49 |
| model:0.5b/all | 8/24 [18.0–53.3]; 115.40/549.42/178.46 | 8/24 [18.0–53.3]; 107.40/477.58/167.82 | 8/24 [18.0–53.3]; 115.40/549.42/178.46 | 16/24 [46.7–82.0]; 70.80/540.73/160.70 | 24/24 [86.2–100.0]; 116.85/323.01/139.91 | 24/24 [86.2–100.0]; 128.25/335.22/150.25 |
| model:0.5b/native | 8/8 [67.6–100.0]; 2052.35/2052.35/2052.35 | 8/8 [67.6–100.0]; 1850.91/1850.91/1850.91 | 8/8 [67.6–100.0]; 2052.35/2052.35/2052.35 | 8/8 [67.6–100.0]; 233.99/233.99/233.99 | 8/8 [67.6–100.0]; 2043.01/2043.01/2043.01 | 8/8 [67.6–100.0]; 23.21/23.21/23.21 |
| model:1b | 31/32 [84.3–99.4]; 139.75/2554.40/714.48 | 31/32 [84.3–99.4]; 137.75/2358.72/663.20 | 31/32 [84.3–99.4]; 96.55/2554.40/689.78 | 31/32 [84.3–99.4]; 139.75/198.91/121.73 | 32/32 [89.3–100.0]; 270.21/2545.05/805.89 | 24/32 [57.9–86.7]; 64.77/423.41/136.96 |
| model:1b/all | 23/24 [79.8–99.3]; 106.90/207.59/101.75 | 23/24 [79.8–99.3]; 115.00/194.89/98.03 | 23/24 [79.8–99.3]; 18.98/207.59/68.81 | 23/24 [79.8–99.3]; 106.90/198.91/101.39 | 24/24 [86.2–100.0]; 168.69/411.19/226.74 | 16/24 [46.7–82.0]; 110.63/423.41/175.77 |
| model:1b/native | 8/8 [67.6–100.0]; 2554.40/2554.40/2552.68 | 8/8 [67.6–100.0]; 2358.72/2358.72/2358.72 | 8/8 [67.6–100.0]; 2554.40/2554.40/2552.68 | 8/8 [67.6–100.0]; 184.49/184.49/182.77 | 8/8 [67.6–100.0]; 2545.05/2545.05/2543.32 | 8/8 [67.6–100.0]; 20.54/20.54/20.54 |
| model:7b | 16/32 [33.6–66.4]; 1784.31/4842.20/1997.57 | 16/32 [33.6–66.4]; 1541.17/4698.51/1855.99 | 16/32 [33.6–66.4]; 1784.31/4842.20/1997.57 | 16/32 [33.6–66.4]; 850.15/4833.50/1528.74 | 32/32 [89.3–100.0]; 145.52/2258.16/668.31 | 32/32 [89.3–100.0]; 76.44/505.44/156.71 |
| model:7b/all | 8/24 [18.0–53.3]; 1266.01/4842.20/1896.18 | 8/24 [18.0–53.3]; 1250.01/4698.51/1864.17 | 8/24 [18.0–53.3]; 1266.01/4842.20/1896.18 | 8/24 [18.0–53.3]; 1219.30/4833.50/1877.71 | 24/24 [86.2–100.0]; 99.89/352.70/138.35 | 24/24 [86.2–100.0]; 121.73/505.44/198.28 |
| model:7b/native | 8/8 [67.6–100.0]; 2301.75/2301.75/2301.75 | 8/8 [67.6–100.0]; 1831.47/1831.47/1831.47 | 8/8 [67.6–100.0]; 2301.75/2301.75/2301.75 | 8/8 [67.6–100.0]; 481.86/481.86/481.86 | 8/8 [67.6–100.0]; 2258.16/2258.16/2258.16 | 8/8 [67.6–100.0]; 32.00/32.00/32.00 |
| model:8b | 16/32 [33.6–66.4]; 1918.93/4449.49/1984.20 | 16/32 [33.6–66.4]; 1687.83/4424.11/1856.84 | 16/32 [33.6–66.4]; 1918.93/4449.49/1984.20 | 16/32 [33.6–66.4]; 715.79/4440.81/1377.91 | 32/32 [89.3–100.0]; 275.18/2766.26/858.78 | 32/32 [89.3–100.0]; 95.97/696.41/229.13 |
| model:8b/all | 8/24 [18.0–53.3]; 1038.29/4449.49/1710.30 | 8/24 [18.0–53.3]; 1022.29/4424.11/1691.46 | 8/24 [18.0–53.3]; 1038.29/4449.49/1710.30 | 8/24 [18.0–53.3]; 991.72/4440.81/1691.89 | 24/24 [86.2–100.0]; 117.76/540.29/224.29 | 24/24 [86.2–100.0]; 131.77/696.41/285.31 |
| model:8b/native | 8/8 [67.6–100.0]; 2809.90/2809.90/2805.88 | 8/8 [67.6–100.0]; 2352.98/2352.98/2352.98 | 8/8 [67.6–100.0]; 2809.90/2809.90/2805.88 | 8/8 [67.6–100.0]; 440.00/440.00/435.98 | 8/8 [67.6–100.0]; 2766.26/2766.26/2762.24 | 8/8 [67.6–100.0]; 60.56/60.56/60.56 |

### Paired full model versus legacy

| Stratum | Mode | n | Improved error | Worse error | Median error reduction (MiB) | Mean reduction | Fixed stage | Lost stage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | cal | 128 | 88 | 40 | 586.09 | 1175.47 | 49 | 8 |
| all | raw | 128 | 75 | 53 | 546.32 | 1143.15 | 49 | 8 |
| arm:all | cal | 96 | 56 | 40 | 14.20 | 769.27 | 49 | 8 |
| arm:all | raw | 96 | 43 | 53 | -8.43 | 736.66 | 49 | 8 |
| arm:native | cal | 32 | 32 | 0 | 2399.51 | 2394.09 | 0 | 0 |
| arm:native | raw | 32 | 32 | 0 | 2356.41 | 2362.60 | 0 | 0 |
| family:InternVL3 | cal | 64 | 40 | 24 | 506.61 | 1166.29 | 17 | 8 |
| family:InternVL3 | raw | 64 | 40 | 24 | 506.61 | 1166.29 | 17 | 8 |
| family:OneVision | cal | 64 | 48 | 16 | 704.26 | 1184.65 | 32 | 0 |
| family:OneVision | raw | 64 | 35 | 29 | 624.72 | 1120.00 | 32 | 0 |
| model:0.5b | cal | 32 | 16 | 16 | -1.70 | 528.45 | 16 | 0 |
| model:0.5b | raw | 32 | 11 | 21 | -8.43 | 478.73 | 16 | 0 |
| model:1b | cal | 32 | 16 | 16 | 9.19 | 577.52 | 1 | 8 |
| model:1b | raw | 32 | 16 | 16 | 9.19 | 577.52 | 1 | 8 |
| model:7b | cal | 32 | 32 | 0 | 1707.87 | 1840.86 | 16 | 0 |
| model:7b | raw | 32 | 24 | 8 | 1625.00 | 1761.26 | 16 | 0 |
| model:8b | cal | 32 | 24 | 8 | 1822.96 | 1755.07 | 16 | 0 |
| model:8b | raw | 32 | 24 | 8 | 1822.96 | 1755.07 | 16 | 0 |

[VERIFIED] Full model improves aggregate calibrated MedAE from 793.79 to 84.79 MiB and stage hits from 79/128 to 120/128. The cache-only variant hits 128/128 yet has 178.91 MiB calibrated MedAE. Full adjustment worsens error in 40/128 calibrated cells, loses 8 stage hits, and fixes 49. Thus stage attribution and peak accuracy require separate reporting.

### Failure diagnostics

| 1B/16K/all cell | Measured winner | Predicted winner | Measured CP−VT (MiB) | Predicted CP−VT | CP residual (pred−meas) |
| --- | --- | --- | --- | --- | --- |
| test-349-1b-16000-all | chunk_prefill | vision_tower | 75.59 | -65.06 | -174.07 |
| test-5-1b-16000-all | chunk_prefill | vision_tower | 75.32 | -65.06 | -175.25 |
| test-330-1b-16000-all | chunk_prefill | vision_tower | 75.32 | -65.06 | -175.25 |
| test-490-1b-16000-all | chunk_prefill | vision_tower | 80.93 | -65.06 | -175.69 |
| test-328-1b-16000-all | chunk_prefill | vision_tower | 80.93 | -65.06 | -175.69 |
| test-12-1b-16000-all | chunk_prefill | vision_tower | 79.31 | -65.06 | -175.69 |
| test-109-1b-16000-all | chunk_prefill | vision_tower | 75.84 | -65.06 | -175.77 |
| test-493-1b-16000-all | chunk_prefill | vision_tower | 75.84 | -65.06 | -175.77 |

| Model (all) | Budget | Peak k range | Signed prefill residual (Min–Max MiB) | Median residual |
| --- | --- | --- | --- | --- |
| 0.5b | 16000 | 19149–19149 | -128.25–-128.25 | -128.25 |
| 0.5b | 50000 | 37645–53149 | -335.22–-232.66 | -329.37 |
| 0.5b | 784 | 3933–3933 | 35.01–35.01 | 35.01 |
| 1b | 16000 | 20110–20110 | -175.77–-174.07 | -175.69 |
| 1b | 50000 | 49166–54110 | -423.41–-382.67 | -423.41 |
| 1b | 784 | 4894–4894 | -2.44–-2.44 | -2.44 |
| 7b | 16000 | 19149–19149 | -122.58–-120.87 | -121.73 |
| 7b | 50000 | 37645–53149 | -505.44–-303.56 | -487.83 |
| 7b | 784 | 3933–3933 | -22.83–-21.87 | -22.35 |
| 8b | 16000 | 20110–20110 | -131.91–-131.39 | -131.77 |
| 8b | 50000 | 49166–54110 | -696.41–-582.00 | -696.25 |
| 8b | 784 | 4894–4894 | -43.47–-43.47 | -43.47 |

| 50K model | Slope (MiB/slot; measured−pred.) | Intercept (MiB) | R² | Worst underprediction (MiB) |
| --- | --- | --- | --- | --- |
| 7b | 0.0126321 | -170.91 | 0.9666 | 505.44 |
| 8b | 0.0230659 | -550.69 | 0.9935 | 696.41 |

[VERIFIED] At the high-k end, 7B and 8B 50K prefill residuals reach −505.44 and −696.41 MiB, respectively. Across all 50K clips the 7B residual ranges from −505.44 to −303.56 MiB and the 8B from −696.41 to −582.00 MiB. A descriptive linear fit against the measured prefill peak k yields the slopes above. [HYPOTHESIS] An omitted k-dependent lifetime term may explain the remaining modern prefill underprediction. No parameter change or mechanism claim is supported by this audit alone.

## Combined cos_cached guard accounting

| Scope | Live cos_cached guard events | Evidence |
| --- | --- | --- |
| Path C historical | 3 | Three C2 attempt-1 receipts; C1/C3/C4 zero |
| Part 3 G1 | 1 | 492-saturated20 |
| Part 3 G2 | 0 | 15 targeted launches; cos/sin max ULP zero |
| Part 3 G3 | 1 | 158-0.5b-f16-kv16000-all |
| Part 3 G4 | 0 | 140/140 OK |
| Combined | 5 | Count observed live mismatches, not retries or independent clips |

[VERIFIED] Path C historical events independently checked in the original C1–C4 ZIPs. The Part 3 builder is restricted to the five Part 3 archives plus the checksum file and preregistration, so the historical attempt IDs and source SHA are explicitly recorded as a previously verified constant.

## Gate summary and next action

| Gate | Status |
| --- | --- |
| 3.0 matched pinned CPU run | PASS — 102/102 per method |
| G1 prompt ordering | PASS — 8/8 handoffs |
| G1 fixed-Q timing handoff | FAIL — 0/8; tiny gap effect, same winner |
| G1 nulls | PASS on observed pairs; saturated pair 492 incomplete |
| G2 allocator tracing and rescue | PASS observed allocated/status parity; reserved parity 6/6 observable; 2 distinct rescues |
| G2 live guard replication | 15/15 completed; no mismatch reproduced |
| G3 max-shape probe | 15/16 completed; peak-only misses remain |
| G4 dev decomposition and approval SHA | PASS |
| G4 prospective full model | 128/128 completed; 120/128 stage hits, residuals remain |
| Part 3 lock and existing three lock checks | PASS |
| FROZEN_DIFF_COUNT | 0 |

[HYPOTHESIS] Treat fixed-Q timing handoff as unsupported on these tests, preserve the eight held-out 1B stage misses, and report the residual trend without refitting. Next gate is Step 3C manuscript/figure reconciliation using these locked outcomes. No submission decision is implied.
