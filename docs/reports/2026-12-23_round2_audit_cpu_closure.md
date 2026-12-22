# Round-2 audit CPU closure — 2026-12-23

[VERIFIED] Frozen archive receipts and existing locks supply the measurement references. All new fits and sensitivity analyses are retrospective. The full per-cell predictions, exact inputs, statistical definitions, byte ledgers, and source SHA-256s are in [audit_round2_lock.json](../../paper/paper_tcsvt/audit_round2_lock.json).

## 1. Empirical stage regression

OLS minimum-norm least squares and ridge on training-only standardized predictors, unpenalized intercept. Six separate stage targets plus independently fit lean peak target. CV selects alpha minimizing mean fold MAE across all seven targets, with leave-training-clip-out whenever at least two training clips; Clip 245 alone uses leave-training-cell-out. C2 LOCO CV is nested entirely inside each training fold; pooled coefficients are rank-deficient when optimization indicators coincide. The compact per-scale model uses three slopes plus intercept.

W frozen weight MiB; c_max maximum physical retained cache over all visual boundaries and before QA; q_max maximum actual visual chunk token count; Q_max maximum prompt length; sigma_log and sigma_cap binary optimization indicators; J number of distinct RoPE tables. All derive from frozen job schedule and model, with no measured information.

| Features | Training split | Model | Stage hits | Equal-clip accuracy | Peak MedAE | Peak MaxAE | Direct MedAE | Direct MaxAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per_scale_compact | A_clip245 | linear | 30/72 | 0.3875 | 995.725 | 1708.32 | 1086.79 | 1617.25 |
| per_scale_compact | A_clip245 | ridge_alpha_1 | 30/72 | 0.3875 | 959.161 | 1744.88 | 1048.84 | 1737.07 |
| per_scale_compact | A_clip245 | ridge_cv | 30/72 | 0.3875 | 995.721 | 1708.32 | 1086.78 | 1617.26 |
| per_scale_compact | B_clip245_plus_pathB | linear | 31/72 | 0.395833 | 503.652 | 2690 | 542.221 | 2678.89 |
| per_scale_compact | B_clip245_plus_pathB | ridge_alpha_1 | 30/72 | 0.3875 | 490.804 | 2688.74 | 532.226 | 2674.57 |
| per_scale_compact | B_clip245_plus_pathB | ridge_cv | 30/72 | 0.3875 | 474.131 | 2658.5 | 506.3 | 2631.42 |
| per_scale_compact | C_c2_loco | linear | 51/72 | 0.65 | 59.733 | 2666.14 | 41.8825 | 2597.24 |
| per_scale_compact | C_c2_loco | ridge_alpha_1 | 49/72 | 0.620833 | 61.804 | 2409.88 | 48.8466 | 2355.75 |
| per_scale_compact | C_c2_loco | ridge_cv | 50/72 | 0.629167 | 80.3516 | 2409.88 | 57.1995 | 2355.75 |
| pooled | A_clip245 | linear | 45/72 | 0.6 | 245.492 | 575.691 | 647.541 | 911.347 |
| pooled | A_clip245 | ridge_alpha_1 | 51/72 | 0.65 | 257.157 | 1059.4 | 409.239 | 1173.19 |
| pooled | A_clip245 | ridge_cv | 51/72 | 0.65 | 252.657 | 510.612 | 497.532 | 700.1 |
| pooled | B_clip245_plus_pathB | linear | 51/72 | 0.65 | 125.068 | 462.172 | 269.606 | 680.361 |
| pooled | B_clip245_plus_pathB | ridge_alpha_1 | 46/72 | 0.608333 | 182.436 | 631.474 | 237.431 | 670.142 |
| pooled | B_clip245_plus_pathB | ridge_cv | 51/72 | 0.65 | 126.214 | 449.034 | 262.217 | 649.213 |
| pooled | C_c2_loco | linear | 44/72 | 0.591667 | 9.88897 | 125.453 | 8.66114 | 136.805 |
| pooled | C_c2_loco | ridge_alpha_1 | 45/72 | 0.6125 | 29.5585 | 999.772 | 32.5283 | 1026.24 |
| pooled | C_c2_loco | ridge_cv | 44/72 | 0.591667 | 10.1458 | 125.263 | 8.62676 | 136.57 |

Training set A contains 16 Clip-245 cells, B contains 30 cells (including 14 Path B cells) and C holds one C2 clip out at a time. The external test comprises 72 cells and 24 clips. All peak errors below are MiB.

## 2. Analytical and FakeTensor calibration

| Method | Mode | Cohort | Hits | MedAE | MaxAE | Hit flips (all102) |
| --- | --- | --- | --- | --- | --- | --- |
| analytical_gamma_enabled | raw | all_full_precision | 82/102 | 50.1085 | 106.979 | 0 |
| analytical_gamma_enabled | raw | c2_full_precision | 53/72 | 46.3999 | 94.8686 | 0 |
| analytical_gamma_enabled | cal | all_full_precision | 95/102 | 9.03174 | 63.8839 | 0 |
| analytical_gamma_enabled | cal | c2_full_precision | 65/72 | 7.26736 | 51.7735 | 0 |
| analytical_gamma_zero | raw | all_full_precision | 79/102 | 51.8949 | 106.979 | 0 |
| analytical_gamma_zero | raw | c2_full_precision | 51/72 | 47.9685 | 94.8686 | 0 |
| analytical_gamma_zero | cal | all_full_precision | 97/102 | 8.08163 | 63.8839 | 0 |
| analytical_gamma_zero | cal | c2_full_precision | 67/72 | 6.92108 | 51.7735 | 0 |
| fake | raw | all_full_precision | 86/102 | 45.2941 | 1228.69 | 0 |
| fake | raw | c2_full_precision | 57/72 | 43.9108 | 74.8855 | 0 |
| fake | cal | all_full_precision | 73/102 | 132.72 | 1320.69 | 0 |
| fake | cal | c2_full_precision | 47/72 | 133.785 | 162.723 | 0 |


| Method | LOCO calibration | Hits | MedAE | MaxAE |
| --- | --- | --- | --- | --- |
| analytical_gamma_enabled | all_C2_training_global_peak_offset | 53/72 | 8.80268 | 49.0755 |
| analytical_gamma_enabled | within_model_arm_global_peak_offset | 53/72 | 4.18048 | 25.8967 |
| analytical_gamma_enabled | within_model_arm_stage_offsets | 64/72 | 3.71564 | 15.3206 |
| analytical_gamma_zero | all_C2_training_global_peak_offset | 51/72 | 8.80384 | 48.8407 |
| analytical_gamma_zero | within_model_arm_global_peak_offset | 51/72 | 3.54976 | 25.8967 |
| analytical_gamma_zero | within_model_arm_stage_offsets | 66/72 | 3.82336 | 15.3206 |
| fake | all_C2_training_global_peak_offset | 57/72 | 7.6898 | 31.0107 |
| fake | within_model_arm_global_peak_offset | 57/72 | 5.48821 | 25.0809 |
| fake | within_model_arm_stage_offsets | 53/72 | 3.65145 | 24.7164 |

Pinned CPU receipt serializes only the median offset and evaluation cells; all five raw anchor vectors were discarded by benchmark(). Individual raw anchor predictions cannot be identified from the six medians. The local package versions are different from the pinned archived receipt; no substitute values are invented.

| Clip-453 anchor | Stage | Measured MiB | Analytical raw MiB | FakeTensor raw MiB |
| --- | --- | --- | --- | --- |
| 453-0.5b-f16-kv784-native | chunk_prefill | 4750.68 | 4707.59 | N/A |
| 453-0.5b-f16-kv784-native | compression | 2001.13 | 1965.89 | N/A |
| 453-0.5b-f16-kv784-native | projector_pool | 2722.38 | 2686.07 | N/A |
| 453-0.5b-f16-kv784-native | qa_decode | 2008.83 | 1972.38 | N/A |
| 453-0.5b-f16-kv784-native | qa_prefill | 2016.29 | 1980.75 | N/A |
| 453-0.5b-f16-kv784-native | vision_tower | 2874.02 | 2812.08 | N/A |
| 453-0.5b-f16-kv784-logits16 | chunk_prefill | 2144.79 | 2101.59 | N/A |
| 453-0.5b-f16-kv784-logits16 | compression | 2001.13 | 1965.89 | N/A |
| 453-0.5b-f16-kv784-logits16 | projector_pool | 2724.67 | 2686.07 | N/A |
| 453-0.5b-f16-kv784-logits16 | qa_decode | 2008.83 | 1972.38 | N/A |
| 453-0.5b-f16-kv784-logits16 | qa_prefill | 2016.29 | 1980.75 | N/A |
| 453-0.5b-f16-kv784-logits16 | vision_tower | 2876.37 | 2812.08 | N/A |
| 453-0.5b-f16-kv784-capture | chunk_prefill | 2147.47 | 2101.59 | N/A |
| 453-0.5b-f16-kv784-capture | compression | 2003.8 | 1965.89 | N/A |
| 453-0.5b-f16-kv784-capture | projector_pool | 2038.5 | 1994.09 | N/A |
| 453-0.5b-f16-kv784-capture | qa_decode | 2008.83 | 1972.38 | N/A |
| 453-0.5b-f16-kv784-capture | qa_prefill | 2016.29 | 1980.75 | N/A |
| 453-0.5b-f16-kv784-capture | vision_tower | 2262.83 | 2171.36 | N/A |
| 453-0.5b-f16-kv784-share_rope | chunk_prefill | 1950.28 | 1908.91 | N/A |
| 453-0.5b-f16-kv784-share_rope | compression | 1806.81 | 1773.21 | N/A |
| 453-0.5b-f16-kv784-share_rope | projector_pool | 2531.07 | 2493.4 | N/A |
| 453-0.5b-f16-kv784-share_rope | qa_decode | 1823.92 | 1788.38 | N/A |
| 453-0.5b-f16-kv784-share_rope | qa_prefill | 1832.28 | 1796.75 | N/A |
| 453-0.5b-f16-kv784-share_rope | vision_tower | 2682.76 | 2619.41 | N/A |
| 453-0.5b-f16-kv784-all | chunk_prefill | 1951.19 | 1908.91 | N/A |
| 453-0.5b-f16-kv784-all | compression | 1806.81 | 1773.21 | N/A |
| 453-0.5b-f16-kv784-all | projector_pool | 1843.23 | 1801.42 | N/A |
| 453-0.5b-f16-kv784-all | qa_decode | 1823.92 | 1788.38 | N/A |
| 453-0.5b-f16-kv784-all | qa_prefill | 1832.28 | 1796.75 | N/A |
| 453-0.5b-f16-kv784-all | vision_tower | 2067.3 | 1978.69 | N/A |

All five measured anchor stage vectors are present in the JSON. The following are the exact anchor median signed residuals and C2 per-stage medians; applying the negative FakeTensor offsets to already negative C2 residuals worsens error.

| Stage | Anchor median pred−meas | Fitted offset | C2 raw median | C2 calibrated median |
| --- | --- | --- | --- | --- |
| chunk_prefill | 85.4855 | -85.4855 | -50.1756 | -135.661 |
| compression | 83.3805 | -83.3805 | -66.0718 | -149.452 |
| projector_pool | -33.962 | 33.962 | -41.6102 | -7.64813 |
| qa_decode | 91.9996 | -91.9996 | -42.3005 | -134.3 |
| qa_prefill | 88.1434 | -88.1434 | -40.8306 | -128.974 |
| vision_tower | -29.8751 | 29.8751 | -38.9329 | -9.05777 |


## 3. Uncached CPU timing and exact archived speedups

AMD Ryzen 5 5500U with Radeon Graphics; Python 3.13.13; 12 logical cores. 10,000 uncached stage_bytes calls for first evaluation cell, and 10,000 round-robin calls distributed across all 102 evaluation cells. Cell creation, imports and I/O outside timing. Wall-clock samples are immutable local observations, not recomputed in --check.

Local timing observations and pinned archive ratios are from different CPU hosts.

| Scope | Calls | Min (s) | Median (s) | P95 (s) | Max (s) | Mean (s) |
| --- | --- | --- | --- | --- | --- | --- |
| first_clip245 | 10000 | 0.0003176 | 0.0003309 | 0.000382705 | 0.001274 | 0.00033870125 |
| all102_round_robin | 10000 | 0.0001631 | 0.0002448 | 0.0003613 | 0.001131 | 0.00025233119 |


| Archived time | Analytical (s) | Fake (s) | Ratio |
| --- | --- | --- | --- |
| batch_s | 0.0819629282 | 9574.88573 | 116,819.7× |
| cold_s | 0.136375047 | 115.000455 | 843.3× |
| warm_median_s | 0.000280754641 | 91.8486869 | 327,149.3× |


## 4. C2 primary Gamma-zero sensitivity, magnitude and paired inference

R retains Base(J P') including 4 d_h J (P'-P) persistent growth; the gamma_zero replay omits only the additional growth branch. Frozen offsets retained unchanged, so this is post-hoc sensitivity.

The full summary includes four cohorts, two scales, four model-specific predicted-margin bins and both raw and calibrated variants. The equal-clip intervals use 10,000 fixed-seed draws of entire clips.

| Gamma mode | Cohort | Mode | Hits | Equal clip | Clip CI | Wilson CI | MedAE | MaxAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gamma_enabled | all102 | cal | 95/102 | 0.896774 | [0.8225806451612904, 0.9612903225806452] | [0.8650704496132519, 0.9663617791231328] | 9.03174 | 63.8839 |
| gamma_enabled | all102 | raw | 82/102 | 0.735484 | [0.6258064516129033, 0.832258064516129] | [0.7164524743574987, 0.8693293231613177] | 50.1085 | 106.979 |
| gamma_enabled | c2 | cal | 65/72 | 0.866667 | [0.7708333333333334, 0.9500000000000001] | [0.8126495420487314, 0.9521036800263443] | 7.26736 | 51.7735 |
| gamma_enabled | c2 | raw | 53/72 | 0.679167 | [0.5583333333333332, 0.7916666666666666] | [0.6242413795382338, 0.824062233402328] | 46.3999 | 94.8686 |
| gamma_enabled | clip245 | cal | 16/16 | 1 | [1.0, 1.0] | [0.8063923194655637, 1.0] | 26.5634 | 63.8839 |
| gamma_enabled | clip245 | raw | 16/16 | 1 | [1.0, 1.0] | [0.8063923194655637, 1.0] | 66.8556 | 106.979 |
| gamma_enabled | path_b | cal | 14/14 | 1 | [1.0, 1.0] | [0.7846891972623643, 1.0] | 8.27048 | 61.1723 |
| gamma_enabled | path_b | raw | 13/14 | 0.916667 | [0.75, 1.0] | [0.6853129557584889, 0.9872777847521093] | 49.4658 | 104.267 |
| gamma_zero | all102 | cal | 97/102 | 0.919355 | [0.8548387096774194, 0.9838709677419355] | [0.8903421993187709, 0.9788824034510856] | 8.08163 | 63.8839 |
| gamma_zero | all102 | raw | 79/102 | 0.696774 | [0.5838709677419355, 0.8032258064516129] | [0.684310164821846, 0.8447830716467625] | 51.8949 | 106.979 |
| gamma_zero | c2 | cal | 67/72 | 0.895833 | [0.8125, 0.9791666666666666] | [0.8475202051632649, 0.9699746184342299] | 6.92108 | 51.7735 |
| gamma_zero | c2 | raw | 51/72 | 0.65 | [0.5207291666666667, 0.7708333333333334] | [0.5949425733065095, 0.8006194381116332] | 47.9685 | 94.8686 |
| gamma_zero | clip245 | cal | 16/16 | 1 | [1.0, 1.0] | [0.8063923194655637, 1.0] | 26.5634 | 63.8839 |
| gamma_zero | clip245 | raw | 16/16 | 1 | [1.0, 1.0] | [0.8063923194655637, 1.0] | 66.8556 | 106.979 |
| gamma_zero | path_b | cal | 14/14 | 1 | [1.0, 1.0] | [0.7846891972623643, 1.0] | 8.73349 | 61.1723 |
| gamma_zero | path_b | raw | 12/14 | 0.833333 | [0.6666666666666666, 1.0] | [0.6005862050302965, 0.9599060787285351] | 52.8713 | 104.267 |


| Gamma mode | Prediction | Scale / predicted margin | Hits | MedAE | MaxAE |
| --- | --- | --- | --- | --- | --- |
| gamma_enabled | cal | 0.5b | 49/56 | 5.65857 | 31.2231 |
| gamma_enabled | cal | 7b | 16/16 | 32.5212 | 51.7735 |
| gamma_enabled | cal | >=50 | 23/23 | 29.7109 | 51.5387 |
| gamma_enabled | cal | [0,10) | 23/30 | 4.54956 | 11.5171 |
| gamma_enabled | cal | [10,25) | 14/14 | 10.4919 | 32.8812 |
| gamma_enabled | cal | [25,50) | 5/5 | 29.2833 | 51.7735 |
| gamma_enabled | raw | 0.5b | 37/56 | 43.2753 | 74.3182 |
| gamma_enabled | raw | 7b | 16/16 | 68.9718 | 94.8686 |
| gamma_enabled | raw | >=50 | 24/24 | 65.8429 | 94.6337 |
| gamma_enabled | raw | [0,10) | 9/21 | 47.0068 | 56.2344 |
| gamma_enabled | raw | [10,25) | 11/18 | 41.0002 | 52.858 |
| gamma_enabled | raw | [25,50) | 9/9 | 65.734 | 94.8686 |
| gamma_zero | cal | 0.5b | 51/56 | 4.84689 | 31.2231 |
| gamma_zero | cal | 7b | 16/16 | 32.5212 | 51.7735 |
| gamma_zero | cal | >=50 | 23/23 | 29.7109 | 51.5387 |
| gamma_zero | cal | [0,10) | 24/29 | 3.1499 | 14.8584 |
| gamma_zero | cal | [10,25) | 15/15 | 6.90686 | 32.8812 |
| gamma_zero | cal | [25,50) | 5/5 | 29.2833 | 51.7735 |
| gamma_zero | raw | 0.5b | 35/56 | 43.3615 | 74.3182 |
| gamma_zero | raw | 7b | 16/16 | 68.9718 | 94.8686 |
| gamma_zero | raw | >=50 | 24/24 | 65.8429 | 94.6337 |
| gamma_zero | raw | [0,10) | 7/20 | 49.5347 | 57.9534 |
| gamma_zero | raw | [10,25) | 9/17 | 40.9346 | 56.1829 |
| gamma_zero | raw | [25,50) | 11/11 | 65.729 | 94.8686 |


| Gamma mode | Prediction | Scale | N | ≤10 | ≤25 | ≤50 |
| --- | --- | --- | --- | --- | --- | --- |
| gamma_enabled | cal | 0.5b | 56 | 35 | 46 | 49 |
| gamma_enabled | cal | 7b | 16 | 0 | 0 | 12 |
| gamma_enabled | cal | overall | 72 | 35 | 46 | 61 |
| gamma_enabled | raw | 0.5b | 56 | 0 | 0 | 23 |
| gamma_enabled | raw | 7b | 16 | 0 | 0 | 0 |
| gamma_enabled | raw | overall | 72 | 0 | 0 | 23 |
| gamma_zero | cal | 0.5b | 56 | 35 | 48 | 51 |
| gamma_zero | cal | 7b | 16 | 0 | 0 | 12 |
| gamma_zero | cal | overall | 72 | 35 | 48 | 63 |
| gamma_zero | raw | 0.5b | 56 | 0 | 0 | 22 |
| gamma_zero | raw | 7b | 16 | 0 | 0 | 0 |
| gamma_zero | raw | overall | 72 | 0 | 0 | 22 |


| Gamma mode | Ablation | Hits | Clip b,c | Clip sign p | Sign Holm | Clip permutation p | Permutation Holm | Cell b,c | Cell p | Cell Holm | Equal-clip CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gamma_enabled | end_collapse | 59/72 | 5,0 | 0.0625 | 0.25 | 0.0625 | 0.25 | 6,0 | 0.03125 | 0.125 | [0.020833333333333332, 0.2041666666666667] |
| gamma_enabled | factual_relocation | 61/72 | 3,0 | 0.25 | 0.5 | 0.25 | 0.5 | 4,0 | 0.125 | 0.25 | [0.0, 0.17500000000000002] |
| gamma_enabled | saturated_proxy | 57/72 | 9,3 | 0.145996 | 0.437988 | 0.0737305 | 0.25 | 11,3 | 0.057373 | 0.172119 | [0.008333333333333337, 0.2791666666666667] |
| gamma_enabled | uniform_cutoff | 65/72 | 3,3 | 1 | 1 | 1 | 1 | 3,3 | 1 | 1 | [-0.08333333333333333, 0.08749999999999998] |
| gamma_zero | end_collapse | 63/72 | 3,0 | 0.25 | 0.75 | 0.25 | 0.75 | 4,0 | 0.125 | 0.375 | [0.0, 0.17500000000000002] |
| gamma_zero | factual_relocation | 63/72 | 3,0 | 0.25 | 0.75 | 0.25 | 0.75 | 4,0 | 0.125 | 0.375 | [0.0, 0.17500000000000002] |
| gamma_zero | saturated_proxy | 57/72 | 8,0 | 0.0078125 | 0.03125 | 0.0078125 | 0.03125 | 10,0 | 0.00195312 | 0.0078125 | [0.07083333333333333, 0.28750000000000003] |
| gamma_zero | uniform_cutoff | 64/72 | 3,0 | 0.25 | 0.75 | 0.25 | 0.75 | 3,0 | 0.25 | 0.375 | [0.0, 0.1125] |

Four ablations within each Gamma mode and experimental unit. Clip-level sign tests use the sign of within-clip mean paired hit differences; exact permutations flip those clip effects with their magnitudes preserved. Separate Holm families of four comparisons are used for each test. Secondary tests use exact cell-level McNemar. The lock records both clip-weighted and cell-weighted bootstrap intervals.

Exact clip multiplicities {'1': 2, '3': 5, '9': 2, '22': 2, '41': 2, '83': 5, '112': 5, '113': 2, '130': 2, '132': 2, '158': 5, '161': 2, '181': 2, '194': 2, '207': 2, '213': 5, '226': 2, '282': 5, '333': 5, '342': 5, '376': 2, '404': 2, '429': 2, '500': 2}; subarms {'0.5b_f16_kv16k_all': 24, '0.5b_f16_kv16k_native': 8, '0.5b_f8_kv4k_all': 24, '7b_f16_kv8k_all': 8, '7b_f16_kv9.5k_all': 8}. Matched scale clips [3, 83, 112, 158, 213, 282, 333, 342].

| Gamma mode | Matched scale | Hits | Equal clip | MedAE | MaxAE | All C2 underprediction |
| --- | --- | --- | --- | --- | --- | --- |
| gamma_enabled | 0.5b | 23/24 | 0.958333 | 6.37103 | 31.2231 | 39/56 |
| gamma_enabled | 7b | 16/16 | 1 | 32.5212 | 51.7735 | 16/16 |
| gamma_zero | 0.5b | 24/24 | 1 | 6.37103 | 31.2231 | 39/56 |
| gamma_zero | 7b | 16/16 | 1 | 32.5212 | 51.7735 | 16/16 |


[VERIFIED] Final C2 early stops 291/360; earlier 283/350 excludes recovered attribution cells ['113-0.5b-f8-kv4000-all', '132-0.5b-f16-kv16000-all']. Every cell contains five QA events and its token-count ledger is retained. Per-subarm totals and early stops {'0.5b_f16_kv16k_all': {'early': 98, 'n': 120}, '0.5b_f16_kv16k_native': {'early': 32, 'n': 40}, '0.5b_f8_kv4k_all': {'early': 101, 'n': 120}, '7b_f16_kv8k_all': {'early': 30, 'n': 40}, '7b_f16_kv9.5k_all': {'early': 30, 'n': 40}}.

[VERIFIED] G1 order20 vs. order140 raw winning-stage contrast 42.65619659 + offsets QD−CP -6.64435577 = 36.01184082 MiB. Observed 26.39941406, excess 9.61242676. QD and CP residuals -2.34924316/-11.96166992; QD prompt-logit carry difference 69.58007812 MiB and remaining QD difference 3.24462891 MiB.

[VERIFIED] Frozen anchor residual offsets {'chunk_prefill': 43.09502410888672, 'compression': 35.24217987060547, 'naive': 968.8705444335938, 'projector_pool': 38.59844207763672, 'qa_decode': 36.45066833496094, 'qa_prefill': 35.534278869628906, 'vision_tower': 64.28496551513672}. L, d and kappa are constant within scale and perfectly confounded across two scales. Correlation cannot identify a missing scale term. Offsets are measured-minus-modeled stage medians, not measured individual tensor compositions. Stage receipts identify peaks, not all live allocations. Winning-peak residual correlations {'7b': {'L': None, 'd': None, 'k': -0.8983038618066064, 'kappa': None}, 'all': {'L': -0.841600159329374, 'd': -0.8416001593293747, 'k': -0.26324515010791694, 'kappa': -0.8416001593293745}}.

## 5. Modern G4 and P1 diagnostics

| Variant | Mode | Stage hits | All-correct configs | MedAE | MaxAE |
| --- | --- | --- | --- | --- | --- |
| full_4571 | cal | 120/128 | 15/16 | 84.7857 | 696.412 |
| full_4571 | raw | 120/128 | 15/16 | 95.3462 | 696.412 |
| full_trace_intercept | cal | 120/128 | 15/16 | 89.6732 | 696.412 |
| full_trace_intercept | raw | 120/128 | 15/16 | 100.234 | 696.412 |
| p1 | cal | 128/128 | 16/16 | 16.6598 | 60.5622 |
| p1 | raw | 128/128 | 16/16 | 23.8562 | 81.6833 |
| p1_trace_intercept | cal | 128/128 | 16/16 | 16.6598 | 60.5622 |
| p1_trace_intercept | raw | 128/128 | 16/16 | 23.8562 | 81.6833 |

18.90 MiB appears as the a priori vision hypothesis in the frozen Part 3 protocol and predictor (Commit 18); an empirical derivation of this literal is not recorded in the locked materials. The 9.125 MiB value comes directly from the 12 archived Clip-453 G4 development traces, independently of the five earlier Clip-453 offset-calibration anchors. Neither source nor frozen scored predictions are modified.

All-arm returned hidden states are absent. Allocator peak still contains five a-sized blocks, two 4a-sized blocks, and 1 + 8.125 MiB scratch while residual/FFN temporaries coexist inside the block. Return-value retention is distinct from transient live memory; sizes identify candidate block roles, not traced tensor names.

The component changes only the InternVL3 vision-tower estimate. It changes 64 stage vectors, only eight maxima, and zero winning stages. The changed maxima do not move the central or extreme absolute-error order statistics of the pooled sample.

Full calibrated central order statistics: [{'absolute_error_mib': 60.56219482421875, 'family': 'InternVL3', 'id': 'test-5-8b-784-native'}, {'absolute_error_mib': 109.00918006896973, 'family': 'InternVL3', 'id': 'test-349-1b-16000-all'}]. InternVL3 median 84.78568745 MiB and pooled median 84.78568745 MiB.

| Cohort | Variant | Mode | Top-two gap bias | Gap MAE | Matched gap MAE | VT–CP correlation |
| --- | --- | --- | --- | --- | --- | --- |
| g4 | cache_only | cal | 405.333 | 681.764 | 653.913 | 0.859243 |
| g4 | cache_only | raw | 408.87 | 686.173 | 655.71 | 0.904752 |
| g4 | full_4571 | cal | -152.217 | 158.094 | 142.358 | 0.337875 |
| g4 | full_4571 | raw | -148.154 | 161.268 | 143.445 | 0.115813 |
| g4 | full_minus_vision | cal | -130.704 | 172.11 | 144.91 | 0.26273 |
| g4 | full_minus_vision | raw | -126.641 | 175.284 | 145.997 | 0.257413 |
| g4 | p1 | cal | -5.92875 | 36.9832 | 31.9148 | 0.164735 |
| g4 | p1 | raw | -1.86585 | 44.5803 | 40.0032 | 0.428218 |
| c2 | gamma_enabled | cal | -1.61255 | 10.0286 | 9.72897 | 0.842443 |
| c2 | gamma_enabled | raw | 3.24297 | 13.3981 | 18.4082 | 0.842443 |
| c2 | gamma_suppressed_j1 | cal | -1.315 | 10.1422 | 10.1116 | 0.845166 |
| c2 | gamma_suppressed_j1 | raw | 3.86069 | 13.6324 | 18.3885 | 0.845166 |

[VERIFIED] G4 reference 2542.74804688 MiB equals P1 traced 2542.74804688; lean 2544.36621094. P1 calibrated prediction 2543.97265625; signed error 1.22460938.

Only mu0 and/or the InternVL3 attention hidden-block coefficient are altered, keeping mu1=16q ceil((k+1)/8), mu_bool=mu1/2 and frozen offsets/intercept. All forward events replayed before maximizing.

| Cohort | P1 variant | Mode | Hits | MedAE | MaxAE |
| --- | --- | --- | --- | --- | --- |
| g4 | p1 | cal | 128/128 | 16.6598 | 60.5622 |
| g4 | p1 | raw | 128/128 | 23.8562 | 81.6833 |
| g4 | p1_iv3_10qd | cal | 128/128 | 19.8866 | 60.5622 |
| g4 | p1_iv3_10qd | raw | 128/128 | 24.754 | 81.6833 |
| g4 | p1_mask_k | cal | 128/128 | 16.6568 | 60.5622 |
| g4 | p1_mask_k | raw | 128/128 | 23.8592 | 81.6833 |
| g4 | p1_mask_k_iv3_10qd | cal | 128/128 | 19.8827 | 60.5622 |
| g4 | p1_mask_k_iv3_10qd | raw | 128/128 | 24.7531 | 81.6833 |
| c1_c4 | p1 | cal | 26/26 | 17.3851 | 60.5485 |
| c1_c4 | p1 | raw | 26/26 | 20.521 | 81.6716 |
| c1_c4 | p1_iv3_10qd | cal | 26/26 | 18.8476 | 60.5485 |
| c1_c4 | p1_iv3_10qd | raw | 26/26 | 21.0368 | 81.6716 |
| c1_c4 | p1_mask_k | cal | 26/26 | 17.3851 | 60.5485 |
| c1_c4 | p1_mask_k | raw | 26/26 | 20.521 | 81.6716 |
| c1_c4 | p1_mask_k_iv3_10qd | cal | 26/26 | 18.8437 | 60.5485 |
| c1_c4 | p1_mask_k_iv3_10qd | raw | 26/26 | 21.0329 | 81.6716 |


| 16K scale | Single mask CP residual | P1 CP residual | Mask delta 2q (MiB) | 2q k residual | 10qd residual | Both |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5b | -13.6886 | 15.9213 | 0.00598145 | 15.9153 | 15.9213 | 15.9153 |
| 1b | -18.5664 | -0.393555 | 0.0078125 | -0.401367 | 6.60645 | 6.59863 |
| 7b | -7.16928 | 14.8373 | 0.00598145 | 14.8313 | 14.8373 | 14.8313 |
| 8b | 25.3524 | -9.15155 | 0.0078125 | -9.15936 | 18.8484 | 18.8406 |


| Scalar baseline | Raw MedAE | LOCO MedAE | LOCO MaxAE |
| --- | --- | --- | --- |
| W+kB | 985.743 | 305.562 | 1213.03 |
| W+kB+vis | 567.193 | 287.567 | 1631.33 |

[VERIFIED] 128 modern cell records and 26 C1/C4 Table XIV rows retained. Historical Table XIV lifecycle-diff values recomputed via original generator and sign inverted, with separate exact recomputation from frozen byte model and full-precision attribution receipts. Peak reference is lean and stage residual reference attribution.

## 6. Threshold screening, allocator and byte proofs
[VERIFIED] 48 pre-existing screening rows and 32 Table XIX rows satisfy exact confusion accounting.

| Allocator | Unit | N | Precision | Recall | Abstain |
| --- | --- | --- | --- | --- | --- |
| default | distinct_configs | 11 | 0.909091 | 1 | 0 |
| default | pairs | 17 | 0.941176 | 1 | 0 |
| expandable_segments:True | distinct_configs | 11 | 0.454545 | 1 | 0 |
| expandable_segments:True | pairs | 17 | 0.470588 | 1 | 0 |


Expandable runs: 9 successful across 6 configs; budget counts {'784': 2, '2000': 2, '32000': 1, '45000': 1, '48000': 1, '50000': 2}; reserved/allocated range [1.0062667998441976, 1.0114587825075498].

CUDA context init 257.125 MiB. The framebuffer-to-visible gap and CUDA process-init allocation are separate overheads. Path B gap uses the common recorded SKU framebuffer reference.

| Driver | Framebuffer MiB | Torch visible MiB | Gap MiB | Framebuffer source |
| --- | --- | --- | --- | --- |
| 595.71.05 | 32760 | 32230.8 | 529.188 | C3 worker nvidia-smi -q |
| 620.73.04 | 32760 | 32280.3 | 479.688 | Reference framebuffer from recorded 32 GiB cloud SKU (C3); Path B does not archive its own nvidia-smi -q framebuffer field. |


| InternVL model | Analytical bytes | Reported bytes | Difference bytes | 2 d_h bytes |
| --- | --- | --- | --- | --- |
| 1b | 1876386048 | 1876386176 | 128 | 128 |
| 8b | 15888747520 | 15888747776 | 256 | 256 |

P2 growth alignment: 2*ceil(369*64*2/512)*512; independently matches each J=24 growth event = 95,232 B; 96 native events verified, 24-layer sum 2,285,568 B.

## 7. P4 and Clip-453 timing

| P4 metric | Pairs | Clips | Median | Pair Wilcoxon p | Clip sign p | Cluster CI |
| --- | --- | --- | --- | --- | --- | --- |
| answer_ms_delta | 18 | 3 | -222.264 | 0.0268478 | 0.25 | [-255.7209124788642, -194.22927871346474] |
| fps_delta | 18 | 3 | 0.354786 | 0.00769043 | 0.25 | [0.3026347557188851, 0.451911929914834] |
| qa_ttft_delta | 18 | 3 | 0.0217268 | 0.579842 | 1 | [-0.10756030678749084, 0.21659210324287415] |
| stream_ttft_arm_med_delta | 18 | 3 | -167.11 | 0.0120316 | 0.25 | [-269.24719102680683, -167.109745554626] |
| stream_ttft_qpaired_delta | 18 | 3 | -169.994 | 0.000190735 | 0.25 | [-251.02158170193434, -146.5469915419817] |


| Clip-453 scale | Pairs | Stream TTFT median (ms) | Wilcoxon p |
| --- | --- | --- | --- |
| 0.5b | 12 | -68.6426 | 0.00244141 |
| 7b | 12 | -211.909 | 0.000976562 |

[VERIFIED] All 18 P4 pairs and 24 Clip-453 pairs retained, with parity, orders and timing deltas. Bonferroni thresholds: {'12_tests': 0.004166666666666667, '3_tests': 0.016666666666666666, 'alpha': 0.05}. Only three clips; exact two-sided sign test across clip medians; repeated pairs do not increase independent clip n.

## 8. StreamingBench tokenizer

[VERIFIED] {'archived_lengths': 175, 'local_tokenizer_available': False, 'n_expected': 2495, 'reason': 'No tokenizer.json in the pinned OneVision Hugging Face model cache. Full token lengths deferred to Commit 32.'}

## Reproducibility and remaining evidence

[VERIFIED] The builder recomputes all deterministic results and compares the complete JSON and this report in --check mode. Local wall-clock observations are stored with per-call samples and verified summaries.

[HYPOTHESIS] Individual FakeTensor anchor predictions and a uniquely identifiable physical explanation of historical scale-dependent residuals are missing. G4 intercept and mask alternatives are retrospective sensitivities, and independent prospective validation and allocator-safe fit remain open. The full tokenizer ledger is conditional on the pinned tokenizer cache. Next gate: review these numbers before Commit 30 supplementary and Commit 31 main manuscript integration.
