# Four-audit CPU closure — 2026-12-22

[VERIFIED] All analyses reuse frozen archives, equations and calibration. The alternatives are retrospective CPU sensitivity analyses; no GPU run, fitted correction to the frozen estimator, or paper edit was performed. Full per-cell predictions, schedules, fit coefficients, extrema, receipts and source digests are in [audit_closure_lock.json](../../paper/paper_tcsvt/audit_closure_lock.json).

## 1. Rotary-growth transient sensitivity

Each calibrated result uses the original Clip-453 offsets. Suppression removes only the Gamma branch for shared J=1, preserving rotary-capacity growth and all other terms.

| Schedule | Gamma hits | Equal-clip | MedAE | MaxAE | Suppressed hits | Equal-clip | MedAE | MaxAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aware | 65/72 | 86.67% | 7.27 | 51.77 | 67/72 | 89.58% | 6.92 | 51.77 |
| blind_end | 59/72 | 76.67% | 9.02 | 51.85 | 63/72 | 82.50% | 7.10 | 51.85 |
| uniform | 65/72 | 86.67% | 6.79 | 982.23 | 64/72 | 84.58% | 6.65 | 982.23 |
| factual_relocation | 61/72 | 79.58% | 8.06 | 51.77 | 63/72 | 82.50% | 6.91 | 51.77 |
| saturated | 57/72 | 72.50% | 11.21 | 329.18 | 57/72 | 72.50% | 11.21 | 329.18 |

| Low margin [0,10) cohort | Enabled | Suppressed | Enabled / suppressed MedAE |
| --- | --- | --- | --- |
| fixed_original_membership | 23/30 | 25/30 | 4.55 / 3.15 |
| recomputed_membership | 23/30 | 24/29 | 4.55 / 3.15 |

### Paired 24-clip inference

10,000 seeded cluster-bootstrap resamples; stratified by duration, with unstratified sensitivity retained in the lock.

| Gamma | Nonzero clips | Sign / permutation p | Equal-clip diff (95% CI) | Cell-level diff (95% CI) | McNemar p |
| --- | --- | --- | --- | --- | --- |
| gamma_enabled | 5 | 0.06250 / 0.06250 | +10.00 pp [+2.08, +19.58] pp | +8.33 pp [+2.56, +15.94] pp | 0.03125 |
| gamma_suppressed_j1 | 3 | 0.25000 / 0.25000 | +7.08 pp [+0.00, +15.42] pp | +5.56 pp [+0.00, +12.28] pp | 0.12500 |

### Requested clip diagnostics

| Cell | Measured stage | CP bump aware / collapse (MiB) | Aware CP−VT enabled / suppressed | Aware enabled → suppressed | Collapse enabled → suppressed |
| --- | --- | --- | --- | --- | --- |
| 113-0.5b-f16-kv16000-all | chunk_prefill | 0.00000 / 4.06250 | +194.91040 / +194.91040 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 113-0.5b-f8-kv4000-all | vision_tower | 0.00000 / 15.60400 | -8.78906 / -8.78906 | vision_tower (hit) → vision_tower (hit) | chunk_prefill (miss) → vision_tower (hit) |
| 194-0.5b-f16-kv16000-all | chunk_prefill | 3.63745 / 4.06250 | +198.54785 / +194.91040 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 194-0.5b-f8-kv4000-all | vision_tower | 15.87354 / 15.60400 | +7.08447 / -8.78906 | chunk_prefill (miss) → vision_tower (hit) | chunk_prefill (miss) → vision_tower (hit) |
| 226-0.5b-f16-kv16000-all | chunk_prefill | 3.32495 / 3.32495 | +198.23535 / +194.91040 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 226-0.5b-f8-kv4000-all | vision_tower | 15.60400 / 15.60400 | +6.81494 / -8.78906 | chunk_prefill (miss) → vision_tower (hit) | chunk_prefill (miss) → vision_tower (hit) |
| 282-0.5b-f16-kv16000-all | chunk_prefill | 3.72754 / 4.06250 | +198.63794 / +194.91040 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 282-0.5b-f16-kv16000-native | chunk_prefill | 0.00000 / 0.00000 | +2052.62549 / +2052.62549 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 282-0.5b-f8-kv4000-all | vision_tower | 15.79541 / 15.60400 | +7.00635 / -8.78906 | chunk_prefill (miss) → vision_tower (hit) | chunk_prefill (miss) → vision_tower (hit) |
| 282-7b-f16-kv8000-all | chunk_prefill | 0.00000 / 0.00000 | +816.71338 / +816.71338 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 282-7b-f16-kv9500-all | qa_decode | 0.00000 / 0.00000 | +908.45557 / +908.45557 | qa_decode (hit) → qa_decode (hit) | qa_decode (hit) → qa_decode (hit) |
| 333-0.5b-f16-kv16000-all | chunk_prefill | 0.00000 / 3.32495 | +194.91040 / +194.91040 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 333-0.5b-f16-kv16000-native | chunk_prefill | 0.00000 / 0.00000 | +2052.62549 / +2052.62549 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 333-0.5b-f8-kv4000-all | vision_tower | 0.00000 / 15.60400 | -8.78906 / -8.78906 | vision_tower (hit) → vision_tower (hit) | chunk_prefill (miss) → vision_tower (hit) |
| 333-7b-f16-kv8000-all | chunk_prefill | 0.00000 / 0.00000 | +816.71338 / +816.71338 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 333-7b-f16-kv9500-all | qa_decode | 0.00000 / 0.00000 | +907.74072 / +907.74072 | qa_decode (hit) → qa_decode (hit) | qa_decode (hit) → qa_decode (hit) |
| 429-0.5b-f16-kv16000-all | chunk_prefill | 3.32495 / 3.32495 | +198.23535 / +194.91040 | chunk_prefill (hit) → chunk_prefill (hit) | chunk_prefill (hit) → chunk_prefill (hit) |
| 429-0.5b-f8-kv4000-all | chunk_prefill | 15.60400 / 15.60400 | +6.81494 / -8.78906 | chunk_prefill (hit) → vision_tower (miss) | chunk_prefill (hit) → vision_tower (miss) |

### Exact rotary arithmetic

- [VERIFIED] Clip 113/333 collapse: P=32,768, P'=32,941, q=1,568, k=5,581, d_h=64. Scratch = 64(16×32,941+4×32,768) = 42,120,192 B. MLP−attention = 25,758,208 B. Gamma−R(new) = 16,361,984 B = 15.604003906 MiB; persistent increment 4×64×173 = 44,288 B. Total jump = 15.646240234 MiB. The manuscript's 15.64 value is a truncated display; direct two-decimal rounding is 15.65.
- [VERIFIED] G1 timing: P'=33,137, P=32,768. Scratch = 42,320,896 B; MLP−attention = 25,758,208 B. Gamma−R(new) = 16,562,688 B, persistent increment 4×64×369 = 94,464 B. Total predicted difference = 15.885498047 MiB. With Gamma suppressed, 0.090087891 MiB.
- [VERIFIED] Measured difference 0.04248046875 MiB = 44,544 B, arithmetically equivalent to 4×64×174 rows. Observed CP rotary capacity difference is 369 rows, whose table-size delta is 0.090087891 MiB. The measured difference cannot be identified uniquely as the persistent table delta from these receipts.

## 2. G4 factorial and residual decomposition

[VERIFIED] 1,536 original prediction variants reproduced from the archived protocol and matched receipt scores. Factorial switches reuse the same locked stage equation; no additional calibration. Each table cell is hits/n; MedAE/MaxAE in MiB.

### Raw ablations

| Variant | all | arm:all | arm:native | model:0.5b | model:1b | model:7b | model:8b |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cache_only | 128/128; 200.46/2766.26 | 96/96; 152.31/540.29 | 32/32; 2377.76/2766.26 | 32/32; 213.84/1999.91 | 32/32; 270.21/2545.05 | 32/32; 188.62/2215.07 | 32/32; 275.18/2766.26 |
| cache_rotary | 128/128; 225.76/2349.37 | 96/96; 168.51/696.41 | 32/32; 2053.91/2349.37 | 32/32; 223.55/1798.48 | 32/32; 279.22/2349.37 | 32/32; 256.17/1744.79 | 32/32; 356.96/2309.34 |
| cast_cache | 128/128; 169.65/540.29 | 96/96; 152.31/540.29 | 32/32; 283.60/396.35 | 32/32; 170.95/366.11 | 32/32; 169.65/411.19 | 32/32; 188.62/395.80 | 32/32; 251.77/540.29 |
| cast_cache_rotary | 128/128; 123.20/696.41 | 96/96; 168.51/696.41 | 32/32; 40.55/75.10 | 32/32; 126.51/378.32 | 32/32; 144.54/423.41 | 32/32; 119.53/548.54 | 32/32; 95.97/696.41 |
| cast_cache_vision | 120/128; 165.45/540.29 | 88/96; 129.82/540.29 | 32/32; 283.60/396.35 | 32/32; 170.95/366.11 | 24/32; 136.62/411.19 | 32/32; 188.62/395.80 | 32/32; 251.77/540.29 |
| cast_only | 79/128; 190.89/4797.05 | 47/96; 139.75/4797.05 | 32/32; 310.09/440.00 | 16/32; 132.07/504.28 | 31/32; 139.75/198.91 | 16/32; 810.38/4797.05 | 16/32; 715.79/4440.81 |
| cast_rotary | 79/128; 56.60/4653.36 | 47/96; 137.75/4653.36 | 32/32; 14.05/31.51 | 16/32; 52.98/432.43 | 31/32; 64.30/186.21 | 16/32; 598.75/4653.36 | 16/32; 496.25/4415.43 |
| full_4571 | 120/128; 95.35/696.41 | 88/96; 147.94/696.41 | 32/32; 40.55/75.10 | 32/32; 126.51/378.32 | 24/32; 64.77/423.41 | 32/32; 119.53/548.54 | 32/32; 95.97/696.41 |
| full_minus_cache | 79/128; 27.89/4653.36 | 47/96; 121.09/4653.36 | 32/32; 14.05/31.51 | 16/32; 52.98/432.43 | 31/32; 11.54/186.21 | 16/32; 598.75/4653.36 | 16/32; 496.25/4415.43 |
| full_minus_cast | 120/128; 223.55/2349.37 | 88/96; 147.94/696.41 | 32/32; 2053.91/2349.37 | 32/32; 223.55/1798.48 | 24/32; 246.69/2349.37 | 32/32; 256.17/1744.79 | 32/32; 356.96/2309.34 |
| full_minus_rotary | 120/128; 165.45/540.29 | 88/96; 129.82/540.29 | 32/32; 283.60/396.35 | 32/32; 170.95/366.11 | 24/32; 136.62/411.19 | 32/32; 188.62/395.80 | 32/32; 251.77/540.29 |
| full_minus_vision | 128/128; 123.20/696.41 | 96/96; 168.51/696.41 | 32/32; 40.55/75.10 | 32/32; 126.51/378.32 | 32/32; 144.54/423.41 | 32/32; 119.53/548.54 | 32/32; 95.97/696.41 |
| legacy_445 | 79/128; 775.56/4805.75 | 47/96; 139.75/4805.75 | 32/32; 2404.23/2809.90 | 16/32; 191.37/2009.25 | 31/32; 139.75/2554.40 | 16/32; 1744.54/4805.75 | 16/32; 1918.93/4449.49 |
| rotary_only | 79/128; 731.64/4662.06 | 47/96; 137.75/4662.06 | 32/32; 2080.40/2358.72 | 16/32; 186.25/1807.82 | 31/32; 137.75/2358.72 | 16/32; 1501.39/4662.06 | 16/32; 1687.83/4424.11 |
| vision_only | 79/128; 775.56/4805.75 | 47/96; 125.73/4805.75 | 32/32; 2404.23/2809.90 | 16/32; 191.37/2009.25 | 31/32; 96.55/2554.40 | 16/32; 1744.54/4805.75 | 16/32; 1918.93/4449.49 |

### Cal ablations

| Variant | all | arm:all | arm:native | model:0.5b | model:1b | model:7b | model:8b |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cache_only | 128/128; 178.91/2766.26 | 96/96; 117.32/540.29 | 32/32; 2399.31/2766.26 | 32/32; 170.74/2043.01 | 32/32; 270.21/2545.05 | 32/32; 145.52/2258.16 | 32/32; 275.18/2766.26 |
| cache_rotary | 128/128; 204.21/2349.37 | 96/96; 129.82/696.41 | 32/32; 2075.46/2349.37 | 32/32; 180.45/1841.57 | 32/32; 279.22/2349.37 | 32/32; 213.07/1787.89 | 32/32; 356.96/2309.34 |
| cast_cache | 128/128; 169.65/540.29 | 96/96; 117.32/540.29 | 32/32; 305.14/438.27 | 32/32; 170.74/323.01 | 32/32; 169.65/411.19 | 32/32; 145.52/438.27 | 32/32; 251.77/540.29 |
| cast_cache_rotary | 128/128; 117.94/696.41 | 96/96; 129.82/696.41 | 32/32; 27.61/60.56 | 32/32; 75.73/335.22 | 32/32; 144.54/423.41 | 32/32; 76.44/505.44 | 32/32; 95.97/696.41 |
| cast_cache_vision | 120/128; 144.22/540.29 | 88/96; 109.57/540.29 | 32/32; 305.14/438.27 | 32/32; 170.74/323.01 | 24/32; 136.62/411.19 | 32/32; 145.52/438.27 | 32/32; 251.77/540.29 |
| cast_only | 87/128; 216.45/4833.50 | 55/96; 139.75/4833.50 | 32/32; 331.63/481.86 | 24/32; 152.60/540.73 | 31/32; 139.75/198.91 | 16/32; 850.15/4833.50 | 16/32; 715.79/4440.81 |
| cast_rotary | 79/128; 46.64/4689.81 | 47/96; 137.75/4689.81 | 32/32; 14.25/32.55 | 16/32; 46.64/468.88 | 31/32; 64.30/186.21 | 16/32; 612.08/4689.81 | 16/32; 496.25/4415.43 |
| full_4571 | 120/128; 84.79/696.41 | 88/96; 125.41/696.41 | 32/32; 27.61/60.56 | 32/32; 75.73/335.22 | 24/32; 64.77/423.41 | 32/32; 76.44/505.44 | 32/32; 95.97/696.41 |
| full_minus_cache | 79/128; 27.13/4689.81 | 47/96; 110.61/4689.81 | 32/32; 14.25/32.55 | 16/32; 46.64/468.88 | 31/32; 11.54/186.21 | 16/32; 612.08/4689.81 | 16/32; 496.25/4415.43 |
| full_minus_cast | 120/128; 182.29/2349.37 | 88/96; 125.41/696.41 | 32/32; 2075.46/2349.37 | 32/32; 180.45/1841.57 | 24/32; 246.69/2349.37 | 32/32; 213.07/1787.89 | 32/32; 356.96/2309.34 |
| full_minus_rotary | 120/128; 144.22/540.29 | 88/96; 109.57/540.29 | 32/32; 305.14/438.27 | 32/32; 170.74/323.01 | 24/32; 136.62/411.19 | 32/32; 145.52/438.27 | 32/32; 251.77/540.29 |
| full_minus_vision | 128/128; 117.94/696.41 | 96/96; 129.82/696.41 | 32/32; 27.61/60.56 | 32/32; 75.73/335.22 | 32/32; 144.54/423.41 | 32/32; 76.44/505.44 | 32/32; 95.97/696.41 |
| legacy_445 | 79/128; 793.79/4842.20 | 47/96; 143.95/4842.20 | 32/32; 2425.78/2809.90 | 16/32; 227.82/2052.35 | 31/32; 139.75/2554.40 | 16/32; 1784.31/4842.20 | 16/32; 1918.93/4449.49 |
| rotary_only | 79/128; 749.86/4698.51 | 47/96; 137.75/4698.51 | 32/32; 2101.95/2358.72 | 16/32; 217.33/1850.91 | 31/32; 137.75/2358.72 | 16/32; 1541.17/4698.51 | 16/32; 1687.83/4424.11 |
| vision_only | 79/128; 793.79/4842.20 | 47/96; 143.95/4842.20 | 32/32; 2425.78/2809.90 | 16/32; 227.82/2052.35 | 31/32; 96.55/2554.40 | 16/32; 1784.31/4842.20 | 16/32; 1918.93/4449.49 |

### Modern scalar peak-only baselines

W and kappa from frozen models; modern visual logits = 2*V*n where n=F*tokens_per_frame for native and 1 for all. W+kappa*B and W+kappa*B+vis are requested; p0-inclusive sensitivity follows the historical scalar definition. Peak-only, stage N/A. No inherited legacy scalar intercept because the requested formulas are raw.

| Scope | W+κB MedAE/MaxAE | W+κB+vis MedAE/MaxAE |
| --- | --- | --- |
| all | 985.74/2198.77 | 567.19/2198.48 |
| arm:all | 855.03/2198.77 | 854.74/2198.48 |
| arm:native | 1237.04/1518.83 | 189.59/333.87 |
| model:0.5b | 533.60/1079.85 | 398.79/1079.56 |
| model:1b | 871.63/1352.59 | 509.61/1352.31 |
| model:7b | 874.72/1855.35 | 680.85/1855.06 |
| model:8b | 1292.21/2198.77 | 959.76/2198.48 |

### Full-model eight misses

Residual = predicted minus measured. Gap error = CP residual minus VT residual.

| Cell | Meas VT | Pred VT | VT residual | Meas CP | Pred CP | CP residual | Gap error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test-349-1b-16000-all | 2467.16260 | 2433.73887 | -33.42373 | 2542.74805 | 2368.67480 | -174.07324 | -140.64951 |
| test-5-1b-16000-all | 2468.60693 | 2433.73887 | -34.86807 | 2543.92236 | 2368.67480 | -175.24756 | -140.37949 |
| test-330-1b-16000-all | 2468.60693 | 2433.73887 | -34.86807 | 2543.92236 | 2368.67480 | -175.24756 | -140.37949 |
| test-490-1b-16000-all | 2463.43359 | 2433.73887 | -29.69473 | 2544.36621 | 2368.67480 | -175.69141 | -145.99668 |
| test-328-1b-16000-all | 2463.43359 | 2433.73887 | -29.69473 | 2544.36621 | 2368.67480 | -175.69141 | -145.99668 |
| test-12-1b-16000-all | 2465.05957 | 2433.73887 | -31.32070 | 2544.36621 | 2368.67480 | -175.69141 | -144.37070 |
| test-109-1b-16000-all | 2468.60693 | 2433.73887 | -34.86807 | 2544.44385 | 2368.67480 | -175.76904 | -140.90098 |
| test-493-1b-16000-all | 2468.60693 | 2433.73887 | -34.86807 | 2544.44385 | 2368.67480 | -175.76904 | -140.90098 |

### 16K mask hypothesis

[HYPOTHESIS] Aligned masks explain much of the residual magnitude. This is a numerical hypothesis; no modern runtime tracing or causal verification of the missing term was performed.

| Model | q | k | 2q(k+1) MiB | 16q ceil((k+1)/8) MiB | Measured CP residual | Residual + aligned mask |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5b | 3136 | 19149 | 114.54468 | 114.55664 | -128.24524 | -13.68860 |
| 1b | 4096 | 20110 | 157.11719 | 157.12500 | -175.69141 | -18.56641 |
| 7b | 3136 | 19149 | 114.54468 | 114.55664 | -121.72592 | -7.16928 |
| 8b | 4096 | 20110 | 157.11719 | 157.12500 | -131.77264 | 25.35236 |

### Maximum-error identity

[VERIFIED] The requested 21/23 premise does not reproduce. There are 21 strata and 6 original variants, giving 126 comparisons; 62 are exactly equal (62 at two decimals). All 62 exact identities have a zero-offset InternVL3 calibrated maximum. The lock supplies the exact maximum cells, ties, winners and applied offsets for every variant/stratum.

| Variant | Equal extrema / strata |
| --- | --- |
| cache_only | 12/21 |
| cast_only | 9/21 |
| full_4571 | 11/21 |
| legacy_445 | 10/21 |
| rotary_only | 10/21 |
| vision_only | 10/21 |

| Full stratum | Raw max cell(s) | Cal max cell(s) | Cal max applied δ_s (MiB) |
| --- | --- | --- | --- |
| all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | 0.000000, 0.000000, 0.000000, 0.000000 |
| arm:all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | 0.000000, 0.000000, 0.000000, 0.000000 |
| arm:native | test-349-7b-784-native, test-5-7b-784-native, test-330-7b-784-native, test-490-7b-784-native, test-328-7b-784-native, test-12-7b-784-native, test-109-7b-784-native, test-493-7b-784-native | test-349-8b-784-native, test-5-8b-784-native, test-330-8b-784-native, test-490-8b-784-native, test-328-8b-784-native, test-12-8b-784-native, test-109-8b-784-native, test-493-8b-784-native | 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000 |
| family:InternVL3 | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | 0.000000, 0.000000, 0.000000, 0.000000 |
| family:InternVL3/all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | 0.000000, 0.000000, 0.000000, 0.000000 |
| family:InternVL3/native | test-349-8b-784-native, test-5-8b-784-native, test-330-8b-784-native, test-490-8b-784-native, test-328-8b-784-native, test-12-8b-784-native, test-109-8b-784-native, test-493-8b-784-native | test-349-8b-784-native, test-5-8b-784-native, test-330-8b-784-native, test-490-8b-784-native, test-328-8b-784-native, test-12-8b-784-native, test-109-8b-784-native, test-493-8b-784-native | 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000 |
| family:OneVision | test-109-7b-50000-all, test-493-7b-50000-all | test-109-7b-50000-all, test-493-7b-50000-all | 43.095024, 43.095024 |
| family:OneVision/all | test-109-7b-50000-all, test-493-7b-50000-all | test-109-7b-50000-all, test-493-7b-50000-all | 43.095024, 43.095024 |
| family:OneVision/native | test-349-7b-784-native, test-5-7b-784-native, test-330-7b-784-native, test-490-7b-784-native, test-328-7b-784-native, test-12-7b-784-native, test-109-7b-784-native, test-493-7b-784-native | test-349-7b-784-native, test-5-7b-784-native, test-330-7b-784-native, test-490-7b-784-native, test-328-7b-784-native, test-12-7b-784-native, test-109-7b-784-native, test-493-7b-784-native | 43.095024, 43.095024, 43.095024, 43.095024, 43.095024, 43.095024, 43.095024, 43.095024 |
| model:0.5b | test-328-0.5b-50000-all, test-12-0.5b-50000-all, test-109-0.5b-50000-all, test-493-0.5b-50000-all | test-328-0.5b-50000-all, test-12-0.5b-50000-all, test-109-0.5b-50000-all, test-493-0.5b-50000-all | 43.095024, 43.095024, 43.095024, 43.095024 |
| model:0.5b/all | test-328-0.5b-50000-all, test-12-0.5b-50000-all, test-109-0.5b-50000-all, test-493-0.5b-50000-all | test-328-0.5b-50000-all, test-12-0.5b-50000-all, test-109-0.5b-50000-all, test-493-0.5b-50000-all | 43.095024, 43.095024, 43.095024, 43.095024 |
| model:0.5b/native | test-349-0.5b-784-native, test-5-0.5b-784-native, test-330-0.5b-784-native, test-490-0.5b-784-native, test-328-0.5b-784-native, test-12-0.5b-784-native, test-109-0.5b-784-native, test-493-0.5b-784-native | test-349-0.5b-784-native, test-5-0.5b-784-native, test-330-0.5b-784-native, test-490-0.5b-784-native, test-328-0.5b-784-native, test-12-0.5b-784-native, test-109-0.5b-784-native, test-493-0.5b-784-native | 43.095024, 43.095024, 43.095024, 43.095024, 43.095024, 43.095024, 43.095024, 43.095024 |
| model:1b | test-490-1b-50000-all, test-328-1b-50000-all, test-12-1b-50000-all, test-109-1b-50000-all, test-493-1b-50000-all | test-490-1b-50000-all, test-328-1b-50000-all, test-12-1b-50000-all, test-109-1b-50000-all, test-493-1b-50000-all | 0.000000, 0.000000, 0.000000, 0.000000, 0.000000 |
| model:1b/all | test-490-1b-50000-all, test-328-1b-50000-all, test-12-1b-50000-all, test-109-1b-50000-all, test-493-1b-50000-all | test-490-1b-50000-all, test-328-1b-50000-all, test-12-1b-50000-all, test-109-1b-50000-all, test-493-1b-50000-all | 0.000000, 0.000000, 0.000000, 0.000000, 0.000000 |
| model:1b/native | test-349-1b-784-native, test-5-1b-784-native, test-330-1b-784-native, test-490-1b-784-native, test-328-1b-784-native, test-12-1b-784-native, test-109-1b-784-native, test-493-1b-784-native | test-349-1b-784-native, test-5-1b-784-native, test-330-1b-784-native, test-490-1b-784-native, test-328-1b-784-native, test-12-1b-784-native, test-109-1b-784-native, test-493-1b-784-native | 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000 |
| model:7b | test-109-7b-50000-all, test-493-7b-50000-all | test-109-7b-50000-all, test-493-7b-50000-all | 43.095024, 43.095024 |
| model:7b/all | test-109-7b-50000-all, test-493-7b-50000-all | test-109-7b-50000-all, test-493-7b-50000-all | 43.095024, 43.095024 |
| model:7b/native | test-349-7b-784-native, test-5-7b-784-native, test-330-7b-784-native, test-490-7b-784-native, test-328-7b-784-native, test-12-7b-784-native, test-109-7b-784-native, test-493-7b-784-native | test-349-7b-784-native, test-5-7b-784-native, test-330-7b-784-native, test-490-7b-784-native, test-328-7b-784-native, test-12-7b-784-native, test-109-7b-784-native, test-493-7b-784-native | 43.095024, 43.095024, 43.095024, 43.095024, 43.095024, 43.095024, 43.095024, 43.095024 |
| model:8b | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | 0.000000, 0.000000, 0.000000, 0.000000 |
| model:8b/all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | test-328-8b-50000-all, test-12-8b-50000-all, test-109-8b-50000-all, test-493-8b-50000-all | 0.000000, 0.000000, 0.000000, 0.000000 |
| model:8b/native | test-349-8b-784-native, test-5-8b-784-native, test-330-8b-784-native, test-490-8b-784-native, test-328-8b-784-native, test-12-8b-784-native, test-109-8b-784-native, test-493-8b-784-native | test-349-8b-784-native, test-5-8b-784-native, test-330-8b-784-native, test-490-8b-784-native, test-328-8b-784-native, test-12-8b-784-native, test-109-8b-784-native, test-493-8b-784-native | 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000 |

## 3. Configuration accuracy and error decomposition

### C2 scale and subarm counts

| Model | Hits | MedAE | MaxAE |
| --- | --- | --- | --- |
| 0.5b | 49/56 | 5.6586 | 31.2231 |
| 7b | 16/16 | 32.5212 | 51.7735 |

| Subarm | Cells | Distinct raw peaks | Distinct calibrated peaks |
| --- | --- | --- | --- |
| 0.5b_f16_kv16k_all | 24 | 19 | 18 |
| 0.5b_f16_kv16k_native | 8 | 6 | 6 |
| 0.5b_f8_kv4k_all | 24 | 20 | 11 |
| 7b_f16_kv8k_all | 8 | 4 | 4 |
| 7b_f16_kv9.5k_all | 8 | 8 | 8 |

| C2 miss | Predicted stage | Measured stage | Predicted margin (MiB) | Measured winner–runner up (MiB) |
| --- | --- | --- | --- | --- |
| 9-0.5b-f8-kv4000-all | vision_tower | qa_decode | 0.83813 | 1.29932 |
| 181-0.5b-f16-kv16000-all | qa_decode | chunk_prefill | 6.25977 | 0.96338 |
| 226-0.5b-f8-kv4000-all | chunk_prefill | vision_tower | 6.81494 | 2.58057 |
| 130-0.5b-f16-kv16000-all | qa_decode | chunk_prefill | 4.42401 | 1.33936 |
| 132-0.5b-f16-kv16000-all | qa_decode | chunk_prefill | 4.45825 | 0.14893 |
| 194-0.5b-f8-kv4000-all | chunk_prefill | vision_tower | 7.08447 | 3.37891 |
| 282-0.5b-f8-kv4000-all | chunk_prefill | vision_tower | 7.00635 | 2.97021 |

| Calibrated margin | Heuristic | Clip-245 lookup | Schedule-blind | Ours Raw | Ours Cal |
| --- | --- | --- | --- | --- | --- |
| [0,10) | 15/30 | 8/30 | 18/30 | 11/30 | 23/30 |
| [10,25) | 2/14 | 10/14 | 13/14 | 14/14 | 14/14 |
| [25,50) | 3/5 | 4/5 | 5/5 | 5/5 | 5/5 |
| >=50 | 19/23 | 16/23 | 23/23 | 23/23 | 23/23 |

- [VERIFIED] Uniform outlier 158-0.5b-f16-kv16000-native: original schedule [[16.0, 55], [84.0, 50], [90.0, 55], [96.0, 64], [100.0, 74]] becomes [[20.0, 55], [40.0, 50], [60.0, 55], [80.0, 64], [100.0, 74]]. Peak visual chunk shrinks from q=3136 to q=1960; FP16+FP32 projection drops 1,072,512,000 B while overhead increases 55,805,952 B. Predicted peak falls 969.606445 MiB. Exact absolute error 982.234863 MiB; with displayed measured peak 982.235254 MiB (982.24).
- [VERIFIED] LOCO overall MedAE 3.7156 MiB; frozen calibrated unsaturated MedAE 3.7177 MiB. Both round to 3.72. Unsaturated LOCO is a different cohort/statistic (2.0969 MiB).

### G4 distinct configurations

All eight replicates in a model/arm/budget config must be hits; majority-correct count also provided.

| Variant | Raw cell hits | Raw config passes | Cal cell hits | Cal config passes |
| --- | --- | --- | --- | --- |
| cache_only | 128/128 | 16/16 | 128/128 | 16/16 |
| cache_rotary | 128/128 | 16/16 | 128/128 | 16/16 |
| cast_cache | 128/128 | 16/16 | 128/128 | 16/16 |
| cast_cache_rotary | 128/128 | 16/16 | 128/128 | 16/16 |
| cast_cache_vision | 120/128 | 15/16 | 120/128 | 15/16 |
| cast_only | 79/128 | 9/16 | 87/128 | 10/16 |
| cast_rotary | 79/128 | 9/16 | 79/128 | 9/16 |
| full_4571 | 120/128 | 15/16 | 120/128 | 15/16 |
| full_minus_cache | 79/128 | 9/16 | 79/128 | 9/16 |
| full_minus_cast | 120/128 | 15/16 | 120/128 | 15/16 |
| full_minus_rotary | 120/128 | 15/16 | 120/128 | 15/16 |
| full_minus_vision | 128/128 | 16/16 | 128/128 | 16/16 |
| legacy_445 | 79/128 | 9/16 | 79/128 | 9/16 |
| rotary_only | 79/128 | 9/16 | 79/128 | 9/16 |
| vision_only | 79/128 | 9/16 | 79/128 | 9/16 |

## 4. Threshold screening and schedule-free bounds

Entries are flagged OOM / flagged OK / abstained OOM / abstained OK. Precision, recall and abstention are conditional on the observed allocator and named ceiling. A boundary abstention makes no safe-fit claim. The requested scalar uses W+κB+δ_base; the prefix-inclusive historical scalar is shown separately.

### Pairs

| Predictor | Ceiling | Allocator | n | 2×2 | Precision | Recall | Abstain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full_analytical_cal_mib | usable | default | 17 | 12/0/4/1 | 100.00% | 75.00% | 29.41% |
| full_analytical_cal_mib | usable | expandable_segments:True | 17 | 8/4/0/5 | 66.67% | 100.00% | 29.41% |
| full_analytical_cal_mib | pool | default | 17 | 6/0/10/1 | 100.00% | 37.50% | 64.71% |
| full_analytical_cal_mib | pool | expandable_segments:True | 17 | 6/0/2/9 | 100.00% | 75.00% | 64.71% |
| g3_probe_mib | usable | default | 4 | 4/0/0/0 | 100.00% | 100.00% | 0.00% |
| g3_probe_mib | usable | expandable_segments:True | 4 | 4/0/0/0 | 100.00% | 100.00% | 0.00% |
| g3_probe_mib | pool | default | 4 | 3/0/1/0 | 100.00% | 75.00% | 25.00% |
| g3_probe_mib | pool | expandable_segments:True | 4 | 3/0/1/0 | 100.00% | 75.00% | 25.00% |
| scalar_cal_mib | usable | default | 17 | 11/0/5/1 | 100.00% | 68.75% | 35.29% |
| scalar_cal_mib | usable | expandable_segments:True | 17 | 7/4/1/5 | 63.64% | 87.50% | 35.29% |
| scalar_cal_mib | pool | default | 17 | 8/0/8/1 | 100.00% | 50.00% | 52.94% |
| scalar_cal_mib | pool | expandable_segments:True | 17 | 6/2/2/7 | 75.00% | 75.00% | 52.94% |
| scalar_with_prefix_cal_mib | usable | default | 17 | 11/0/5/1 | 100.00% | 68.75% | 35.29% |
| scalar_with_prefix_cal_mib | usable | expandable_segments:True | 17 | 7/4/1/5 | 63.64% | 87.50% | 35.29% |
| scalar_with_prefix_cal_mib | pool | default | 17 | 8/0/8/1 | 100.00% | 50.00% | 52.94% |
| scalar_with_prefix_cal_mib | pool | expandable_segments:True | 17 | 6/2/2/7 | 75.00% | 75.00% | 52.94% |
| upper_cal_mib | usable | default | 17 | 12/0/4/1 | 100.00% | 75.00% | 29.41% |
| upper_cal_mib | usable | expandable_segments:True | 17 | 8/4/0/5 | 66.67% | 100.00% | 29.41% |
| upper_cal_mib | pool | default | 17 | 6/0/10/1 | 100.00% | 37.50% | 64.71% |
| upper_cal_mib | pool | expandable_segments:True | 17 | 6/0/2/9 | 100.00% | 75.00% | 64.71% |
| upper_raw_mib | usable | default | 17 | 12/0/4/1 | 100.00% | 75.00% | 29.41% |
| upper_raw_mib | usable | expandable_segments:True | 17 | 8/4/0/5 | 66.67% | 100.00% | 29.41% |
| upper_raw_mib | pool | default | 17 | 4/0/12/1 | 100.00% | 25.00% | 76.47% |
| upper_raw_mib | pool | expandable_segments:True | 17 | 4/0/4/9 | 100.00% | 50.00% | 76.47% |

### Distinct configs

| Predictor | Ceiling | Allocator | n | 2×2 | Precision | Recall | Abstain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full_analytical_cal_mib | usable | default | 11 | 7/0/3/1 | 100.00% | 70.00% | 36.36% |
| full_analytical_cal_mib | usable | expandable_segments:True | 11 | 5/2/0/4 | 71.43% | 100.00% | 36.36% |
| full_analytical_cal_mib | pool | default | 11 | 4/0/6/1 | 100.00% | 40.00% | 63.64% |
| full_analytical_cal_mib | pool | expandable_segments:True | 11 | 4/0/1/6 | 100.00% | 80.00% | 63.64% |
| g3_probe_mib | usable | default | 3 | 3/0/0/0 | 100.00% | 100.00% | 0.00% |
| g3_probe_mib | usable | expandable_segments:True | 3 | 3/0/0/0 | 100.00% | 100.00% | 0.00% |
| g3_probe_mib | pool | default | 3 | 2/0/1/0 | 100.00% | 66.67% | 33.33% |
| g3_probe_mib | pool | expandable_segments:True | 3 | 2/0/1/0 | 100.00% | 66.67% | 33.33% |
| scalar_cal_mib | usable | default | 11 | 6/0/4/1 | 100.00% | 60.00% | 45.45% |
| scalar_cal_mib | usable | expandable_segments:True | 11 | 4/2/1/4 | 66.67% | 80.00% | 45.45% |
| scalar_cal_mib | pool | default | 11 | 4/0/6/1 | 100.00% | 40.00% | 63.64% |
| scalar_cal_mib | pool | expandable_segments:True | 11 | 3/1/2/5 | 75.00% | 60.00% | 63.64% |
| scalar_with_prefix_cal_mib | usable | default | 11 | 6/0/4/1 | 100.00% | 60.00% | 45.45% |
| scalar_with_prefix_cal_mib | usable | expandable_segments:True | 11 | 4/2/1/4 | 66.67% | 80.00% | 45.45% |
| scalar_with_prefix_cal_mib | pool | default | 11 | 4/0/6/1 | 100.00% | 40.00% | 63.64% |
| scalar_with_prefix_cal_mib | pool | expandable_segments:True | 11 | 3/1/2/5 | 75.00% | 60.00% | 63.64% |
| upper_cal_mib | usable | default | 11 | 7/0/3/1 | 100.00% | 70.00% | 36.36% |
| upper_cal_mib | usable | expandable_segments:True | 11 | 5/2/0/4 | 71.43% | 100.00% | 36.36% |
| upper_cal_mib | pool | default | 11 | 4/0/6/1 | 100.00% | 40.00% | 63.64% |
| upper_cal_mib | pool | expandable_segments:True | 11 | 4/0/1/6 | 100.00% | 80.00% | 63.64% |
| upper_raw_mib | usable | default | 11 | 7/0/3/1 | 100.00% | 70.00% | 36.36% |
| upper_raw_mib | usable | expandable_segments:True | 11 | 5/2/0/4 | 71.43% | 100.00% | 36.36% |
| upper_raw_mib | pool | default | 11 | 3/0/7/1 | 100.00% | 30.00% | 72.73% |
| upper_raw_mib | pool | expandable_segments:True | 11 | 3/0/2/6 | 100.00% | 60.00% | 72.73% |

### Schedule-free envelope

Substitute full prefix+B context, full visual chunks, factual per-clip maximum prompt length as an oracle bound; allow simultaneous peak terms and compaction; establish conservative legacy rotary capacity via max logical threshold or B plus largest query. Every stage is asserted >= exact schedule raw prediction; test empirical coverage separately. Online application must supply an a priori prompt length limit; a factual maximum available only retrospectively is not a deployable unknown-schedule bound.

 G3 overlap: 245-7b-f16-kv4000-all, 245-7b-f16-kv50000-native, 245-7b-f16-kv784-native.

| Cohort | Empirical coverage | MedAE (MiB) | MaxAE (MiB) | Stage hits |
| --- | --- | --- | --- | --- |
| C2 raw | 37/72 | 10.64 | 334.21 | N/A |
| C2 cal | 61/72 | 37.23 | 370.66 | 36 |
| upper_cal_mib | 3/8 | 52.46 | 123.12 | N/A |
| upper_raw_mib | 3/8 | 89.74 | 95.56 | N/A |

[VERIFIED] StreamingBench annotation SHA-256 6a2969953e11db44f5f8584d0d9fd3ec47c41dacf63807ef0003ccf446869f73. 498 clips, 2495 questions, counts {'5': 493, '6': 5}, missing IDs [316, 332]. Exact archived token lengths for 35 clips: {'max': 119, 'mean': 68.84, 'median': 61, 'min': 43, 'n': 175}. All-annotation character and whitespace counts are recorded separately. Frozen legacy job schedules supply exact tokenizer counts for this subset. The registered tokenizer artifact is absent from locked archives and the local cache, so exact full-population token counts are unavailable under the locked-evidence-only constraint. Character/word lengths use the frozen prompt template on all annotations.

## 5. Anchor regression and local CPU timing

Independent OLS minimum-norm and ridge alpha=1 with intercept; center/standardize using only five anchors; fit lean peak and all six attribution stages; constant features receive zero slope. Saturation from total ingested frames. W,B,F,Q_max,saturation are constant at calibration, so scale/budget/schedule extrapolation is unidentifiable.

| Model | Scope | Direct peak MedAE/MaxAE | Stagewise MedAE/MaxAE | Stage hits |
| --- | --- | --- | --- | --- |
| linear | C2 | 362.00/15109.53 | 362.00/15109.53 | 22/72 |
| linear | benchmark_102 | 362.43/22285.50 | 362.43/22285.50 | 33/102 |
| ridge | C2 | 321.98/15069.08 | 285.60/15032.70 | 22/72 |
| ridge | benchmark_102 | 322.85/22245.05 | 286.84/22208.67 | 33/102 |

[VERIFIED] Local timing observation (seven exact uncached 30-cell batches): 0.008562400, 0.008325800, 0.008442100, 0.008493400, 0.008339900, 0.008463000, 0.008337600 s; median 0.008442100 s. Archived standalone FakeTensor total 502.4935 s (502.50 s using displayed subtotals). Descriptive ratio 59522.3×. Local AMD64 / 12 logical cores, processor AMD64 Family 23 Model 104 Stepping 1, AuthenticAMD; historical host identity cannot be verified. Timing observation is frozen separately from reproducible mathematical data and is not remeasured by --check.

## 6. Missing ledger fields and rounding reconciliation

The complete per-cell fields are stored in the lock. The source tables below include every sweep cell, the 26 author-designated stage results, timing provenance, and rounding decisions.

| Sweep cell | Raw winner | Raw peak | Cal winner | Applied δ_s | Cal peak |
| --- | --- | --- | --- | --- | --- |
| 245-0.5b-f8-kv784-native | chunk_prefill | 3307.972847 | chunk_prefill | 43.095024 | 3351.067871 |
| 245-0.5b-f8-kv784-all | vision_tower | 1850.218697 | vision_tower | 64.284966 | 1914.503662 |
| 245-0.5b-f16-kv784-native | chunk_prefill | 4708.734566 | chunk_prefill | 43.095024 | 4751.829590 |
| 245-0.5b-f16-kv784-all | vision_tower | 1978.732857 | vision_tower | 64.284966 | 2043.017822 |
| 245-0.5b-f16-kv4000-native | chunk_prefill | 4784.698433 | chunk_prefill | 43.095024 | 4827.793457 |
| 245-0.5b-f16-kv4000-all | vision_tower | 2017.009224 | vision_tower | 64.284966 | 2081.294189 |
| 245-0.5b-f8-kv16000-all | qa_decode | 2383.613480 | qa_decode | 36.450668 | 2420.064148 |
| 245-0.5b-f16-kv50000-all | qa_decode | 3692.944901 | qa_decode | 36.450668 | 3729.395569 |
| 245-7b-f16-kv784-native | chunk_prefill | 18812.980568 | chunk_prefill | 43.095024 | 18856.075592 |
| 245-7b-f16-kv784-all | chunk_prefill | 16034.547462 | chunk_prefill | 43.095024 | 16077.642487 |
| 245-7b-f16-kv4000-native | chunk_prefill | 19165.417580 | chunk_prefill | 43.095024 | 19208.512604 |
| 245-7b-f16-kv4000-all | chunk_prefill | 16406.220802 | chunk_prefill | 43.095024 | 16449.315826 |
| 245-7b-f16-kv16000-native | chunk_prefill | 20480.481056 | chunk_prefill | 43.095024 | 20523.576080 |
| 245-7b-f16-kv16000-all | qa_decode | 18242.380112 | qa_decode | 36.450668 | 18278.830780 |
| 245-7b-f16-kv50000-all | qa_decode | 24286.234787 | qa_decode | 36.450668 | 24322.685455 |
| 245-7b-f16-kv50000-native | qa_decode | 24986.929611 | qa_decode | 36.450668 | 25023.380280 |

| C1/C4 cell | Author-designated stage | Measured stage | Hit |
| --- | --- | --- | --- |
| 245-0.5b-f16-kv4000-all | vision_tower | vision_tower | True |
| 245-0.5b-f16-kv50000-all | qa_decode | chunk_prefill | False |
| 245-0.5b-f16-kv784-all | vision_tower | vision_tower | True |
| 245-0.5b-f16-kv784-native | chunk_prefill | chunk_prefill | True |
| 245-0.5b-f8-kv784-native | chunk_prefill | chunk_prefill | True |
| 245-7b-f16-kv16000-all | qa_decode | chunk_prefill | False |
| 245-7b-f16-kv4000-all | chunk_prefill | chunk_prefill | True |
| 245-7b-f16-kv50000-all | qa_decode | chunk_prefill | False |
| 245-7b-f16-kv784-all | chunk_prefill | chunk_prefill | True |
| 245-7b-f16-kv784-native | chunk_prefill | chunk_prefill | True |
| iv3-227-1b-f16-kv16000-all | chunk_prefill | chunk_prefill | True |
| iv3-245-1b-f16-kv16000-all | chunk_prefill | chunk_prefill | True |
| iv3-245-1b-f16-kv4000-all | vision_tower | vision_tower | True |
| iv3-245-1b-f16-kv50000-all | chunk_prefill | chunk_prefill | True |
| iv3-245-1b-f16-kv784-all | vision_tower | vision_tower | True |
| iv3-245-1b-f16-kv784-native | chunk_prefill | chunk_prefill | True |
| iv3-245-1b-f8-kv784-all | vision_tower | vision_tower | True |
| iv3-245-8b-f16-kv16000-all | qa_decode | chunk_prefill | False |
| iv3-245-8b-f16-kv4000-all | chunk_prefill | chunk_prefill | True |
| iv3-245-8b-f16-kv50000-all | qa_decode | chunk_prefill | False |
| iv3-245-8b-f16-kv784-all | chunk_prefill | chunk_prefill | True |
| iv3-245-8b-f16-kv784-native | chunk_prefill | chunk_prefill | True |
| iv3-245-8b-f8-kv784-all | chunk_prefill | chunk_prefill | True |
| iv3-408-1b-f16-kv16000-all | chunk_prefill | chunk_prefill | True |
| iv3-453-1b-f16-kv784-all | vision_tower | vision_tower | True |
| iv3-453-1b-f16-kv784-native | chunk_prefill | chunk_prefill | True |

- [VERIFIED] 72 calibrated C2 margins recovered from archived jobs (plus exact-precision replay in C2 section). C4 jobs use prefix 14. G4 uses {'0.5b': [13], '1b': [14], '7b': [13], '8b': [14]}; 14 + 784 + 4096 = 4894. Historical C4 archive retains checkpoint repository, deduped parameter bytes and tensor hashes, but no resolved snapshot revision or config SHA-256 fields. G4 records those digests independently; they do not retroactively prove the C4 snapshot.
- [VERIFIED] Original frozen guard: run/cells/245-7b-f16-kv50000-all/attribution/worker.log; raw log SHA-256 fc99233eb7cc351c7b3377bf2ba6d9fa9bb12887d6d1f540db94f9d21f7ba82e. Traceback and completion receipt are preserved in lock.
- [VERIFIED] Five anchor labels: native, logits16, capture, share_rope, all. Logits step contribution 69.84883466% = 69.8% of the ordered savings. 50K HERMES pruning peak 11989.79150391 MiB / 1024 = 11.70878077 GiB (11.71).
- [VERIFIED] Pinned CPU revision 66bc4def9505fa7c7fe4aa7a248c34a026bb552b; model name	: Intel(R) Xeon(R) Platinum 8352V CPU @ 2.10GHz, 64 threads. Exact fake offsets in lock: {'chunk_prefill': -85.48548126220703, 'compression': -83.38047790527344, 'projector_pool': 33.96202850341797, 'qa_decode': -91.99957275390625, 'qa_prefill': -88.14339447021484, 'vision_tower': 29.87511444091797}.

| Model | G4 snapshot revision | Config SHA-256 |
| --- | --- | --- |
| 0.5b | 74dd0bf867a4cda7950c17663794267c60cf4b40 | 839a4fba0bd6949f0db22d4f840935cb0318f6ac28b29c9ce1a5b15735a4a740 |
| 1b | 014c0583a0d4bedf29fbe2dbff4f865eb998e171 | 7dd610d98f11ea7d37f5086a990eca7df22f0b5d7a36c5dbf41d060b97bdf901 |
| 7b | 0d50680527681998e456c7b78950205bedd8a068 | 69277c2c9ba8a4f61d2e72f79fbe02e043b8c3af670858a606818527f971a0c2 |
| 8b | 259a3b64a14623c0ec91a045cb43f7c5af5fa6af | 2f651cf5dcad81635fcd688dc8aa569797a3d829b9d0644f489e1c7272b1c637 |

| Archive | CRC files | SHA-256 payloads | Receipts |
| --- | --- | --- | --- |
| path_d_30_faketensor.zip | 5 | 4 | 1 |
| path_d_g1_timing.zip | 74 | 73 | 72 |
| path_d_g2_allocator.zip | 37 | 36 | 35 |
| path_d_g3_profiler.zip | 18 | 17 | 16 |
| path_d_g4_modern.zip | 142 | 141 | 140 |
| Total | 276 | 271 | 264 |

| Timing | Analytical (s) | Fake (s) | Speedup exact inputs |
| --- | --- | --- | --- |
| cold | 0.136375 | 115.000455 | 843.266103× |
| batch | 0.081963 | 9574.885727 | 116819.712769× |
| warm | 0.000281 | 91.848687 | 327149.309748× |

### Exact definitions

- G1/G4 selection: part3_g1_timing_causality.py: sort eligible sample IDs, seed 20261219 and shuffle, retain first clip per ceil(last cutoff/2), order by duration bin, draw one per 16 equal-size rank bins; alternating draws to G1 and G4. G1 [84, 370, 177, 306, 34, 283, 107, 492]; G4 [349, 5, 330, 490, 328, 12, 109, 493].
- G1 null rule: Absolute paired differences <=1 MiB and unchanged winner for saturated peak and timing-null CP-VT. Report failures. Saturated observed {'paired_peak_or_gap': {'max': 0.34228515625, 'mean': 0.34228515625, 'median': 0.34228515625, 'min': 0.34228515625, 'n': 7}, 'passes': 7}; constant-Q {'paired_peak_or_gap': {'max': 0.0, 'mean': 0.0, 'median': 0.0, 'min': 0.0, 'n': 8}, 'passes': 8}. All 72 explicit schedules, raw/calibrated winners, elapsed times and EOS observations are in the lock.
- Heuristic: native -> chunk_prefill; otherwise B>=16000 -> qa_decode; otherwise 0.5b -> vision_tower; otherwise chunk_prefill (validate_path_c_evidence.py:_c2_baselines_and_bins).
- Clip-245 lookup: Use frozen calibrated prediction on clip 245 for identical model, frames, budget and arm, independent of held-out clip schedule.
- Allocator subclass: Job decision ABSTAIN and historical measured_32g_reserved_mib > target_capacity_mib (validate_path_c_evidence.py:_summarize_c3).
- Development trace: Requested is native arm intent; Returned checks getattr(result, 'hidden_states', None) is not None.
- EOS: Frozen GPU replay uses max_new_tokens=16 and stops at greedy EOS (streaming_memory_worker.py and inference/llavaov_hermes.py). Modern replay likewise stops at EOS (path_c_modern_runtime.py). G1 alone replaces the stop guard with if False, forces 16 forwards/tokens, and records first_eos; Eq. (8) is a fixed 16-step prediction envelope.

| G1 family | Contrast | n | Min / median / mean / max elapsed delta (s) |
| --- | --- | --- | --- |
| factorial_descriptive | early-161_vs_early-11 | 2 | -3.986595 / -2.083374 / -2.083374 / -0.180153 |
| factorial_descriptive | late-11_vs_early-11 | 2 | -2.783693 / -1.698270 / -1.698270 / -0.612847 |
| factorial_descriptive | late-161_vs_early-161 | 2 | -0.792995 / -0.440030 / -0.440030 / -0.087064 |
| factorial_descriptive | late-161_vs_late-11 | 2 | -1.289966 / -0.825133 / -0.825133 / -0.360301 |
| nulls | constant_q | 8 | -1.222101 / -0.024621 / -0.105415 / 0.524713 |
| nulls | saturated | 7 | -0.299202 / -0.136105 / -0.106349 / 0.150168 |
| primary | constant_q_timing | 8 | -0.101472 / 0.011494 / 0.055191 / 0.452208 |
| primary | prompt_order | 8 | -0.318471 / -0.030478 / 0.015695 / 0.454888 |

### Single-source rounding

Use full-precision receipt values before reducing or rounding in future generated tables. Published locks retain their original values.

| Audit discrepancy | Exact source(s) | Reason |
| --- | --- | --- |
| 51.77 / 51.78 | 51.773553906 / 51.775775146 | Part 3 took the two-decimal lean peak as oracle; Path C computed the error before measurement rounding. |
| 66.86/66.85 | 66.855636597 / 66.852550659 | Part 3 uses two-decimal historical measured peak references. |
| 49.47/49.46 | 49.465808868 / 49.463054962 | Part 3 uses two-decimal historical measured peak references. |
| 57.80 / 57.81 | 57.800000000 / 57.805664062 | Subtracting endpoints displayed to 2 decimals versus subtracting exact allocated peaks. |
| 9.24 / 9.25 | 9.241455469 / 9.245000000 | Median of individually rounded cell errors can change the final hundredth; use full precision before reducing or rounding. |
| 3.72 / 3.71 | 3.717743359 / 3.715000000 | Median of individually rounded cell errors can change the final hundredth; use full precision before reducing or rounding. |
| 696.6 / 696.41 | C4 696.57 / G4 -696.412292480 | Different studies and schedules, sign convention and display precision. C4 696.57 rounded to one decimal; G4 all-arm 50K signed residual is distinct. |

| Table XXIV cell | Original meas | Archived ref | Probe AE original / archived | Analytical AE original / archived |
| --- | --- | --- | --- | --- |
| 245-0.5b-f8-kv784-native | 3348.087891 | 3348.09 | 2.373047/2.375156 | 2.979980/2.977871 |
| 245-0.5b-f16-kv784-all | 2066.984863 | 2066.98 | 0.195312/0.190449 | 23.967041/23.962178 |
| 245-0.5b-f16-kv4000-native | 4836.552734 | 4836.55 | 17.894043/17.891309 | 8.759277/8.756543 |
| 245-0.5b-f16-kv50000-all | 3729.393555 | 3729.39 | 222.062500/222.058945 | 0.002014/0.005569 |
| 245-7b-f16-kv784-native | 18906.528809 | 18906.53 | 22.786621/22.787812 | 50.453217/50.454408 |
| 245-7b-f16-kv4000-all | 16501.963379 | 16501.96 | 4.523926/4.520547 | 52.647552/52.644174 |
| 245-7b-f16-kv16000-all | 18309.044434 | 18309.04 | 434.834473/434.830039 | 30.213654/30.209220 |
| 245-7b-f16-kv50000-native | 25052.531250 | 25052.53 | 512.311523/512.310273 | 29.150970/29.149720 |
| 1-0.5b-f8-kv4000-all | 1949.711426 | 1949.71 | 0.738281/0.736855 | 3.026367/3.027793 |
| 41-0.5b-f8-kv4000-all | 1963.497070 | 1963.50 | 14.523926/14.526855 | 6.742432/6.745361 |
| 342-0.5b-f16-kv16000-all | 2436.787598 | 2436.79 | 99.068359/99.070762 | 3.414490/3.416892 |
| 83-0.5b-f16-kv16000-native | 5132.262695 | 5132.26 | 4.931641/4.928945 | 31.223145/31.220449 |
| 333-0.5b-f8-kv4000-all | 1949.711426 | 1949.71 | 0.738281/0.736855 | 3.026367/3.027793 |
| 112-0.5b-f16-kv16000-all | 2437.846680 | 2437.85 | 9.324707/9.328027 | 4.655396/4.658716 |
| 194-0.5b-f8-kv4000-all | 1950.340332 | 1950.34 | 1.367188/1.366855 | 9.591553/9.591885 |

## Verification and open boundaries

[VERIFIED] Rebuild with `python -B paper/paper_tcsvt/scripts/build_audit_closure.py --check`. The check recomputes all deterministic content and the report, validating the preserved local timing observation without claiming exact repeatability of elapsed seconds.

[HYPOTHESIS] Gamma suppression and factorial alternatives are post-hoc. The G4 missing prefill lifetime and the frozen RoPE guard causes remain unresolved. Full-population token lengths and C4 resolved config/revision cannot be established from the immutable inputs. Next gate: inspect these CPU results before Commit 26 supplementary and Commit 27 main-paper revisions.
