# Path B 32 GiB session audit • 13 December 2026

[VERIFIED] The operator supplied path_b_32g_run.zip (322,455 bytes), its JSON receipt and the executed notebook. Archive SHA-256 1dee2f08bfb2ba783f6c571ecab01e5915f9b78fcd42ec39048a46212fd42956. All 307 unique entries passed CRC. No raw files were moved into the repository. The [preregistration](<2026-12-13 Path B CPU preregistration.md>) governs interpretation.

[VERIFIED] The matrix and script hashes match the checkout at fe8f08e. All six notebook cell sources match, with no saved cell errors. The archived asset sizes and SHA references match the expected list. The original assets were not independently rehashed on this computer. Calibration 3cd9b030e47adc735e05ee0dbb6ac81d3c276c09f9d3cb13da0bd43b42807952 is unchanged. The evidence validator reproduced summary.json exactly from extracted records using the original POSIX job paths instead of Windows paths. The session log matches the planned order, 76 receipts, one attempt each. NVIDIA GeForce RTX 4080 SUPER, 32,280.3125 MiB visible, driver 620.73.04, Torch 2.10.0+cu128, CUDA 12.8, Transformers 4.45.0.dev0. Neither allocator override set. Same marketed model as the parent, different driver and visible capacity.

## B1

[VERIFIED] Every row met both limits and matched the forecast stage. Signed error is predicted minus measured MiB (sign normalized to the manuscript on 13 December). Lead is the measured gap to the runner-up in the attribution worker. Lean and attribution peaks agreed in all rows.

| Cell | Forecast | Allocated | Reserved | Error | Winner | Lead |
|---|---:|---:|---:|---:|---|---:|
| 227-0.5b-f8-kv3000-all | 1940.84 | 1937.82 | 2120 | +3.02 | vision_tower | 16.35 |
| 227-0.5b-f8-kv6000-all | 2022.13 | 2032.19 | 2224 | -10.06 | qa_decode | 1.90 |
| 227-0.5b-f16-kv16000-all | 2422.02 | 2431.16 | 2838 | -9.14 | chunk_prefill | 18.82 |
| 16-0.5b-f8-kv3000-all | 1940.84 | 1937.82 | 2188 | +3.02 | vision_tower | 13.49 |
| 16-0.5b-f8-kv6000-all | 2031.23 | 2041.48 | 2184 | -10.25 | qa_decode | 10.86 |
| 193-7b-f16-kv7500-all | 16853.74 | 16914.91 | 17452 | -61.17 | chunk_prefill | 128.73 |
| 193-7b-f16-kv10500-all | 17288.06 | 17318.45 | 17922 | -30.39 | qa_decode | 67.77 |
| 408-7b-f16-kv7500-all | 16853.45 | 16912.97 | 17374 | -59.52 | chunk_prefill | 85.24 |
| 408-7b-f16-kv10500-all | 17325.06 | 17357.62 | 17944 | -32.56 | qa_decode | 105.82 |
| 408-0.5b-f16-kv16000-all | 2442.13 | 2446.18 | 3076 | -4.05 | qa_decode | 14.85 |
| 228-0.5b-f16-kv13000-all | 2321.93 | 2320.76 | 2704 | +1.18 | chunk_prefill | 13.18 |
| 228-0.5b-f16-kv20000-all | 2572.02 | 2578.39 | 3232 | -6.37 | qa_decode | 48.08 |
| 111-0.5b-f16-kv13000-all | 2322.22 | 2319.25 | 2692 | +2.97 | chunk_prefill | 5.78 |
| 111-0.5b-f16-kv20000-all | 2579.07 | 2586.48 | 3492 | -7.40 | qa_decode | 52.38 |

[VERIFIED] Median/max absolute error 8.27/61.17 MiB versus 476.69/770.91 MiB for the naive predictor. Maximum relative error 0.5021% or less. All six endpoint pairs changed stage as predicted. At 0.5B F16 16,000 full stack, 408 peaked in QA decode and 227 in chunk prefill. These are prediction-selected endpoints, not an unbiased sample or direct observations of exact crossover locations. Clips differ in content and schedule, so this does not isolate one causal variable.

## B2a

[VERIFIED] Sample 453, 4K FIFO, F16. All 120 comparisons matched greedy tokens and choices, 60 per backbone. This is five distinct questions repeated under each condition. All questions advanced the frame cursor. The intervals below are order-specific 95% paired bootstrap intervals, six repeat pairs per order, full stack minus native. Replay rates cover staged frames, excluding raw video decoding. The two throughput rates share a denominator.

| Model / first arm / group | Metric | Native median | Stack median | Paired delta | 95% interval |
|---|---|---:|---:|---:|---|
| 0.5b/all-first/replay | answers_s | 0.3235 | 0.3331 | +0.0089 | [+0.0027, +0.0145] |
| 0.5b/all-first/replay | frames_s | 26.0093 | 26.7843 | +0.7166 | [+0.2161, +1.1650] |
| 0.5b/all-first/visual | answer_ms | 3773.4018 | 3675.3242 | -80.4370 | [-124.3054, -13.4405] |
| 0.5b/all-first/visual | decode_tps | 59.0538 | 58.6585 | +0.0497 | [-1.1627, +0.2389] |
| 0.5b/all-first/visual | qa_ttft_ms | 18.2497 | 18.1114 | +0.1755 | [-0.1468, +0.4718] |
| 0.5b/all-first/visual | stream_ttft_ms | 3671.6255 | 3572.0072 | -83.0329 | [-125.5621, -14.6222] |
| 0.5b/native-first/replay | answers_s | 0.3276 | 0.3319 | +0.0060 | [-0.0016, +0.0079] |
| 0.5b/native-first/replay | frames_s | 26.3383 | 26.6858 | +0.4827 | [-0.1257, +0.6355] |
| 0.5b/native-first/visual | answer_ms | 3752.0026 | 3663.7325 | -51.9327 | [-85.7311, +20.8908] |
| 0.5b/native-first/visual | decode_tps | 59.4018 | 59.7522 | +0.9845 | [-1.1533, +1.2922] |
| 0.5b/native-first/visual | qa_ttft_ms | 18.0405 | 17.9305 | -0.3353 | [-0.4502, +0.4354] |
| 0.5b/native-first/visual | stream_ttft_ms | 3650.3322 | 3564.6058 | -53.2510 | [-83.8642, +12.6539] |
| 7b/all-first/replay | answers_s | 0.1588 | 0.1636 | +0.0048 | [+0.0021, +0.0108] |
| 7b/all-first/replay | frames_s | 12.7680 | 13.1551 | +0.3835 | [+0.1652, +0.8689] |
| 7b/all-first/visual | answer_ms | 7808.2841 | 7556.1432 | -198.7658 | [-459.4227, -73.7417] |
| 7b/all-first/visual | decode_tps | 34.6843 | 34.6927 | +0.0280 | [-0.0597, +0.0412] |
| 7b/all-first/visual | qa_ttft_ms | 39.2493 | 39.2531 | -0.0187 | [-0.1701, +0.0816] |
| 7b/all-first/visual | stream_ttft_ms | 7634.3824 | 7382.5916 | -198.6935 | [-459.2753, -70.4122] |
| 7b/native-first/replay | answers_s | 0.1588 | 0.1638 | +0.0048 | [+0.0030, +0.0059] |
| 7b/native-first/replay | frames_s | 12.7688 | 13.1670 | +0.3833 | [+0.2451, +0.4781] |
| 7b/native-first/visual | answer_ms | 7814.1877 | 7571.4831 | -211.9654 | [-245.5256, -118.6431] |
| 7b/native-first/visual | decode_tps | 34.6969 | 34.7238 | +0.0102 | [-0.0252, +0.0610] |
| 7b/native-first/visual | qa_ttft_ms | 39.2070 | 39.2113 | -0.0105 | [-0.0576, +0.0443] |
| 7b/native-first/visual | stream_ttft_ms | 7640.6220 | 7397.9153 | -211.9090 | [-245.5109, -117.4509] |

[VERIFIED] The 7B streaming TTFT, total answer latency and replay throughput results clear the two-order rule. Neither QA-only TTFT nor decode rate clears it. No 0.5B metric clears it. No detectable effect at this noise level for those endpoints, and no equivalence established.

[HYPOTHESIS] Pending ingestion is a plausible source of the 7B timing difference. These lean replays do not localize it to an individual optimization. Physical 24 GiB fit and hardware transfer remain untested here. B3 stays on hold.

---

## Resolution Status (2026-12-18 — Path C Completed on `exp/path-c-v3`)

- **[VERIFIED] B3 (24 GiB & 16 GiB fit) closed via controlled `set_per_process_memory_fraction` trials (`Stage C3`, `34` workers, `path_c3_oom.zip`):**
  - Hard live exceedances OOM `12/12` (`100%`) under both allocators.
  - Under `expandable_segments:True`, reserved-to-allocated overhead drops from `1.047–1.079x` to `1.006–1.011x`, rescuing `4/4` runs in the fragmentation abstain zone (`kv784-all` and `kv2000-all` at `16,384 MiB` pool cap; `kv45000-all`, `kv48000-all`, and `kv50000-all` at `24,576 MiB` pool cap).
  - Context-adjusted standalone-GPU caveat explicitly documented: `257.12 MiB` CUDA driver context leaves `16,126.88 MiB` (`16 GiB`) and `24,318.88 MiB` (`24 GiB`) effective usable pool, so `kv50000-all` (`24,556.00 MiB` res) fits the PyTorch pool cap whereas `kv48000-all` (`24,188.00 MiB` res) clears the context-adjusted `24,318.88 MiB` standalone-24G ceiling.
- **[VERIFIED] Unseen-clip generalization (`C2`, `72` unseen cells across 24 clips + `4/4` schedule flips) and runtime/VLM diffing (`C1`, `C4`) are archived under `evidence/archives/path-c-v3-2026-12-18/`.**

