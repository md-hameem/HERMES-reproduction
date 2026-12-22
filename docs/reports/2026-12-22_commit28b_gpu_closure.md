# Commit 28B — Final GPU follow-up audit (2026-12-22)

[VERIFIED] Commit 28A runner c39d8c7b0fca58a5cda345da494531acafa90424 produced the independent archive. Commit 28B verifies and records it with deterministic read-only CPU rescoring, integrates the paper, and preserves the original prospective protocol and all prior archives.

## Archive integrity

- SHA-256: `5fd13a7b61cb609e0bbf88c955a5cfe756596e7095b7c9afb8a53d5d01d30f82`.
- Protocol SHA-256: `cab16b65a94753b07df5cf8c37707db8b604c627be142370d290a5971386e7f0`.
- 81 ZIP entries including the internal checksum manifest, 80 hashed payloads (79 receipts + protocol), 0 bad CRC/hash checks, every receipt validated against its planned ID/probe/runtime. Counts P1 10, P2 10, P3 23, P4 36; 79/79 OK.

## P1: Snapshot-derived post-hoc rescore

| Cohort | Variant | Raw hits | Raw MedAE | Raw MaxAE | Cal. hits | Cal. MedAE | Cal. MaxAE |
|---|---|---:|---:|---:|---:|---:|---:|
| G4 128 | full | 120/128 | 95.35 | 696.41 | 120/128 | 84.79 | 696.41 |
| G4 128 | p1 | 128/128 | 23.86 | 81.68 | 128/128 | 16.66 | 60.56 |
| all | full | 23/26 | 65.97 | 696.57 | 23/26 | 32.81 | 696.57 |
| all | p1 | 26/26 | 20.52 | 81.67 | 26/26 | 17.39 | 60.55 |
| c1 | full | 10/10 | 77.42 | 548.32 | 10/10 | 23.56 | 505.22 |
| c1 | p1 | 10/10 | 46.96 | 81.67 | 10/10 | 20.04 | 30.07 |
| c4 | full | 13/16 | 49.08 | 696.57 | 13/16 | 49.08 | 696.57 |
| c4 | p1 | 16/16 | 4.93 | 60.55 | 16/16 | 4.93 | 60.55 |

Errors in MiB. G4 full frozen predictions were reproduced exactly and checked against original receipt scores. Full is applied unchanged to the 26 retrospective cells; the earlier C1/C4 lifecycle adjustment remains intact. P1 changes only the attention workspace to 4kd + 8qd + mu1 + mu0 + aligned boolean mask (mu1/2). The frozen mask layout, vision intercept, calibration and all other terms are retained. The observed snapshot mask blocks are consistent with 2qk, 16q ceil(k/8), 8q ceil(k/8). The frozen rescore retains k+1 where it was already used. Distinct calibrated G4 configurations 16/16.

| Cell | Lean MiB | Traced MiB | Mask0 B | Mask1 B | Bool B | 4kd B | 2qd blocks | Reconstruction difference MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 245-0.5b-f16-kv16000-all | 2351.85 | 2351.85 | 120,102,528 | 120,121,344 | 60,060,672 | 68,630,016 | 4 | -36.7412 |
| 245-1b-f16-kv50000-all | 3726.89 | 3726.89 | 443,269,120 | 443,285,504 | 221,642,752 | 193,930,240 | 5 | -14.1558 |
| 245-7b-f16-kv50000-all | 19906.30 | 19906.30 | 333,350,528 | 333,369,344 | 166,684,672 | 761,944,064 | 4 | -53.5786 |
| 245-8b-f16-kv50000-all | 20086.00 | 20086.00 | 443,269,120 | 443,285,504 | 221,642,752 | 775,720,960 | 5 | -43.6273 |
| 349-1b-f16-kv16000-all | 2544.37 | 2542.75 | 164,741,120 | 164,757,504 | 82,378,752 | 72,074,240 | 5 | -14.9383 |

[VERIFIED] Four lean/traced pairs have identical measured peaks and one differs by -1.618164 MiB. The allocator group sizes match mask and attention geometry. [HYPOTHESIS] The archive does not contain complete tensor shapes/dtypes or full Python operator stacks, and reconstructed peak differs from reported peak by 14.16–53.58 MiB. The semantic attribution is a size-signature interpretation, not a direct identification of every live tensor or cat temporary. The 128/128 result is a retrospective rescore including a traced configuration, requiring an independent prospective evaluation.

## P2: Native and shared rotary growth

| J | Clips | Gap delta MiB | Handoffs | Events in 322 arm | Total growth delta B | Event peak MB |
|---:|---|---:|---:|---:|---:|---:|
| 24 | 84/177/370 | +1.48389 | 0/3 | 24 each | 2,285,568 per clip | 26.18 |
| 1 | 84 | +0.04248 | 0/1 | 1 | 671,744 | 26.21 |

[VERIFIED] J=24 VT 2133.72266 MiB, CP 2128.64600 versus 2127.16211 MiB; each event adds 95,232 B at capacity 32768→33137. Growth event high water is below subsequent prefill peak. J=1 growth event allocation delta 671,744 B differs from the 44,544 B overall gap contrast. Exact byte attribution of that contrast remains unresolved. Traced/untraced clip 84 J=24 matches.

## P3: Cold loads and retries

[VERIFIED] All 20 cold loads passed, all per-layer inverse-frequency/cosine/sine hashes identical, CUDA recomputation differs from loaded FP16 tables by 1 ULP in both cosine and sine. The historical layer mismatch did not reproduce. This supports CPU-vs-CUDA transcendental rounding as a plausible mechanism rather than direct proof of the historical cause. G1 retry 2456.962890625 vs 2456.620605469 MiB, +0.342285 MiB and QD/QD, now 8/8 passing nulls. G3 retry peak 2113.83 vs 2174.13 MiB, AE 60.30, 0.257 s, 16/16 observed probes, updated median AE 11.93 MiB using historical rounded references.

## P4: Three additional clips

| Clip | Native-first stream TTFT | Stack-first stream TTFT |
|---:|---:|---:|
| 245 | -131.30 | -288.42 |
| 408 | -576.56 | -150.09 |
| 227 | -164.97 | -280.13 |

TTFT in ms. 36/36 workers OK, 18/18 exact greedy pairs. Six of six clip/order median stream effects negative.

| Pooled metric | Median | 95% CI | Faster | Exact Wilcoxon p |
|---|---:|---|---:|---:|
| answer_ms | -222.264 | [-304.904, -91.590] | 14/18 | 0.026848 |
| frames_s | +0.355 | [+0.191, +0.595] | 14/18 | 0.007690 |
| qa_ttft_ms | +0.022 | [-0.136, +0.463] | 8/18 | 0.579842 |
| stream_ttft_ms | -167.110 | [-323.107, -98.432] | 15/18 | 0.012032 |

[VERIFIED] P4 requested effect uses difference of per-arm question medians, not median within-question paired differences used by Clip 453. The latter sensitivity analysis yields -169.99 ms streaming TTFT, p=0.0001907349 (16/18 faster); frames/s unchanged, QA TTFT not detectably different. Seed 20261222, 10,000 pooled-pair resamples, exact two-sided signed-rank distribution. Descriptive results across three clips.

## Build verification

| Gate | Main | Supplement |
|---|---:|---:|
| Pages | 11 | 24 |
| Captions checked | 11/11 | 46/46 |
| Minimum title/header gap | 6.69 pt | 9.18 pt |
| Warnings, overfulls, Type 3, unresolved citations | 0 | 0 |
| ORCID links | 3 | 3 |
| References | 39 | 7 |
| Abstract | 185 words, zero acronyms/citations | — |
| Main-to-supplement reference occurrences | 36/36 | — |
| Three-portrait test | 127.69 pt clearance on page 11 | — |
| References on final page | — | 24 |

[VERIFIED] New Table XLII and XLIII p22; XLIV–XLVI p23; all previous tables unchanged in numbering/page. Equation S10 in S1 p2. Rebuilt with pdflatex, bibtex, pdflatex twice, all six lock checks pass. Visual inspection of changed main pages 1,2,3,5–11 and supplement 1,2,22–24, plus portrait test. Temporary PNGs removed. FROZEN_DIFF_COUNT = 0.

[HYPOTHESIS] The P1 mechanism is inferred from size signatures, and the historically guarded rotary layer did not recur. Generalization of the post-hoc equation and allocator-safe fit remain open. Next gate: co-author review, actual portraits, three-author release approval and submission.
