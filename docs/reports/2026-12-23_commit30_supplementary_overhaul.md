# Commit 30 supplementary integration and page map — 2026-12-23

[VERIFIED] Complete Round-2 supplementary integration from the immutable seven-lock evidence chain. The main manuscript source, PDF, main table fragments and frozen evidence are unchanged. The exact main SHA-256 is ba41fbe50c0e1d05389f92123bc2d02904674ff7f527f458a1c75c5f1b0a6c37. Final supplementary SHA-256 is 3aaa4005cc13bfc54e8f678c079c597757dcbf5245e3a662605c76ae340eea27.

## Audit results

| Gate | Result |
| --- | --- |
| Supplementary pages | 28 |
| Numbered tables | 49 |
| Caption/header coordinate checks | 51/51 (49 initial and two continuation captions) |
| Minimum caption-to-header gap | 4.21 pt |
| LaTeX/BibTeX warnings | 0 |
| Overfull boxes | 0 |
| Type3 fonts | 0 |
| ORCID clickable links | 3 |
| Unresolved cross-references | 0 |
| Final-page bibliography | Page 28, [1]–[7] only |
| Append-only RoundTwo macros | 880 new / 1,640 total |
| Main PDF | Byte-identical (Git blob a9c21f52af3678d7341a290a106fd9c798cc2fd2) |
| Frozen diff count | 0 |

[VERIFIED] 250-dpi renders of all 28 pages and supplementary figure color/grayscale inspected. Figure width 3.50 in, minimum native span 9.00 pt (8.61 pt at 3.35-in placement), Type3=0. All temporary PNGs removed. The earlier unnecessary page break was removed; S2 archive note is physically attached to Table III, and Table X precedes S4 on the full-width ledger page.

[VERIFIED] Every printed C2 cell, G4 cell and timing-pair ID verified against the Round-2 lock. Six-decimal G4 predictions reproduce all four calibrated hit/MedAE/MaxAE values and all 21 strata to displayed precision. Actual PDF extraction of all 24 Clip-453 and 18 P4 individual pairs reproduces the archived exact Wilcoxon results (Clip453 0.00244140625/0.0009765625, P4 0.01203155517578125/0.00019073486328125). Table XIX all 40 rows checked for confusion counts and ratios. The 7B/50K P1 row has four 2qd blocks; both P1 hit columns display 128/128.

[VERIFIED] All seven lock --check commands pass. The existing 760 macro definitions are preserved in order. All 29 table fragments are generated deterministically; the main table files remain byte-identical.

## Scientific clarifications retained for Commit 31

- Primary legacy forward uses Gamma=0 with the persistent Base(J P') growth term retained. Final C2 early EOS is 291/360, compared with 283/350 before two recovered attribution guards.
- The archived 18.90 MiB intercept is a preregistered hypothesis without an empirical derivation in the receipt. The 9.125 MiB trace intercept is independently measured. The fifth 2qd block adds 7.00 MiB for InternVL3-1B and 28.00 MiB for InternVL3-8B, reflecting hidden-width scaling.
- The 349/1B/16K G4 reference equals the traced 2542.748046875 MiB peak; lean 2544.3662109375 MiB is separately retained. The historical five raw FakeTensor anchors remain missing; the measured stage peaks and exact residual medians are preserved.
- Table XIV distinguishes retrospective winner-minus-lean peak from CP and QD stage-specific pred-minus-attribution residuals. Path B framebuffer gap uses the common SKU framebuffer reference.

## Final section and table page map

Section starts: S1 p. 1, S2 p. 4, S3 p. 4, S4 p. 9, S5 p. 15, S6 p. 26. References p. 28. Fig. 1 p. 6.

Tables I–XLI retain their original numbers. New G4 diagnostics/ledger are XLII/XLIII; the previous S6 XLII–XLVI become XLIV–XLVIII, and the P4 individual ledger is XLIX.

| Table | Page(s) | LaTeX label | Rendered caption |
| --- | --- | --- | --- |
| I | 3 | `tab:supp_params` | EXACT MODEL-GEOMETRY AND VISION-TOWER CONSTANTS (BYTES EXCLUDE RESIDENT ROPE/VISUAL-POSITION BUFFERS). |
| II | 3 | `tab:supp_s1_notation` | EXPANDED CORE NOTATION, EXACT BYTE UNITS, ALLOCATION-RELEASE BOUNDARIES, AND InternVL3 VISION SUBSTITUTIONS. |
| III | 5 | `tab:supp_s2_prov` | COMPLETE HARDWARE, TWO-DRIVER PROVENANCE, SMOKE/PILOT GATES, CHECKPOINTS, FROZEN OFFSETS, AND 13 FROZEN ARCHIVES + ONE NOTEBOOK SHA-256 DIGESTS. |
| IV | 6 | `tab:supp_sb` | MATCHED-BUDGET STREAMINGBENCH 4K ACCURACY (UPPER) AND 784-SLOT SMALL-CACHE DIAGNOSTIC (LOWER). |
| V | 7 | `tab:supp_clip245` | COMPLETE 16-CELL HELD-OUT SWEEP LEDGER ON CLIP 245 (LLAVA-ONEVISION, 4.45.0.dev0; ∆=PRED. −ALLOC.). ALL 16/SCORED 15 MEDAE: RAW 66.86/67.05 MIB; CALIBRATED 26.56/23.98 MIB. *THE 7B/F16/50K/NATIVE CAPACITY-CONTROL CELL IS EXCLUDED ONLY FROM THE 15-CELL SCORED SUBSET. |
| VI | 7 | `tab:supp_pathb` | COMPLETE 14-CELL PATH B TRANSITION-BRACKET (12 ROWS) AND FIXED-CONFIGURATION CLIP 408 VS. 227 (2 ROWS) LEDGER (DRIVER 620.73.04). PRED. GAP AND OBS. GAP ARE UNSIGNED WINNER-MINUS-RUNNER-UP MARGINS (MIB), DISTINCT FROM THE SIGNED DECODE-MINUS-PREFILL GAP. |
| VII | 7 | `tab:supp_controls_capture` | SUPPORTING 16 GIB GUARDED LOGITS/CAPTURE CONTROLS (UPPER) AND ALTERNATING-ORDER CAPTURE TIMING ON CLIP 453 (LOWER). |
| VIII | 7 | `tab:supp_cap_parity` | 32 GIB REFERENCE BOUNDARY CROSSINGS (4 CELLS) AND EXACT 4K GREEDY PARITY (100/100 ACROSS 10 CLIPS, 50 QUESTIONS PER BACKBONE). |
| IX | 8 | `tab:supp_t7_stack` | ALTERNATING-ORDER FULL-STACK TIMING ON CLIP 453 (4K, F=16): 12 SUMMARY ROWS (UPPER), ALL 24 INDIVIDUAL PAIRED DIFFERENCES (LOWER). SIX PAIRS PER ORDER AND SCALE; POOLED EXACT WILCOXON p, BONFERRONI α/12 = 0.00417. |
| X | 9 | `tab:supp_faketensor_30` | EARLIER CROSS-VERSION DIAGNOSTIC: 30-CELL SCHEDULE-AWARE CPU FakeTensorMode (Transformers 5.10.2; 16 CLIP 245 AND 14 PATH B CELLS). HISTORICAL CPU MODEL UNVERIFIABLE; THIS RUNTIME IS NOT COMPARABLE WITH THE PINNED 4.45.0.dev0 BENCHMARK IN SECTION S5. LOCAL ANALYTICAL REPLAY: 0.0084421 S MEDIAN FOR THE SAME 30 CELLS. |
| XI | 10 | `tab:supp_c2_summary` | STAGE C2 SUBGROUPS, LOCO AND PAIRED SCHEDULE-FLIP SUMMARY (HISTORICAL Γ; UPPER), PRIMARY Γ = 0 AND MAGNITUDE-QUALIFIED HITS (LOWER). |
| XII | 10–11 | `tab:supp_c2_72` | COMPLETE C2 UNSEEN-CLIP GENERALIZATION LEDGER (72 CELLS ACROSS 24 HELD-OUT CLIPS; PRIMARY Γ = 0, FROZEN OFFSETS). SIGNED ERRORS UNDERPREDICT 55/72 OVERALL AND 16/16 AT 7B. |
| XIII | 12 | `tab:supp_c3_34` | COMPLETE 34-RUN STAGE C3 OOM AND ALLOCATOR TRIAL MATRIX (17 MATCHED ALLOCATOR PAIRS; 6 REPEATED CONFIGS; expandable = expandable_segments:True; * MARKS AUTHOR-DESIGNATED 4/4 ABSTAIN SUBSET). NINE EXPANDABLE PASSES ACROSS SIX DISTINCT CONFIGS (r/a ∈[1.006, 1.011]). |
| XIV | 12 | `tab:supp_c1_c4_26` | COMPLETE C1 AND C4 PER-CELL MEASUREMENTS AND AUTHOR-DESIGNATED VS. RETROSPECTIVE ZERO-PARAMETER 4.57.1 LIFECYCLE RESCORING. CP/PEAK RES. = RETROSP. PRED. −LEAN MEAS. (WINNING-STAGE PEAK; CP ONLY IF IT WINS). CP STAGE AND QD RES. = RETROSP. STAGE PRED. −ATTR. STAGE MEAS.; ALL ERRORS IN MIB. |
| XV | 12 | `tab:supp_cos_cached` | FAIL-CLOSED cos_cached GUARD FORENSICS ACROSS THE FROZEN SESSION (1) AND STAGE C2 (3 OF 152 WORKERS, ATTEMPT 1). THE FROZEN GUARD LOG HAS NO LAYER/BYTE/ULP FORENSICS; ONE-ULP EVIDENCE RESTS ON THREE C2 EVENTS. UNDER THE C2 ATTEMPT-1 RATE, P(20/20 pass) = (149/152)20 ≈0.67. TWO FURTHER PART 3 GUARDS APPEAR IN SECTION S5. |
| XVI | 13 | `tab:supp_c2_margin_bins` | STAGE HITS BY ORIGINAL CALIBRATED TWO-STAGE MARGIN (MIB), COMMON MEMBERSHIP ACROSS BASELINES. |
| XVII | 13 | `tab:supp_c2_margin_misses` | ALL SEVEN CALIBRATED STAGE C2 MISSES, PREDICTED MARGINS AND MEASURED TOP-TWO STAGE GAPS (MIB). |
| XVIII | 13 | `tab:supp_c2_gamma` | SCHEDULE ABLATION WITH PRIMARY Γ = 0 AND HISTORICAL Γ (MIB); EXACT PAIRED AWARE-MINUS-ABLATION INFERENCE (LOWER). |
| XIX | 14 | `tab:supp_c3_screening` | ALGORITHM 1 C3 SCREENING CONTINGENCIES AND ALWAYS-FLAG AND SCALAR BASELINES. |
| XX | 15 | `tab:supp_anchor_regression` | TRAINING-ONLY PER-STAGE EMPIRICAL ESTIMATORS: ANCHOR NEGATIVE CONTROL, MULTI-BUDGET, MULTI-SCALE, AND LEAVE-ONE-CLIP-OUT REGRESSION. |
| XXI | 16 | `tab:supp-part3-provenance` | PART 3 ARCHIVE AND EXECUTION PROVENANCE. |
| XXII | 16 | `tab:supp-part3-cpu-1` | PINNED CPU STRATIFIED RESULTS AND C2 LEAVE-ONE-CLIP-OUT CALIBRATION. |
| XXIII | 17 | `tab:supp-part3-g1-1` | G1 PRIMARY PAIRED INTERVENTIONS BY CLIP. |
| XXIV | 17 | `tab:supp-part3-g1-2` | G1 PAIRED NULL CONTROLS BY CLIP. |
| XXV | 17 | `tab:supp-part3-g1-factorial` | G1 FACTORIAL DESCRIPTIVE CONTRASTS. |
| XXVI | 18 | `tab:supp-part3-g1-schedules` | G1 FIXED ARM SCHEDULES AND CALIBRATED PREDICTED WINNERS. |
| XXVII | 18 | `tab:supp-part3-g1-wall` | G1 COMPLETE-PAIR WALL-CLOCK DELTA SUMMARIES. |
| XXVIII | 18 | `tab:supp-part3-g1-guard` | G1 SATURATED PLACEMENT GUARD RECEIPT. |
| XXIX | 18 | `tab:supp-part3-g2-pairs` | G2 INSTRUMENTATION PARITY (10 MATCHED PAIRS). |
| XXX | 19 | `tab:supp-part3-g2-guard` | G2 TARGETED SHARED-ROPE FOLLOW-UP (15 LAUNCHES). |
| XXXI | 19 | `tab:supp-part3-g3` | G3 MAX-SHAPE PEAK-ONLY PROBE RESULTS. |
| XXXII | 19 | `tab:supp-part3-g3-guard` | G3 PROBE GUARD RECEIPT. |
| XXXIII | 19 | `tab:supp-part3-g4-dev` | G4 DEVELOPMENT TRACE LEDGER (CLIP 453). |
| XXXIV | 20 | `tab:supp-part3-g4-strata-1` | G4 ABLATION: OVERALL, ARM, AND FAMILY STRATA. |
| XXXV | 21 | `tab:supp-part3-g4-strata-2` | G4 ABLATION: 0.5B AND 1B MODEL STRATA. |
| XXXVI | 22 | `tab:supp-part3-g4-strata-3` | G4 ABLATION: 7B AND 8B MODEL STRATA. |
| XXXVII | 22 | `tab:supp-part3-g4-factorial` | G4 COMPONENT LEAVE-ONE-OUT AND PAIRWISE FACTORIAL ABLATIONS. |
| XXXVIII | 23 | `tab:supp-part3-g4-baselines` | G4 SIMPLE PEAK-ONLY MEMORY BASELINES (4.57.1). |
| XXXIX | 23 | `tab:supp-part3-g4-misses` | G4 FULL-MODEL STAGE MISSES AND STAGE RESIDUAL DECOMPOSITION (ALL EIGHT 1B/16K/all CELLS). |
| XL | 23 | `tab:supp-part3-g4-residual` | G4 FULL-MODEL PREFILL RESIDUALS (ALL ARM). |
| XLI | 23 | `tab:supp-part3-g4-mask` | G4 QUANTITATIVE 16K MASK-TERM COMPARISON (ALL ARM). |
| XLII | 24 | `tab:supp-part3-g4-round2` | ROUND-2 G4 INTERCEPT SENSITIVITY AND C2/G4 STAGE-GAP DIAGNOSTICS. |
| XLIII | 24–25 | `tab:supp-part3-g4-ledger` | COMPLETE 128-CELL CALIBRATED G4 LEDGER (PEAK MIB AND WINNING STAGE). |
| XLIV | 26 | `tab:supp-gpu-p1` | P1 ALLOCATOR PEAK SIZE SIGNATURES, FIVE ALL-ARM CELLS. |
| XLV | 26 | `tab:supp-gpu-rescore` | POST-HOC THREE-MASK ATTENTION RESCORE, ALL 128 G4 AND 26 RETROSPECTIVE CELLS. |
| XLVI | 27 | `tab:supp-gpu-p2` | P2 ROTARY GROWTH: FIXED-LENGTH TIMING CONTRAST, 322 VERSUS 326 S. |
| XLVII | 27 | `tab:supp-gpu-p3` | P3 COLD-LOAD ROTARY AUDIT AND CLEAN RETRY LEDGER. |
| XLVIII | 27 | `tab:supp-gpu-p4` | P4 MULTI-CLIP 7B/4K ALTERNATING-ORDER TIMING. |
| XLIX | 27 | `tab:supp-gpu-p4-pairs` | P4 COMPLETE INDIVIDUAL TIMING-PAIR DELTAS. |

[HYPOTHESIS] Independent P1 prospective validation, historical rotary guard cause and allocator-safe deployment certification remain open. Full 2,495-prompt local tokenization awaits the pinned tokenizer. Next gate: Commit 31 main integration using the final label map, then Commit 32 token-length inventory.
