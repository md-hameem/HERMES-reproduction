# Commit 20 — Part 3 tables and TCSVT figure audit

21 December 2026 · Step 3C-1 · exp/path-c-v3

## [VERIFIED] Deterministic assets

- The values generator reads the two TCSVT locks. The 13,538-byte existing macro prefix is preserved exactly in the canonical Git representation. 133 new PartThree commands are appended. The complete output is 20,202 bytes.
- The assets generator invokes the Part 3 booktabs generator. A temporary-directory invocation of write_tables reproduced all five new fragments byte-for-byte. Captions precede headers, and the tables use editable LaTeX, math-mode signed numbers and no cell shading or vertical rules.
- The main fragments are tab_part3_cpu_g1_g3.tex and tab_part3_g4_ablation.tex. The supplementary fragments are supp_tab_part3_provenance.tex, supp_tab_part3_30_g1_g2_g3.tex and supp_tab_part3_g4_full.tex.
- The five fragments compile together under IEEEtran in an isolated eight-page harness with no unresolved references, overfull boxes or LaTeX warnings.

## [VERIFIED] Final figure QA

All six final PDFs were rasterized at 250 dpi in color and grayscale. Each of the 12 images was inspected for text readability, clipping, overlap and encoding separability. The temporary PNGs were removed after the audit.

| Figure | Width (in) | Height (in) | Minimum ordinary (pt) | Type 3 | Out-of-page text | Collision finds (fail/warn) |
|---|---:|---:|---:|---:|---:|---:|
| fig1_lifecycle_overview.pdf | 7.16 | 3.02 | 9.00 | 0 | 0 | 0/0 |
| fig2_stage_crossover_mitigations.pdf | 7.16 | 3.07 | 9.00 | 0 | 0 | 0/0 |
| fig3_c2_generalization.pdf | 7.16 | 3.12 | 9.00 | 0 | 0 | 0/0 |
| fig4_c3_oom_allocator.pdf | 7.16 | 2.82 | 9.00 | 0 | 0 | 0/0 |
| fig5_c1_c4_runtime_arch.pdf | 7.16 | 2.90 | 9.00 | 0 | 0 | 0/0 |
| supp_fig1_hermes_preflight.pdf | 3.50 | 3.00 | 9.00 | 0 | 0 | 0/0 |

Every figure embeds ArialMT and Arial-BoldMT using TrueType/CID fonts (pdf.fonttype=42). The standalone text audits passed the 8 pt threshold. The minimum actual Arial span after manuscript scaling measured 8.257 pt in main and 8.615 pt in supplementary. No reduced-size subscript or superscript spans are used in the figures.

| Figure | Visual inspection result |
|---|---|
| 1 | Six stage labels, widened bidirectional state arrows, distinguish 6V(q−1) saved from 2Vn live, readable grayscale border styles. |
| 2 | Two distinct brackets and labeled endpoints outside the axes, separated legend, line and marker encodings. |
| 3 | All 72 cells retained, hollow misses separated, panel (c) annotations below the marks, overall oracle explicitly named. |
| 4 | OOM glyphs reproduced in legend, horizontal categorical offsets separate default and expandable crosses, absolute GiB axis, note above the data. |
| 5 | All 26 C1/C4 paired errors at ordinal x positions with zero measured-value jitter. Panel (b) now shows six prospective G4 calibrated ablations, including legacy 61.7% / 793.79 MiB, full 93.8% / 84.79 MiB and cache-only 100% / 178.91 MiB. |
| Supplement 1 | Wider single-column canvas, both retained payloads and KV growth labeled, hatching distinct in grayscale. |

### Panel alignment

Render-time alignment checks passed for all four multi-axes plots. The bottom/top coordinates below are PDF points from the lower-left origin. Different panel widths in Figures 3–5 accommodate the distinct panel data and labels. Their width checks were explicitly exempted; vertical alignment remained checked.

| Figure | Panel bounds (x0, y0, x1, y1 in pt) | Findings |
|---|---|---|
| fig2_stage_crossover_mitigations | a: (46.40, 33.16, 247.88, 150.31); b: (306.31, 33.16, 507.79, 150.31) | PASS, 0 exemptions |
| fig3_c2_generalization | a: (42.79, 62.90, 188.10, 168.48); b: (238.96, 62.90, 356.25, 168.48); c: (407.11, 62.90, 507.79, 168.48) | PASS, 1 exemptions |
| fig4_c3_oom_allocator | a: (46.40, 40.61, 263.75, 134.01); b: (320.41, 40.61, 507.79, 134.01) | PASS, 1 exemptions |
| fig5_c1_c4_runtime_arch | a: (46.40, 52.20, 255.18, 158.69); b: (338.70, 52.20, 503.15, 158.69) | PASS, 1 exemptions |

Source preflight parsed all figure scripts. Its single-file static checker reported missing local rcParams and alignment calls because these are centralized in the shared style module and external render-time QA, plus missing persistent SVG/raster exports. The requested deliverables are PDF figures and disposable raster previews. The output-level font, collision and alignment checks above verified the corresponding properties directly.

## [VERIFIED] Build and lock gates

| Gate | Result |
|---|---|
| python -B paper/paper_tcsvt/scripts/build_part3_lock.py --check | PASS |
| python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check | PASS |
| python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check | PASS |
| python -B scripts/lock_paper_numbers.py --check | PASS |
| Main isolated pdflatex, bibtex, pdflatex twice | 11 pages, [39] present, zero [?]/??, zero Type 3, zero LaTeX overfull boxes/warnings, zero BibTeX warnings |
| Supplement isolated pdflatex three times | 10 pages, zero [?]/??, zero Type 3, zero LaTeX overfull boxes/warnings |
| Part 3 table IEEEtran harness | 8 pages, zero unresolved references, Type 3 fonts or overfull boxes/warnings |
| Frozen baseline and protected inputs | FROZEN_DIFF_COUNT = 0 |

The manuscript builds use temporary copies and the committed ORCID asset. Existing source manuscripts and PDFs remain at the Commit 19 versions. The pre-existing local ORCID change and transport bundles remain outside this commit.

## [HYPOTHESIS] Open findings and next gate

The 50K modern prefill residual and 1B/16K/all stage misses remain as recorded in the [Part 3 audit](2026-12-21_part3_full_audit.md). No model or evidence changes were made. Step 3C-2 should insert the five new tables, cite the new values macros and reconcile manuscript captions with the revised figure encodings, especially Figure 2's brackets and Figure 5's prospective panel. Rebuild the submission PDFs at that gate.
