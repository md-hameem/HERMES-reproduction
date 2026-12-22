# Commit 27 — Main manuscript four-audit closure (2026-12-22)

## Scope and verified outcomes

[VERIFIED] Integrated the CPU-only closure into the main IEEE TCSVT manuscript. All analytical and prospective prediction inputs, archived runs, four numerical locks, the audit closure lock, and the Neurocomputing baseline are preserved. No new GPU experiments were performed.

- Revised abstract (192 words), FIFO/known-schedule scope, per-scale accuracy, exact causal boundaries, runtime-specific Algorithm 1, and explicit model geometry/byte origins. The 13-step stable-capacity early-EOS values are approximate and the 14-step EOS-included case has a larger conditional bound. The 72-cell replay leaves maxima unchanged.
- Corrected the retrospective schedule comparisons, clip-level versus cell-level inference, post-hoc Gamma suppression, allocator precision/recall, and the development-trace versus frozen prospective vision intercept. The 57.80 MiB fragmentation span is the difference of displayed endpoints (exact 57.805664 MiB).
- Modern full correction has 120/128 stage hits (15/16 distinct) and 84.79 MiB calibrated MedAE. Cache-only and full-minus-vision achieve 128/128 despite larger median errors. The quantitative mask diagnostic remains post hoc and the 50K prefill residual remains unresolved.
- Regenerated main tables from existing locks (including the main-only writer in build_part3_tables.py). All supplementary table fragments regenerate identically to Commit 26. Updated figure sources 1–4 and regenerated the five PDF figures. Figure 5 already had the correct hatching.
- Standardized IEEE bibliography styling without changing 39 citation identifiers. Ref. 7 pages 6324–6332 verified. Ref. 39 uses the exact two-author Zenodo title and DOI with three-author release pending. [Zenodo DOI](https://doi.org/10.5281/zenodo.25161133). The verified Capuchin metadata was reviewed; no new bibliography key was inserted.
- Four supplementary typography checks pass in source and PDF: page 8 real minus glyph, Table XI two Wilson intervals, Table XVIII 59/72, and Table XXXIX adjacent gap fields.

## Build and PDF gates

| Gate | Main | Supplement |
|---|---:|---:|
| Pages | 11 | 22 |
| LaTeX/BibTeX warnings | 0 | 0 |
| Maximum overfull | 0.00 pt | 0.00 pt |
| Type 3 fonts | 0 | 0 |
| Clickable ORCID links | 3 | 3 |
| Caption/header checks | 11/11 | 41/41 |
| Minimum caption/header blank gap | 6.69 pt | 9.18 pt |
| Bibliography entries | 39 | 7 |
| Unresolved citations or references | 0 | 0 |
| Abstract word count | 192 | — |
| Abstract uppercase acronyms, citation/equation tokens | 0 | — |
| Supplement references final page | — | 22 |
| Old body labels / deterministic sign-test p-value | 0 | — |
| Portrait-test page and clearance | 11, 127.69 pt | — |

[VERIFIED] Both documents built with pdflatex, bibtex, and two final pdflatex passes in an isolated directory using the tracked ORCID asset. Portrait test uses the full main.bbl and three 72 × 90 pt placeholders, with final portrait bottom 620.11 pt against the 747.80 pt body boundary. All 11 main pages and four specified supplementary pages were visually inspected, including the portrait test. The standalone figures were inspected in color and grayscale; no clipping or Type 3 fonts.

| Figure | Width (in) | Minimum standalone font (pt) | Minimum effective manuscript font (pt) |
|---|---:|---:|---:|
| 1 | 7.16 | 8.75 | 8.03 |
| 2 | 7.16 | 9.00 | 8.26 |
| 3 | 7.16 | 9.00 | 8.26 |
| 4 | 7.16 | 9.00 | 8.26 |
| 5 | 7.16 | 9.00 | 8.26 |

## Actual main table caption coordinates

| Table | Page | Caption y0 (pt) | Header y0 (pt) | Gap (pt) |
|---|---:|---:|---:|---:|
| I | 3 | 67.36 | 83.16 | 7.83 |
| II | 3 | 180.25 | 195.91 | 7.68 |
| III | 4 | 66.95 | 83.48 | 8.15 |
| IV | 5 | 308.58 | 332.39 | 6.69 |
| V | 6 | 67.36 | 83.32 | 7.99 |
| VI | 6 | 200.82 | 226.32 | 8.15 |
| VII | 8 | 298.11 | 323.04 | 8.0 |
| VIII | 9 | 67.18 | 83.56 | 8.23 |
| IX | 9 | 257.53 | 272.34 | 6.85 |
| X | 9 | 406.28 | 422.81 | 8.15 |
| XI | 9 | 526.48 | 541.29 | 6.85 |

## Main-to-supplement reference inventory

[VERIFIED] All 31 explicit table and section reference occurrences were checked against the actual compiled label/page map. Supplementary Table XII continues on page 10. Supplementary Fig. 1 is on page 5; S1 equations S6–S9 are the modern-runtime definitions. The map from Commit 26 is unchanged.

| Reference occurrence | Compiled target page(s) |
|---|---|
| Supplementary Table V | V: 6 |
| Supplementary Table IV | IV: 5 |
| Supplementary Tables I–II | I: 3, II: 3 |
| Supplementary Table XVIII | XVIII: 12 |
| Supplementary Tables I–II | I: 3, II: 3 |
| Supplementary Table XIX | XIX: 13 |
| Supplementary Table III | III: 4 |
| Supplementary Tables XV, XXVIII, XXXII | XV: 11, XXVIII: 16, XXXII: 17 |
| Supplementary Table V | V: 6 |
| Supplementary Table X | X: 7 |
| Supplementary Table XI | XI: 9 |
| Supplementary Tables XI–XII | XI: 9, XII: 9 |
| Supplementary Table XX | XX: 13 |
| Supplementary Table XVIII | XVIII: 12 |
| Supplementary Tables XVI–XVII | XVI: 12, XVII: 12 |
| Supplementary Table XIII | XIII: 11 |
| Supplementary Table XIX | XIX: 13 |
| Supplementary Tables XXI–XXII | XXI: 14, XXII: 15 |
| Supplementary Table XXI | XXI: 14 |
| Supplementary Tables XXIII–XXVIII | XXIII: 15, XXIV: 15, XXV: 16, XXVI: 16, XXVII: 16, XXVIII: 16 |
| Supplementary Tables XXIX–XXXII | XXIX: 17, XXX: 17, XXXI: 17, XXXII: 17 |
| Supplementary Table XIV | XIV: 11 |
| Supplementary Section S1, Table XXXIII | XXXIII: 18 |
| Supplementary Tables XXXIV–XXXVIII | XXXIV: 18, XXXV: 19, XXXVI: 20, XXXVII: 20, XXXVIII: 21 |
| Supplementary Tables XXXIX–XLI | XXXIX: 21, XL: 21, XLI: 21 |
| Supplementary Tables III, XXI | III: 4, XXI: 14 |
| Supplementary Section S3 | S3: 4 |
| Supplementary Section S1 | S1: 1 |
| Supplementary Section S1 | S1: 1 |
| Supplementary Sections S2–S5 | S2: 3, S5: 14 |
| Supplementary Section S1 | S1: 1 |

## Lock and provenance gates

[VERIFIED] All five verification commands completed successfully.

- `python -B scripts/lock_paper_numbers.py --check`
- `python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`
- `python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check`
- `python -B paper/paper_tcsvt/scripts/build_part3_lock.py --check`
- `python -B paper/paper_tcsvt/scripts/build_audit_closure.py --check`

[VERIFIED] FROZEN_DIFF_COUNT = 0 on the staged commit scope. The pre-existing local ORCID modification and untracked transport files are excluded.

## Remaining scientific and submission gates

[HYPOTHESIS] The 4.57.1 long-cache residual mechanism and unexplained rotary guards remain open; the retrospective schedule-free envelope does not establish safe fit. Historical retrospective InternVL3 resolved snapshot/configuration and full-population token lengths are unavailable. Co-author review, author portraits, approval of the three-author release, and submission remain pending.
