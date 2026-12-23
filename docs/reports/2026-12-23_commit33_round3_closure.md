# Commit 33 — Zero-GPU manuscript audit

[VERIFIED] The main paper distinguishes preregistered legacy C2 (65/72, 7.27 MiB MedAE) from the post-hoc Gamma-zero rescore (67/72, 6.92 MiB). The end-collapse contrast remains inconclusive. The three constant-stage or budget baselines are 112/128 for G4, 32/32 for M2, and 12/12 for the single-clip M3 sweep. M2 therefore tests peak magnitude on all-prefill cells. The calibrated median drops from 172.51 to 11.63 MiB, and the raw median from 214.39 to 10.72 MiB. All 16 OneVision raw P1 residuals are negative and all 16 calibrated residuals positive under reused offsets.

[VERIFIED] The locked G4 ablation attributes the eight misses to the vision term as a whole. The 18.90 MiB intercept has no empirical derivation in the archive. Replacing it with 9.125 MiB leaves the stage hit count at 120/128, while removing the vision term gives 128/128. M4 flags none of the eight modern runs, and target fit remains unverified.

[VERIFIED] Read-only checks reproduced transition MedAEs of 8.27 MiB under legacy Gamma and 8.73 MiB under Gamma zero. For the same 15 successful G3 probes the analytical mean errors are 17.32 and 16.85 MiB, respectively. G1 `time322-344` favors measured vision and the Gamma-zero predictor, while the legacy prediction favors chunk prefill. The unmatched saturated case retains its historical guard status. Factual relocation remains 63/72. References [10] and [14] and the printed TTFT expansion were preserved.

| Gate | Verified result |
| --- | --- |
| Full `pdflatex`, `bibtex`, then two `pdflatex` passes | 11 main pages and 30 supplementary pages, built in `paper/paper_tcsvt/` |
| Abstract and portraits | 192 words, one paragraph, zero abbreviations or citation/math/table pointers, 344.21 pt clearance with three portrait placeholders |
| Warnings and fonts | Zero LaTeX/BibTeX warnings, overfull boxes, unresolved references, and Type 3 fonts |
| Captions and cross-PDF links | 67 table placements, including two continuations, six figure placements, and 71 verified links |
| Back matter | Three ORCID links per PDF, no main floats after the conclusion or in references, and references [1]–[7] alone on the final supplementary page |
| Immutable evidence | All eight lock checks pass, `FROZEN_DIFF_COUNT = 0`, no GPU runs |

[VERIFIED] Figures 2–5 were regenerated and inspected in color and grayscale, along with all main pages and the modified supplementary pages. `[tbp]` placement reduces the supplement by one page without inserting a blank page before references. Some residual space remains around indivisible large tables. Temporary PNGs were removed.

[HYPOTHESIS] The exact coexistence of intra-operator temporaries and target-device memory fit remain operational uncertainties. Next gate is coauthor review and release approval.
