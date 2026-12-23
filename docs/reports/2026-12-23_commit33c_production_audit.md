# Commit 33c — Table and analytical crossover audit

[VERIFIED] Table VIII renders the corrected OOM footnote. Table XI remains on main page 9 and its M3 rows reproduce the existing lock via generated macros. Full raw and calibrated hits are 7/12 and 8/12, with 58.27 and 23.19 MiB median absolute errors. P1 raw and calibrated hits are 11/12 and 12/12, with 20.83 and 13.39 MiB median absolute errors. The stage-only budget rule yields 12/12.

[VERIFIED] The CPU-only figure builder scans each integer budget from 3,000 to 17,000 for six chunk sizes and two front-ends using the locked Eq. (S10) replay. All 12 combinations show one transition from vision to chunk prefill. The overlay reproduces all 12 measured M3 winners and the 13.39 MiB calibrated median error. The figure and caption appear on supplementary page 29, inside S7. The PDF is vector with an embedded TrueType font. The caption identifies the crossover locations as analytical predictions and notes that contours interpolate between sampled chunk sizes.

| Gate | Verified result |
| --- | --- |
| Full LaTeX/BibTeX builds | 11 main and 32 supplementary pages. No warnings, overfull boxes, unresolved references, or Type 3 fonts |
| Main abstract and portraits | 192 words and 344.21 pt clearance with three portrait placeholders on page 11 |
| Main table body type | I, II, IV, VI, VII, X and XI at nominal 8 pt (7.97 measured). III, V, VIII and IX at nominal 7 pt (6.97 measured) for width or pagination |
| Supplementary table body type | 53 of 54 bodies at 8 pt. Table III remains 7 pt for vertical fit |
| Captions, links and back matter | All 67 table-caption placements, seven figure captions, 71 cross-PDF links and six ORCIDs verified. References [1]–[7] alone on the final supplementary page |
| Evidence locks | Eight checks passed, `FROZEN_DIFF_COUNT = 0`. Zero GPU runs |

[VERIFIED] Inspected main pages 2, 3, 6, 8, 9, 11, supplementary page 1, and the new vector figure in color and grayscale. Removed temporary PNGs.

[HYPOTHESIS] The modeled crossover locations between the measured M3 budgets and the unmeasured chunk sizes await direct measurement. The next gate is coauthor review and release approval.
