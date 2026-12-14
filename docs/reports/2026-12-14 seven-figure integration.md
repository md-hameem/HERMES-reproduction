# Seven-figure manuscript integration

14 December 2026 · Local review on main · Source revision efe92d0e01616480864774ac32cff49a64017e05

## Schedule audit

[VERIFIED] [The asset builder](../../paper/scripts/build_assets.py) reads the prepared schedules, the frozen model and the archived calibration with SHA-256 3cd9b030e47adc735e05ee0dbb6ac81d3c276c09f9d3cb13da0bd43b42807952. Figure 3(b) evaluates both schedules on every integer from 10,000 through 21,000. The editable SVG has two paths with 11,000 line segments each. Path simplification is disabled. The measured markers come from the separate attribution results in the numbers lock.

[VERIFIED] The forecast margin is QA decode minus chunk prefill. At budgets 16,641, 16,642 and 16,643 on clip 227, it is −6.8563, +13.5376 and −6.8859 MiB. At the middle budget the full-chunk mask length including the extra position is 19,792, divisible by eight. The [forward envelope](../../scripts/streaming_memory_model.py#L109) then counts one mask instead of two. Chunk prefill falls below decode for one slot. The win recurs at 16,650. Dense vertical strokes show closely spaced changes, not uncertainty. The first budget with a positive margin through the rest of this scan is 18,908. Clip 408 first turns positive at 12,449 and stays positive from 12,453. The exact thresholds are model outputs, not measured crossover locations.

## Finished artwork

[VERIFIED] The [22-page proof](../../paper/submission_package/manuscript_preview.pdf) has the following dimensions after LaTeX scaling. PyMuPDF found the same number of nonempty Arial spans in each standalone figure and its typeset counterpart. Each uses embedded Arial with zero Type 3 fonts and zero raster images.

| Figure | Page | Width × height (mm) | Smallest type (pt) | Spans |
|---|---:|---:|---:|---:|
| 1 | 2 | 184.00 × 118.50 | 7.285 | 184 |
| 2 | 6 | 152.40 × 90.42 | 8.700 | 31 |
| 3 | 10 | 172.00 × 83.24 | 7.333 | 59 |
| 4 | 11 | 184.00 × 96.84 | 7.285 | 72 |
| 5 | 14 | 164.60 × 75.02 | 7.558 | 37 |
| 6 | 16 | 172.00 × 135.41 | 7.333 | 66 |
| 7 | 19 | 172.00 × 99.64 | 7.333 | 103 |

[VERIFIED] Figure 6 plots measured peaks horizontally and predictions vertically, including the diagonal in the inset. Figure 7 labels the fixed pair and places both smaller-model interval labels closer to their error bars. Inspection of rendered pages found no visible clipping, split captions or isolated paragraph lines on the figure pages. The two widest diagrams extend symmetrically beyond the text column within the page. An independent temporary Draw.io export matched both approved renders at 300 dpi. Only the README overview remains as a PNG preview.

## Verification

[VERIFIED] CPU-only commands from the repository root, each run with python -B, passed.

- paper/scripts/build_assets.py --check reproduced the five plots and verified the Draw.io pairs against the manifest.
- paper/scripts/build_submission_package.py compiled 21 flat files with zero LaTeX errors or warnings, BibTeX warnings, unresolved references or overfull boxes above 2 pt.
- paper/scripts/build_deposit.py rebuilt the local companion ZIP with the seven editable sources and diagram checksums. Its SHA-256 is aa80cfcc77a702ca7099d78e67e1867b8031b94bde65ca28665dec3458c068c9.
- paper/scripts/flight_check.py passed 11/11, including 35 references in citation order and all 265 study macros used.
- scripts/verify_artifact.py passed in the checkout and after scripts/prepare_offline.py in a fresh directory without a Git checkout, Git or Draw.io on PATH. The recorded CPU packages, Arial and TeX tools were available. CRC and case-insensitive filename uniqueness checks passed for all three package ZIPs.

[HYPOTHESIS] No technical blocker remains from these checks. Author approval of the revised layout and a decision on deposit versioning remain pending. No remote update or deposit publication was made.
