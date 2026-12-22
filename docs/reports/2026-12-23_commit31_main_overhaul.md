# Commit 31 — Round-2 main manuscript and figure audit

## Evidence and presentation

[VERIFIED] The main manuscript integrates the Round-2 audit and the Commit 30 supplementary page map. The primary analytical model sets $\Gamma=0$ and retains persistent rotary growth. C2 reaches 67/72 with 6.92 MiB median absolute error. The locked half-billion aggregate median is 4.85 MiB for the primary model and 5.66 MiB for the historical model. Uniform cutoffs reach 64/72 in the primary analysis and tie the historical model at 65/72. Prospective G4 Full reaches 120/128 with 84.79 MiB median error. The post-hoc P1 adjustment reaches 128/128. Screening distinguishes the paired usable-capacity result of 66.7% precision and 100% recall from the distinct-configuration aggregate.

[VERIFIED] The figure builder regenerates the five main vector figures from the checked-in locks. The figures show the six lifecycle stages, measured crossover annotations, per-scale error bands and within-bin baselines, allocator allocations and reservations, and G4 coverage by configuration. All five were inspected in color and grayscale, and all 11 manuscript pages were inspected at 220 dpi.

## PDF gates

| Check | Verified result |
| --- | --- |
| Build | `pdflatex`, `bibtex`, then two `pdflatex` passes |
| Main manuscript and abstract | 11 pages, 195 words, zero abbreviations, citations, equations or table references in the abstract |
| Compiler and PDF checks | Zero LaTeX/BibTeX warnings, overfull boxes, unresolved citation or reference placeholders, and Type 3 fonts |
| ORCIDs and bibliography | Three clickable ORCID links, all 39 reference numbers preserved |
| Float placement | No floats after the conclusion or within the references |
| Table captions | 11/11 above their headers, minimum gap 7.19 pt |
| Figure captions and fonts | 5/5 below the figures, minimum gap 5.39 pt. All five figure PDFs are 7.16 inches wide with minimum native type of 9.0 pt |
| Supplementary links | All 39 table-reference groups checked against the 49-table Commit 30 map. All 65 external PDF links checked |
| Biography layout | All three 72 × 90 pt portrait placeholders fit on page 11 with 344.21 pt clearance. Without portraits, consecutive biography starts are 56.19 and 20.32 pt apart |
| Immutable inputs | Supplementary PDF byte-identical to Commit 30. All seven `--check` commands passed. `FROZEN_DIFF_COUNT = 0` |

The verification commands were `python -B paper/paper_tcsvt/scripts/build_tcsvt_assets.py --main-figures-only` and the `--check` commands for `scripts/lock_paper_numbers.py`, `build_tcsvt_lock.py`, `build_tcsvt_values.py`, `build_part3_lock.py`, `build_audit_closure.py`, `build_gpu_closure_lock.py`, and `build_audit_round2_lock.py`. The PDF coordinate audit used PyMuPDF.

[HYPOTHESIS] The historical rotary guard cause and allocator-safe fit remain open. P1 requires independent prospective confirmation. The next gate is the Commit 32 prompt-length inventory using the pinned tokenizer.
