# Commit 32B — Final GPU evidence and manuscript audit

[VERIFIED] The final GPU ZIP has 64 members and 63 SHA-256-verified files, comprising 59 receipts, two derived result artifacts, and two protocol files. The remaining member is the internal digest manifest. The CRC and all hashes passed. The frozen protocol matches Commit 32A byte for byte.

| Module | Verified result |
| --- | --- |
| M1 | 2,495 prompt lengths, 175/175 exact comparisons, min/median/p95/max 42/61/114/160 |
| M2 | Full 28/32 with 172.51 MiB calibrated MedAE. P1 32/32 across all eight configurations, with 11.63 MiB calibrated MedAE and 30.76 MiB MaxAE |
| M3 | P1 12/12, 13.39 MiB calibrated MedAE and 23.53 MiB MaxAE. Vision wins at 4K and prefill at 16K |
| M4 | Two 16 GiB rescues. At 24 GiB, expandable segments save 4,104 and 3,592 MiB reserved. P1 absolute error across all passing runs spans 0.28–68.80 MiB |
| M5 | 10/10 exact greedy token and choice matches on Clip 245 at 16K |

[VERIFIED] M2 and M3 manuscript errors use attributed peaks. The lock also retains the lean-peak scores and checks them against every receipt. M2 both synthetic allocator peaks occur in scaled dot-product attention at layer 23. Both traces report false for exact peak observation and full tensor coexistence. The archive identifies the RTX 4080 host and third driver stack, 580.105.08.

[VERIFIED] A scoped Git attribute preserves LF byte identity for the final lock and extracted inventory on Windows checkouts.

[VERIFIED] Both PDFs passed the full LaTeX and BibTeX build. Main has 11 pages, an 181-word abstract and 344.21 pt clearance with three portrait placeholders. The supplement has 31 pages and references [1]–[7] alone on its final page. All 67 table-caption placements, including two supplement continuations, and all six figure-caption placements passed. All 70 cross-PDF links and 18 printed P4 timing rows passed. Both PDFs have three clickable ORCID links each and zero compiler warnings, overfull boxes, unresolved references or Type 3 fonts. All pages were visually inspected. All eight lock checks passed and `FROZEN_DIFF_COUNT = 0`.

[HYPOTHESIS] Intra-operator tensor coexistence at the exact allocator peak and target-device fit remain unverified. The next gate is coauthor review and approval of the three-author release.
