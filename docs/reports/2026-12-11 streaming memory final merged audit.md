# Streaming OneVision final merged audit

11 December 2026

## 1. Completion archive and provenance integrity

[VERIFIED] The 172-entry completion ZIP passed CRC, and its SHA-256, `09d3a14de672482281c404a57fe9c8ba9f23a66cccefb24fa49b08be2d1be0f5`, matches the receipt. The original 272-entry ZIP also passed CRC. Its independently recomputed SHA-256, `b456f90e26e19d0424e2df67b1bb9d5dd6f28301c208dd9034f2bb6791bc9f16`, matches the parent link in both the continuation manifest and the receipt. All 40 parent and 39 continuation worker receipts match the corresponding output bytes. [Completion ZIP](../../evidence/archives/streaming-memory-completion-32g-2026-12-11/completion_run.zip) · [Linked receipt](../../evidence/archives/streaming-memory-completion-32g-2026-12-11/completion_archive.json) · [Parent ZIP](../../evidence/archives/streaming-memory-32g-2026-12-11/run.zip)

[VERIFIED] The parent records runtime commit `8cf54ff3cfd58f7166e1e4a5db3bdd74803d117c`. The continuation's ten runtime hashes and its completion-driver hash match the Git blobs at `ced7703553fef958a0b31e3092c86988e604db4a`. The continuation archive records file hashes without a separate Git HEAD field. Hardware and software records match across the probe, continuation hardware check and every successful worker: **NVIDIA GeForce RTX 4080 SUPER**, **32,230.8125 MiB visible to PyTorch**, driver **595.71.05**, PyTorch **2.10.0+cu128**, PyTorch CUDA **12.8**, Transformers **4.45.0.dev0**. The parent and continuation calibration files are byte-identical, with SHA-256 `3cd9b030e47adc735e05ee0dbb6ac81d3c276c09f9d3cb13da0bd43b42807952`. The preparation manifest also matches the original session hash. The saved continuation elapsed time was **2,215.102 s (36m 55.10s) before packaging**, leaving **23m 04.90s** of the 60-minute budget. The packager returned a verified receipt under its remaining-time timeout. The exact packaging-inclusive elapsed time and time of GPU shutdown were not logged.

## 2. Step 1 — 7B/50K/All attribution retry

[VERIFIED] The retry passed. **QA decode** was the observed winner, matching the frozen prediction. Its stage peak and the archived lean peak both equal **24,353.2817 MiB allocated**, with **27,272 MiB reserved**. All five greedy token sequences and answer choices match the archived lean worker. The tensor hash and complete cache/RoPE traces match exactly. Scoring retains the archived lean peak. The original failed attribution log remains in the merged evidence.

## 3. Step 2 — Merged 16-cell sweep

[VERIFIED] **7B/50K/Native completed lean and attribution.** Both measured **25,052.5313 MiB allocated / 26,292 MiB reserved**. Its frozen prediction was **25,023.3803 MiB**, an absolute error of **29.1510 MiB (0.1164%)**. **QA decode** won as predicted. Allocated and reserved peaks exceeded 24,576 MiB by **476.53** and **1,716 MiB**, respectively. This cell remains a capacity control outside the numeric kill gate.

[VERIFIED] All 16 frozen forecasts were recomputed with the archived offsets and matched the saved forecasts. The 16 observed winning stages were independently derived from saved attribution peaks. The 15 scored cells cover the full predicted-fit gate population, including the completed 7B/50K/All lean result. All held-out memory cells use sample 245.

| Scope | Correct winning stage | Staged error median / max (MiB) | Naive error median / max (MiB) | Max relative error |
|---|---:|---:|---:|---:|
| All completed cells | **16/16** | **26.56 / 63.88** | **959.11 / 6,031.02** | **1.1595%** |
| Registered numeric gate | **15/15** | **23.98 / 63.88** | **771.31 / 5,331.78** | **1.1595%** |

| Capacity checkpoint | Allocated MiB | Reserved MiB | Below 16,384 MiB alloc / res | Below 24,576 MiB alloc / res |
|---|---:|---:|---|---|
| 7B/784/All | 16,125.74 | 16,744 | Yes / No | Yes / Yes |
| 7B/50K/All | 24,353.28 | 27,272 | No / No | Yes / No |
| 7B/50K/Native | 25,052.53 | 26,292 | No / No | No / No |

[VERIFIED] Correct handoffs include 0.5B native chunk prefill to full-stack vision at low budgets, and full-stack QA decode at longer contexts. 7B/All shifts from chunk prefill at 784/4K to QA decode at 16K/50K. The 24 GiB columns compare allocated and reserved memory measured on the 32 GiB device.

[HYPOTHESIS] A measured reserved footprint above 24 GiB signals capacity risk on a nominal 24 GiB GPU. It does not establish that GPU's actual outcome.

## 4. Step 3 — Held-out 4K exact parity

[VERIFIED] Compared the raw native and full-stack lean records for clips **245, 255, 228, 111, 227, 127, 193, 408, 16 and 415**. Sample 245 used four verified parent receipts; the other nine used 36 continuation workers. The 50 distinct questions were evaluated on both backbones.

| Backbone | Greedy tokens | Answer choices | Mismatches |
|---|---:|---:|---|
| 0.5B | 50/50 | 50/50 | None |
| 7B | 50/50 | 50/50 | None |
| **Total model-question pairs** | **100/100** | **100/100** | **None** |

[VERIFIED] The paired cache/RoPE traces and saved tensor hashes also match on all 20 model-and-clip comparisons.

## 5. Final binary kill-criteria verdict

- **(a) PASS [VERIFIED].** All **15/15** scored cells are within **both 300 MiB and 5%** allocated-peak error.
- **(b) PASS [VERIFIED].** The frozen predictor beats naive on median and maximum absolute errors and identifies **16/16** winning stages across all completed cells.
- **(c) PASS [VERIFIED].** **100/100** held-out greedy-token and **100/100** answer-choice matches across both backbones.

**PASS [VERIFIED] — freeze the experiments and move directly to Neurocomputing manuscript drafting and figure generation.** Keep the original stopped session and successful continuation distinct in the study record. Scope the memory sweep to the held-out configurations on sample 245 and the parity result to the 10 recorded clips. No additional GPU work, equation changes, or calibration fitting were performed during the audit.
