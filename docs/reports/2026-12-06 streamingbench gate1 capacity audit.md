# Revised StreamingBench Gate 1 capacity audit

**6 December 2026 · Direction B**

## Evidence integrity

[VERIFIED] The supplied `streamingbench-gate1-4080-20261206T131226569754Z.zip` passed CRC verification and has SHA-256 `8f608801293aff25b6dfb1b600dadca5423224c17a23f73f2ffa1e949919b96a`. The executed notebook cells, embedded worker, and cohort match the maintained files. The protocol identifies the pinned code commit `0caa1c14c3e49ab74989ee3adbcd67980d5c1953`, the pinned model snapshot `74dd0bf867a4cda7950c17663794267c60cf4b40`, RTX 4080 SUPER, NVIDIA driver 595.71.05, PyTorch 2.10.0+cu128, CUDA 12.8, and an FP16 model. All three arms share the 16-frame visual prefill with one vocabulary logits row. [Runner](../../scripts/run_streaming_gate1.py) · [Frozen cohort](../../results/gate1_preflight/candidate_cohort.json) · [Evidence ZIP](../../evidence/archives/streamingbench-gate1-4080-20261206T131226569754Z.zip) · [Executed notebook](../../notebooks/executed/2026-12-06_hermes-streamingbench-gate1-4080.ipynb)

[VERIFIED] Revalidated all 180 clip–arm artifacts, including the question keys, scoring, chronological chunk boundaries, 24 per-layer physical KV lengths, visual token widths, timings, and peak counters. All arms replayed 302 questions, out of which 60 predetermined focal questions were scored for the primary comparison. The saved focal CSV reproduced byte for byte and the summary reproduced exactly. The same-session FIFO 4K choices matched the archive on all 60 focal questions and 300/302 replay questions. The same-session FIFO 4K results are the primary reference.

## Focal accuracy and systems measurements

| Stratum | FIFO 4K | FIFO 784 | HERMES 784 |
| --- | ---: | ---: | ---: |
| Episodic Memory | 21/30 (70.0%) | 17/30 (56.7%) | 18/30 (60.0%) |
| Working Memory | 19/30 (63.3%) | 21/30 (70.0%) | 21/30 (70.0%) |
| Total | 40/60 (66.7%) | 38/60 (63.3%) | 39/60 (65.0%) |

[VERIFIED] Each row below uses same-question scores. Wins and losses count correctness changes in the direction shown. Systems differences are paired medians across the corresponding 30 distinct clips. Peaks cover the warmed GPU replay from prompt through the final answer. CPU decode and staging are outside the measured interval.

| Stratum | Comparison | Accuracy delta (pp) | Wins / losses | Exact McNemar p | TTFT (ms) | Answer latency (ms) | Peak allocated (MiB) | Peak reserved (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Episodic | FIFO 784 − FIFO 4K | −13.33 | 0 / 4 | .125 | −34.66 | −17.47 | −38.27 | −84 |
| Episodic | HERMES 784 − FIFO 4K | −10.00 | 0 / 3 | .250 | +248.10 | +229.94 | −38.19 | −78 |
| Episodic | HERMES 784 − FIFO 784 | +3.33 | 1 / 0 | 1.000 | +280.26 | +258.68 | +0.08 | +6 |
| Working | FIFO 784 − FIFO 4K | +6.67 | 3 / 1 | .625 | −53.09 | −53.32 | −38.27 | −89 |
| Working | HERMES 784 − FIFO 4K | +6.67 | 3 / 1 | .625 | +201.37 | +211.60 | −38.19 | −82 |
| Working | HERMES 784 − FIFO 784 | 0.00 | 0 / 0 | 1.000 | +316.70 | +307.15 | +0.08 | +6 |

[VERIFIED] FIFO 784 peak allocated VRAM had a 60-clip median of 2,837.93 MiB versus 2,876.20 MiB for FIFO 4K. The 38.27 MiB paired reduction is about 1.33% of the 4K median. HERMES 784 was slower to first token than FIFO 784 on 55/60 focal questions. The four Episodic losses for FIFO 784 were `sample_468_q0`, `sample_379_q1`, `sample_216_q3`, and `sample_230_q3`. HERMES 784 recovered only `sample_230_q3`.

## Interpretation

[HYPOTHESIS] Shrinking the cache to 784 slots produced an Episodic-specific loss pattern on these clips. Four discordant pairs leave the strength and generalizability of that pattern unresolved. The FIFO Episodic percentile-bootstrap interval excludes zero, but the observed pairs contain zero wins. Resampling these pairs cannot generate an unobserved win, so the interval should be treated descriptively. The exact paired test gives p = .125. The Working Memory result and the matched-budget policy comparison also leave equivalence unresolved.

[HYPOTHESIS] These results justify inspecting what evidence the four focal questions required and whether the FIFO 784 cache could have retained it. The labels and question times alone cannot establish evidence age or attribute the errors to eviction. The measured memory saving of 784 slots is small against the optimized full-stream reference. The original Gate 0 archival parity incident remains part of the provenance record.
