# Neurocomputing Stage 2C draft audit

12 December 2026

[VERIFIED] The MiKTeX sequence `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` produced a 25-page proof. TeXcount reports 3,292 words of body prose from the Introduction through the Conclusion, excluding headings, captions, and backmatter. The final build has zero LaTeX errors, LaTeX and BibTeX warnings, undefined citations and references, and overfull hboxes above 2 pt. All 34 bibliography keys are cited in their order of first appearance. The two formerly uncited works, the Qwen2 report and ReKV, now support the corresponding architecture and retrieval statements in Related Work. [Manuscript](../../paper/main.tex) · [References](../../paper/references.bib)

## Reverse outline and evidence

| Section | Argument | Verified source |
|---|---|---|
| 6.1 | Define the held-out cohorts, instrumentation, and linked retry. Disclose the initial rotary-table guard rejection and preserve the original lean peak. | `merged.runtime`, `merged.sweep`, `merged.parity`, archive digests under `sources`, and the merged audit |
| 6.2 | Anchor ablation moves the peak from chunk prefill to the tower. Compare the sharing and combined allocated reductions against their registered ranges and report all frozen offsets. | `merged.anchors`, `merged.calibration_offsets_mib`, `rope_preregistration`; Table 2 and Figure 3 |
| 6.3 | Test the frozen peak and stage forecasts across the selected regimes. Separate scored results from the native capacity control and explain the near-cancellation for the single cell where naive is closer. | `merged.sweep`, `merged.scored_summary`, `merged.all_summary`, `gate_limits`; Table 3 and Figure 4 |
| 6.4 | Show how allocated and reserved peaks straddle capacity reference lines. Report exact answers, greedy tokens, tensor hashes, and KV/RoPE traces for the held-out parity cohort. | `merged.capacity_boundaries`, `merged.parity`; Table 4 |
| 6.5 | Report supporting memory and parity controls. State the order-specific capture latency result within its measurement scope. | `gate0_logits`, `gate0_capture`, `latency_host`; Table 5 |
| 7 | Explain how stage forecasts guide pre-replay memory planning and why device fit requires headroom. Bound the claims to the family, replay path, hardware, and clip coverage. | Table 4, the isolated preflight, the capture controls, and the evaluation design |
| 8 | Summarize the prospective forecast and exact-parity stack within the observed scope. Provide the reproducibility links and author declaration stubs. | `merged.all_summary`, `merged.anchors`, `merged.parity`, and `sources` |

[VERIFIED] All 76 distinct `StudyValue` keys used by the batch resolve in the generated include. Both `python -B scripts/lock_paper_numbers.py --check` and `python -B paper/scripts/build_assets.py --check` passed. The frozen runtime, evidence archives, and calibration paths match the experiment tag. [Study values](../../paper/study_values.tex) · [Numbers lock](../../paper/numbers_lock.json) · [Merged audit](<2026-12-11 streaming memory final merged audit.md>)

[HYPOTHESIS] The strongest supported transfer claim is across the evaluated configurations within one model family. Reserved-memory prediction and latency equivalence remain open. The declarations, actual author information and Vitae, and the Zenodo DOI require author input. The next gate is review of the complete draft before Stage 3 polishing.
