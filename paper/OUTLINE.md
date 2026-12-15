# Neurocomputing manuscript blueprint

## Locked title

Predicting Peak GPU Memory and Bottleneck Stages in Streaming LLaVA-OneVision Inference

## Abstract

<!-- numbers-lock:abstract:start -->
Cache budgets alone cannot isolate memory bottlenecks in streaming LLaVA-OneVision (0.5B/7B) inference under FIFO eviction and pinned Transformers 4.45.0.dev0 on a 32-gibibyte (GiB) GPU tier. Our schedule-aware tensor-lifetime model predicts peak allocated GPU memory and the bottleneck stage before replay for stage targeting and conservative capacity-exceedance screening. On 16 selected configurations of held-out clip 245 (7B at 16 frames per chunk only), raw zero-offset equations identified 16/16 stages with median and maximum absolute errors of 66.86 and 106.98 mebibytes (MiB). Optional 0.5B single-clip offsets preserved all winners and lowered error to 26.56 and 63.88 MiB while underestimating 7B allocation by 29.15 to 63.88 MiB, versus 959.11 and 6,031.02 MiB for weights plus cache and an offset and 1,911.14 and 8,610.66 MiB for a FakeTensor dry run. Across 14 transition-targeted configurations on 6 additional schedules, raw equations matched 13/14 stages (49.47 MiB median error) and frozen offsets resolved one 13.49 MiB near-tie to reach 14/14 (8.27 and 61.17 MiB, vs. 7/14 for a heuristic), capturing a fixed-configuration switch between clips 408 and 227 despite 3 cells with smaller leads than worst-case residuals. Three guarded controls reduced anchor allocation from 4,750.68 to 2,067.30 MiB (69.8% from an existing last-row logits API) and matched greedy tokens and choices in 100/100 4K comparisons across 10 clips (50 questions per backbone). Reserved memory crossed 16 and 24 GiB thresholds that allocated peaks did not, leaving safe-fit certification unvalidated.
<!-- numbers-lock:abstract:end -->

**Keywords** — Streaming video understanding, Vision-language models, GPU memory, Memory prediction, KV cache, Inference optimization.

## Submission constraints

**Format lock [VERIFIED].** Use American English and single-anonymized review. Retain a visible author block with contact placeholders and the repository link. The abstract is citation-free. The keywords use established terms and omit standalone conjunctions and prepositions.

**Type 1 positioning.** Lead with the analytical tensor-lifetime model for prospective peak and bottleneck-stage prediction in streaming neural-network inference. Treat the exact-parity optimizations as controlled interventions for validating the model's predicted stage handoffs.

**Section 4 notation rule.** Use bytes (B) in derivations and identify IEC units beside reported values. State the SI equivalents at first use. One mebibyte is 1 MiB = 2²⁰ bytes ≈ 1.049 MB. One gibibyte is 1 GiB = 2³⁰ bytes ≈ 1.074 GB. Use decimal MB and GB only for SI quantities. The [audited math specification](MATH_SPEC.md) gives the frozen equations, complexity and code trace.

[VERIFIED] The saved Neurocomputing assessment identifies Type 1 as the relevant article category and calls for a substantial technical contribution. Keep the abstract within 250 words and use up to seven English keywords. Prepare editable source and separate publication-quality figure files. Retain CRediT, funding, competing-interests, data availability and applicable AI-use declarations. Follow the guide assessment's research-data Option C and point to permitted dataset sources and reproducibility artifacts. Use the report's licensing checks when choosing what evidence to redistribute. [Saved journal assessment](<../docs/reports/Neurocomputing submission requirements and HERMES readiness.md>)

## Section-by-section outline

| Section | Drafting brief | Planned evidence |
| --- | --- | --- |
| Introduction | **[HYPOTHESIS]** Frame the broad problem as prospectively identifying which streaming stage sets peak GPU allocation. **[VERIFIED]** Lead with the analytical tensor-lifetime model. Present the exact-parity stack as a controlled intervention, and use the held-out tests to show how the peak changes stages and when reserved memory crosses capacity reference lines. | F1, F6, T4 |
| Related Work | **[VERIFIED]** Compare prediction targets and inputs for DNNMem, LLMem and VLMOpt. Cover stage-level video acceleration in STC and stream memory management in HERMES, Flash-VStream, StreamingTOM, ReKV, InfiniPot-V, StreamKV and MuKV. Distinguish managed KV capacity in PagedAttention, exact attention algorithms in FlashAttention and the SDPA dispatch path used here. **[HYPOTHESIS]** The candidate distinction is forecasting both peak allocation and its winning stage before streaming replay from model and schedule inputs. | F1, T2, [bibliography](references.bib), [prior-work audit](<../docs/reports/2026-12-11 streaming memory CPU gate.md>) |
| Empirical Motivation from StreamingBench and the 50K Probe | **[VERIFIED]** Report the matched-budget paired benchmark counts, interval and discordance. Present Gate 1 as a separate diagnostic. Show that the isolated HERMES scorer materializes retained attention tensors at long context. Describe this as an explanation supported by the instrumented probe for the historical residual. Preserve the distinction between the historical cumulative allocation log and the stage-isolated replay. | F2, T1 |
| Prospective Peak-and-Stage Memory Model | **[VERIFIED]** Reproduce the frozen per-stage equations and naive comparator from the registered protocol. Define the replay schedule, physical KV occupancy, parameter and buffer bytes, logits, vision activations and context-dependent transients. Derive predicted peak and stage as the maximum and argmax of the candidate stage estimates. Specify exactly which offsets were learned on the anchor and frozen before replay. | F1, F3, T2, T3 |
| Guarded Bottleneck-Shifting Interventions | **[VERIFIED]** Describe the last-row chunk-prefill logits path, pre-layernorm SigLIP capture with the tensor equality guard, and sharing of the precomputed RoPE tables with the byte-equality and growth checks. Report five end-to-end anchor configurations and RoPE rows at the measured peak. Include the earlier isolated capture controls in supporting evidence. | F4, F5, T2, T5 |
| Experimental Validation | **[VERIFIED]** Report the anchor, held-out configuration sweep and separate held-out 4K parity audit. Distinguish lean peak measurement from attribution replay. Show which cells were eligible for the preregistered numeric gate. Give complete errors against both predictors, stage matches, and paired greedy-token and answer-choice denominators by scale. | F5, F6, F7, T3, T4, T5 |
| Limitations and Scope | **[VERIFIED]** Include the four scope blocks below. The paired StreamingBench audit and Gate 1 motivate the study. Bound the output-parity claim to the frozen replay cohorts. | F6, T1, T4, T5 |
| Conclusion | **[VERIFIED]** Summarize the model's observed peak and stage prediction on the frozen sweep and the stack's measured memory and output parity. Explicitly state the hardware and family scope. | F5, F6, F7, T3, T4 |

## Figure and table plan

The paths below resolve in [the generated numbers lock](numbers_lock.json). The abstract and empirical tables and figures in [the manuscript](main.tex) build from that lock. The Related Work matrix, notation table, setup table, and retrospective-ablation table are defined inline in [the manuscript](main.tex) so all 11 tables are numbered sequentially (`Table 1`–`Table 11`). Setup and retrospective ablation inputs come from Section 6.1 runtime records and Section 6.3 `diagnostics` in `numbers_lock.json`. T1–T5 below are stable generated-asset IDs rendering as Tables 2, 5, 6, 8, and 9 (with `tab6_schedules` and `tab7_stack` rendering as Tables 10 and 11).

From the repository root, run `python -B scripts/lock_paper_numbers.py --check` to verify the source metrics and the abstract above. Run `python -B paper/scripts/build_assets.py` to rebuild the typesetting assets, then add `--check` to verify them by regeneration. The recorded figure environment uses Matplotlib 3.10.9. Table verification checks decimal precision within each numeric column, caption and note order, and the absence of vertical rules or shading. The sweep and capacity tables distinguish scored cells, the capacity control, allocated memory and reserved memory. Use the vector PDFs in `submission_figures/` and inspect the compiled manuscript for print sizing.

| ID | Figure | Locked data |
| --- | --- | --- |
| F1 | Tensor lifetimes and prospective screening | Worker and Algorithm 1 |
| F2 | Probe peaks, retained scorer tensors and KV change | `merged.probe` |
| F3 | Stage envelopes and schedule-dependent margins | Frozen model, prepared schedules, parent calibration, `merged.sweep` and `session_a.rows` |
| F4 | Guarded stack and measured savings | Intervention paths, Tables 5 and 9 |
| F5 | Anchor peaks, winning stages and rotary table pairs | `merged.anchors` |
| F6 | Held-out peaks and paired absolute errors | `merged.sweep` |
| F7 | Schedule contrasts and order-specific TTFT | `session_a.rows` and `session_a.latency` |

| ID | Table | Locked data |
| --- | --- | --- |
| T1 | StreamingBench paired correctness, video-cluster interval, Episodic subgroup and Gate 1 diagnostics | `streamingbench.all`, `streamingbench.episodic_memory`, `gate1` |
| T2 | Runtime, calibration sample, frozen stage and baseline offsets, and anchor ablations | `merged.runtime`, `merged.calibration_sample`, `merged.calibration_offsets_mib`, `merged.anchors` |
| T3 | Complete held-out sweep with allocated and reserved peaks, signed and relative error, reserved-to-allocated ratio, stage labels, and gate eligibility | `merged.sweep`, `merged.all_summary`, `merged.scored_summary` |
| T4 | Allocated and reserved capacity comparisons, plus exact 4K parity by checkpoint | `merged.capacity_boundaries`, `merged.parity` |
| T5 | Supporting capture controls and order-specific latency intervals | `gate0_logits`, `gate0_capture`, `latency_tower`, `latency_host` |

The [bibliography](references.bib) cites the Qwen2 Technical Report by its arXiv record and StreamKV by its AAAI publication and cites SDPA as versioned PyTorch documentation. A proceedings or journal link identifies each published work whose publication DOI could not be verified.

## Reviewer-facing scope text

**Allocated and reserved GPU memory [VERIFIED].** Peak forecasts target the PyTorch allocated counter. We separately report the allocator's reserved peak. In the full-stack 7B tests, allocated and reserved peaks straddled the 16 GiB line at 784 slots and the 24 GiB line at 50K slots. These are capacity reference comparisons measured on the study device. Execution feasibility on other devices remains untested. [Merged audit](<../docs/reports/2026-12-11 streaming memory final merged audit.md>)

**Model and hardware scope [VERIFIED].** The study covers two scales in one LLaVA-OneVision/Qwen2 family on a 32 GiB-class RTX 4080 SUPER tier. The original sweep uses one clip. Figure 7 and Tables 10–11 distinguish the later prospective schedule contrasts and the full-stack timing audit from the original sweep and capture-only control. The exact-parity assessment uses a separate clip cohort and includes the sweep clip. The results support claims within the evaluated family, precision, runtime and hardware scope. [Merged audit](<../docs/reports/2026-12-11 streaming memory final merged audit.md>)

**Linked continuation [VERIFIED].** The parent retained the failed shared-RoPE equality guard in the full-stack 7B/50K attribution worker. A linked continuation checked the parent digest, preserved the pinned runtime and copied the frozen calibration byte-for-byte. It retried attribution under the original guard, matched the archived lean result and finished the remaining work. The manifest preserves both attempts and the original lean peak used for scoring. [Merged audit](<../docs/reports/2026-12-11 streaming memory final merged audit.md>)

**Latency [VERIFIED].** For the paired sample 453 pre-normalization capture comparison, we observed no detectable latency effect; equivalence not established. The lean TTFT intervals included zero in both run orders. This latency assessment covers the capture comparison at its observed noise level. [Locked latency summaries](numbers_lock.json)
