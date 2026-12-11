# Neurocomputing manuscript blueprint

## Title options

1. Predicting Peak GPU Memory and Its Bottleneck Stage in Exact-Parity Streaming Video-LLM Inference
2. Prospective Peak-and-Stage Memory Prediction for Streaming Video-LLMs with Exact Output Parity
3. From Tensor Lifetimes to Peak GPU Memory: Prospective Stage Prediction and Exact-Parity Streaming Video-LLM Inference

## Abstract

<!-- numbers-lock:abstract:start -->
Streaming video-language models must retain context while processing new visual input and answering questions. Which stage sets peak GPU memory can change at the same cache budget. We present a prospective model that uses tensor lifetimes and the replay schedule to predict both peak allocated memory and the stage that produces it. A paired StreamingBench reproduction on 2,495 questions motivates the study: HERMES and FIFO achieve 62.32% and 61.96% accuracy, respectively, at the same cache budget. We combine one-row visual-prefill logits, capture of the final pre-normalization vision state, and sharing of byte-identical rotary tables. On one GPU, we calibrate on one clip and evaluate 16 held-out configurations of the same model family on a second clip. The predictor identifies the peak stage in 16/16 configurations and reduces median absolute prediction error from 959.11 to 26.56 MiB against a weights-plus-cache baseline with fixed overhead. The full stack reduces anchor peak allocation from 4,750.68 to 2,067.30 MiB. Separate held-out replays yield exact greedy-token and answer-choice parity for all 100 model-question pairs across both checkpoints and 10 clips. These results establish predictive accuracy and output parity within the measured configuration scope.
<!-- numbers-lock:abstract:end -->

**Keywords** — Streaming video understanding, vision-language models, GPU memory, memory prediction, KV cache, inference optimization.

## Submission constraints

[VERIFIED] The saved Neurocomputing assessment identifies Type 1 as the relevant article category and calls for a substantial technical contribution. Keep the abstract within 250 words and use up to seven English keywords. Prepare editable source and separate publication-quality figure files. Retain CRediT, funding, competing-interests, data availability and applicable AI-use declarations. Follow the guide assessment's research-data Option C and point to permitted dataset sources and reproducibility artifacts. Use the report's licensing checks when choosing what evidence to redistribute. [Saved journal assessment](<../docs/reports/Neurocomputing submission requirements and HERMES readiness.md>)

## Section-by-section outline

| Section | Drafting brief | Planned evidence |
| --- | --- | --- |
| Introduction | **[HYPOTHESIS]** Frame the broad problem as prospectively identifying which streaming stage sets peak GPU allocation. **[VERIFIED]** Present the three contributions as a frozen peak-and-stage predictor, an activation-aware stack with tested output parity, and an evaluation showing when the bottleneck moves and when reserved memory crosses capacity reference lines. | F1, F4, T4 |
| Related Work | **[VERIFIED]** Compare prediction targets and inputs for DNNMem, LLMem and VLMOpt. Cover stage-level video acceleration in STC and stream memory management in HERMES, Flash-VStream, StreamingTOM, ReKV, InfiniPot-V, StreamKV and MuKV. Distinguish managed KV capacity in PagedAttention, exact attention algorithms in FlashAttention and the SDPA dispatch path used here. **[HYPOTHESIS]** The candidate distinction is forecasting both peak allocation and its winning stage before streaming replay from model and schedule inputs. | F1, T2, [bibliography](references.bib), [prior-work audit](<../docs/reports/2026-12-11 streaming memory CPU gate.md>) |
| Empirical Motivation from StreamingBench and the 50K Probe | **[VERIFIED]** Report the matched-budget paired benchmark counts, interval and discordance. Present Gate 1 as a separate diagnostic. Show that the isolated HERMES scorer materializes retained attention tensors at long context. Describe this as an explanation supported by the instrumented probe for the historical residual. Preserve the distinction between the historical cumulative allocation log and the stage-isolated replay. | F2, T1 |
| Prospective Peak-and-Stage Memory Model | **[VERIFIED]** Reproduce the frozen per-stage equations and naive comparator from the registered protocol. Define the replay schedule, physical KV occupancy, parameter and buffer bytes, logits, vision activations and context-dependent transients. Derive predicted peak and stage as the maximum and argmax of the candidate stage estimates. Specify exactly which offsets were learned on the anchor and frozen before replay. | F1, T2, T3 |
| Exact-Parity Activation-Aware Stack | **[VERIFIED]** Describe the last-row visual-prefill logits path, pre-layernorm SigLIP capture with the tensor equality guard, and sharing of the precomputed RoPE tables with the byte-equality and growth checks. Report five end-to-end anchor configurations and RoPE rows at the measured peak. Include the earlier isolated capture controls in supporting evidence. | F3, T2, T5 |
| Experimental Validation | **[VERIFIED]** Report the anchor, held-out configuration sweep and separate held-out 4K parity audit. Distinguish lean peak measurement from attribution replay. Show which cells were eligible for the preregistered numeric gate. Give complete errors against both predictors, stage matches, and paired greedy-token and answer-choice denominators by scale. | F3, F4, T3, T4, T5 |
| Limitations and Scope | **[VERIFIED]** Include the four scope blocks below. The paired StreamingBench audit and Gate 1 motivate the study. Bound the output-parity claim to the frozen replay cohorts. | F4, T1, T4, T5 |
| Conclusion | **[VERIFIED]** Summarize the model's observed peak and stage prediction on the frozen sweep and the stack's measured memory and output parity. Explicitly state the hardware and family scope. | F3, F4, T3, T4 |

## Figure and table plan

The paths below resolve in [the generated numbers lock](numbers_lock.json). The abstract renders from the same source. Rebuild with `python -B scripts/lock_paper_numbers.py` and verify with `python -B scripts/lock_paper_numbers.py --check`.

| ID | Figure | Locked data |
| --- | --- | --- |
| F1 | Streaming-stage and tensor-lifetime schematic with anchor-measured stage peaks identified | `merged.anchors`, `merged.calibration_offsets_mib` |
| F2 | Short-context and 50K stage allocation probe with scorer payload overlays and historical peak reference | `merged.probe.stages`, `merged.probe.historical_peak_allocated_mib`, `merged.probe.historical_residual_mib` |
| F3 | Five-arm anchor ablation of allocated and reserved peaks, labeled by winning stage and RoPE row count | `merged.anchors` |
| F4 | Held-out errors for the frozen and naive predictions, labeled by predicted and measured winning stage | `merged.sweep`, `merged.all_summary`, `merged.scored_summary` |

| ID | Table | Locked data |
| --- | --- | --- |
| T1 | StreamingBench paired correctness, video-cluster interval, Episodic subgroup and Gate 1 diagnostics | `streamingbench.all`, `streamingbench.episodic_memory`, `gate1` |
| T2 | Runtime, calibration sample, frozen stage and baseline offsets, and anchor ablations | `merged.runtime`, `merged.calibration_sample`, `merged.calibration_offsets_mib`, `merged.anchors` |
| T3 | Complete held-out sweep with allocated and reserved peaks, error, stage labels and gate eligibility | `merged.sweep`, `merged.all_summary`, `merged.scored_summary` |
| T4 | Allocated and reserved capacity comparisons, plus exact 4K parity by checkpoint | `merged.capacity_boundaries`, `merged.parity` |
| T5 | Supporting capture controls and order-specific latency intervals | `gate0_logits`, `gate0_capture`, `latency_tower`, `latency_host` |

## Reviewer-facing scope text

**Allocated and reserved GPU memory [VERIFIED].** Peak forecasts target the PyTorch allocated counter. We separately report the allocator's reserved peak. In the full-stack 7B tests, allocated and reserved peaks straddled the 16 GiB line at 784 slots and the 24 GiB line at 50K slots. These are capacity reference comparisons measured on the study device. Execution feasibility on other devices remains untested. [Merged audit](<../docs/reports/2026-12-11 streaming memory final merged audit.md>)

**Model and hardware scope [VERIFIED].** The study covers two scales in one LLaVA-OneVision/Qwen2 family on one RTX 4080 SUPER with a 32 GiB-class memory configuration. The held-out stage sweep uses one clip across configurations. The exact-parity assessment uses a separate clip cohort and includes the sweep clip. The results support claims within the evaluated family, precision, runtime and hardware scope. [Merged audit](<../docs/reports/2026-12-11 streaming memory final merged audit.md>)

**Linked continuation [VERIFIED].** The parent retained the failed shared-RoPE equality guard in the full-stack 7B/50K attribution worker. A linked continuation checked the parent digest, preserved the pinned runtime and copied the frozen calibration byte-for-byte. It retried attribution under the original guard, matched the archived lean result and finished the remaining work. The manifest preserves both attempts and the original lean peak used for scoring. [Merged audit](<../docs/reports/2026-12-11 streaming memory final merged audit.md>)

**Latency [VERIFIED].** For the paired sample 453 pre-normalization capture comparison, we observed no detectable latency effect; equivalence not established. The lean TTFT intervals included zero in both run orders. This latency assessment covers the capture comparison at its observed noise level. [Locked latency summaries](numbers_lock.json)
