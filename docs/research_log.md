# HERMES Reproduction Project — Research Log

> **Streaming Video QA with Hierarchical KV-Cache Memory**

| | |
|---|---|
| **Project Status** | Center-three led the interior GPU screen 6/7 to 5/7. The follow-up raw and RLDS intake found zero eligible matches among 14 natural pair nominations. The controlled filming protocol is ready. [GPU results](<reports/2026-11-28 droid interior GPU results.md>) · [Matched-screen results](<reports/2026-11-28 droid matched event results.md>) · [Filming protocol](<reports/2026-11-28 controlled event pair protocol.md>) |
| **Primary Environment** | AutoDL RTX 4090 for November five-stage study; earlier Kaggle T4 and AutoDL RTX 4080-family runs retained |
| **Model** | LLaVA-OneVision Qwen2 0.5B for reproduction and 7B for later TwinPast diagnostics |
| **Framework** | HERMES VideoQA inference pipeline |
| **Current Benchmark Scale** | Full StreamingBench real-time visual annotations, 498 videos / 2,495 questions per method |
| **Last Updated** | 28 November 2026 |
| **Supporting Documents** | [Technical Research Report](HERMES_Comprehensive_Technical_Research_Report.md) · [Reproduction Audit](HERMES_Reproduction_Audit_and_Next_Research_Plan_2026-10-09.md) |

---

Current evidence locations are in [PROJECT_STATUS.md](PROJECT_STATUS.md). Section 32 records the completed five-stage study. The [latest TwinPast results](#48-twinpast-gpu-diagnostics-and-candidate-pool-decision-23-november-2026) record the method-development decision.

## Table of Contents

1. [Project Objective](#1-project-objective)
2. [Research Scope and Evaluation Principles](#2-research-scope-and-evaluation-principles)
3. [Timeline and Development Log](#3-timeline-and-development-log)
4. [Reproduction Environment](#4-reproduction-environment)
5. [KV-Cache Compression Validation](#5-kv-cache-compression-validation)
6. [StreamingBench Preparation](#6-streamingbench-preparation)
7. [10-Video KV-Budget Ablation](#7-10-video-kv-budget-ablation)
8. [50-Video Scaled Benchmark](#8-50-video-scaled-benchmark)
9. [Task-Level Analysis](#9-task-level-analysis)
10. [Error Analysis](#10-error-analysis)
11. [Efficiency Analysis](#11-efficiency-analysis)
12. [Statistical Interpretation](#12-statistical-interpretation)
13. [Reproducibility and Backup](#13-reproducibility-and-backup)
14. [Current Research Status](#14-current-research-status)
15. [Remaining Experiments and Future Work](#15-remaining-experiments-and-future-work)
16. [Planned Final Report Structure](#16-planned-final-report-structure)
17. [Research Notes and Interpretation Constraints](#17-research-notes-and-interpretation-constraints)
18. [Literature Context and Related Work](#18-literature-context-and-related-work)
19. [HERMES Deep Mechanistic Analysis](#19-hermes-deep-mechanistic-analysis)
20. [Cross-Paper Technical Comparison](#20-cross-paper-technical-comparison)
21. [Evolution of the Research Field](#21-evolution-of-the-research-field)
22. [Reproduction Audit and Evidence Assessment](#22-reproduction-audit-and-evidence-assessment)
23. [Risks, Inconsistencies, and Open Issues](#23-risks-inconsistencies-and-open-issues)
24. [Phased Next-Stage Research Plan](#24-phased-next-stage-research-plan)
25. [Experimental Design Specifications](#25-experimental-design-specifications)
26. [Candidate Research Extensions](#26-candidate-research-extensions)
27. [Deliverables and Completion Criteria](#27-deliverables-and-completion-criteria)
28. [Artifact Intake and Verification Update — 13 October 2026](#28-artifact-intake-and-verification-update--13-october-2026)
29. [AutoDL Preservation and Kaggle Cross-Platform Comparison — 25 October 2026](#29-autodl-preservation-and-kaggle-cross-platform-comparison--25-october-2026)
30. [AutoDL Efficiency Extraction — 26 October 2026](#30-autodl-efficiency-extraction--26-october-2026)
31. [Final AutoDL Controls — 28 October 2026](#31-final-autodl-repeatability-attention-differential-and-fifo-controls--28-october-2026)
32. [Five-stage completion and local audit — 19 November 2026](#32-five-stage-completion-and-local-audit--19-november-2026)

---

# 1. Project Objective

The goal of this project is to reproduce, validate, and analyze the HERMES approach for efficient streaming video understanding using hierarchical KV-cache memory.

The project began as an engineering reproduction exercise and has progressed into an experimental study of the relationship between:

- KV-cache budget,
- VideoQA accuracy,
- GPU memory consumption,
- time-to-first-token (TTFT),
- task-specific performance, and
- qualitative failure modes.

The current work focuses on LLaVA-OneVision-Qwen2-0.5B under the HERMES streaming VideoQA pipeline.

## Research Questions

1. Can the HERMES KV-cache compression mechanism be reproduced reliably on publicly available GPU infrastructure?
2. How does KV-cache budget influence StreamingBench accuracy?
3. How much GPU memory can HERMES save relative to a very large KV budget?
4. Does reducing the KV budget affect latency?
5. Which categories of video understanding are most vulnerable under constrained memory?
6. Are performance differences between cache budgets statistically meaningful?
7. How representative are conclusions drawn from a small benchmark subset?

## Extended Analysis Scope

The study currently includes:

- reproduction fidelity checks,
- fixed-budget KV-cache experiments,
- accuracy-memory trade-off analysis,
- latency analysis,
- confidence intervals,
- paired prediction analysis,
- task-level accuracy,
- qualitative error taxonomy,
- dataset-scale sensitivity, and
- reproducibility packaging.

---

# 2. Research Scope and Evaluation Principles

Several distinctions are important for interpreting the experiments correctly.

## 2.1 HERMES configuration vs. original model baseline

A KV budget of `50000` is used as a **large-budget / near-uncompressed HERMES control**.

It should **not** be described as the original LLaVA-OneVision baseline because it still executes through the HERMES inference pipeline.

On the 10-video subset, KV=50000 did not trigger cache compression. On the larger 50-video subset, however, compression was triggered 79 times and the maximum answering cache reached approximately `50013` tokens. Therefore, KV=50000 is best interpreted as a **near-uncompressed HERMES control**, not as a guaranteed no-compression baseline.

## 2.2 Small-subset results are exploratory

The first StreamingBench experiment contains only:

- 10 videos,
- 50 questions.

This subset is useful for validating the pipeline and exploring trends, but it is too small to support strong general conclusions.

A 50-video / 250-question evaluation was therefore performed as the next scale-up step.

## 2.3 Accuracy differences must be interpreted with uncertainty

Accuracy is reported together with 95% Wilson confidence intervals.

Because all configurations are evaluated on the same questions, paired comparisons are more informative than comparing only aggregate percentages.

---

# 3. Timeline and Development Log

## Day 1 — Environment Setup and Initial Reproduction

The initial objective was to reproduce the HERMES inference pipeline on Kaggle.

### Platform

- Kaggle Notebook
- CUDA-enabled Tesla T4 GPU
- Python 3.12
- PyTorch with CUDA support

The LLaVA-OneVision-Qwen2-0.5B model was successfully loaded and executed on GPU.

Initial verification:

```text
Model loaded successfully
Main device: cuda:0
```

This established that the core model and HERMES repository could run on the available hardware.

---

## Day 2 — Dependency and Compatibility Debugging

The original HERMES implementation depends on a specific Transformers development revision. Running against newer Transformers releases introduced several compatibility problems.

### Problem 1 — LLaVA-OneVision internal API differences

Some code paths expected model internals such as:

```python
base_model.language_model.config
```

while newer library releases exposed a different internal structure.

This initially required compatibility investigation.

### Problem 2 — Qwen2 rotary-embedding API mismatch

HERMES expects a Qwen2 RoPE interface compatible with:

```python
rotary_emb(x, seq_len=...)
```

while newer Transformers releases changed the rotary-embedding API.

Temporary compatibility patches were explored during debugging.

### Problem 3 — CUDA device mismatch

When Kaggle exposed two Tesla T4 GPUs, automatic model placement distributed components across devices. HERMES performs manual KV-cache and rotary-position operations, leading to tensor device mismatches.

The stable experimental configuration therefore constrains HERMES to one GPU:

```bash
CUDA_VISIBLE_DEVICES=0
```

This also makes memory and latency measurements easier to interpret.

### Final compatibility strategy

For reproducibility, the project returned to the HERMES-compatible Transformers Git revision rather than keeping ad-hoc inference patches.

The final environment records:

```text
Transformers: 4.45.0.dev0
Tokenizers:   0.19.1
```

The Transformers revision used by HERMES is:

```text
66bc4def9505fa7c7fe4aa7a248c34a026bb552b
```

---

## Day 3 — Custom Video Smoke Test

A custom sandwich-preparation video was used as a controlled smoke test.

The model was evaluated on timestamped questions covering:

- scene understanding,
- action recognition,
- event understanding.

Example predictions included:

| Question | Example Prediction |
|---|---|
| What is happening in the video right now? | The video is set in a kitchen, where the sandwich is being prepared. |
| What is the person doing at this point? | The person is preparing a sandwich, specifically making the filling for it. |

The experiment confirmed that:

- streaming frame ingestion worked,
- conversation history was preserved,
- HERMES question generation executed,
- cache compression could be triggered,
- predictions were produced successfully.

---

## Day 4 — Reproduction Fidelity Check and StreamingBench Pilot

Before benchmark evaluation, the official HERMES position re-indexing / RoPE correction path was restored and tested.

The faithful smoke test completed successfully without the temporary compatibility shortcut that had disabled key re-rotation during earlier debugging.

A 10-video StreamingBench subset was then constructed and evaluated.

Initial benchmark configurations:

- KV=4000,
- KV=6000,
- KV=50000 large-budget control.

The first benchmark established an end-to-end evaluation pipeline with saved CSV predictions, automatic multiple-choice accuracy, task labels, logs, and cache statistics.

---

## Day 5 — Full 10-Video Budget Ablation

The pilot was expanded into a six-budget ablation:

```text
KV = 500
KV = 1000
KV = 2000
KV = 4000
KV = 6000
KV = 50000
```

The evaluation included:

- accuracy,
- Wilson confidence intervals,
- maximum reported GPU memory,
- median TTFT,
- P95 TTFT,
- maximum answering-cache length,
- compression-event counts.

Paired prediction comparisons were also added.

---

## Day 6 — Scale-Up to 50 Videos

The StreamingBench shard was expanded from 10 to 50 videos.

The resulting benchmark contained:

```text
50 videos
250 questions
5 questions per video
```

All video paths were validated before inference:

```text
Missing video files: 0
All 50 video paths are valid.
```

Three primary memory settings were evaluated:

- KV=4000,
- KV=6000,
- KV=50000 near-uncompressed HERMES control.

This became the current primary experimental result.

---

## Day 7 — Reproducibility Packaging

The complete research state was backed up, including:

- experiment CSVs,
- generated figures,
- raw experiment logs,
- annotations,
- HERMES source snapshot,
- environment metadata,
- Git revision,
- Git working-tree status,
- source diff,
- serialized notebook variables,
- SHA-256 manifest,
- full Kaggle working-directory archive.

The final ZIP integrity test passed successfully.

---

# 4. Reproduction Environment

The final saved environment metadata is:

| Component | Version / Value |
|---|---|
| Python | 3.12.13 |
| PyTorch | 2.10.0+cu128 |
| Transformers | 4.45.0.dev0 |
| Tokenizers | 0.19.1 |
| CUDA available | Yes |
| Visible GPUs | 2 × Tesla T4 |
| Experimental GPU usage | Single T4 via `CUDA_VISIBLE_DEVICES=0` |
| HERMES Git commit | `8d699b16a6bedb9086c1b39ec4253c6a1d1ce789` |
| HERMES branch | `main` |

The repository state was recorded together with:

- `git_commit.txt`
- `git_branch.txt`
- `git_status.txt`
- `source_changes.diff`
- `pip_freeze.txt`
- `nvidia_smi.txt`
- `environment.json`

This is important because the reproduction required a library revision compatible with the HERMES implementation.

---

# 5. KV-Cache Compression Validation

Before benchmarking, cache compression was validated using the custom video.

## KV = 500

| Metric | Value |
|---|---:|
| Compression triggered | Yes |
| Final compressed cache length | 513 |
| Static prefix (`n_init`) | 13 |
| Approx. GPU memory | 4.43–4.62 GB |

The final length corresponds to approximately:

```text
500 budgeted tokens + 13 initial/static tokens = 513
```

## KV = 4000

| Metric | Value |
|---|---:|
| Compression triggered | Yes |
| Final compressed cache length | 4013 |
| Approx. GPU memory | 4.52 GB |

## KV = 50000

On the short custom test, the sequence did not exceed the 50K budget.

| Metric | Value |
|---|---:|
| Compression triggered | No |
| Approx. GPU memory | 4.58 GB |

This confirmed that cache compression was activated only when required by the configured memory budget.

<p align="center">
  <img src="img/KV Cache After HERMES Compression.png" alt="Final KV-cache length after HERMES compression" width="520" />
</p>

<p align="center"><b>Figure 1.</b> Final KV-cache length after HERMES compression in the initial custom-video experiment.</p>

<p align="center">
  <img src="img/GPU Memory Usage vs KV Cache Budget.png" alt="GPU memory usage across KV-cache budgets" width="520" />
</p>

<p align="center"><b>Figure 2.</b> GPU memory usage across the initial KV-cache settings.</p>

<p align="center">
  <img src="img/Time To First Token vs KV Budget.png" alt="TTFT across KV budgets" width="520" />
</p>

<p align="center"><b>Figure 3.</b> Initial TTFT measurements across KV budgets.</p>

---

# 6. StreamingBench Preparation

The official StreamingBench real-time annotation file used by the repository is:

```text
data/streamingbench/streamingbench_realtime.json
```

The annotation file contains approximately 498 video records.

A downloadable shard covering 50 videos was prepared locally. The archive structure used folders such as:

```text
sample_217/video.mp4
```

rather than annotation filenames of the form:

```text
sample_217_real.mp4
```

Therefore, video paths were matched by sample identifier.

Apple metadata files such as:

```text
._video.mp4
```

were explicitly excluded.

## 6.1 Initial 10-video subset

The pilot subset contained:

- 10 videos,
- 50 questions,
- 5 questions per video.

This stage validated the evaluation pipeline before larger runs.

<p align="center">
  <img src="img/StreamingBench 10-Video Subset Durations.png" alt="Duration of each video in the 10-video subset" width="650" />
</p>

<p align="center"><b>Figure 4.</b> Duration distribution for the original 10-video pilot subset.</p>

<p align="center">
  <img src="img/StreamingBench Subset Task Distribution.png" alt="Task distribution in the 10-video subset" width="650" />
</p>

<p align="center"><b>Figure 5.</b> Task distribution in the initial 10-video subset.</p>

## 6.2 Scaled 50-video subset

The scaled benchmark contains:

```text
50 videos
250 questions
5 questions per video
```

Video-duration statistics:

| Statistic | Duration (s) |
|---|---:|
| Minimum | 200.17 |
| Mean | 543.54 |
| Median | 614.09 |
| Maximum | 847.61 |

The videos therefore span approximately 3.3 to 14.1 minutes.

### Question distribution

| Task | Questions |
|---|---:|
| Causal Reasoning | 101 |
| Prospective Reasoning | 100 |
| Event Understanding | 16 |
| Action Recognition | 9 |
| Attribute Recognition | 9 |
| Object Recognition | 5 |
| Counting | 5 |
| Spatial Understanding | 3 |
| Text-Rich Understanding | 2 |
| **Total** | **250** |

The scaled subset is strongly dominated by Causal Reasoning and Prospective Reasoning. Consequently, task-specific conclusions for categories with very small sample counts must be treated cautiously.

<p align="center">
  <img src="img/Duration Distribution of the 50-Video StreamingBench Subset.png" alt="Duration distribution of the 50-video StreamingBench evaluation subset" width="650" />
</p>

<p align="center"><b>Figure 6.</b> Duration distribution of the 50-video StreamingBench evaluation subset.</p>

<p align="center">
  <img src="img/Task Distribution of the 50-Video Evaluation Set.png" alt="Task distribution of the 50-video StreamingBench evaluation subset" width="700" />
</p>

<p align="center"><b>Figure 7.</b> Task distribution of the 50-video evaluation subset.</p>

---

# 7. 10-Video KV-Budget Ablation

A six-budget ablation was performed on the same 10 videos and 50 questions.

## 7.1 Experimental setup

| Parameter | Value |
|---|---|
| Model | LLaVA-OneVision-Qwen2-0.5B |
| Benchmark | StreamingBench |
| Videos | 10 |
| Questions | 50 |
| Sampling | 0.5 FPS |
| Streaming | Enabled |
| GPU | Single Tesla T4 |
| KV budgets | 500, 1000, 2000, 4000, 6000, 50000 |

## 7.2 Main results

| KV Budget | Accuracy | 95% Wilson CI | Max GPU Memory | Median TTFT | P95 TTFT | Max Cache Length | Compression Events |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | **68.0%** | 54.19–79.24 | 4.624 GB | 0.060 s | 0.064 s | 513 | 89 |
| 1000 | **68.0%** | 54.19–79.24 | 4.641 GB | 0.059 s | 0.065 s | 1013 | 87 |
| 2000 | 60.0% | 46.18–72.39 | 4.665 GB | 0.060 s | 0.065 s | 2013 | 79 |
| 4000 | 56.0% | 42.31–68.84 | 4.709 GB | 0.063 s | 0.075 s | 4013 | 76 |
| 6000 | 56.0% | 42.31–68.84 | 4.779 GB | 0.063 s | 0.077 s | 6013 | 67 |
| 50000 | 52.0% | 38.51–65.20 | 6.650 GB | 0.074 s | 0.120 s | 30981 | 0 |

### Observation

Accuracy is **not monotonic with KV budget** on this small subset.

The most aggressive settings, KV=500 and KV=1000, achieved the highest observed accuracy (68%), while the large-budget control achieved 52%.

This should not be interpreted as proof that stronger compression is universally better. The sample contains only 50 questions, the confidence intervals are wide, and the result may reflect dataset composition or the filtering of redundant context.

The result is nevertheless important because it shows that, on this subset, aggressive cache reduction did not automatically destroy VideoQA performance.

<p align="center">
  <img src="img/StreamingBench Accuracy vs KV-Cache Budget.png" alt="10-video StreamingBench accuracy versus KV-cache budget, with 95 percent Wilson confidence intervals" width="650" />
</p>

<p align="center"><b>Figure 8.</b> Accuracy versus KV-cache budget with 95% Wilson confidence intervals.</p>

<p align="center">
  <img src="img/GPU Memory vs KV-Cache Budget.png" alt="Maximum reported GPU memory versus KV-cache budget on the 10-video StreamingBench ablation" width="650" />
</p>

<p align="center"><b>Figure 9.</b> Maximum reported GPU memory versus KV-cache budget.</p>

<p align="center">
  <img src="img/Time-to-First-Token vs KV-Cache Budget.png" alt="Median and 95th-percentile time to first token versus KV-cache budget" width="650" />
</p>

<p align="center"><b>Figure 10.</b> Median and P95 TTFT versus KV-cache budget.</p>

<p align="center">
  <img src="img/Accuracy-Memory Trade-off.png" alt="Accuracy-memory trade-off across KV-cache budgets on the 10-video StreamingBench ablation" width="650" />
</p>

<p align="center"><b>Figure 11.</b> Accuracy-memory trade-off on the 10-video ablation.</p>

<p align="center">
  <img src="img/HERMES KV=4000 Performance Across Video Understanding Tasks.png" alt="KV equals 4000 pilot performance across video understanding tasks" width="700" />
</p>

<p align="center"><b>Figure 12.</b> Descriptive KV=4000 task-level performance in the initial pilot. Categories have unequal and, in several cases, small sample sizes.</p>

---

# 8. 50-Video Scaled Benchmark

The main benchmark was scaled to:

```text
50 videos
250 questions
```

Primary configurations:

```text
KV=4000
KV=6000
KV=50000
```

## 8.1 Main results

| Method | KV Budget | Correct | Accuracy | 95% Wilson CI | Max GPU Memory | Median TTFT | P95 TTFT | Max Cache Length | Compression Events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HERMES | 4000 | 143 / 250 | **57.2%** | 51.00–63.18 | **4.729 GB** | **0.058 s** | 0.068 s | 4013 | 770 |
| HERMES | 6000 | 143 / 250 | **57.2%** | 51.00–63.18 | 4.796 GB | 0.060 s | **0.066 s** | 6013 | 732 |
| Near-uncompressed HERMES control | 50000 | 138 / 250 | 55.2% | 49.00–61.24 | 11.872 GB | 0.112 s | 0.217 s | 50013 | 79 |

## 8.2 Main findings

### Accuracy

KV=4000 and KV=6000 both achieved:

```text
57.2%
```

The KV=50000 control achieved:

```text
55.2%
```

The absolute difference is:

```text
+2.0 percentage points
```

in favor of the compressed 4K/6K settings.

However, the Wilson confidence intervals overlap substantially. Therefore, the current experiment does not justify a strong claim that 4K/6K are intrinsically more accurate than the 50K control.

The more defensible conclusion is:

> On the 50-video subset, HERMES maintained comparable accuracy at KV budgets of 4000 and 6000 while using substantially less GPU memory than the large-budget control.

### Memory

Relative to KV=50000:

- KV=4000 reduced maximum reported GPU memory from 11.872 GB to 4.729 GB, a reduction of approximately **60.2%**.
- KV=6000 reduced maximum reported GPU memory to 4.796 GB, a reduction of approximately **59.6%**.

### Latency

Median TTFT decreased from:

```text
0.112 s at KV=50000
```

to:

```text
0.058 s at KV=4000
0.060 s at KV=6000
```

This corresponds to approximate median TTFT reductions of:

- **48.2%** for KV=4000,
- **46.4%** for KV=6000.

The P95 TTFT difference is even larger:

```text
KV=4000: 0.068 s
KV=6000: 0.066 s
KV=50000: 0.217 s
```

### Cache size

The maximum answering-cache lengths were:

```text
4013   at KV=4000
6013   at KV=6000
50013  at KV=50000
```

This directly verifies that the configured HERMES budgets effectively bound cache growth.

<p align="center">
  <img src="img/StreamingBench 50-Video Evaluation.png" alt="50-video StreamingBench accuracy across the three main KV-cache configurations, with 95 percent Wilson confidence intervals" width="650" />
</p>

<p align="center"><b>Figure 13.</b> StreamingBench accuracy across the main 50-video KV-budget configurations, with 95% Wilson confidence intervals.</p>

---

# 9. Task-Level Analysis

Task-level performance was calculated for all three scaled configurations.

| Task | Questions | KV=4000 | KV=6000 | KV=50000 |
|---|---:|---:|---:|---:|
| Action Recognition | 9 | **55.56%** | **55.56%** | 44.44% |
| Attribute Recognition | 9 | 33.33% | 33.33% | 33.33% |
| Causal Reasoning | 101 | **57.43%** | **57.43%** | 55.45% |
| Counting | 5 | 80.00% | 80.00% | 80.00% |
| Event Understanding | 16 | 50.00% | 50.00% | 50.00% |
| Object Recognition | 5 | **80.00%** | **80.00%** | 60.00% |
| Prospective Reasoning | 100 | **58.00%** | **58.00%** | 57.00% |
| Spatial Understanding | 3 | 66.67% | 66.67% | 66.67% |
| Text-Rich Understanding | 2 | 50.00% | 50.00% | 50.00% |

## Interpretation

The 4K and 6K configurations achieve identical aggregate task-level accuracy values in this evaluation.

Differences relative to the 50K control appear in:

- Action Recognition,
- Causal Reasoning,
- Object Recognition,
- Prospective Reasoning.

However, several categories have extremely small sample counts. For example:

```text
Text-Rich Understanding: 2
Spatial Understanding: 3
Counting: 5
Object Recognition: 5
```

These values are useful for descriptive analysis but should not be treated as reliable estimates of population-level task performance.

The large categories, Causal Reasoning and Prospective Reasoning, dominate the overall benchmark result.

<p align="center">
  <img src="img/Task-Level Accuracy Across KV-Cache Budgets.png" alt="Task-level accuracy across 4000, 6000, and 50000 KV-cache budgets" width="750" />
</p>

<p align="center"><b>Figure 14.</b> Task-level accuracy across the 4000, 6000, and 50000 KV-cache configurations.</p>

---

# 10. Error Analysis

The initial KV=4000 experiment was used to build a qualitative error taxonomy.

## 10.1 Temporal / Event Memory

Observed errors included:

- action ordering,
- event sequence reconstruction,
- remembering prior events,
- temporal-state confusion.

The model could often identify relevant objects while still selecting an incorrect event ordering or state.

## 10.2 Fine-Grained Attribute Recognition

Observed failures included:

- colors,
- small visual details,
- object attributes.

These errors suggest that fine-grained details are a challenging component of the benchmark.

## 10.3 Counting

Observed failures included:

- number of objects,
- repeated objects,
- number of colors or components.

## 10.4 Spatial Understanding

Observed failures included:

- left/right relations,
- relative object placement,
- front/back relationships.

## Causal interpretation constraint

These error categories should **not yet be described as compression-induced failures**.

A failure can only be attributed plausibly to compression when a paired comparison shows that:

```text
large-budget/control = correct
compressed HERMES = incorrect
```

If all configurations fail on the same example, the failure is more likely related to the underlying model or task difficulty rather than cache compression specifically.

<p align="center">
  <img src="img/HERMES KV=4000 Error Distribution by Task.png" alt="Error distribution by task at KV=4000" width="600" />
</p>

<p align="center"><b>Figure 15.</b> Initial error distribution by task in the KV=4000 pilot evaluation.</p>

---

# 11. Efficiency Analysis

The scaled experiment provides the clearest current evidence for the practical benefit of HERMES.

## 11.1 Memory-accuracy trade-off

At KV=4000:

```text
Accuracy:       57.2%
Max GPU memory: 4.729 GB
Median TTFT:    0.058 s
Max cache:      4013
```

At KV=50000:

```text
Accuracy:       55.2%
Max GPU memory: 11.872 GB
Median TTFT:    0.112 s
Max cache:      50013
```

Thus, in this 50-video evaluation, the 4K HERMES setting:

- retained comparable accuracy,
- reduced measured peak GPU memory by approximately 60.2%,
- reduced median TTFT by approximately 48.2%,
- reduced maximum cache length by approximately 92.0%.

## 11.2 KV=4000 vs KV=6000

The 4K and 6K settings produced the same overall accuracy:

```text
57.2%
```

Their measured memory use was also close:

```text
4.729 GB vs 4.796 GB
```

The 4K setting therefore provides the stronger efficiency point in the current experiment because it achieves the same measured accuracy with a smaller cache budget and slightly lower memory consumption.

This is consistent with the broader HERMES motivation: more retained tokens do not automatically guarantee better downstream accuracy if the additional context is redundant or less useful.

---

# 12. Statistical Interpretation

## 12.1 Confidence intervals

For the 50-video benchmark:

| KV Budget | Accuracy | 95% Wilson CI |
|---:|---:|---:|
| 4000 | 57.2% | 51.00–63.18 |
| 6000 | 57.2% | 51.00–63.18 |
| 50000 | 55.2% | 49.00–61.24 |

The intervals overlap substantially.

Therefore, the current results support an **efficiency-preservation** claim more strongly than an **accuracy-improvement** claim.

## 12.2 Paired analysis on the 10-video subset

Exact paired comparisons were calculated using discordant question outcomes.

Some uncorrected pairwise tests produced p-values below 0.05, including comparisons involving the large-budget control.

However:

- 15 pairwise tests were performed,
- the dataset contains only 50 questions,
- the analysis was exploratory,
- no multiple-comparison correction was used in the saved table.

Under a conservative Bonferroni correction:

```text
0.05 / 15 ≈ 0.0033
```

none of the observed p-values would meet the corrected threshold.

Therefore, these pairwise results should be treated as exploratory evidence rather than confirmatory statistical findings.

## 12.3 Scale sensitivity

Comparison between the 10-video and 50-video evaluations:

| KV Budget | 10-video Accuracy | 50-video Accuracy | Difference |
|---:|---:|---:|---:|
| 4000 | 56.0% | 57.2% | +1.2 pp |
| 6000 | 56.0% | 57.2% | +1.2 pp |
| 50000 | 52.0% | 55.2% | +3.2 pp |

The direction of the 4K/6K versus 50K relationship remains similar after scaling, but the larger benchmark is more informative because it includes five times as many questions.

---

# 13. Reproducibility and Backup

A dedicated research backup was created.

## Saved contents

The reproducibility package includes:

- `results/kaggle/`
- `data/`
- raw experiment logs,
- source-code snapshot,
- environment metadata,
- Git revision,
- Git status,
- source diff,
- Python package list,
- GPU information,
- serialized analysis state,
- SHA-256 file manifest.

The backup inventory found the following completed benchmark result files:

```text
streamingbench_10_kv500
streamingbench_10_kv1000
streamingbench_10_kv2000
streamingbench_10_kv4000
streamingbench_10_kv6000
streamingbench_10_kv50000

streamingbench_50_kv4000
streamingbench_50_kv6000
streamingbench_50_kv50000
```

The research archive contained:

```text
144 files
ZIP integrity: PASS
```

A separate full Kaggle working-directory archive was also generated containing:

```text
445 files
ZIP integrity: PASS
```

The full archive included the repository, benchmark outputs, logs, downloaded shard, backups, and Kaggle notebook source artifact.

---

# 14. Current Research Status

| Component | Status |
|---|---|
| LLaVA-OneVision-0.5B loading | Complete |
| HERMES streaming inference | Complete |
| KV-cache compression validation | Complete |
| RoPE / Transformers compatibility investigation | Complete |
| Official/fidelity inference restoration | Complete |
| Custom-video smoke test | Complete |
| StreamingBench 10-video subset | Complete |
| KV=500 evaluation | Complete |
| KV=1000 evaluation | Complete |
| KV=2000 evaluation | Complete |
| KV=4000 evaluation | Complete |
| KV=6000 evaluation | Complete |
| KV=50000 large-budget control | Complete |
| 10-video six-budget ablation | Complete |
| Wilson confidence intervals | Complete |
| 10-video paired comparison | Complete |
| 50-video benchmark construction | Complete |
| 50-video KV=4000 evaluation | Complete |
| 50-video KV=6000 evaluation | Complete |
| 50-video KV=50000 evaluation | Complete |
| 50-video task analysis | Complete |
| Efficiency analysis | Complete |
| Reproducibility backup | Complete |
| Full 498-video StreamingBench | Pending |
| Exact original LLaVA baseline | Pending |
| Scaled paired significance analysis | Pending |
| Final paper-style report | In progress |

---

# 15. Remaining Experiments and Future Work

## 15.1 Full StreamingBench evaluation

The current primary benchmark contains 50 of approximately 498 videos.

The next major reproduction step is the full benchmark.

A practical strategy is to process StreamingBench in shards rather than storing all videos simultaneously.

Planned target:

```text
~498 videos
~2490 questions
```

## 15.2 Exact LLaVA-OneVision baseline

The current KV=50000 configuration is not equivalent to the original non-HERMES LLaVA-OneVision inference path.

A proper baseline experiment should evaluate the same questions with the base model without the HERMES cache-management mechanism.

This will allow a cleaner decomposition of:

- backbone/model errors,
- streaming-pipeline effects,
- HERMES compression effects.

## 15.3 Paired 50-video analysis

The next statistical comparison should merge predictions by:

```text
video_id + question
```

for:

```text
KV=4000
KV=6000
KV=50000
```

Useful categories include:

- all configurations correct,
- all configurations wrong,
- compressed HERMES correct / large-budget wrong,
- large-budget correct / compressed HERMES wrong.

This will identify candidate compression-sensitive examples.

## 15.4 Compression-specific error taxonomy

The existing error taxonomy is descriptive.

A stronger analysis will classify only examples where prediction correctness changes between memory settings.

This can answer questions such as:

- Are temporal questions more sensitive to compression?
- Are fine-grained visual attributes preferentially lost?
- Does compression remove redundancy without harming relevant history?
- Are some tasks improved when stale context is discarded?

## 15.5 Repeatability

Where computationally feasible, repeated runs or controlled seed experiments should be considered to test whether observed differences are stable.

## 15.6 Paper-level comparison

The final reproduction report should distinguish clearly between:

- the original HERMES paper's published full-benchmark results,
- the current Kaggle subset reproduction,
- hardware differences,
- implementation/environment differences,
- additional ablations introduced in this project.

---

# 16. Planned Final Report Structure

The final thesis/report chapter can be organized as follows:

1. Introduction
2. Streaming Video Understanding Background
3. HERMES Architecture
4. Hierarchical KV-Cache Memory
5. Reproduction Environment
6. Implementation and Compatibility Challenges
7. Reproduction Fidelity Verification
8. Experimental Methodology
9. KV-Budget Ablation
10. StreamingBench Evaluation
11. Accuracy-Memory-Latency Trade-off
12. Task-Level Analysis
13. Error Analysis
14. Statistical Analysis
15. Comparison with HERMES Paper
16. Limitations
17. Future Research Directions
18. Conclusion

---

# 17. Research Notes and Interpretation Constraints

This document is a **living research log** and should continue to be updated as experiments are completed.

The following interpretation rules should be maintained throughout the project:

1. **Do not call KV=50000 the original LLaVA baseline.**
   It is a large-budget HERMES control.

2. **Do not attribute an error directly to compression without a paired comparison.**
   Shared errors may originate from the base model.

3. **Do not compare the 10-video or 50-video accuracy directly with the paper's full-dataset accuracy as if they were equivalent experiments.**

4. **Report hardware when discussing latency or memory.**
   The current experiments use a Tesla T4, while published results may use different accelerators.

5. **Treat very small task categories cautiously.**
   Some task-level accuracies are based on only 2–5 questions.

6. **Preserve raw CSVs and logs as the authoritative experimental record.**
   Notebook variables and pickled objects are secondary conveniences.

7. **Keep the exact Git commit and package revisions with every reproducibility release.**

---

## Current Research Takeaway

The reproduction has progressed beyond a basic engineering validation.

The current 50-video experiment provides evidence that HERMES can constrain streaming KV-cache growth to approximately 4K–6K tokens while maintaining comparable VideoQA accuracy to a much larger 50K cache setting.

On the evaluated 250 questions:

```text
KV=4000: 57.2% accuracy, 4.729 GB max reported GPU memory
KV=6000: 57.2% accuracy, 4.796 GB max reported GPU memory
KV=50000: 55.2% accuracy, 11.872 GB max reported GPU memory
```

The strongest current result is therefore not that compression improves accuracy, but that **substantial memory and latency reductions were achieved without an observed accuracy penalty on the evaluated subset**.

The next stage is to determine whether this finding remains stable on the full benchmark and against the exact non-HERMES LLaVA-OneVision baseline.

---

# 18. Literature Context and Related Work

> *Sourced from the [Comprehensive Technical Research Report](HERMES_Comprehensive_Technical_Research_Report.md). Full bibliographic details, including author lists and venue information, are available in that document.*

## 18.1 Streaming Video Understanding and KV-Cache Management

| Paper | Core Contribution |
|---|---|
| **HERMES** (Zhang et al., 2026) | 3-tier hierarchical KV-cache pruning with summary-token aggregation — the central reference for this reproduction |
| **InfiniPot** (Qualcomm / Hanyang, 2024–2025) | Context-Aware Pruning (CaP-G + CaP-Q) for multi-hop reasoning; demonstrates layer hit-rate dynamics |
| **StreamFlow** (2026) | Dynamics-aware GOP buffering with Visual Attention Score (VAS) injection to counteract attention drift |
| **StreamKV** (Chen et al., 2025) | Segment-level in-context KV retrieval for streaming QA |
| **Streaming Long Video** (Qian et al., NeurIPS 2024) | Long streaming video modeling via LLMs |
| **DispidER** (Qian et al., CVPR 2025) | Disentangled real-time perception, decision, and reaction |
| **ReKV** (Di et al., 2025) | Retrieval-augmented KV offloading — external CPU storage with query-time retrieval |
| **StreamingTOM** (Chen et al., CVPR 2026) | Dynamic visual token merging and pruning |
| **LM-Infinite** (Han et al., NAACL 2024) | Zero-shot extreme length generalization with static cache attention masks |

## 18.2 Foundational Multimodal Models

| Paper | Core Contribution |
|---|---|
| **Qwen2.5-VL** (Bai et al., 2025) | Dynamic-resolution ViT with 3D M-RoPE (temporal, height, width coordinates) |
| **Qwen3-VL** (Bai et al., 2025) | 235B-A22B MoE; 39-language OCR; 57.0% on MMLongBench-Doc |
| **LLaVA-NeXT / OneVision** (Li et al., 2024–2025) | Visual projection architecture, multi-image and video SFT — the backbone used in this reproduction |
| **InternVL 1.5** (Chen et al., 2024) | Open-source multimodal alignment with high-resolution ViT scaling |
| **Gemini 2.5** (Comanici et al., Google DeepMind, 2025) | Frontier agentic reasoning and safety evaluations |
| **MiniCPM** (Hu et al., 2024) | Small language model scaling with high-density tokenizers |

## 18.3 Datasets and Benchmarks

| Benchmark | Focus |
|---|---|
| **StreamingBench** | Streaming video QA — used in this reproduction |
| **EgoSchema** (Malik Group, UC Berkeley) | Long-horizon egocentric temporal QA with rigorous human verification |
| **Ego4D** (Grauman et al., 2022–2024) | 3,000-hour egocentric perception dataset |
| **OVO-Bench** (Li et al., 2025) | Online real-time streaming evaluation (SSR, CRR) |
| **MovieNet** (Huang et al., ECCV 2020) | Narrative long-form video structure |
| **Video-MME** (Fu et al., 2024–2025) | Multimodal video evaluation across short, medium, and long inputs |

---

# 19. HERMES Deep Mechanistic Analysis

> *Synthesized from the [Technical Research Report](HERMES_Comprehensive_Technical_Research_Report.md), Report C.*

## 19.1 Layer-Wise Attention Dynamics

HERMES exploits the natural stratification of attention allocation across transformer layer depth:

- **Shallow Layers (Sensory Memory, Layers 0–5):** Over 80% of attention mass concentrates on the most recent chunk. These layers function as a sensory buffer capturing high-frequency spatial features. Older tokens can be pruned with minimal impact on semantic reasoning.

- **Middle Layers (Working Memory, Layers 6–20):** Recency bias moderates. Attention distributes across recent tokens and intermediate semantic representations, tracking ongoing state changes and multi-frame actions.

- **Deep Layers (Long-Term Memory, Layers 21–31):** Recency bias disappears entirely. Attention becomes sparse and rhythmic, forming periodic peaks at frame patch boundaries (e.g., every 196 tokens). These peaks identify "anchor tokens" that capture the core semantic content of entire frames.

## 19.2 Hierarchical KV-Cache Management Formulation

HERMES calculates a layer-dependent token retention score for each token $i$ at layer $l$:

$$S_i^{(l)} = \alpha_l \cdot \mathcal{R}_i + (1 - \alpha_l) \cdot \mathcal{A}_i^{(l)}$$

where:

- $\mathcal{R}_i = \exp(-\gamma \cdot (T - t_i))$ — exponential recency score
- $\mathcal{A}_i^{(l)} = \frac{1}{|Q|} \sum_{q \in Q} A_{q, i}^{(l)}$ — accumulated attention score
- $\alpha_l \to 1.0$ in shallow layers (recency priority), $\alpha_l \to 0.0$ in deep layers (attention-peak priority)

Tokens are ranked by $S_i^{(l)}$ within each layer and the lowest-scoring tokens are evicted once the cache exceeds the assigned memory budget.

## 19.3 Streaming Ingestion Pipeline

```
Streaming Video Ingestion Pipeline (HERMES)
========================================================================================
Input Video Stream: ... [Frame t-2] ---> [Frame t-1] ---> [Frame t] (Chunk Arrival)
                               |
                               v
Visual Patch Projection:  X_v = ViT_Patch_Embed(Frame_t)  [e.g., 196 tokens/frame]
                               |
                               v
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ Layer 0-5  [Sensory Memory]:                                                         │
│   - Attention profile: Extreme Recency Bias                                          │
│   - Eviction: Low S_i^(l) (Old frames purged, latest chunk fully preserved)          │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           v
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ Layer 6-20 [Working Memory]:                                                         │
│   - Attention profile: Hybrid Recency + Semantic Tracking                            │
│   - Eviction: Balanced S_i^(l) (Recent window maintained + salient history)          │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           v
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ Layer 21-31 [Long-Term Memory]:                                                      │
│   - Attention profile: Sparse Rhythmic Peaks (Anchor Tokens)                         │
│   - Eviction: Keep top-K periodic anchor tokens across all historical frames         │
│   - Aggregation: Low-scoring tokens mean-pooled into Summary Token (k_sum, v_sum)    │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           v
Cross-Layer Memory Smoothing → Positional Re-Indexing → Query Arrival (TTFT < 30 ms)
========================================================================================
```

## 19.4 Cross-Layer Memory Smoothing

Evicting tokens independently across layers can disrupt feature representations. If token $i$ is retained in Layer 26 as an anchor but pruned in Layer 8, the upper layer loses its lower-level feature pathway.

HERMES propagates importance scores backward through the network:

$$\tilde{S}_i^{(l)} = S_i^{(l)} + \sum_{k > l} \lambda_k \cdot \tilde{S}_i^{(k)}$$

Smoothing coefficients: $\lambda_{shallow}=0.1$, $\lambda_{middle}=0.3$, $\lambda_{deep}=0.4$.

## 19.5 M-RoPE Positional Re-Indexing

Pruning intermediate tokens creates non-contiguous gaps in the position index sequence, which introduces phase shifts in the relative attention distances for newly arriving tokens.

HERMES counteracts this with a bijective re-indexing map:

$$\tilde{m}_i = \phi(m_i) = \text{rank}(m_i \in \mathcal{M}_{retained})$$

This preserves contiguous index sequences, maintaining positional consistency during generation.

## 19.6 Summary Token Aggregation

Non-anchor tokens evicted in deep layers are not purged entirely. Their key and value representations are mean-pooled into a summary token:

$$k_{sum}^{(l)} = \frac{1}{|\mathcal{E}_l|} \sum_{j \in \mathcal{E}_l} k_j^{(l)}, \quad v_{sum}^{(l)} = \frac{1}{|\mathcal{E}_l|} \sum_{j \in \mathcal{E}_l} v_j^{(l)}$$

The summary token is appended to the layer's KV-cache, ensuring cumulative background context remains accessible.

---

# 20. Cross-Paper Technical Comparison

> *Complete comparison profiles from the [Technical Research Report](HERMES_Comprehensive_Technical_Research_Report.md), Report D.*

| Dimension | HERMES | InfiniPot | StreamFlow |
|---|---|---|---|
| **Objective** | Unbounded streaming video QA under fixed memory | Multi-hop reasoning context retention in long documents | Visual attention drift prevention and encoding redundancy reduction |
| **Backbones** | LLaVA-OV-7B, Qwen2.5-VL-7B | LLaMA-3-8B, Mistral-7B | Qwen3.5-9B |
| **Training** | Training-free (plug-and-play) | Training-free pruning | Hybrid (frozen MLLM + trained compressor) |
| **Memory** | 3-tier internal KV hierarchy | Dual-scoring KV-cache (CaP-G + CaP-Q) | Mid-term GOP buffer + latent long-term store |
| **Selection** | Recency (shallow) / attention spikes (deep) | Global query hit-rate scoring | Pixel temporal residuals / cosine similarity |
| **Positional** | Contiguous M-RoPE re-indexing | Static RoPE preserved | Anchor I-frame chronological sorting |
| **Memory Footprint** | Bounded & constant (< 20 GB across 10⁴ frames) | Bounded (4K–8K budgets) | 21.1% peak GPU reduction |
| **TTFT** | < 30 ms (10× faster than retrieval) | Low prefill latency over 4K tokens | 50.4% end-to-end latency reduction |
| **Key Results** | +11.4% accuracy on streaming benchmarks | 49.75% on HotpotQA | 67.73% on StreamingBench |

---

# 21. Evolution of the Research Field

```
Evolutionary Roadmap of Long-Context Multimodal Systems
===================================================================================================
Phase 1: Offline Video Modeling (Pre-2023)
  - Uniform sampling (16-32 frames), full prefill
  - Quadratic attention complexity O(T²), OOM failures on long inputs
                                   │
                                   ▼
Phase 2: Context-Window Scaling (2024)
  - Attention window expansion via 3D M-RoPE (Qwen2-VL, Qwen2.5-VL to 32k-256k tokens)
  - High prefill latency and unbounded memory growth under continuous streaming
                                   │
                                   ▼
Phase 3: Query-Guided KV-Cache Pruning (2024-2025)
  - Selective pruning (SnapKV, InfiniPot CaP-Q) effective for static multi-hop QA
  - Fails in streaming: cannot predict future queries during ingestion
                                   │
                                   ▼
Phase 4: Retrieval-Augmented Video Offloading (2025)
  - External storage architectures (ReKV): offloads KV-cache to CPU/disk
  - Resolves GPU memory limits, but retrieval introduces high latency (TTFT > 0.60 s)
                                   │
                                   ▼
Phase 5: Internal Hierarchical & Dynamics-Aware Architectures (2026 — Frontier)
  - HERMES: Layer-wise attention dynamics (Sensory, Working, Long-Term anchors)
  - StreamFlow: Dynamics-aware GOPs and online VAS injection
  - Convergence: Sub-30ms latency with bounded memory and high semantic retention
===================================================================================================
```

---

# 22. Reproduction Audit and Evidence Assessment

> *Sourced from the [Reproduction Audit](HERMES_Reproduction_Audit_and_Next_Research_Plan_2026-10-09.md), prepared 9 October 2026.*

## 22.1 Executive Assessment

**Main finding.** On the documented 50-video / 250-question subset, HERMES with 4,000 or 6,000 cache-budgeted tokens answered 143/250 questions correctly (57.2%), while a 50,000-token HERMES control answered 138/250 (55.2%). The 4K and 6K settings used much less reported GPU memory and had lower TTFT.

**Measured trade-off against the 50K control:**

- **60.2%** lower highest logged GPU memory
- **48.2%** lower median TTFT
- **92.0%** fewer cache positions at the logged maximum
- **+2.0 pp** observed accuracy difference (point estimate, not a demonstrated causal improvement)

**Verdict:** This is substantive engineering and empirical progress, but best described as a **successful subset reproduction and systems study**, not yet a fully audited reproduction of every component in the HERMES paper.

## 22.2 Evidence Grading System

| Grade | Meaning |
|---|---|
| **A** | Notebook directly corroborated — executable cell contents or explicit saved output |
| **B** | Research-log reported — present in project log, consistent with notebook summaries |
| **C** | Analytic interpretation — reasoned inference from A/B evidence |
| **D** | Unverified — requires further artifacts or testing |

## 22.3 Source Materials Inspected

| Asset | Establishes | Cannot Establish |
|---|---|---|
| Research project log | Researcher-reported workflow, configurations, interpretation | Independent proof of saved CSV values |
| Kaggle notebook (191 cells) | Actual procedures and reported outputs | Not a self-contained executable repo |
| HERMES paper (previously uploaded) | Paper methodology and baselines | Does not validate the Kaggle implementation |

## 22.4 Important Missing Artifacts

The project log records two successful ZIP integrity checks, but neither ZIP has been uploaded for independent audit. The notebook references Kaggle paths (`/kaggle/working/HERMES/`) for CSVs, logs, and figures that are not locally available. Specific required artifacts:

1. `source_changes.diff` and `video_qa/base.py` from the actual experiment commit
2. All three 50-video `1_0.csv` files and corresponding `.log` files
3. `streamingbench_50_kaggle.json`
4. `environment.json`, `pip_freeze.txt`, `git_commit.txt`, `git_status.txt`
5. SHA-256 manifest and research ZIP

## 22.5 Code-Path Review

### Correctly working subsystems (per saved outputs)

- Model loads on CUDA and generates responses
- Timestamped videos processed in chunks
- KV compression appears in logs when budgets exceeded
- Cache maxima conform to budget + 13-token prefix
- 50-video batches produce all 250 expected result rows
- The notebook extracts `qa_acc`, task classifications, runtime measurements, and figures

### Not yet proven

- Exact semantics of the modification to `video_qa/base.py`
- Equivalence of the final repository tree to official HERMES
- Unit tests of layer partitioning, pseudo-query attention scoring, cross-layer smoothing, summary pooling, and rotary delta correction in isolation
- Exact definition of memory and TTFT instrumentation within inference code
- Separation of conversation history from gold labels for all benchmark calls

---

# 23. Risks, Inconsistencies, and Open Issues

> *From the [Reproduction Audit](HERMES_Reproduction_Audit_and_Next_Research_Plan_2026-10-09.md), Section 11.*

| Priority | Issue | Consequence | Resolution Required |
|---|---|---|---|
| **Critical** | `video_qa/base.py` remains modified per `git status` | Unverified change may affect evaluation, prompting, or inference | Inspect full `source_changes.diff`; explain/diff-test every functional change |
| **Critical** | No exact non-HERMES baseline | Cannot isolate benefit against base LLaVA | Run native baseline with same questions, times, and sampling |
| **High** | Single nonrandom 50-video shard | Limited generalisability; extreme task imbalance | Add stratified/random independent shards, then full set |
| **High** | Question-level uncertainty ignores video clustering | Intervals may be too optimistic | Paired video-cluster bootstrap or hierarchical analysis |
| **High** | No completed 50-video paired table | Equal totals may hide significant answer swaps | Join 250 exact records across three budgets |
| **High** | "50K = no compression" can be misleading | 79 logged compressions in 50-video control | Consistently label as "near-uncompressed HERMES control" |
| **High** | Metric definitions not independently audited | "max GPU memory" and TTFT may omit important costs | Inspect source instrumentation; add CUDA peak + end-to-end timers |
| **High** | Gold-answer history contamination not formally ruled out | Would compromise the meaning of accuracy if gold answers leak | Trace actual history-writing and prediction-input code path |
| **Medium** | Some saved-output cells lack execution counts | Ambiguity in chronological rebuild | Fresh-kernel run and exported execution manifest |
| **Medium** | Conditional skip checks file non-emptiness only | Partial/old CSV could be reused | Validate 250 unique keys, expected IDs, completion marker |
| **Medium** | Individual HERMES mechanisms not ablated locally | Cannot determine which component drives benefits | Ablate smoothing, summaries, position policy, importance scoring |
| **Medium** | Reported TTFT excludes unspecified components | Incomplete real-time claims | Measure ingestion cost, latency percentiles, total wall time |

**Integrity note:** No contradiction was found between the main accuracy rows reported in the log and the corresponding notebook CSV-summary outputs.

---

# 24. Phased Next-Stage Research Plan

> *From the [Reproduction Audit](HERMES_Reproduction_Audit_and_Next_Research_Plan_2026-10-09.md), Section 12. The plan is deliberately gated: do not spend substantial GPU resources on the full dataset until cheap code and analysis checks pass.*

## Phase 0 — Recover and Freeze the Real Executable Experiment (No GPU)

1. Import the full backed-up HERMES repository/source snapshot and `source_changes.diff`
2. Diff the modified `video_qa/base.py` against recorded upstream HEAD
3. Inspect all modified source for leakage from reference answers into model inputs
4. Verify no temporary "disable key rotation" patch survived in cache code
5. Record SHA-256 for effective configuration, model identity, source files, annotation file, and CSVs
6. Convert the exploratory notebook into a canonical `setup → run → analyse → export` workflow
7. Create an experiment manifest with all provenance fields

**Gate 0 pass:** Every functional source deviation understood/documented; no gold-label leakage; exact executable environment recoverable.

## Phase 1 — Statistical Re-Analysis of Existing 50-Video CSVs (CPU-Only)

1. Load all three prediction CSVs; validate 250 rows, 50 videos, 5 QA/video, unique keys
2. Recompute accuracy directly from saved gold and predictions
3. Construct 4K ↔ 6K ↔ 50K paired correctness tables and discordance counts
4. Apply exact paired test as sensitivity analysis; bootstrap video-level paired differences
5. Report effect size and confidence intervals for each contrast
6. Build a 30–50 example qualitative casebook from discordances
7. Verify that the 10-video pilot is (or is not) nested in the 50-video set

**Gate 1 pass:** No missing/duplicated/misaligned questions; difference estimates and CIs reproducible from CSVs.

## Phase 2 — Establish Honest Controls and Component Fidelity (GPU)

1. Run **native LLaVA-OneVision-0.5B without HERMES** at matched sampling/questions
2. Retest HERMES 4K, 6K, 50K using the locked clean driver
3. Add **FIFO/sliding-window** cache retention at the same GPU/token budgets
4. Ablate **cross-layer smoothing**, **summary-token aggregation**, **attention-based retention**, and **position-re-indexing** separately
5. Unit-test RoPE/M-RoPE correction against controlled reference recomputation
6. Isolate streaming prefilling, compression overhead, query-time TTFT, and total QA response time

**Gate 2 pass:** At least one matched native baseline, one simple budget-matched compression baseline, and a documented source-fidelity audit.

## Phase 3 — Broader and More Representative Evaluation (GPU, Shard-Wise)

1. Source additional official StreamingBench video shards beyond the 201–250 block
2. Construct a reproducibly selected independent validation shard
3. Re-run strongest configurations from Phases 1–2
4. Evaluate full 498-video benchmark if access and compute allow
5. Report both micro accuracy and task-specific effects across video durations and compression events

**Gate 3 pass:** Results stable across non-overlapping evaluation shards; statistically grounded trade-off intervals.

## Phase 4 — Research Extension (Only After Baseline Evidence Is Credible)

Select an extension based on observed cases where the full model succeeds but compressed memory fails. Evaluate a minimal change first, use targeted ablation and independent holdout videos.

---

# 25. Experimental Design Specifications

> *From the [Reproduction Audit](HERMES_Reproduction_Audit_and_Next_Research_Plan_2026-10-09.md), Section 13.*

## 25.1 Mandatory Controls

| ID | Configuration | Scientific Role |
|---|---|---|
| C0 | Native LLaVA-OV-0.5B on matched questions and frames | True backbone reference — **currently missing** |
| C1 | HERMES 50K with measured compression count | Large-budget HERMES control |
| C2 | HERMES 6K | Paper-style larger token budget |
| C3 | HERMES 4K | Current likely efficient operating point |
| C4 | Simple fixed 4K FIFO/sliding-window retention | Separates hierarchical selection from merely limiting budget |
| A1 | HERMES 4K without cross-layer smoothing | Attribution to memory alignment |
| A2 | HERMES 4K without summary-token aggregation | Attribution to long-term compressed memory |
| A3 | HERMES 4K with alternative importance policy | Attribution to depth-specific token selection |
| A4 | Lazy vs eager positional re-indexing | Position-fidelity/runtime trade-off |
| X1 | 500/1K/2K at sufficient sample scale | Test whether surprisingly high pilot accuracy generalises |

**Fairness requirements:** Same video set, annotation JSON, model checkpoint, seed, FPS, chunking, prompt, question-time cut-off, image preprocessing, and QA parser across all compared configurations.

## 25.2 Per-Question Output Schema

Save per-question results with at least:

```text
run_id, model_id, repo_sha, source_diff_sha, data_sha,
video_id, question_id, question, task, query_time_s,
gold_choice, prediction_text, parsed_choice, correct,
kv_budget, sampled_frames_seen, compression_events_so_far,
cache_length_at_query, ttft_s, end_to_end_query_s,
gpu_peak_allocated_gb, gpu_peak_reserved_gb
```

## 25.3 Evaluation Metrics

- **Accuracy:** micro overall, per task with $n$, macro only with caveats, per-duration band
- **Paired robustness:** win/loss/tie by question, video-cluster bootstrap CI, exact paired p (exploratory), 4K↔6K agreement rate
- **Efficiency:** peak allocated and reserved VRAM, per-question TTFT percentiles, total wall time/video, tokens/s, compression frequency
- **Memory quality:** cache length, retained-frame ages, summary-token counts
- **Reproducibility:** input hashes, package lock, source code diff, machine/GPU, run manifest

## 25.4 Suggested Acceptance Criteria

- **Completeness:** 100% expected video/QA keys, no duplicate rows, no silent dropped failures
- **Validity:** Same run manifest across compared methods except intended treatment variables
- **Control coverage:** True backbone and equal-budget FIFO available or honestly marked infeasible
- **Statistics:** Paired cluster-aware interval; predeclared non-inferiority margin (e.g., 3 pp accuracy loss)
- **Efficiency:** Lower memory and meaningful latency reduction with standardized instrumentation

---

# 26. Candidate Research Extensions

> *From the [Reproduction Audit](HERMES_Reproduction_Audit_and_Next_Research_Plan_2026-10-09.md), Section 15 and the [Technical Research Report](HERMES_Comprehensive_Technical_Research_Report.md), Reports F–H. These are hypotheses to consider only after code-fidelity and matched-baseline stages are complete.*

## 26.1 Critical Research Gaps Identified

| Gap | Status | Opportunity |
|---|---|---|
| **Retention of fine-grained micro-events** | Partially addressed by summary tokens, but individual micro-events cannot be recovered from pooled state | Dual-path memory combining motion anomaly detectors with semantic anchor extraction |
| **Autoregressive visual attention drift** | StreamFlow addresses via VAS + external GOP latents, but requires trained compressors | Training-free decoding hooks that dynamically adjust attention logits for cached visual anchors |
| **Audio-visual temporal synchronization** | Unresolved — cache eviction is purely vision-centric | Multi-modal cross-attention gating with audio event detectors modulating visual token retention |

## 26.2 Candidate Directions

### Direction 1 — Event-Sensitive Preservation of Short-Lived Evidence

Detect temporal change/novelty across sampled frames and reserve a small portion of the KV budget for rare event tokens. Compare against HERMES, StreamForest, TimeChat-Online, and StreamMem.

### Direction 2 — Per-Layer Adaptive Budget Allocation

Allocate KV slots across layers based on stable online signals (attention concentration, video novelty) rather than equal fixed budgets. Verify against closest methods before claiming novelty.

### Direction 3 — Confidence-Controlled Memory Degradation

Inexpensive online cues choose one of several predetermined compression levels without re-encoding historical video. Test quality-memory curve, switching overhead, and false trigger rates.

### Direction 4 — Decoding-Time Visual Focus Calibration (EDMI)

When Visual Attention Score drops below threshold $\tau$, apply dynamic logit adjustment to historical anchor tokens and summary tokens within the existing cache:

$$\tilde{S}_{t, i}^{(l, h)} = \begin{cases} S_{t, i}^{(l, h)} + \alpha \cdot (\tau - VAS_t) \cdot \Omega_i, & \text{if } i \in \mathcal{V} \text{ and } VAS_t < \tau \\ S_{t, i}^{(l, h)}, & \text{otherwise} \end{cases}$$

**Note:** This is a research idea (Entropy-Guided Dynamic Memory Injection), not a validated original contribution. Avoid adopting its novelty claims or performance assumptions without direct literature/code verification.

### Decision Rule

Choose the simplest candidate that (a) addresses reproducible compressed-only failures, (b) is not already implemented by close competitors, (c) has measurable outcomes on held-out videos, and (d) fits single-T4 or realistically accessible GPU resources. Document expected failure modes and falsifiable success criteria before coding.

---

# 27. Deliverables and Completion Criteria

> *From the [Reproduction Audit](HERMES_Reproduction_Audit_and_Next_Research_Plan_2026-10-09.md), Section 16.*

| Priority | Deliverable | Completion Test |
|---|---|---|
| **P0** | `REPRODUCTION_PROVENANCE.md` | Every source change categorised; no leakage; git/runtime fingerprints archived |
| **P0** | Clean executable reproduction driver | One fresh restart reproduces a smoke test and verifies cache/key states |
| **P1** | `streamingbench_50_paired_correctness.csv` | Exactly 250 correctly aligned unique QA rows |
| **P1** | `streamingbench_50_pairwise_stats.md` | Exact discordances + clustered CIs + effect sizes |
| **P1** | `error_casebook.md` | Each analysed difference annotated and independently reviewable |
| **P2** | Non-HERMES LLaVA reference result | Identical matched protocol or clearly delimited feasibility constraints |
| **P2** | Equal-budget FIFO and component ablations | Budget/accuracy/runtime tables on same test cases |
| **P3** | New non-overlapping validation shard | Published sampling manifest + task distribution + results |
| **P3** | Full benchmark (if feasible) | Transparent split, input count, hardware, and official-protocol comparison |
| **P4** | Research novelty matrix and proposal | Closest-work analysis, falsifiable innovation, minimum viable experiment |
| **P4** | Final paper-style reproducibility report | Figures, tables, assumptions, negative results, and archive links |

### Suggested Session Order

1. **Session 1 (CPU-only):** Open Kaggle backup; review `video_qa/base.py` diff; verify CSV schema/row IDs; compute all 250-question paired contrasts; identify compression-sensitive videos.
2. **Session 2 (Minimal GPU):** Run short deterministic 4K/6K tests from clean environment; test RoPE correctness; run a small matched native-LLaVA baseline.
3. **Session 3 (Confirmation):** Finalise matched baseline plus FIFO and 1–2 mechanism ablations; decide whether 4K, 6K, and small-budget variants warrant full-dataset compute.
4. **Session 4+:** Broader shards, full evaluation, and research extension selection based on verified failure cases.

---

> *This document is a **living research log**. Future updates should append new experiments, additional baselines, analysis results, and conclusions with dates, experiment IDs, input hashes, and evidence status — without overwriting historical findings.*

---

# 28. Artifact Intake and Verification Update — 13 October 2026

## 28.1 Scope and provenance

This update records an audit of the **43 newly added, currently untracked Git files** and treats `notebooks/archive/kaggle/harmes-redep-chp1.ipynb` as the latest executed notebook record. The notebook contains 201 cells (175 code cells; 174 with recorded execution counts) and was last modified locally on 13 October 2026 after a Kaggle execution dated 12 October 2026.

The added bundle contains:

- **25 tabular/raw-result artifacts** under `results/kaggle/`, including per-question prediction CSVs, aggregate summaries, task/duration analyses, and a 10-video paired-test table;
- **8 PNG figures** derived from the saved tables;
- **7 StreamingBench inference logs** (six 10-video budget runs and the 50-video 4K run); and
- **3 custom-video smoke-test logs** for 500, 4K, and 50K budgets.

The raw prediction CSVs are now the primary local evidence for the reported accuracy values. The aggregate CSVs and figures are reproducible summaries of those rows, subject to the limitations below.

## 28.2 File-level verification findings

| Artifact group | Verification result | Interpretation |
|---|---|---|
| 10-video raw prediction CSVs, budgets 500/1K/2K/4K/6K/50K | Each contains 50 rows from 10 videos; no duplicate `(video_id, question)` pairs | Complete for the intended pilot set |
| 50-video raw prediction CSVs, budgets 4K/6K/50K | Each contains 250 rows from 50 videos; all three files have identical row-order metadata (`video_id`, question, answer, correct choice, task) | Valid for row-aligned paired analysis |
| 50-video identity keys | 23 repeated `(video_id, question)` pairs occur within each CSV | Do **not** join these files on only video ID + question text; use an explicit question ID, validated within-video ordinal, or the preserved row order after identity checks |
| Aggregate accuracy tables | Raw-row recomputation gives 143/250 (57.2%) for 4K, 143/250 (57.2%) for 6K, and 138/250 (55.2%) for 50K | Confirms the main reported counts |
| 10-video paired table | Recomputed/raw-table values agree with the saved 15-comparison table | Correct as a question-level exploratory analysis |
| Logs | No traceback, exception, CUDA OOM, or killed-process markers were found in the saved logs; each 10-video log contains 50 TTFT entries; the 50-video 4K log contains 250 TTFT entries | Supports successful completion of those saved runs |
| 50-video 6K and 50K logs | Not included in the newly added files | Their raw prediction CSVs support accuracy analysis, but their reported memory/TTFT values cannot be independently re-parsed from a saved raw log in this local bundle |

The legacy smoke folders are aliases rather than independent observations: `kaggle_4000` and `kaggle_4k` are byte-identical, as are `kaggle_50000`/`kaggle_50k` and `kaggle_500`/`kaggle_smoke`. They should be retained only once when packaging a final archive.

The file `results/kaggle/final_kv_ablation_table.csv` labels the 50K condition as `Baseline-50000`. This label is historically inconsistent with the project interpretation rule: it must be called the **near-uncompressed HERMES control**, not a native LLaVA baseline.

## 28.3 Newly completed 50-video paired analysis

The earlier open issue concerning a missing 50-video paired table is now partly resolved from the saved CSVs. Before comparison, all 250 rows were checked for alignment across the three budgets on video ID, question text, answer, correct choice, and task; there were zero row-order identity mismatches.

| Comparison | First-only correct | Second-only correct | Discordant questions | Both correct | Both wrong | Same predicted choice |
|---|---:|---:|---:|---:|---:|---:|
| 4K vs 6K | 2 | 2 | 4 | 141 | 105 | 241 |
| 4K vs 50K | 9 | 4 | 13 | 134 | 103 | 228 |
| 6K vs 50K | 10 | 5 | 15 | 133 | 102 | 231 |

The associated two-sided exact paired-test p-values are 1.0000 (4K vs 6K), 0.2668 (4K vs 50K), and 0.3018 (6K vs 50K). These are descriptive sensitivity analyses only: they do not account for the five correlated questions per video or for multiple comparisons.

At the video level, 4K vs 50K and 6K vs 50K each have a mean advantage of **0.1 correct answers per video** (9 videos favour the compressed setting, 4 favour the 50K control, 37 tie). For 4K vs 6K, 2 videos favour each setting and 46 tie. This supports the constrained claim that the compressed configurations have similar observed performance on this shard; it does not establish equivalence or superiority.

## 28.4 Updated evidence status and next action

The 50-video paired-analysis task is **partially complete**: row-aligned discordance counts and question-level exact tests are now available, but a durable `question_id`/ordinal key, a saved paired-correctness artifact, and a video-cluster bootstrap confidence interval are still required for a publication-quality comparison.

The priority order is therefore:

1. Write a stable 250-row paired-correctness CSV using a validated within-video question ordinal or source annotation ID.
2. Produce a paired, video-cluster bootstrap interval for 4K/6K minus 50K accuracy.
3. Recover or export the missing 50-video 6K and 50K raw logs, then re-derive their memory and TTFT summaries.
4. Rename the legacy `Baseline-50000` label in derived outputs and remove duplicate smoke-result aliases from the final release archive.
5. Continue with the already planned native non-HERMES LLaVA baseline, simple equal-budget baseline, and component ablations.

---

# 29. AutoDL Preservation and Kaggle Cross-Platform Comparison — 25 October 2026

## 29.1 Scope and canonical run

A fresh three-budget AutoDL run completed StreamingBench samples 201–250 on 25 October 2026. The canonical executed workflow is `notebooks/autodl/hermes-v2-autodl.ipynb`; its raw outputs are preserved separately from the earlier Kaggle generation under `evidence/autodl_2026-10-25/HERMES/results/`, `evidence/autodl_2026-10-25/logs/`, and `evidence/audits/`.

| Component | AutoDL value |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 SUPER, 32,760 MiB |
| Driver | 595.71.05 |
| Inference environment | Python 3.12, PyTorch 2.10.0+cu128 |
| Transformers | 4.45.0.dev0, commit `66bc4def9505fa7c7fe4aa7a248c34a026bb552b` |
| HERMES source | Commit `8d699b16a6bedb9086c1b39ec4253c6a1d1ce789`; tracked-source fidelity check passed |
| Model | `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` |
| Model snapshot | `74dd0bf867a4cda7950c17663794267c60cf4b40` |
| Sampling and decoding | 0.5 fps, streaming mode, deterministic/greedy request |
| Scope | 50 videos, 250 questions per budget, five questions per video |

The notebook checked every output row against its source `(video_id, qa_index)`, question, choices, gold answer, and correct choice. All three processes returned zero and all 250-row annotation audits passed.

## 29.2 Fresh results

| KV budget | Correct | Accuracy | AutoDL total runtime |
|---|---:|---:|---:|
| 4000 | 144/250 | 57.6% | 28.17 min |
| 6000 | 144/250 | 57.6% | 28.26 min |
| 50000 | 138/250 | 55.2% | 31.05 min |

These runtimes describe an RTX 4080 SUPER and must not be compared directly with Kaggle Tesla T4 runtimes as a hardware-independent efficiency result. Accuracy and paired correctness are summarized in `evidence/autodl_2026-10-25/exports/hermes_50_accuracy.csv`, `evidence/autodl_2026-10-25/exports/paired_50_tests.csv`, and `evidence/autodl_2026-10-25/exports/all_three_50_correctness.csv`.

## 29.3 Evidence preservation and integrity

The executed notebook SHA-256 is:

```text
8a2bd96900d2ecc6ab55a1674f69d9b1fd29fe7d0bfb23a8dd1646ac2e64d739
```

The notebook recorded the original AutoDL evidence archive as 331,830 bytes with SHA-256:

```text
ae13e9f66f2d9e8a7202d0ebb64bf761c173aa1d667cdce626dd2e72cfd01120
```

The original ZIP byte stream was not present locally. `HERMES_AutoDL_50_evidence.zip` was therefore repacked from the extracted payload after every file passed `evidence/autodl_2026-10-25/exports/manifest_sha256.csv`. CRC and per-member content-hash checks passed. The repacked archive also contains 331,830 bytes but has a distinct SHA-256:

```text
23ffbd2612c8424fcf2c295bbd3018f2a0b9560e102042235f9896c78f12e183
```

The two hashes are intentionally not treated as interchangeable. `evidence/autodl_2026-10-25/exports/kaggle_autodl_50_comparison_provenance.json` records notebook identity, raw source-CSV hashes, comparison-artifact hashes, and both archive identities.

## 29.4 Kaggle versus AutoDL alignment

Each Kaggle and AutoDL CSV was assigned a zero-based `qa_index` using its preserved within-video row order. All 250 rows per budget joined one-to-one on `(video_id, qa_index)`. Question text, choices, reference answer, correct choice, and task were required to match before predictions were compared.

| KV | Kaggle correct | AutoDL correct | Net change | Choice changes | Correctness changes | AutoDL gains | Kaggle gains |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4000 | 143 | 144 | +1 | 3 | 3 | 2 | 1 |
| 6000 | 143 | 144 | +1 | 10 | 9 | 5 | 4 |
| 50000 | 138 | 138 | 0 | 0 | 0 | 0 | 0 |

The accuracy change therefore cannot be explained by one universal prediction flip. KV=4000 has three correctness reversals; KV=6000 has nine plus one additional wrong-to-wrong choice change. KV=50000 is identical across all 250 questions.

### Correctness-changing cases

| KV | Video | QA index | Kaggle prediction | AutoDL prediction | Interpretation |
|---|---:|---:|---|---|---|
| 4000 | 183 | 2 | C, wrong | D, correct | AutoDL gain |
| 4000 | 376 | 2 | A, wrong | B, correct | AutoDL gain |
| 4000 | 266 | 4 | C, correct | `0`, wrong; raw answer `20)` | Kaggle gain / AutoDL parse failure |
| 6000 | 183 | 2 | D, correct | C, wrong | Kaggle gain |
| 6000 | 93 | 2 | D, wrong | B, correct | AutoDL gain |
| 6000 | 93 | 3 | D, correct | B, wrong | Kaggle gain |
| 6000 | 427 | 0 | A, correct | D, wrong | Kaggle gain |
| 6000 | 3 | 2 | A, wrong | B, correct | AutoDL gain |
| 6000 | 367 | 4 | D, correct | A, wrong | Kaggle gain |
| 6000 | 376 | 2 | A, wrong | B, correct | AutoDL gain |
| 6000 | 23 | 2 | D, wrong | C, correct | AutoDL gain |
| 6000 | 306 | 4 | D, wrong | A, correct | AutoDL gain |

All 13 choice-discordant rows, including the additional KV=6000 wrong-to-wrong change, are preserved in `evidence/autodl_2026-10-25/exports/kaggle_autodl_50_discordant_predictions.csv`. Aggregate counts are in `evidence/autodl_2026-10-25/exports/kaggle_autodl_50_comparison_summary.csv`.

## 29.5 Interpretation: nondeterminism remains a hypothesis

The small number of changes, their concentration in prospective-reasoning questions, and identical 50K predictions are compatible with cross-GPU numerical variation near decision boundaries. They do not prove nondeterminism as the sole cause. Greedy decoding does not guarantee bitwise-identical logits across different GPUs and software environments. In addition, the Kaggle model snapshot identity was not preserved, and no same-hardware repeated run is available.

The defensible conclusion is that both result generations support the same coarse accuracy finding, while individual predictions are not perfectly reproducible across platforms. A repeated AutoDL 4K/6K run is now scientifically useful specifically to measure this instability; it is not merely a generic random-seed ablation.

## 29.6 Prepared next-step sequence

1. **Efficiency extraction:** parse all recovered AutoDL logs for TTFT, peak allocated/reserved memory where available, compression counts, retained cache lengths, and per-question/video timing. Keep GPU-specific latency claims separate.
2. **Fidelity and repeatability:** repeat AutoDL 4K/6K to quantify prediction instability and differential-test the manual SDPA/Flash pseudo-query attention path against real transformer attentions.
3. **Budget-matched controls:** implement FIFO eviction at KV=4000 and KV=6000 on the same validated 50-video shard.
4. **Component ablations:** independently remove cross-layer smoothing, summary tokens, differentiated shallow/middle/deep retention, and positional re-indexing where valid.
5. **Generalization:** run a non-overlapping 50-video shard, then resumable shard-wise evaluation of all 498 videos if controls are satisfactory.
6. **Extension research:** consider EDMI or other extensions only after the controls establish a trustworthy baseline.

The partial native full-prefix baseline remains excluded. Long inputs must not be silently truncated to make that comparison appear complete.

---

# 30. AutoDL Efficiency Extraction — 26 October 2026

## 30.1 Reproducible extraction

`scripts/extract_efficiency.py` now derives efficiency evidence directly from the three preserved AutoDL logs and their source-aligned result CSVs. It requires exactly 250 answer segments and 50 videos per budget, checks that all budgets encode the same chunk/frame workload, and validates question identity using `(video_id, qa_index)`.

Run:

```bash
python scripts/extract_efficiency.py
```

The command writes `evidence/autodl_2026-10-25/exports/efficiency/autodl_50_efficiency_summary.csv`, `autodl_50_question_metrics.csv` (750 rows), `autodl_50_video_metrics.csv` (150 rows), and `autodl_50_efficiency_provenance.json`. Provenance records hashes of the logs, result CSVs, run summary, extractor, and generated tables. Validation confirmed all original `evidence/autodl_2026-10-25/exports/manifest_sha256.csv` entries and byte-identical CSV regeneration.

## 30.2 Extracted results

| KV budget | Correct | Accuracy | Peak allocated GiB | Median TTFT (s) | Mean TTFT (s) | P95 TTFT (s) | Max cache | Compression events | Outer elapsed | Notebook runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4000 | 144/250 | 57.6% | **4.689** | **0.0408** | 0.0405 | 0.0489 | **4,013** | 770 | 28.00 min | 28.17 min |
| 6000 | 144/250 | 57.6% | 4.735 | 0.0406 | 0.0392 | 0.0459 | 6,013 | 732 | 28.17 min | 28.26 min |
| 50000 | 138/250 | 55.2% | 11.836 | 0.0519 | 0.0588 | 0.0882 | 50,013 | 79 | 30.95 min | 31.05 min |

Every run has 250 non-missing TTFT values, 829 encoding chunks, and 11,434 encoded frames. Median answering-cache lengths are 4,013 / 6,013 / 19,613; the minimum is 209 for all three budgets. Compression occurred in 204 / 201 / 31 questions respectively.

Versus the 50K control, the 4K configuration gives **60.4% lower peak allocated memory**, **21.4% lower median TTFT**, **9.5% lower outer elapsed time**, and **92.0% lower maximum cache length**. The observed accuracy difference remains +2.4 percentage points on this convenience shard, not a demonstrated general improvement.

## 30.3 Metric boundaries

- `TTFT` is the existing LLaVA question-answering timer. It excludes video ingestion and pseudo-query compression and ends after another decoder forward on the first selected token; it is not end-to-end latency.
- Memory readings use `torch.cuda.max_memory_allocated()/1024**3`. The counter covers the process lifetime and is not reset per question or video. Reserved memory was not logged.
- Outer elapsed time comes from whole-second tqdm updates and includes video processing but not process/model startup. Notebook runtime is subprocess wall time; neither supports a hardware-independent Kaggle comparison.
- The logs do not isolate encoding or compression durations. Compression counts measure events, not their individual costs.
- These tables are derived from existing AutoDL logs, not new GPU measurements. Similar 4K/6K TTFT values preclude a claim of monotonically decreasing latency with smaller budgets.

## 30.4 Next experimental gate

Efficiency extraction is complete. The next GPU work remains an identical-environment 4K/6K repeat to quantify prediction instability and a differential test of pseudo-query attention, followed by FIFO 4K/6K controls and independent component ablations on this shard. The 50K setting remains a near-uncompressed HERMES control, not a native baseline; the incomplete full-prefix baseline stays excluded.

---

# 31. Final AutoDL Repeatability, Attention Differential, and FIFO Controls — 28 October 2026

## 31.1 Scope and provenance

The final AutoDL workflow completed the planned controls without rerunning the three preserved original HERMES configurations. It reused the hash-verified 4K/6K/50K predictions and added:

1. Same-hardware HERMES repeats at KV=4000 and KV=6000.
2. A differential test comparing the manual pseudo-query attention path with native transformer attention and a causal-masked frozen-hidden variant.
3. Budget-matched FIFO eviction controls at KV=4000 and KV=6000.
4. Consolidated accuracy, repeatability, paired-statistics, efficiency, attention, provenance, and archive artifacts.

| Provenance item | Final-control value |
|---|---|
| GPU | NVIDIA GeForce RTX 4080, 32,760 MiB; driver 595.71.05 |
| Notebook Python | 3.12.3 |
| Inference environment | Python 3.12 · PyTorch 2.10.0+cu128 · Transformers 4.45.0.dev0 |
| HERMES revision | `8d699b16a6bedb9086c1b39ec4253c6a1d1ce789` |
| Transformers revision | `66bc4def9505fa7c7fe4aa7a248c34a026bb552b` |
| Model snapshot | `74dd0bf867a4cda7950c17663794267c60cf4b40` |
| Reproduction HEAD recorded by notebook | `af79580aab9c2e58b48432cc91088d374a0e0b04` |
| Executed final notebook SHA-256 | `ae14f54b94e41f859b4c47914e4c5e40acd7d400c013d4e1960000b48697abf2` |
| Final manifest SHA-256 | `8cd1c1dddd3cde4c089f6db91d110eb80f016373be7a2e1610a6ffe72e00cd5d` |
| Final summary JSON SHA-256 | `3c9027ec47e9497fe50c71cb7189f3c1b614a367976f3abb4c4f91b61fb92c30` |
| Notebook-reported final archive SHA-256 | `6767e82c1c53d7fe5df399448ceb4a20c03cbb2188dc0d2fa57f02ba834005c3` |

The final evidence payload is stored under `evidence/autodl_2026-10-28/`. The notebook-reported ZIP byte stream was not present in the local upload, so only the extracted payload and manifest could be verified.

## 31.2 Consolidated accuracy and efficiency

All seven raw CSVs passed independent validation: 250 rows, 50 videos, five questions per video, unique positional `(video_id, qa_index)` keys, exact source question/choice/gold alignment, and agreement between parsed predicted choices and `qa_acc`.

| Method | Correct | Accuracy | Peak allocated GiB | Median TTFT (s) | Max cache | Compression events | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| HERMES 4K, original | 144/250 | 57.6% | 4.689 | 0.0408 | 4,013 | 770 | 28.17 min |
| HERMES 6K, original | 144/250 | 57.6% | 4.735 | 0.0406 | 6,013 | 732 | 28.26 min |
| HERMES 50K control | 138/250 | 55.2% | 11.836 | 0.0519 | 50,013 | 79 | 31.05 min |
| HERMES 4K repeat | 143/250 | 57.2% | 4.689 | 0.0506 | 4,013 | 770 | 31.44 min |
| HERMES 6K repeat | 143/250 | 57.2% | 4.735 | 0.0493 | 6,013 | 732 | 31.35 min |
| FIFO 4K | 144/250 | 57.6% | 4.689 | 0.0505 | 4,013 | 770 | 29.39 min |
| FIFO 6K | 144/250 | 57.6% | 4.734 | 0.0486 | 6,013 | 732 | 29.30 min |

Every run processed the same 829 chunks / 11,434 frames and produced 250 TTFT entries. Memory is the process-lifetime `torch.cuda.max_memory_allocated()` value; reserved memory was not logged.

## 31.3 Same-environment repeatability

The identical-environment repeats directly tested the nondeterminism hypothesis left open by the Kaggle–AutoDL comparison.

| KV budget | Original correct | Repeat correct | Changed choices | Changed correctness | Became correct | Became wrong |
|---|---:|---:|---:|---:|---:|---:|
| 4000 | 144 | 143 | 4 | 3 | 1 | 2 |
| 6000 | 144 | 143 | 5 | 3 | 1 | 2 |

The changed cases are preserved in `evidence/autodl_2026-10-28/exports/repeat1/repeat1_changed_cases.csv`. Most instability is concentrated in prospective- and causal-reasoning questions, consistent with numerically close decision boundaries rather than wholesale context loss.

This establishes **same-platform prediction instability** for the HERMES generation path. It does not by itself quantify the separate contribution of GPU architecture because the Kaggle model snapshot remains unpreserved; however, it makes the earlier small Kaggle–AutoDL differences much less surprising.

## 31.4 FIFO control results

The FIFO control keeps the initial prefix and newest visual tokens, retains the same positional policy, and removes pseudo-query scoring, cross-layer importance smoothing, and summary-token aggregation.

| Comparison | FIFO-only correct | HERMES-only correct | Accuracy difference | Exact paired p | Video-cluster 95% CI |
|---|---:|---:|---:|---:|---:|
| FIFO 4K vs HERMES 4K | 6 | 6 | 0.0 pp | 1.0000 | −2.4 to +2.4 pp |
| FIFO 6K vs HERMES 6K | 5 | 5 | 0.0 pp | 1.0000 | −2.4 to +2.4 pp |
| FIFO 4K vs HERMES 50K | 11 | 5 | +2.4 pp | 0.2101 | −0.4 to +5.2 pp |
| FIFO 6K vs HERMES 50K | 11 | 5 | +2.4 pp | 0.2101 | −0.8 to +5.6 pp |

The correct interpretation is therefore **budget-matched parity on this shard**. HERMES is not shown to outperform simple FIFO retention at 4K or 6K. The +2.4-point compressed-versus-50K difference remains descriptive and statistically inconclusive.

## 31.5 Pseudo-query attention differential

The attention test used a synthetic multi-token query over the 13-token initial prefix. It compared:

- **Current manual:** frozen input embeddings at every layer, no causal mask.
- **Causal frozen:** frozen input embeddings with a causal mask.
- **Native:** causal transformer attention with normal residual/MLP propagation.

| Comparison | Mean cosine | Minimum cosine | Mean absolute difference | Past top-13 overlap |
|---|---:|---:|---:|---:|
| Current manual vs native | 0.6368 | 0.2204 | 0.0316 | 1.000 |
| Causal frozen vs native | 0.7243 | 0.3564 | 0.0250 | 1.000 |
| Current manual vs causal frozen | 0.8831 | 0.7628 | 0.0146 | 1.000 |

These results quantify the known approximation rather than validating numerical equivalence. The missing causal mask has a measurable effect, and normal residual/MLP propagation accounts for a substantial remaining difference. The perfect top-13 overlap is not informative because there are only 13 past tokens; it cannot discriminate ranking quality.

## 31.6 Efficiency interpretation

The stable efficiency result is the expected memory/cache relationship:

- 4K retains at most 4,013 answering positions versus 50,013 for 50K.
- 6K retains at most 6,013 positions.
- 4K and 6K both report approximately 60% lower process-lifetime peak allocated memory than 50K.
- FIFO reaches the same 4,013/6,013 maxima without HERMES importance selection or summary tokens.

TTFT is less stable. For example, original HERMES 4K has median TTFT 0.0408 s, while the repeat has 0.0506 s under the same nominal environment and workload. Session load and process-level timing variation are plausible contributors. Future claims should prioritize replicated latency distributions and separate encoding, compression, and query-time timers.

## 31.7 Independent evidence validation and archival warnings

`scripts/validate_final_evidence.py` passed the following independent checks:

- 53/53 final manifest payload files match their recorded sizes and hashes.
- Seven prediction files pass row, key, annotation, gold, and parsed-choice validation.
- Accuracy, repeatability, FIFO discordance statistics, and video-cluster bootstrap intervals reproduce from raw CSVs.
- All seven efficiency rows reproduce from raw logs.
- Attention tables contain finite 24-layer metrics and correct summaries.
- FIFO source compiles and excludes HERMES selection/summary calls.
- Final JSON summary exactly reflects its source tables and pinned revisions.
- Executed notebook has no error outputs and records the expected environment/source/model checks.

Three archival warnings remain:

1. `evidence/autodl_2026-10-25/exports/figures/accuracy_50.png` was not repackaged.
2. `evidence/autodl_2026-10-25/exports/figures/paired_differences_50.png` was not repackaged.
3. `evidence/autodl_2026-10-25/exports/hermes_50_by_task.csv` was not repackaged.

The source copies remain in the repository, and the omissions do not affect the seven raw result files. A supplemental or corrected archive should be created before treating `evidence/autodl_2026-10-28` as fully self-contained.

The executed notebook also differs from commit `af79580`: it contains AutoDL network activation, a direct pinned PyTorch wheel installation, and a `DynamicCache` compatibility patch for the native attention reference. Its outputs validate, but it is not an unmodified clean-room rerun of the committed notebook.

## 31.8 Updated experimental gate

Completed:

- Same-environment HERMES repeatability.
- Manual pseudo-query attention differential.
- Budget-matched FIFO 4K/6K controls.
- Independent evidence validation.

Next:

1. Run one-at-a-time HERMES component ablations: cross-layer smoothing, summary tokens, differentiated layer retention, and positional re-indexing.
2. Supplement the final archive with the three omitted historical artifacts or create a versioned corrected archive.
3. Evaluate a non-overlapping 50-video shard using the validated repeat/FIFO/ablation protocol.
4. Proceed to resumable all-498-video evaluation only after component and shard-generalization evidence is available.
5. Consider EDMI or another extension only after those controls establish which HERMES components, if any, produce measurable benefits beyond simple budget restriction.


# 32. Five-stage completion and local audit — 19 November 2026

The full benchmark completed on 18 November at 23:51 China Standard Time. The uploaded archive and executed work file were independently audited locally on 19 November. The recorded GPU is NVIDIA GeForce RTX 4090, 24,564 MiB. The pinned model, official HERMES revision and Transformers revision agree with the earlier reproduction.

## 32.1 Completed stages and results

| Experiment | HERMES | Comparison | Finding |
|---|---:|---:|---|
| Samples 251–300, 4K | 148/250, 59.2% | FIFO 145/250, 58.0% | +1.2 pp, clustered interval −1.2 to +3.6 |
| Samples 251–300, 6K | 144/250, 57.6% | FIFO 143/250, 57.2% | +0.4 pp, clustered interval −2.4 to +3.2 |
| Samples 251–300, 50K | 141/250, 56.4% | Large-budget HERMES control | Completed |
| Full real-time visual benchmark, 4K | 1,555/2,495, 62.3246% | FIFO 1,546/2,495, 61.9639% | +0.3607 pp, clustered interval −0.4810 to +1.1628, exact paired p = 0.43944 |

The full comparison includes 498 videos, with 58 HERMES-only correct and 49 FIFO-only correct questions. Samples 201–250 reuse October original results and 251–300 reuse the new generalization runs. The remaining eight shards were completed for both methods. The full accuracy aggregation spans multiple sessions and hardware.

The four 4K ablations on samples 251–300 score 59.2% without smoothing, 59.2% without summaries, 58.4% with uniform layer retention and 57.6% without positional reindexing. Full HERMES scores 59.2%. Every paired ablation interval includes zero.

Real-video attention uses 16 frames, 3,136 visual tokens, 24 layers and three queries. Current-versus-native mean cosine is 0.5593 and mean retained-token Jaccard is 0.6503 at budget 256. The 216 numerical metric rows and 72 selection rows are verified. Corrected-attention QA accuracy remains unmeasured.

Interleaved timing completed 60 video runs on ten videos with three repetitions per method. Median video wall time is 165.883 s for HERMES and 164.079 s for FIFO. Compression-path totals over 30 runs per method are 54.872 s and 2.227 s. Peak allocated memory is approximately 4.689 GiB for both. Pruning and pseudo-forward timings are nested within the compression path. Repeated timing predictions use the same ten videos.

## 32.2 Recovery and audit

The shard partitions contain 250, 252, 253, 250, 250, 250, 240, 250, 250 and 250 questions. Samples 301–350 have 48 videos. Numeric-looking answers require CSV text preservation. Sample 463, question index 4, repeats the gold option in A and C, and the evaluator follows inference's first-match convention A. These fixes have been incorporated into the maintained notebook. The executed source snapshot retains earlier definitions, so fresh Run All reproducibility remains unverified.

The independent audit verifies all 2,921 archive payloads, all 53 previous payloads against local October evidence, 25 new complete runs, 1,246 video checkpoints, completion logs, source/config hashes, 18 accuracy rows, task breakdowns, paired bootstrap statistics and all 60 timing runs. The three runner revisions differ only by the recorded CSV and duplicate-option validator fixes. The three omitted historical files have been recovered in `evidence/archives/historical_evidence_supplement.zip` and match their original manifest hashes.

The executed notebook is organized under `notebooks/executed/2026-11-18_hermes-five-stage-autodl.ipynb`. The archive is stored under `evidence/archives/`, with its ignored local extraction under `evidence/local/five_stage/` and published summaries under `results/five_stage/`. The audit result is `evidence/audits/five_stage_local_audit.json` and can be reproduced with `python scripts/validate_five_stage_evidence.py`.

## 32.3 Current research position

All five execution stages are complete. The full-benchmark results leave a HERMES accuracy benefit and equivalence unestablished. They support a measured reproduction and control study under the tested model and budget. Thesis synthesis, a corrected-attention QA treatment, a feasible native baseline and clean replay verification remain open. Any original extension remains a separate research decision. [Current status and artifact index](PROJECT_STATUS.md)


## 32.4 GitHub repository organization

The repository was reorganized on 19 November 2026 for publication. AutoDL and Kaggle workflows, historical notebooks and the executed work file are under `notebooks/`. The October evidence packages are under `evidence/autodl_2026-10-25/` and `evidence/autodl_2026-10-28/`, preserving internal manifest paths. The original five-stage archive and historical supplement are under `evidence/archives/`. The local full extraction is under `evidence/local/five_stage/` and is excluded from Git. Compact new results are under `results/five_stage/`, historical Kaggle results under `results/kaggle/`, and historical Kaggle logs under `logs/kaggle/`.

Research writing, figures and literature are collected under `docs/`. Command defaults and the maintained AutoDL workflow follow the new paths. The dated executed notebooks retain their original bytes. Generated Python bytecode has been removed from Git tracking. [Repository layout](../README.md) · [Evidence index](../evidence/README.md)

# 33. Completed causal scorer screen and publication decision

## 33.1 Preserved evidence and audit

The 20 November 2026 intake adds the unchanged `evidence/archives/HERMES_causal_scorer_pilot_evidence.zip` and `notebooks/executed/2026-11-20_hermes-causal-scorer-pilot.ipynb`. The standard-library audit verifies 103 manifest payloads, 24 checkpoints, 120 predictions, sampling/source/config identities, exported tables and historical baseline agreement. The executed runner predates the later heartbeat changes; the preserved record is not rewritten as the maintained workflow.

## 33.2 Results and measured scope

FIFO, current HERMES and fresh causal HERMES each score 24/40, including 4/8 selected targets. Fresh causal scoring changes one wrong choice and zero correctness outcomes relative to HERMES. HERMES/FIFO correctness discordances split two wins each. All 40 FIFO/HERMES choices match the historical predictions. The GPU preflight reports zero native-attention difference on a single 16-frame prefix before/after forced pruning and bitwise feature-ingestion equivalence.

Replay totals are 12.398, 19.874 and 22.307 seconds for FIFO, HERMES and causal; compression totals are 0.248, 7.679 and 10.051 seconds. Peak allocated memory is about 4.671 GiB. The post-model-load phase took 327.028 seconds; shared preparation is 176.394 seconds. Installation/download/model-load costs are excluded, so this is not total rental duration or an end-to-end streaming speed comparison.

## 33.3 Scientific and publication decision

Fourteen failures are shared, including three before any prior token eviction. Supporting-cue visibility and actual causes remain to be annotated. Deprioritize causal-probe reuse as the immediate main contribution. The next step is a narrow question-only/recent-frame/feasible-native-prefix/verified-support diagnostic using existing assets if available. No validated original improvement exists yet for the intended Neurocomputing regular article. Do not launch a large benchmark grid or infer equivalence from this selected null screen.

[Analysis and publication decision](<reports/2026-11-20 causal scorer pilot analysis and publication decision.md>) · [Next diagnostic protocol](../paper/neurocomputing/next_diagnostic_protocol.md) · [Audit](../evidence/audits/causal_pilot_2026-11-20_audit.json)

## 34. Adversarial research plan and updated novelty boundary, 20 November 2026

At the user's request for a critical publication plan, rechecked primary sources and wrote the [research execution plan](../paper/neurocomputing/research_execution_plan.md). MemInStream (11 November 2026) explicitly validates evidence solvability and memory necessity using temporal evidence and recent/text-only controls. SelectStream, StreamScout, DSCache, StreamFlow and StreamClarify add close overlap for generic selective history, adaptive access, cache construction, reinjection and uncertainty gates. These primary abstract/method checks do not clear full-method novelty. The earlier 51-PDF selective ledger was not exhaustive.

The plan keeps the support/capability controls but excludes them from proposed originality. It considers generated-answer feedback as a cheap conditional causal diagnostic, then support-traced retention/readout as an alternative only if headroom exists. No harmful feedback effect or distinct new mechanism is established. Method selection requires a full-method/code comparison, simplest controls and downstream benefit before broad evaluation. Existing inspected StreamingBench data remain development evidence. Compute is divided between diagnostics, one prototype, frozen confirmation and recovery; no GPU runtime or acceptance is promised. No GPU run or new notebook was created for this planning step. Neurocomputing remains the assumed target; the user's “neuroscience” wording was interpreted in that established context.

## 35. Input/capability diagnostic implementation, 20 November 2026

Implemented [hermes-input-diagnostic.ipynb](../notebooks/autodl/hermes-input-diagnostic.ipynb) as a separate upload-alone notebook with a reproducible builder, [runner](../scripts/autodl_input_diagnostic.py) and [instructions](INPUT_DIAGNOSTIC.md). Its embedded reference is derived only from the SHA-verified completed pilot ZIP and includes immutable annotations, feature/source hashes, sampled timestamps and historical predictions. Archived Python/notebook code is not executed.

The mandatory arms reset model state per question and answer all 40 questions with no visual input, the last four frames or the last twenty frames. An optional native-prefix arm has a default 8,192-visual-token cap, context/generation reserve and VRAM checks; infeasible cases retain explicit skips without truncation. Optional support input requires reviewed, unique, pre-query sampled indices. Generated review pages cover every original sampled frame for seven priority questions; review annotations remain pending. Historical comparisons use exact shared answered identities and disclose changed input/history and sessions.

Startup can reuse a verified old environment, exact videos and SHA-matched historical feature tensors. Only missing videos are downloaded; rejected/missing features are generated in the separate work directory. Setup has private network routing and silent-process liveness; execution has stages, per-question output, heartbeat, resumable validated checkpoints, soft block-level budget and SHA-manifest evidence export including final logs. Configuration conflicts preserve previous scientific completion records. Videos/weights/tensors are excluded from the exported ZIP.

Eighteen new tests passed locally: frame/feature identity, future-input rejection, oracle validation, numerical fragmented native-decoder ingestion, question execution/resume, explicit native skips, subset pairing, workspace/config preservation, environment/asset reuse, packaging integrity and headless execution of all cells. Eleven existing pilot tests and three package-routing tests also passed. Tests use local CPU PyTorch with pinned Transformers; no new AutoDL GPU measurement, original method or publication result is established. The next step is the user's AutoDL run and support review.

## 36. Completed input diagnostic intake and next decision, 20 November 2026

Moved the user's new ZIP to `evidence/archives/HERMES_input_diagnostic_evidence.zip` and executed notebook to `notebooks/executed/2026-11-20_hermes-input-diagnostic.ipynb`, preserving exact bytes. Their SHA256 values are `f184271bd8929f2ca5dead71a1ec60e4e1b555f33f2ed66d9909e3d7e0ffa1e8` and `24df662b86955295cae4aa24a559806b72021ded6ce6a0815a0eb1ce321313bf`. Full extraction remains ignored; compact original/derived results and two original review images are published separately.

The independent standard-library audit verifies 287 payloads, 200 unique checkpoints, embedded/source/model/config identities, all selected timestamps/frame indices, fresh cache lengths, statuses, CSV tables and exact-subset historical comparisons without executing archived code. All 120 mandatory answers completed, with 14 additional native answers. Native skips are 22 configured-cap and four context-limit cases; 40 oracle cases were not requested. All eight historical feature sets were verified/reused, no answer checkpoints reused, GPU preflight passed and retained notebook errors are absent. Five new audit tests pass. Actual tensors/videos remain outside the package.

Question-only/recent-4/recent-20 score 14/25/21 out of 40. Native 10/14 matches all historical baselines with identical choices. Recent-4 versus HERMES has five wins and four losses; recent-4 versus recent-20 has six wins and two losses. Recorded post-model time is 100.961 seconds with reused features, excluding setup/download/model loading/final packaging. No general accuracy, fresh-container speed or original-method claim follows.

Reviewed saved sheets confirm the yellow addition at sample 204/q0 sampled frame 7 (14 s), where recent-4 recovers an answer that native eight-frame input misses without eviction. The 204/q3 purple overlay is visible at sampled frame 69 (138 s), resolving sparse-sheet uncertainty; the original pending review CSV is unchanged. These observations favor support plus controlled context/position/chunking experiments, with regression cases included, before the provisional past-answer feedback candidate. Full-resolution support, oracle answers, unique cause and original improvement remain pending. [Analysis and next decision](<reports/2026-11-20 input diagnostic analysis and next decision.md>) · [Audit](../evidence/audits/input_diagnostic_2026-11-20_audit.json) · [Results](../results/input_diagnostic_2026-11-20/)

## 37. Targeted context/partition diagnostic notebook, 20 November 2026

Implemented [hermes-context-diagnostic.ipynb](../notebooks/autodl/hermes-context-diagnostic.ipynb), its builder/runner and [instructions](CONTEXT_DIAGNOSTIC.md). Seven selected recovery/regression/unrecovered questions across five videos receive twelve arms, totaling 84 planned case records and up to 74 answers under the default 16,384-token cap before additional context/VRAM limits. Original-partition question-only/recent/full-prefix controls compare against exact prior input-diagnostic identities. Original/fixed-four/framewise controls test ingestion partition sensitivity. Two repeated-filler variants hold input length and last-four-frame token positions fixed. Repeated filler content is not certified neutral, and unchanged four-frame cases are null controls rather than independent effects.

Candidate-support inputs are 204/q0 sampled [6,7] and 204/q3 [69], based on analyst-reviewed sheets rather than certified human annotation. Original-resolution candidate images and full original sampled-prefix sheets are exported for checking. Source/video/model/frame identities are pinned, repeated input slots explicit, all inputs pre-query, state reset for each arm and no compression/history used. The notebook reuses verified prior assets when available, has progress/heartbeat, resumes validated checkpoints and packages final logs/maps/provenance with success/partial/failure status. It does not alter the old notebooks or executed evidence.

Fourteen local tests pass, including source/time/tail invariants, effective versus identical-input controls, exact denominators, source grouping, checkpoint/config protection, package hashes, headless execution of every cell, feature-bank mapping, CPU native-decoder chunk-partition agreement, mocked counterfactual execution/resume and contrast interpretation. Complete AutoDL GPU execution and scientific interpretation remain pending. No original method is implemented or publication gain claimed.

## 38. Completed context diagnostic intake, 20 November 2026

Preserved the new ZIP under `evidence/archives/HERMES_context_diagnostic_evidence.zip` (SHA256 `fee3165e323c0f7106688a37cb185ec390d4f831e9debdfbf0352bd72881b774`) and executed notebook under `notebooks/executed/2026-11-20_hermes-context-diagnostic.ipynb` (SHA256 `26f2ec995b044b7d1595c73945eebc0285675882a7f93bd7719b53dfa6bf2055`). Both retain uploaded bytes. Full extraction is ignored; original/derived compact tables and three unchanged review images are published separately.

The independent standard-library audit verifies all 140 payloads, 84 checkpoints, 74 answers/ten planned skips, source/model/reference/config identities, pre-query repeated source-slot maps, exact ingestion groups, fresh lengths/protected positions and complete CSV reconstruction. All 26 comparable earlier choices replay. Nineteen answered chunk-partition contrasts change zero choices. Five historical feature sets were reused; no answer checkpoints resumed; GPU preflight passes with zero checked attention error and no retained notebook errors. Five new saved-evidence tests pass. Archived code is parsed/read without execution; actual video/tensors and numerical GPU inference cannot be independently rerun from the package.

Full-prefix original/fixed/framewise arms score 1/6; opening replacement 4/6 (three recoveries/no losses); local replacement 2/6 (two recoveries/one loss). Recent-20 original/fixed score 2/7; opening 4/7 and local 2/7. Two analyst-selected support probes score 2/2. Opening content is not universally blank; 203 opens on a multicolored toy. The three full-prefix recoveries are from two source videos; repeated arms/contrasts are not independent samples. Original-resolution images confirm the yellow-block and purple-overlay candidates. This is controlled example-level headroom, not a population accuracy improvement, certified oracle or original method. Recorded post-model time is 75.330 seconds, excluding setup/download/model load/final packaging.

Refreshed targeted primary-method checks on DSCache §4.3/Appendix E, SelectStream §§3.3–3.4 and StreamScout §3.2; their implementations were not audited/reproduced. Generic independent recent caching, selective historical evidence and adaptive views have close precedents. The [next stage protocol](../paper/neurocomputing/stage_attribution_protocol.md) proposes a 2×2 construction/readout factor matrix on all 40 existing development questions plus one compact recent-only position control, with a separate optional longer-prefix 204/q3 check. No stage notebook was created in this intake. Stop repeating filler variants; evaluate existing/simple comparators before choosing one distinct intervention. [Full analysis](<reports/2026-11-20 context diagnostic analysis and next decision.md>) · [Results](../results/context_diagnostic_2026-11-20/)

## 39. Stage-attribution notebook implementation, 20 November 2026

Implemented [hermes-stage-attribution.ipynb](../notebooks/autodl/hermes-stage-attribution.ipynb), its builder/runner and [instructions](STAGE_ATTRIBUTION.md). The main screen has 200 answers across the four construction/readout visibility cells plus compact recent-4, with four optional 204/q3 long-prefix answers reported separately. H slots and R logical positions stay identical in A–D. B/D mask H during R encoding, validated against physically independent construction at the same position gap; C/D mask H at every LM call during question prefill and generation. C can still contain H information indirectly through R.

A preserves the earlier original-partition recent-20 path. Its H prefix is shared unchanged across cells. GPU gates compare all-visible native logits, independent R K/V, masked/physically removed readout through two forced decode steps, zero hidden-H/future attention at every layer and unchanged source snapshots. A/compact historical replay gates run for every question and a saved mismatch cannot be bypassed by resuming. The long A separately checks its earlier context-screen choice. Null-H cases, exact factor/position/mask/group metadata and shared construction/snapshot costs are explicit.

Fourteen local tests pass, including CPU native-decoder preflight, actual answer-function decode masks, fixed H/changed deeper R representations, null factors, checkpoint/config preservation, mismatch stop on resume, scope-separated exports, manifest integrity and headless execution of every notebook cell with exact embedded sources. Local checks use pinned Transformers; no full AutoDL GPU run, population benefit or original method is established. The notebook retains previous asset reuse/progress/resume/failure-evidence behavior and does not modify production inference or older notebooks/evidence.

## 40. Completed stage attribution, 21 November 2026

The supplied AutoDL run completed 200 main answers and four separate long-case answers. The saved evidence audit checked 271 payloads, 204 checkpoint identities, recorded mask and position traces, the exported counts and all 81 historical replays. The successful GPU preflight used a physical reference in FP32 and same-shape perturbations in FP16. The nine FP16 logit comparisons kept the same top token on the checked fixture.

The main scores were A 21/40, B 24/40, C 27/40, D 25/40 and compact recent-four 25/40. A → C is the clearest result because only answering-time history visibility changes. The remaining gain over compact is two answers and disappears without video 208. Match the construction boundary before testing a practical policy on source-separated data. [Full analysis](<reports/2026-11-21 stage attribution analysis and next decision.md>) · [Evidence audit](../evidence/audits/stage_attribution_2026-11-21_audit.json).

## 41. Completed matched-boundary control, 21 November 2026

The AutoDL run completed 200 answers on the same 40 questions. The audit verified 274 payloads, all checkpoint identities, matched construction-mask shapes and groups, and all 120 required replays. Historical A and C also reproduced every choice. C matched scores 27/40 versus D at 25/40, with retained wins on 208/q4 and 209/q0. A matched versus B loses three answers when history is visible at readout. C matched beats compact recent-four by three wins and one loss.

Proceed to one physically short query-cache prototype with preserved logical positions. Verify it against masked C, then freeze a candidate before comparing it with compact recent-four and strong history controls on source-separated data. The same-question rerun resolves grouping for this test. It supplies neither independent accuracy evidence nor a storage or latency measurement for physical history removal. [Analysis and next decision](<reports/2026-11-21 matched-boundary results and next decision.md>).

## 42. Short query-cache development notebook, 21 November 2026

Implemented the [short query-cache notebook](../notebooks/autodl/hermes-short-query-cache.ipynb) with 160 arm-level answers and 320 timed calls at the default two repeats. The prototype removes older visual K/V from the query cache while keeping recent logical positions and the original QA wrapper. Three reference arms replay the matched experiment. Stable FP16 differences in the short path are recorded, and query bytes, extraction and answer time are measured separately.

The local tests execute all notebook cells in validation mode and verify FP32/FP16 diagnostics, physical compaction and real decode positions on a small CPU model. The AutoDL run remains pending. [Run instructions](SHORT_QUERY_CACHE.md).

## 43. Completed short query-cache audit, 21 November 2026

The AutoDL run completed 160 answers and 320 timed calls on the same 40 questions. The audit verified 115 payloads, all position traces and 120 historical baseline replays. All 40 saved masked answers match the short path. Median query K/V drops by 79.7%. Accounting for per-question extraction leaves a 4.45 ms median saving versus masking and a 2.99 ms median cost versus compact recent-four. Compact scores 25/40 and short contextual scores 27/40. Freeze the candidate and test it on source-separated confirmation data before extending the method or its claims. [Analysis](<reports/2026-11-21 short query-cache results and next decision.md>).

## 44. Completed construction selection pilot, 21 November 2026

Verified 117 payloads, 240 answers and 80 historical replays. The supplied notebook is the clean source template. Greedy selection ties latest-two and attention mass at 26/40 versus 27/40 for all-history. It lowers the first-layer proxy on 26 of 36 eligible questions and adds a paired median 7.82 ms versus latest-two. Retire the scorer. Test compact recent-four, latest-two and all-history contextual short readout on source-separated footage. [Analysis and decision](<reports/2026-11-21 construction selection results and next decision.md>).

## 45. Audited frozen short query confirmation, 21 November 2026

The completed v2 ZIP matches the executed notebook's final hash. The audit verified 360 payloads and 450 answers on 150 questions from the registered 30 clip IDs. Compact, latest-two and all-history scored 74, 72 and 70. All-history versus compact has four recoveries and eight losses, and omitting any one video leaves a negative point estimate. The video-bootstrap interval is −7.33 to +1.33 points. Review the 12 primary discordances for causal visual support before proposing a new rule. [Analysis](<reports/2026-11-21 short query confirmation analysis.md>).

## 46. Completed target-binding experiment and score replay, 22 November 2026

The AutoDL run completed 1,800 selector outcomes for 300 questions from 60 clips. On the 269 eligible questions, the minimum rule scored 147, mean 152 and recent-only 156. The primary estimate was −1.86 percentage points (95% video-bootstrap interval −4.40 to +0.37). The CPU replay found that ranking by the binding score alone reproduces all 269 minimum-rule choices. The binding prompt changed score sign under the A/B swap in 815 of 1,264 windows. [Target-binding analysis](<reports/2026-11-22 target binding analysis.md>) · [Verifier replay](../results/target_binding_2026-11-22/verifier_replay.json)

## 47. Completed blinded support review and TwinPast development check, 23 November 2026

The CPU notebook generated 147 window sheets from 28 cached clips. One reviewer identified two questions with clear earlier visual support, both also supported in the latest window. That kept the same-clip pilot below its development threshold. The structured labels and audit are saved with the review. [Review findings](<reports/2026-11-23 blinded visual support first pass.md>)

Frozen TwinPast metadata yielded 12 development pairs. Eleven had two disjoint earlier slots and four recent slots. All 44 recent frame comparisons matched at decoded RGB resolution. Nine clear earlier contrasts matched the reference option in both branches in the assistant visual screen. The next GPU test changes only the two earlier frames while keeping the four recent frames fixed. All 12 pairs remain excluded from confirmation. [TwinPast audit](<reports/2026-11-23 twinpast development review.md>)

## 48. TwinPast GPU diagnostics and candidate-pool decision, 23 November 2026

The 0.5B fixed-recent test reached 3/9 robust pairs, and the history-only follow-up preserved the same three. Six earlier frames yielded zero robust historical-state pairs out of four. The exact-frame 7B replay recovered two of those four and retained all three attribute/identity controls. Both recoveries and all controls survived adding four matched recent frames.

The annotation-blind screen tied relevance and uniform history at 3/7 robust pairs. The history-control correction fell to 1/7 and added six regressions against same-frame direct decoding. The candidate-pool diagnostic then recovered 2/4 annotated historical-state pairs with a denser pool versus 0/4 with the capped pool at the same final input length. Use uniform as a practical baseline for the next temporal-window study. [Automatic screen](<reports/2026-11-23 twinpast automatic selection analysis.md>) · [Candidate-pool audit](<reports/2026-11-23 twinpast candidate-pool analysis.md>)

## 49. Direction B reset and Gate 0 CPU verification

**Date** — 28 November 2026.

**Trigger/objective** — Close the retired accuracy, DROID, and standalone RoPE lanes. Backfill the reset audits and implement a four-arm Gate 0 profiler and parity check for the six frozen clips.

**Files and scripts** — The reset added the paired analysis runner, Gate 0 runner and its CPU tests, the dated reset report, and the repository-wide documentation rule. Project status and this master log were synchronized. [Paired analysis](../scripts/analyze_streamingbench_pairs.py) · [Gate 0 runner](../scripts/profile_streaming_gate0.py) · [CPU tests](../scripts/test_profile_streaming_gate0.py) · [Dated report](<reports/2026-11-28 direction-b reset and gate0 spec.md>) · [Standing rule](../AGENTS.md) · [Project status](PROJECT_STATUS.md)

**Verified commands and results [VERIFIED]** — `python -B scripts/analyze_streamingbench_pairs.py` reproduced 2,495 pairs, 1,555 HERMES correct, 1,546 FIFO correct, 95.71% binary correctness agreement, and the 58.07% episodic tie. Archived logs verified 1,986 post-eviction questions and a chunk-path peak of about 4,802 MiB. The matched 4K compaction audit and confounder check are recorded in the dated report. `python -B scripts/profile_streaming_gate0.py --manifest` printed six expected media hashes. `python -B scripts/test_profile_streaming_gate0.py` passed four CPU tests, including synthetic schema round trips for all 24 clip–arm combinations, 60 archived choice lookups, staging lifecycle, and first-token callback. All five pinned inference-source hashes matched the archive and `git diff --check` passed. No GPU jobs were run.

**Open hypotheses and blockers [HYPOTHESIS]** — The dominant allocation within the 16-frame chunk path is still unknown. The six hash-matched originals, pinned model snapshot, and AutoDL environment are prerequisites for real stage data and GPU parity. The prepared-path short-cache saving does not establish a whole-stream efficiency gain.

**Next gate/action** — Mount the six files and run the documented AutoDL Gate 0 command. Require both archived 4K answer sets, valid cache and compaction traces, and complete stage and latency records. Gate 1 remains on hold.

## 50. Gate 0 release and AutoDL terminal handoff

**Date** — 28 November 2026.

**Trigger/objective** — Audit the commit scope and fresh-clone dependencies, publish the Gate 0 handoff, and provide an AutoDL CLI workflow for the pinned environment and six clips.

**Files and scripts** — Added a dated AutoDL runbook and a selective media CLI. Updated project status and this log. The release also includes the pending reset report, documentation rule, CPU paired audit, Gate 0 runner, and CPU tests. Gate 0 profiling logic was unchanged during this handoff. [Terminal runbook](<reports/2026-11-28 gate0 autodl terminal runbook.md>) · [Selective media CLI](../scripts/fetch_streaming_gate0_media.py) · [Project status](PROJECT_STATUS.md)

**Verified commands and results [VERIFIED]** — `git status --short --untracked-files=all`, `git check-ignore -v` and `git cat-file -s` established the staging scope and fresh-clone evidence requirements. The 7,938,475-byte evidence ZIP and annotation JSON are tracked. The runner reads the references from inside the ZIP. All four Gate 0 CPU tests passed. A synthetic ZIP verified selected extraction and SHA-256 checking. One-byte probes returned HTTP 206 with the archived shard sizes on both Hugging Face endpoints. Range reads of the four mirror central directories verified the exact six member IDs and byte lengths. Mirror metadata confirmed the pinned model revision and Safetensors filename. `bash -n` passed for all runbook blocks.

**Open hypotheses and blockers [HYPOTHESIS]** — AutoDL package installation, full video member transfers, and GPU parity remain unverified in the new container. The release audit used range metadata and synthetic extraction without running GPU inference.

**Next gate/action** — Pull the pushed revision, install the archived environment, hash-check the six clips, and run Gate 0 from tmux. Gate 1 remains on hold.

## 51. AutoDL installer path recovery

**Date** — 28 November 2026.

**Trigger/objective** — Recover the AutoDL installer after the terminal reported that the relative runbook path was missing.

**Files and scripts** — Updated this log and project status. The recovery uses the existing committed installer block.

**Verified commands and results [VERIFIED]** — `git ls-tree` confirmed the runbook exists in commit `0caa1c14c3e49ab74989ee3adbcd67980d5c1953`, and `git ls-remote` matched remote main. Extracting the committed Markdown block through `git -C <repo> show <commit>:<path>` from an unrelated directory produced 53 shell lines and passed `bash -n`.

**Open hypotheses and blockers [HYPOTHESIS]** — The reported relative-file error is consistent with the terminal being outside the checkout or using a different checkout. The AutoDL installation itself remains unverified.

**Next gate/action** — Recover the installer from the pinned checkout, run it, and continue model and media staging after it passes. Gate 1 remains on hold.

## 52. AutoDL GPU preflight permission recovery

**Date** — 28 November 2026.

**Trigger/objective** — Recover the Gate 0 dependency installer after the container reported permission denied for /usr/bin/nvidia-smi.

**Files and scripts** — Updated project status and this log. The recovery uses a separate local copy of the generated AutoDL installer.

**Verified commands and results [VERIFIED]** — The reported installer output reached the disk check and stopped at nvidia-smi. A locally generated copy omitting exactly that advisory line passed bash -n and retained the required torch.cuda.is_available() check, device-name print, and CPU tests.

**Open hypotheses and blockers [HYPOTHESIS]** — The cause of the nvidia-smi execution denial and actual PyTorch CUDA availability in the container are unverified.

**Next gate/action** — Run the recovery installer. Continue Gate 0 staging after its PyTorch CUDA probe and CPU tests pass. Gate 1 remains on hold.

## 53. AutoDL model download and media command recovery

**Date** — 28 November 2026.

**Trigger/objective** — Resume Gate 0 media staging after the model download completed and AutoDL could not find the media scripts.

**Files and scripts** — Updated project status and this log. The recovery invokes the existing committed Python scripts by absolute path.

**Verified commands and results [VERIFIED]** — The supplied terminal output shows all 14 model snapshot files downloaded and the pinned revision path. The subsequent file errors resolve under /root/autodl-tmp/scripts. Locally, git ls-tree confirmed both scripts exist at the pinned commit, and the manifest and media CLI help executed successfully.

**Open hypotheses and blockers [HYPOTHESIS]** — Completion of the six media downloads, CUDA probe, and GPU parity is not established by this output.

**Next gate/action** — Run the manifest and media SHA-256 checks using absolute checkout paths. Launch Gate 0 only after those checks and the CUDA preflight pass. Gate 1 remains on hold.

## 54. AutoDL background launcher recovery

**Date** — 30 November 2026.

**Trigger/objective** — Diagnose the failed Gate 0 background launch in the AutoDL terminal screenshot and provide a launcher for the existing image.

**Files and scripts** — Updated project status and this master log. The recovery calls the existing Gate 0 runner via nohup and preserves existing logs and results.

**Verified commands and results [VERIFIED]** — The screenshot shows tmux command not found and a tail attempt at /gate0_run.log, consistent with empty WORK in the outer shell. git ls-tree confirmed both runner scripts in the pinned commit. The nohup command passed bash -n locally and includes all six media hash checks and a CUDA allocation probe before launch.

**Open hypotheses and blockers [HYPOTHESIS]** — Media and CUDA readiness and successful Gate 0 launch are unverified in the supplied terminal output.

**Next gate/action** — Run the nohup preflight and inspect /root/autodl-tmp/gate0_run.log. Use the final Gate 0 status and per-arm artifacts to decide next steps. Gate 1 remains on hold.

## 55. Gate 0 preflight and RTX 4080 SUPER launch

**Date** — 30 November 2026.

**Trigger/objective** — Interpret the AutoDL launch screenshot and record the actual hardware and run status.

**Files and scripts** — Updated project status and this master log.

**Verified commands and results [VERIFIED]** — The supplied terminal screenshot shows six SHA-256 OK lines from the media check, successful PyTorch CUDA allocation with device name NVIDIA GeForce RTX 4080 SUPER, and Gate 0 PID 1513 from the nohup launcher. The archived interleaved measurements used an RTX 4090.

**Open hypotheses and blockers [HYPOTHESIS]** — PID output records dispatch. The process state, full-run completion, accuracy parity, and profiling results require the run log and artifacts.

**Next gate/action** — Inspect /root/autodl-tmp/gate0_run.log for successful completion of all 24 clip-arm runs. Use within-session timings and identify the GPU as RTX 4080 SUPER. Gate 1 remains on hold.

## 56. Gate 0 wall-time estimate

**Date** — 30 November 2026.

**Trigger/objective** — Estimate the duration of the full Gate 0 run after launch.

**Files and scripts** — Updated project status and this master log.

**Verified commands and results [VERIFIED]** — Source inspection confirmed six clip stages, four isolated workers per clip, one model load per worker, and a warm-up before each of the two replay passes. Each clip's staging.json is written after all four workers finish successfully.

**Open hypotheses and blockers [HYPOTHESIS]** — The archived workload projection was about 22.6 minutes before worker startup and warm-up. Allowing for these and for a different GPU and storage yields a planning estimate of 25–35 minutes on the current run. No live elapsed-time measurement was supplied.

**Next gate/action** — Read the run log for the final status and use the validated artifacts to establish actual timing. Gate 1 remains on hold.

## 57. Gate 0 stopped on archived-answer parity

**Date** — 30 November 2026.

**Trigger/objective** — Interpret the AutoDL traceback and identify the earliest reported Gate 0 parity failure.

**Files and scripts** — Updated project status, appended this log entry, and added a dated incident report. [Gate 0 parity failure](<reports/2026-11-30 gate0 archive parity failure.md>)

**Verified commands and results [VERIFIED]** — The screenshot shows HERMES 4K failed on video 132 at zero-based question 2. Reading the canonical CSV confirmed archived HERMES choice C is correct for the tomatoes question at 490 s. Source inspection confirmed profile and latency choices are compared before output writes, and archive parity is checked after the writes.

**Open hypotheses and blockers [HYPOTHESIS]** — The new HERMES choice and full runtime metadata require the AutoDL artifacts. The cause of divergence is undetermined.

**Next gate/action** — Preserve the output and read sample 449 HERMES 4K parity.csv and run.json. Gate 1 remains on hold.

## 58. Gate 0 parity artifact and isolated control

**Date** — 30 November 2026.

**Trigger/objective** — Interpret the supplied parity CSV and run metadata and identify a targeted control for the sample 449 discrepancy.

**Files and scripts** — Updated project status and appended this master log entry. The control uses the exact runner and annotation already in the canonical archive.

**Verified commands and results [VERIFIED]** — The AutoDL artifact shows Gate 0 HERMES choices B, B, A, C, B versus archived B, B, C, C, B, so accuracy changed from 5/5 to 4/5. Runtime metadata reports RTX 4080 SUPER, PyTorch 2.10.0+cu128, CUDA 12.8, and FP16. The model snapshot identifier and five source fingerprints match the archived configuration. The reported model configuration hash matches the local config. A CPU ZIP check verified that scripts/experiment_runner.py.before_validation_fix matches the original shard runner SHA from its config and that archived video 132 has five questions with unique gold options.

**Open hypotheses and blockers [HYPOTHESIS]** — A difference in the archived versus current environment, or between the Gate 0 and archived replay paths, remains possible. The artifact alone cannot establish hardware causation. The failing arm's full validation stopped before its later checks.

**Next gate/action** — Preserve the Gate 0 outputs and run only sample 449 HERMES 4K with the exact archived runner in a fresh directory on the same container. Compare the third answer against both A and C. Gate 0 has not passed and Gate 1 remains on hold.

## 59. Archived-runner recheck completed

**Date** — 30 November 2026.

**Trigger/objective** — Interpret the supplied terminal screenshot for the single-clip archived-runner control.

**Files and scripts** — Updated project status and appended this master log entry.

**Verified commands and results [VERIFIED]** — The screenshot shows a successful RUN_COMPLETE record for one HERMES 4K video (132), five answers, four correct, 80% accuracy, and 240.879 seconds of video wall time. It shows the saved prediction CSV path. The original archive scored 5/5 and the Gate 0 runner on the current container scored 4/5.

**Open hypotheses and blockers [HYPOTHESIS]** — The matching totals do not establish matching answer choices. The control's question index 2 and complete choice sequence still need the saved CSV. Hardware causation remains unproven.

**Next gate/action** — Read the five saved control CSV rows without rerunning. Compare them against Gate 0's B, B, A, C, B and the original archive's B, B, C, C, B. Gate 1 remains on hold.

## 60. Archived-runner recheck reproduces the exact mismatch

**Date** — 30 November 2026.

**Trigger/objective** — Compare the user-supplied recheck predictions against both Gate 0 and the original archived answers.

**Files and scripts** — Updated project status, appended this log entry, and added a dated parity control report. [Parity control findings](<reports/2026-11-30 gate0 archived runner parity control.md>)

**Verified commands and results [VERIFIED]** — The recheck CSV output is B, B, A, C, B, exactly matching Gate 0 on the current RTX 4080 SUPER container. The original archive is B, B, C, C, B. The mismatch on question 2 therefore reproduces with the unmodified archived runner, independently of Gate 0 instrumentation.

**Open hypotheses and blockers [HYPOTHESIS]** — The specific hardware or environment cause remains unresolved. No archived-environment RTX 4090 recheck was supplied.

**Next gate/action** — Preserve both current outputs. Run only sample 449 using the exact archived runner on a matched RTX 4090 environment before another full Gate 0 run. Gate 1 remains on hold.

## 61. Gate 0 restart decision criteria

**Date** — 30 November 2026.

**Trigger/objective** — Define the smallest useful next action after the 4080 SUPER reproduced the archived-runner mismatch.

**Files and scripts** — Updated project status and appended this master log entry. No runner changes.

**Verified commands and results [VERIFIED]** — Checked results/five_stage/research_provenance.json. The archive records an RTX 4090, driver 580.105.08, Python 3.12.3, the pinned Transformers revision, and the pinned model snapshot.

**Open hypotheses and blockers [HYPOTHESIS]** — Availability of a 4090 with a matched environment is unverified. A successful control would support an environment-dependent discrepancy without isolating hardware causation.

**Next gate/action** — Preserve the 4080 SUPER artifacts and run the existing single-clip archived-runner control on a matched 4090. Only a full five-choice match permits a fresh Gate 0 attempt. Keep Gate 1 on hold.

## 62. Uploaded RTX 4080 SUPER Gate 0 bundle audit

**Date** — 30 November 2026.

**Trigger/objective** — Audit the uploaded Gate 0 and archived-runner outputs and summarize the matched profiles.

**Files and scripts** — Updated project status, appended this log entry, and added a dated evidence bundle report. [Bundle audit](<reports/2026-11-30 gate0 4080 evidence bundle audit.md>)

**Verified commands and results [VERIFIED]** — Computed the bundle SHA-256 and revalidated expected tar members with the existing Gate 0 validator. Of 24 expected clip–arm runs, 21 passed, one failed archive parity, and two were absent. The exact archived runner repeated the failed arm's five choices. The five matched clips place the allocated peak in chunk prefill for all 20 paired runs.

**Open hypotheses and blockers [HYPOTHESIS]** — The matched measurements are partial RTX 4080 SUPER evidence. The cause of the archive-parity divergence and an RTX 4090 recheck remain unresolved. Five clips do not establish a population accuracy result.

**Next gate/action** — Preserve the uploaded bundle and complete the frozen sample 449 RTX 4090 control before reconsidering a full Gate 0 run. Gate 1 remains on hold.

## 63. Authorized RTX 4090 control awaiting a live instance

**Date** — 30 November 2026.

**Trigger/objective** — Execute the next authorized check, a one-clip archived-runner replay of sample 449 on an RTX 4090.

**Files and scripts** — Updated project status and appended this log entry. The launch uses the existing media helper and canonical archived runner.

**Verified commands and results [VERIFIED]** — Both configured AutoDL SSH endpoints closed their connections during read-only hardware preflight. The available remote-device list had no online device. A guarded single-clip launch command passed bash -n. It requires an RTX 4090 and the pinned snapshot, verifies the media and archived runner SHA, and prints the five-choice parity result.

**Open hypotheses and blockers [HYPOTHESIS]** — No reachable RTX 4090 container was confirmed, so the control has not started. Archive parity on the 4090 remains unverified.

**Next gate/action** — Obtain the SSH endpoint for a running 4090 container or run the guarded command there. Only the five-choice match authorizes reconsidering Gate 0. Gate 1 remains on hold.

## 64. RTX 4090 preflight stopped on the 4080 SUPER

**Date** — 30 November 2026.

**Trigger/objective** — Interpret the assertion from the guarded sample 449 control command.

**Files and scripts** — Updated project status and appended this master log entry. No runner changes.

**Verified commands and results [VERIFIED]** — The supplied terminal output shows that PyTorch reported NVIDIA GeForce RTX 4080 SUPER and the required RTX 4090 assertion failed. The guard precedes media staging, output-directory creation, and GPU inference in the supplied command.

**Open hypotheses and blockers [HYPOTHESIS]** — A reachable RTX 4090 instance and archive parity on that hardware are still unverified.

**Next gate/action** — Use the same command on an actual RTX 4090 instance. Preserve the existing 4080 SUPER evidence and keep Gate 1 on hold.

## 65. RTX 4080 SUPER continuation and supplemental profiling

**Date** — 30 November 2026.

**Trigger/objective** — Adapt the next profiling step to the user's choice to continue on the RTX 4080 SUPER.

**Files and scripts** — Updated project status and appended this master log entry. The existing runner and uploaded evidence were preserved.

**Verified commands and results [VERIFIED]** — The unchanged validator still fails archive parity on sample 449 HERMES 4K question index 2. In a separate temporary view, the artifact passed the same validator against the independently generated 4080 SUPER archived-runner choices, including stage timing, latency, physical cache, and RoPE checks. This was a diagnostic validation with a different answer reference. The supplemental command for only sample 449 FIFO 784 and HERMES 784 passed bash -n.

**Open hypotheses and blockers [HYPOTHESIS]** — The two supplemental GPU profiles are pending. Cross-environment answer drift remains unexplained. A formal same-device Gate 0 protocol would require approval and independently generated reference outputs for the full scored set.

**Next gate/action** — On the same 4080 SUPER instance, collect the two missing profiles in a separate directory and retain the original Gate 0 failure. Gate 1 remains on hold.

## 66. Supplemental 4080 SUPER profiles reported complete

**Date** — 30 November 2026.

**Trigger/objective** — Determine the next step after the user reported running the two sample 449 supplemental profiles.

**Files and scripts** — Updated project status and appended this master log entry. No runner changes.

**Verified commands and results [VERIFIED]** — The workspace and local Downloads check did not find a sample 449 supplemental bundle. The user's report of completion is recorded separately from offline artifact validation.

**Open hypotheses and blockers [HYPOTHESIS]** — The two runs' schemas, outputs, and measurement comparability require the AutoDL artifact bundle.

**Next gate/action** — Receive the supplemental bundle, validate both Small arms, and recompute the six-clip descriptive analysis. The historical archive parity failure remains in force and Gate 1 stays on hold.

## 67. Uploaded sample 449 supplement contains FIFO 784 only

**Date** — 30 November 2026.

**Trigger/objective** — Audit the uploaded supplemental profiles and update matched results where the required files exist.

**Files and scripts** — Updated project status, appended this master log entry, and added a dated supplement audit. [Supplement audit](<reports/2026-11-30 gate0 sample 449 supplement audit.md>)

**Verified commands and results [VERIFIED]** — Tar inventory and SHA-256 confirmed only the FIFO 784 arm was supplied. The original Gate 0 validator accepted that arm and all 12 FIFO clip–arm records across both bundles. Matching recorded metadata and within-clip media hashes were verified. Six-clip median paired FIFO changes were −75.96 MiB allocated, −184 MiB reserved, and −76.52 ms TTFT.

**Open hypotheses and blockers [HYPOTHESIS]** — The status of remote HERMES 784 remains unknown. A complete six-clip, four-arm profile cannot be calculated from the uploaded bundles.

**Next gate/action** — Retrieve the sample 449 HERMES 784 artifact if it exists, or inspect the terminal traceback explaining its absence. Do not rerun FIFO 784. Archive parity remains failed and Gate 1 stays on hold.

## 68. Recover the missing HERMES 784 supplement

**Date** — 30 November 2026.

**Trigger/objective** — Recover the sample 449 HERMES 784 profile after the user's AutoDL directory listing showed only FIFO 784.

**Files and scripts** — Updated project status and appended this master log entry. The recovery invokes the unchanged Gate 0 runner for one clip and arm, with a dedicated nohup log.

**Verified commands and results [VERIFIED]** — The supplied listing contains only fifo784 in the expected sample 449 directory. The one-arm recovery passed bash -n and uses the existing stage_clip entry point and hermes784 CLI arm.

**Open hypotheses and blockers [HYPOTHESIS]** — The supplied listing does not establish why the prior HERMES output is absent. The one-arm GPU run and its artifact validation remain pending.

**Next gate/action** — Collect HERMES 784 only and upload its artifacts or share the dedicated log on failure. Preserve FIFO 784. The original archive parity failure stands and Gate 1 stays on hold.

## 69. HERMES 784 profile and latency replay disagreement

**Date** — 30 November 2026.

**Trigger/objective** — Diagnose the missing HERMES 784 artifact from the dedicated sample 449 launch screenshot.

**Files and scripts** — Updated project status and appended this master log entry. The runner and existing artifacts were preserved.

**Verified commands and results [VERIFIED]** — The traceback identifies the Gate 0 profile-versus-latency comparison at zero-based question 2. Source inspection shows that this check precedes all arm artifact writes. The previous answer text is echoed through the next question's local pseudo-query log. A read-only parser for the two pass intervals passed Python syntax validation.

**Open hypotheses and blockers [HYPOTHESIS]** — The screenshot does not show either pass's answer or explain why the passes diverged. The replay order, instrumentation and runtime state have not been isolated.

**Next gate/action** — Read the two echoed answers from the existing dedicated log without rerunning. Keep sample 449 HERMES 784 out of the paired systems comparison until verified, preserve the six-clip FIFO comparison, and keep Gate 1 on hold.

## 70. HERMES 784 replay choices confirmed

**Date** — 5 December 2026.

**Trigger/objective** — Interpret the two answer texts recovered from the dedicated sample 449 HERMES 784 log.

**Files and scripts** — Updated project status and appended this master log entry. The runner, saved outputs, and prior reports were preserved.

**Verified commands and results [VERIFIED]** — The supplied log excerpt reports “Puts them back in the shelf.” for profiling and “Throws them away.” for warmed latency. Reading video 132 question index 2 from the benchmark annotations mapped these to C (gold) and D at 490 s. Source inspection confirmed the replay check happens before artifact writes. The six matched FIFO clips and five matched HERMES clips remain the available descriptive comparisons.

**Open hypotheses and blockers [HYPOTHESIS]** — The difference could involve replay order, retained runtime state, or instrumentation. The existing evidence does not isolate any of them. This is distinct from the HERMES 4K archive mismatch.

**Next gate/action** — Preserve the dedicated log and exclude the unvalidated arm. An unchanged rerun is not recommended. If attribution becomes necessary, use an approved, isolated single-clip diagnostic that preserves both answer traces. Gate 1 remains on hold.

## 71. Next systems check after the HERMES replay failure

**Date** — 5 December 2026.

**Trigger/objective** — Identify the smallest useful engineering check using the validated 4080 SUPER measurements.

**Files and scripts** — Updated project status and appended this master log entry. No runner changes or GPU runs.

**Verified commands and results [VERIFIED]** — Reviewed the six-clip FIFO audit and current encoder and compression loop. A CPU calculation from the canonical annotations verified identical sampled frame order and 152 original compression boundaries for a proposed prefill-only 16-to-8 split over the six clips (2,177 frames). LLM forwards would increase from 152 to 287. The raw tarballs were not available at their prior download paths, so the comparison uses the documented validations rather than a new artifact analysis.

**Open hypotheses and blockers [HYPOTHESIS]** — Smaller LLM prefill groups may reduce peak VRAM, with extra forwards potentially increasing latency or changing answer choices. The proposal is unimplemented and no new measurements exist.

**Next gate/action** — Stop unchanged HERMES reruns. If approved, implement a prefill-only split and compare it against FIFO 784 on one known clip as a systems smoke test with identical frame inputs, positions, and compression boundaries. Stop if parity fails or the memory saving does not justify the latency. Gate 1 remains on hold.

## 72. FIFO 784 split-prefill AutoDL notebook

**Date** — 5 December 2026.

**Trigger/objective** — Implement the approved 16-versus-8-frame LLM prefill test as a single notebook the user can upload and run on AutoDL.

**Files and scripts** — Added the AutoDL notebook, updated project status, and appended this master log entry. The notebook materializes its isolated worker on AutoDL. [Notebook](../notebooks/autodl/hermes-fifo784-split-prefill.ipynb)

**Verified commands and results [VERIFIED]** — nbformat validation, Python compilation of every cell, and the embedded CPU test passed. Mocked forwards verified ordered embedding and per-layer position slices, intermediate cache chaining, and state restoration on failure. The canonical sample 480 schedule has 338 frames and 24 original outer chunks, with 45 split forwards versus 24 full forwards per measured replay. Synthetic PASS, NO_GO and INVALID comparison paths and ZIP creation passed. The four existing Gate 0 CPU tests passed. Git verified that the original Gate 0 runner, inference source, and video QA code remain unchanged.

**Open hypotheses and blockers [HYPOTHESIS]** — GPU answer parity, peak reduction, and TTFT on the RTX 4080 SUPER are unmeasured. Two subprocesses use separate warm-ups and the same staged media, fixed FIFO budget, and original outer pruning boundaries. A one-clip result can support an engineering check only.

**Next gate/action** — Upload and run the notebook on AutoDL. Return the generated evidence ZIP. The smoke test passes only with matched cache and RoPE schedules, identical five answer choices, lower allocated peak, and no median paired TTFT regression. The original Gate 0 remains failed and Gate 1 stays on hold.

## 73. FIFO 784 split-prefill GPU smoke passed

**Date** — 5 December 2026.

**Trigger/objective** — Audit the executed notebook and result bundle supplied in the repository.

**Files and scripts** — Updated project status, appended this master log entry, and added a dated smoke audit. Preserved the supplied notebook and ZIP in their existing locations. [Smoke audit](<reports/2026-12-05 fifo784 split-prefill smoke audit.md>)

**Verified commands and results [VERIFIED]** — Checked ZIP CRC and SHA-256, compared executed and maintained notebook sources, and verified the extracted worker SHA. Revalidated both arms with the existing artifact validator using temporary copies. Independently recomputed the frozen smoke criteria. Both arms scored 4/5 with exact choice parity and byte-identical cache and RoPE traces. Split prefill lowered allocated peak by 1,338.72 MiB (28.35%), with median paired TTFT −5.38 ms. SMOKE_PASS reproduced.

**Open hypotheses and blockers [HYPOTHESIS]** — Fixed order, one clip, and five questions limit latency and generalization conclusions. The difference between arm TTFT medians was +75.23 ms. The experiment has not established a reliable speedup.

**Next gate/action** — Preserve the run artifacts and consider a separately approved bounded replication with balanced arm order. The original Gate 0 remains failed and Gate 1 stays on hold.

## 74. FIFO 784 split-prefill replication prepared

**Date** — 5 December 2026.

**Trigger/objective** — Prepare the approved five-clip replication on the RTX 4080 SUPER after the sample 480 smoke audit.

**Files and scripts** — Added the self-contained AutoDL replication notebook and updated project status and this log. [Replication notebook](../notebooks/autodl/hermes-fifo784-split-prefill-replication.ipynb)

**Verified commands and results [VERIFIED]** — Notebook schema and Python compilation passed. The embedded CPU test and the four existing Gate 0 tests passed. From the canonical annotations, the five selected clips have 25 questions, 1,839 ingested frames, 128 original outer chunks, and 242 split LLM forwards per measured replay. Mocked orchestration verified one staging pass per clip, cleanup between clips, alternating arm order, ten arm invocations, summary acceptance/failure paths, and evidence ZIP integrity. The frozen Gate 0 runner, inference, and video QA source matched HEAD. Both configured AutoDL SSH probes timed out before login.

**Open hypotheses and blockers [HYPOTHESIS]** — GPU replication is pending user upload. Choice parity, lower peak allocation on all five clips, and the direction of latency changes remain unmeasured. Five clips support a bounded engineering replication.

**Next gate/action** — Run the notebook once on the prepared RTX 4080 SUPER and audit the evidence ZIP. Require five valid pairs, exact choice agreement, and lower allocated VRAM on every clip. Review latency separately. Gate 1 remains on hold.

## 75. Five-clip FIFO 784 split-prefill replication audited

**Date** — 5 December 2026.

**Trigger/objective** — Validate the RTX 4080 SUPER replication evidence uploaded to the repository and assess the frozen memory, parity and latency criteria.

**Files and scripts** — Added a dated replication audit and updated project status and this log. Preserved the uploaded ZIP and executed notebook. [Replication audit](<reports/2026-12-05 fifo784 split-prefill replication audit.md>)

**Verified commands and results [VERIFIED]** — Checked the ZIP CRC and SHA-256, compared executed notebook sources and embedded worker bytes, and ran `validate_outputs` on temporary copies of all ten arms. Recomputed and reconciled the uploaded summary. Five pairs passed with byte-identical cache and RoPE traces and all 25 answer choices identical (16/25 correct per arm). Whole-stream allocated peak fell by 1,338.72 MiB on every clip, with a median reserved reduction of 1,354 MiB. Median paired TTFT and answer-latency changes across clip medians were +63.07 ms and +26.35 ms. The run took 21 min 37 s, including 14 min 24 s of staging.

**Open hypotheses and blockers [HYPOTHESIS]** — The result establishes a memory saving on the selected clips and measured configuration. Generalization, latency trade-offs, and the effect of run order remain open.

**Next gate/action** — Preserve the result as a bounded systems replication. The original Gate 0 archive-parity failure stands. Keep Gate 1 on hold pending a separate decision.

## 76. Proposed control for unused visual-prefill logits

**Date** — 5 December 2026.

**Trigger/objective** — Identify the highest-value next step after the FIFO 784 memory replication.

**Files and scripts** — Updated project status and this log. The runner and experiment artifacts were read for this CPU audit.

**Verified commands and results [VERIFIED]** — Read `encode_video_chunk` in `inference/llavaov_hermes.py` and the exact archived Transformers Qwen2 implementation. HERMES reads only `past_key_values` from the visual prefill output, while the pinned causal LM defaults to projecting all tokens and casting logits to FP32. The pinned model configuration was retrieved read-only. Its SHA-256 (`839a4fba0bd6949f0db22d4f840935cb0318f6ac28b29c9ce1a5b15735a4a740`) matches the run metadata and its vocabulary has 152,000 entries. CPU arithmetic gives 1,363.77 MiB as the reduction in combined FP16 input and FP32 output tensor sizes at the cast for a 3,136-to-1,568-token forward. [Pinned Qwen2 implementation](https://raw.githubusercontent.com/huggingface/transformers/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/src/transformers/models/qwen2/modeling_qwen2.py#L941-L1032) · [Pinned model config](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/resolve/74dd0bf867a4cda7950c17663794267c60cf4b40/config.json)

**Open hypotheses and blockers [HYPOTHESIS]** — The arithmetic is close to the 1,338.72 MiB observed reduction and makes unused logits a leading attribution hypothesis. The GPU stage traces have no operator-level breakdown. Fixed chunked prefills already exist in prior work. Any research contribution needs to show a remaining advantage over a strong logits-limited baseline. [Sarathi-Serve](https://arxiv.org/abs/2403.02310)

**Next gate/action** — Pending approval, compare full 16-frame, split8, and full 16-frame with visual-only `num_logits_to_keep=1` on the existing five clips. Require matching choices and cache and RoPE schedules. Compare synchronized latency and measured allocated and reserved peaks. If the 16-frame control matches or improves split8's memory and latency, promote it as the engineering baseline and close fixed split8 as a paper claim. If split8 retains a measured memory advantage, determine its source before scaling. Gate 1 remains on hold.

## 77. AutoDL visual-prefill logits control prepared

**Date** — 5 December 2026.

**Trigger/objective** — Implement the approved same-session comparison of baseline16, split8, and logits16 on the five FIFO 784 replication clips.

**Files and scripts** — Added the self-contained AutoDL notebook and updated project status and this log. The existing Gate 0 runner, inference source, and video QA source match HEAD. [Notebook](../notebooks/autodl/hermes-fifo784-logits-control.ipynb)

**Verified commands and results [VERIFIED]** — Validated the notebook and compiled its code. The embedded worker CPU test verified that the logits limit applies only inside visual ingestion and that split order, cache chaining, and state restoration still work. The mocked notebook used prior artifacts as fixtures to verify five staging jobs, 15 arm invocations, scratch cleanup, balanced arm positions, artifact validation, bad logits trace rejection, choice mismatch reporting, and ZIP integrity. All four Gate 0 CPU tests passed. Both configured AutoDL SSH endpoints timed out before login.

**Open hypotheses and blockers [HYPOTHESIS]** — The logits-limited result is unmeasured. The CPU fixtures verify the harness and cannot establish real GPU parity, VRAM, or latency.

**Next gate/action** — Run the notebook on the prepared RTX 4080 SUPER and audit its evidence ZIP. Compare allocated and reserved peaks and synchronized TTFT and answer latency only after resolving any validation or parity failures. Gate 1 remains on hold.

## 78. Visual-prefill logits control audited

**Date** — 5 December 2026.

**Trigger/objective** — Validate the uploaded three-arm control and test whether limiting unused visual logits improves on fixed split prefill.

**Files and scripts** — Added a dated audit and updated project status and this log. Preserved the executed notebook and ZIP. [Control audit](<reports/2026-12-05 fifo784 visual-prefill logits control audit.md>)

**Verified commands and results [VERIFIED]** — Verified ZIP CRC and SHA-256, notebook and worker source equality, and archive, model, source, and media provenance. Applied `validate_outputs` to temporary copies of all 15 runs and recomputed the summary. All 25 choices matched and each arm scored 16/25. Physical KV and RoPE traces were byte-identical across arms within clips. Logits16 reduced whole-stream peak allocated VRAM by 1,875.84 MiB versus baseline16 and 537.12 MiB versus split8 on all five clips. The peak moved from chunk prefill to the vision tower. Median paired TTFT and answer-latency changes versus split8 were −0.80 ms and +3.77 ms.

**Open hypotheses and blockers [HYPOTHESIS]** — The measured memory result is specific to this configuration and cohort. The clip-level latency variation does not establish a speedup or equivalence. Whether the vision bottleneck can be reduced while preserving QA accuracy remains open.

**Next gate/action** — Use logits16 as the memory reference, retain fixed split8 as an ablation, and close fixed split8 as a standalone claim. The original Gate 0 parity failure stands. Gate 1 remains on hold.

## 79. Gate 1 CPU preflight and parity prerequisite

**Date** — 5 December 2026.

**Trigger/objective** — Proceed toward Gate 1 after the verified logits-control result.

**Files and scripts** — Added an outcome-blind candidate cohort JSON and updated project status and this log. [Candidate cohort](../results/gate1_preflight/candidate_cohort.json)

**Verified commands and results [VERIFIED]** — Loaded the 2,495 paired predictions using the existing CPU audit. Selected 60 distinct clips with one focal question past 40 s per clip, ten per combination of ability and timestamp band (40–150 s, 150–322 s, or above 322 s, with exclusive lower bounds). Excluded the Gate 0 clips and focal questions with duplicate gold choices. Verified archived FIFO 4K focal predictions and media metadata by matching each clip's full question history to the canonical annotations. The cohort contains 302 questions to replay, with 60 scored focal questions. The selected media span ten shards and total 13,746,420,073 bytes. Candidate JSON SHA-256 is `51514d3e7d20ed4c062c05dea5f4e3d65e30908fc7028f6f3968e93b09cbbe7e`. The original Gate 0 exact archive-parity failure remains recorded. No GPU run started.

**Open hypotheses and blockers [HYPOTHESIS]** — Episodic accuracy retention at 784 slots is unmeasured. The 4080 SUPER results establish a prefill memory reference but leave the frozen Gate 0 archive-parity prerequisite unresolved. A revised gate with a same-session FIFO 4K reference would remove the archive/environment confound in the capacity comparison and add a GPU arm.

**Next gate/action** — Resolve the baseline choice before a 60-clip GPU run. The frozen route first requires the sample 449 archived-runner control on a matched RTX 4090 and a passing Gate 0. A revised route would compare the two 784-slot policies with a same-session FIFO 4K reference on the RTX 4080 SUPER.

## 80. Revised three-arm Gate 1 prepared for AutoDL

**Date** — 5 December 2026.

**Trigger/objective** — Implement the approved same-session FIFO 4K, FIFO 784 and HERMES 784 comparison on the RTX 4080 SUPER.

**Files and scripts** — Added a standalone runner and a self-contained AutoDL notebook. Updated project status and this log. The runner embeds neither the model nor media. The notebook embeds the frozen cohort and runner so it can use the existing pinned checkout. [Notebook](../notebooks/autodl/hermes-streamingbench-gate1-4080.ipynb) · [Runner](../scripts/run_streaming_gate1.py)

**Verified commands and results [VERIFIED]** — CPU preflight checked 60 clips and 302 questions to replay per arm. Notebook, embedded worker, and nested bootstrap code compiled. Mock artifacts verified 180 arm invocations, one staged array per clip, 20 occurrences of each arm per execution position, one-arm checkpoint recovery, rejection of invalid physical KV lengths, exact McNemar and paired summary output, and archive ZIP integrity. The visual-only one-row logits control passed a mock forward check. All four Gate 0 CPU tests passed. The original Gate 0 runner and source matched HEAD. Both AutoDL SSH endpoints timed out before login.

**Open hypotheses and blockers [HYPOTHESIS]** — GPU execution, ten-shard range downloads, true accuracy, peak VRAM and latency are unmeasured for this cohort. With 30 focal questions per ability, use paired directional differences and uncertainty descriptively. A non-significant result alone provides no basis for equivalence. Archived FIFO 4K answers are a drift check. Whole-stream memory peaks cover the warmed lean GPU replay from prompt through final answer, with CPU staging outside that interval.

**Next gate/action** — Run the uploaded notebook on the prepared AutoDL container and audit the ZIP. Interpret capacity via FIFO 784 minus FIFO 4K, matched-budget policy via HERMES 784 minus FIFO 784, and reference drift via live versus archived FIFO 4K. Evaluate any Episodic-specific loss against Working Memory before choosing the next experiment. Preserve the original Gate 0 archive-parity record.

## 81. Gate 1 portable benchmark checksum

**Date** — 5 December 2026.

**Trigger/objective** — Diagnose and correct the AutoDL CPU preflight failure shown in the uploaded screenshot.

**Files and scripts** — Updated the Gate 1 runner, its embedded AutoDL notebook worker, project status, and this log. [Notebook](../notebooks/autodl/hermes-streamingbench-gate1-4080.ipynb) · [Runner](../scripts/run_streaming_gate1.py)

**Verified commands and results [VERIFIED]** — The screenshot shows CPU preflight exiting at the benchmark checksum guard. `git show` from the pinned runner commit produced the LF annotation SHA-256 `6a2969953e11db44f5f8584d0d9fd3ec47c41dacf63807ef0003ccf446869f73`. The local CRLF annotation SHA-256 matched the original cohort manifest, and converting CRLF to LF gave exactly the pinned bytes. The binary ZIP matched the manifest checksum. The fix normalizes only the annotation newlines and still checks the pinned annotation digest, exact ZIP digest, exact archived prediction digest, and unchanged manifest digest. Tests loaded identical 60 clips and 302 replay questions from exact LF and CRLF copies, rejected altered annotation and ZIP content, verified the embedded payload, and passed all four existing Gate 0 unit tests.

**Open hypotheses and blockers [HYPOTHESIS]** — The corrected notebook has yet to be rerun on AutoDL. No Gate 1 GPU measurements were produced by the failed attempt.

**Next gate/action** — Upload the corrected notebook and run all cells on the same container. The checksum preflight precedes the media downloads and the GPU arm loop.

## 82. Gate 1 AutoDL media network recovery

**Date** — 5 December 2026.

**Trigger/objective** — Recover Gate 1 after the submitted screenshot showed a media-stage HTTPS connection failure.

**Files and scripts** — Updated the AutoDL Gate 1 notebook, project status, and this log. The embedded runner and cohort bytes remain identical. [Notebook](../notebooks/autodl/hermes-streamingbench-gate1-4080.ipynb)

**Verified commands and results [VERIFIED]** — The screenshot shows `fetch_media` reached after the CPU validation, with the official Hugging Face fallback returning `[Errno 101] Network is unreachable`. The mirror's initial error is outside the visible output. From the local workspace, one-byte range requests to both endpoints for the first shard returned HTTP 206 and the same 17,902,292,310-byte Content-Range total. AutoDL documents sourcing `/etc/network_turbo` and passing the proxy variables to notebook subprocesses. The updated run cell scopes those variables to its subprocess and surfaces the first mirror failure alongside the traceback. CPU notebook compilation and mock proxy propagation, fallback, and unchanged-payload checks passed. [AutoDL academic network documentation](https://www.autodl.com/docs/network_turbo/)

**Open hypotheses and blockers [HYPOTHESIS]** — Network acceleration may restore HTTPS access inside the container. AutoDL-side reachability and media download completion remain unverified. The supplied failure happened before the GPU arm loop.

**Next gate/action** — Rerun with the updated notebook on the same AutoDL container. Preserve media and checkpoints. If it still fails, inspect the displayed mirror retry error and official endpoint failure to distinguish connection from range support.

## 83. Gate 1 terminal media staging

**Date** — 6 December 2026.

**Trigger/objective** — Give the user a terminal command to stage Gate 1 media separately from the notebook.

**Files and scripts** — Updated this log and the status timestamp. Used the existing Gate 1 worker and frozen cohort.

**Verified commands and results [VERIFIED]** — Loaded the existing cohort and confirmed 60 media files totaling 13,746,420,073 bytes. The downloader checks size and SHA-256 of present files, fetches missing or invalid members via ranged requests, and writes to the notebook's `gate1_media` directory. The terminal command calls only the cohort loader and media downloader and rechecks all files before reporting completion.

**Open hypotheses and blockers [HYPOTHESIS]** — AutoDL terminal reachability and completed media staging are still unverified.

**Next gate/action** — Stage and verify media from the AutoDL terminal, then resume the Gate 1 notebook on the same container.

## 84. Gate 1 media verified on AutoDL

**Date** — 6 December 2026.

**Trigger/objective** — Confirm media staging completion from the AutoDL terminal screenshot.

**Files and scripts** — Updated project status and this log.

**Verified commands and results [VERIFIED]** — The supplied terminal screenshot of `/root/autodl-tmp/gate1_media_download.log` shows `PASS: 60/60 clips verified in /root/autodl-tmp/gate1_media`. The terminal staging command emits that marker after all cohort files pass byte-size and SHA-256 checks.

**Open hypotheses and blockers [HYPOTHESIS]** — GPU execution and benchmark outcomes remain pending.

**Next gate/action** — Run the revised Gate 1 notebook on the same RTX 4080 SUPER container and audit the resulting evidence ZIP.

## 85. Gate 1 empty-run provenance recovery

**Date** — 6 December 2026.

**Trigger/objective** — Recover the AutoDL Gate 1 run after the submitted screenshot showed a resume provenance mismatch.

**Files and scripts** — Updated the AutoDL notebook, project status, and this log. The embedded runner and frozen cohort bytes remain unchanged. [Notebook](../notebooks/autodl/hermes-streamingbench-gate1-4080.ipynb)

**Verified commands and results [VERIFIED]** — The screenshot shows the runner rejected the existing protocol before entering the clip loop. The notebook now archives the rejected protocol and failure log and retries once only when there are no clip files or summary artifacts. Local notebook validation and mocked tests passed for an empty stale run, a preserved checkpoint, a preserved summary, a compatible run, and an unrelated download error. The verified media directory is reused.

**Open hypotheses and blockers [HYPOTHESIS]** — The screenshot does not identify the differing provenance field. The new recovery has not yet run on AutoDL.

**Next gate/action** — Upload and run the updated notebook on the same AutoDL instance. If existing clip evidence prevents an automatic retry, keep that evidence and start in a separate output directory.

## 86. Revised Gate 1 capacity results audited

**Date** — 6 December 2026.

**Trigger/objective** — Verify the user-supplied Gate 1 zip and recompute the same-session capacity, policy, and systems comparisons.

**Files and scripts** — Added a dated audit, updated project status, and appended this log entry. Preserved the supplied ZIP and executed notebook. [Gate 1 audit](<reports/2026-12-06 streamingbench gate1 capacity audit.md>)

**Verified commands and results [VERIFIED]** — Checked ZIP CRC and SHA-256, notebook source, embedded worker and cohort, and protocol. Ran the existing validator on temporary copies of all 180 artifacts and reproduced the focal CSV and summary. FIFO 4K matched all 60 archived focal choices and 300 of 302 full replay choices. FIFO 4K / FIFO 784 / HERMES 784 scored 21 / 17 / 18 of 30 Episodic and 19 / 21 / 21 of 30 Working Memory. FIFO 784 reduced median peak allocation by 38.27 MiB and had four Episodic losses with zero wins (exact p = .125). HERMES 784 recovered one Episodic answer versus FIFO 784 and was slower to first token on 55/60 focal questions.

**Open hypotheses and blockers [HYPOTHESIS]** — The Episodic loss is a directional diagnostic signal. Its mechanism and population effect are unverified. The Working Memory and matched-budget policy results do not provide an equivalence result. The memory savings are small versus the logits-limited baseline.

**Next gate/action** — Treat the four Episodic regressions as cases for evidence inspection. Any wider evaluation or new GPU work requires a separate decision.

## 87. Gate 1 and Direction B repository organization

**Date** — 6 December 2026.

**Trigger/objective** — Organize the Direction B work and prepare the authorized commit and push.

**Files and scripts** — Retained the runnable notebooks in `notebooks/autodl/`, moved four executed copies into `notebooks/executed/` and four evidence ZIPs into `evidence/archives/`, and linked the artifacts in their audit reports. Included the Gate 1 runner, frozen cohort, and applicable Gate 0 and Gate 1 reports. Updated project status to show the completed revised gate.

**Verified commands and results [VERIFIED]** — The four uploaded ZIP SHA-256 values and ZIP CRCs passed. The executed notebook cell sources matched the runnable versions. Archive members contained only lightweight code, tables, and logs. Local credential-pattern checks on the ZIP member contents and notebooks found no matches. The Gate 1 CPU preflight and all four Gate 0 tests passed. Unrelated economy notes were excluded from staging.

**Open hypotheses and blockers [HYPOTHESIS]** — The four Episodic regressions remain unattributed. Organization adds no new benchmark evidence.

**Next gate/action** — Use the Gate 1 audit and archived predictions for evidence inspection of the four Episodic regressions.

## 88. Gate 1 Episodic forensics and Rule B

**Date** — 8 December 2026.

**Trigger/objective** — Check the four FIFO 4K-right / FIFO 784-wrong Episodic cases against sampled video evidence and apply the agreed retention branch rule.

**Files and scripts** — Added a dated forensic and vision audit, synchronized project status, and appended this entry. Media, decoded frames, and the Decord wheel were used from local temporary storage. [CPU forensic and vision audit](<reports/2026-12-08 gate1 episodic regression forensics.md>)

**Verified commands and results [VERIFIED]** — Retrieved four selected media files by ranged read and matched the cohort byte counts and SHA-256 values. Decord 0.6.0 replayed the archived source index schedule and returned all 624 pre-cutoff sampled frames across the four cases. Revalidated focal choices and physical FIFO 784 windows from the Gate 1 ZIP. No case met the complete-eviction criterion. The two prospective items raised annotation questions on visual inspection. HERMES traces store slot lengths but lack retained token source identities. Re-read the five logits16 profiles and pinned configuration and source. The tower contained peak allocated VRAM on every clip, with +909.11 MiB at each peak call. No model inference, training, or GPU work ran for this audit.

**Open hypotheses and blockers [HYPOTHESIS]** — The code requests 27 FP16 hidden states with estimated aggregate storage of 691.98 MiB at 16 frames. The measured high-water mark lacks per-operator attribution. Actual HERMES cue retention and causes of its three misses are unresolved.

**Next gate/action** — Apply Rule B and close the proposed KV-retention branch. Use the verified logits16 reference and the tower audit for the next decision. The audit does not support a population claim about eviction failure rates.

## 89. SigLIP call-path audit and proposed parity control

**Date** — 8 December 2026.

**Trigger/objective** — Continue Rule B after closing the proposed KV-retention branch. Locate why SigLIP holds intermediate states, distinguish measured peaks from tensor estimates, and specify a falsifiable next control.

**Files and scripts** — Updated project status and this log. Read the existing runner, vision call, pinned Transformers sources, model and video processor configurations, and the logits-control ZIP. Inference code and weights were untouched.

**Verified commands and results [VERIFIED]** — Inspected `encode_video_chunk` and `get_video_features`, upstream processor, projector and SigLIP encoder/forward, and the saved stage rows. HERMES explicitly sets `output_hidden_states=True`; the generic config default is false, and the profiler forwards the keyword. Twenty-six encoder blocks plus the input yield 27 states. The consumer selects only `hidden_states[-1]` before the tower's post-layernorm; the public last hidden state has that normalization applied. Resize and cast give FP16 `[1,F,3,384,384]`, flattened to `[F,3,384,384]`. The 729 patches per frame pass through a 1152-to-896 linear, GELU, and a second 896-to-896 linear, then 27×27-to-14×14 bilinear pooling. The LLM receives `[1,F*196,896]`. For each of five logits16 profiles, peak allocation was in a 16-frame tower call with +909.1143 MiB above entry. The tower, `other`, and chunk prefill peaks were 2,837.91–2,846.98, 2,691.97–2,701.04, and 2,107.77–2,116.84 MiB, respectively. The projector and pooling execute outside the timed tower wrapper. [Pinned SigLIP source](https://raw.githubusercontent.com/huggingface/transformers/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/src/transformers/models/siglip/modeling_siglip.py) · [Pinned OneVision source](https://raw.githubusercontent.com/huggingface/transformers/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/src/transformers/models/llava_onevision/modeling_llava_onevision.py) · [Profile ZIP](../evidence/archives/fifo784-logits-control-5c50piec.zip)

**Open hypotheses and blockers [HYPOTHESIS]** — At 16 frames the returned FP16 stack has 691.98 MiB of tensor storage, and one expanded MLP activation has 95.75 MiB. The frame batch has 11,664 patch positions, with attention operating per frame. The saved profiles contain neither operator peaks nor an attested attention kernel. Returned tensors may remain live during projection, so the `other` stage can shift with the intervention. Tensor-size estimates do not partition the measured peak.

**Next gate/action** — Proposed only. On a tiny untrained CPU SigLIP with the pinned implementation, require exact equality between the current selected state and a temporary capture at the encoder output with hidden-state collection off. Also check projected and pooled equality, absence of the tuple, and hook cleanup. If that passes and GPU work is approved, run both arms once in isolated processes on staged Gate 0 sample 453. Hold the FIFO 784 budget, frames, 16-frame boundaries, one-logit setting, and answer path fixed. Require exact tensor equality in an untimed check, identical five choices and cache/RoPE traces, and at least 128 MiB less allocated peak inside the vision stage and 64 MiB less whole-stream allocated peak. Report reserved peaks and synchronized timing descriptively. A failed threshold or parity check stops the diagnostic. No CPU model test, method implementation, or GPU run was performed in this audit.

## 90. SigLIP CPU parity passed and GPU control specified

**Date** — 8 December 2026.

**Trigger/objective** — Execute only the approved tiny random SigLIP CPU check, then record the stronger real-input parity and memory instrumentation requirements for the proposed GPU control.

**Files and scripts** — Updated project status and this log. Created a temporary CPU parity harness outside the repository. The test loaded the pinned Transformers source `66bc4def9505fa7c7fe4aa7a248c34a026bb552b` and randomly initialized a tiny SigLIP and the upstream OneVision projector. No pretrained weights or inference source files were modified.

**Verified commands and results [VERIFIED]** — Ran the temporary harness with CPython 3.12.16, PyTorch 2.10.0+cpu, and Transformers 4.45.0.dev0. All eight combinations of eager/SDPA attention, FP32/FP16, and 1/16 frames passed. The model had 20×20 pixels, 4×4 patches, two blocks, hidden width 32, and projector width 24. The hook captured the encoder's output before the tower post-layernorm. Its bytes exactly matched `hidden_states[-1]`; the upstream projector, bilinear pooled tensor, and flattened sequence were also bit-identical. With collection disabled the output had no `hidden_states` entry. The hook was removed on success and on a deliberate exception. The pinned source module hashes matched the audited copies. The archived sample 453 logits16 peak used chunk 24, sampled indices 335–350 inclusive. [Profile evidence ZIP](../evidence/archives/fifo784-logits-control-5c50piec.zip)

**Open hypotheses and blockers [HYPOTHESIS]** — The tiny CPU result establishes parity for the tested code path. Real pretrained FP16 parity, measured GPU savings, and allocator attribution remain untested. The 691.98 MiB figure estimates the returned stack's storage at 16 frames. The final state remains in use, other operations may overlap, and the peak can move to another stage.

**Next gate/action** — Pending separate GPU approval, compare both isolated FIFO 784 logits16 arms on sample 453 with all streaming and generation settings fixed. Before timing, capture and compare the complete real FP16 pre-norm tensor `[16,729,1152]` bit-for-bit for archived chunk 24 using the exact verified staged frames and preprocessing. Also require bit-exact projected and pooled outputs, identical five answer choices, and identical cache and RoPE traces. Log the loaded vision tower's `_attn_implementation` and instantiated attention class for each arm, requiring the same backend. Record in-tower and full-replay peak allocated and reserved MiB for each arm and exact candidate-minus-baseline deltas. Report observed allocated savings and their differences from 691.98 MiB for both scopes. Keep the acceptance thresholds of at least 128 MiB in-tower and 64 MiB whole-replay allocated savings. Report synchronized timings descriptively and keep the untimed tensor checks outside the measured intervals. No GPU run was launched.

## 91. Approved sample 453 SigLIP diagnostic prepared

**Date** — 8 December 2026.

**Trigger/objective** — Run the approved one-clip diagnostic with a mandatory real FP16 tensor gate before profiling.

**Files and scripts** — Added an isolated SigLIP worker and self-contained AutoDL notebook. Updated project status and this log. [Worker](../scripts/run_siglip_vision_diagnostic.py) · [AutoDL notebook](../notebooks/autodl/hermes-siglip-vision-diagnostic-453.ipynb)

**Verified commands and results [VERIFIED]** — Validated the notebook and compiled the worker. Ran the actual capture wrapper against the pinned tiny CPU model in FP16, with eager and SDPA and no leftover hook. Mocked orchestration using saved sample 453 artifacts checked one shared staging pass, subprocess ordering, exact FP16 byte comparison at the frozen shape, prevention of both profiling subprocesses after a one-bit mismatch, paired latency/peak calculations, and the 128/64 MiB criteria. The simulated result is not a GPU result. The four existing Gate 0 CPU tests passed. Both configured AutoDL SSH endpoints timed out during banner exchange, and the available browser inventory had no AutoDL tab.

**Open hypotheses and blockers [HYPOTHESIS]** — The actual sample 453 tensor, loaded GPU backend, choice and trace parity, allocated/reserved deltas, and threshold outcomes remain unmeasured. AutoDL access blocks a direct launch.

**Next gate/action** — Run this notebook once against staged sample 453 on the prepared RTX 4080 SUPER and audit its evidence ZIP. Preserve only this approved scope. Do not extend to other clips or launch a broader run.

## 92. Sample 453 SigLIP GPU diagnostic audited

**Date** — 8 December 2026.

**Trigger/objective** — Verify the uploaded one-clip SigLIP GPU result against the frozen tensor, parity and memory criteria.

**Files and scripts** — Added a dated report, updated project status, and appended this log. Preserved the user-supplied ZIP and executed notebook. [GPU diagnostic audit](<reports/2026-12-08 siglip sample 453 gpu diagnostic.md>)

**Verified commands and results [VERIFIED]** — Checked ZIP CRC and SHA-256, exact notebook/worker source, protocol, saved tensor gate hashes, and both loaded vision backends. Revalidated both profile artifacts and recomputed the summary. The real FP16 pre-norm byte comparison passed in the notebook; the upload retains hashes and status. Both arms used SDPA, agreed on all five choices, and had byte-identical cache and RoPE traces. Allocated and reserved peaks fell by 615.09375 MiB and 620 MiB in both scopes. The allocated saving was 76.88625 MiB below the estimate and passed the 128/64 MiB thresholds. Paired median TTFT and answer latency changed by +183.01 and +182.84 ms.

**Open hypotheses and blockers [HYPOTHESIS]** — The memory result is from one clip on one configuration. Latency generalization remains unresolved. Offline artifacts do not contain the raw pre-norm tensors or a separate unpooled projector hash.

**Next gate/action** — Stop after this approved one-clip audit. Any wider GPU run requires a separate decision.

## 93. Sample 453 latency audit and corrected SigLIP storage estimate

**Date** — 8 December 2026.

**Trigger/objective** — Correct the releasable hidden-state storage estimate, quantify baseline TTFT variation, and audit the capture path before considering one sample 453 diagnostic.

**Files and scripts** — Updated project status and this log. Read the two saved logits16 artifacts, diagnostic worker, timing harness, pinned configuration and SigLIP source. Preserved the original evidence and dated report. No inference code changed.

**Verified commands and results [VERIFIED]** — The final encoder tensor is still retained. One FP16 state is 25.62890625 MiB. The corrected release estimate is 26 states or 666.3515625 MiB. The measured saving is 615.09375 MiB, leaving 51.2578125 MiB of unexplained allocator or peak-timing slack. The 691.98 MiB figure used by the old comparison was the entire 27-state stack. Both memory thresholds passed. Baseline median TTFT was 3,947.35 ms on December 5 (125.48–4,394.38 ms min/max) and 3,808.45 ms on December 8 (114.71–4,210.92 ms min/max). The two baseline medians differ by 138.90 ms. Same-question baseline rerun differences ranged from −584.63 to +401.95 ms, which contains +183.01 ms. There are only two compatible baseline replays, each with five timed questions. [December 5 baseline](../evidence/archives/fifo784-logits-control-5c50piec.zip) · [December 8 diagnostic](../evidence/archives/siglip-vision-diagnostic-453-zrxtll27.zip)

**Verified code findings [VERIFIED]** — The timed capture installs and removes a Python hook per tower call and retains a tensor reference. The hook adds no clone, device-to-host copy or CUDA synchronization. CPU copies and hashing are confined to the untimed tensor worker. Both arms execute post-layernorm. The pinned SigLIP head is disabled in both arms, and the separate OneVision projector and bilinear pooling run in both. The hidden-state flag changes tuple construction and retention without a code-level switch in the encoder block path or SDPA backend. Synchronization remains in the shared timing harness. [Capture worker](../scripts/run_siglip_vision_diagnostic.py#L52) · [Pinned SigLIP](https://raw.githubusercontent.com/huggingface/transformers/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/src/transformers/models/siglip/modeling_siglip.py)

**Open hypotheses and blockers [HYPOTHESIS]** — The +183.01 ms TTFT and +182.84 ms answer changes remain unexplained. The baseline rerun spread is descriptive and uses two runs. Hook overhead, allocation or scheduling changes, and run-order variation are possible.

**Next gate/action** — Proposed only. Use six matched pairs on sample 453, with identical staged frames, isolated warmed processes and alternating AB/BA order. Preserve the bit-exact tensor, answer, cache and RoPE checks. Measure synchronized TTFT and answer latency in the lean replay. Separately profile tower, projector, pooling and LLM prefill with synchronized boundaries, keeping preprocessing and QA distinct. Report each pair's median of five matched deltas and variability by order. Attribute a reproducible slowdown only if its direction persists in both orders and the stage data support the attribution. Await approval before any GPU run. No new clips.

## 94. Sample 453 CUDA-event latency preregistration

**Date** — 8 December 2026. Recorded before launch.

**Trigger/objective** — Run the approved six-pair SigLIP latency diagnostic on sample 453, with CUDA-event vision tower time primary and wall-clock TTFT secondary.

**Files and scripts** — Preregistered the analysis and updated project status. Read the existing sample 453 logits16 latency and stage CSVs.

**Verified commands and results [VERIFIED]** — Both saved baselines show two workload regimes. q0 ingested two frames in one vision call and took 114.71–125.48 ms TTFT. q1, q2, q3 and q4 ingested 98, 101, 102 and 99 frames across seven vision calls each, and ranged from 3,678.93 to 4,394.38 ms TTFT. All five questions include visual ingestion. This is an observed split by work, not a claim about a population distribution.

**Open hypotheses and blockers [HYPOTHESIS]** — Capture may change tower GPU time or other stages despite exact answers. The existing wall-clock difference does not isolate either. Three pairs per order only support a small diagnostic.

**Next gate/action** — Stage sample 453 once and rerun its real bit-exact tensor gate before measurement. Run exactly six isolated warmed pairs in AB/BA/AB/BA/AB/BA order, with logits16 as A. In the profiling pass, use CUDA events around the tower, projector plus pooling, and LLM prefill. Sum each stage over chunks within each question and calculate capture minus baseline on matched questions. Report q0 separately and q1–q4 individually plus a high-ingestion summary. For the high-ingestion summary, use the median of four matched question deltas within each pair. In each order, report the median across the three independent pair values and a two-sided 95% percentile bootstrap CI by resampling pairs within order. Enumerate the 27 resamples with replacement per order. Apply the same pairing to secondary synchronized wall-clock TTFT and answer latency. Count a primary slowdown as real only if the order-specific intervals both exclude zero on the positive side. If they do not, record “not detectable at this noise level.” Confirm answer and KV/RoPE parity and repeat peak allocated/reserved measurements inside the tower and across the full replay. Report paired savings against 615.09 MiB and the existing 128/64 MiB allocated thresholds. No other clips.

## 95. Sample 453 CUDA-event latency notebook prepared

**Date** — 8 December 2026.

**Trigger/objective** — Prepare the approved, preregistered sample 453 CUDA-event experiment and attempt to reach the prepared AutoDL environment.

**Files and scripts** — Added the latency worker and AutoDL notebook. Updated project status and this log. The previous GPU control, pinned inference source, and Gate 0 harness were preserved. [Latency notebook](../notebooks/autodl/hermes-siglip-latency-453.ipynb) · [Latency worker](../scripts/run_siglip_latency_453.py)

**Verified commands and results [VERIFIED]** — Notebook schema and code compiled, and the two embedded worker sources match the repository files. A mocked event recorder verified that tower, projector plus pooling, and prefill events are emitted only in the profiling pass. A twelve-worker dry-run using archived sample 453 artifacts checked the alternating order, same-question and workload-group calculations, separate order bootstrap intervals, detection rule, missing event rejection, and peak deltas. All four existing Gate 0 tests passed. Both configured AutoDL SSH endpoints timed out during banner exchange. No GPU work started.

**Open hypotheses and blockers [HYPOTHESIS]** — Real event timing, latency-detection status and reproduction of the measured memory saving remain pending. The local fixture results test the harness only.

**Next gate/action** — Run the notebook on the prepared RTX 4080 SUPER and audit the ZIP against the preregistration. Stop after six pairs on sample 453.

## 96. Sample 453 notebook worker import recovery

**Date** — 8 December 2026.

**Trigger/objective** — Fix the reported `ModuleNotFoundError` importing the just-written latency worker on AutoDL.

**Files and scripts** — Updated the notebook bootstrap, project status, and this log. Preserved both embedded worker payloads and the preregistered analysis. [Latency notebook](../notebooks/autodl/hermes-siglip-latency-453.ipynb)

**Verified commands and results [VERIFIED]** — The traceback places the failure in notebook setup before the tensor and profiling workers. The former cell wrote the second worker after importing the first from the same directory. A local import-cache test reproduced a missing just-created module when the directory timestamp was unchanged. The corrected cell writes both files up front and loads each from its exact path. Notebook compilation and two consecutive bootstrap runs with stale modules passed. Exact embedded worker bytes matched the repository scripts.

**Open hypotheses and blockers [HYPOTHESIS]** — The supplied traceback is consistent with a stale import directory cache. The fixed notebook has yet to complete an AutoDL run.

**Next gate/action** — Replace the AutoDL notebook and run the corrected copy. The failed attempt stopped before the diagnostic workers. Keep the scope at sample 453.

## 97. Sample 453 six-pair CUDA-event latency results

**Date** — 8 December 2026.

**Trigger/objective** — Verify the submitted six-pair evidence and apply the preregistered latency and memory decision rules.

**Files and scripts** — Added a dated latency report and synchronized project status and this log. Preserved the submitted notebook and ZIP. [Six-pair GPU audit](<reports/2026-12-08 siglip sample 453 latency replication.md>)

**Verified commands and results [VERIFIED]** — Checked notebook and worker source equality, ZIP CRC and hash, alternating order, tensor-gate hashes, exact answer/cache/RoPE parity, and all 12 arm artifacts. Verified 1,044 CUDA-event rows and independently recomputed the order-specific bootstrap limits. Primary tower slowdown was not detectable at this noise level for any question or the high-ingestion group. For q1–q4 the tower medians were +0.470 ms [−0.239, +2.928] baseline-first and +0.073 ms [−0.384, +0.099] capture-first. Secondary TTFT was +97.86 ms [−114.86, +117.87] and +105.13 ms [+37.13, +113.51]. Exact memory savings of 615.09375 MiB allocated and 620 MiB reserved reproduced in all six pairs in both scopes. All thresholds passed.

**Open hypotheses and blockers [HYPOTHESIS]** — The observed TTFT differences are unexplained. The timing results do not establish equivalence. Memory generalization beyond this clip and GPU configuration is untested.

**Next gate/action** — Stop after the approved sample 453 diagnostic. No additional clips or GPU work are part of this run.

## 98. Sample 453 host-path audit and proposed checks

**Date** — 8 December 2026.

**Trigger/objective** — Record the accepted latency wording and absolute CUDA-event medians, identify host work outside the measured regions, and propose one host diagnostic plus a separate six-clip memory/parity check.

**Files and scripts** — Updated project status and this log. Read the archived CUDA event CSVs and the capture, timing, and cache paths. No inference code changed.

**Verified commands and results [VERIFIED]** — No detectable GPU tower slowdown; wall-clock TTFT effect (+98/+105 ms for q1–q4, same sign in both orders) unresolved. Absolute tower medians (logits16 / capture) were 876.75 / 876.35 ms baseline-first and 877.01 / 876.92 ms capture-first for q1–q4. For q0 they were 21.66 / 21.73 ms baseline-first and 21.51 / 21.54 ms capture-first. Within each arm and pair, the high-ingestion value is the median of four question totals, each summed over its chunks. The table values are medians across the three runs per order. Paired effects are calculated from matched measurements and need not equal differences of these absolute medians. [Evidence ZIP](../evidence/archives/siglip-latency-453-ahz5re_0.zip)

**Verified code findings [VERIFIED]** — There is no new capture-specific per-question operation. Per tower call, capture allocates a Python list and callback, registers and removes the hook, copies keyword arguments, validates the returned object and assigns a one-element compatibility tuple. These operations fall between the tower event record calls, but the CUDA events do not separately account for elapsed host time. The hook retains a tensor reference, with no added tensor copy, clone, explicit synchronization or GPU tensor allocation in the wrapper. The old output object remains live until the surrounding projector call returns, so reference release may affect a later host interval. No explicit Python GC is invoked on this path. Both arms call empty_cache and ipc_collect through clear_cache before warm-up and replay, outside per-question TTFT. The diagnostic hashes and copies tensors only in the separate untimed phase. Shared work outside the three event intervals includes staged frame copy, preprocessing and H2D, position and cache maintenance, FIFO pruning or RoPE compaction, and question setup and first-token handling. Some diagnostic host reads of cache positions are specific to the profiling replay. [Capture worker](../scripts/run_siglip_vision_diagnostic.py#L52) · [CUDA event worker](../scripts/run_siglip_latency_453.py#L45) · [Cache reset](../inference/abstract_hermes.py#L14)

**Open hypotheses and blockers [HYPOTHESIS]** — Implicit destruction and allocator activity, CPU preprocessing or scheduling, and hook overhead remain unmeasured contributors. The event result does not identify a host-side cause or establish wall-clock latency neutrality.

**Next gate/action** — Proposed only. For the host diagnostic, stage only sample 453 and use 12 isolated warmed pairs alternating baseline-first and capture-first. Preserve the tensor and streaming parity gates. Keep the full causal QA history, analyse matched q1–q4 deltas, and measure an uninstrumented wall-clock replay in addition to an attributed replay. For attribution use synchronized perf_counter with disjoint intervals for preprocessing and H2D, hook setup/teardown, tower core, projector, pooling, cache and position updates and pruning, and visual LLM prefill. Keep QA/first-token work and residual as explicit buckets so the intervals reconcile to the attributed TTFT. Measure hook setup/teardown before tower entry and after tower completion to avoid double-counting. Use the same boundaries in both arms. Bootstrap repeat pairs separately by order and call a positive effect detectable only if both order-specific 95% intervals exclude zero on the positive side. For a separately approved memory/parity check, use the six Gate 0 clips (290, 278, 480, 200, 453, 449) with FIFO 784 logits16 and encoder capture. Run a real FP16 pre-norm and pooled bit-exact gate on the first full 16-frame chunk of each clip before measurement. Require exact answer choices and physical cache/RoPE traces within each staged pair, report vision and full-replay allocated/reserved peaks, and apply the existing 128/64 MiB allocated savings thresholds per clip. Treat latency as secondary. Await approval before either run.

## 99. Ordered SigLIP memory and host checks approved

**Date** — 8 December 2026. Recorded before execution.

**Trigger/objective** — Run the six Gate 0 vision-memory pairs first, then the sample 453-only host-latency diagnostic.

**Files and scripts** — Recorded the approved execution order and acceptance rules in this log.

**Verified commands and results [VERIFIED]** — The prior sample 453 diagnostic left lean TTFT unresolved despite a repeatable 615.09 MiB allocated saving. Neither newly approved run had started at preregistration.

**Open hypotheses and blockers [HYPOTHESIS]** — Broader clip memory and tensor parity remain unmeasured. The host stages may fail to account for the attributed TTFT or may not explain any lean effect.

**Next gate/action** — Compare logits16 and encoder capture on only the six frozen Gate 0 clips. Gate each clip on the first real full 16-frame pre-norm tensor and pooled parity before profiling it. Stop on any failed bit-exact gate or invalid answer/cache/RoPE pair. Report all six clip statuses, including unrun clips after a stop. A valid clip below a memory threshold is retained and explicitly flagged. Report per-clip savings relative to the 128 MiB tower / 64 MiB replay thresholds and the 26-state estimate, 666.3515625 MiB at 16 frames. Report the exact gap for each clip and flag savings below 90% of that estimate as a descriptive flag, independent of the pass threshold. If tensor and answer/cache/RoPE checks complete, proceed to exactly 12 sample 453 alternating pairs. The headline is warmed lean wall-clock TTFT. Match questions and summarize q1–q4 within pair, with a separate six-pair bootstrap interval per order. Call a positive slowdown detectable only if both order-specific 95% intervals exclude zero on the positive side. Otherwise record “not detectable at this noise level” and stop after 12 pairs. Independently split attributed wall-clock TTFT into synchronized preprocessing, hook setup/teardown, tower, projector, pooling, visual prefill, cache maintenance and QA/first token. Report the signed residual versus measured attributed TTFT. Require an absolute residual below 2% for every q1–q4 replay before making any stage attribution, and require attribution evidence to agree with the lean effect. No extra repeats or other clips.

## 100. Ordered SigLIP notebooks prepared and CPU-verified

**Date** — 8 December 2026.

**Trigger/objective** — Implement both approved checks in order, verify their stop rules, and attempt to reach the existing AutoDL instance.

**Files and scripts** — Added the six-clip adapter, host-attribution worker, and two self-contained AutoDL notebooks. Updated project status and this log. [Six-clip notebook](../notebooks/autodl/hermes-siglip-gate0-memory.ipynb) · [Host notebook](../notebooks/autodl/hermes-siglip-host-453.ipynb)

**Verified commands and results [VERIFIED]** — Notebook schema and payload checks passed. CPU mocks verified first-full-chunk selection for six clips, continuation on a memory-threshold miss, stopping before profiling a tensor-mismatch clip, and explicit unrun rows. Recomputed sample 453's known memory difference against the corrected estimate using the actual baseline peak frame count. Tested the host notebook's completion prerequisite, exactly 12 alternating pairs with separate lean and attributed workers, exclusion of nested hook duration from tower core, per-order bootstrap rules, and attribution rejection when a q1–q4 residual exceeded 2%. All four original Gate 0 CPU checks passed. Both saved AutoDL SSH endpoints timed out before login. No GPU measurements were started or produced by this work.

**Open hypotheses and blockers [HYPOTHESIS]** — The six-clip parity and memory results, wall-clock latency effect, and whether the synchronized replay accounts for at least 98% of attributed TTFT are unmeasured. Local CPU mocks do not establish GPU behavior.

**Next gate/action** — Run the six-clip notebook first and audit its evidence. After the six-clip tensor and answer/cache/RoPE checks complete, run the host notebook on sample 453 only. Update this log and project status after each run. Stop after 12 host pairs.

## 101. Six Gate 0 SigLIP memory and parity pairs audited

**Date** — 9 December 2026. Run completed 8 December China time.

**Trigger/objective** — Audit the first of the ordered GPU runs and verify memory results clip by clip.

**Files and scripts** — Added the ordered-runs audit and updated project status and this log. Preserved the uploaded bundle and executed notebook. [Ordered GPU audit](<reports/2026-12-09 siglip six-clip and host-latency audit.md>)

**Verified commands and results [VERIFIED]** — ZIP CRC and SHA-256, notebook/worker equality, protocol and first-full-chunk tensor gates checked. Revalidated 12 profile artifacts and reproduced the summary. Six bit-exact gates passed. All 30 choices and all cache/RoPE traces matched within pairs. Every clip reproduced 615.09375 MiB allocated and 620 MiB reserved savings in both scopes, clearing both thresholds. Every baseline tower peak was at 16 frames. The gap from the 26-state estimate was 51.2578125 MiB and no clip met the below-90% flag.

**Open hypotheses and blockers [HYPOTHESIS]** — The corrected estimate leaves unexplained allocator or peak-timing slack. Generalization beyond the tested clips and hardware is unmeasured.

**Next gate/action** — Verify the subsequent sample 453 host diagnostic against this exact bundle and the frozen stop and residual rules.

## 102. Sample 453 host latency diagnostic audited

**Date** — 9 December 2026.

**Trigger/objective** — Verify the second ordered GPU run and apply the 12-pair latency and residual rules.

**Files and scripts** — Added the host findings to the ordered-runs audit and updated project status and this log. Preserved the uploaded bundle and executed notebook. [Ordered GPU audit](<reports/2026-12-09 siglip six-clip and host-latency audit.md>)

**Verified commands and results [VERIFIED]** — ZIP CRC, hashes, notebook and worker source, Gate 0 dependency and chronological order, tensor gate and both-arm parity checked. All 48 worker exits were zero and recomputation matched the saved summary. Lean q1–q4 TTFT deltas were +44.97 ms [−425.48, +229.29] baseline-first and +52.29 ms [−154.26, +120.78] capture-first. The effect is not detectable at this noise level. All 96 attributed records met the residual target, with maximum 1.108% (44.03 ms). No stage attribution was allowed by the preregistered rule.

**Open hypotheses and blockers [HYPOTHESIS]** — Wall-clock latency equivalence and the reason for the positive point estimates remain unresolved. No additional repeats are part of this diagnostic.

**Next gate/action** — Stop after the approved 12 pairs. Preserve both verified GPU bundles.

## 103. SigLIP capture investigation closed

**Date** — 9 December 2026.

**Trigger/objective** — Record the accepted final wording, propose default-off integration and identify the next memory candidate without further GPU work.

**Files and scripts** — Updated project status and research log. Read the audited six-clip stage CSVs, SigLIP encoder and projector implementation, and model-load and cache code. No model or runner code changed.

**Verified commands and results [VERIFIED]** — Encoder capture saved 615.09 MiB allocated and 620 MiB reserved in both scopes, identically across six clips on RTX 4080 SUPER at FIFO 784, F=16 at peak, SDPA and FP16. The common hidden-state tensor geometry explains the same storage difference across the tested clips. All six real pre-norm tensor gates passed bit-exact, all 30 answer choices matched, and KV/RoPE traces were byte-identical within pairs. No detectable latency effect at this noise level. Lean TTFT CIs include zero in both orders; equivalence is unestablished. No further latency repeats. [Ordered GPU audit](<reports/2026-12-09 siglip six-clip and host-latency audit.md>)

**Remaining memory [VERIFIED]** — With capture, vision entry allocation was 1,928.80–1,937.87 MiB, rising by 294.0205 MiB to 2,222.82–2,231.89 MiB. The model is already GPU-resident in FP16 at entry. The code also keeps stream KV and position state and a full-chunk FP16 input of 13.50 MiB. A saturated 797-slot KV payload is about 9.34 MiB from the model geometry, excluding metadata, temporaries, and allocator overhead. One pre-norm state is 25.63 MiB and the tower still computes post-layernorm. A full FP16 MLP expanded tensor is about 95.75 MiB from shape. These tensor amounts are storage calculations and cannot be summed as a measured allocator breakdown. Projector and pooling execute after the tower, in the broader other interval. Its peak is 2,025.62–2,034.69 MiB. LLM visual prefill peaks at 2,107.77–2,116.84 MiB, about 115.05 MiB below the tower peak on every clip.

**Open hypotheses and blockers [HYPOTHESIS]** — SDPA scratch, MLP temporaries, and tensor overlap can contribute to the 294.02 MiB transient. The event and allocator logs do not identify the SDPA kernel workspace or partition the 294.02 MiB by operator. The next candidate is to isolate the vision block scratch and its scaling with concurrent frames at fixed patches and fixed projected tokens. Token reduction after the tower would target LLM prefill, which is the next-largest measured stage. A change before or inside the tower that removes patches would alter visual evidence and require a separate accuracy question.

**Next gate/action** — Proposed integration only. Add a model-instance option such as `vision_capture_pre_norm=False` at the OneVision loader and use it at the shared vision feature-selection point. When enabled, guard the supported SigLIP final-layer full-patch path, capture the encoder output before post-layernorm with collection disabled, and remove the hook in finally. Leave visual-only one-row logits and downstream projection, pooling, and answer behavior unchanged. Retain an untimed real full-chunk bit-exact pre-norm and pooled parity check before enabling the measured path. Fail the optimized validation on mismatched bytes or an unsupported model path. Log the flag, backend and parity result. No implementation or GPU runs are authorized by this closeout.

## 104. Default-off SigLIP capture integration and tower-entry accounting

**Date** — 9 December 2026.

**Trigger/objective** — Implement the approved default-off flag and CPU parity guard, then itemize the archived tower-entry allocation before choosing another lever.

**Files and scripts** — Updated the normal OneVision loader and video feature path, added CPU-only tests, and updated project status and this log. Historical notebooks, workers, and measured evidence were preserved. [OneVision implementation](../inference/llavaov_hermes.py) · [CPU tests](../scripts/test_vision_capture_pre_norm.py)

**Verified commands and results [VERIFIED]** — The loader option `vision_capture_pre_norm=False` preserves the legacy path. When enabled, unsupported SigLIP feature selection or attention configuration fails validation. The untimed preflight method checks bit-exact pre-norm, projector and pooled tensors on a complete 16-frame batch. If the caller does not invoke it explicitly, smaller batches use the legacy path until the first full batch triggers the check. The hook is removed in finally. The local PyTorch 2.10.0+cpu / pinned Transformers run passed all four tests, including eager and SDPA FP16 parity, unchanged flag-off forwarding, mismatch/unsupported rejection, and cleanup on failure. The four original Gate 0 CPU tests and Git whitespace check also passed. No GPU execution or checkpoint payload download took place.

**Tower-entry accounting [VERIFIED]** — Read the pinned Safetensors header via ranged requests and instantiated the pinned FP16 model structure on the meta device. All unique named parameter shapes, dtypes and byte counts matched the checkpoint inventory. LLM parameters account for 988,180,224 bytes (942.40 MiB), vision parameters 795,495,488 bytes (758.64 MiB), projector parameters 3,673,600 bytes (3.50 MiB), and the newline parameter 1,792 bytes (0.0017 MiB). Total is 1,787,351,104 bytes (1,704.55 MiB). The initial buffer inventory is 201,335,496 bytes (192.0085 MiB) including 24 sets of FP16 32,768 × 64 RoPE cosine/sine tables, FP32 inverse frequencies, and SigLIP position IDs. The verified preceding cache traces show 797 slots in all 24 layers at each measured peak call. At two KV heads of width 64, physical FP16 KV payload is 9.3398 MiB, logical int64 per-layer positions are 0.1459 MiB, and full-chunk FP16 pixels are 13.50 MiB. The calculated subtotal is 1,919.55 MiB versus 1,928.80–1,937.87 MiB measured at tower entry. The resulting gap relative to the initial buffer snapshot is 9.26–18.33 MiB. The archived profiler did not enumerate live allocations at entry. [Six-clip evidence](../evidence/archives/siglip-gate0-memory-r05m6y_v.zip) · [Pinned model](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/tree/74dd0bf867a4cda7950c17663794267c60cf4b40)

**Open hypotheses and blockers [HYPOTHESIS]** — Runtime RoPE buffer growth, additional live tensors, and allocator rounding are possible contributors to the unassigned gap. Exact live buffer bytes at the peak were not recorded. Holding other stage peaks fixed, eliminating the tower transient is bounded by the verified 2,107.77–2,116.84 MiB LLM prefill peaks, a further 115.046875 MiB reduction per clip. Weights represent about 88% of entry allocation and about 81% of the prefill floor, so the remaining footprint is weight-dominated.

**Next gate/action** — Stop after the approved CPU integration and accounting. Future measurement use should call the parity guard outside timed replay and preserve the existing visual-only logits16 settings. No further GPU runs.

## 105. FIFO 784 rotary buffer inventory and position limits

**Date** — 9 December 2026.

**Trigger/objective** — Audit the approximately 192 MiB of runtime buffers and the maximum position required by FIFO 784. Define one CPU parity gate for a possible memory change.

**Files and scripts** — Updated the master research log and project status. The CPU trace reconstruction ran inline using the pinned tokenizer. No model code changed or GPU work ran.

**Verified commands and results [VERIFIED]** — Checked the pinned Transformers source against the entry 104 FP16 meta-model inventory. Each of the 24 `language_model.model.layers.*.self_attn.rotary_emb` modules owns `cos_cached` and `sin_cached` ([32768, 64], FP16, 4,194,304 bytes each per layer) and `inv_freq` ([32], FP32, 128 bytes per layer). `vision_tower.vision_model.embeddings.position_ids` is [1, 729] int64 (5,832 bytes). These are nonpersistent buffers. Total initial storage is 201,335,496 bytes (192.0085 MiB), including exactly 192 MiB for the tables. Pinned Qwen2 eagerly constructs one pair per attention layer for JIT tracing at the configured model context and grows each pair to the required sequence length when needed. HERMES raises that request to cover logical positions. Compaction remaps positions and does not shrink these buffers. [Pinned Qwen2 source](https://github.com/huggingface/transformers/blob/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/src/transformers/models/qwen2/modeling_qwen2.py#L139-L171) · [Position handling](../inference/llavaov_hermes.py) · [Key re-rotation](../inference/reindex_1d.py)

**Position audit [VERIFIED]** — Replayed archived FIFO 784 chunk boundaries and tokenized the actual closed-choice prompts for 6 Gate 0 clips (30 QA calls) and 60 Gate 1 clips (302 QA calls) on CPU. The reconstructed position and compaction flag matched every logged Gate 0 chunk. FIFO retains 13 prompt and up to 784 visual slots. End-of-chunk positions advance in multiples of 196 tokens per frame from a value congruent to 12 modulo 196, including after a reset to 0–796. Compaction happens after the chunk if its highest position exceeds 31,744. The highest surviving visual position before another chunk is 31,568. A full 16-frame chunk can reach 34,704, requiring 34,705 table rows. Gate 1 chunks reach it, including sample 423. Gate 0 reached 34,312. The latest evaluated QA cutoff across the two cohorts is 958 s (sample 449, video 132), with compactions at sampled-frame stops 170 and 341 and highest pre-compaction position 34,312. The longest Gate 1 evaluated prefix is 920 s (sample 137, video 58). These are evaluated prefix lengths. The closed-choice question-stage upper bounds from the actual prompts and the 16-token decode cap are 29,688 for Gate 0 and 31,647 for Gate 1. QA rolls back transient text positions. The 34,705-row bound is for the audited stream and closed-choice inputs. Arbitrary open-ended prompts require the existing growth path. [Gate 0 traces](../evidence/archives/siglip-gate0-memory-r05m6y_v.zip) · [Gate 1 traces](../evidence/archives/streamingbench-gate1-4080-20261206T131226569754Z.zip)

**Open hypotheses and blockers [HYPOTHESIS]** — Sharing the read-only cosine/sine pair across compatible layers should remove 184 MiB of initial table storage, or 194.88 MiB when every independent table would have 34,705 rows. The profiler did not record live per-buffer capacities or the resulting allocator peak. CPU exactness and GPU behavior of a shared pair remain untested.

**Next gate/action** — Await approval for one model-local shared cosine/sine pair for the audited single-device FIFO SDPA/FP16 path. Keep the pinned generation formula, initial size, dtype, growth schedule, per-layer logical positions, and access via the first layer for re-rotation. Require matching inverse frequencies, rotary geometry, device, dtype and growth requests. On CPU compare a tiny pinned multi-layer Qwen2 under independent and shared storage. Replay the archived request schedule and compare every used cosine/sine row bit-for-bit through initialization, growth above 32,768, compaction and reuse, including rows affected by growth. Require exact logits, K/V tensors and greedy token IDs across prefill, compaction and decode. No implementation approved yet.

## 106. Shared Qwen2 rotary tables and sample 453 pre-registration

**Date** — 9 December 2026.

**Trigger/objective** — Implement and CPU-test default-off sharing of Qwen2 RoPE tables. Pre-register the prediction for a possible four-arm sample 453 check.

**Files and scripts** — Updated the OneVision loader, added CPU parity and storage checks, and updated the research log and project status. [OneVision loader](../inference/llavaov_hermes.py) · [CPU checks](../scripts/test_shared_rope_tables.py)

**Pre-registered prediction [HYPOTHESIS]** — On sample 453 with FIFO 784, the visual-only logits16 baseline, a 16-frame peak chunk, SDPA and FP16, sharing alone is expected to reduce both tower and full-replay peak allocated VRAM by about 184 MiB. Capture plus sharing is expected to reduce both by about 799 MiB (615.09 + 184 MiB) versus logits16 with both flags off. The sharing estimate counts 23 initial FP16 pairs removed. Check the live table capacity at each peak because preceding growth can change the storage delta. Record allocated and reserved peaks in each arm. The reserved-memory delta has no pre-registered numerical target. These predictions precede any GPU run.

**Verified commands and results [VERIFIED]** — Ran `python -B scripts/test_shared_rope_tables.py -v` in PyTorch 2.10.0+cpu and pinned Transformers `66bc4def9505fa7c7fe4aa7a248c34a026bb552b`. The default-off, incompatibility and archived-replay tests passed. Reran the real-load test with `HERMES_ROPE_TEST_MODEL` pointing to checkpoint `74dd0bf867a4cda7950c17663794267c60cf4b40` after installing the archived Accelerate 0.34.2 dependency locally. The actual OneVision loader produced one cosine storage and one sine storage for all 24 layers. Both stayed single through CPU FP16 → FP32 → FP16 conversion and a CPU → meta device move. The loader rejects mismatched dimensions, bases, dtype, device and inverse frequencies. No CUDA device was used.

The CPU test replayed all 25 sample 423 FIFO 784 chunks with the archived frame boundaries, five pinned-tokenizer prompt lengths and up to 16 greedy token forwards per question on a tiny three-layer Qwen2 SDPA FP16 model. On that model, equality was bit-exact for all returned cosine/sine rows, logits and KV tensors. Greedy token IDs matched at every step, including compaction and reuse. Independent layers each grew at 32,941 and 34,705 rows. The shared arm grew once per crossing and every layer immediately saw the updated storage and capacity. The existing four SigLIP CPU tests and four Gate 0 CPU tests also passed. [Gate 1 trace](../evidence/archives/streamingbench-gate1-4080-20261206T131226569754Z.zip)

**Open hypotheses and blockers [HYPOTHESIS]** — The pre-registered memory deltas remain estimates. GPU device movement, allocator peaks and sample 453 output parity for the integrated four-arm configuration are unmeasured.

**Next gate/action** — Await explicit approval for the single-clip four-arm check (logits16 baseline, capture, sharing, both) on sample 453. Use the same staged frames and separate isolated runs. Require a bit-exact tensor gate and matching answers, cache and RoPE traces. Report allocated and reserved peaks for the tower and full replay. No GPU work was started.

## 107. Repository release of the Direction B memory optimizations

**Date** — 9 December 2026.

**Trigger/objective** — Prepare and publish the verified SigLIP capture and RoPE sharing work on the active branch.

**Files and scripts** — Collected the opt-in inference changes, CPU tests, four research reports, and four maintained AutoDL workers and notebooks. Filed the four original evidence bundles in `evidence/archives/` and the four executed notebooks in `notebooks/executed/`. Updated the report links, master research log and project status. Unrelated local reports and research notes were outside the release.

**Verified commands and results [VERIFIED]** — The four ZIP hashes match the reported SHA-256 values and each archive passed CRC verification. All eight notebooks parse and their code cells compile. Staged-file review found no weights, raw videos, or files larger than 50 MB. Git whitespace validation passed. The pinned CPU suite revalidated the real-checkpoint shared storage and exact archived RoPE replay. The existing CPU checks for capture and Gate 0 remain passing.

**Open hypotheses and blockers [HYPOTHESIS]** — The estimated 184 MiB and 799 MiB allocated-peak reductions remain pending measurement under the pre-registered four-arm protocol.

**Next gate/action** — Publish the repository changes. Keep the single-clip sample 453 GPU check on hold pending approval.

## 108. Publication reset, claims ledger and 7B memory registration

**Date** — 9 December 2026.

**Trigger/objective** — Triage publication claims from existing repository evidence. Run only the pre-registered sample 453 four-arm check if the approved AutoDL environment is reachable. Register 7B memory predictions without a run.

**Files and scripts** — Added the claims ledger and 7B prediction report. Updated project status and this log. [Claims ledger L7](reports/claims_ledger.md#L7) · [7B memory registration L9](reports/7b_memory_predictions.md#L9)

**Verified commands and results [VERIFIED]** — Reviewed the saved comparisons, audits and local paper ledger/gap map. The ledger contains 68 rows. Eight have qualifying replication and 27 are outcome-selected under the documented definitions. The archived native allocated peak is 4,713.76–4,722.83 MiB, and the later logits16-plus-capture peak is 2,222.82–2,231.89 MiB. These comparisons are single-backbone (0.5B) and single-GPU (RTX 4080 SUPER). The archived 7B FP16 run reached 16.53 GiB allocated and the later smoke reached 17.24 GiB. The four pinned checkpoint shards total 16,061,717,016 bytes on disk. [Ledger L7](reports/claims_ledger.md#L7) · [Native L9](<reports/2026-12-05 fifo784 visual-prefill logits control audit.md#L9>) · [Capture L11](<reports/2026-12-09 siglip six-clip and host-latency audit.md#L11>) · [7B sources L5](reports/7b_memory_predictions.md#L5)

**Task A execution status [VERIFIED]** — Both configured AutoDL endpoints timed out before SSH authentication on read-only probes (`BatchMode=yes`, five-second connect timeout). The local device inventory reported AMD Radeon integrated graphics. No four-arm worker was launched, no GPU evidence was produced, and no post-run tag was created. Inference source remains at the pre-run revision `57e2344816e4bb4f443dec7306a860aba17504d3`. The sample-453 predictions remain 184–195 MiB sharing alone and about 799–810 MiB combined versus logits16, with live row counts to be logged. [Existing pre-registration L2932](#106-shared-qwen2-rotary-tables-and-sample-453-pre-registration)

**Open hypotheses and blockers [HYPOTHESIS]** — The native FP16 7B full-row path needs more than 16 GiB. The fully optimized tower projection is about 15.33 GiB, and whole-replay fit on the 16 GiB card remains unresolved. The 7B geometry and allocator transfer assumptions are listed in the report. The engineering findings and negative accuracy controls can support bounded publication claims. The standalone Q1 case remains unclear. [7B feasibility L20](reports/7b_memory_predictions.md#L20) · [Ledger assessment L9](reports/claims_ledger.md#L9)

**Next gate/action** — Preserve the existing inference flags. The previously authorized four-arm check is blocked pending a reachable AutoDL instance. There is no additional diagnostic or 7B run in scope.

## 109. Neurocomputing streaming memory novelty and paper plan

**Date** — 11 December 2026.

**Trigger/objective** — Assess the supervisor-approved Neurocomputing direction with a primary-source search, the saved guide, pinned checkpoint arithmetic and a bounded paper plan. The supervisor permits combining techniques.

**Files and scripts** — Added the dated assessment with its one-page plan and updated project status and this log. [Assessment](<reports/2026-12-11 streaming memory paper assessment.md>)

**Verified commands and results [VERIFIED]** — Inspected the saved guide and primary literature plus implementation sources. PagedAttention already decomposes inference memory and upstream implementations already limit logits and reuse compatible RoPE tables. StreamingTOM also avoids materializing final-layer SigLIP attention maps. Read SHA-256-checked pinned configs and the 7B weight index. Dense FP16 KV payload is 12,288 B/token at 0.5B and 57,344 B/token at 7B. The 7B vocabulary is 152,128 and the checkpoint index reports 16,061,615,168 tensor bytes. The metadata-only filter found 155 eligible clips under the specified exclusions, with 50 questions across the ten deterministically selected clips. No GPU or inference changes. [Search evidence](<reports/2026-12-11 streaming memory paper assessment.md#1-novelty-search>) · [Config arithmetic](<reports/2026-12-11 streaming memory paper assessment.md#3-verified-kv-arithmetic>)

**Open hypotheses and blockers [HYPOTHESIS]** — The broad decomposition fails novelty. The narrower prospective peak-and-stage prediction with exact output parity remains a candidate. Three isolated plan reviews found the Type 1 argument conditional on clearly differentiated and successful held-out results. The older 7B vocabulary and weight figures were estimates and the verified values above supersede them. [Plan and review](<reports/2026-12-11 streaming memory paper assessment.md#4-one-page-paper-plan>)

**Next gate/action** — Preserve the single-session, four-hour plan as a proposal. Stop on direct novelty duplication, any held-out allocated error above 300 MiB or 5%, or a contribution verdict below Neurocomputing Type 1. Current authorization is for review and planning only.

## 110. CPU closure of the streaming memory GPU gates

**Date** — 11 December 2026.

**Trigger/objective** — Hold the 4090 session. Verify narrow novelty, reconcile the historical HERMES 50K peak, freeze equations and update the four-hour runbook.

**Files and scripts** — Added the CPU gate report, fixed the claims ledger table, linked the superseding 7B predictions and synchronized the project status and log. [CPU gate](<reports/2026-12-11 streaming memory CPU gate.md>) · [Claims ledger row 68](reports/claims_ledger.md#L80)

**Verified commands and results [VERIFIED]** — Checked primary peak-estimation literature and implementations. Reconstructed the first archived 50K watermark at log line 5397 and verified scoring/print order against HERMES revision `8d699b16a6bedb9086c1b39ec4253c6a1d1ce789`. Pinned-tokenizer prompt lengths are 65/63/128 at 50K. The 7,317.95 MiB whole-peak difference less 539.06 MiB of saturated K/V leaves 6,778.89 MiB. The manual scorer's reconstructed 50K list payload is 8,574.73 MiB. Row 68 now sits inside the table and identifies the 4.60–4.61 to 2.17–2.18 GiB range as a two-study composite. [Archived log L5392](../evidence/autodl_2026-10-25/logs/streamingbench_50_kv50000.log#L5392)

**Open hypotheses and blockers [HYPOTHESIS]** — No checked source makes the exact scoped Video-LLM predictor claim. General prediction and stage attribution have direct precedents. HERMES scoring is the leading historical explanation, and the cumulative counter leaves the winning allocation unresolved. The corrected 7B native visual-prefill 50K estimate is 23.89 GiB on the fused branch before anchor offsets, so usable 24 GiB capacity is unresolved. [Equations and stop rules](<reports/2026-12-11 streaming memory CPU gate.md#3-frozen-equations>)

**Next gate/action** — Session held. The visible request ended at the opening bullet of the runbook item. The reviewable draft incorporates the two-minute preflight check and the prior locked matrix and deadline. No GPU work or executable inference changes. The six stage residuals and one naive residual are to be fit on the 0.5B sample 453 anchor only.

## 111. Bounded RTX 4090 runner and CPU verification

**Date** — 11 December 2026.

**Trigger/objective** — Restore the complete four-hour runbook, register native 7B/50K as a capacity-boundary cell, and implement and CPU-test a resumable runner before approving GPU rental.

**Files and scripts** — Added the coordinator, frozen model, isolated worker and CPU dry run. Added the superseding runbook and synchronized this log and project status. [Coordinator](../scripts/run_streaming_memory_study.py) · [Equations and matrix](../scripts/streaming_memory_model.py) · [Worker](../scripts/streaming_memory_worker.py) · [Test](../scripts/test_streaming_memory_study.py) · [Runbook](<reports/2026-12-11 streaming memory 4090 runbook.md>)

**Verified commands and results [VERIFIED]** — With CUDA hidden, `python -B scripts/test_streaming_memory_study.py -v` passed three tests. The dry run verified the 11 media manifest entries and 50 parity questions, seven immutable offsets, forecast-before-execution records, all 15 predicted-fit cells, an isolated final simulated CUDA OOM, parity after that OOM, a blocked parity resume after an error-gate failure, and resumable archival. The unit test verified exact causal-mask values after stride padding. Existing Gate 0, capture and shared RoPE suites passed 11 tests with one skip. Inference sources are unchanged. No GPU run or Git push occurred.

**Open hypotheses and blockers [HYPOTHESIS]** — CUDA dispatch, allocation liveness, parity and duration need the authorized session. Native 7B/50K is the sole allowed OOM boundary. Full-stack 7B/50K remains predicted fit with a 23.72 GiB pre-calibration end-to-end forecast versus 21.60 GiB visual prefill. The real reserved peak and the 16 GiB comparison remain open.

**Next gate/action** — Wait for final go-ahead. Stage assets before billing, then run preflight by 00:15, anchor by 00:45, sweep by 02:30, parity by 03:45, and archive and shut down by 04:00. The new runbook supersedes the provisional runbook in entry 110.

## 112. Both 7B/50K arms registered as capacity boundaries

**Date** — 11 December 2026.

**Trigger/objective** — Make full-stack 7B/50K OOM-safe, verify sample 245 ingestion, explain the 50K model's QA liveness, and check whether model fetch duplicates weights before publishing the runner to main.

**Files and scripts** — Updated the matrix and sweep scorer, CPU tests, 4090 runbook, project status and this log. [Matrix](../scripts/streaming_memory_model.py) · [Scoring](../scripts/run_streaming_memory_study.py) · [Tests](../scripts/test_streaming_memory_study.py) · [Runbook](<reports/2026-12-11 streaming memory 4090 runbook.md>)

**Verified commands and results [VERIFIED]** — With CUDA hidden, `python -B scripts/test_streaming_memory_study.py -v` passed all four tests. Two isolated synthetic CUDA OOMs leave 14 cells in the error gate and permit parity when those cells pass. A successful full-stack 50K replay enters the numeric gate. The test also checks that exceeding tolerance fails the gate and that a missing stage from a separate attribution OOM is reported as unavailable. CPU replay of the archived tokenizer schedule gives sample 245 a final timestamp of 556.0 s, 278 frames and 54,488 ingested visual tokens. The retained-cache forecast reaches the 50K cap. The predicted decode excess above naive is 1,402.30 MiB for 0.5B and 6,233.60 MiB for 7B. The pinned code retains stream KV, constructs QA output KV while its input KV is live, and expands K/V heads for attention. Hub 0.34.4 writes fresh downloads directly to the specified local model directory and copies from the Hub cache when an identical shard is already present there. [QA decode](../inference/llavaov_hermes.py#L924) · [Pinned Hub implementation](https://github.com/huggingface/huggingface_hub/blob/v0.34.4/src/huggingface_hub/file_download.py#L1180-L1211)

**Additional CPU verification [VERIFIED]** — The Gate 0, vision capture and shared RoPE regression suites passed all 12 tests with CUDA hidden, including the available real-model CPU RoPE check. The staged diff passed `git diff --cached --check`.

**Open hypotheses and blockers [HYPOTHESIS]** — Both boundary outcomes, measured allocation overlap and actual sweep duration remain open. Full-stack 7B/16K stays in the sweep at a zero-offset 18,242.38 MiB forecast with QA decode winning. The 32K cell stays out because no measured sweep time establishes slack before 02:30.

**Next gate/action** — Publish the CPU-tested runner to main and prepare the pinned assets in AutoDL No-GPU mode. GPU rental and execution still await approval.

## 113. RTX 4090 audit intake

**Date** — 11 December 2026.

**Trigger/objective** — Audit the user-reported completed RTX 4090 session strictly from the saved archive and decide the three registered gates.

**Files and scripts** — Added the dated audit intake report and updated the project status and this log. [Audit intake](<reports/2026-12-11 streaming memory 4090 audit intake.md>)

**Verified commands and results [VERIFIED]** — `git status --short --branch`, local `rg --files` searches for the archive and result manifests, and the chat attachment inventory yielded no accessible session archive. Only the design and earlier results are available. No inference code or calibration changed.

**Open hypotheses and blockers [HYPOTHESIS]** — The 4090 session results and all three gates remain unverified until the archive can be opened.

**Next gate/action** — Audit the existing `run.zip` once the user provides an attachment or a readable local path.

## 114. AutoDL evidence location check

**Date** — 11 December 2026.

**Trigger/objective** — Check the user-supplied AutoDL terminal output for the original 4090 study artifacts.

**Files and scripts** — Updated project status and this log.

**Verified commands and results [VERIFIED]** — The supplied AutoDL `df` output reports 18G available on `/root/autodl-tmp`. The supplied `git log` output identifies the checkout as `0caa1c1`. Local Git history places the 4090 runner at the later commit `bbc63b2`. The supplied file checks and search found no study manifest, session log or archive on the checked instance.

**Open hypotheses and blockers [HYPOTHESIS]** — The original launch may have used another instance or checkout. The checked instance cannot establish whether the study ran elsewhere.

**Next gate/action** — Locate the original AutoDL instance, terminal or notebook output, or an existing archive. Keep GPU work on hold.

## 115. Historical GPU archive inventory

**Date** — 11 December 2026.

**Trigger/objective** — Search stored repository results and logs for evidence that could answer the blocked four-hour 4090 audit.

**Files and scripts** — Updated project status and this log.

**Verified commands and results [VERIFIED]** — Used `rg` to find study-specific markers in loose results, logs and notebooks, and inspected the member lists of 46 evidence ZIPs with Python `ZipFile`. Found earlier 4K/50K AutoDL results, a five-clip logits16 trial, a six-clip capture trial and TwinPast 7B runs. Read sample 453's raw `run.json` records from the logits16 and capture bundles. They show allocated/reserved peaks of 4,722.8164/4,818 MiB for native, 2,846.9731/2,998 MiB for logits16 and 2,231.8794/2,378 MiB for logits16 plus capture, across two studies on the RTX 4080 SUPER. No frozen calibration, sweep or parity artifact for the new study was found. [Historical 50K summary](../evidence/autodl_2026-10-25/exports/efficiency/autodl_50_efficiency_summary.csv) · [Logits16 ZIP](../evidence/archives/fifo784-logits-control-5c50piec.zip) · [Capture ZIP](../evidence/archives/siglip-gate0-memory-r05m6y_v.zip) · [TwinPast 7B ZIP](../evidence/archives/HERMES_twinpast_backbone_evidence.zip)

**Open hypotheses and blockers [HYPOTHESIS]** — The old 50K cumulative peak supports the historical capacity difference. The winning allocation and the prospective model's held-out accuracy and parity remain unresolved.

**Next gate/action** — Preserve the scoped historical results and leave the four-hour study verdict unevaluated pending original artifacts. No GPU or inference changes.

## 116. AutoDL storage inventory

**Date** — 11 December 2026.

**Trigger/objective** — Identify the occupied data-disk space before organizing or removing files.

**Files and scripts** — Updated project status and this log.

**Verified commands and results [VERIFIED]** — The user supplied read-only `df`, `du`, file and process listings. The data disk shows 33G used and 18G available. The largest listed directories are Gate 1 media (13G), cache (9.1G), the Gate 0 environment (7.3G), and Gate 0 media (2.3G). Several large PyTorch/CUDA library filenames and lengths recur in both the uv cache and installed environment. Jupyter and Python processes are present. No AutoDL files were changed.

**Open hypotheses and blockers [HYPOTHESIS]** — Repeated files may share inodes. Cache space reclaimable without affecting the environment is unverified. Matching video filenames require content checks before deduplication.

**Next gate/action** — Check cache breakdown, file identities, active process locations and overlapping media names before any cleanup.

## 117. AutoDL uv cache linkage check

**Date** — 11 December 2026.

**Trigger/objective** — Confirm what can be cleaned first while preserving the installed environment and experiment assets.

**Files and scripts** — Updated project status and this log.

**Verified commands and results [VERIFIED]** — The supplied cache listing gives 7.4G for uv and 1.7G for Hugging Face. The two inspected CUDA library paths have distinct inodes and link counts of one. The supplied symlink check found no cache targets in the environment. The media directories returned no matching top-level video filenames. Both inspected processes use the system Miniconda executable. The official uv reference confirms that `uv cache clean --cache-dir` scopes cleanup to the named cache. No cleanup has been verified. [uv reference](https://docs.astral.sh/uv/reference/cli/#uv-cache-clean)

**Open hypotheses and blockers [HYPOTHESIS]** — Other cache entries could have shared backing storage. Actual reclaimed space requires a before/after filesystem check.

**Next gate/action** — Clean the explicit uv cache path, check `df`, and smoke-test imports in the existing environment with CUDA hidden before considering media changes.

## 118. AutoDL cache cleanup verification

**Date** — 11 December 2026.

**Trigger/objective** — Verify reclaimed space and whether the workspace meets the requested 45G free-space target.

**Files and scripts** — Updated project status and this log.

**Verified commands and results [VERIFIED]** — The user-supplied `uv cache clean` output reports 29,844 files removed and 7.4 GiB cleared. `df -h` moved from 18G to 25G available and from 66% to 51% utilization. The Hugging Face cache remains at 1.7G. CPU imports succeeded for PyTorch 2.10.0+cu128, Transformers 4.45.0.dev0 and Decord 0.6.0.

**Open hypotheses and blockers [HYPOTHESIS]** — The 45G target requires about 20G more free space on the current volume. The measured media folders total about 15.3G, so moving both would still leave a gap at the displayed precision.

**Next gate/action** — Preserve the environment, media and evidence pending a storage decision.

## 119. AutoDL storage target met

**Date** — 11 December 2026.

**Trigger/objective** — Confirm free space on the AutoDL data volume after the capacity increase.

**Files and scripts** — Updated project status and this log.

**Verified commands and results [VERIFIED]** — The user-supplied `df -h /root/autodl-tmp` shows a 100G volume, 26G used, 75G available and 26% utilization. The 45G free-space target is met.

**Open hypotheses and blockers [HYPOTHESIS]** — The storage check leaves the separate 4090 evidence audit unresolved.

**Next gate/action** — Keep the current environment and files. No further cleanup is needed for this storage target.

## 120. AutoDL operator notebook

**Date** — 11 December 2026.

**Trigger/objective** — Provide a JupyterLab entry point for the same pinned 4090 study after the operator reported completing No-GPU preparation and recording the billing-start epoch.

**Files and scripts** — Added the operator notebook and updated project status and this log. Inference code and the runbook were untouched. [Notebook](../notebooks/autodl/hermes-streaming-memory-4090.ipynb)

**Verified commands and results [VERIFIED]** — Parsed the notebook JSON, compiled all six code cells, checked the archived tokenizer-based 16-cell plan and both boundary cells, and rejected a truncated plan. A synthetic expired clock refused launch before hardware checks. Archive checks accepted a CRC-valid fixture and rejected a mismatched SHA-256. No GPU work was performed.

**Open hypotheses and blockers [HYPOTHESIS]** — The detached runner has not been launched or exercised through AutoDL JupyterLab in this audit. The operator must preserve the existing session clock.

**Next gate/action** — Upload the notebook directly to `/root/autodl-tmp/hermes-streaming-memory-4090.ipynb`. If the existing preflight window is open, initialize and launch with cells 1 and 4, then inspect progress and download the archived evidence.

## 121. AutoDL Decord wheel tag check

**Date** — 11 December 2026.

**Trigger/objective** — Fix notebook setup after AutoDL reported pinned imports passed and `uv pip check` rejected Decord's platform metadata.

**Files and scripts** — Updated the notebook's setup check, project status and this log. [Notebook](../notebooks/autodl/hermes-streaming-memory-4090.ipynb)

**Verified commands and results [VERIFIED]** — The archived freeze pins `decord==0.6.0`. The supplied screenshot shows one incompatibility and names only Decord. Published troubleshooting identifies the discrepancy between the universal Python wheel filename and its internal CPython 3.6 tag. The six notebook code cells compile. A fixture matching the screenshot is accepted. Fixtures with another package, a second incompatibility or added failure text are rejected. The notebook requires a two-frame CPU decode of prepared sample 453 before reporting ready. [Decord wheel metadata discrepancy](https://sgl-project.github.io/sglang-omni/get_started/troubleshooting.html)

**Open hypotheses and blockers [HYPOTHESIS]** — The two-frame decode has not been verified on the user's current AutoDL instance.

**Next gate/action** — Replace the uploaded notebook and run cells 1 and 2 in No-GPU mode. Preserve the recorded session clock.

## 122. Notebook launch on an already-running GPU

**Date** — 11 December 2026.

**Trigger/objective** — Support launch without restarting the AutoDL instance after the operator encountered an expired preliminary marker.

**Files and scripts** — Updated the operator notebook, project status and this log. The pinned runner, inference and runbook were untouched.

**Verified commands and results [VERIFIED]** — The supplied traceback places the deadline failure before subprocess launch. The notebook compiles. CPU fixtures verified prompt cancellation, an explicit first study start that preserves the preliminary marker, second-start rejection and precedence of the persisted coordinator clock when resuming.

**Open hypotheses and blockers [HYPOTHESIS]** — The user's AutoDL run directory must still have no prior study evidence for the first-study option. Earlier billed GPU time is outside the study window in that option.

**Next gate/action** — Replace the uploaded notebook and use cells 1, 3 and 4 on the current 4090, preserving the clock of any already-started session.

## 123. RTX 4080 SUPER CPU feasibility

**Date** — 11 December 2026.

**Trigger/objective** — Update the notebook and check whether the registered study can run after the operator identified the current AutoDL GPU as an RTX 4080 SUPER.

**Files and scripts** — Updated the operator notebook, this log and project status. The pinned runner, inference code and runbook were untouched.

**Verified commands and results [VERIFIED]** — All notebook code cells compiled. The CPU fixture used the registered 16-cell forecasts regenerated from the archived tokenizer schedule. It identified five in-bounds allocations above 16,384 MiB. The 4080 SUPER notebook route passed a mocked execution that forbids CUDA and confirmed it creates no billing marker, study marker or session state. The pinned worker requires an RTX 4090.

**Open hypotheses and blockers [HYPOTHESIS]** — The predicted peaks are uncalibrated. Native 7B/4K is forecast at 19,165.42 MiB and is required for parity. No GPU results were collected.

**Next gate/action** — Use cells 1 and 3 to view the CPU assessment on the current instance. The registered full matrix remains blocked on the 4080 SUPER.

## 124. Operator notebook session status

**Date** — 11 December 2026.

**Trigger/objective** — Clarify the monitor's elapsed time after the operator supplied screenshots showing an empty run and missing archive.

**Files and scripts** — Updated the notebook status and archive cells, project status and this log.

**Verified commands and results [VERIFIED]** — The supplied monitor displayed all blocks pending and no session log. The archive cell reported no archive or receipt. All notebook code cells compile. CPU fixtures verified that the monitor reports elapsed study time only when session state exists and identifies a marker-only case separately.

**Open hypotheses and blockers [HYPOTHESIS]** — The screenshots establish no results for the registered study. No GPU work was attempted from this workspace.

**Next gate/action** — Use cell 3 for CPU feasibility on the current 4080 SUPER. Archive verification requires evidence from an executed study.

## 125. Capacity-based GPU validation

**Date** — 11 December 2026.

**Trigger/objective** — Enable the registered study on the operator-reported 32,760 MiB AutoDL device with the same experiment matrix and gates.

**Files and scripts** — Updated the worker's hardware validation, its CPU suite, the operator notebook, project status and this log. Pinned runtime commit `3fe782ad0eadd01fbed85871ef5ba81703c9e460`. The coordinator, equations, matrix, inference and runbook were untouched.

**Verified commands and results [VERIFIED]** — Inspected the coordinator and found the exact-name and maximum-capacity gate in its delegated worker. With CUDA hidden, all five runner CPU tests passed. The mocked hardware test accepts 32,760 MiB and the exact 24,000 MiB minimum, rejects 23,999 MiB and multiple visible devices, and preserves the reported name. The six notebook cells compile. CPU fixtures verified stale marker handling with run evidence protection, prepared-file fingerprint refresh without fetch, and separate allocated and reserved peak comparisons against 16 and 24 GiB.

**Open hypotheses and blockers [HYPOTHESIS]** — The reported VRAM is sufficient for the zero-offset forecasts, subject to actual runtime allocation, reserved overhead and calibration. The 7B/50K outcomes and all scientific gates remain unmeasured. A 32 GiB success would measure the peak, while 16 and 24 GiB comparisons are comparisons to capacity thresholds.

**Next gate/action** — Upload the updated notebook, run cells 1, 3 and 4, then monitor both final capacity cells and retain the full audit bundle.

## 126. Cell 3 preparation import fix

**Date** — 11 December 2026.

**Trigger/objective** — Fix the operator-reported `NameError: VALIDATE_ONLY` during the CPU preparation manifest refresh.

**Files and scripts** — Made the TwinPast notebook helper import-safe and added its source to the preparation fingerprint. Added CPU regression coverage and repinned the operator notebook to `8cf54ff3cfd58f7166e1e4a5db3bdd74803d117c`. Inference, formulas, matrix and error gates were untouched.

**Verified commands and results [VERIFIED]** — The supplied traceback fails while importing checkpoint metadata, before hashing the assets or reaching notebook GPU validation. All six runner CPU tests passed. The new regression runs the preparation function with fixture hashes and media, verifies both model inventories and 11 registered clips, and checks the dependency fingerprint. The notebook cells compile.

**Open hypotheses and blockers [HYPOTHESIS]** — The already downloaded model and media files still need to pass the refreshed AutoDL manifest check. No launch was attempted from this workspace.

**Next gate/action** — Replace the notebook and run cells 1 and 3. Use the existing preparation backup and downloaded assets. Run cell 4 after the refreshed checks pass.

## 127. Offline AutoDL fix handoff

**Date** — 11 December 2026.

**Trigger/objective** — Avoid the user-reported stalled GitHub fetch by transferring the small, pinned preparation fix offline.

**Files and scripts** — Created an incremental Git bundle outside the repository for upload and updated project status and this log. No runner or notebook changes.

**Verified commands and results [VERIFIED]** — The supplied process listing showed the Git fetch waiting for over four minutes. `git bundle create` produced a 21,595-byte bundle from base `3fe782a` to tip `c5d5b3f`. SHA-256 is `b03fc717cc7c9e35693829750ca613b1d3dfbe911ba74b61caa0ce5cb40b927d`. A clean shallow fixture at the same base passed `git bundle verify`, fetched the expected bundle tip, and checked out exact runtime `8cf54ff3cfd58f7166e1e4a5db3bdd74803d117c`.

**Open hypotheses and blockers [HYPOTHESIS]** — The operator still needs to import the bundle and recheck the prepared files on AutoDL.

**Next gate/action** — Interrupt the stalled fetch, upload the bundle, verify and import it, check out the fixed runtime, then rerun Cell 3 before GPU launch.

## 128. Executed notebook launch evidence

**Date** — 11 December 2026.

**Trigger/objective** — Inspect the saved AutoDL notebook outputs supplied after the preparation fix.

**Files and scripts** — Read the supplied notebook as JSON and updated project status and this log. No notebook code or GPU job was run from this workspace.

**Verified commands and results [VERIFIED]** — Cell 3 reports both pinned checkpoints and 11 verified media files. Cell 4 records runtime `8cf54ff3cfd58f7166e1e4a5db3bdd74803d117c`, RTX 4080 SUPER, driver 595.71.05, 32,760 MiB reported by nvidia-smi and 32,230.81 MiB visible to PyTorch 2.10.0+cu128. The detached coordinator was PID 3716. The saved session spans 13:08:18 to 17:08:18 UTC on 11 December. Cell 5 was saved at 0.6 minutes elapsed with all blocks pending. Cell 6 found no archive receipt at that point.

**Open hypotheses and blockers [HYPOTHESIS]** — The snapshot cannot establish current process status, completed preflight or scientific gate outcomes.

**Next gate/action** — Check the existing coordinator, session log and probe log. Do not launch a second runner. Audit saved results after they exist.

## 129. Block 2 shared RoPE initialization failure

**Date** — 11 December 2026.

**Trigger/objective** — Interpret the supplied coordinator and worker errors from the in-progress study and identify what evidence to save.

**Files and scripts** — Updated project status and this log. No runner, inference, calibration or notebook changes.

**Verified commands and results [VERIFIED]** — The supplied coordinator traceback points to `cells/245-7b-f16-kv50000-all/attribution/worker.log` and reports worker exit 1. The supplied worker failed at model load with `ValueError: Shared RoPE requires identical cos_cached buffers across layers`. The registered path launches attribution only after successful lean replay and archives accumulated evidence on an exception while time remains. The error is outside the isolated CUDA OOM allowance.

**Open hypotheses and blockers [HYPOTHESIS]** — The condition also checks buffer dtype, device and shape, so the reason for rejection requires evidence beyond the traceback. Saved in-bounds measurements, the full-stack boundary lean peaks, and archive integrity remain unaudited. No Block 3 parity conclusion follows from the failure.

**Next gate/action** — Preserve and download the partial ZIP, original preparation manifest and archive receipt. Audit saved artifacts before considering any changes or restart.

## 130. Verified 32 GiB partial run and study verdict

**Date** — 11 December 2026.

**Trigger/objective** — Audit the original partial artifacts against the frozen predictor and answer the three registered kill criteria.

**Files and scripts** — Preserved the original ZIP, preparation manifest and receipt, added the six-section dated report, and updated project status and this log. Inference and calibration were untouched. [Audit](<reports/2026-12-11 streaming memory 32g partial audit.md>) · [ZIP](../evidence/archives/streaming-memory-32g-2026-12-11/run.zip)

**Verified commands and results [VERIFIED]** — Recomputed SHA-256 and ZIP CRCs, matched all source and worker receipts, and independently evaluated held-out predictions using the saved seven offsets. Preflight completed in 40.89 s. The probe scoring peak rose 8,998.85 MiB; retained scorer tensor payload increased 7,546.88 MiB by saved shape and FP16 dtype. Sample 453 produced 193.6069 MiB sharing and 809.0718 MiB combined allocated savings vs logits16 with exact anchor parity. All 15 eligible measured peaks pass both thresholds, with max error 63.88 MiB and 1.16%. Stage accuracy is 14/14. Median staged versus naive error is 23.98 versus 771.31 MiB across the 15 valid lean measurements. Full-stack 7B/50K has a valid lean output, then failed attribution at model load. Native 7B/50K and Block 3 were not run.

**Open hypotheses and blockers [HYPOTHESIS]** — The probe supports the scorer mechanism for the historical 6.62 GiB residual; exact attribution of the old cumulative watermark is unavailable. The cause of the 7B attribution RoPE guard rejection remains unresolved.

**Next gate/action** — Overall FAIL because exact held-out parity was not executed. Preserve the scoped engineering and prediction evidence and stop GPU work. Diagnose the recorded miss before deciding between thesis write-up and publication scope revision.

## 131. Completion-only driver and CPU verification

**Date** — 11 December 2026.

**Trigger/objective** — Implement and publish the operator-approved continuation for the 32 GiB partial run with a 60-minute hard stop.

**Files and scripts** — Added the completion driver, tests, notebook and operator guide. Preserved the audited parent ZIP and manifests, and updated this log and project status. [Driver](../scripts/run_streaming_memory_completion.py) · [Tests](../scripts/test_streaming_memory_completion.py) · [Notebook](../notebooks/autodl/hermes-streaming-memory-completion.ipynb) · [Operator guide](<reports/2026-12-11 streaming memory completion runbook.md>)

**Verified commands and results [VERIFIED]** — Confirmed the ten pinned source blobs and paths remain unchanged against the parent manifest. Verified the original SHA-256, anchor hash and exact calibration bytes. The seven continuation CPU tests cover single retry, repeated guard rejection and CPU diagnostic, parity deviation, the hard-stop archive reserve, Native OOM, all 100 parity pairs, and linked archival without rewriting parent evidence. The full regression inventory contains ten historical source-fingerprint failures (seven assertions and three errors), which reproduced on the same unchanged baseline test selection. No existing regression or validation rule was weakened.

**Open hypotheses and blockers [HYPOTHESIS]** — The original GPU load discrepancy may or may not recur. The continued results are unmeasured. The GPU instance must still match the archived hardware/runtime record and contain the original asset identities.

**Next gate/action** — Operator runs the CPU-only `--check`, then uses either the notebook or terminal launcher. Download the verified child archive and linked receipt even if the continuation stops early.

## 132. Offline completion install

**Date** — 11 December 2026.

**Trigger/objective** — Supply an offline checkout after the operator's uploaded notebook found the completion driver missing on AutoDL.

**Files and scripts** — Created a Git bundle outside the repository and updated this log and project status. No runtime, notebook or model changes.

**Verified commands and results [VERIFIED]** — The supplied screenshot shows Cell 1 failing before driver startup because `scripts/run_streaming_memory_completion.py` is absent. Built and verified a 453,287-byte incremental bundle from `8cf54ff` to `ced7703553fef958a0b31e3092c86988e604db4a` in a shallow fixture. SHA-256 is `5d26f1aabd7cabf65a806e012708d9a88e3472dc13b85938a1c32c0c039f29e7`.

**Open hypotheses and blockers [HYPOTHESIS]** — AutoDL still needs to import the bundle and pass Cell 1.

**Next gate/action** — Upload the bundle, fetch it locally, check out the completion commit and rerun Cell 1. No GPU work launched.

## 133. Final merged study audit and experiment freeze

**Date** — 11 December 2026.

**Trigger/objective** — Verify the completion archive against the immutable parent and decide the three registered gates.

**Files and scripts** — Preserved the completion ZIP and receipt and added the final five-section audit. Updated this log and project status. No code or calibration changes. [Final audit](<reports/2026-12-11 streaming memory final merged audit.md>) · [Completion archive](../evidence/archives/streaming-memory-completion-32g-2026-12-11/completion_run.zip)

**Verified commands and results [VERIFIED]** — Verified both SHA-256 values and ZIP CRCs, all 79 worker receipts, the parent link, ten pinned runtime hashes, the continuation driver hash and byte-identical calibration. The saved work elapsed was 2,215.102 s before packaging. Full-stack 7B/50K attribution passed with exact lean parity and QA decode winning. Native 7B/50K completed at 25,052.53 MiB allocated and 26,292 MiB reserved. All 15 scored cells passed both tolerances, the merged stage accuracy was 16/16, and median allocated error was 26.56 MiB vs 959.11 MiB naive across all cells. Rechecked 100/100 exact greedy-token and answer-choice pairs from raw outputs on both backbones.

**Open hypotheses and blockers [HYPOTHESIS]** — The archived guard's original intermittent cause is still undetermined. Capacity comparisons from the 32 GiB device do not establish execution outcomes on another GPU.

**Next gate/action** — PASS. Freeze experiments and move to Neurocomputing manuscript drafting and figure generation using the scoped merged evidence. No GPU work was performed during this audit.

## 134. Experiment tag and manuscript evidence lock

**Date** — 11 December 2026.

**Trigger/objective** — Freeze the merged PASS evidence and prepare the prospective peak-and-stage memory manuscript for author review.

**Files and scripts** — Committed the final merged audit and evidence receipt, generated `paper/numbers_lock.json`, added its CPU verifier, drafted `paper/OUTLINE.md` and audited `paper/references.bib`. Synchronized project status. [Final audit](<reports/2026-12-11 streaming memory final merged audit.md>) · [Blueprint](../paper/OUTLINE.md)

**Verified commands and results [VERIFIED]** — Annotated tag `v1.0-experiments-frozen` identifies `9ddee8be4bb62327be79731d4977203f4d9dd68c`. Parent SHA-256 is `b456f90e26e19d0424e2df67b1bb9d5dd6f28301c208dd9034f2bb6791bc9f16` and continuation SHA-256 is `09d3a14de672482281c404a57fe9c8ba9f23a66cccefb24fa49b08be2d1be0f5`. `python -B scripts/lock_paper_numbers.py --check` revalidated the locked inputs, archived scoring, exact parity and abstract. Rebuilding produced the same JSON SHA-256, `64df77375edfad9568399292501cdd484a600672d98332923f0300cc60182af4`. The blueprint maps four figures and five tables to the lock. Checked 19 unique BibTeX keys and marked 10 unresolved DOI or venue records. This work used only CPU and left inference, calibration and archived bytes frozen.

**Open hypotheses and blockers [HYPOTHESIS]** — The narrow prospective prediction contribution remains a manuscript framing decision. The bibliography flags missing publication metadata where the sources did not establish it. The measured scope remains one model family and one GPU for the merged study.

**Next gate/action** — Author review of the title, abstract, figures, tables and reference audit before figure generation and LaTeX drafting.

## 135. Verified manuscript figures, tables and LaTeX scaffold

**Date** — 12 December 2026.

**Trigger/objective** — Lock Title 1 and produce the Phase 2 manuscript assets from the frozen evidence in CPU-only mode.

**Files and scripts** — Updated `paper/OUTLINE.md`, `paper/references.bib`, `paper/numbers_lock.json` and its verifier. Added the asset generator, four vector PDFs with PNG previews, five booktabs tables, a generated abstract, and the `elsarticle` scaffold. Synchronized project status. [Manuscript scaffold](../paper/main.tex) · [Asset generator](../paper/scripts/build_assets.py)

**Verified commands and results [VERIFIED]** — `python -B scripts/lock_paper_numbers.py --check` verifies the archived inputs and the 190-word abstract. `python -B paper/scripts/build_assets.py --check` regenerates and compares all figures, tables and the LaTeX abstract. The bibliography has 31 unique entries, 18 distinct DOI fields, two verified arXiv-only works, one software-documentation entry and zero remaining `[NEEDS VERIFICATION]` tags. MiKTeX 25.12 with pdflatex and BibTeX compiled a 13-page scaffold with all 31 entries. The final LaTeX log has no overfull boxes or unresolved LaTeX references. BibTeX reports ten missing proceedings page ranges. No GPU work was run. The Git comparison against the freeze tag confirms identical inference, model and archived evidence paths.

**Open hypotheses and blockers [HYPOTHESIS]** — Publication scope remains the tested model family and device. Publication DOI fields remain blank where no DOI could be verified, and some proceedings records omit page ranges. Body prose and final author declarations await the drafting phase.

**Next gate/action** — Review the figures, tables, references and LaTeX scaffold before drafting the manuscript body.

## 136. Pre-draft technical audit and submission asset polish

**Date** — 12 December 2026.

**Trigger/objective** — Complete Stage 1 against the user's 12 December Neurocomputing author-guide PDF in CPU-only mode.

**Files and scripts** — Updated the blueprint, generated abstract, numbers lock and lock verifier, bibliography, LaTeX scaffold and asset generator. Added the audited math specification and separate vector submission figures. Regenerated the artwork and verified the five tables. Synchronized project status. [Math specification](../paper/MATH_SPEC.md) · [Blueprint](../paper/OUTLINE.md)

**Verified commands and results [VERIFIED]** — Visually inspected the supplied author guide pages for article type, single-anonymized review, title, abstract, keywords, SI equivalents, tables, artwork and references. The four pinned Transformers model source files matched the recorded SHA-256 hashes. An independent CPU transcription matched the six byte envelopes for all five anchor arms and all sixteen held-out configurations. The thirteen equation displays compiled. Both `python -B scripts/lock_paper_numbers.py --check` and `python -B paper/scripts/build_assets.py --check` passed. All submission PDFs use embedded fonts. Ten prior missing page ranges were verified from proceedings metadata. MiKTeX compiled the scaffold with 33 bibliography entries, zero BibTeX warnings and no LaTeX layout warnings. Matched the inference, model, calibration and archive paths to the experiment freeze tag. No GPU work ran.

**Open hypotheses and blockers [HYPOTHESIS]** — Stage overlap remains a calibrated lifetime approximation scoped to the tested family, GPU and backend. The frozen software citation carries a Zenodo DOI placeholder pending deposit. The visible author details and declarations remain placeholders.

**Next gate/action** — Author review of the compliance lock, math audit and submission figures before body drafting.

## 137. Stage 1 proof hotfix and Sections 1–2 draft

**Date** — 12 December 2026.

**Trigger/objective** — Correct the Stage 1 proof defects and draft only the Introduction and Related Work in CPU-only mode.

**Files and scripts** — Updated the LaTeX frontmatter, Sections 1–2 and backmatter stubs. Cleaned bibliography metadata, regenerated Figure 3 and its submission PDF, and regenerated Tables 1–5 with caption spacing and whole-MiB reserved columns where applicable. Updated the project status. [Manuscript](../paper/main.tex) · [Asset generator](../paper/scripts/build_assets.py)

**Verified commands and results [VERIFIED]** — Both numbers-lock and asset `--check` commands passed. The MLSys title uses `xLM`. The ACL Anthology VisCache DOI is `10.18653/2026.emnlp-main.1196`, and the Flash-VStream DOI ends in `01957`. The 15-page MiKTeX proof has zero LaTeX errors, BibTeX warnings and undefined citations and contains 34 bibliography entries. PDF geometry places the corresponding-author note and email on page one and all five captions above their table headers. The revised Figure 3 annotation clears every bar label. Sections 3–8 were checked against the prior source with only cross-reference labels added. [MLSys record](https://proceedings.mlsys.org/paper_files/paper/2026/hash/7cd265ae802235b8d5778a4a96ff22dd-Abstract-Conference.html) · [ACL Anthology record](https://aclanthology.org/2026.emnlp-main.1196/)

**Open hypotheses and blockers [HYPOTHESIS]** — The manuscript's generalization claims remain scoped to the evaluated family and hardware. The bibliography wildcard is temporary and will be removed in Batch 2C. The software DOI placeholder and final author declarations remain open.

**Next gate/action** — Review Sections 1 and 2 and their claim-evidence map before drafting any later section.

## 138. Stage 2B draft and embedded artwork fonts

**Date** — 12 December 2026.

**Trigger/objective** — Draft manuscript Sections 3–5 and apply Elsevier's recommended figure fonts using CPU-only work.

**Files and scripts** — Updated the manuscript, numerical verifier and artwork generator. Added the generated study-value include and expanded the lock with the existing episodic forensic assessment, vision tensor gate and reconstructed rotary growth witness. Regenerated the four figures and submission copies and synchronized project status. [Manuscript](../paper/main.tex) · [Study values](../paper/study_values.tex) · [Numbers lock](../paper/numbers_lock.json)

**Verified commands and results [VERIFIED]** — Both `python -B scripts/lock_paper_numbers.py --check` and `python -B paper/scripts/build_assets.py --check` passed. The batch consumes 45 generated numerical definitions. The 13 manuscript displays match the audited equations after typesetting normalization. Arial TrueType embedding was verified for all four submission PDFs, and rendered label collision checks passed. MiKTeX produced a 21-page proof with zero LaTeX errors, undefined citations, BibTeX warnings or overfull hboxes above 2 pt. The prior body text in Sections 1–2 and the scaffolds in Sections 6–8 match Stage 2A. The visual-ingestion wrapper consumes the returned cache and preserves one logit row in the causal-model output.

**Open hypotheses and blockers [HYPOTHESIS]** — The dense preflight provides stage attribution within the isolated probe. The calibrated FIFO model estimates allocated memory within its pinned runtime, while reserved memory is measured separately. The later manuscript sections await the next approved drafting batch.

**Next gate/action** — Author review of Sections 3–5 and the claim-evidence map before drafting Sections 6–8.

## 139. Stage 2C full manuscript draft

**Date** — 12 December 2026.

**Trigger/objective** — Draft Sections 6–8 and required backmatter, replace the bibliography wildcard with actual citations, and verify the complete draft in CPU-only mode.

**Files and scripts** — Updated the manuscript, numerical verifier, generated numbers lock and study-value include, asset generator, and project status. Added a dated draft audit with the reverse outline and evidence map. [Draft audit](<reports/2026-12-12 neurocomputing Stage 2C draft audit.md>)

**Verified commands and results [VERIFIED]** — Both numbers-lock and asset `--check` commands passed. The four-pass MiKTeX/BibTeX build produced 25 pages with zero LaTeX errors, LaTeX or BibTeX warnings, undefined citations or references, and overfull hboxes above 2 pt. TeXcount recorded 3,292 body-prose words. All 34 cited keys match the 34 bibliography entries in first-appearance order. All 76 distinct study-value keys used in the batch resolve. A freeze-tag diff of inference, models, evidence, and calibration paths was empty.

**Open hypotheses and blockers [HYPOTHESIS]** — The reserved counter, hardware and family transfer, and latency equivalence remain outside the demonstrated claims. Author information, contributions, declarations, acknowledgements, Vitae, and the Zenodo DOI await author confirmation.

**Next gate/action** — Author review of the complete draft. Stages 3 and 4 await approval.

## 140. Neurocomputing Type 1 mock peer review

**Date** — 12 December 2026.

**Trigger/objective** — Adversarially review the accepted Stage 2C manuscript through three simulated referee perspectives using the exact ChatGPT Skills `q1 peer review and refs` and `q1 experiment auditor`.

**Files and scripts** — Added the dated review report and synchronized project status. [Mock review](<reports/2026-12-12 neurocomputing mock peer review.md>)

**Verified commands and results [VERIFIED]** — Verified the 25-page proof and compared its source and bibliography hashes to the reviewed checkout. OCR-read the 19-page local Elsevier guide. The numbers-lock and asset checks passed. A CPU calculation on the frozen sweep found underprediction in 13/16 cells, including all eight 7B cells, and a reserved-to-allocated peak ratio up to 2.090. Crossref confirms the AAAI 2026 StreamKV record. The Flash-VStream preprint field refers to the 2024 version, distinct from the ICCV version. The scoped diff against the accepted draft showed no changes to the manuscript, code, frozen evidence, or calibration.

**Open hypotheses and blockers [HYPOTHESIS]** — The mock panel judged the draft below the internal bar at 20/35. It flagged four blockers covering novelty and prior-work comparison, assumptions and claim boundaries, artifact/citation integrity, and human-author compliance inputs. The score is an editorial simulation. The verified experiment verdict remains separate.

**Next gate/action** — Author review and approval of the manuscript-only revision scope. No revision started.

## 141. Substantive manuscript revision and Round-2 gate

**Date** — 12 December 2026.

**Trigger/objective** — Revise the Type 1 manuscript after the mock review, audit the amended paper against the frozen experiment evidence, and re-score its scientific readiness before Stage 5.

**Files and scripts** — Updated the manuscript, math specification, outline, bibliography, numbers-lock verifier, generated numbers and TeX inputs, asset generator and tables. Added the Round-2 report, including the reverse outline, claim–evidence map, and author-controlled submission items. [Round-2 review](<reports/2026-12-12 neurocomputing mock peer review r2.md>)

**Verified commands and results [VERIFIED]** — The numbers-lock and asset `--check` commands passed. All thirteen displayed equations match the prior manuscript modulo the requested renames. CPU verification covered all signed-error and ratio cells and the screening branches. The 32-page MiKTeX proof has 5,209 body-prose words, 35/35 synchronized references in first-appearance order, all seven captions above their tables, and no LaTeX or BibTeX warnings, build errors, undefined references, or overfull hboxes above 2 pt. PaperOrchestra's LaTeX/citation audit passed and its refinement gate accepted the +8-point change. The scoped diff against the frozen experiment tag was empty for inference, model runtime, archives, and calibration. No GPU work was undertaken.

**Open hypotheses and blockers [HYPOTHESIS]** — The simulated panel scored 28/35, with no scientific blockers at the manuscript's declared scope. The domain referee scored 27/35. Width- or depth-dependent omitted workspaces plausibly contribute to the consistently negative 7B residuals, but the archives do not isolate their physical cause. The paper makes no broader architecture, hardware, clip-schedule, device-fit, or latency-equivalence claim. Human-author declarations, deposit, and final submission metadata remain open.

**Next gate/action** — Stage 5 author inputs and submission packaging await approval.

## 142. Stage 5 submission packaging and desk-rejection flight check

**Date** — 12 December 2026.

**Trigger/objective** — Build and check the Neurocomputing Type 1 submission package without changing the accepted scientific manuscript or frozen evidence.

**Files and scripts** — Added the flat LaTeX packager, Word companion renderer, and flight-check script. Created the verified source ZIP, editable companion drafts, author checklist, optional graphical abstract spec, and Zenodo inventory with SHA-256 sidecar. [Stage 5 flight check](<reports/2026-12-12 neurocomputing Stage 5 submission flight check.md>)

**Verified commands and results [VERIFIED]** — The packager and independent flat rebuild passed with zero LaTeX errors and warnings, BibTeX warnings, unresolved citations or references, and overfull hboxes above 2 pt. The ZIP contains 16 files at one level. The Word proof showed one page each for the letter, Highlights, and Vitae. All five Highlights passed the 85-character limit. The flight check returned the expected nonzero status with eight passes and three author-side failures. Both numbers and figure/table reproducibility checks passed. The scientific text, references and locked values matched Stage 4, and the frozen runtime, evidence, and calibration diff was empty.

**Open hypotheses and blockers [HYPOTHESIS]** — No author metadata was supplied beyond examples. Names, affiliations, corresponding email, contributions, funding and interests, acknowledgements, AI disclosure, Vitae/photos, the declarations file, and the verified Zenodo DOI remain open. The draft cover letter does not attest to author approval, originality, or exclusivity.

**Next gate/action** — Obtain those confirmations, rebuild from the completed metadata, and rerun the flight check before the authors submit.


## 143. Stage 5 proof and confirmed declarations

**Date** — 12 December 2026.

**Trigger/objective** — Verify that the Editorial Manager PDF contains the Stage 4 manuscript and apply author-confirmed submission declarations.

**Files and scripts** — Updated the manuscript back matter and editable cover letter. Rebuilt the flat source bundle and updated the project status and research log.

**Verified commands and results [VERIFIED]** — `pdfinfo` and `pdftotext` verified 32 pages, 35 numbered references, seven table captions, Algorithm 1, and the AAAI 2026 StreamKV entry. The packager rebuilt the flat ZIP with zero LaTeX or BibTeX errors and warnings. The numbers-lock and assets checks passed, and the scientific body matched Stage 4. The independent flight check remained at 8/11. The author confirmed no competing interests, the ChatGPT and Gemini disclosure, and all-author approval, originality, and exclusivity.

**Open hypotheses and blockers [HYPOTHESIS]** — Author identities, postal affiliation, email, funding, acknowledgements, biographies, and the Zenodo version DOI remain pending. The editorial submission also requires the separate editable declarations form and author photographs.

**Next gate/action** — The author deferred the remaining metadata. Finalize the package and publish the submission commit after the complete flight check passes.

## 144. Stage 5 typography and draft rebuild

**Date** — 12 December 2026.

**Trigger/objective** — Verify five typography details in the submission proof and rerun the Stage 5 flight check.

**Files and scripts** — Updated `paper/main.tex`, rebuilt the flat source package and the editable Word companions, and updated the research log and project status.

**Verified commands and results [VERIFIED]** — The rebuilt proof has 32 pages, 35 consecutively numbered references, and seven tables. PDF extraction confirmed both signed ranges, the Table 5 footnote, the literal double-hyphen CLI flag, all three uppercase decision labels, the capitalization of xLM in reference 24, and the dataset brackets in reference 34. The source ZIP and all three Word files passed CRC checks. The flight check passed 8/11 with zero LaTeX or BibTeX errors or warnings. The independent numbers-lock and asset checks passed, as did freeze-tag runtime and evidence invariance.

**Open hypotheses and blockers [HYPOTHESIS]** — Author names, contact and affiliation, funding, acknowledgement choice, biographies, and the Zenodo version DOI still appear as examples. The placeholder, biography, and declarations/deposit checks remain open.

**Next gate/action** — Supply the confirmed metadata and complete the flight check before the final submission commit and push.

## 145. CAS single-column submission proof

**Date** — 12 December 2026.

**Trigger/objective** — Port the approved manuscript to the supplied Elsevier single-column class and audit its flat submission package.

**Files and scripts** — Local backup commit `5fd2bfb23aef41baa3bd97e54c12107da253f214` preserves elsarticle. Added the supplied CAS class and style, adapted paper/main.tex, build_submission_package.py and flight_check.py, rebuilt the PDF and ZIP and synchronized project status.

**Verified commands and results [VERIFIED]** — The flat packager and independent flight rebuild produced 17 pages, 35 citations in first-use order, 18 root files and zero final LaTeX or BibTeX warnings, errors, unresolved references or overfull horizontal boxes above 2 pt. Poppler page review and text bounds covered seven tables, four figures, equations 1–13 and Algorithm 1. All five typography checks passed. CAS required explicit abstract heading syntax to read the generated abstract, a zero-width keyword overlay, text email labels and explicit figure placement. The algorithm stays on page 8. The numbers-lock and asset checks passed and the freeze-tag diff was empty. Flight result 8/11.

**Open hypotheses and blockers [HYPOTHESIS]** — Placeholder clearance, biographies and declarations/deposit remain open. Final metadata may change pagination.

**Next gate/action** — Rebuild after author inputs and verify 11/11 before pushing.

## 146. CAS layout and reference corrections

**Date** — 12 December 2026.

**Trigger/objective** — Address the visual audit of the first CAS proof while preserving the frozen results and equations.

**Files and scripts** — Revised paper/main.tex, paper/references.bib and paper/scripts/build_assets.py. Regenerated the five empirical table inputs and the flat submission package. Updated project status.

**Verified commands and results [VERIFIED]** — The package build and flight rebuild produced a 17-page proof with 35 references in first-use order, no LaTeX errors or warnings, no BibTeX warnings or unresolved references and no horizontal overflows above 2 pt. Poppler rendering covered every page. The Table 3 caption precedes the notation on page 6. Algorithm 1 fits on page 9. Table 5 has a 16.85 pt gap between the reserved and signed entries in the flagged row. Table 7 separates the clip count from the signed change. Font inspection found embedded STIX, Latin Modern Sans and Bera Sans Mono with no Type 3 fonts. Both BBL and PDF preserve xLM. Removed eight redundant conference HTML links with full venue, year and pagination. Compared all 13 equation environments, all 203 manuscript study-value calls and all citation calls with the preceding CAS source. Both lock_paper_numbers.py --check and build_assets.py --check passed. flight_check.py passed 8/11 including freeze-tag invariance.

**Open hypotheses and blockers [HYPOTHESIS]** — Final author and deposit entries may affect pagination. Placeholder clearance, biographies and declarations/deposit remain open.

**Next gate/action** — Keep the draft local pending the author-controlled inputs and repeat the submission checks after insertion.

## 147. Editorial Manager source separation and CAS proof audit

**Date** — 12 December 2026.

**Trigger/objective** — Correct submission filename collisions, PDF metadata, screening control flow, references, hardware provenance and publication artwork. Preserve the numerical evidence.

**Files and scripts** — Updated paper/main.tex, references.bib, OUTLINE.md, scripts/lock_paper_numbers.py, paper/scripts/build_assets.py, build_submission_package.py and flight_check.py. Regenerated abstract, figures, table inputs and submission package. Synchronized PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — python -B paper/scripts/build_submission_package.py built the 16-file flat ZIP and separate manuscript_preview.pdf. python -B paper/scripts/flight_check.py passed 8/11, including scripts/lock_paper_numbers.py --check, paper/scripts/build_assets.py --check and freeze-tag invariance. The rebuilt PDF has 18 pages and 35 ordered citations. No LaTeX or BibTeX warnings, errors, undefined references, Type 3 fonts or horizontal overflows above 2 pt. CRC and unique stems passed. PDF author matches the two placeholder names. Rendered all pages. Minimum finished Arial sizes on pages 2, 5, 12 and 13 were 7.58, 8.30, 7.58 and 7.58 pt. Only the abstract field changed in numbers_lock.json against HEAD. The study_values.tex hash stayed unchanged. Checked [ICASSP metadata](https://api.crossref.org/works/10.1109/ICASSP55912.2026.11463959) separately from the [dataset citation](https://huggingface.co/datasets/mjuicem/StreamingBench). Guide pages 16 and 17 informed the markers. The primary hardware audit records 32,760 MiB total and 32,230.8125 MiB visible. The SigLIP archives identify the GPU name but do not independently establish the operator-reported 16 GiB capacity.

**Open hypotheses and blockers [HYPOTHESIS]** — Placeholders, biographies and final declarations/deposit remain open. Local compilation cannot guarantee portal behavior.

**Next gate/action** — Hold locally until authors supply final metadata and all eleven checks pass.

## 148. Final CAS unit and figure corrections

**Date** — 13 December 2026.

**Trigger/objective** — Correct the GPU capacity class, distinguish visual and total slot counts, and unify detail-axis formatting.

**Files and scripts** — Updated scripts/lock_paper_numbers.py, paper/scripts/build_assets.py, paper/main.tex, OUTLINE.md, the abstract field in numbers_lock.json, abstract.tex, four new study_values.tex macros, Figure 4 exports, submission package and project status.

**Verified commands and results [VERIFIED]** — python -B scripts/lock_paper_numbers.py --check and python -B paper/scripts/build_assets.py --check passed. python -B paper/scripts/build_submission_package.py produced an 18-page preview and 16 flat ZIP members with unique stems. python -B paper/scripts/flight_check.py passed 8/11 with 35 ordered citations, zero compiler errors or warnings, no undefined references or overfull hboxes above 2 pt and no freeze-tag differences. The abstract now uses the same ceiling convention as the body. PDF text on pages 1, 10, 14 and 15 agrees on 32 GiB. Page 5 shows 4,000/4,013 and 50,000/50,013 visual/total slots. Page 13 inspection confirmed comma formatting on both detail axes. All non-abstract lock fields were unchanged.

**Open hypotheses and blockers [HYPOTHESIS]** — Placeholder clearance, biographies, and declarations/deposit await final human metadata.

**Next gate/action** — Keep local pending final author information and Zenodo version DOI.

## 149. Local reviewer artifact and archival integrity

**Date** — 13 December 2026.

**Trigger/objective** — Prepare a citable, CPU-verifiable research checkout while preserving the tagged runtime, evidence and calibrated predictions.

**Files and scripts** — Replaced the landing README, copied Figure 1 to assets/overview.png, added CITATION.cff, THIRD_PARTY_NOTICES.md, requirements-cpu.txt, requirements-gpu.txt and scripts/verify_artifact.py. Updated ignore and line-ending rules, the operator notebook download instructions, paper/scripts/flight_check.py, the author checklist, deposit manifest, SHA256SUMS.txt and project status. Retained the existing MIT license. Included the preceding local CAS work in the local checkpoint.

**Verified commands and results [VERIFIED]** — The initial numbers and asset checks passed. The three requested proof corrections were already present. python -B paper/scripts/build_submission_package.py rebuilt 16 flat files and the separate preview without compiler warnings, unresolved references or overfull horizontal boxes above 2 pt. python -B scripts/verify_artifact.py verified all eight lock ZIP digests, the overview copy and numbers lock, with 8/11 flight passes and three human holds. No Type 3 fonts or duplicate stems. The tag resolves to 9ddee8be4bb62327be79731d4977203f4d9dd68c. The current deposit inventory passed all seven digest checks including a temporary git archive of the tagged code. The old lock digest in the deposit list predated the abstract update. JSON comparison against 38735219 found only the abstract changed. The citation passed the official CFF 1.2.0 schema. A tracked-text search found one personal download path in the notebook and one in a frozen historical provenance JSON. Only the notebook was edited. Common credential pattern checks returned no matches.

**Regression scope [VERIFIED]** — Unittest discovery on a single current LF export exposed ten historical hash mismatches. The 16 historical test modules are unchanged since 7b806a7c8219b3364ba9e8d2217d0561c3fc0c00 and passed 107/107 there. The four newer modules passed 21/21 on the LF export of 5fd2bfb with the pinned Transformers source, CPU PyTorch 2.14.0 and hash-checked 0.5B checkpoint. This includes the optional real model-load test. No test expectations were relaxed. See the README for revision-specific commands. The GPU requirements describe the archived installer, not the CPU test environment.

**Open hypotheses and blockers [HYPOTHESIS]** — A different rendering environment may change the byte-exact artwork. The dataset card has no explicit license field. Keep benchmark media outside the deposit. Pending author fields, biographies and Zenodo version DOI still block submission.

**Next gate/action** — Keep local. Update the Stage 5 sources listed in the author checklist, rebuild the companions and package, and require strict verification before publication.

## 150. Manuscript controls and offline deposit

**Date** — 13 December 2026.

**Trigger/objective** — Add the matched split8 comparison, physical eviction exposure, correctness discordance, Gate 1 costs and Algorithm 1 scope. Remove stale paper/main build outputs and verify from a standalone deposit.

**Files and scripts** — scripts/lock_paper_numbers.py, scripts/prepare_offline.py, paper/scripts/{build_assets,build_submission_package,build_deposit,flight_check}.py, paper/main.tex, numbers_lock.json, study_values.tex, generated tables 1 and 5, flat submission sources, EM ZIP, preview, deposit ZIPs, manifest, SHA256SUMS.txt, README.md, docs/PROJECT_STATUS.md and this log.

**Verified commands and results [VERIFIED]** — python -B scripts/lock_paper_numbers.py and python -B paper/scripts/build_assets.py regenerated the inputs and passed --check. The matched five-clip study recorded 128/242/128 visual forwards and 7.852/8.361/6.501 s profiled prefill for baseline16/split8/logits16. Exposure was 1986/2495 and correctness agreement 2388/2495. Gate 1 yielded 55/60 slower HERMES first tokens. The recovery count was 1/4, with p=1.000 for the full episodic policy comparison. All 214 numerical macros are used. python -B paper/scripts/build_submission_package.py produced 18 pages with 35 citations and 16 flat files. Tables 2 and 7 were visually inspected. python -B paper/scripts/flight_check.py returned 8/11 with only human holds and exit 1 as designed. python -B paper/scripts/build_deposit.py built eight payloads including both ZIP exports. A fresh temporary directory with the eight files and checksum sidecar passed scripts/prepare_offline.py and scripts/verify_artifact.py (exit 0) with Git removed from PATH, CUDA hidden and HTTP(S) proxies set to a closed local port. No external network isolation was enforced. The frozen runtime and evidence check passed.

**Open hypotheses and blockers [HYPOTHESIS]** — Other font or TeX builds may render differently. Author metadata, biographies, declarations and permanent deposit DOI remain pending.

**Next gate/action** — Keep local. After human inputs, regenerate the package and deposit and require strict verification before submission.

## 151. Path A handoffs and capacity screen

**Date** — 13 December 2026.

**Trigger/objective** — Derive the fixed-capacity stage crossover, implement Algorithm 1 outside frozen code, tighten the comparison and controls, verify the draft deposit and rescore the manuscript on CPU.

**Files and scripts** — README.md, scripts/{lock_paper_numbers,screen_streaming_config,test_screen_streaming_config,verify_artifact}.py, paper/{MATH_SPEC.md,main.tex,numbers_lock.json,study_values.tex}, paper/scripts/{build_assets,build_deposit}.py, rebuilt paper/submission_package/ including the deposit and checksums, [round 3](<reports/2026-12-13 neurocomputing mock peer review r3.md>), docs/PROJECT_STATUS.md and this log.

**Verified commands and results [VERIFIED]** — SymPy differentiation confirms minimum gap min(κ−2q,κ+4d−4q). python -B scripts/lock_paper_numbers.py enumerated budgets 1 through 54,488 on clip 245. Sustained full-stack decode starts at 4,529 and 16,335 on 0.5B and 3,774 and 8,904 on 7B for caps 8 and 16 respectively. The small model at cap 16 briefly switches at 16,330. At cap 16 on 7B the logits-only forecast still selects vision at 784 and 4K. These are post hoc predictions. python -B scripts/test_screen_streaming_config.py passed four tests including 48 capacity cases. python -B paper/scripts/build_assets.py, build_submission_package.py and build_deposit.py rebuilt the package. python -B scripts/verify_artifact.py passed locally and from the final deposit with Git off PATH and HTTP proxies blocked, using installed dependencies. python -B paper/scripts/flight_check.py gave 8/11 (exit 1 for three holds), including lock and asset checks. No protected path differed from v1.0-experiments-frozen. The proof has 19 pages, 35 citations, no warnings, no Type 3 fonts and 220 used macros with none orphaned. Round 3 simulated consensus was 29/35. No GPU work.

**Open hypotheses and blockers [HYPOTHESIS]** — Portability and real device fit remain unverified. Human metadata, vitae and deposit/declarations remain pending.

**Next gate/action** — Keep local until confirmed metadata and DOI allow full submission clearance.

## 152. Path A checkpoint

**Date** — 13 December 2026.

**Trigger/objective** — Correct the Section 6.5 thousands separator and checkpoint Path A before isolating Path B.

**Files** — paper/main.tex, paper/scripts/build_assets.py, paper/study_values.tex, corresponding flat sources, EM ZIP, preview, companion deposit, manifest, checksums and both status documents.

**Verified commands and results [VERIFIED]** — python -B paper/scripts/build_assets.py, build_submission_package.py and build_deposit.py regenerated the local outputs. Page 14 shows −1,338.72 MiB. No warnings, Type 3 fonts or unused macros (221 used). python -B scripts/verify_artifact.py passed locally and from a new directory with Git unavailable and HTTP proxy access blocked. Flight 8/11. Both deposit ZIPs are tracked and under 50 MB. The tag comparison found no protected changes.

**Open hypotheses and blockers [HYPOTHESIS]** — Submission still awaits final author metadata, biographies and declarations/deposit. No external validation claim.

**Next gate/action** — Back up main and the annotated v1.0-path-a-paper-ready checkpoint. Restrict Path B to a read-only feasibility audit pending scope approval.

## 153. Path B CPU preregistration

**Date** — 13 December 2026.

**Trigger/objective** — Freeze B1 schedule brackets and flip, B2a paired latency and B2b physical capacity checks on exp/path-b-v2. Leave B3 on hold.

**Files** — scripts/{path_b_common,path_b_worker,fetch_path_b_assets,run_path_b_study,validate_path_b_evidence,test_path_b_study}.py, scripts/path_b_matrix.json, notebooks/autodl/hermes-path-b-v2.ipynb, [dated specification](<reports/2026-12-13 Path B CPU preregistration.md>), docs/PROJECT_STATUS.md and this log.

**Verified commands and results [VERIFIED]** — python -B scripts/test_path_b_study.py passed 10 tests including six historic worker records, guard retry, corruption and resume. python -B scripts/test_path_b_study.py --notebook ran all three code cells twice using mock workers in temporary directories. The 32g simulation yielded 76 workers and 120 exact pairs. The 24g simulation yielded five workers including a simulated native 50K lean OOM. Both archives passed revalidation, SHA-256 and CRC checks. The 14 B1 predictions all lead by over 10 MiB. The 16K same-config flip is decode on 408 versus chunk prefill on 227. Git diff against v1.0-experiments-frozen was empty for the protected paths. No GPU used or offsets fitted.

**Open hypotheses and blockers [HYPOTHESIS]** — Real latency, capacity and handoffs remain unmeasured. The quick gate has a 4.9-second timeout. Full asset hashing is disk-bound and has no five-second guarantee. The prepared 453 schedule supplies no cached-only queries.

**Next gate/action** — AutoDL CPU preparation and operator-run notebook in the two specified environments. Preserve all attempts and the two receipts. No Path A changes.

## 154. Path B 32 GiB evidence audit

**Date** — 13 December 2026.

**Trigger/objective** — Validate the operator-supplied Session A archive and interpret B1 and B2a under the preregistered rule.

**Files** — [Session A report](<reports/2026-12-13 Path B 32g execution audit.md>), docs/PROJECT_STATUS.md and this log.

**Verified commands and results [VERIFIED]** — Get-FileHash, Python ZipFile.testzip and validate_path_b_evidence.validate on a temporary extraction with original POSIX job paths. Receipt and summary match. 76 workers, 14/14 correct stages, 6/6 handoff brackets, both flip endpoints, 8.27 MiB median and 61.17 MiB maximum absolute error. All 120 paired outputs exact. 7B streaming TTFT and answer latency improved in both orders on 453. No 0.5B metric cleared the rule.

**Open hypotheses and blockers [HYPOTHESIS]** — Timing attribution and transfer beyond sample 453 are unresolved. The supplied files remain in Downloads.

**Next gate/action** — Physical 24 GiB B2b remains separate. No GPU launched by this audit.

## 155. Session A manuscript integration

**Date** — 14 December 2026, following the 13 December audit.

**Trigger/objective** — Integrate only B1 and B2a in the Path B draft. The operator skipped B2b and kept B3 on hold. Preserve main, the experiment tag, all prior evidence and the frozen calibration.

**Files** — The new evidence/archives/path-b-32g-2026-12-13/ archive and receipt, executed notebook, README, lock and offline scripts, paper source and blueprint, figures and tables, submission and deposit packages, audit and [Round 4](<reports/2026-12-13 neurocomputing mock peer review r4.md>), this log and PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — python -B scripts/verify_artifact.py passed in both the checkout and a clean directory after scripts/prepare_offline.py. All nine payloads matched. The lock reproduced all 76 receipts. Signed errors follow predicted minus measured. Stage matches were 16/16 and 14/14 on separate cohorts, 30/30 across seven clips. The 120 repeated timing comparisons preserved tokens and choices. Only 7B met both orders for streaming latency and replay rates. The original experiment files and offsets are unchanged. The staged Git check initially misread a tab separator. After correcting the parser, paper/scripts/flight_check.py returned 8 PASS and 3 human holds. The flat rebuild and build_assets.py --check passed. The 21-page proof has 35 citations, nine tables, five figures, 260 used macros and no technical warnings. The minimum finished lettering was 7.58 pt. The offline package contains no videos.

**Open hypotheses and blockers [HYPOTHESIS]** — The simulated review scores 30/35. Timing attribution to a specific intervention, generalization beyond the timed clip, and smaller-device fit are unresolved. Author placeholders, biographies, final declarations and DOI prevent submission.

**Next gate/action** — Author visual inspection before any push or merge. No GPU work.

## 156. Final submission package

**Date** — 14 December 2026.

**Trigger/objective** — Merge approved Path B into main, apply the confirmed correspondence, affiliation, CRediT, ORCIDs, biographies, unfunded statement and reserved version DOI. Add only the two Figure 5 panel references to the scientific body.

**Files** — README.md, CITATION.cff, paper/main.tex, paper/references.bib, paper/submission_package including Word files and Zenodo companion, this log, PROJECT_STATUS.md and the [release audit](<reports/2026-12-14 submission package v2.md>).

**Verified commands and results [VERIFIED]** — Git fast-forwarded to 42f28ca and incorporated origin/main f505a0b without changing the approved tree. build_submission_documents.cjs, build_submission_package.py and build_deposit.py regenerated the package. python -B paper/scripts/flight_check.py passed 11/11. python -B scripts/verify_artifact.py passed in the checkout and after prepare_offline.py in an isolated deposit directory. The 21-page proof contains both ORCIDs and a single corresponding author. The journal source ZIP has 19 unique flat files. No changes to locked results, figures, tables, inference or archived evidence.

**Open hypotheses and blockers [HYPOTHESIS]** — External publication status and portal acceptance cannot be inferred from a local pass. The signed declarations tool output and separate author photos remain external submission items.

**Next gate/action** — Publish the approved main and annotated v2.0-paper-submission tag. The authors control deposit publication and Editorial Manager submission.

## 157. Pre-submission text and table polish

**Date** — 14 December 2026.

**Trigger/objective** — Clarify the scoring baseline, stage tables, algorithm cost, schedule results and release citation while preserving all measurements and artwork.

**Files** — scripts/lock_paper_numbers.py, paper/scripts/build_assets.py, paper manuscript, references, outline, abstract, lock text, study macros, generated tables, submission package, deposit checksums and companion, this log and PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — python -B runs of build_submission_package.py, build_deposit.py, build_assets.py --check, flight_check.py and scripts/verify_artifact.py passed. The clean offline deposit passed prepare_offline.py and verify_artifact.py (11/11). Only the abstract field changed in the JSON lock. All 262 study macros are used. The 21-page preview has no Type 3 fonts, unresolved references, LaTeX or BibTeX warnings or overfull boxes above 2 pt. Checked pages 1, 13, 15–17, 20 and 21 visually. The five embedded source ZIP figures match ccd7581 byte for byte. The ledger-matched CVPR paper confirms pages 18523–18533. On Windows Python 3.13, timeit.repeat on screen_streaming_config.screen (five batches of 50 calls per original configuration, excluding input loading) gave per-call medians of 0.261–0.666 ms with all 16 stage predictions reproduced.

**Open hypotheses and blockers [HYPOTHESIS]** — CPU time depends on the host and schedule. External deposit contents have not been checked.

**Next gate/action** — Use the refreshed manifest when assembling the deposit. Keep all tags fixed and defer figure changes.

## 158. Figure candidates for review

**Date** — 14 December 2026.

**Trigger/objective** — Align intervention colors and math italics in Figure 1 and compare the probe peaks and KV payload in Figure 2 without replacing submission art.

**Files** — paper/figure_sources/Figure_1.drawio and Figure_2.svg, both PDFs and 300 dpi previews in paper/figure_candidates, this log and PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — draw.io --export --format pdf --crop --border 4 and CPU Matplotlib exports passed PyMuPDF inspection. Minimum print sizes were 7.52 pt at 190 mm and 8.70 pt at 152.4 mm. Both PDFs contain embedded Arial, no Type 3 fonts or raster images, and no out-of-bounds text. Checked both previews and matched all Figure 2 data labels against merged.probe in the unchanged numbers lock. The scoring peak increase was 16.7 times the saturated KV payload increase.

**Open hypotheses and blockers [HYPOTHESIS]** — Final sizing in the compiled manuscript remains untested.

**Next gate/action** — Await visual approval before integration.

## 159. Stage envelopes and schedule handoff candidate

**Date** — 14 December 2026.

**Trigger/objective** — Figures 1 and 2 approved. Stage Figure 3 with frozen forecasts and measured overlays.

**Files** — paper/figure_sources/Figure_3.svg, paper/figure_candidates/Figure_3.pdf and Figure_3_preview.png, this log and PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — CPU python -B with path_b_common.frozen() and streaming_memory_model.prediction checked every integer budget in 784–50,000 for clip 245 and 10,000–21,000 for clips 408 and 227. Sustained decode starts at 8,904, 12,453 and 18,908 respectively. Temporary wins begin at 12,449 and 16,642 for the latter two. The plotted grids use 40 and 100 slots plus the exact sustained thresholds and test points. All six predictions match the lock. Raw Session A attribution confirms QD minus CP of +14.85 and −18.82 MiB at 16K. PyMuPDF verified 190 mm width, minimum 8.12 pt, embedded Arial, zero out-of-bounds text, no Type 3 fonts or raster images. Reviewed the 300 dpi render.

**Open hypotheses and blockers [HYPOTHESIS]** — The exact crossover budgets are predictions. The measured overlays test discrete budgets only.

**Next gate/action** — Await Figure 3 approval before integration.

## 160. Exact-parity stack illustration

**Date** — 14 December 2026.

**Trigger/objective** — Figure 3 approved. Stage the Section 5 comparison of visual logits, pre-normalization capture and rotary sharing.

**Files** — paper/figure_sources/Figure_4.drawio, paper/figure_candidates/Figure_4.pdf and Figure_4_preview.png, this log and PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — CPU Python read the unchanged numbers lock. The Table 7 median peak changes are −1,875.84 MiB against baseline16 and −615.09 MiB against logits. Table 4 gives −193.61 MiB for logits plus sharing versus logits on the anchor. These are separate comparisons. Draw.io Desktop --export --format pdf --crop --border 4 and PyMuPDF produced a visually checked 300 dpi render. All 72 nonempty spans are in bounds, with a 7.52 pt minimum at 190 mm. Four embedded Arial variants, zero Type 3 fonts and zero raster images.

**Open hypotheses and blockers [HYPOTHESIS]** — Final manuscript pagination remains untested.

**Next gate/action** — Await Figure 4 approval before integration.

## 161. Anchor ablation candidate

**Date** — 14 December 2026.

**Trigger/objective** — Figure 4 approved. Stage the five-arm anchor chart as Figure 5 for visual review.

**Files** — paper/figure_sources/Figure_5.svg, paper/figure_candidates/Figure_5.pdf and Figure_5_preview.png, this log and PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — CPU python -B with Matplotlib and PyMuPDF matched the five locked anchor rows to Table 4(c), including the chunk-prefill to vision-tower handoff. Full stack versus native reduced peak allocated memory by 56.5% and peak reserved memory by 62.0% on clip 453. Both percentages were checked against unrounded peaks. The SVG and PDF agree on all 37 text elements. The 189.48 mm PDF has embedded Arial, 8.7 pt minimum text, no Type 3 fonts, raster images or out-of-bounds text. Visually inspected the 300 dpi PDF render.

**Open hypotheses and blockers [HYPOTHESIS]** — Final manuscript placement remains untested.

**Next gate/action** — Await Figure 5 approval before integration.

## 162. Held-out sweep candidate

**Date** — 14 December 2026.

**Trigger/objective** — Figure 5 approved. Stage Figure 6 with stage-colored forecasts, a small-model inset and paired log-scale errors.

**Files** — paper/figure_sources/Figure_6.svg, paper/figure_candidates/Figure_6.pdf and Figure_6_preview.png, this log and PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — CPU python -B with Matplotlib and PyMuPDF checked all 16 merged sweep rows against Table 5 and its signed-error macros. The 300 MiB line comes from gate_limits.absolute_mib. The open triangle marks the unscored capacity control. The sole naive win was 7B / 16 / 4K / S (3.92 versus 52.65 MiB). All SVG and PDF text matched. The 190 mm PDF uses embedded Arial with 8.1 pt minimum lettering and no Type 3 fonts, raster images or out-of-bounds text. Checked the 300 dpi rendering visually. Close points retain their true coordinates and the detail panel separates the small-model cluster.

**Open hypotheses and blockers [HYPOTHESIS]** — Final placement in the manuscript remains untested.

**Next gate/action** — Await Figure 6 approval before integration.

## 163. Schedule contrasts and streaming TTFT candidate

**Date** — 14 December 2026.

**Trigger/objective** — Figure 6 approved. Stage Figure 7 for review with the schedule and alternating-order measurements.

**Files** — paper/figure_sources/Figure_7.svg, paper/figure_candidates/Figure_7.pdf and Figure_7_preview.png, this log and PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — CPU python -B using Matplotlib and PyMuPDF checked the 14 locked rows against Table 8 and four streaming paired medians and percentile intervals against Table 9. Both 7B intervals lie below zero. The 0.5B native-first interval includes zero. The SVG and PDF agree on 104 text spans. The 190 mm vector PDF has 8.2 pt minimum type, embedded Arial only, zero Type 3 fonts, raster images or out-of-bounds spans. Visually checked the 300 dpi render.

**Open hypotheses and blockers [HYPOTHESIS]** — Final manuscript placement remains untested.

**Next gate/action** — Await Figure 7 approval before integration.

## 164. Seven-figure integration

**Date** — 14 December 2026

**Trigger/objective** — Integrate approved artwork, resolve transient schedule wins, repair the scatter orientation and clarify the fixed pair and latency labels. Keep the revision local.

**Files** — paper/main.tex, study_values.tex, OUTLINE.md, figure_sources, figures, submission_figures, submission_package, the asset, submission, deposit and flight scripts, scripts/verify_artifact.py, requirements-cpu.txt, .gitattributes, assets/overview.png, README.md, this log, PROJECT_STATUS.md and the [audit report](<reports/2026-12-14 seven-figure integration.md>). Removed temporary candidates and obsolete chart PNGs.

**Verified commands and results [VERIFIED]** — CPU python -B paper/scripts/build_assets.py --check, build_submission_package.py, build_deposit.py, flight_check.py and python -B scripts/verify_artifact.py passed. Checkout and fresh offline verification each passed 11/11. The 22-page PDF has seven vector figures with minimum finished lettering above 7.28 pt. For clip 227 the predicted decode margin briefly turns positive at 16,642 slots and stays positive from 18,908 through 21,000. No refit, evidence change or tag movement.

**Open hypotheses and blockers [HYPOTHESIS]** — Portal rendering and final author preference remain unconfirmed.

**Next gate/action** — Review the local proof and decide on Zenodo versioning before any push or upload.

## 165. Figure 3b mask alignment

**Date** — 14 December 2026

**Trigger/objective** — Separate aligned-mask excursions from the majority branch without losing integer forecasts or obscuring clip 408.

**Files** — paper/scripts/build_assets.py, paper/figure_sources/Figure_3.svg, paper/figures/fig3.pdf, paper/submission_figures/Figure_3.pdf, the Figure 3 caption in paper/main.tex, corresponding flat files and local package outputs, checksums, this log and PROJECT_STATUS.md.

**Verified commands and results [VERIFIED]** — CPU python -B paper/scripts/build_assets.py and --check, build_submission_package.py, build_deposit.py, flight_check.py and python -B scripts/verify_artifact.py passed. A fresh standalone extraction with prepare_offline.py and verify_artifact.py passed without Git or Draw.io on PATH. Both flight suites passed 11/11.

[VERIFIED] Each SVG curve pair contains 9,626 unaligned and 1,375 aligned budgets. Both lines retain the original stage maxima. Only the ribbon fill uses a common plotting grid. Alignment describes the full chunk at capacity. Other chunks sometimes determine the maximum. Read-only profiling found aligned peak-setting chunks at 1,368 budgets for clip 408 and 1,236 for clip 227. Clip 227 first wins at 16,642 (+13.5376 MiB) and stays ahead from 18,908 through 21,000. Clip 408 stays ahead from 12,453.

[VERIFIED] Page 10 of 22, 190 × 91.95 mm standalone, 172 mm placed, 7.33 pt minimum placed lettering. Embedded Arial only, no Type 3 fonts, raster images or clipped spans. Panel (b) passed collision inspection. The separate nature-figure checker still flags two background gridlines behind the CP-dominant label in panel (a), also present before this change. Panel (a) matched the previous 300 dpi render pixel for pixel and remained legible. No other figure or table changed.

**Open hypotheses and blockers [HYPOTHESIS]** — Advisor feedback is pending.

**Next gate/action** — Share the local proof for review before any push or change to the deposit.

## 166. Analytical prediction and calibration audit

**Date** — 2026-12-14

**Trigger/objective** — Address advisor and audit feedback on contributions, calibration dependence, slope conditions, scope and reproducibility in a local CPU-only revision.

**Files** — README.md, CITATION.cff, assets/overview.png, scripts/lock_paper_numbers.py, paper/main.tex, MATH_SPEC.md, OUTLINE.md, numbers_lock.json, abstract.tex, study_values.tex, build_assets.py, build_deposit.py, flight_check.py, Figures 1–2, Table 2 and 5 assets, cover letter, flat sources, submission and deposit outputs, this log, PROJECT_STATUS.md and the [audit](<reports/2026-12-14 analytical prediction and calibration audit.md>).

**Verified commands and results [VERIFIED]** — CPU python -B runs of paper/scripts/build_assets.py --rebuild-drawio, build_assets.py --check, build_submission_package.py, build_deposit.py, flight_check.py and scripts/verify_artifact.py passed. Fresh extraction with prepare_offline.py and verify_artifact.py passed without Git or Draw.io on PATH. Both environments passed 11/11. The 237-word abstract and 23-page proof separate raw winners (16/16 and 13/14) from frozen winners (16/16 and 14/14). Only diagnostics and abstract differ in the lock. All seven figures meet the print floor. No Type 3 fonts, LaTeX/BibTeX warnings, unresolved references or overfull boxes above 2 pt. No GPU work or remote update.

**Open hypotheses and blockers [HYPOTHESIS]** — Allocation alone cannot certify fit. No causal attribution for the visible-memory difference between sessions. Advisor review pending.

**Next gate/action** — Share the local proof with Prof. Xiuxing Li for review before any remote update.


## 167. Antigravity workspace migration and Codex transcript archive

**Date** — 2026-12-14

**Trigger/objective** — Migrate the active HERMES research workflow from OpenAI Codex to Google Antigravity (CPU-only), archive matching Codex session transcripts locally, and establish native Antigravity invariant rules.

**Files** — `.gitignore`, `.agents/rules/hermes-invariants.md`, gitignored `docs/codex_archive/*.md` (6 transcripts), this log and `docs/PROJECT_STATUS.md`.

**Verified commands and results [VERIFIED]** — Initial checkout state confirmed on `main` at `178d202` (4 commits ahead of `origin/main`, clean working tree) with protected tags `v1.0-experiments-frozen`, `v1.0-path-a-paper-ready`, and `v2.0-paper-submission`. A streaming Python converter processed all 5 `cwd=E:\Masters\Proj\Harmes\HERMES` Codex JSONL sessions plus the Dec 12 `-els` session (`rollout-2026-12-12T23-25-25-01a26adb-e5e4-7b40-b68b-35752274bb2d.jsonl`, matched via first user prompt referencing the HERMES Neurocomputing editorial package), exporting 6 Markdown transcripts (`163.91 KB`, `1.06 KB`, `1.09 KB`, `1.20 KB`, `447.04 KB`, and `28.25 KB`) with zero `data:image/`, `<environment_context>`, or `</INSTRUCTIONS>` leaks. `git check-ignore -v docs/codex_archive/` confirmed gitignore rule `.gitignore:10`. No GPU jobs run; `paper/`, `calibration.json`, `evidence/`, and Git tags untouched; no commit or push executed.

**Open hypotheses and blockers [HYPOTHESIS]** — Advisor review of the 23-page local proof remains pending before any remote push or Zenodo/journal deposit decision.

**Next gate/action** — Await user instruction on next research or submission step (or commit of `.gitignore`, `.agents/rules/hermes-invariants.md`, and docs sync).

## 168. Submission bundle exclusion check and migration commit

**Date** — 2026-12-14

**Trigger/objective** — Verify `docs/codex_archive/` exclusion from submission/deposit bundles and commit the local Antigravity migration scaffolding on `main`.

**Files** — `.gitignore`, `.agents/rules/hermes-invariants.md`, `docs/PROJECT_STATUS.md`, and `docs/research_log.md` (read-only inspection of `paper/scripts/build_submission_package.py` and `paper/scripts/build_deposit.py`).

**Verified commands and results [VERIFIED]** — `paper/scripts/build_submission_package.py` packages only explicit `SOURCE_NAMES` under `paper/` into `neurocomputing_em_source.zip`, and `paper/scripts/build_deposit.py` builds `hermes-manuscript-repro-bundle.zip` from an explicit allowlist (`paper/numbers_lock.json` sources, explicit root/scripts/notebooks, and `paper/` globs) rather than walking `docs/`, so `docs/codex_archive/` is excluded without modifying `paper/`. Staged and committed `.gitignore`, `.agents/rules/hermes-invariants.md`, `docs/PROJECT_STATUS.md`, and `docs/research_log.md` locally on `main` (no push, no GPU jobs, `paper/`, `calibration.json`, `evidence/`, and protected tags untouched).

**Open hypotheses and blockers [HYPOTHESIS]** — Advisor review of the 23-page local proof remains pending before any remote push or Zenodo/journal deposit decision.

**Next gate/action** — Await advisor review feedback before any remote push or submission/deposit action.

## 169. Sequential table numbering (Tables 1–11) and Figure 3/4/6 label sync

**Date** — 2026-12-14

**Trigger/objective** — Replace custom lettered `Table A`/`Table B` numbering with sequential `Table 1`–`Table 11` numbering and synchronize embedded figure labels in Figures 3, 4, and 6 (CPU-only, local `main` only).

**Files** — `paper/main.tex`, `paper/scripts/build_assets.py`, `paper/figure_sources/Figure_4.drawio`, `paper/figure_sources/drawio_sha256.json`, regenerated `Figure_3`/`Figure_4`/`Figure_6` SVGs and PDFs (`paper/figure_sources/`, `paper/figures/`, `paper/submission_figures/`, `paper/submission_package/em_source/`), `paper/submission_package/manuscript_preview.pdf`, `paper/submission_package/neurocomputing_em_source.zip`, `paper/submission_package/deposit/hermes-manuscript-repro-bundle.zip`, `paper/submission_package/SHA256SUMS.txt`, `paper/submission_package/zenodo_upload_manifest.md`, `README.md`, `paper/OUTLINE.md`, `paper/MATH_SPEC.md`, this log, and `docs/PROJECT_STATUS.md`.

**Verified commands and results [VERIFIED]** —
- Removed `detailtable`/`\detailheading` in `paper/main.tex` and converted `diag:setup` (Table 4) and `diag:ablation` (Table 7) to standard `\caption`/`\label` tables, yielding sequential `Table 1`–`Table 11` (`Table A`→`4`, old `4`→`5`, old `5`→`6`, `Table B`→`7`, old `6`→`8`, old `7`→`9`, old `8`→`10`, old `9`→`11`) with zero remaining `Table A`/`Table B` references across `paper/main.tex`, `README.md`, `paper/OUTLINE.md`, `paper/MATH_SPEC.md`, and the 23-page PDF.
- Updated `Figure 3(a)` (`Measured peak (Table 6)`), `Figure 3(b)` (`Measured (Table 10b)`), `Figure 6(b)` (`Pre-replay limit: 300 MiB`), and `Figure 4` chips (`Table 9 · 5 clips · vs. baseline16`, `Table 9 · 6 clips · vs. logits`, `Table 5 · anchor · vs. logits`).
- `python -B paper/scripts/build_assets.py --rebuild-drawio`, `build_assets.py --check`, `build_submission_package.py`, `build_deposit.py`, `flight_check.py` (11/11 PASS), `scripts/verify_artifact.py` (PASS), and fresh standalone offline verification without Git or Draw.io on PATH (PASS) all succeeded with 0 LaTeX/BibTeX warnings, 0 undefined references, 0 overfull hboxes > 2 pt, 0 Type 3 fonts, embedded Arial TrueType only, and minimum placed figure font sizes of `7.3327 pt` (Figure 3, `190.00 × 91.95 mm`, `8.100 pt` standalone), `7.2848 pt` (Figure 4, `188.38 × 99.14 mm`, `7.458 pt` standalone), and `7.3327 pt` (Figure 6, `190.00 × 149.58 mm`, `8.100 pt` standalone).
- Visually inspected all pages of `paper/submission_package/manuscript_preview.pdf` containing Figures 3, 4, and 6 and Tables 1–11 (including Table 6's `N = native` footnote and all 12 rows of Table 10(a)).
- Protected tags (`v1.0-experiments-frozen`, `v1.0-path-a-paper-ready`, `v2.0-paper-submission`), `calibration.json`, `evidence/`, and `paper/numbers_lock.json` remain untouched.

**Open hypotheses and blockers [HYPOTHESIS]** — Advisor review of the 23-page local proof remains pending before any remote push or Zenodo/journal deposit decision.

**Next gate/action** — Share the local proof for advisor review before pushing or uploading.

## 170. Three-author manuscript byline, corresponding-author transfer, and companion sync

**Date** — 2026-12-14

**Trigger/objective** — Update manuscript authorship (`Mohammad Hamim`, `Diwei Su`, `Xiuxing Li`), transfer corresponding-author designation to `Xiuxing Li (xxl@bit.edu.cn)`, update running header and CRediT, and synchronize submission companions locally on `main` (CPU-only, no push).

**Files** — `paper/main.tex`, `paper/submission_package/em_source/main.tex`, `paper/submission_package/cover_letter.md`, `paper/submission_package/cover_letter.docx`, `paper/submission_package/vitae.txt`, `paper/submission_package/vitae.docx`, `paper/submission_package/highlights.docx`, `paper/submission_package/author_checklist.md`, `paper/submission_package/manuscript_preview.pdf`, `paper/submission_package/neurocomputing_em_source.zip`, `paper/submission_package/deposit/hermes-manuscript-repro-bundle.zip`, `paper/submission_package/SHA256SUMS.txt`, `paper/submission_package/zenodo_upload_manifest.md`, `README.md`, this log, and `docs/PROJECT_STATUS.md`.

**Verified commands and results [VERIFIED]** —
- Updated `paper/main.tex`: removed two-author `\stmauthors` override so CAS formats `Mohammad Hamimᵃ, Diwei Suᵇ and Xiuxing Liᵃ,*`; set `\shortauthors{Mohammad Hamim et al.}` and `\hypersetup{pdfauthor={Mohammad Hamim, Diwei Su, and Xiuxing Li}}`; moved `\cormark[1]` to `Xiuxing Li` (`xxl@bit.edu.cn`); added `Diwei Su` (`Beijing Normal University, Beijing, China`, ORCID `0000-0002-2503-4202`, `dvsu@mail.bnu.edu.cn`); updated CRediT (`Mohammad Hamim`: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing -- original draft; `Diwei Su`: Validation, Writing -- review \& editing; `Xiuxing Li`: Supervision, Writing -- review \& editing).
- Updated `cover_letter.md`/`cover_letter.docx`, `vitae.txt`/`vitae.docx` (`3 bios, word counts [61, 23, 57]` using only verified user-provided facts for Diwei Su), `author_checklist.md`, and `README.md` manuscript header while keeping `CITATION.cff` and Reference `[35]` (`10.5281/zenodo.25161133`) unchanged.
- `node paper/scripts/build_submission_documents.cjs`, `python -B paper/scripts/build_submission_package.py` (`0` LaTeX/BibTeX warnings, `0` undefined refs, `0` overfull > 2 pt), `build_deposit.py`, `flight_check.py` (11/11 PASS), `scripts/verify_artifact.py` (PASS), and fresh standalone offline verification without Git or Draw.io on PATH (PASS) all succeeded.
- Visually inspected Page 1, Page 2, Page 21 (CRediT), and Page 23 (Ref. `[35]`) of `paper/submission_package/manuscript_preview.pdf`. Protected tags, `calibration.json`, `evidence/`, and `paper/numbers_lock.json` remain untouched.

**Open hypotheses and blockers [HYPOTHESIS]** — Diwei Su's full biography and author photo remain pending from him prior to Editorial Manager upload. Advisor review of the 23-page local proof remains pending before any remote push or deposit decision.

**Next gate/action** — Email `paper/submission_package/manuscript_preview.pdf` to Prof. Xiuxing Li for review; collect Diwei Su's full bio/photo before portal submission.

## 171. Figure 6(b) bottom y-axis padding fix

**Date** — 2026-12-14

**Trigger/objective** — Eliminate bottom-spine collision on the `7B / 16 / 50K / N*` row in Figure 6(b) locally on `main` (CPU-only, no push).

**Files** — `paper/scripts/build_assets.py` (line 630 `ylim`), regenerated `Figure_6.svg` and `Figure_6.pdf` (`paper/figure_sources/`, `paper/figures/`, `paper/submission_figures/`, `paper/submission_package/em_source/`), `paper/submission_package/manuscript_preview.pdf`, `paper/submission_package/neurocomputing_em_source.zip`, `paper/submission_package/deposit/hermes-manuscript-repro-bundle.zip`, `paper/submission_package/SHA256SUMS.txt`, `paper/submission_package/zenodo_upload_manifest.md`, this log, and `docs/PROJECT_STATUS.md`.

**Verified commands and results [VERIFIED]** —
- Updated Figure 6(b) `ylim` in `paper/scripts/build_assets.py` from `(len(rows) - 0.5, -0.5)` to `(len(rows) - 0.25, -0.75)` for symmetric `±0.75`-row clearance above the x-axis spine and below the top edge.
- `python -B paper/scripts/build_assets.py`, `build_assets.py --check`, `build_submission_package.py` (`0` LaTeX/BibTeX warnings, `0` undefined refs, `0` overfull > 2 pt), `build_deposit.py`, `flight_check.py` (11/11 PASS), `scripts/verify_artifact.py` (PASS), and fresh standalone offline verification without Git or Draw.io on PATH (PASS) all succeeded.
- Visually inspected `Figure_6.pdf` (`190.00 × 149.58 mm`, `8.100 pt` standalone, `0` Type 3 fonts, embedded Arial TrueType only) and Page 16 of `paper/submission_package/manuscript_preview.pdf` (`7.3327 pt` min placed Arial, all spans in bounds): `7B / 16 / 50K / N*` open amber triangle, connector, and naive `×` clear the bottom x-axis spine cleanly, and ticks, axis title, and `7B / 16 / 4K / S` note remain unobstructed.
- Figures 1–5 and 7, all tables, all manuscript text, `numbers_lock.json`, `calibration.json`, `evidence/`, and protected tags remain untouched.

**Open hypotheses and blockers [HYPOTHESIS]** — Advisor and co-author review pending (`manuscript_preview.pdf` ready to send to Diwei Su; Diwei Su's full bio/photo pending before portal upload).

**Next gate/action** — Share `paper/submission_package/manuscript_preview.pdf` with Diwei Su and Prof. Xiuxing Li for review before any remote push or upload.

## 172. CPU-only adversarial audit-closure pass (Blockers B2–B4, Majors M1–M9, Minors)

**Date** — 2026-12-15

**Trigger/objective** — Close all non-GPU Blockers (B2–B4), Majors (M1–M9), and Minors locally on `main` ahead of co-author sign-off and Zenodo `v2.1` minting (CPU-only, no push).

**Files** — `scripts/screen_streaming_config.py`, `scripts/test_screen_streaming_config.py`, `scripts/lock_paper_numbers.py`, `paper/numbers_lock.json`, `paper/OUTLINE.md`, `paper/figure_sources/Figure_1.drawio`, `paper/figure_sources/drawio_sha256.json`, `paper/scripts/build_assets.py`, `paper/scripts/flight_check.py`, `paper/main.tex`, `paper/references.bib`, `paper/abstract.tex`, `paper/study_values.tex`, `paper/tables/tab1_streamingbench.tex`–`tab7_stack.tex`, regenerated `Figure_1.pdf` and `Figure_3.svg`/`Figure_3.pdf`, `paper/submission_package/{cover_letter.md,cover_letter.docx,highlights.txt,highlights.docx,manuscript_preview.pdf,neurocomputing_em_source.zip,SHA256SUMS.txt,zenodo_upload_manifest.md,deposit/hermes-manuscript-repro-bundle.zip}`, `README.md`, this log, and `docs/PROJECT_STATUS.md`.

**Verified commands and results [VERIFIED]** —
- **B2 (`§1, §6.6, Table 10`)**: Disclosed the preregistered $\ge 10$~MiB predicted-lead selection rule (including moving clip 227 at $F=8$ from 3,500 to 3,000 slots), added `Pred. gap` alongside `Obs. gap` in Table 10, reported exact per-stage signed errors (`-33.45` to `+30.96` MiB among top-two competing stages / `-38.34` to `+30.96` MiB overall at `0.5B`; `-61.17` to `+9.00` MiB overall / `-61.17` to `-30.39` MiB top-two at `7B`), removed all `"30/30"` claims, and stated reliable stage separation is supported for margins $\gtrsim 25$~MiB.
- **B3 (`Abstract, §4.5, Algorithm 1, Figure 1, §7.1, §8`)**: Repositioned Algorithm 1 as pre-replay stage targeting plus a conservative `EXCEEDS` capacity screen, updated `Figure_1.drawio` (`PROJECTED SAFE (conditional)` / `unvalidated`), and highlighted the reproducible 7B underestimation band (`-63.88` to `-29.15` MiB in Table 6; `-61.17` to `-30.39` MiB in Table 10).
- **B4 (`paper/main.tex`)**: Aligned the Elsevier generative-AI disclosure with `docs/research_log.md` and `.agents/` (`ChatGPT, OpenAI Codex, Gemini, and Google Antigravity`).
- **M1–M9 & Minors**: Added dry-run/short-prefix contrast (§2.3, §7.2); added the 30-residual single global-offset row (`37.06` MiB: `16/16`, `29.80`/`69.92` MiB on clip 245; `13/14`, `12.41`/`67.21` MiB on extra schedules) to Table 7; labeled `B*` thresholds as model-implied with `±8.27` / `±26.56` MiB sensitivity bands in §4.4 and Figure 3; tightened §3 framing; reported raw `n=3` CUDA-tower pairs (`[-0.24, 0.47, 2.93]` and `[-0.38, 0.07, 0.10]` ms) in Table 9(b) and exact two-sided Wilcoxon signed-rank `p`-values across 12 pooled pairs in Table 11 (`0.5B`: `stream_ttft=0.0024`, `qa_ttft=0.9097`, `answer=0.0049`, `decode=0.6772`, `frames/s=0.0049`, `answers/s=0.0049`; `7B`: `stream_ttft=0.0010`, `qa_ttft=0.6221`, `answer=0.0005`, `decode=0.4697`, `frames/s=0.0005`, `answers/s=0.0005`); retitled §5 (`Guarded Bottleneck-Shifting Interventions`, `69.8%` from `logits16`); synced `cover_letter`, `highlights.txt`, and `README.md`; noted operator-reported 16 GiB capacity in Table 9; updated `screen_streaming_config.py` (`numbers.Real`/`Integral`, excluding `bool`, with NumPy scalar unit test); hardened `flight_check.py` (`placeholders` scanning `highlights.txt` + `zenodo_upload_manifest.md`, direct `abstract.tex` verification, non-blocking `[PENDING HUMAN GATE]` summary + `--strict-preupload`); fixed PDF Subject/Keywords metadata, notation collisions (`n_{vis}`, Table 3 symbols, `Q_max=93`), Table 2(b) footnote, and BibTeX revision/access dates (`66bc4def`, `12 December 2026`).
- `python -B scripts/lock_paper_numbers.py --check`, `paper/scripts/build_assets.py --check`, `build_submission_package.py` (`0` LaTeX/BibTeX warnings, `0` undefined refs, `0` overfull > 2 pt), `build_deposit.py`, `flight_check.py` (`11/11 PASS`), `scripts/verify_artifact.py` (`Flight 11/11 PASS | 0 pending | Artifact PASS`), and fresh standalone offline verification without Git or Draw.io on PATH (`PASS`, `5/5` screen tests) all succeeded. `10.5281/zenodo.25161133`, `CITATION.cff`, Reference `[35]`, and protected tags remain untouched.

**Open hypotheses and blockers [HYPOTHESIS]** — Diwei Su's full biography (`B.Sc.` / career details) and passport photo, author verification of Mohammad Hamim's `B.Sc.` year (`2026` in `vitae.txt`), Declarations Tool PDF, and Zenodo `v2.1` minting remain pending before Editorial Manager upload.

**Next gate/action** — Obtain Diwei Su and Prof. Xiuxing Li's sign-off on `paper/submission_package/manuscript_preview.pdf` and confirm `vitae.txt` details before minting Zenodo `v2.1` and pushing.

## 173. Remove literal Markdown asterisks in Section 4.5

**Date** — 2026-12-15

**Trigger/objective** — Remove literal `**` Markdown bolding leaks below Algorithm 1 in `paper/main.tex` (§4.5) and verify clean math signs, inequalities, and full submission/offline checks (CPU-only, no push).

**Files** — `paper/main.tex`, `paper/submission_package/{em_source/main.tex,manuscript_preview.pdf,neurocomputing_em_source.zip,SHA256SUMS.txt,zenodo_upload_manifest.md,deposit/hermes-manuscript-repro-bundle.zip}`, this log, and `docs/PROJECT_STATUS.md`.

**Verified commands and results [VERIFIED]** —
- Removed literal `**` around `pre-replay stage targeting`, `conservative exceedance screen`, and `no empirical validation in this study` in `paper/main.tex` line 442 (`0` remaining `**` or backticks across `paper/main.tex`), verified `$-63.88$` to `$-29.15$` / `$-61.17$` to `$-30.39$` math minus signs and `$\gtrsim 25$` / `$\ge 10$` inequalities without duplicated symbols.
- `python -B paper/scripts/build_submission_package.py` (`0` LaTeX/BibTeX warnings, `0` undefined refs, `0` overfull > 2 pt), `build_deposit.py`, `flight_check.py` (`11/11 PASS`), `scripts/verify_artifact.py` (`Flight 11/11 PASS | 0 pending | Artifact PASS`), and fresh standalone offline verification without Git or Draw.io on PATH (`PASS`) all succeeded.
- Visually inspected Page 11 of `paper/submission_package/manuscript_preview.pdf`: zero stray asterisks, clean math minus signs and typography.

**Open hypotheses and blockers [HYPOTHESIS]** — Diwei Su's full biography/photo, Mohammad Hamim's `B.Sc.` year confirmation, Declarations Tool PDF, and Zenodo `v2.1` minting remain pending before Editorial Manager upload.

**Next gate/action** — Share `paper/submission_package/manuscript_preview.pdf` with co-authors for final sign-off.

## 174. Path A CPU-only audit-closure & FakeTensor baseline pass

**Date** — 2026-12-15

**Trigger/objective** — Execute Path A (CPU-only audit-closure and baseline pass) locally on `main`: remove unvalidated `PROJECTED SAFE` and the post-hoc `>= 25 MiB` cutoff, lead with zero-offset analytical results, qualify Title/Abstract/scope to LLaVA-OneVision FIFO on a 32 GiB tier, add a real CPU `FakeTensor` single-forward dry-run baseline (Tables 1 and 7), tighten §3.1, add a §4.2 tensor-lifetime accounting table, rebuild all assets/companions, and pass 11/11 + standalone offline verification (no GPU runs, no push).

**Files** — `scripts/eval_faketensor_baseline.py`, `results/faketensor_baseline.json`, `scripts/screen_streaming_config.py`, `scripts/test_screen_streaming_config.py`, `scripts/lock_paper_numbers.py`, `paper/numbers_lock.json`, `paper/OUTLINE.md`, `paper/MATH_SPEC.md`, `paper/abstract.tex`, `paper/study_values.tex`, `paper/figure_sources/Figure_1.drawio`, `paper/figure_sources/drawio_sha256.json`, `paper/figures/fig1.{pdf,png}`, `paper/submission_figures/Figure_1.pdf`, `paper/scripts/flight_check.py`, `paper/scripts/build_deposit.py`, `paper/main.tex`, `paper/submission_package/{cover_letter.md,cover_letter.docx,highlights.txt,highlights.docx,manuscript_preview.pdf,neurocomputing_em_source.zip,SHA256SUMS.txt,zenodo_upload_manifest.md,deposit/hermes-manuscript-repro-bundle.zip,em_source/*}`, `README.md`, this log, and `docs/PROJECT_STATUS.md`.

**Verified commands and results [VERIFIED]** —
- Created and ran `scripts/eval_faketensor_baseline.py` (`torch 2.12.0+cpu`, `transformers 5.10.2`, `FakeTensorMode` single-forward `batch=1, seq=196*F`, FP16, SDPA), writing `results/faketensor_baseline.json` and hashing it into `paper/numbers_lock.json`: `1,911.14 / 8,610.66 MiB` median/max absolute error on clip 245 (16 cells) and `440.09 / 1,441.33 MiB` on the 6 additional schedules (14 cells); `python -B scripts/eval_faketensor_baseline.py --check` passed.
- Removed `PROJECTED SAFE` cleanly from `scripts/screen_streaming_config.py` (`screen()` returns `PROJECTED EXCEEDS CAPACITY` when `peak > capacity_mib` else `BOUNDARY ABSTAIN (target-device allocator verification required)`), Algorithm 1, `Figure_1.drawio` (`Compare M̂ vs C_dev` -> `EXCEEDS CAPACITY` / `BOUNDARY ABSTAIN`), Abstract, `§1`, `§4.5`, `§7.1`, `§8`, `paper/MATH_SPEC.md`, `cover_letter.md`, and `README.md`; `python -B scripts/test_screen_streaming_config.py` passed (`4/4`).
- Qualified Title (`Predicting Peak GPU Memory and Bottleneck Stages in Streaming LLaVA-OneVision Inference`), `pdfsubject`, Abstract (`233/250 words`), and `§1` to LLaVA-OneVision (`0.5B`/`7B`), FIFO eviction, `Transformers 4.45.0.dev0`, and the 32 GiB tier; removed the `"Median CPU prediction time was under one millisecond per configuration."` Abstract sentence and the post-hoc `>= 25 MiB` stage-separation cutoff (reporting observed per-stage signed-error ranges and three small-gap `0.5B` cells directly); reordered Abstract/`§1`/`§8` to lead with raw zero-offset (`δ_s = 0`) results (`16/16` at `66.86 MiB`, `13/14` at `49.47 MiB`).
- Added `FakeTensor dry run (our CPU baseline)` to `Table 1` (removing `"NR"` cells) and `Meta / FakeTensor dry run` to `Table 7` (`diag:ablation`); condensed `§3.1` into one paragraph flowing into `§3.2`–`§4`; added a pinned `66bc4def` `Stage tensor-lifetime accounting` tabular inside `§4.2` (keeping `Table 1`–`Table 11` numbering intact); updated `build_deposit.py` to include `scripts/eval_faketensor_baseline.py` and `results/faketensor_baseline.json` (via `sources`).
- Rebuilt `cover_letter.docx` and `highlights.docx` (`79, 81, 81, 73, 77` chars); ran `build_assets.py --rebuild-drawio` (`Figure_1.pdf 188.38 x 121.33 mm, 7.459 pt, vector Arial`), `build_submission_package.py` (`0` LaTeX/BibTeX warnings, `0` undefined refs, `0` overfull hboxes > 2 pt), `build_deposit.py`, `flight_check.py` (`11/11 PASS`), `scripts/verify_artifact.py` (`Flight 11/11 PASS | 0 pending | Artifact PASS`), and fresh standalone offline verification without Git or Draw.io on PATH (`PASS`); visually verified Pages 1, 2, 4, 8, 9, 11, 16, and 18 of the 25-page `paper/submission_package/manuscript_preview.pdf`. Protected tags, `calibration.json`, `evidence/`, `CITATION.cff`, Ref. `[35]`, and `10.5281/zenodo.25161133` remain untouched.

**Open hypotheses and blockers [HYPOTHESIS]** — Diwei Su's full biography/photo, Mohammad Hamim's `B.Sc.` year confirmation, Declarations Tool PDF, and Zenodo `v2.1` minting remain pending before Editorial Manager upload; Path B GPU execution planning awaits notebook review.

**Next gate/action** — Review the existing GPU execution notebooks/runners with the user before any GPU planning; await co-author sign-off on `paper/submission_package/manuscript_preview.pdf`.

## 175. Read-only Path C CPU preparation, PDF annotation extraction & feasibility check

**Date** — 2026-12-16

**Trigger/objective** — Read-only CPU preparation for Path C planning: extract Diwei Su's verbatim annotations from `manuscript_preview_v2.pdf`, inventory existing notebooks/runners/inference hooks, and run CPU-only feasibility checks for Workstreams C0 (`FakeTensor`/`meta`), C1 (`transformers >= 4.50`), C2 (20–24 stratified StreamingBench clips), and C4 (`InternVL2.5-1B/8B`). Zero GPU runs, zero edits to `paper/`, `calibration.json`, `evidence/`, or protected tags; no Git commit/push.

**Files** — `docs/research_log.md` and `docs/PROJECT_STATUS.md` only (`paper/`, scripts, `calibration.json`, `evidence/`, and protected tags untouched).

**Verified commands and results [VERIFIED]** —
- **PDF annotations (`C:\Users\Hamim\Downloads\manuscript_preview_v2.pdf`, 23 pages):** Extracted `3` Highlight annotations on Page 1 by `苏迪威` (`2026-12-16`): (1) `Abstract` — overloaded with numbers, advises 4-move flow (context sentence -> prior methods/limits -> 2-3 sentences core idea -> concise contributions); (2) `Peak allocated memory depends on the point in the replay where the largest set of live tensors coexists.` — abrupt closing sentence, suggests merging Paragraphs 1 and 2 of §1; (3) `Consider changing only the number of visual logit rows written by the language model.` — connection between KV cache and this work unclear, suggests rephrasing more concisely.
- **Workstream C0 (`torch 2.12.0+cpu`, `transformers 5.10.2`):** Full `LlavaOnevisionForConditionalGeneration` instantiates cleanly on `torch.device("meta")` from config dicts alone (`0.5B`: `908,913,904` params; `7B`: `8,046,045,936` params, ~`29 MiB` above locked weights if the 27th SigLIP layer/head is not stripped). Running top-level `forward(input_ids=..., pixel_values_videos=...)` inside `FakeTensorMode` raises `DynamicOutputShapeException: aten.nonzero.default` on placeholder token masking, whereas invoking submodules (`model.vision_tower` -> `model.multi_modal_projector` -> `model.apply_pooling` -> `model.language_model(inputs_embeds=...)` -> `lm_head`, matching `scripts/eval_faketensor_baseline.py`) executes cleanly offline (`pooled=(1, 1568, 896)`, `logits=(1, 1, 152000)`).
- **Workstream C2 (`data/streamingbench/streamingbench_realtime.json` & `HERMES_AutoDL_five_stage_evidence.zip`):** All `498` clips have `5` or `6` questions with `max(end_time)` spanning `75.0`–`1,087.0 s` (`median = 499.0 s`, `p25/p75 = 395.0/594.0 s`); counts by duration bucket: **`< 60 s`: `0`**, `60–300 s`: `54` (`60–180 s`: `12`, `180–300 s`: `41`, `[300 s, 600 s)`: `329`, `>= 600 s`: `116`; note `end_time == 300.0` falls in `>= 300 s`). Archived MP4 sizes span `11.92`–`802.67 MiB` (`median = 244.52`, `mean = 251.61 MiB`), so 24 MP4s require `~6 GiB` (plus single-clip staged `frames.npy` `~225 MiB` at max `544` frames, deleted per clip via `HTTPRangeFile` shard extraction as in `run_streaming_gate1.py` / `run_path_b_study.py`).
- **Workstream C1 & C4 (`transformers >= 4.50`, `InternVL2.5-1B/8B`):** Confirmed `hermes-streaming-memory-4090.ipynb` installs pinned `4.45.0.dev0` into `/root/autodl-tmp/gate0_venv` (`Python 3.12.3`, `torch==2.10.0+cu128`, `uv`), so C1 + C4 must use a separate venv (`/root/autodl-tmp/venv_modern`). In `transformers 5.10.2`, `Qwen2RotaryEmbedding.forward(self, x, position_ids)` removes the `seq_len` parameter and `cos_cached`/`sin_cached` buffers, and `DynamicCache` exposes `crop`/`update`/`get_seq_length`/`layers` — incompatible with `llavaov_hermes.py`’s `_patch_rotary_embeddings`, `_share_qwen2_rope_tables`, `compute_cos_sin_for_positions(seq_len=...)`, and legacy tuple iteration `(k, v) in self.kv_cache`. Native `transformers.models.internvl` (`InternVLForConditionalGeneration`: `model.vision_tower`, `model.multi_modal_projector`, `model.language_model`, `InternVLModel.get_image_features` + `pixel_shuffle`, `downsample_ratio=0.5`, `lm_head`) is present in modern `transformers` alongside custom-code `OpenGVLab/InternVL2_5-1B/8B`.

**Open hypotheses and blockers [HYPOTHESIS]** — C2 cannot stratify on `< 60 s` clips because `0/498` StreamingBench real-time clips end below `75 s` (duration strata must instead split across `[60, 180)`, `[180, 300)`, `[300, 600)`, `>= 600 s`); C4 checkpoint choice (`OpenGVLab/InternVL2_5-*-hf` native transformers vs. original `InternVLChatModel` `trust_remote_code=True` where `8B` uses `InternLM2`) and exact C1/C4 preregistration remain to be locked before building the AutoDL notebook.

**Next gate/action** — Lock Path C preregistration (C1 adapter, C2 duration buckets, C4 InternVL2.5-1B/8B HF variant & hooks), update Abstract/§1 prose after C1–C4 scope is confirmed, and build the modular AutoDL notebook.

## 176. Path C preregistration on branch `exp/path-c-v3` (C0–C4 CPU design & InternVL config audit)

**Date** — 2026-12-17

**Trigger/objective** — Commit prep entry #175 cleanly on `main`, isolate Path C CPU preregistration onto branch `exp/path-c-v3`, freeze Workstream C1/C2/C3 JSON matrices + dynamic-RoPE `streaming_memory_model.py` extension, audit `InternVL` Hugging Face `config.json` metadata offline/zero-weights for C4 decision, and write `docs/reports/2026-12-17 Path C CPU preregistration.md` before writing C4 worker/AutoDL code (zero GPU runs, zero edits to `paper/`, `calibration.json`, `evidence/`, or protected tags; no push).

**Files** — `scripts/streaming_memory_model.py` (added `rope_mode="dynamic"` alongside unchanged default `rope_mode="pinned"`), `scripts/path_c1_matrix.json`, `scripts/path_c2_matrix.json`, `scripts/path_c3_oom_matrix.json`, `docs/reports/2026-12-17 Path C CPU preregistration.md`, `docs/research_log.md`, and `docs/PROJECT_STATUS.md`.

**Verified commands and results [VERIFIED]** —
- Committed prep check on `main` (`6cfe4db`), created branch `exp/path-c-v3`; confirmed `scripts/eval_faketensor_baseline.py` and `results/faketensor_baseline.json` are tracked and `python -B scripts/eval_faketensor_baseline.py --check` passed (`sweep=1911.14/8610.66 MiB | extra=440.09/1441.33 MiB`); confirmed `v1.0-experiments-frozen` (`1db4bc1`), `v1.0-path-a-paper-ready` (`4d879de`), and `v2.0-paper-submission` (`cb78c91`) untouched.
- **C3 (`scripts/path_c3_oom_matrix.json`, SHA-256 `ba44c1a1097e650b69723a723352e77e99a4cddaa3bd3e6f3f42d6617d9d399d`):** 7 clip-245 (`7B`, `F=16`) configs bracketing `16 GiB` (`16,384 MiB`: `784/all`, `4K/all`, `784/native`) and `24 GiB` (`24,576 MiB`: `16K/all`, `32K/all`, `50K/all`, `50K/native`) × 2 allocator modes (`default`, `expandable_segments:True`) = `14` lean workers with dynamic `set_per_process_memory_fraction()` and `cuda.mem_get_info()` init overhead logging.
- **C2 (`scripts/path_c2_matrix.json`, SHA-256 `5ef238baccf197e2baf5703d8a48893c4721357bdccb405d6ca1e3d5888df335`):** `seed=20261217` sampled `24` clips (`6` per `[60, 180)`, `[180, 300)`, `[300, 600)`, `[600, 10000)` s stratum, excluding `245` and `453`) = `4,019,102,911` bytes (`3.74 GiB`) total MP4s; `64` cells (`24` clips × `4K/16K` at `0.5B`, `8` clips × `4K/16K` at `7B`, `F=16`, Full stack) × `2` modes (`lean`, `attribution`) = `128` workers. Exact Qwen2 tokenization (`tokenizer.json` SHA-256 `3c0ce321...`) predicts `24/24` `vision_tower` at `0.5B/4K`, `15 qa_decode / 9 chunk_prefill` raw (`13 / 11` calibrated) at `0.5B/16K`, `8/8 chunk_prefill` at `7B/4K`, and `8/8 qa_decode` at `7B/16K`.
- **C1 (`scripts/path_c1_matrix.json`, SHA-256 `9f9d8da4bb6942867dcf39724dda59a78a4a18bca6e1ebfb909fdd65ef2c4cf3`):** `10` clip-245 cells (`0.5B`/`7B`, `F∈{8,16}`, `KV∈{784,4K,16K,50K}`, Native & Full stack) × `2` modes = `20` workers in `venv_modern` (`transformers==4.57.1`), with `rope_mode="pinned"` verified bit-identical across all `16/16` SWEEP cells.
- **C4 (`hf_configs.json` HTTP config audit, zero weights):** Verified `OpenGVLab/InternVL2_5-1B-hf` & `InternVL2_5-8B-hf` return `HTTP 401` (not publicly available); `OpenGVLab/InternVL2_5-1B` (`1.75 GiB`, `Qwen2` LLM) & `InternVL2_5-8B` (`15.04 GiB`, `InternLM2` LLM `32L, d=4096, V=92,553`) require `trust_remote_code=True` (`InternVLChatModel`); `OpenGVLab/InternVL3-1B-hf` (`1.75 GiB`, `Qwen2` `0.5B`) & `OpenGVLab/InternVL3-8B-hf` (`14.80 GiB`, `Qwen2` `7B`) load natively with `InternVLForConditionalGeneration` in `transformers>=4.52` without `trust_remote_code`.

**Open hypotheses and blockers [HYPOTHESIS]** — Awaiting user decision on C4 checkpoint pair (`Option A: InternVL3-1B-hf / 8B-hf` native vs. `Option B: InternVL2_5-1B / 8B` `trust_remote_code` with `InternLM2-7B`) and approval of `162` C1–C3 workers (`~67–102 min` est. GPU time) before building C4 code and the AutoDL notebook.

**Next gate/action** — User sign-off on C4 checkpoint choice and C1–C3 worker budget; then build modular Path C workers and AutoDL notebook on `exp/path-c-v3`.


## 177. Path C C4 Option A gate, modular workers (`C1`–`C4`), AutoDL notebook, and CPU dry-run verification

**Date** — 2026-12-17

**Trigger/objective** — Execute the Path C C4 CPU compatibility gate on `exp/path-c-v3`, freeze `scripts/path_c4_matrix.json`, implement and CPU-test all Path C workers (`C1`–`C4`), resumable orchestrator, validator, and AutoDL notebook, and push only `exp/path-c-v3` (zero GPU runs; `main`, `paper/`, `calibration.json`, `evidence/`, and protected tags untouched).

**Files** — Restored `scripts/streaming_memory_model.py` byte-identical to `main`; created `scripts/path_c_memory_models.py`, `scripts/path_c4_matrix.json`, `scripts/path_c_common.py`, `scripts/fetch_path_c_assets.py`, `scripts/path_c_modern_runtime.py`, `scripts/path_c_c1_worker.py`, `scripts/path_c_c2_worker.py`, `scripts/path_c_c3_worker.py`, `scripts/path_c_c4_worker.py`, `scripts/run_path_c_study.py`, `scripts/validate_path_c_evidence.py`, `scripts/make_path_c_notebook.py`, `scripts/test_path_c_study.py`, and `notebooks/autodl/hermes-path-c-v3.ipynb`; updated `docs/reports/2026-12-17 Path C CPU preregistration.md` (§6–§7), `docs/PROJECT_STATUS.md`, and this log.

**Verified commands and results [VERIFIED]** —
- **C4 CPU Compatibility Gate:** Downloaded zero-weight remote code/configs to conversation scratch. Option B (`OpenGVLab/InternVL2_5-1B` + `8B`) failed the `transformers>=4.50` gate (`PreTrainedModel.generate` removed -> `False`, and `INTERNLM2_ATTENTION_CLASSES` defines only `eager` and `flash_attention_2` with no PyTorch `sdpa`). Locked **Option A (`OpenGVLab/InternVL3-1B-hf` + `OpenGVLab/InternVL3-8B-hf`)**: native `InternVLForConditionalGeneration` (`vision_tower` + `multi_modal_projector` + `language_model` [`Qwen2Model`] under `.model`, top-level `lm_head` with `logits_to_keep`), native SDPA, native `DynamicCache`, `InternViT-300M` (`24L`, `448x448` -> `256` tokens/frame), `1B` deduped BF16 bytes `1,604,586,240` (`1,530.25 MiB`), `8B` `14,801,548,288` (`14,115.86 MiB`), shared 14-token system prefix.
- **Frozen C4 Matrix (`scripts/path_c4_matrix.json`, SHA-256 `418e3bf63df0b71ca04847a28ab3ebee755591faee312e180b5730cbb692d8b5`):** `16` cells (`2` anchor on `453`, `12` sweep on `245`, `2` schedule-flip on `408`/`227`) × `{lean, attribution}` = `32` workers; Path C total = `194` workers across `28` unique MP4s (`4.85 GiB`).
- **Source Fingerprint & CPU Test Verification:** Restoring `scripts/streaming_memory_model.py` kept pinned hashes intact (`python -B scripts/lock_paper_numbers.py --check` PASS), and `python -B -m unittest scripts/test_path_c_study.py scripts/test_path_b_study.py scripts/test_screen_streaming_config.py` passed all Path C (`5/5` incl. exact `Qwen2RotaryEmbedding` delta rerotation math and full end-to-end 4-stage `--dry-run --pack` producing all 4 verified ZIPs), Screen (`4/4`), and Path B (`9/10`, only `v1.0-experiments-frozen` diff on post-freeze `path_b_32g_run.{json,zip}`) suites.
- `python -B scripts/make_path_c_notebook.py` wrote 9-cell `notebooks/autodl/hermes-path-c-v3.ipynb`; `python -B scripts/fetch_path_c_assets.py --dry-run` reported `28` unique MP4s (`4.85 GiB`) and 4 HF checkpoints (`llava-onevision-qwen2-{0.5b,7b}-ov-hf`, `InternVL3-{1B,8B}-hf`).

**Open hypotheses and blockers [HYPOTHESIS]** — Estimated RTX 5090 wall-clock execution budget for all 194 workers is ~92–137 minutes (`~10–14 min` C3, `~45–70 min` C2, `~12–18 min` C1, `~25–35 min` C4) plus ~16.55 GiB `InternVL3-hf` weights and ~4.85 GiB MP4 transfer; `venv_modern` API parity (`DynamicCache.key_cache`/`value_cache` vs `.layers` and `transformers==4.57.1` `create_causal_mask`) will be exercised live in Cells 6–7 on AutoDL.

**Next gate/action** — Push `exp/path-c-v3` to `origin` cleanly, launch `notebooks/autodl/hermes-path-c-v3.ipynb` on a single 32 GiB RTX 5090 AutoDL instance, and retrieve the 4 packed Path C evidence ZIPs (`path_c3_oom.zip`, `path_c2_untargeted.zip`, `path_c1_modern_rope.zip`, `path_c4_internvl.zip`).


## 178. Path C pre-execution audit upgrades (`C0` schedule-aware `FakeTensor`, `C4` non-Qwen2 check, `C2`/`C3` re-budget & notebook hardening)

**Date** — 2026-12-17

**Trigger/objective** — Apply pre-execution audit upgrades locally on `exp/path-c-v3` prior to booting AutoDL (CPU-only, no push; `main`, `paper/`, `calibration.json`, `evidence/`, `scripts/streaming_memory_model.py`, `results/faketensor_baseline.json`, and protected tags untouched).

**Files** — `scripts/eval_faketensor_baseline.py` (added `--schedule-aware`), `results/faketensor_schedule_aware.json`, `scripts/path_c2_matrix.json` (`72` cells / `144` workers), `scripts/path_c3_oom_matrix.json` (`34` workers), `scripts/path_c_c3_worker.py` (`target_pool_cap_mib` vs. `effective_usable_cap_mib`, `stage_at_oom`, `--smoke-test`), `scripts/path_c_c4_worker.py` (`deduped_param_bytes` logging), `scripts/path_c_modern_runtime.py` (`--smoke-test`), `scripts/validate_path_c_evidence.py` (margin bins, Wilson 95% CIs, clip-clustered CIs, separate frozen-transfer vs. LOCO, C2 baselines), `scripts/make_path_c_notebook.py`, `notebooks/autodl/hermes-path-c-v3.ipynb` (`10` cells), `scripts/test_path_c_study.py`, `docs/reports/2026-12-17 Path C CPU preregistration.md`, `docs/PROJECT_STATUS.md`, and this log.

**Verified commands and results [VERIFIED]** —
- **C0 Schedule-Aware `FakeTensor` (`python -B scripts/eval_faketensor_baseline.py --schedule-aware`):** `768` canonical `FakeTensorMode` events across `16` Table 6 and `14` Table 10 cells (plus `5` clip-453 anchors). Generic schedule-aware `FakeTensor` scored `10/16` stage acc (`963.18 / 3,113.61 MiB` raw; `676.73 / 2,827.16 MiB` cal) on Table 6 and `7/14` (`108.42 / 445.39 MiB` raw; `178.02 / 204.41 MiB` cal) on Table 10, taking `61,356.6–66,424.6 ms` uncached (`8,542.2–10,137.8 ms` memoized) vs. `0.258 ms` median (`0.232–0.563 ms`) for our analytical model (`16/16` & `13/14` raw; `16/16` & `14/14` cal). Kept frozen `results/faketensor_baseline.json` intact (`eval_faketensor_baseline.py --check` PASS; `lock_paper_numbers.py --check` PASS).
- **C4 Non-Qwen2 Config Check:** `OpenGVLab/InternVL3-9B-hf` returned `HTTP 401`; `llava-hf/llama3-llava-next-8b-hf` (`F16` `8.36B`, `LlamaForCausalLM`, `vocab=128,320`, `kv_heads=8`, `intermediate=14,336`, `CLIP 336px` `576 tok/tile`, `5` pinpoints) has `max_position_embeddings = 8,192` (`< 9,216` for `F=16` and `< 16K/50K`); confirmed `InternVL3-1B-hf`/`8B-hf` use `qwen2` + `InternVLVisionAttention` `sdpa` and `256` tok/frame, while noting `lm_head.weight` is present in checkpoint safetensors alongside unset `config.json` `tie_word_embeddings` (`tie_top=True, tie_text=False`). Kept C4 locked on `InternVL3-1B-hf` + `InternVL3-8B-hf` (`32` workers).
- **C2 & C3 Matrices:** Rebuilt `scripts/path_c2_matrix.json` (`72` cells / `144` workers, SHA-256 `5cd25a8d77e0e759d76f31f36acc8360193e61ba0a4c2b6285fe46fab83ccdb2`, `24/24` strictly unseen clips, `overlap_parity=[]`, `overlap_path_b=[]`) and `scripts/path_c3_oom_matrix.json` (`34` lean workers, SHA-256 `0b2672787ff3d605d9972fd93592cf58585f1c4897a1d9527e6a352f3e01fcc5`, `2` repeats on `±350 MiB` boundary cells, `POLICY: PROJECTED SAFE permanently removed`).
- **Notebook & CPU Tests:** Regenerated 10-cell 32 GiB RTX 4080 SUPER `notebooks/autodl/hermes-path-c-v3.ipynb` (`Cell 4: C3 smoke -> C1 -> C2 -> C3 -> C4 -> Cell 9 validate`, `>= 65 GiB` disk guard, 15s `4.57.1` meta smoke check in Cell 2); verified `lock_paper_numbers.py --check`, `eval_faketensor_baseline.py --check`, `fetch_path_c_assets.py --dry-run`, and `test_path_c_study.py` + `test_screen_streaming_config.py`.

**Open hypotheses and blockers [HYPOTHESIS]** — Awaiting user decision on whether to optionally add a small context-capped `llama3-llava-next-8b-hf` arm (`F<=8`, `KV<=4K`) or proceed directly with locked C4 (`InternVL3-1B-hf` + `8B-hf`, two vision stacks + two runtimes); total `230`-worker RTX 4080 SUPER runtime estimated ~`115–165 min`.

**Next gate/action** — User reviews C0 schedule-aware `FakeTensor` results and C4 non-Qwen2 decoder findings before pushing `exp/path-c-v3` and launching AutoDL.


## 179. Path C C4 pre-push `InternVL3-hf` weight-tying verification (`transformers==4.57.1`)

**Date** — 2026-12-17

**Trigger/objective** — Verify pre-push whether `OpenGVLab/InternVL3-1B-hf` and `OpenGVLab/InternVL3-8B-hf` load `language_model.lm_head.weight` tied or untied under target `transformers==4.57.1` (`CPU-only`, zero GPU runs, push only `exp/path-c-v3` leaving `main` and protected tags untouched).

**Files** — `scripts/path_c_memory_models.py`, `scripts/path_c4_matrix.json`, `docs/reports/2026-12-17 Path C CPU preregistration.md`, `docs/PROJECT_STATUS.md`, and this log.

**Verified commands and results [VERIFIED]** —
- **Safetensors & `transformers==4.57.1` Source Verification:** Inspected `OpenGVLab/InternVL3-1B-hf/model.safetensors` (`1,876,386,048` B; `lm_head.weight` and `embed_tokens.weight` each `271,799,808` B with distinct initial BF16 bytes `57bc2c3d...` vs `66bc323d...`) and `OpenGVLab/InternVL3-8B-hf` 4-shard index/headers (`15,888,747,520` B; `lm_head.weight` and `embed_tokens.weight` each `1,087,199,232` B). Confirmed from upstream `transformers` `v4.57.1` (`modeling_utils.py` lines 2994, 4974, 5065; `configuration_utils.py` lines 1211–1239; `configuration_qwen2.py` line 164) that `PreTrainedModel.tie_embeddings_and_encoder_decoder()` checks `getattr(self.config.get_text_config(decoder=True), "tie_word_embeddings", True)` — which resolves to `Qwen2Config.tie_word_embeddings=False` (`config.json` leaves it unset), so `from_pretrained` leaves both embeddings allocated on `cuda:0` (`1,876,386,048` B / `1,789.46 MiB` for `1B`; `15,888,747,520` B / `15,152.69 MiB` for `8B`) rather than the tied `meta`-device byte sums (`1,604,586,240` / `14,801,548,288` B).
- **Updated `INTERNVL_MODELS` & Regenerated `scripts/path_c4_matrix.json` (`21,846` B, SHA-256 `264f8a465e931018cf7478c6b1f88235142d91f4192d4ca546d2fc55d1643400`):** Eliminated the `-259.21 MiB` (`1B`) / `-1,036.84 MiB` (`8B`) weight bias; all `16` predicted winning stages and stage margins remain identical (`8B/16/50K/All` max `raw_peak_mib = 24,111.63 MiB`, within `32 GiB`).
- **Verification:** `python -B -m unittest scripts/test_path_c_study.py -v` and `python -B scripts/lock_paper_numbers.py --check` passed; `main` (`6cfe4db`) and all three frozen tags remain untouched; pushed `exp/path-c-v3`.

**Open hypotheses and blockers [HYPOTHESIS]** — None on CPU; ready to launch `notebooks/autodl/hermes-path-c-v3.ipynb` on AutoDL 32 GiB RTX 4080 SUPER.

**Next gate/action** — Execute `hermes-path-c-v3.ipynb` on AutoDL and validate the 4 packed Path C evidence archives.


## 180. Path C CPU-only pre-launch hardening, `F1/F2` crossover audit, `C5` stock-24G spec, and `IEEE TCSVT` venue brief

**Date** — 2026-12-17

**Trigger/objective** — Execute the CPU-only pre-launch hardening and project-state update pass locally on `exp/path-c-v3` (zero GPU runs, no push; `main`, `paper/`, `calibration.json`, `evidence/`, `scripts/streaming_memory_model.py`, `results/faketensor_baseline.json`, and protected tags untouched).

**Files** — Created [2026-12-17 TCSVT venue and coauthor brief.md](<reports/2026-12-17 TCSVT venue and coauthor brief.md>) and [path_c5_stock24g_matrix.json](../scripts/path_c5_stock24g_matrix.json); updated [eval_faketensor_baseline.py](../scripts/eval_faketensor_baseline.py), [faketensor_schedule_aware.json](../results/faketensor_schedule_aware.json), [path_c_memory_models.py](../scripts/path_c_memory_models.py), [path_c1_matrix.json](../scripts/path_c1_matrix.json), [path_c2_matrix.json](../scripts/path_c2_matrix.json), [path_c3_oom_matrix.json](../scripts/path_c3_oom_matrix.json), [path_c4_matrix.json](../scripts/path_c4_matrix.json), [path_c_common.py](../scripts/path_c_common.py), [path_c_c1_worker.py](../scripts/path_c_c1_worker.py), [path_c_c2_worker.py](../scripts/path_c_c2_worker.py), [path_c_c3_worker.py](../scripts/path_c_c3_worker.py), [path_c_c4_worker.py](../scripts/path_c_c4_worker.py), [run_path_c_study.py](../scripts/run_path_c_study.py), [validate_path_c_evidence.py](../scripts/validate_path_c_evidence.py), [make_path_c_notebook.py](../scripts/make_path_c_notebook.py), [hermes-path-c-v3.ipynb](../notebooks/autodl/hermes-path-c-v3.ipynb), [test_path_c_study.py](../scripts/test_path_c_study.py), [2026-12-17 Path C CPU preregistration.md](<reports/2026-12-17 Path C CPU preregistration.md>), [PROJECT_STATUS.md](PROJECT_STATUS.md), and this log.

**Verified commands and results [VERIFIED]** —
- **TCSVT Brief & Live `paper/` Read-Only Audit:** Saved [2026-12-17 TCSVT venue and coauthor brief.md](<reports/2026-12-17 TCSVT venue and coauthor brief.md>) documenting the co-author IF > 10 pivot (`IEEE TCSVT` leading, `IEEE TMM` excluded), `$0` subscription + online-only color route, 9–11p target vs. 14p cap (`9/10/12` cutoff discrepancy to confirm by email), verbatim `苏迪威` Page-1 annotations on `manuscript_preview_v2.pdf`, local `IEEEtran.bst` + template ZIP readiness (`IEEE-Transactions-LaTeX2e-templates-and-instructions.zip`), and read-only check of live `paper/main.tex` (`694` lines, `25`-page preview, `0` `PROJECTED SAFE`, `0` `>= 25 MiB`, tensor-lifetime accounting table present).
- **`F1/F2` Crossover Branch Audit:** Verified clip-245 sustained crossovers `B*` remain exact (`4,529` / `16,335` for `0.5B`; `3,774` / `8,904` for `7B`). At `7B, F=16` (`B*=8,904`), active chunk-prefill branch is MLP `beta` (since `k <= 12,053 < 24,864`), giving slope gap `kappa + 4d - 2q = 65,408 B/slot` (`|QD - CP| <= 26.56 MiB` span `[8,478, 9,329]`, outside `8,000`/`9,500`) rather than asymptotic `alpha` (`51,072 B/slot`); at `0.5B, F=16`, active branch `growth_1` gives `6,016 B/slot` (`<= 8.27 MiB` span `[14,890, 18,173]`, `52` intervals).
- **`C0` Self-Calibrated `FakeTensor` & 5 Baselines (`eval_faketensor_baseline.py --schedule-aware`):** `results/faketensor_schedule_aware.json` (`17,989` B, SHA-256 `6c2988e2...`) fits its own 7 clip-453 anchor offsets and locks all 5 baselines: majority class (`8/16` T6, `7/14` T10), heuristic (`15/16`, `7/14`), clip-245 lookup (`16/16` same clip, `13/14` `8.90/61.08 MiB` T10), best scalar adjusted (`314.52/5,751.70`, `287.12/916.20 MiB`), and self-calibrated schedule-aware `FakeTensor` (`11/16` `662.07/2,840.85 MiB` T6, `7/14` `137.73/200.07 MiB` T10; standalone memoized `15,393.5` / `15,934.0 ms` = `53,402×` / `45,759×` slower than `0.288` / `0.348 ms` analytical; `70.5–78.9 s` uncached).
- **`C1`/`C4` Formulas & Lemma 1 Check:** Added explicit `Qwen2RotaryEmbedding.forward` `18*q*d_h` workspace & shared `2*d_h` `inv_freq` (`path_c1_matrix.json` `10,590` B, SHA-256 `5f067ca2...`). Verified `InternVL3-hf` `vision_feature_layer=-1` omits `hidden_states` tuples and `InternVL3-1B-hf` `F=16` fails Lemma 1 (`4q - 4d = 12,800 > kappa = 12,288`, `9` cells) while `1B F=8` and `8B F=8/16` pass (`path_c4_matrix.json` `28,611` B, SHA-256 `f1718cfe...`).
- **`C2`/`C3`/`C5` & Notebook (`path_c2_matrix.json` `122,397` B SHA-256 `f2674102...`; `path_c3_oom_matrix.json` `35,192` B SHA-256 `78cf8afa...`; `path_c5_stock24g_matrix.json` `10,240` B SHA-256 `cf77c3d1...`):** Tagged C2 strata (`end_time`) and KV-fill cutoffs (`66` saturated / `6` unsaturated across `72` untargeted cells), added `2` same-clip controlled schedule-only pairs (`4` cells / `8` workers on clips `245`/`408`: `cp = -39.27` raw / `-45.91 MiB` cal vs. `qd = +51.76` raw / `+45.12 MiB` cal; C2 total `76` cells / `152` workers), locked within-`(model, arm)` LOCO, added measured clip-245 headroom + falsifiable C3 rule, added `nvidia-smi -q` provenance + `cos_cached` guard forensics, added optional `--stage c5` (`10` cells / `14` workers), and regenerated 11-cell `hermes-path-c-v3.ipynb` (`Cell 4b` 7B timing pilot; `238` Path C workers + optional `14` C5).
- **CPU Verification Suite:** `lock_paper_numbers.py --check` PASS, `eval_faketensor_baseline.py --check` PASS, `fetch_path_c_assets.py --dry-run` PASS (`28` MP4s / `4.85 GiB`), `test_screen_streaming_config.py` `4/4` OK, `test_path_c_study.py` `7/7` OK (`77.923s`, covering `--dry-run --pack` for `c1–c4` and optional `c5`).

**Open hypotheses and blockers [HYPOTHESIS]** — Ready for local commit inspection and subsequent push/AutoDL execution on 32 GiB RTX 4080 SUPER (`~120–170 min` est. for `238` workers) plus optional 24 GiB RTX 4090 `--stage c5` (`14` workers, `~15 min`).

**Next gate/action** — User reviews verification outputs, commits/notes, and authorizes pushing `exp/path-c-v3` and booting AutoDL.


## 181. Finalized `IEEE TCSVT` venue lock (`$0` subscription route) and push of `exp/path-c-v3`

**Date** — 2026-12-18

**Trigger/objective** — Lock **IEEE TCSVT (`Traditional Subscription / $0 Free Publication Route`)** as the finalized post-Path-C target journal across project documentation (`IEEE TMM` excluded, editorial-office `9/10/12`-page cutoff email check retained), verify untouched protected files + `lock_paper_numbers.py --check`, commit locally on `exp/path-c-v3`, and push **only** `exp/path-c-v3`.

**Files** — [2026-12-17 TCSVT venue and coauthor brief.md](<reports/2026-12-17 TCSVT venue and coauthor brief.md>), [PROJECT_STATUS.md](PROJECT_STATUS.md), and this log.

**Verified commands and results [VERIFIED]** —
- Confirmed `git diff --name-only main -- paper/ evidence/ scripts/streaming_memory_model.py` returned empty (`main` at `6cfe4dbd8fde66f2d0f4cc69391ca97eac6fdfc3` and protected tags untouched).
- `python -B scripts/lock_paper_numbers.py --check` passed (`Numbers lock and blueprint abstract verified`).
- Committed cleanly on `exp/path-c-v3` and pushed `exp/path-c-v3` to `origin` (`main` untouched).

**Open hypotheses and blockers [HYPOTHESIS]** — Ready for AutoDL execution of `notebooks/autodl/hermes-path-c-v3.ipynb` (`238` Path C workers on 32 GiB RTX 4080 SUPER; optional `--stage c5` adds `14` workers on retail 24 GiB RTX 4090) and written TCSVT editorial clarification on free-page cutoff / supplementary PDF upload prior to post-Path-C `IEEEtran` layout freeze.

**Next gate/action** — Boot 32 GiB RTX 4080 SUPER AutoDL instance, run `hermes-path-c-v3.ipynb`, and validate `path_c3_oom.zip`, `path_c2_untargeted.zip`, `path_c1_modern_rope.zip`, and `path_c4_internvl.zip`.


## 182. Path C GPU completion, archive provenance sync (`c22d658`), portability fixes, and `IEEE TCSVT` roadmap

**Date** — 2026-12-18

**Trigger/objective** — Verify and archive all 4 completed AutoDL Path C evidence ZIPs (`238/238` workers, `dry=false`) on `exp/path-c-v3` (Commit 1 preserving exact `c3/manifest.json` `15/15` script hashes), apply fresh-clone portability fixes in Commit 2 (`path_c_common.py` `sys.path` insertion, `torchvision==0.25.0+cu128` + `numpy==1.26.4` in `hermes-path-c-v3.ipynb`), and inventory existing `paper/` assets ahead of the `<= 11`-page `IEEE TCSVT` manuscript phase (`main` and protected tags untouched).

**Files** — Commit 1 (`c22d6582fae6fd1395689206f24675f06e6a30d3`): [path_c_c3_worker.py](../scripts/path_c_c3_worker.py) and `evidence/archives/path-c-v3-2026-12-18/` (`path_c1_modern_rope.zip`, `path_c2_untargeted.zip`, `path_c3_oom.zip`, `path_c4_internvl.zip`, `hermes-path-c-v3-run.ipynb`, `ARCHIVE_SHA256SUMS.txt`). Commit 2: [path_c_common.py](../scripts/path_c_common.py), [make_path_c_notebook.py](../scripts/make_path_c_notebook.py), [hermes-path-c-v3.ipynb](../notebooks/autodl/hermes-path-c-v3.ipynb), [PROJECT_STATUS.md](PROJECT_STATUS.md), and this log.

**Verified commands and results [VERIFIED]** —
- **Archive & Script Provenance (`c22d658`):** `c3/manifest.json` matched `15/15` LF script SHA-256 hashes (incl. `path_c_c3_worker.py` `2c8a30d8...`). All 4 archives verified `966/966` (`82+616+138+130`, `bad=0`) on 32 GiB RTX 4080 SUPER (`fb_memory_total = 32,760 MiB`, driver `595.71.05`, CUDA `13.2`/`12.8`, VBIOS `95.03.44.00.02`, PCI `0x270210DE / 0x898610DE`).
- **Stage C2 (`152` workers, `gate0_venv`):** `72` unseen cells (`24` clips): raw `53/72` (`[62.42%, 82.41%]`, MedAE `46.40`, MaxAE `94.87 MiB`), frozen cal **`65/72` (`90.3%`, `[81.26%, 95.21%]`)**, MedAE **`7.27`**, MaxAE `51.77 MiB`; clip-clustered cal `86.67%` (`[77.50%, 95.00%]`, `7.27` `[5.58, 10.57]`); `>= 10 MiB` margin = **`42/42` (`100%`)** (`23/30` in `[0,10)`); saturated `59/66` (`9.24 MiB`), unsaturated `6/6` (`3.72 MiB`); same-clip schedule flips **`4/4` (`100%`)** (`2,431.34/2,433.13 -> 2,470.86/2,473.02 MiB`); LOCO `64/72` (`[79.58%, 94.26%]`, MedAE `3.72`, `7b/all` `16/16` `1.60 MiB`); beat all 5 baselines; `2/152` workers tripped `cos_cached` byte guard on `attempt1` via 1-ULP FP16 drift ($2^{-11}$) and passed on `attempt2`.
- **Stage C3 (`34` workers, `gate0_venv`):** `10 OK / 24 OOM` (`0.00 MiB` repeat variance); hard `EXCEEDS` `12/12` (`100%`) OOM; fragmentation-abstain `4/4` OOM (`default`) vs. `4/4` OK (`expandable_segments:True`, `res/alloc` `1.047–1.079×` -> `1.006–1.011×`); `7B @ 50K KV` fits in `24 GiB` (`24,295.94` alloc / `24,556.0` res) only with `all` + `expandable_segments:True`.
- **Stage C1 (`20` workers) & C4 (`32` workers, `venv_modern`, `4.57.1`):** Naive `4.45 -> 4.57.1` transfer gave `7/10` (`642.88 MiB` cal) in C1 and **`14/16` (`87.5%`, `[63.98%, 96.50%]`, MedAE `114.99 MiB` raw)** in C4 (`8B/16/784-all` `0.19 MiB` error); all large residuals match `-4qV` (FP32 logit upcast removed) and `-2κB` (mutable `DynamicCache` removing 3× KV duplication).
- **CPU Verification:** `python -B -m unittest scripts/test_path_c_study.py -v` passed `7/7` (`99.728s`) on synced `path_c_c3_worker.py` prior to Commit 1 (`c22d658`), and passed `7/7` (`79.728s`) alongside `sys.path root OK: True` after Commit 2 portability edits.

**Open hypotheses and blockers [HYPOTHESIS]** — Pending TCSVT editorial office email confirmation of free-page cutoff (`9/10/12`) & supplementary PDF policy, plus remaining co-author portraits/bio details before final portal upload.

**Next gate/action** — User approves next phase: generate IEEE TCSVT figures/tables directly from archived `evidence/` bundles and construct the unified `<= 11`-page `IEEEtran` manuscript.


## 183. Repo-wide `.md` documentation audit, Category B resolution closures, and TCSVT planning docs

**Date** — 2026-12-18

**Trigger/objective** — Audit all `139` repository Markdown files on branch `exp/path-c-v3` ahead of IEEE TCSVT asset generation, synchronize all Category A living docs with verified `238/238`-worker Path C outcomes (`966/966 bad=0`), append non-destructive `## Resolution Status (2026-12-18 — Path C Completed)` blocks to Category B historical audit/review/strategy logs without altering historical critique text, preserve Category C frozen Neurocomputing baselines untouched, and initialize Category D planning docs inside `paper/paper_tcsvt/`.

**Files** —
- Category A updated (`9`): `README.md`, `CHANGELOG.md`, `docs/PROJECT_STATUS.md`, `docs/PUBLICATION_ROADMAP.md`, `docs/reports/2026-12-17 Path C CPU preregistration.md`, `docs/reports/2026-12-17 TCSVT venue and coauthor brief.md`, `notebooks/README.md`, `evidence/README.md`, `docs/research_log.md` (this entry).
- Category B appended cleanly (`10`): `docs/reports/2026-12-12 neurocomputing mock peer review.md`, `2026-12-12 neurocomputing mock peer review r2.md`, `2026-12-13 neurocomputing mock peer review r3.md`, `2026-12-13 neurocomputing mock peer review r4.md`, `2026-12-11 streaming memory paper assessment.md`, `2026-12-13 Path B 32g execution audit.md`, `2026-12-14 analytical prediction and calibration audit.md`, `2026-12-14 submission package v2.md`, `HERMES journal publication strategy.md`, `claims_ledger.md`.
- Category C left frozen (`120`): `.agents/**`, `AGENTS.md`, `THIRD_PARTY_NOTICES.md`, `paper/*.md`, `paper/neurocomputing/*.md`, `paper/submission_package/*.md`, pre-Dec-12 single-run logs/audits/notes, `results/**/*.md`, `evidence/autodl_2026-10-28/**`.
- Category D created (`2`): [OUTLINE_TCSVT.md](../paper/paper_tcsvt/OUTLINE_TCSVT.md), [CLAIMS_EVIDENCE_MATRIX.md](../paper/paper_tcsvt/CLAIMS_EVIDENCE_MATRIX.md).

**Verified commands and results [VERIFIED]** —
- Audited `139` tracked `.md` files via `git ls-files "*.md"` (`0` untracked `.md` files).
- Documented exact C3 allocator-pool cap (`16,384` / `24,576 MiB`) vs. CUDA-context-adjusted usable cap (`16,126.88` / `24,318.88 MiB` after `257.12 MiB` driver context), honest cross-runtime `-4qV` / `-2κB` framing for C1/C4, and 32 GiB non-retail cloud-SKU provenance.
- Verified frozen-baseline invariant and `python -B scripts/lock_paper_numbers.py --check`.

**Open hypotheses and blockers [HYPOTHESIS]** — Phase 1 (`paper/paper_tcsvt/` template unpack, unified `path_c_numbers_lock.json`, per-stage `4.57.1` lifecycle-diff inspection on C1/C4, 5 TCSVT figures + 5 main tables + extended supplementary tables, and `references_tcsvt.bib` audit) executes next before any `main.tex` drafting.

**Next gate/action** — Execute Step 2 (Phase 1) on `exp/path-c-v3` and push Commits 3–4 cleanly.

## 184. Phase 1 IEEE TCSVT asset pipeline: template unpack, unified lock, `4.57.1` lifecycle diff, 5 figures, 9 tables, and BibTeX audit

**Date** — 2026-12-18

**Trigger/objective** — Complete Phase 1 on `exp/path-c-v3` ahead of IEEE TCSVT manuscript drafting: unpack the `IEEEtran` template package, inspect all 6 per-stage measured vs. predicted residuals across `C1` (`10` cells) and `C4` (`16` cells), generate the unified read-only lock [path_c_numbers_lock.json](../paper/paper_tcsvt/path_c_numbers_lock.json) (`--check`), generate 5 compact publication-grade vector figures + 5 main booktabs tables + 4 extended supplementary tables, visually inspect all rendered figure PNGs, and audit `references_tcsvt.bib`. *(Frozen `paper/` Neurocomputing files, `evidence/archives/*`, `scripts/streaming_memory_*.py`, `results/faketensor_baseline.json`, `main`, and protected tags untouched.)*

**Files** —
- [build_tcsvt_lock.py](../paper/paper_tcsvt/scripts/build_tcsvt_lock.py), [path_c_numbers_lock.json](../paper/paper_tcsvt/path_c_numbers_lock.json)
- [build_tcsvt_assets.py](../paper/paper_tcsvt/scripts/build_tcsvt_assets.py)
- Figures (`paper/paper_tcsvt/figures/`): `fig1_lifecycle_overview.pdf` (`6.35 × 1.81 in`), `fig2_stage_crossover_mitigations.pdf` (`3.17 × 2.52 in`), `fig3_c2_generalization.pdf` (`7.06 × 2.24 in`), `fig4_c3_oom_allocator.pdf` (`6.92 × 2.51 in`), `fig5_c1_c4_runtime_arch.pdf` (`7.01 × 2.32 in`)
- Main tables (`paper/paper_tcsvt/tables/`): `tab1_study_matrix.tex`, `tab2_calibration_mitigations.tex`, `tab3_c2_generalization.tex`, `tab4_c3_oom_summary.tex`, `tab5_c1_c4_transfer.tex`
- Supplementary tables (`paper/paper_tcsvt/supp_tables/`): `supp_tab_c2_72cells.tex`, `supp_tab_c3_34runs.tex`, `supp_tab_c1_c4_cells.tex`, `supp_tab_cos_cached.tex`
- Template & BibTeX: `paper/paper_tcsvt/template/` (`IEEEtran.cls`, `bare_jrnl_new_sample4.tex`, `New_IEEEtran_how-to.pdf`, `fig1.png`), [references_tcsvt.bib](../paper/paper_tcsvt/references_tcsvt.bib)
- Sync docs: `docs/PROJECT_STATUS.md`, `docs/research_log.md` (this entry)

**Verified commands and results [VERIFIED]** —
- **Per-stage `4.57.1` lifecycle-diff audit (zero fitted parameters):** Removing `-4qV` (FP32 logit cast in native `chunk_prefill`) and `-κB` / `-2κB` (legacy tuple KV duplication replaced by mutable `DynamicCache` across `chunk_prefill`, `compression`, `qa_prefill`, and `qa_decode`) restores **`10/10`** stage accuracy on C1 (`MedAE = 77.42 MiB`, `MaxAE = 548.32 MiB`, vs. `7/10`, `603.11 / 4,353.22 MiB` naive) and **`16/16`** stage accuracy on C4 (`MedAE = 114.98 MiB`, `MaxAE = 696.57 MiB`, vs. `14/16`, `114.99 / 4,025.63 MiB` preregistered zero-cal). Remaining high-KV `chunk_prefill` residuals at `16K/50K` (`+165.5` / `+548.3 MiB` on C1 7B, `+375.4 MiB` on C1 0.5B 50K, `+178.7` / `+422.3 MiB` on C4 1B, `+131.1` / `+696.6 MiB` on C4 8B) and `qa_decode` residuals (`-141.8` to `-598.0 MiB` at `50K`, consistent with unmodeled `4.57.1` mask/per-layer concat scaling and eager `4κd` absence) are explicitly preserved and quantified in `path_c_numbers_lock.json -> post_hoc_457_lifecycle_diff`.
- **Verification checks:** `python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check` PASS (`489,276` B); `python -B scripts/lock_paper_numbers.py --check` PASS; MiKTeX `IEEEtran.cls` and `IEEEtran.bst` verified present; all 5 rendered figure PNGs visually inspected via `read_file` with zero overlapping labels, corrected Fig. 4 legend handle mapping, and clean `<= 7.16 in` / `<= 3.50 in` dimensions.
- **BibTeX audit (`references_tcsvt.bib`):** Copied 35 verified entries from `paper/references.bib`; flagged missing entries for Phase 2 DOI verification: InternVL3 (`Zhu et al., 2025`), Qwen2.5, PyTorch CUDA allocator / `expandable_segments` & `FakeTensor`, Hugging Face `Transformers` / `DynamicCache`, and 2–3 verified 2025–2026 IEEE TCSVT video-LLM papers.

**Open hypotheses and blockers [HYPOTHESIS]** — Ready for Phase 2 (`paper/paper_tcsvt/main.tex` single unified `IEEEtran` <= 11-page manuscript reconstruction + Supplementary PDF compilation) once missing BibTeX DOIs are verified and user approves Phase 2 start.

**Next gate/action** — Commit Phase 1 on `exp/path-c-v3` (Commit 4), push `origin/exp/path-c-v3`, and deliver the 5-point Phase 1 checkpoint report before starting `main.tex`.

## 185. IEEE figure spec fixes, verified BibTeX additions, and `8`-page IEEE TCSVT manuscript + `3`-page supplementary PDF

**Date** — 2026-12-18

**Trigger/objective** — Close all figure bounding-box, font, and factual-annotation defects (`Commit 5`), append 6 verified BibTeX entries to [references_tcsvt.bib](../paper/paper_tcsvt/references_tcsvt.bib), generate deterministic macro lock [study_values_tcsvt.tex](../paper/paper_tcsvt/study_values_tcsvt.tex), and draft + compile the `\documentclass[journal]{IEEEtran}` main manuscript (`<= 11`-page `$0` subscription target) and companion supplementary PDF (`Commit 6`), pushing `exp/path-c-v3`.

**Files** —
- Commit 5 (`0786b3d06759a75af1a5be42fb53bf4d7d1b6533`): [build_tcsvt_assets.py](../paper/paper_tcsvt/scripts/build_tcsvt_assets.py), [fig1_lifecycle_overview.pdf](../paper/paper_tcsvt/figures/fig1_lifecycle_overview.pdf) (`7.160 × 2.100 in`), [fig2_stage_crossover_mitigations.pdf](../paper/paper_tcsvt/figures/fig2_stage_crossover_mitigations.pdf) (`3.500 × 2.650 in`), [fig3_c2_generalization.pdf](../paper/paper_tcsvt/figures/fig3_c2_generalization.pdf) (`7.160 × 2.550 in`), [fig4_c3_oom_allocator.pdf](../paper/paper_tcsvt/figures/fig4_c3_oom_allocator.pdf) (`7.160 × 2.750 in`), [fig5_c1_c4_runtime_arch.pdf](../paper/paper_tcsvt/figures/fig5_c1_c4_runtime_arch.pdf) (`7.160 × 2.550 in`)
- Commit 6 (`exp/path-c-v3`): [build_tcsvt_assets.py](../paper/paper_tcsvt/scripts/build_tcsvt_assets.py), [build_tcsvt_values.py](../paper/paper_tcsvt/scripts/build_tcsvt_values.py), [study_values_tcsvt.tex](../paper/paper_tcsvt/study_values_tcsvt.tex), [references_tcsvt.bib](../paper/paper_tcsvt/references_tcsvt.bib), [main.tex](../paper/paper_tcsvt/main.tex), [main.pdf](../paper/paper_tcsvt/main.pdf), [supplementary.tex](../paper/paper_tcsvt/supplementary.tex), [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf), updated `paper/paper_tcsvt/tables/tab1..5.tex` & `supp_tables/*.tex`, `.gitignore`, `docs/PROJECT_STATUS.md`, and `docs/research_log.md` (this entry).

**Verified commands and results [VERIFIED]** —
- **IEEE Figure Spec & PDF-Direct Visual Check:** Eliminated `bbox_inches="tight"`, enforced TrueType fonts (`pdf.fonttype=42`, `ps.fonttype=42`, `0` Type 3 fonts across all 5 figures), fixed `fig2` crossover annotation from `VT -> QD -> CP` to **`CP -> QD crossover (B* = 8.9K, 4.45)`** (verified against `baseline_32g.handoffs` `[[1, 'chunk_prefill'], [8904, 'qa_decode']]`), resolved all legend/title/inset/axis collisions, and inspected 250-dpi PNGs rendered directly from the saved `.pdf` files.
- **Verified BibTeX Additions (`references_tcsvt.bib`, `41` entries total, `36` cited in `main.tex`):** Added `zhu2025internvl3`, `yang2024qwen25`, `ansel2024pytorch2`, `wolf2020transformers`, `tang2026vidllm` (IEEE TCSVT 2026), and `wang2025multimodal` (IEEE TCSVT 2025).
- **Compilation & Layout Checks:**
  - `pdflatex -> bibtex -> pdflatex -> pdflatex` on `main.tex` -> **`8` pages** (`<= 11` page fee ceiling, `$0` over-length fee), **`0` warnings**, **`0` undefined references/citations**, **`0` overfull hboxes `> 2 pt`**, **`0` Type 3 fonts** (`pdffonts main.pdf`, all 34 font entries embedded & subsetted).
  - `pdflatex -> pdflatex` on `supplementary.tex` -> **`3` pages**, **`0` warnings**, **`0` overfull hboxes `> 2 pt`** (`max 1.57 pt`), **`0` Type 3 fonts** (`pdffonts supplementary.pdf`, all 11 fonts embedded & subsetted).
  - `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, and `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all PASS; `PROTECTED_DIFF_COUNT=0`.

**Open hypotheses and blockers [HYPOTHESIS]** — Remaining pre-portal human items before IEEE TCSVT submission: author portrait photos (`\begin{IEEEbiographynophoto}` used until `.jpg`/`.png` portraits are provided), Diwei Su's BNU school/department & postcode, Hamim's B.Sc. year confirmation (`2026` currently listed in `vitae.txt`), editorial-office reply on free-page cutoff (`9/10/12`) & supplementary PDF policy, and post-Path-C Zenodo DOI sync (`10.5281/zenodo.25161133`).

**Next gate/action** — Co-author review of [main.pdf](../paper/paper_tcsvt/main.pdf) (`8` pages) and [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf) (`3` pages).

## 186. Comprehensive Q1 IEEE TCSVT upgrade (`10`-page manuscript + `3`-page supplement, Commit 7)

**Date** — 2026-12-18

**Trigger/objective** — Execute Commit 7 on `exp/path-c-v3` reconciling `paper/paper_tcsvt/` against the 25-page hardened Neurocomputing baseline (`paper/main.tex` / `paper/numbers_lock.json`) and Path C (`path_c_numbers_lock.json`): fix 4 factual regressions (`4K` vs `784` StreamingBench scope, `tab2` cumulative labels/pairs, `capture_mode`/`0.5B` latency wording, `7B` slope gap `51,072` vs `65,408` + dynamic `tab1` C1/C4 MedAEs), restore all 7 high-value technical/provenance components inside the free `<= 11`-page IEEE TCSVT envelope, upgrade `fig1` (`3`-band) & `fig2` (dual-panel `7B` crossover + `408`/`227` flip), expand `supplementary.tex` Table I provenance, and verify zero floats after Conclusion, zero split bios, zero warnings/overfulls `> 2 pt`, and zero Type 3 fonts. *(Protected `main`, frozen `paper/` baseline, `evidence/archives/streaming-memory-32g-2026-12-11/`, `scripts/streaming_memory_*.py`, `results/faketensor_baseline.json`, and protected tags untouched.)*

**Files** —
- [build_tcsvt_assets.py](../paper/paper_tcsvt/scripts/build_tcsvt_assets.py): upgraded `fig1_lifecycle_overview.pdf` (`7.160 × 2.550 in` 3-band schematic) and `fig2_stage_crossover_mitigations.pdf` (`7.160 × 2.550 in` dual-panel with `[8,478, 9,330]` `7B` band + `Clip 408` vs `Clip 227` flip with `±8.27 MiB` band), fixed `tab1_study_matrix.tex` (`4K`+`784` scope and dynamic `77.42`/`114.98 MiB` C1/C4 MedAEs) and `tab2_calibration_mitigations.tex` (`Pairs` column `24/24/24/1/1`, cumulative note), and added `tab_notation_lifetimes.tex` + `tab_ablation_suite.tex` (`11` tables total).
- [build_tcsvt_values.py](../paper/paper_tcsvt/scripts/build_tcsvt_values.py) & [study_values_tcsvt.tex](../paper/paper_tcsvt/study_values_tcsvt.tex) (`12,258` B): added locked macros for HERMES preflight, `split8`/`logits16`/capture timing, global offset (`37.06 MiB`), `408/227` flip margins, HF revisions, 2-driver provenance, and split-half SHA-256 checksums.
- [references_tcsvt.bib](../paper/paper_tcsvt/references_tcsvt.bib): added `@IEEEtranBSTCTL{IEEEexample:BSTcontrol}` (`max 6 authors + et al.`).
- [main.tex](../paper/paper_tcsvt/main.tex) -> [main.pdf](../paper/paper_tcsvt/main.pdf) (**`10` pages**) & [supplementary.tex](../paper/paper_tcsvt/supplementary.tex) -> [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf) (**`3` pages**).
- Sync docs: [PROJECT_STATUS.md](PROJECT_STATUS.md) and [research_log.md](research_log.md) (this entry).

**Verified commands and results [VERIFIED]** —
- **PDF Builds & Typography (`pdflatex -> bibtex -> pdflatex -> pdflatex` & `pdflatex -> pdflatex`):**
  - [main.pdf](../paper/paper_tcsvt/main.pdf): **`10` pages** (`<= 11`-page `$0` fee cap), `0` floats after Section VII/Conclusion (`Conclusion` p. 8, `REFERENCES` pp. 8–10, all 3 bios together on p. 10 col 2 via `\IEEEtriggeratref{36}`), **`0` LaTeX/BibTeX warnings**, **`0` undefined references/citations**, **`0` overfull hboxes `> 2 pt`** (`max 1.71 pt`), **`0` Type 3 fonts**.
  - [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf): **`3` pages**, captions strictly above all 5 tables, expanded Table I (all `7` frozen Clip-453 offsets, global offset `37.06 MiB`, exact HF revisions, drivers `595.71.05`/`620.73.04`, all `7` archive SHA-256s), **`0` warnings**, **`0` overfull hboxes `> 2 pt`** (`max 1.57 pt`), **`0` Type 3 fonts**.
- **Deterministic Locks & Invariants:** `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, and `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all PASS; `PROTECTED_DIFF_COUNT=0`. Visual inspection of PDF-rendered PNGs (`fig1`, `fig2`, `supp_p1`, `main_p1/4/5/6/7/8/9/10`) confirmed crisp zero-overlap typography.

**Open hypotheses and blockers [HYPOTHESIS]** — Unchanged human pre-portal items (portrait JPGs, Diwei BNU school/postcode, `2026` B.Sc. year confirmation, TCSVT editorial-office page-cutoff reply, and Zenodo `v2.1`/`v3.0` sync on `10.5281/zenodo.25161133`).

**Next gate/action** — Circulate [main.pdf](../paper/paper_tcsvt/main.pdf) (`10` pp.) and [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf) (`3` pp.) to Diwei Su and Prof. Xiuxing Li for sign-off ahead of IEEE TCSVT submission.


## 187. Final pre-portal IEEE TCSVT polish & `10`-page complete audit dossier (`Commit 8`)

**Date** — 2026-12-18

**Trigger/objective** — Execute Commit 8 (`Final Pre-Portal Polish & Complete Supplementary Dossier`) on branch `exp/path-c-v3`, closing every factual, mathematical, figure-headroom, typography, and companion-dossier gap ahead of co-author sign-off for IEEE TCSVT (`<= 11`-page `$0` Traditional Subscription ceiling), while maintaining strict frozen-baseline invariants (`PROTECTED_DIFF_COUNT=0`) and strictly excluding retired November 2026 / pre-December diagnostic / Kaggle / non-locked smoke artifacts.

**Files** —
- [build_tcsvt_assets.py](../paper/paper_tcsvt/scripts/build_tcsvt_assets.py): fixed `fig1_lifecycle_overview.pdf` (`$n_{\mathrm{vis}}{=}1$`, `expandable segments`) and `fig2_stage_crossover_mitigations.pdf` (`7.16 × 2.65 in` with `top=0.85` headroom and white-haloed `Clip 227: -18.82 (CP wins)` clear of `18.9K`), generated `supp_fig1_hermes_preflight.pdf` (`3.50 × 2.65 in` stage-isolated `4K -> 50K` HERMES preflight), added main tables [tab_related_work.tex](../paper/paper_tcsvt/tables/tab_related_work.tex) (`Table I`) and [tab_controls_timing.tex](../paper/paper_tcsvt/tables/tab_controls_timing.tex) (`Table V`), added full Section S2–S4 supplementary tables (`supp_tab_s2_provenance.tex`, `supp_tab_s3_streamingbench.tex`, `supp_tab_s3_clip245_16cells.tex`, `supp_tab_s3_pathb_14cells.tex`, `supp_tab_s3_controls_parity_timing.tex`, `supp_tab_s3_faketensor_30cells.tex`, `supp_tab_c2_summary.tex`), and added missing `\label{...}` anchors across `supp_tab_c{1_c4_cells,2_72cells,3_34runs}.tex` & `supp_tab_cos_cached.tex` with `0` unescaped `&`/`_`.
- [main.tex](../paper/paper_tcsvt/main.tex) -> [main.pdf](../paper/paper_tcsvt/main.pdf) (**`10` pages**): fixed Sec. VI-C `16 GiB` pool-vs.-usable explanation (`784/all` `16,250` & `2K/all` `16,308` clear `16,384` MiB `<= Pool` while exceeding `16,126.88` MiB `> Usable`, whereas `45K/all` `23,666` & `48K/all` `24,188` clear both on `24 GiB`), updated Abstract numerals (`178` words, `0` acronyms/equations/citations), wrapped negative `\TcsvtVal{...}` metrics in math mode (`$-1,338.72$`, `$-1,875.84$`, `$-537.12$`, `$-63.88$`, `$-29.15$`, `$-61.17$`, `$-30.39$`, `$-18.82$`), cleaned Item 3 wrapping, standardized all 3 bios (removed duplicate inline ORCID from Diwei Su, changed Xiuxing Li to `Doctor of Engineering degree`), and wired `Table I` & `Table V`.
- [supplementary.tex](../paper/paper_tcsvt/supplementary.tex) -> [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf) (**`10` pages**, `14` tables + `1` figure): added matching 3-author/BIT/BNU/ORCID Page-1 header, fixed S1 `Eqs.~(1)--(8)` + `\input{tables/tab_notation_lifetimes}` + exact `4.57.1` lifecycle diffs, wired complete S2 (`Table II` with `nvidia-smi -q`, drivers, 4 HF checkpoints, 7+1 offsets, C3 `2,048 MiB` smoke test, 7B pilot, `14` SHA-256 digests), S3 (`Fig. 1` + `Tables III–IX` including 30-cell schedule-aware `FakeTensorMode`), and S4 (`Tables X–XIV`).
- Sync docs: [PROJECT_STATUS.md](PROJECT_STATUS.md) and [research_log.md](research_log.md) (this entry).

**Verified commands and results [VERIFIED]** —
- **PDF Compilations & Visual Checks (`pdflatex -> bibtex -> pdflatex -> pdflatex` & `pdflatex -> pdflatex`):**
  - [main.pdf](../paper/paper_tcsvt/main.pdf): **`10` pages** (`<= 11`-page free IEEE TCSVT ceiling; Conclusion + Availability + Acknowledgment on p. 9, References `[1]–[37]` + all `3` unsplit bios balanced across Cols. 1–2 of p. 10, `0` floats after Sec. VII-C), `Abstract = 178 words`, **`0` LaTeX/BibTeX warnings (`warning$ -- 0`)**, **`0` undefined references/citations**, **`0` overfull hboxes `> 2 pt`** (`max 1.71 pt`), **`0` Type 3 fonts**.
  - [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf): **`10` pages**, **14/14 table captions verified strictly ABOVE their table headers**, **`0` LaTeX warnings**, **`0` undefined references**, **`0` overfull hboxes `> 2 pt`** (`max 1.71 pt`), **`0` Type 3 fonts**.
  - Rendered 250-dpi PNGs directly from `fig1`, `fig2`, and `supp_fig1` (`3.50 × 2.65 in`, `0` Type 3 fonts, `0` clipping) and inspected key final PDF pages (`main` pp. 5–10, `supplementary` pp. 1–10).
- **Deterministic Locks & Invariants:** `python -B scripts/lock_paper_numbers.py --check`, `python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, and `python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all exited `0`; `PROTECTED_DIFF_COUNT=0`.

**Open hypotheses and blockers [HYPOTHESIS]** — Unchanged human pre-portal items before submission to `https://ieee.atyponrex.com/journal/TCSVT`: co-author portrait JPGs, Diwei Su's BNU school/department & postcode, Hamim `2026` B.Sc. year confirmation, IEEE TCSVT editorial-office reply on free-page cutoff (`9/10/12`) & supplementary PDF policy, and post-Path-C 3-author Zenodo DOI sync (`10.5281/zenodo.25161133`).

**Next gate/action** — Commit Commit 8 locally on `exp/path-c-v3` and push `origin/exp/path-c-v3` cleanly for co-author review.

## 188. Q1 final audit polish (`10`-page main + `8`-page supplement, `Commit 9`)

**Date** — 2026-12-18

**Trigger/objective** — Close all Blocking/Major/Minor items from the 3-blind Q1 peer review, math verification, experiment audit, and BibTeX forensics check on branch `exp/path-c-v3` (`Commit 9`), recompiling cleanly, visually verifying touched pages, preserving `PROTECTED_DIFF_COUNT=0` and all 3 deterministic lock checks, and pushing `origin/exp/path-c-v3`.

**Files** —
- [build_tcsvt_assets.py](../paper/paper_tcsvt/scripts/build_tcsvt_assets.py): fixed `fig1_lifecycle_overview.pdf` (`Schedule-aware Eqs. (1)-(8) track stage highs`), Table IV footnote (`$-211.91$ vs.\ $-198.69$~ms`), Table VI column spacing (`@{\hspace{4pt}}`), Table V ([tab_controls_timing.tex](../paper/paper_tcsvt/tables/tab_controls_timing.tex)) to report both alternating orders (`-53.25 / -83.03`, `-211.91 / -198.69`, `-0.011 / -0.019`, `+0.383 / +0.384`) + pooled Wilcoxon `p`, and `supp_tab_s2_provenance.tex` (`\begin{table*}[!b]`).
- [main.tex](../paper/paper_tcsvt/main.tex) -> [main.pdf](../paper/paper_tcsvt/main.pdf) (**`10` pages**): moved `\bstctlcite{IEEEexample:BSTcontrol}` before Section I `\cite{}` so `[1]`–`[37]` truncate uniformly, added `$P'$` definition right after Eq. (6), updated §IV-B MLP branch gap (`active MLP ($\beta$) branch gap ($\kappa + 4d - 2q = 65,408$~B/slot)`), verified math-mode minus signs (`$-63.88$ to $-29.15$`, `$-61.17$ to $-30.39$`, `$-141.8$ to $-598.0$`), clarified §VI-D on `transformers >= 4.57` (`shared_rope`/tuple-KV obsolete while `logits16` remains relevant for eager native visual logits), and updated Data Availability to `14 frozen archive and notebook SHA-256 checksums`.
- [supplementary.tex](../paper/paper_tcsvt/supplementary.tex) -> [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf) (**`8` pages**): redefined `\LT@makecaption` to match IEEE centered `TABLE~XI` style, enabled `stfloats` + tighter S4 `\onecolumn` flow eliminating sparse pages 6–7 (`14/14` table captions above headers; verified `[67.6, 100.0]%` and `[80.6, 100.0]%` in Table X).
- [references_tcsvt.bib](../paper/paper_tcsvt/references_tcsvt.bib): added `arXiv preprint arXiv:2407.10671` to `[30]` (`yang2024qwen2`), protected `{Python}` (`[9]`), `{2-Bit}` (`[23]`), and `{Rockmate}: {An}` (`[28]`), and expanded venues on `[15]` & `[29]` alongside existing `{xLM}` (`[10]`) and DOI (`[21]`).
- Sync docs: [PROJECT_STATUS.md](PROJECT_STATUS.md) and [research_log.md](research_log.md) (this entry).

**Verified commands and results [VERIFIED]** —
- **PDF Compilations (`pdflatex -> bibtex -> pdflatex -> pdflatex` & `pdflatex -> pdflatex`):**
  - [main.pdf](../paper/paper_tcsvt/main.pdf): **`10` pages** (`<= 11`-page free ceiling; `0` floats after §VII-C, `3` unsplit bios on p. 10), **`0` LaTeX/BibTeX warnings (`warning$ -- 0`)**, **`0` undefined references/citations**, **`0` overfull hboxes `> 2 pt`** (`max 1.71 pt`), **`0` Type 3 fonts**.
  - [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf): **`8` pages** (down from 10 sparse pages), **`0` LaTeX warnings**, **`0` undefined references**, **`0` overfull hboxes `> 2 pt`** (`max 1.71 pt`), **`0` Type 3 fonts**.
  - Visually inspected rendered PNGs of `fig1`, `main` pp. 2, 4, 5, 6, 7, 9, 10, and `supplementary` pp. 2, 3, 6, 7, 8 (`14/14` captions above headers, `[67.6, 100.0]%` intact, zero clipping/overlap).
- **Locks & Protected State:** `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, and `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all exited `0`; `PROTECTED_DIFF_COUNT=0`.

**Open hypotheses and blockers [HYPOTHESIS]** — Pre-portal human items remain: co-author portrait JPGs, Diwei Su's BNU school/department & postcode, Hamim `2026` B.Sc. year confirmation, TCSVT editorial-office reply on free-page cutoff (`9/10/12`) & supplementary PDF policy, and post-sign-off Zenodo DOI sync (`10.5281/zenodo.25161133`).

**Next gate/action** — Co-author final review of [main.pdf](../paper/paper_tcsvt/main.pdf) (`10` pp.) and [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf) (`8` pp.) prior to IEEE TCSVT portal submission.

## 189. External-audit closure (`B01`–`B09` & Major fixes, `10`-page main + `9`-page supplement, `Commit 10`)

**Date** — 2026-12-18

**Trigger/objective** — Resolve all 9 Blocking (`B01`–`B09`) and Major visual/BibTeX/Abstract/Supplementary-flow findings from the independent adversarial 3-blind external audit of [main.pdf](../paper/paper_tcsvt/main.pdf) and [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf) on branch `exp/path-c-v3` (`Commit 10`, zero GPU runs, `PROTECTED_DIFF_COUNT=0`).

**Files** —
- [build_tcsvt_lock.py](../paper/paper_tcsvt/scripts/build_tcsvt_lock.py) & [path_c_numbers_lock.json](../paper/paper_tcsvt/path_c_numbers_lock.json) (`496,102` B): added `margin_bins_raw_on_cal_bins`, `controlled_flip_details` (exact `cutoffs_s`, `Q`, `chunks`, `f_last`, `peak_kv_slots`), and Stage C3 `decision`/`in_abstain_res_above_cap`/`cohort`/`matched_pair_breakdown` (`17` pairs: `1 BOTH-OK`, `8 FRAG-RESCUE`, `2 NEAR-CAP-OOM`, `6 EXCEEDS`).
- [build_tcsvt_values.py](../paper/paper_tcsvt/scripts/build_tcsvt_values.py) & [study_values_tcsvt.tex](../paper/paper_tcsvt/study_values_tcsvt.tex) (`12,858` B): added locked macros `c3PairsTotal`..`c3Kv50ExcessUsableMiB` (`237.12`), `c2RawZeroTenAcc` (`11/30`), and `c2RawZeroTenPct` (`36.7`).
- [build_tcsvt_assets.py](../paper/paper_tcsvt/scripts/build_tcsvt_assets.py): updated Fig. 1 (`f <= F`, `q = t_f f`, `\widehat{M} > C_{\mathrm{thresh}}`), Fig. 2 (`Perturb. band`), Fig. 3(b)/(c) (common cal.-margin bins + `2 Paired Switches (4/4)`), Fig. 4 (`OOM = censored peak at failure` with crosshatch/dashed OOM distinguishability), Fig. 5 (`Prereg.` vs `Retrosp. 0-param 4.57.1 Diff`), Table II (`498 avail.` + `2 switches`), Table VII (common cal.-margin bins footnote `41.53 vs. 4.55 MiB`), Table VIII & Supp Table XII (`Cohort` column + `*` + full 17-pair footnote), Supp Table II (`[!p]`, full 40-char OV hashes, honest `InternVL3` `main`-snapshot note, `30` Clip-453 residuals global `37.06` note), Supp Table III (`498/2,495`, missing `316/332`, `FIFO-784 vs. FIFO-4K` vs `HERMES-784` `p`), and Supp Table X (Raw own vs. common bins + `ctrl` schedule details).
- [references_tcsvt.bib](../paper/paper_tcsvt/references_tcsvt.bib): updated `[21]` (`wang2025multimodal`: `volume={36}`, `pages={5621--5641}`, `year={2026}`), `[28]` (`zhao2023rockmate`: `Th{\'e}otime {Le Hellard}`), and `[33]` (`su2024roformer`: `pages = {Art. no. 127063}`).
- [main.tex](../paper/paper_tcsvt/main.tex) -> [main.pdf](../paper/paper_tcsvt/main.pdf) (**`10` pages**) & [supplementary.tex](../paper/paper_tcsvt/supplementary.tex) -> [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf) (**`9` pages**).
- Sync docs: [PROJECT_STATUS.md](PROJECT_STATUS.md) and [research_log.md](research_log.md) (this entry).

**Verified commands and results [VERIFIED]** —
- **Key Verified Metrics Reconciled in Lock & Text:**
  - `B02` (`17` C3 pairs / `34` runs): `1` `BOTH-OK` (`kv32000-all`), `8` `FRAG-RESCUE` (`5` configs: `784/2K/45K/48K/50K-all`; `* = 4/4` preregistered `abstain_reserved_above_cap`), `2` `NEAR-CAP-OOM` (`kv3000-all`), `6` `EXCEEDS` (`12/12` runs OOM); `50K-all` (`24,556 MiB` res.) clears `24,576 MiB` pool while exceeding `24,318.88 MiB` usable cap by `237.12 MiB`, whereas `48K` (`24,188`) clears both.
  - `B07` (`margin_bins_raw_on_cal_bins`): on `[0, 10)` (`n=30`), Raw scores **`11/30` (`36.7%`, MedAE `41.53 MiB`)** vs. Calibrated **`23/30` (`76.7%`, MedAE `4.55 MiB`)**; above `>= 10 MiB` (`n=42`: `14 + 5 + 23`), both score **`42/42` (`100.0%`)**.
- **PDF Compilations & Visual Checks (`pdflatex -> bibtex -> pdflatex -> pdflatex` & `pdflatex -> pdflatex`):**
  - [main.pdf](../paper/paper_tcsvt/main.pdf): **`10` pages** (`<= 11`-page free ceiling; Conclusion + Availability + Ack on p. 9, References `[1]–[37]` + all `3` unsplit bios together on p. 10, `0` floats after Conclusion), Abstract = **`192` words** (`0` all-caps acronyms), **`0` LaTeX/BibTeX warnings (`bib_warns=0`)**, **`0` undefined refs/citations**, **`0` overfull hboxes `> 2 pt`**, **`0` Type 3 fonts**.
  - [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf): **`9` pages** (`14/14` table captions strictly above headers, balanced S2/S3 Page 2 + `[!p]` Table II Page 3 eliminating `"HER- / MES"` break), **`0` LaTeX warnings**, **`0` overfull hboxes `> 2 pt`**, **`0` Type 3 fonts**.
  - Visually inspected color & grayscale PDF-rendered PNGs of `fig1–5`, `supp_fig1`, `main` pp. 1–10, and `supplementary` pp. 1–9.
- **Deterministic Locks & Protected State:** `python -B scripts/lock_paper_numbers.py --check`, `python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, and `python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all exited `0`; `PROTECTED_DIFF_COUNT=0`.

**Open hypotheses and blockers [HYPOTHESIS]** — Unchanged human pre-portal items before submission to `https://ieee.atyponrex.com/journal/TCSVT`: co-author portrait JPGs, Diwei Su's BNU school/department & postcode, Hamim `2026` B.Sc. year confirmation, TCSVT editorial-office reply on free-page cutoff (`9/10/12`) & supplementary PDF policy, and post-sign-off Zenodo DOI sync (`10.5281/zenodo.25161133`).

**Next gate/action** — Commit `Commit 10` on `exp/path-c-v3` and push `origin/exp/path-c-v3`; circulate [main.pdf](../paper/paper_tcsvt/main.pdf) (`10` pp.) and [supplementary.pdf](../paper/paper_tcsvt/supplementary.pdf) (`9` pp.) for co-author sign-off.

---

## 190. Complete 45-Issue Audit Closure, `M01` Schedule-Blind Ablation & Audit Archival (`11`-Page Main + `10`-Page Supplement, Commit 11)

- **Date:** 2026-12-18
- **Trigger / Objective:** Close every remaining item across the 45-issue adversarial audit (`B01`–`B09`, `M01`–`M20`, `m01`–`m13`, `c01`–`c03`) on `exp/path-c-v3` with zero GPU runs, run the deterministic CPU `M01` schedule-blind C2 ablation, synchronize Title/Abstract/Conclusion/Supplementary/BibTeX/figures, archive the audit ledger and refreshed Master Audit Prompt under `docs/reports/`, and push ONLY `origin/exp/path-c-v3`.
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/build_tcsvt_lock.py`, `paper/paper_tcsvt/path_c_numbers_lock.json`
  - `paper/paper_tcsvt/scripts/build_tcsvt_values.py`, `paper/paper_tcsvt/study_values_tcsvt.tex`
  - `paper/paper_tcsvt/scripts/build_tcsvt_assets.py`, `paper/paper_tcsvt/figures/*`, `paper/paper_tcsvt/tables/*`, `paper/paper_tcsvt/supp_tables/*`
  - `paper/paper_tcsvt/references_tcsvt.bib`, `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf`, `paper/paper_tcsvt/supplementary.tex`, `paper/paper_tcsvt/supplementary.pdf`
  - `docs/reports/2026-12-18 TCSVT external ruthless audit.md`, `docs/reports/2026-12-18 TCSVT master audit prompt.md`, `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - **M01 Schedule-Blind C2 Ablation (CPU replay via `build_tcsvt_lock.py`):** Collapsing all question cutoffs to `t_max` across the `72` unseen C2 cells with frozen Clip-453 offsets yielded **`59/72` (`81.9%`, Wilson `[71.5%, 89.1%]`, `9.01 MiB` MedAE, `51.85 MiB` MaxAE; `76.67%` equal-clip)** vs. schedule-aware **`65/72` (`90.3%`, `[81.3%, 95.2%]`, `7.27 MiB` MedAE, `86.67%` equal-clip)** — a **`+10.00 pp`** equal-clip advantage (`6 vs. 0` discordant cells, exact two-sided McNemar **`p = 0.0312`**).
  - **Three Lock Checks & Protected Artifacts:** `python -B scripts/lock_paper_numbers.py --check`, `python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, and `python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all exited `0`; `FROZEN_DIFF_COUNT=0` across `main`, `paper/` Neurocomputing baseline, `calibration.json`, `evidence/archives/streaming-memory-32g-2026-12-11/`, `scripts/streaming_memory_*.py`, `results/faketensor_baseline.json`, and all protected tags.
  - **Asset & PDF Compilation (`pdflatex -> bibtex -> pdflatex -> pdflatex` & 3-pass `supplementary.tex`):**
    - `paper/paper_tcsvt/main.pdf`: **`11` pages** (`767,072` B, `Type3=0`, `warns=0`, `main.blg warns=0`, `Abstract = 174 words` with `AllCaps=[]`, `9/9` captions above tables, `0` floats after Conclusion, `3` unsplit bios on Page 11, Ref `[36]` `su2024roformer` renders `vol. 568, 2024, art. no. 127063`, Ref `[38]` `Qwen Team`, Ref `[22]` `vol. 36, no. 4, pp. 5621--5641, Apr. 2026`).
    - `paper/paper_tcsvt/supplementary.pdf`: **`10` pages** (`326,019` B, `Type3=0`, `warns=0`, `0` overfull hboxes, `0` `longtable` warnings, `14/14` captions above tables including expanded Table I, worked `31,744`-compaction numerical trace on Page 1 col. 2, `TABLE XI (CONTINUED)`, zero mostly blank pages).
    - Visually inspected 250-dpi PNGs of all 6 vector figures (plus grayscale copies) and 135-dpi PDF page PNGs (`fig1–5`, `supp_fig1`, `main` p. 1/4/7–11, `supplementary` p. 1–2/4/6–10) before removing `build_check/` and temporary TeX files.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Human-only pre-portal items remain open outside the repository: Diwei Su BNU department/postcode/bio + 3 author portraits (`IEEEbiography`), Hamim `2026` B.Sc. year check, Zenodo `v3.0` 3-author sync post-sign-off, IEEE TCSVT Editorial Office free-route page-cutoff email confirmation, and final iThenticate (`<= 30%`) check.
- **Next Gate / Action:** Commit cleanly (`Commit 11`) on `exp/path-c-v3`, push ONLY `origin/exp/path-c-v3`, and run the external AI audit on `main.pdf` (`11` pp.) + `supplementary.pdf` (`10` pp.) using `docs/reports/2026-12-18 TCSVT master audit prompt.md`.

---

## 191. Final Micro-Copyedit Pass (`11`-Page Main + `10`-Page Supplement, Commit 12)

- **Date:** 2026-12-18
- **Trigger / Objective:** Apply the 5 final pre-sign-off micro-copyedit fixes across `paper/paper_tcsvt/` on `exp/path-c-v3`, recompile both PDFs, visually verify all touched spots, verify all 3 numeric locks + `FROZEN_DIFF_COUNT=0`, commit (`Commit 12`), and push to `origin/exp/path-c-v3`.
- **Files Created or Modified:**
  - `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf`
  - `paper/paper_tcsvt/supplementary.tex`, `paper/paper_tcsvt/supplementary.pdf`
  - `paper/paper_tcsvt/scripts/build_tcsvt_assets.py`, `paper/paper_tcsvt/figures/fig2_stage_crossover_mitigations.pdf`, `paper/paper_tcsvt/supp_tables/supp_tab_s1_notation_expanded.tex`, `paper/paper_tcsvt/supp_tables/supp_tab_c3_34runs.tex`
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Removed stray backticks in `main.tex` §VI-D (`\texttt{8B/784/all} error moves from $0.19$ to $43.45$~MiB`), removed the double-negative in §III-A (`shrinking allocated peak by only $38.27$~MiB`), confirmed all negative values (`-38.27`, `-198.69`, `-83.03`, `-29.15`, `-30.39`, `-598.0`) are properly math-wrapped, switched Fig. 2(a) legend to Unicode en-dash `8.48K–9.33K`, verified `FRAG-RESCUE*` on all `8` `in_abstain_res_above_cap` runs with `* marks preregistered 4/4 abstain subset` in Table XII, updated `Supp Table I` (`\sim 259 / 1{,}037$~MiB, `P_0=32,768`) and `supplementary.tex` §S2/`§S4` wording.
  - Rebuilt assets (`6` figures, `21` tables) and compiled `main.pdf` (**11 pages**, `Type3=0`, `warns=0`, `main.blg warns=0`, `stray_backticks=[]`) and `supplementary.pdf` (**10 pages**, `Type3=0`, `warns=0`, `stray_backticks=[]`); visually verified `fig2`, `main` pp. 2 & 8, and `supplementary` pp. 2, 7 & 9.
  - Passed `lock_paper_numbers.py --check`, `build_tcsvt_lock.py --check`, `build_tcsvt_values.py --check`, and `FROZEN_DIFF_COUNT=0`.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Co-author sign-off and human-only portal items (Diwei Su BNU dept/postcode/bio, author portraits, Hamim `2026` B.Sc. confirmation, post-sign-off Zenodo `v3.0`, IEEE TCSVT Editorial Office free-route page confirmation, iThenticate `<= 30%`).
- **Next Gate / Action:** Commit (`Commit 12`) cleanly on `exp/path-c-v3` and push to `origin/exp/path-c-v3`.

---

## 192. Figure Upgrade 1/6 — Publication-Grade Draw.io Architecture Diagram (`fig1_lifecycle_overview`)

- **Date:** 2026-12-18
- **Trigger / Objective:** Upgrade `paper/paper_tcsvt/figures/fig1_lifecycle_overview` into an IEEE TCSVT publication-grade 4-zone Draw.io architecture diagram with miniature tensor-shape graphics (`25a -> 2a`, `2x2 -> 1`, `[1,q,V] -> [1,1,V]`, `[p_0 | B | evict]`, `4.45` `3x KV` vs. `4.57.1` `DynCache`, `L -> 1 -> 0` RoPE) and updated Path C runtime/allocator gates (`C_thresh in {C_pool, C_usable}`, `expandable segments`), without touching `fig2`–`fig5`, `supp_fig1`, `main.tex`, `supplementary.tex`, or creating a commit yet.
- **Files Created or Modified:**
  - `paper/paper_tcsvt/figures/fig1_lifecycle_overview.drawio` (`76,907` B)
  - `paper/paper_tcsvt/figures/fig1_lifecycle_overview.pdf`
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Exported `.drawio` via `C:\Program Files\draw.io\draw.io.exe --disable-gpu --export --format pdf --crop --border 4` and normalized vector page dimensions cleanly to **`7.160 x 3.402 in`** (`515.52 x 244.95 pt`) via `pymupdf.show_pdf_page`.
  - Verified `pdffonts.exe`: **`Type3 = 0`** (`Arial-BoldMT`, `Arial-ItalicMT`, `ArialMT`, `Arial-BoldItalicMT`, `CambriaMath` — all `CID TrueType`, `emb=yes`).
  - Visually inspected 250-dpi color and grayscale PNG previews (`scratch/fig1_preview_color.png`, `scratch/fig1_preview_gray.png`): zero text clipping, zero overlapping arrows, clean white-halo crossing, legible grayscale contrast.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user visual sign-off on Figure 1 before upgrading Figures 2–6 and integrating into `main.tex` / `build_tcsvt_assets.py`.
- **Next Gate / Action:** Await user visual review of `fig1_preview_color.png` / `fig1_preview_gray.png` / `fig1_lifecycle_overview.pdf`.

---

## 193. Figure 1 Polish — Six Visual and Notation Fixes

- **Date:** 2026-12-18
- **Trigger / Objective:** Apply all 6 visual/notation fixes to `paper/paper_tcsvt/figures/fig1_lifecycle_overview.drawio` and re-export `fig1_lifecycle_overview.pdf` at `7.160 in` width without modifying `fig2`–`fig5`, `supp_fig1`, `main.tex`, `supplementary.tex`, or creating a commit yet.
- **Files Modified:**
  - `paper/paper_tcsvt/figures/fig1_lifecycle_overview.drawio` (`76,889` B)
  - `paper/paper_tcsvt/figures/fig1_lifecycle_overview.pdf`
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Moved `C_thresh in {C_pool, C_usable}` below the `Alg. 1 Gate` diamond, routed `Question Schedule -> 1. Schedule & Config` cleanly down an outer-left gutter (zero crossing of `(d)` header), updated shapes to `[f, 3, 384^2/448^2]` and `[f, 729, 1152]`, widened `J=1 guard` and removed redundant `"no dynamic shrink"` in Zone (c), added upward arrowheads on Zone (a) guard pills, and updated Zone (d) badge to `obs. r/a 1.006-1.011x`.
  - Exported via `C:\Program Files\draw.io\draw.io.exe --disable-gpu --export --format pdf --crop --border 4` and scaled to **`7.160 x 3.446 in` (`515.52 x 248.09 pt`)**; `pdffonts.exe` confirmed **`Type3 = 0`**; inspected updated 250-dpi color & grayscale PNGs (`fig1_preview_color.png`, `fig1_preview_gray.png`) with zero overlaps.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user sign-off on Figure 1 before upgrading Figures 2–6.
- **Next Gate / Action:** Await user visual sign-off on the updated previews.

---

## 194. Figure Upgrade 2/6 — Shared IEEE TCSVT Plot Style & Editorial `fig2_stage_crossover_mitigations`

- **Date:** 2026-12-18
- **Trigger / Objective:** Create shared `tcsvt_plot_style.py` and rebuild `paper/paper_tcsvt/figures/fig2_stage_crossover_mitigations.pdf` via `make_fig2.py` at exact `7.160 x 2.800 in` matching Figure 1's editorial aesthetic without modifying Figure 1, `fig3`–`fig5`, `supp_fig1`, `main.tex`, `supplementary.tex`, or creating a commit yet.
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/tcsvt_plot_style.py`
  - `paper/paper_tcsvt/scripts/make_fig2.py`
  - `paper/paper_tcsvt/figures/fig2_stage_crossover_mitigations.pdf` (`82,695` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Executed `python -B paper/paper_tcsvt/scripts/make_fig2.py`: produced **`7.160 x 2.800 in`** (`515.52 x 201.60 pt`) PDF strictly from `path_c_numbers_lock.json` and frozen `run.zip` / `path_b_32g_run.zip` clip schedules.
  - Verified `pdffonts.exe`: **`Type3 = 0`** (`DejaVuSans-Oblique`, `DejaVuSans`, `ArialMT`, `Arial-BoldMT`, `Arial-ItalicMT`, all `CID TrueType`, `emb=yes`).
  - Visually inspected 250-dpi color and grayscale PNGs rendered from the final PDF (`scratch/fig2_preview_color.png`, `scratch/fig2_preview_gray.png`): zero overlaps/clipping, clear `CP-dominant`/`QD-dominant` regimes, distinct `Clip 408` solid circle vs. `Clip 227` open triangle in grayscale, Unicode en-dash (`8.48K–9.33K`) and minus (`−18.82`).
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user visual sign-off on Figure 2 before upgrading Figures 3–6.
- **Next Gate / Action:** Await user visual review of `fig2_preview_color.png` / `fig2_preview_gray.png`.

---

## 195. Figure 2 Polish — Four Layout and Callout Micro-Tweaks

- **Date:** 2026-12-18
- **Trigger / Objective:** Apply all 4 visual micro-tweaks to `paper/paper_tcsvt/scripts/make_fig2.py` and re-export `fig2_stage_crossover_mitigations.pdf` at `7.160 x 2.800 in` without modifying Figure 1, `fig3`–`fig5`, `supp_fig1`, `main.tex`, `supplementary.tex`, or creating a commit yet.
- **Files Modified:**
  - `paper/paper_tcsvt/scripts/make_fig2.py`
  - `paper/paper_tcsvt/figures/fig2_stage_crossover_mitigations.pdf` (`82,577` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Nudged Panel (a) `CP -> QD (B* = 8.90K)` box (`(17000, 14.22)`, `pad=0.18`) cleanly below the dashed `Vision Tower` curve; added curved `arc3,rad=0.16` arrow landing directly at the edge of the solid teal `Clip 408` circle `(16.0, +14.85)`; gave `Clip 227: −18.82 MiB (CP)` (`(16.8, -31.0)`) an opaque white halo (`alpha=0.95, pad=1.0`) above `ylim=(-124, 54)` with comfortable separation above Panel (b)'s legend; centered `B*_{227} = 18.9K` at `(19.22, 20.5)` and set integer x-ticks `[4, 8, 12, 16, 20]`.
  - Confirmed **`7.160 x 2.800 in`** (`515.52 x 201.60 pt`), **`Type3 = 0`**, and visually verified 250-dpi color & grayscale PNG previews (`scratch/fig2_preview_color.png`, `scratch/fig2_preview_gray.png`) with zero overlaps.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user visual sign-off on Figure 2 before upgrading Figures 3–6.
- **Next Gate / Action:** Await user review of `fig2_preview_color.png` / `fig2_preview_gray.png`.

---

## 196. Figure Upgrade 3/6 — Editorial `fig3_c2_generalization` (`make_fig3.py`)

- **Date:** 2026-12-18
- **Trigger / Objective:** Rebuild `paper/paper_tcsvt/figures/fig3_c2_generalization.pdf` via `make_fig3.py` importing `tcsvt_plot_style.py` from `path_c_numbers_lock.json`, without touching `fig1`, `fig2`, `fig4`, `fig5`, `supp_fig1`, `main.tex`, `supplementary.tex`, or creating a commit yet.
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/make_fig3.py`
  - `paper/paper_tcsvt/figures/fig3_c2_generalization.pdf` (`64,696` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Ran `python -B paper/paper_tcsvt/scripts/make_fig3.py`: produced **`7.160 x 2.750 in`** (`515.52 x 198.00 pt`) vector PDF using `GridSpec(1, 3, width_ratios=[1.35, 1.15, 0.90])` across all 72 unseen C2 cells, common calibrated-margin bins (`Raw` `53/72` vs. `Cal.` `65/72`, `Heuristic` `54.2%`, `Sched.-blind` `81.9%`), and 2 paired `CP -> QD` schedule switches (`+39.5 / +39.9 MiB`, `4/4` endpoints).
  - Verified `pdffonts.exe`: **`Type3 = 0`** (`ArialMT`, `Arial-BoldMT`; `CID TrueType`, `emb=yes`).
  - Visually inspected 250-dpi color and grayscale PDF-direct PNG renders (`scratch/fig3_preview_color.png`, `scratch/fig3_preview_gray.png`): zero overlaps, zero clipping, distinct 7 hollow misses in (a), legible `k/n` counts in (b), clean `245`/`408`/`Cal.` trajectories in (c).
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user visual sign-off on Figure 3 before upgrading Figures 4–6.
- **Next Gate / Action:** Await user visual review of `fig3_preview_color.png` / `fig3_preview_gray.png`.

---

## 197. Figure 3 Polish — Four Layout, Dodge, and Halo Tweaks

- **Date:** 2026-12-18
- **Trigger / Objective:** Apply the 4 visual micro-tweaks to `paper/paper_tcsvt/scripts/make_fig3.py` and re-export `fig3_c2_generalization.pdf` at `7.160 x 2.750 in` without modifying `fig1`, `fig2`, `fig4`, `fig5`, `supp_fig1`, `main.tex`, `supplementary.tex`, or creating a commit yet.
- **Files Modified:**
  - `paper/paper_tcsvt/scripts/make_fig3.py`
  - `paper/paper_tcsvt/figures/fig3_c2_generalization.pdf` (`64,827` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Switched Panel (a) x-tick labels to concise `0.5B\nF8/4K`..`7B\nF16/9.5K`; added opaque white halos (`alpha=0.94, pad=0.8`) behind `11/30` (`7.5 pt`, dodged slightly left) and `23/30` in Panel (b) with comfortable legend horizontal margins; separated Panel (c) trajectories horizontally (`Clip 245` solid `#1E293B` at `x-0.08`, `Clip 408` dash-dot `#3B6EA5` at `x+0.08`, `Cal. Pred.` centered dashed at `x=0,1`, `xlim=(-0.36, 1.38)`) and added opaque white halo (`alpha=0.92, pad=1.0`) on `+39.5 / +39.9 MiB (CP → QD)`.
  - Confirmed **`7.160 x 2.750 in`** (`515.52 x 198.00 pt`), **`Type3 = 0`** (`ArialMT`, `Arial-BoldMT`), and visually verified updated 250-dpi color & grayscale PNG previews (`scratch/fig3_preview_color.png`, `scratch/fig3_preview_gray.png`).
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user visual sign-off on Figure 3 before upgrading Figures 4–6.
- **Next Gate / Action:** Await user visual review of `fig3_preview_color.png` / `fig3_preview_gray.png`.

---

## 198. Figure Upgrade 4/6 — Editorial `fig4_c3_oom_allocator` (`make_fig4.py`)

- **Date:** 2026-12-18
- **Trigger / Objective:** Rebuild `paper/paper_tcsvt/figures/fig4_c3_oom_allocator.pdf` via `make_fig4.py` importing `tcsvt_plot_style.py` from `path_c_numbers_lock.json`, without editing `fig1`–`fig3`, `fig5`, `supp_fig1`, `main.tex`, `supplementary.tex`, or creating a commit yet.
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/make_fig4.py`
  - `paper/paper_tcsvt/figures/fig4_c3_oom_allocator.pdf` (`87,620` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Built all 11 distinct C3 configurations (`6` at 16 GiB: `784/all`..`784/nat.`; `5` at 24 GiB: `32K/all`..`50K/nat.`) at **`7.160 x 2.900 in`** (`515.52 x 208.80 pt`), shading the `257.12 MiB` CUDA context band (`#FEF3DC`), encoding `Cal. Pred.` (`...`), `Default` (`///` + `×` OOM / `OK`), and `Expandable` (solid `#1F7A68` `OK` / `xxx` + `×` OOM), placing an explicit `//` axis break + `18.41 GiB` callout on `784 nat.`, and positioning the `48K`/`50K` context callout cleanly in upper-left headroom (`ylim=(20.20, 25.65)`).
  - Verified `pdffonts.exe`: **`Type3 = 0`** (`DejaVuSans-Oblique`, `DejaVuSans`, `ArialMT`, `Arial-BoldMT`; all `CID TrueType`, `emb=yes`).
  - Visually inspected 250-dpi color and grayscale PDF-direct PNG renders (`scratch/fig4_preview_color.png`, `scratch/fig4_preview_gray.png`): zero margin clipping, zero overlapping markers/callouts, full grayscale distinctness.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user visual sign-off on Figure 4 before upgrading Figures 5–6.
- **Next Gate / Action:** Await user visual review of `fig4_preview_color.png` / `fig4_preview_gray.png`.

---

## 199. Figure Upgrade 5/6 — Editorial `fig5_c1_c4_runtime_arch` (`make_fig5.py`)

- **Date:** 2026-12-18
- **Trigger / Objective:** Rebuild `paper/paper_tcsvt/figures/fig5_c1_c4_runtime_arch.pdf` via `make_fig5.py` importing `tcsvt_plot_style.py` from `path_c_numbers_lock.json`, without editing `fig1`–`fig4`, `supp_fig1`, `main.tex`, `supplementary.tex`, or creating a commit yet.
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/make_fig5.py`
  - `paper/paper_tcsvt/figures/fig5_c1_c4_runtime_arch.pdf` (`73,935` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Generated **`7.160 x 2.850 in`** (`515.52 x 205.20 pt`) vector PDF using nested `GridSpec`: Panel (a) comparing 6 C1/C4 representative cells grouped under `FP32 logit removal (−4qV)` and `DynamicCache (−κc/−2κc)`; Panel (b) splitting `1B (10 cells)` (`[1.6, 4.1] x [1.6, 5.8]`) and `8B (6 cells)` (`[14.6, 21.4] x [14.6, 24.8]`) with open terracotta squares, solid sage-teal circles, `y = x` reference, and drop arrows (`784 nat.`, `50K all`).
  - Verified `pdffonts.exe`: **`Type3 = 0`** (`ArialMT`, `Arial-BoldMT`, `Arial-ItalicMT`; all `CID TrueType`, `emb=yes`).
  - Visually inspected 250-dpi color and grayscale PDF-direct PNG renders (`scratch/fig5_preview_color.png`, `scratch/fig5_preview_gray.png`): zero overlaps, zero dead whitespace, full grayscale legibility.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user visual sign-off on Figure 5 before upgrading Supplementary Figure 1 and running final manuscript integration.
- **Next Gate / Action:** Await user visual review of `fig5_preview_color.png` / `fig5_preview_gray.png`.


## 200. Figure 5 Visual Polish (`make_fig5.py` -> `fig5_c1_c4_runtime_arch.pdf`)

- **Date:** 2026-12-18
- **Trigger / Objective:** Polish `paper/paper_tcsvt/figures/fig5_c1_c4_runtime_arch.pdf` via `make_fig5.py` so Panel (b) `8B` places its `lower right` legend cleanly in the empty wedge below `y = x` with zero overlap, Panel (a) legend clears the `x = 3.5` divider, and the top margin tightens cleanly without modifying `fig1`–`fig4`, `supp_fig1`, `main.tex`, `supplementary.tex`, or creating a commit.
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/make_fig5.py`
  - `paper/paper_tcsvt/figures/fig5_c1_c4_runtime_arch.pdf` (`73,633` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Tightened Panel (a) legend entries (`Prereg. 4.45 raw`, `Retrosp. 0-param 4.57.1 diff`), raised `top = 0.87`, updated `ax2_8b` bounds to `[14.6, 23.4] x [13.4, 24.8]` (`xticks/yticks=[15, 17, 19, 21, 23]`), shortened Panel (b) legend entries to `Prereg. (14/16)`, `Retro. (16/16)`, `y = x` at `loc="lower right"`, and placed `50K all` cleanly above the vertical drop arrow.
  - Re-ran `python -B paper/paper_tcsvt/scripts/make_fig5.py`: generated **`7.160 x 2.750 in`** (`515.52 x 198.00 pt`, `73,633` B).
  - Verified `pdffonts.exe`: **`Type3 = 0`** (`ArialMT`, `Arial-BoldMT`, `Arial-ItalicMT`; all `CID TrueType`, `emb=yes`).
  - Visually inspected 250-dpi color and grayscale PDF-direct PNG renders (`scratch/fig5_preview_color.png`, `scratch/fig5_preview_gray.png`): zero overlap between the `8B` `lower right` legend, dashed `y = x` line, `16.3–16.7` / `19.6` markers, `50K all` arrow/label, or Panel (a) legend and `x = 3.5` divider; full grayscale distinctness.
  - Verified `FROZEN_DIFF_COUNT=0`.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user visual sign-off on polished Figure 5 before upgrading Supplementary Figure 1 and running final manuscript integration.
- **Next Gate / Action:** Await user visual review of `fig5_preview_color.png` / `fig5_preview_gray.png`.


## 201. Figure Upgrade 6/6 — Editorial `supp_fig1_hermes_preflight` (`make_supp_fig1.py`)

- **Date:** 2026-12-18
- **Trigger / Objective:** Rebuild `paper/paper_tcsvt/figures/supp_fig1_hermes_preflight.pdf` via `make_supp_fig1.py` importing `tcsvt_plot_style.py` from `paper/numbers_lock.json`, without editing `fig1`–`fig5`, `main.tex`, `supplementary.tex`, or creating a commit yet.
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/make_supp_fig1.py`
  - `paper/paper_tcsvt/figures/supp_fig1_hermes_preflight.pdf` (`64,054` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Read `merged.probe` (`4,013` and `50,013` slots; `3.86/3.09/3.04 GiB` vs. `5.03/11.87/11.71 GiB`; retained scorer payload `1.00 GiB` / `8.37 GiB` = `8,574.73 MiB`; saturated KV delta `+0.53 GiB` = `539.06 MiB`) directly from `paper/numbers_lock.json`.
  - Generated **`3.500 x 2.750 in`** (`252.00 x 198.00 pt`, `64,054` B) single-column PDF with all fonts `>= 8.0 pt`, opaque blended `///` hatched retained-payload overlays (`#AFC7E2` / `#D28061`, `#1E293B` hatch/edge), compact 2-row top legend, and 3-line callout pointing cleanly into the `8.37 GiB` hatched payload region.
  - Verified `pdffonts.exe`: **`Type3 = 0`** (`ArialMT`, `Arial-BoldMT`, `Arial-ItalicMT`; all `CID TrueType`, `emb=yes`).
  - Visually inspected 250-dpi color and grayscale PDF-direct PNG renders (`scratch/supp_fig1_preview_color.png`, `scratch/supp_fig1_preview_gray.png`): zero clipped titles/labels, zero arrow/number overlap, crisp `4K` vs. `50K` vs. hatched `Retained` grayscale separation, and all labels `>= 8.0 pt`.
  - Verified `FROZEN_DIFF_COUNT=0`.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending user visual sign-off on Supplementary Figure 1 before running Commit 13 to wire all 6 upgraded figures into the paper and build scripts.
- **Next Gate / Action:** Await user visual review of `supp_fig1_preview_color.png` / `supp_fig1_preview_gray.png`.


## 202. Commit 13 — Integrate All 6 Upgraded Publication Figures, Sync Captions & Recompile IEEE TCSVT PDFs

- **Date:** 2026-12-18
- **Trigger / Objective:** Integrate all 6 visually approved publication figures (`fig1`–`fig5`, `supp_fig1`) into the reproducible `build_tcsvt_assets.py` pipeline, add a crisp legend swatch border in `make_fig4.py`, sync all 6 captions in `main.tex` / `supplementary.tex`, recompile within `<= 11` pages, verify all locks/fonts/logs/pages, and commit + push Commit 13 on `exp/path-c-v3` (`FROZEN_DIFF_COUNT = 0`).
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/make_fig1.py`, `make_fig2.py`, `make_fig3.py`, `make_fig4.py`, `make_fig5.py`, `make_supp_fig1.py`, `tcsvt_plot_style.py`, `build_tcsvt_assets.py`
  - `paper/paper_tcsvt/figures/fig1_lifecycle_overview.drawio`, `fig1_lifecycle_overview.pdf`, `fig2_stage_crossover_mitigations.pdf`, `fig3_c2_generalization.pdf`, `fig4_c3_oom_allocator.pdf`, `fig5_c1_c4_runtime_arch.pdf`, `supp_fig1_hermes_preflight.pdf`
  - `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf`, `paper/paper_tcsvt/supplementary.tex`, `paper/paper_tcsvt/supplementary.pdf`
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Updated `make_fig4.py` (`edgecolor="#CBD5E1", linewidth=0.6` on `257 MiB CUDA ctx band` swatch; `7.160 x 2.900 in`, `Type3 = 0`) and verified reproducible `make_fig1.py` Draw.io export (`515.52 x 248.09 pt = 7.160 x 3.446 in`, `Type3 = 0`) plus `--skip-drawio` fallback via `build_tcsvt_assets.py --skip-drawio`.
  - Updated `main.tex` captions for Figs. 1–5 (matching 4-zone Draw.io overview, `solid circle` / `open triangle` markers, signed-residual / common-bin / paired-trajectory C2 panels, C3 context/break encodings, and C1/C4 `1B/8B` split) and `supplementary.tex` Supp. Fig. 1 caption (`+539.06 MiB / +0.53 GiB` KV growth); set gentle float spacing (`8pt`, `\abovecaptionskip=3pt`) in `main.tex`.
  - Multi-pass `pdflatex` + `bibtex` compiled **`main.pdf` (`11` pages, `881,535` B)** and **`supplementary.pdf` (`10` pages, `340,568` B)** with **`0` LaTeX warnings**, **`0` BibTeX warnings (`main.blg`)**, **`0` undefined references/citations**, **`0` overfull hboxes `> 2 pt`**, and **`pdffonts` `Type3 = 0`** / 100% embedded fonts on both PDFs.
  - Visually inspected 135-dpi renders of `main.pdf` (pp. 2, 5, 7, 8, 9, 10, 11) and `supplementary.pdf` (pp. 1–4): confirmed clean figure/table placement, captions strictly above all tables and below all figures, zero floats after Conclusion, and all three author bios (`Hamim`, `Su`, `Li`) unsplit on p. 11.
  - Verified `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all PASS, `FROZEN_DIFF_COUNT = 0`, and confirmed the `Fig. 5` caption in both `main.tex` and `main.pdf` cleanly renders `(16/16, solid circles) snapping` without missing punctuation or spacing.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending co-author (`Diwei Su`, `Prof. Xiuxing Li`) sign-off, target-device IEEE Graphics Checker / PDF eXpress pass, and post-approval three-author Zenodo `v2.1` sync before IEEE TCSVT portal submission.
- **Next Gate / Action:** Share `paper/paper_tcsvt/main.pdf` and `paper/paper_tcsvt/supplementary.pdf` for co-author sign-off prior to portal upload.


## 203. Add Clickable Pure-Vector Superscript ORCID Badges (`main.tex` + `supplementary.tex`)

- **Date:** 2026-12-18
- **Trigger / Objective:** Create a pure-vector, font-free `#A6CE39` ORCID `iD` badge (`figures/orcid_id.pdf`), make its generation reproducible inside `build_tcsvt_assets.py`, wire clickable superscript ORCID badges via `\orcidicon` into `\author{...}` in both `main.tex` and `supplementary.tex`, recompile, and verify links/fonts/page counts (`FROZEN_DIFF_COUNT = 0`).
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/make_orcid_icon.py`, `paper/paper_tcsvt/scripts/build_tcsvt_assets.py`
  - `paper/paper_tcsvt/figures/orcid_id.pdf` (`1,728` B)
  - `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf`, `paper/paper_tcsvt/supplementary.tex`, `paper/paper_tcsvt/supplementary.pdf`
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Generated `orcid_id.pdf` (`18.00 x 18.00 pt`, `1,728` B) via `make_orcid_icon.py` using pure geometric vector paths (`Circle` + `PathPatch` cubic Beziers for `i`/`D`); `pdffonts.exe` confirmed **`0` fonts (`Type3 = 0`)**.
  - Re-ran `python -B paper/paper_tcsvt/scripts/build_tcsvt_assets.py --skip-drawio` (`7` figures + `21` tables), recompiled `main.tex` (`pdflatex` + `bibtex`) -> **`main.pdf` (`11` pp, `883,636` B)** and `supplementary.tex` -> **`supplementary.pdf` (`10` pp, `342,700` B)**.
  - Verified **`0` warnings**, **`0` overfull `> 2 pt`**, and **`Type3 = 0`** / 100% embedded fonts on both PDFs; PyMuPDF confirmed all 3 clickable `https://orcid.org/{0009-0000-9034-9027, 0000-0002-2503-4202, 0000-0002-1178-7422}` URI links on Page 1 of both PDFs; visually inspected 260-dpi Page 1 renders (`scratch/main_p01_orcid.png`, `scratch/supp_p01_orcid.png`) and 800-dpi badge render (`scratch/orcid_preview.png`).
  - Verified `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all PASS, `FROZEN_DIFF_COUNT = 0`, and confirmed the `Fig. 5` caption in both `main.tex` and `main.pdf` cleanly renders `(16/16, solid circles) snapping` without missing punctuation or spacing.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending co-author (`Diwei Su`, `Prof. Xiuxing Li`) sign-off before IEEE Graphics Checker / PDF eXpress verification and post-approval three-author Zenodo `v2.1` sync.
- **Next Gate / Action:** Share `paper/paper_tcsvt/main.pdf` and `paper/paper_tcsvt/supplementary.pdf` for co-author review.


## 204. Commit 14 — Pre-Submission Hardening Pass (`B1`–`B5` + 4 Acceptance Boosters)

- **Date:** 2026-12-18
- **Trigger / Objective:** Resolve all 5 pre-submission blocking checks (`B1`–`B5`) and integrate 4 acceptance-boosting clarifications (live worst-case admission envelope, physical mechanism of the 6 `M01` discordant cells, upfront GQA decoder scope/generalization hook, and §V/§VI/Table IX/Supp Table II tightening) on `exp/path-c-v3` without mutating any frozen artifact (`FROZEN_DIFF_COUNT = 0`).
- **Files Created or Modified:**
  - `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf` (`11` pp, `887,276` B)
  - `paper/paper_tcsvt/references_tcsvt.bib`
  - `paper/paper_tcsvt/scripts/build_tcsvt_assets.py`, `paper/paper_tcsvt/tables/tab5_c1_c4_transfer.tex`, `paper/paper_tcsvt/supp_tables/supp_tab_s2_provenance.tex`
  - `paper/paper_tcsvt/supplementary.pdf` (`10` pp, `341,084` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Inspected `path_c2_untargeted.zip` and `streaming_memory_model.py` replay transitions for the 6 McNemar discordant cells (`3-0.5b-f8-kv4000-all`, `500-0.5b-f8-kv4000-all`, `41-0.5b-f16-kv16000-all`, `500-0.5b-f16-kv16000-all`, `333-0.5b-f8-kv4000-all`, `113-0.5b-f8-kv4000-all`): 4 shift early long prompts ($Q\in[83,86]$) onto saturated KV under $t_{\max}$ collapse (`qa_decode` false win), while 2 pack uninterrupted $F=8$ chunks across $31{,}744$ so $\ell+q$ hits $P'=32{,}941 > P_0=32{,}768$ (`+15.64 MiB` spurious RoPE reallocation in `chunk_prefill`).
  - Inspected `path_c4_internvl.zip` (`manifest.json` `plan_sha256=634e019e...`, `attempt1.json` `deduped_param_bytes=1,876,386,176` for `1B` and `15,888,747,776` for `8B`, zero standalone HF `config.json` SHA-256) and recorded provenance cleanly in `supp_tab_s2_provenance.tex`.
  - Applied `B1`–`B5` and Boosters 1–4; re-ran `build_tcsvt_assets.py --skip-drawio` (preserving `fig1` and `fig2`–`fig5`/`supp_fig1`) and recompiled `main.tex` (`11` pp, `887,276` B) and `supplementary.tex` (`10` pp, `341,084` B) with **`0` LaTeX/BibTeX warnings**, **`0` overfull `> 2 pt`**, **`Type3 = 0`** / 100% embedded fonts, `0` floats after Conclusion (p. 10), `Hamim → Su → Li` bios on p. 11 (`6.48 in` Column 2 space below `[39]` minus `1.70 in` text = `4.78 in` excess whitespace, leaving `~2.3–2.6 in` margin after adding 3 future `1.25 in` portraits), all 3 clickable ORCID links per PDF, and visually inspected `main` pp. 8–11 + `supp` pp. 3, 9 (`FRAG-RESCUE*` confirmed on all 8 rows).
  - Verified `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all PASS, and `FROZEN_DIFF_COUNT = 0`.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pending co-author (`Diwei Su`, `Prof. Xiuxing Li`) sign-off, optional 3-portrait photo swap (`\begin{IEEEbiography}`), IEEE Graphics Checker / PDF eXpress pass, and post-approval three-author Zenodo `v2.1` sync before TCSVT upload.
- **Next Gate / Action:** Submit [main.pdf](file:///e:/Masters/Proj/Harmes/HERMES/paper/paper_tcsvt/main.pdf) and [supplementary.pdf](file:///e:/Masters/Proj/Harmes/HERMES/paper/paper_tcsvt/supplementary.pdf) for final co-author sign-off.


## 205. Update IEEE Acknowledgment AI Disclosure Wording

- **Date:** 2026-12-18
- **Trigger / Objective:** Update `\section*{Acknowledgment}` in `paper/paper_tcsvt/main.tex` to declare `ChatGPT and Gemini` (`simulated peer review checks`) per IEEE PSPB Section 8.2.1.B.10, recompile `main.pdf`, and verify all layout, font, and lock gates (`FROZEN_DIFF_COUNT = 0`; uncommitted pending explicit commit instruction).
- **Files Created or Modified:**
  - `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf` (`11` pp, `887,267` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Recompiled `main.tex` (`pdflatex` + `bibtex` + 2 `pdflatex` passes): **`11` pages**, **`887,267` B**, **`Type3 = 0`**, **`0` LaTeX/BibTeX warnings**, **`0` overfull `> 2 pt`**.
  - Visually inspected rendered Pages 10–11 (`scratch/main_p10_ack.png`, `scratch/main_p11_ack.png`): confirmed clean Acknowledgment text (`ChatGPT and Gemini`) on p. 10 and untouched bio/column layout on p. 11.
  - Verified `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all PASS, and `FROZEN_DIFF_COUNT = 0`.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Uncommitted locally on `exp/path-c-v3` awaiting user instruction to commit and push.
- **Next Gate / Action:** Commit and push `main.tex`, `main.pdf`, and docs when instructed, then share `main.pdf` + `supplementary.pdf` for co-author sign-off.


## 206. Quick Build Fix — Resolve Multi-Pass Cross-References in `supplementary.pdf`

- **Date:** 2026-12-18
- **Trigger / Objective:** Verify `FRAG-RESCUE*` in `supp_tab_c3_34runs.tex` and recompile `supplementary.tex` with 3 consecutive `pdflatex` passes preserving `.aux` to eliminate `??` cross-references without modifying `main.tex` or `main.pdf` (`FROZEN_DIFF_COUNT = 0`).
- **Files Created or Modified:**
  - `paper/paper_tcsvt/supplementary.pdf` (`10` pp, `342,739` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Confirmed `FRAG-RESCUE*` is printed verbatim on all 8 `in_abstain_res_above_cap` rows (`kv784-all` r1/r2, `kv50000-all` r1/r2) in `paper/paper_tcsvt/supp_tables/supp_tab_c3_34runs.tex`.
  - Compiled `supplementary.tex` across 3 consecutive `pdflatex` passes preserving `.aux` (so `longtable` and cross-page table labels resolve cleanly): **`10` pages**, **`342,739` B**, **`Type3 = 0`**, **`0` occurrences of `??`** in `supplementary.pdf` text extraction (`Table I`, `Table II`, `Tables III–IX`, `Fig. 1`, `Table X`–`Table XIV` all resolved), **`0` LaTeX warnings**, **`0` undefined references**, and **`0` overfull `> 2 pt`**.
  - Cleaned temporary `.aux`/`.log`/`.out` files and verified `build_tcsvt_lock.py --check`, `build_tcsvt_values.py --check`, and `FROZEN_DIFF_COUNT = 0`.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Both [main.pdf](file:///e:/Masters/Proj/Harmes/HERMES/paper/paper_tcsvt/main.pdf) (`11` pp) and [supplementary.pdf](file:///e:/Masters/Proj/Harmes/HERMES/paper/paper_tcsvt/supplementary.pdf) (`10` pp) are ready for final co-author sign-off.
- **Next Gate / Action:** Share both PDFs for co-author approval prior to IEEE Graphics Checker / PDF eXpress verification and portal upload.


## 207. Commit 15 — Part 1 Core Remediation (Math, Contracts, Build Bugs, Claim Tightening & BibTeX Hardening)

- **Date:** 2026-12-19
- **Trigger / Objective:** Apply all five Part 1 workblocks (bug fixes, parameterized math & Algorithm 1 contract, claim tightening & §III-B relocation, BibTeX upgrades & granular IEEE PSPB 8.2.1.B.10 disclosure, and 3-pass recompilation/verification) on `exp/path-c-v3` without GPU runs or figure redesigns (`FROZEN_DIFF_COUNT = 0`).
- **Files Created or Modified:**
  - `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf` (`11` pp, `904,486` B)
  - `paper/paper_tcsvt/supplementary.tex`, `paper/paper_tcsvt/supplementary.pdf` (`11` pp, `362,673` B)
  - `paper/paper_tcsvt/references_tcsvt.bib`
  - `paper/paper_tcsvt/scripts/build_tcsvt_assets.py` (and regenerated tables)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Inspected frozen `scripts/streaming_memory_model.py` (`x` pixel tensor held live across `vision_tower`, `projector_pool`, and `chunk_prefill`, freed upon exiting `chunk_prefill`), `scripts/path_c_memory_models.py`, `path_c_numbers_lock.json` (`7B` full-stack savings `14.7%/14.4%/11.0%/2.8%`; `capture x RoPE` peak interaction `-1.93 MiB`; `6` repeated C3 configs; `16K` `-22.4` to `-172.4` / `50K` `-141.8` to `-598.0` MiB `qa_decode` residuals), and `v1.0-experiments-frozen` SHA (`1db4bc1cdf92d41b7c4a4da5bbec9462107c8fdd`).
  - Rebuilt tables via `build_tcsvt_assets.py --skip-drawio`, preserved figure PDFs untouched, and compiled `main.tex` (3 passes + `bibtex`) and `supplementary.tex` (3 passes preserving `.aux`).
  - Verified **`main.pdf` (`11` pp, `904,486` B, `??=0`, `Type3=0`, `0` warnings, `0` overfull `> 2 pt`, `3` ORCID links, Abstract `197` words / `0` all-caps tokens, Page 11 Column 2 `248.0 pt` / `3.44 in` below Ref `[39]`, `125.2 pt` / `1.74 in` excess above the `1.70 in` bio text)** and **`supplementary.pdf` (`11` pp, `362,673` B, `??=0`, `Type3=0`, `0` warnings, `0` overfull `> 2 pt`, `3` ORCID links, `8` `FRAG-RESCUE*` rows in Table XII)**.
  - Verified `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all PASS, and `FROZEN_DIFF_COUNT = 0`.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Ready for Part 2 (CPU statistical/cluster analyses & figure rebuilds) and Part 3 (GPU follow-ups `G1`/`G2`) prior to final submission.
- **Next Gate / Action:** Proceed to Part 2 on `exp/path-c-v3`.


## 208. Commit 16 — Part 2A Zero-GPU CPU Analyses, Ledger Re-Joins & Micro-Slip Sweep

- **Date:** 2026-12-19
- **Trigger / Objective:** Complete Part 2A (Block 0 micro-slip sweep, Block 1 C1/C4 lean-vs-attr & C3 10-run signed errors, Block 2 4 decomposed C2 schedule ablations & 24-clip paired inference, Block 3 standalone FakeTensor sum, Block 4 exact StreamingBench TOST, `B*-1`/`B*` gaps, and 30 Clip-453 residuals) locally on `exp/path-c-v3` with zero GPU runs and zero figure redesigns (`FROZEN_DIFF_COUNT = 0`).
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/run_part2a_analyses.py` (new)
  - `paper/paper_tcsvt/scripts/build_tcsvt_assets.py` (and regenerated tables)
  - `paper/paper_tcsvt/references_tcsvt.bib` (`[36]` duplicate `Art. no.` removed, `[21]` `pages` -> `note = {Art. no. 104036}`)
  - `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf` (`11` pp, `905,598` B)
  - `paper/paper_tcsvt/supplementary.tex`, `paper/paper_tcsvt/supplementary.pdf` (`11` pp, `366,058` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - `build_tcsvt_assets.py --skip-drawio` (preserved figure PDFs via `git checkout -- paper/paper_tcsvt/figures/{fig2..5,supp_fig1,orcid_id}.pdf`) + 3-pass `pdflatex` + `bibtex` on `main.tex` and 3-pass `pdflatex` on `supplementary.tex` preserving `.aux`.
  - **`main.pdf` (`11` pp, `905,598` B):** `??=0`, `orcid=3`, `undef=0`, `warns=0`, `overfull>2pt=[]`, `Type3=0`, Abstract `194` words (`0` acronyms). Visually verified Page 11 (`p11_c16.png`) showing clean 2-column layout and all 3 unsplit bios (`Hamim → Su → Li`).
  - **`supplementary.pdf` (`11` pp, `366,058` B):** `??=0`, `orcid=3`, `undef=0`, `warns=0`, `overfull>2pt=[]`, `Type3=0`, `TABLE XII (CONTINUED) = True` matching `TABLE XII COMPLETE C2 UNSEEN-CLIP`, `FRAG-RESCUE* = 8`.
  - Verified `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all PASS, and `FROZEN_DIFF_COUNT = 0`.
  - Key Block 1–4 findings: `245-7b-f16-kv4000-all` lean-adj `+66.98` vs attr-adj `+66.71`; `iv3-245-8b-f16-kv4000-all` lean-adj `+35.55` vs attr-adj `+33.48`; C3 10 completed runs (`+11.74`, `-31.21`, `+26.59`, `+26.74`, `+26.75` MiB); C2 4 ablations (`aware` `65/72`, `saturated` `57/72`, `factual_reloc` `61/72`, `uniform_perm` `65/72` MaxAE `982.24`, `blind_end` `59/72`); 24-clip paired exact sign/perm `p=0.0625`, strat boot 95% CI `[79.17%, 93.75%]`, diff `[+2.08, +19.58] pp`; `88.33%` macro-recall; `51/72` (`70.83%`) per-subarm oracle majority; `283/350` early-EOS answers; FakeTensor standalone sum `502.49 s` (`275.01 + 227.49 s`); StreamingBench TOST `90% CI [-0.334, +1.056] pp` (PASS at `±1.50`/`±1.25 pp`).
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Pinned `transformers==4.45.0.dev0` CPU FakeTensor re-benchmark is queued for Part 3 AutoDL session (unavailable in local Windows env: `torch 2.12.0+cpu`, `transformers 5.10.2`).
  - Ready for Part 2B (figure redesigns/pagination polish) and Part 3 (GPU follow-ups).
- **Next Gate / Action:** Commit and push Commit 16 to `origin/exp/path-c-v3`.


## 209. Commit 17 — Part 2B Full 6-Figure Visual Overhaul, Page-11 Portrait Budget & Supp Reflow

- **Date:** 2026-12-19
- **Trigger / Objective:** Complete Part 2B (`P4-01`, `P4-02`, `P4-05`): rebuild all 6 figures at print scale (`Type3=0`, grayscale-distinct), sync captions verbatim, run an explicit 3-portrait (`72×90 pt`) Page-11 fit test, and eliminate the orphan final page in `supplementary.pdf` (`FROZEN_DIFF_COUNT = 0`, zero GPU runs).
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/gen_fig1_drawio.py` (new), `paper/paper_tcsvt/figures/fig1_lifecycle_overview.{drawio,pdf}`
  - `paper/paper_tcsvt/scripts/make_fig{2..5}.py`, `paper/paper_tcsvt/scripts/make_supp_fig1.py`, and their generated PDFs
  - `paper/paper_tcsvt/scripts/build_tcsvt_assets.py`, `paper/paper_tcsvt/supp_tables/supp_tab_c3_34runs.tex` (fixed `\footnotesize` missing backslash)
  - `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf` (`11` pp)
  - `paper/paper_tcsvt/supplementary.tex`, `paper/paper_tcsvt/supplementary.pdf` (`10` pp)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Per-figure `pymupdf` font/dimension audit (all `Type3 = 0`):
    - `fig1_lifecycle_overview`: `7.160×2.903 in`, ordinary text `>= 8.1 pt` (subscripts `7.07 pt`)
    - `fig2_stage_crossover_mitigations`: `7.160×2.750 in`, ordinary text `>= 7.6 pt` (mathtext subscripts `5.46–5.60 pt`)
    - `fig3_c2_generalization`: `7.160×2.750 in`, `min_pt=7.80`, `<7.5=[]`
    - `fig4_c3_oom_allocator`: `7.160×2.850 in`, `min_pt=7.80`, `<7.5=[]` (removed missing Arial `\u2297` glyph)
    - `fig5_c1_c4_runtime_arch`: `7.160×2.850 in`, `min_pt=7.60`, `<7.5=[]` (all 26 C1+C4 cells plotted)
    - `supp_fig1_hermes_preflight`: `3.500×2.750 in`, `min_pt=7.80`, `<7.5=[]`
  - Visual inspection of 250-dpi color + grayscale renders in scratch (`fig{1..5}_c17_*.png`, `supp_fig1_c17_*.png`, `main_p11_c17.png`, `supp_p10_c17_fix.png`); caught and fixed Table XIII `\footnotesize` missing backslash (`ootnotesize: False`).
  - Full 39-ref **3-portrait (`72×90 pt`) Page-11 fit test** on temporary `_portrait_test.tex`: `pages=11`, `col2_text_y=711.2 pt`, `col2_draw_y=724.4 pt`, `clearance=23.4 pt` (temp test files deleted).
  - **`main.pdf` (`11` pp, `??=0`, `orcid=3`, `undef=0`, `overfull>2pt=[]`, `Type3=0`)** and **`supplementary.pdf` (`10` pp balanced, Tables XIII–XV on p. 10, `??=0`, `orcid=3`, `undef=0`, `warns=0`, `overfull>2pt=[]`, `Type3=0`)**.
  - All 3 lock scripts (`lock_paper_numbers.py --check`, `build_tcsvt_lock.py --check`, `build_tcsvt_values.py --check`) PASS, `FROZEN_DIFF_COUNT = 0`.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Ready for **Part 3** (optional GPU follow-ups including pinned `4.45.0.dev0` CPU FakeTensor re-benchmark in AutoDL `gate0_venv`).
  - Minor LaTeX float note in `main.log` (`Text page 9 contains only floats`, `warns=2`, zero visual defect).
- **Next Gate / Action:** Commit and push Commit 17 to `origin/exp/path-c-v3`.


## 210. Commit 17b Hotfix — Restore `bibtex`, Unclip Fig. 5 Bottom Labels & Sync Table Footnotes

- **Date:** 2026-12-19
- **Trigger / Objective:** Resolve two Commit-17 regressions (missing `bibtex` pass replacing citations with `[?]`, clipped Fig. 5 bottom x-axis labels) plus tiny text syncs in Table IV, Table VII, and §VII-C Conclusion (`FROZEN_DIFF_COUNT = 0`).
- **Files Created or Modified:**
  - `paper/paper_tcsvt/scripts/make_fig5.py`, `paper/paper_tcsvt/figures/fig5_c1_c4_runtime_arch.pdf`
  - `paper/paper_tcsvt/scripts/build_tcsvt_assets.py`, `paper/paper_tcsvt/tables/tab2_calibration_mitigations.tex`, `paper/paper_tcsvt/tables/tab3_c2_generalization.tex`
  - `paper/paper_tcsvt/main.tex`, `paper/paper_tcsvt/main.pdf` (`11` pp, `838,798` B)
  - `docs/PROJECT_STATUS.md`, `docs/research_log.md`
- **Verified Commands & Results (`[VERIFIED]`):**
  - Rebuilt Fig. 5 (`7.160×2.850 in`, `min_pt=7.60`, `Type3=0`) with `bottom=0.245`, `labelpad=3`, and `Measured Peak (GiB)` at `y=0.058`; visually inspected `fig5_c17b.png` confirming zero bottom clipping.
  - Full `pdflatex → bibtex → pdflatex × 2` build on `main.tex`: **`main.pdf` (`11` pp, `838,798` B, `[?]=0`, `??=0`, `[39]=True`, `blg_warns=0`, `orcid=3`, `Type3=0`)**.
  - Full 39-ref **3-portrait (`72×90 pt`) Page-11 fit test**: **`pages=11`, `[39]=True`, `col2_text_y=713.4 pt`, `col2_draw_y=726.6 pt`, `clearance=21.2 pt`** (`>= 20 pt`).
  - `scripts/lock_paper_numbers.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check`, `paper/paper_tcsvt/scripts/build_tcsvt_values.py --check` all PASS, `FROZEN_DIFF_COUNT = 0`.
- **Open Hypotheses & Blockers (`[HYPOTHESIS]`):**
  - Ready for Part 3 optional GPU follow-ups (including pinned `transformers==4.45.0.dev0` CPU FakeTensor re-benchmark in AutoDL `gate0_venv`).
- **Next Gate / Action:** Commit and push Commit 17b to `origin/exp/path-c-v3`.

## 211. Antigravity conversation handoff (19 December 2026)

- Objective and files. Restore context from "Codex To Antigravity Migration" for Codex. Updated only docs/research_log.md and docs/PROJECT_STATUS.md in the repository. Kept the indexed transcript outside Git.
- [VERIFIED] Read-only Python SQLite queries for 16ffeb86-51ca-4ac8-b47a-7ff2bfbcf944 matched 51 user messages and 162 nonempty assistant messages to their source steps through step 4088. The transcript excludes tool traces and attachments.
- [VERIFIED] git rev-parse HEAD returned b136310561ddbf9b7c4126a5d8a3f54913bc30f7 on exp/path-c-v3. Get-FileHash on main.pdf and supplementary.pdf returned SHA-256 prefixes A27135D321A8478E and BCE97B7882C9F5F4, matching the [19 December review](https://app.notion.com/p/43a293c21861812cbf6bc781eb98fd88). git status --short showed five existing modified figure PDFs before this entry.
- [HYPOTHESIS] The review flags IV3 position counts, the forward return contract and interval labels for reconciliation. Timing effects remain confounded with prompt length.
- Next gate. Review those findings and the matched CPU baseline before any optional Part 3 GPU work. No experiments or manuscript changes in this handoff.

## 212. Step 3A, Commit 18 — 19 December 2026

- Objective. Correct the [pre-GPU audit](https://app.notion.com/p/43a293c21861812cbf6bc781eb98fd88) regressions and freeze the Part 3 protocol before measurement. See the [dated report](reports/2026-12-19%20Part%203%20protocol%20freeze.md).
- Files. In paper/paper_tcsvt, updated main and supplementary TeX/PDF, references_tcsvt.bib, scripts/build_tcsvt_assets.py and generated tables. Added five scripts/part3_*.py runners, docs/part3_preregistration.json and .sha256, notebooks/hermes-part3-run.ipynb and the dated report. Updated .gitattributes for LF-stable hashes, PROJECT_STATUS.md and this log.
- [VERIFIED] Called build_tcsvt_assets.write_tables only. Main pdflatex, bibtex, pdflatex twice and supplement pdflatex three times yielded 11 and 10 pages. PyMuPDF found zero unresolved markers and Type 3 fonts. No BibTeX warnings or LaTeX overflows. No figure was redrawn. Rebuilding the staged Git snapshot with original figures reproduced every rendered page.
- [VERIFIED] python scripts/lock_paper_numbers.py --check, python paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check and python paper/paper_tcsvt/scripts/build_tcsvt_values.py --check passed. git diff --cached --check passed. FROZEN_DIFF_COUNT = 0 relative to b136310 for the legacy paper, inference, evidence, results, streaming core and Path C workers.
- [VERIFIED] Ruff, Python compilation, all five --dry-run commands, notebook validation and eight cell syntax checks passed. Five disposable JSON/ZIP round trips passed. SHA-256 62c4e6ce3a9b4173b54abb287a0d0c8463e019b312c590962d4430b302ae8dcc. The eight calibrated CP minus VT pairs were +7.096435546875 and -8.7890625 MiB. Their shift was 15.885498046875 MiB. Full precision supersedes the approximate requested targets. Raw CP won both arms.
- [HYPOTHESIS] No local GPU execution or pinned benchmark. The IV3 intercept, allocator causes and measured timing changes await AutoDL. The five pre-existing figure PDF modifications were excluded.
- Next gate. Verify offline assets, run cell 2 on CPU, then proceed through G1–G3 and pause for G4 development inspection before held-out replay.

## 213. Commit 18b — Local archive revision parsing (2026-12-19)

- Objective. Fix the AutoDL gate0_venv provenance check for a locally installed pinned Transformers archive.
- Files. Updated scripts/part3_g1_timing_causality.py, its single script SHA in docs/part3_preregistration.json, the manifest SHA sidecar, and the two project logs.
- [VERIFIED] Mocked importlib.metadata tests passed for vcs_info, local ZIP, tar.gz, wheel and source archive URL. Wrong or missing revisions were rejected. Python compilation and the Part 3 CPU --dry-run passed.
- [VERIFIED] Manifest equality after replacing only the changed script checksum. New manifest SHA-256 0ae7eef55ddf313a65d7b6b8f4dd5a247bc7e6399d8835d40d8b2df9f9984958. All clip IDs, schedules and predictions match Commit 18. FROZEN_DIFF_COUNT = 0 for protected legacy and evidence files.
- [HYPOTHESIS] Actual AutoDL execution remains pending. The five pre-existing figure modifications and the two local transport files were excluded from the commit.
- Next gate. Use Commit 18b for the offline environment check and pinned CPU benchmark.

## 214. Commit 18c — Direct FP16 FakeTensor construction (2026-12-19)

- Objective. Resolve the reported PyTorch 2.10 swap_tensors weakref failure during FP16 module conversion.
- Files. Updated scripts/part3_30_faketensor_445.py, its single script SHA in docs/part3_preregistration.json, the manifest SHA sidecar, and both project logs.
- [VERIFIED] Local CPU PyTorch 2.12 and Transformers 5.10: isolated construction block passed with tiny Qwen2, SigLIP and projector modules under FakeTensorMode with weight initialization disabled. All parameters were FP16, all modules were in eval mode, and default dtype was restored on success and simulated constructor failure. An initial test with weight initialization enabled hit aten._local_scalar_dense; rerun matched the script's no-init behavior.
- [VERIFIED] Python compilation, CPU --dry-run, full manifest equality except the target script SHA, and absence of .half(), .bfloat16() or .to() calls in the script passed. Manifest SHA-256 7247fc39aa6342b8a1d8cafb4122958a023b3085090e975ba0cf0d447bdeb36d. FROZEN_DIFF_COUNT = 0. Clip IDs, schedules, predictions and committed PDFs match Commit 18b.
- [HYPOTHESIS] The actual pinned PyTorch 2.10 AutoDL run remains pending.
- Next gate. Use Commit 18c for the pinned CPU benchmark.

## 215. Commit 18c — G4 vision forward and prior receipt compatibility (2026-12-19)

- Objective. Correct the user-reported G4 development-trace forward keyword failure and retain the reported 123 completed G1–G3 receipts.
- Files. Updated scripts/part3_g4_modern_prospective.py, scripts/part3_g1_timing_causality.py, both preregistration checksum files, and both project logs.
- [VERIFIED] Four mocked vision tower signature/arm combinations passed; the trace records requested and actual hidden-state availability independently. The exact prior protocol SHA 7247fc39aa6342b8a1d8cafb4122958a023b3085090e975ba0cf0d447bdeb36d corresponds to c5f1a0f (prior Commit 18c).
- [VERIFIED] With disposable fixtures matching all original job IDs, main resume and bundle reused 72 G1, 35 G2 and 16 G3 prior-protocol receipts byte-for-byte. CPU/G4 rejected prior-protocol fixtures. Actual remote receipt files were not accessed.
- [VERIFIED] Python compilation and both CPU --dry-run commands passed. Regenerated design equality after excluding scripts; exactly G1 and G4 script digests differ. New manifest SHA-256 464215e76f6d531904813485c57008ed778cbc2ba26b9954f10b65aba8cc1e58. All scientific design fields and committed PDFs match the prior commit. FROZEN_DIFF_COUNT = 0.
- [HYPOTHESIS] Actual AutoDL G4 execution and bundling of the reported GPU receipts remain to be verified. Failed G4 launch markers and the older-protocol CPU receipt, if present, require separate handling under the existing retry and checksum rules.
- Next gate. Resume G4 development on the amended protocol; retain G1–G3 receipts and inspect G4 traces before held-out replay.

## 216. Commit 18d — Single FakeTensor timing pass and GPU receipt compatibility (2026-12-21)

- Objective. Shorten the pinned CPU FakeTensor benchmark by removing redundant uncached evaluation and retain all completed GPU evidence.
- Files. Updated scripts/part3_30_faketensor_445.py, scripts/part3_g1_timing_causality.py, both preregistration checksum files, and both project logs.
- [VERIFIED] Before editing, the manifest SHA-256 464215e76f6d531904813485c57008ed778cbc2ba26b9954f10b65aba8cc1e58 matched dev-1b-4-native.json and all 140 G4 receipts. All 72 G1, 35 G2 and 16 G3 receipts matched 7247fc39aa6342b8a1d8cafb4122958a023b3085090e975ba0cf0d447bdeb36d. The four original GPU ZIP hashes match sha256_gpu.json.
- [VERIFIED] Mocked benchmark confirmed analytical evaluation calls 413 (5 calibration + 408 evaluation) and FakeTensor calls 107 (5 calibration + 102 evaluation), plus one unchanged cold subprocess per method. All 102 fake warm_s triplets reuse their sole uncached batch time. The analytical three repeats and 1000 hot lookups are retained. The additional warm_repeats field makes the timing amendment explicit.
- [VERIFIED] Resume and bundle checks on temporary copies accepted all 263 actual GPU receipts byte-for-byte and verified the existing ZIPs. G4 dev_hash accepts the prior protocol while preserving the original receipt digest and approval gate. CPU permits only the amended protocol. Source archive bytes were unchanged.
- [VERIFIED] Compilation and both CPU dry runs passed. Regenerated design equality after excluding scripts, with exactly the CPU and G1 script SHA changes. Manifest SHA-256 ca9b4141c93658a48d09a629bab8cbe287cab3666591ce25e6c0d15e841a4b2e. FROZEN_DIFF_COUNT = 0. All scientific design fields and PDFs are unchanged.
- [HYPOTHESIS] Actual pinned CPU runtime and timing gains remain unmeasured. The original manifest timing description is preserved as requested; this entry and the warm_repeats field record the amended measurement procedure.
- Next gate. Run the CPU benchmark with Commit 18d, then verify the combined evidence package using the completed GPU receipts.

## 217. Commit 19 — Part 3 archive verification, lock and audit dossier (2026-12-21)

- Objective. Verify all Part 3 evidence and lock the measured CPU/GPU outcomes before any manuscript edits.
- Files. Added the five final ZIPs and sha256.json under evidence/archives/part3_2026_12, paper/paper_tcsvt/scripts/build_part3_lock.py, paper/paper_tcsvt/part3_numbers_lock.json, docs/reports/2026-12-21_part3_full_audit.md; updated both project logs. Removed obsolete sha256_gpu.json after verifying full archive coverage. The new evidence is included so a clean checkout can reproduce the lock.
- [VERIFIED] Outer SHA-256, CRC of 276 members, and 271 internal payload SHA-256 matches passed; bad = 0. The 264 receipts parse with correct IDs and provenance. Git show confirmed all three historical protocol digests (c5f1a0f, 856c6d2, 53c836b).
- [VERIFIED] 3.0 pinned CPU: analytical cal 95/102, MedAE 9.03 MiB; fake cal 73/102, MedAE 132.72 MiB; analytical and fake batch 0.08196 s and 9574.89 s. G1 order flip 8/8, fixed-Q predicted flip 0/8 despite 0.04248 MiB gap contrast. Saturated null 7/7 observed with one guard, fixed-Q null 8/8. G2 allocated/status parity 10/10 and reserved parity 6/6 observable, 4 rescues over hook modes (2 distinct configurations). G3 15/16 ok, stage N/A, 9.33 MiB MedAE/512.31 MaxAE. G4 12/12 dev and 128/128 held out, 13a+9.125 MiB dev decomposition, full cal 120/128 and 84.79 MiB MedAE, cache-only 128/128 and 178.91 MiB MedAE. Combined cos_cached guards: 3 Path C + 2 Part 3.
- [VERIFIED] python -B paper/paper_tcsvt/scripts/build_part3_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check and python -B scripts/lock_paper_numbers.py --check all passed. FROZEN_DIFF_COUNT = 0 for staged changes to frozen inputs. Five pre-existing locally modified figure PDFs excluded.
- [HYPOTHESIS] Fixed-Q handoff unsupported on these observations. Modern 50K prefill underprediction reaches 505.44/696.41 MiB for 7B/8B; a k-dependent missing allocation term remains a hypothesis, not a fitted revision. The eight 1B/16K/all full-model stage misses require reporting.
- Next gate. Reconcile text and figures against the [full dossier](reports/2026-12-21_part3_full_audit.md) in Step 3C; no manuscript changes in Commit 19.

## 218. Commit 20 — Part 3 tables, macros and IEEE TCSVT figures (2026-12-21)

- Objective. Step 3C-1 integrates the verified Part 3 lock into deterministic manuscript assets and closes the figure visual audit while freezing manuscript source and existing PDFs.
- Files. Updated build_tcsvt_values.py, study_values_tcsvt.tex, build_tcsvt_assets.py, added build_part3_tables.py and the five new table fragments. Rebuilt the six main/supplementary figures via make_fig1.py through make_fig5.py, make_supp_fig1.py and tcsvt_plot_style.py. Updated both project logs and added the [dated QA report](reports/2026-12-21_commit20_figure_audit.md).
- [VERIFIED] The original 13,538-byte canonical macro prefix matches HEAD exactly. 133 PartThree macros appended. Temporary write_tables execution regenerated all five new fragments byte-for-byte; isolated IEEEtran harness compiled in eight pages without overflows, warnings or unresolved markers.
- [VERIFIED] All 12 final 250-dpi color/grayscale previews inspected and removed. PyMuPDF audits confirm 7.16 in / 3.50 in widths, 9 pt minimum ordinary text, embedded Arial TrueType, Type3 = 0 and zero outside-page text for all six PDFs. All collision audits and applicable panel alignment checks passed.
- [VERIFIED] Temporary main and supplementary full builds gave 11/10 pages, zero unresolved markers and Type 3 fonts, zero overfull boxes and LaTeX warnings, and minimum effective Arial spans 8.257/8.615 pt. Main resolved reference [39] and BibTeX had zero warnings.
- [VERIFIED] All four lock checks passed. FROZEN_DIFF_COUNT = 0 for the protected baseline and inputs. Local pre-existing ORCID PDF modification and transport bundles were excluded.
- [HYPOTHESIS] Modern residuals remain open. Figure 5 now uses panel (b) for prospective G4; all 26 retrospective C1/C4 pairs remain in panel (a) without measured-value jitter. Frozen captions are scheduled for reconciliation in Step 3C-2.
- Next gate. Integrate the new macros and tables, reconcile text and captions, and rebuild the submission PDFs in Step 3C-2.

## 219. Commit 21 — Part 3 manuscript integration and 11-page lock (2026-12-21)

- Objective. Integrate the locked Part 3 findings, captions, macro-driven main tables, and full supplementary audit without touching the frozen scientific inputs. Close the 11-page main-paper and three-portrait gates.
- Files. Updated paper/paper_tcsvt/main.tex and supplementary.tex and rebuilt both PDFs. Updated build_tcsvt_assets.py and five formatting-only table fragments (main C3 and C1/C4; supplementary provenance, paired StreamingBench, and C3 ledger); updated both project logs. The 133 generated PartThree macros and all locks stay unchanged. Added 15 manuscript-local display definitions derived from the immutable Part 3 lock for precision, percentages, strata, and guard accounting absent from the generated macros. No citation key or bibliography file changed.
- [VERIFIED] Main text includes matched pinned CPU raw/calibrated outcomes, 843/116,820/327,149 times speedups and 3/1 uncached timing repeats; G1 +26.399 MiB prompt-order handoffs and the fixed-Q +0.04248 MiB gap with zero handoffs; G2 instrumented parity, rescues and fragmentation; G3 peak-only probe limitation; locked G4 developmental traces, prospective ablations, eight stage misses and 505--696 MiB 50K residuals. Combined live guard accounting is 3 Path C + 2 Part 3. Historical provenance totals 19 verified artifacts (13 prior ZIPs, one prior notebook, five Part 3 ZIPs).
- [VERIFIED] Full pdflatex -> bibtex -> pdflatex x2 for both manuscripts compiled against the committed ORCID graphic. Main PDF 11 pages / 738,850 bytes, supplement 18 pages / 399,013 bytes. Main/supp table counts 11/35, figure counts 5/1, references 39/6. Both have zero unresolved citations and references, zero BibTeX or LaTeX warnings, 0.00 pt max overfull, zero Type 3 fonts, three clickable ORCID URIs ending 9027 / 4202 / 7422. Main abstract is 176 words with zero acronyms, citations, footnotes or equations. All captions are on the requested side of the rendered content. Conclusion is page 10, zero subsequent floats.
- [VERIFIED] The portrait test used the final main.bbl, three 72x90 pt placeholders, all 39 references, all authors on page 11 and [39] present. Right-column text bottom 609.12 pt, portrait graphic bottom 620.11 pt, clearance 127.69 pt from the 747.8 pt body boundary (threshold 20 pt). The placeholder test files were temporary.
- [VERIFIED] Main page 3 Eq. (2) spacing corrected by allowing breaks between complete numbered stage equations and ragged-bottom formatting. All 11 main pages and all 18 supplementary pages rendered and inspected at 130 dpi, including the final changed C3 page after formatting and the portrait test. S3 paired-method text fills both columns of page 5; C2 ledger continuation precedes C3 Table XIII on page 10. No nearly empty trailing supplementary page. Part 3 Section S5 spans pages 12--18.
- [VERIFIED] All 12 explicit cross-reference occurrences resolve to the intended compiled supplementary destinations: Tables I--II page 2 (geometry and notation, twice); Table V page 6 (32 GiB sweep); Fig. 1 page 3 (preflight); S1 page 1; S3 page 3 (twice); S2--S5 pages 2, 3, 8, 12 (twice); S3--S4 pages 3, 8; S5 page 12 (twice). No shifted/stale labels. Supplement part 3 tables XVI--XXXV include provenance, CPU/G1--G3 and G4 (20 tables including provenance).
- [VERIFIED] python -B paper/paper_tcsvt/scripts/build_part3_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check and python -B scripts/lock_paper_numbers.py --check pass. Staged frozen diff count is zero before commit; the legacy baseline, archives, predictor code and hashes are unchanged.
- [HYPOTHESIS] Fixed-Q timing does not establish a causal handoff on these tests. Remaining modern prefill residual trend is descriptive; no new correction is fitted. The prior uncommitted ORCID PDF and transport files are excluded.
- Next gate. Co-author review of the 11-page manuscript and supplemental dossier, then submission approval. No submission has been made.

## 220. Commit 22 — Post-integration forensic audit (2026-12-21)

- Objective. Correct all documented Commit 21 manuscript and supplementary forensic findings, preserve locked evidence and the 11-page main draft.
- Files. Updated main.tex, supplementary.tex, references_tcsvt.bib, build_tcsvt_assets.py, build_part3_tables.py, build_tcsvt_values.py and study_values_tcsvt.tex (four additive G1 exact-p macros). Regenerated 12 edited table fragments plus Fig. 1/2/4 via the corresponding make_fig scripts and rebuilt both manuscript PDFs. Updated both project logs. All 26 table fragments regenerate byte-for-byte.
- [VERIFIED] Pinned 4.45.0.dev0 FakeTensor raw/calibrated results are 86/102 and 73/102 with 45.29/132.72 MiB MedAE, 91.85 s warm median versus 0.281 ms analytical. Main Table VI sweep/extra values agree with the locked raw 16/16, 13/14 and cal 16/16, 10/14 outcomes. The unpinned 5.10.2 diagnostic remains in Supplementary S3, Table X. Table II now lists all five Part 3 gates (264 receipts).
- [VERIFIED] Independently enumerated all 256 sign flips for each G1 primary contrast and evaluated the exact two-sided binomial sign test. Both tests give 0.0078125 for both eight-clip primary contrasts, matching the frozen lock (Bonferroni alpha=0.025). The constant-Q gap changes +0.04248 MiB versus +15.88550 MiB predicted, with no measured handoffs. G2 parity rows distinguish zero instrumentation perturbation from 57.81/1,510 MiB allocator spans and 2/5 distinct rescue configurations. G3's probe is one synthetic visual prefill with the largest reachable incoming tuple. The full-session guard count is six (one frozen + three Path C + two Part 3), whereas the existing combined lock counts five for Path C and Part 3 only. The C4 10a estimate is extended by 3a+9.125 MiB in the locked G4 development traces.
- [VERIFIED] PyMuPDF and nature-figure text/collision audits on Figs. 1/2/4 passed. All widths 7.16 in, heights 3.02/3.07/2.82 in and minimum text incl. scripts 8.05/9.00/9.00 pt; Type3=0, outside-page text=0, literal underscore count Fig. 1=0, 0 collision failures/warnings. Figure 2 staggered tick and Figure 4 callout in a grid-free lower-right region are visible in final PDF. Visual inspection covers the nine requested main pages, historical supplementary Table X and requested S5/guard/refs pages, plus 250-dpi figure images and Page-11 portrait test.
- [VERIFIED] Final full pdflatex -> bibtex -> pdflatex x2 builds: main 11 pages (747,909 B), supplement 18 pages (391,584 B). Tables/figures/references 11/5/39 main, 31/1/6 supplement. Both compile with zero [?], ??, LaTeX/BibTeX warnings, Type3 and maximum overfull 0.00 pt; 3 ORCID URIs 9027, 4202, 7422 each. Main abstract 176 words, 0 acronyms/citations/footnotes/equations. Conclusion p. 10 has zero subsequent floats. All table caption/header and figure-caption positions checked. No missing audited minus signs, no tag tag, four literal --check in output. Ref. 28 includes pp. 16344--16359 and closing quote, Ref. 24 URL agrees with PMLR, Ref. 11 correct Dispider and Ref. 36 article number. The supplementary Qwen2 entry is A. Yang et al.
- [VERIFIED] Three 72x90 pt portrait placeholders all on page 11, final full 39-reference BBL, right text y=649.69 pt, right portrait y=660.67 pt, body-boundary clearance=87.13 pt (>=20). The two main starred aggregate configurations represent all four author-designated paired trials; supplementary Table XIII has eight marked arm rows.
- [VERIFIED] Supplementary references are strictly final p. 18 with zero tables afterward. G4 seven groups consolidated to three tables retaining all 126 stratified rows; table numbers XXVII--XXIX, misses XXX and residuals XXXI (all on pp. 15--17). Minimum numeric intercolumn gaps in XXX and XXXI are 18.54/17.93 pt. Both explicitly use prediction minus measurement, opposite to XIV. The final dedicated references page offsets the removed duplicate prose, retaining 18 total pages.
- [VERIFIED] All 14 explicit main-to-supplement cross-reference occurrences resolve: Table V p. 6, Table X p. 7 (historical cross-version diagnostic), Tables I--II p. 2 (twice), Fig. 1 p. 3, S1 p. 1, S3 p. 3 (three occurrences), S2--S5 pp. 2/3/8/11 (twice), S3--S4 pp. 3/8, S5 p. 11 (twice). Within S5 the compiled table labels XVI--XXXI are sequential. All four lock scripts --check pass; FROZEN_DIFF_COUNT = 0. Temporary PNGs and portrait files removed. The pre-existing ORCID asset edit and transport files remain outside this commit.
- [HYPOTHESIS] G4 prefill residual mechanism remains unresolved; preserve the immutable protocol and the prospective predictions. Next gate: co-author review and submission approval.

## 221. Commit 23 — Final micro-typography and PDF coordinate audit (2026-12-21)

- Objective. Close the reported typography and placement findings while preserving the frozen numerical evidence and all figures.
- Files. Updated main.tex, supplementary.tex, build_tcsvt_assets.py, build_part3_tables.py, four main and two supplementary table fragments, both manuscript PDFs and both project logs. Capitalized Exact Parity, grouped thousands in six requested table values, standardized the 1/3/2 guard accounting, anchored the two S5 opening tables, and made CPU Wilson intervals indivisible. The existing reference spelling Dispider and other correct labels were verified directly.
- [VERIFIED] All 26 generated table fragments match fresh regeneration byte-for-byte and their numeric token sequences match Commit 22 after removing thousands separators. Fig. 1 caption, Table I FakeTensor label, Table VI Lifetime (global 37.06), Table VII Ours (Frozen Cal.), Table X DynamicCache closing parenthesis and Table VIII two literal stars render intact. Bibliography has zero cache cache, in in or tag tag repeats. Both PDFs contain zero reported malformed strings. PyMuPDF extracts U+2212 minus glyphs for all five requested values, including all three supplementary prose values on page 5.
- [VERIFIED] Isolated pdflatex -> bibtex -> pdflatex x2 (one additional main pass to settle labels): main 11 pages (747,910 B), supplement 18 pages (391,570 B). Both final logs show zero LaTeX/BibTeX warnings and maximum overfull 0.00 pt; Type3=0, unresolved citations/references=0, 3 ORCID links each. All 39/6 references and 5/1 figures resolve. Three 72x90 pt portrait placeholders fit on page 11 with 87.13 pt clearance against the IEEE body bottom.
- [VERIFIED] PyMuPDF compared title text bounding boxes with first actual table header-row text or Receipt header (tracebacks XXI/XXV). Every caption's final title line bottom is strictly above its header y0. Minimum blank gap main 6.85 pt, supplement 7.69 pt. Coordinates below are caption title y0/header y0 in PDF points, by table number.
  - main: I 306.03/321.84, II 67.36/83.16, III 66.95/83.48, IV 330.32/354.28, V 67.36/83.32, VI 446.37/471.86, VII 292.82/317.91, VIII 67.18/83.56, IX 67.36/82.18, X 225.34/249.53, XI 353.20/368.02.
  - supplementary: I 67.36/89.25, II 201.08/222.70, III 67.36/96.91, IV 67.36/98.05, V 66.95/97.96, VI 266.85/297.45, VII 449.60/471.33, VIII 593.94/615.83, IX 67.18/98.66, X 247.76/269.39, XI 67.36/88.77, XII 502.74/528.85, XIII 67.36/97.70, XIV 381.54/420.51, XV 630.02/651.71, XVI 212.27/232.85, XVII 436.11/456.68, XVIII 67.36/87.94, XIX 275.13/295.71, XX 473.66/494.24, XXI 67.36/83.02, XXII 276.97/298.86, XXIII 428.99/450.88, XXIV 67.36/87.94, XXV 265.89/281.55, XXVI 451.59/473.32, XXVII 67.36/88.93, XXVIII 67.36/87.94, XXIX 67.36/87.94, XXX 425.30/447.18, XXXI 561.38/583.10.
- [VERIFIED] S5 heading y0=56.90 precedes XVI (title y0=212.27) and XVII (436.11) on page 11. XXI title y0=67.36 precedes Receipt: 492-saturated20 y0=83.02. In XXIII, all 15 unwrapped guard IDs have one right-aligned Sin max ULP zero on the same row; the longest requested ID is fully visible. XXVI dev-8b-16-native Returned=no, XXX test-328-1b-16000-all exact, and every single-component + prefix occurs 21 times across XXVII--XXIX. Visually inspected seven requested rendered PNGs, including Table VI at 216 dpi, and removed them after inspection.
- [VERIFIED] python -B paper/paper_tcsvt/scripts/build_part3_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check and python -B scripts/lock_paper_numbers.py --check PASS. FROZEN_DIFF_COUNT = 0. The pre-existing local ORCID edit and transport files remain outside this commit; isolated builds used the tracked ORCID asset.
- [HYPOTHESIS] G4 modern prefill residual mechanism remains unresolved. Next gate: co-author review and submission approval.

## 222. Commit 24 — Q1 pre-submission scientific framing and typography (2026-12-21)

- Objective. Address final scientific framing, terminology, and micro-typography findings in the 11-page manuscript and the supplementary evidence dossier.
- Files. Updated main.tex, build_tcsvt_assets.py, five main table fragments (related work, study matrix, notation, ablations, modern transfer), expanded supplementary notation table, both PDF outputs and both project logs. The Table VI label displays the locked 37.06 MiB offset rounded to 37.1, and supplementary Table II displays the requested 1.60/5.99 MiB approximate conversion of the former rounded decimal MB values. All 26 table fragments regenerate byte-for-byte; numeric sequences differ only in those expressly requested display conversions.
- [VERIFIED] G1 constant-Q paired gaps are +0.04248046875 MiB versus +15.885498046875 MiB predicted, with 0/8 measured stage handoffs. Both eight-pair contrasts have population SD=0; exact two-sided sign and sign-permutation p=0.0078125 in each. Clarified the earlier +15.64 MiB modeled jump and the observed non-stacking interpretation under shared J=1. No new causal mechanism was fitted.
- [VERIFIED] Read the locked G4 ablations and preregistered component predictions: cache-only 128/128 overall, 96/96 all-arm, calibrated all-arm MaxAE 540.29437 MiB vs. full 696.41229 MiB, native cache-only MedAE 2,399.30849 MiB. The f=16 vision extension is 3*32.03125+9.125=105.21875 MiB. The eight full-model misses remain 1B/16K/all; static RoPE and omitted vision terms explain apparent cancellation descriptively. C3 pool-cap comparison gives 12/12 flagged runs OOM, six matched pairs, no false alarms (100% precision in these trials). CPU cold/batch/warm analytical vs. FakeTensor values are printed alongside speedups from the lock. Removed internal commit label from the main paper, introduced tracks by scientific roles, standardized VLLM terminology, and clarified signed decode-minus-prefill contrast.
- [VERIFIED] Isolated pdflatex -> bibtex -> pdflatex x2 on both papers, main 11 pages (749,869 B), supplement 18 pages (391,572 B), 11/31 tables, 5/1 figures, 39/6 references, three ORCID links each, zero warning/overfull/Type3/unresolved counts. Three 72x90 pt portrait placeholders fit on page 11; clearance against body boundary 51.26 pt. Table III caption x1=500.25 pt vs. right text margin x=563.04 pt (62.79 pt clearance). All 42 actual caption-title/header coordinates pass; minimum title-bottom/header gaps 6.85/7.69 pt. Supplement references strictly final page 18.
- [VERIFIED] Rendered and visually inspected main pages 2, 4, 6, 7, 8, 9, 11; supplement pages 2, 10, 11, 13, 14, 17; and portrait test page 11. Confirmed parentheses, exact labels, Wilson brackets, both exact paired p-value fractions, all 15 Sin max ULP zeros, full run IDs, returned=no, plus prefixes, and real U+2212 signs. Temporary PNGs removed. No malformed strings, duplicate bibliography words, or Commit 18d in main. MLLMs has zero occurrences in manuscript prose/headings and exactly one in the accurately reproduced published StreamingBench reference title (preserved to maintain citation fidelity; [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11463959/metrics)). Supplementary S5 closing parenthesis and existing ledger lines checked in the compiled PDF; Commit 18d appears only in Table XVI.
- [VERIFIED] python -B paper/paper_tcsvt/scripts/build_part3_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check and python -B scripts/lock_paper_numbers.py --check PASS. FROZEN_DIFF_COUNT = 0. Tracked figures and numerical locks are identical; pre-existing local ORCID alteration and archive transport files excluded.
- [HYPOTHESIS] Remaining modern prefill residual mechanism is unresolved; the compensating-error interpretation is evidence-bounded. Next gate: co-author review and submission approval.

## 223. Commit 25 — Four-audit zero-GPU CPU closure (2026-12-22)

- Objective. Complete requested post-submission-readiness CPU sensitivities, baseline comparisons, supplementary ledger extraction and rounding audit before any manuscript revisions.
- Files. Created paper/paper_tcsvt/scripts/build_audit_closure.py, paper/paper_tcsvt/audit_closure_lock.json and docs/reports/2026-12-22_four_audit_cpu_closure.md. Updated both project logs. The lock contains the complete per-cell numerical evidence; report renders deterministic summary tables. The historical local runtime observation is stored separately and validated algebraically by --check; it is not remeasured on each verification.
- [VERIFIED] Replayed C2 frozen model and all five schedule variants with Gamma enabled and suppressed for J=1. Aware 65/72 -> 67/72, end collapse 59/72 -> 63/72, uniform 65/72 -> 64/72, relocation 61/72 -> 63/72, saturated 57/72 unchanged. Fixed low-margin membership 23/30 -> 25/30; recomputed 24/29. Paired exact sign/permutation p 0.0625 -> 0.25 and McNemar 0.03125 -> 0.125. 24-clip duration-stratified and unstratified bootstrap intervals recorded. Exact rotary arithmetic gives 15.646240 MiB C2 collapse and 15.885498 MiB G1; observed G1 difference 44,544 B = 0.04248046875 MiB, equivalent to 174 table rows, while archived table shapes differ by 369 rows. The exact measured persistent-delta attribution is unsupported. C2 uniform outlier clip 158 traced to shortened visual chunk and 1,072,512,000-byte logit term reduction; 982.234863 MiB with full-precision reference versus 982.235254 with archived rounded measurement.
- [VERIFIED] G4 1,536 original predictions verified against 128 held-out receipts; full-minus-vision 128/128 vs full 120/128, full-minus-cache 79/128. All requested combinations and raw/cal metrics by model/arm stored. Scalar W+κB and +visual-logits peak MedAE 985.74/567.19 MiB. Full 15/16 distinct configurations, cache-only 16/16. All eight full-model VT/CP miss decompositions and 16K mask terms recorded. Actual MaxAE identity audit: 21 strata × 6 variants = 126 comparisons, 62 exact identities, all with zero-offset InternVL3 calibrated maxima.
- [VERIFIED] C2 0.5B 49/56 stage hits and 7B 16/16; distinct predicted peaks by subarm, all seven measured runner-up gaps and all four baseline margin-bin tables extracted. LOCO overall 3.7156 MiB and unsaturated frozen-cal 3.7177 MiB both round to 3.72; unsaturated LOCO is 2.0969 MiB. Full-precision vs individually rounded inputs account for the hundredth discrepancies.
- [VERIFIED] C3 pool/default 6 flagged OOM, 0 false alarms, 10 abstained OOM, 1 abstained OK; expandable 6/0/2/9. Usable/default 12/0/4/1, expandable 8/4/0/5. All allocator/capacity/predictor 2x2 tables at pair and distinct-config levels, G3 overlap, requested scalar and historical prefix-inclusive sensitivity computed. Schedule-free model envelope bounds original analytical stages on the audited schedules, but covers only 61/72 measured C2 peaks (calibrated), so empirical safety is unvalidated. StreamingBench 498 clips/2,495 questions (493 five-question and 5 six-question clips), absent IDs 316/332. Exact archived prompt lengths for 175 questions across 35 clips; complete tokenizer artifact absent from immutable inputs.
- [VERIFIED] Anchor regression constant features make extrapolation unidentifiable; independent OLS/ridge stagewise C2 hits 22/72 each, 102-cell hits 33/102 each. Local exact 30-cell CPU batches measured with seven repeats, historical FakeTensor 502.4935 s, local median 0.0084421 s and descriptive ratio 59,522.33x. Historical exact CPU identity unavailable; hardware matching not established.
- [VERIFIED] Extracted 16 sweep raw predictions/offsets, 72 C2 margins, 26 author-designated stages (7/10 and 14/16), frozen cos_cached traceback/completion, exact pinned fake offsets and environment, 276 CRC/271 internal SHA-256/264 receipt totals, exact CPU timings/ratios, 5 anchor arms and 69.84883466% ordered logits attribution, 11.70878077 GiB pruning source, all G1 schedules/winners/null/EOS and wall-clock details. C4 and G4 prefix 14, OneVision 13; G4 resolved config/snapshot SHA records verified. Historical C4 archive lacks resolved revision/config digests. All requested rounding source pairs reconciled, including distinct C4 vs G4 long-context residuals.
- [VERIFIED] python -B paper/paper_tcsvt/scripts/build_audit_closure.py --check plus python -B paper/paper_tcsvt/scripts/build_part3_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check and python -B scripts/lock_paper_numbers.py --check PASS. FROZEN_DIFF_COUNT = 0. No GPU runs, no manuscript/PDF/old-lock/figure/frozen archive changes. Pre-existing local ORCID asset edit and transport files excluded.
- [HYPOTHESIS] Post-hoc Gamma and factorial results need interpretive review; residual mechanism and safe headroom remain open. Next action: inspect the closure report and update supplementary material in Commit 26, main manuscript in Commit 27.

## 224. Commit 26 — Complete supplementary overhaul (2026-12-22)

- Objective. Integrate all Commit 25 CPU audit closure findings, explicit modern equations and supplementary ledger completeness without modifying the main manuscript, existing evidence or locks.
- Files. Updated supplementary.tex, supplementary.pdf, build_tcsvt_values.py, build_tcsvt_assets.py, build_part3_tables.py, study_values_tcsvt.tex, 15 existing supplementary fragments and new supp_tab_s4_closure.tex. Appended 599 Audit macros to the Git-normalized 20,414-byte pre-Commit-26 prefix. Existing SigLIP bibliography entry used as supplementary reference [7]. No reference metadata edits. All 27 table fragments regenerate byte-identically; all main table fragments preserve Commit 25 bytes.
- [VERIFIED] S1 equations S6--S9 give dynamic RoPE max(18qd_h, 4qd_h+workspace), 2Vn modern logits, eventwise cache overlap corrections (retained r at compaction), InternViT 10a C4 and 13a+9.125 MiB trace decomposition, and distinct h_p projector grid. The locked G4 predictor uses the preregistered 13a+18.90 MiB, never refitted to the trace. Prefix p_0 is 13 OneVision, 14 InternVL3. C2 collapse exact 15.646240234 MiB (15.65 by nearest rounding, earlier displayed 15.64); G1 predicted 15.885498047 vs measured 0.042480469 MiB, 174-row arithmetic equivalent vs 369 observed capacity rows. The measured gap is not an identified exact persistent delta.
- [VERIFIED] CPU-only EOS check: cloned the frozen stage_bytes function in memory, changed the 16-step loop to executed non-EOS token counts from successful C2 lean receipts, and compared raw six-stage maxima on all 72 cells. Terminal EOS 151645; zero QD and overall peak changes on both scales. Stable-capacity 13-step slope bound 0.351501/1.602386 MiB (approximately 0.35/1.60); if 3 tokens include EOS and only two forwards execute, 14-step bound 0.378540/1.725647 MiB. G1 forces 16 forwards; ordinary replays stop before EOS decode.
- [VERIFIED] Page-1 AI disclosure, full pinned commit and G4 snapshot/config digests, modified-VRAM cloud SKU and operator-reported control provenance, five anchor arm residual arrays, 69.8% ordered anchor share, 11.71 GiB pruning source, 175/2,495 exact archived token lengths and local 30-cell timing 0.0084421 s (59,522x descriptive cross-run ratio, historical host unknown) are included. C4 historical resolved snapshot/config hashes remain unavailable. G4 Requested means native-arm intent, with the keyword passed only when supported by the signature; Returned reflects actual output.
- [VERIFIED] Extracted and regenerated 16 raw/offset sweep values, 72 rendered exact C2 margins, 26 author-designated stages (21 hits), 15 G3 original lean-based probe/analytical AEs and all 8x8 G4 rendered miss fields. All 15 Sin max ULP zeros align with unwrapped IDs; G4 panel retains 126 rows and 21 of each + single-component label. C3 confusion table has 32 pair/distinct rows for four predictors across both ceilings/allocators. CPU stratification uses original full-precision lean measurements before rounding (66.86, 49.47, 51.77). 57.80 is explicitly the subtraction of displayed allocator endpoints; exact archived span 57.805664. Uniform outlier 982.24 uses the labeled historical rounded reference, exact 982.234863. No audited rounding mismatches remain between displayed tables and their declared source convention.
- [VERIFIED] Isolated pdflatex -> bibtex -> pdflatex x2 rebuilt supplementary 22 pages (453,352 B); zero LaTeX/BibTeX warnings, unresolved references/citations, Type3 fonts, and overfull 0.00 pt. Three clickable ORCID links. All 41 numbered actual caption title/header coordinates pass (minimum gap 9.18 pt); continued Table XII caption also above header, all references final page 22 (7 references, cross-walk verified, SigLIP [7]). No host-path strings, deterministic G1 p-values or raw hyphen-minus numerical values; sole model-slug hyphen is -7b-ov-hf. Rendered and visually inspected all 22 pages, re-inspected changed layouts, removed all temporary PNGs. Main PDF SHA-256 cbc2b0a5e8c799f33fdd99075cb795210dc29bf069f3fd0990c95a69dd4ea37e, remains exactly 11 pages and byte-identical.
- [VERIFIED] python -B paper/paper_tcsvt/scripts/build_audit_closure.py --check, python -B paper/paper_tcsvt/scripts/build_part3_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_lock.py --check, python -B paper/paper_tcsvt/scripts/build_tcsvt_values.py --check and python -B scripts/lock_paper_numbers.py --check PASS. FROZEN_DIFF_COUNT = 0, all five prior locks held. Pre-existing local ORCID asset edit and transport files excluded.
- [HYPOTHESIS] Retrospective Gamma suppression, mask residual and factorial mechanisms require bounded interpretation; safe-fit certification remains unsupported. Next gate: Commit 27 main integration and cross-reference reconciliation. Supplementary section starts S1 p.1, S2 p.3, S3 p.4, S4 p.9, S5 p.14; Fig. 1 p.5 and references p.22.

### Supplementary final table cross-reference map (Commit 26)

| Table | Page | LaTeX label |
| --- | ---: | --- |
| I | 3 | `tab:supp_params` |
| II | 3 | `tab:supp_s1_notation` |
| III | 4 | `tab:supp_s2_prov` |
| IV | 5 | `tab:supp_sb` |
| V | 6 | `tab:supp_clip245` |
| VI | 6 | `tab:supp_pathb` |
| VII | 6 | `tab:supp_controls_capture` |
| VIII | 6 | `tab:supp_cap_parity` |
| IX | 7 | `tab:supp_t7_stack` |
| X | 7 | `tab:supp_faketensor_30` |
| XI | 9 | `tab:supp_c2_summary` |
| XII | 9--10 | `tab:supp_c2_72` |
| XIII | 11 | `tab:supp_c3_34` |
| XIV | 11 | `tab:supp_c1_c4_26` |
| XV | 11 | `tab:supp_cos_cached` |
| XVI | 12 | `tab:supp_c2_margin_bins` |
| XVII | 12 | `tab:supp_c2_margin_misses` |
| XVIII | 12 | `tab:supp_c2_gamma` |
| XIX | 13 | `tab:supp_c3_screening` |
| XX | 13 | `tab:supp_anchor_regression` |
| XXI | 14 | `tab:supp-part3-provenance` |
| XXII | 15 | `tab:supp-part3-cpu-1` |
| XXIII | 15 | `tab:supp-part3-g1-1` |
| XXIV | 15 | `tab:supp-part3-g1-2` |
| XXV | 16 | `tab:supp-part3-g1-factorial` |
| XXVI | 16 | `tab:supp-part3-g1-schedules` |
| XXVII | 16 | `tab:supp-part3-g1-wall` |
| XXVIII | 16 | `tab:supp-part3-g1-guard` |
| XXIX | 17 | `tab:supp-part3-g2-pairs` |
| XXX | 17 | `tab:supp-part3-g2-guard` |
| XXXI | 17 | `tab:supp-part3-g3` |
| XXXII | 17 | `tab:supp-part3-g3-guard` |
| XXXIII | 18 | `tab:supp-part3-g4-dev` |
| XXXIV | 18 | `tab:supp-part3-g4-strata-1` |
| XXXV | 19 | `tab:supp-part3-g4-strata-2` |
| XXXVI | 20 | `tab:supp-part3-g4-strata-3` |
| XXXVII | 20 | `tab:supp-part3-g4-factorial` |
| XXXVIII | 21 | `tab:supp-part3-g4-baselines` |
| XXXIX | 21 | `tab:supp-part3-g4-misses` |
| XL | 21 | `tab:supp-part3-g4-residual` |
| XLI | 21 | `tab:supp-part3-g4-mask` |

## 225. Commit 27 — Main manuscript four-audit closure (2026-12-22)

- Trigger/objective: integrate Commit 25 CPU-only evidence and Commit 26 supplement into the main TCSVT manuscript, close figure/table/BibTeX issues, preserve strict 11-page lock and frozen evidence.
- Files modified: main.tex, main.pdf, supplementary.pdf (references styling only), references_tcsvt.bib, build_tcsvt_assets.py, main-only build_part3_tables.py, generated main table fragments, make_fig1–4.py and figure PDFs 1–5. No supplementary source changes were necessary for the four verified micro-checks. Detailed dossier: [Commit 27 finalization](reports/2026-12-22_commit27_main_finalization.md).
- [VERIFIED] Main 11 pages, supplement 22 pages, all 39/7 bibliography entries, 192-word single-paragraph abstract with no acronym/citation/equation tokens, zero LaTeX/BibTeX warnings, overfull boxes, Type3, unresolved cites/refs; three clickable ORCID links each. All 11/41 title/header checks pass (6.69/9.18 pt minimum gap). Full BBL portrait test page 11 holds all three 72×90 pt placeholders, body clearance 127.69 pt. All five figures 7.16 in, >=8 pt effective manuscript text, color and grayscale visual audit; all main pages and four specified supplementary pages inspected. Temporary previews removed.
- [VERIFIED] Ran all five lock --check commands (lock_paper_numbers.py, build_tcsvt_lock.py, build_tcsvt_values.py, build_part3_lock.py, build_audit_closure.py) successfully. FROZEN_DIFF_COUNT = 0. All supplementary generated fragments match Commit 26; main-to-supplement 31 explicit table/section reference occurrences verified. Source and figure audit records are summarized in the dossier.
- [VERIFIED] Scientific closures: five discordant clips and primary p=0.0625; Gamma suppression 67/72 with weaker paired contrast; per-scale MedAE 5.66/32.52 MiB; exact timing gap 0.04248 MiB vs prediction 15.89; G4 development 9.125 MiB vs frozen prospective intercept 18.90 MiB; full vs leave-one-component-out results and 16K mask diagnostic. Distinguish displayed allocator span 57.80 MiB from exact 57.805664 MiB. EOS step bound is conditional; measured replay maxima unchanged.
- [HYPOTHESIS] Modern long-cache residual and six rotary guard events remain unresolved; calibrated envelope is incomplete and safe-fit certification unsupported. Next gate: co-author review of manuscript and artifacts, portrait acquisition, three-author release approval, submission.

## 226. Commit 27b — Figure 2, table display synchronization and final micro-typography (2026-12-22)

- Trigger/objective: remedy Figure 2 bottom-label padding, synchronize two cross-table display values, verify punctuation and source references, widen four supplementary tables, preserve the strict 11/22-page manuscript and frozen evidence.
- Files modified: main.tex, make_fig2.py and Fig. 2 PDF, build_tcsvt_assets.py and build_part3_tables.py, main Tables VII and IX, supplementary Tables IX/XIV/XXVII/XXXIX via four generated fragments, main.pdf and supplementary.pdf. The shared references_tcsvt.bib already generates identical bibliography entries for all seven supplement references; no second bibliography needed.
- [VERIFIED] Fig. 2 labels share y0=194.90 pt and bottom 204.96 pt, leaving 16.08 pt bottom padding versus 2.36 pt for previous Panel (a). Width 7.16 in, 9.0 pt minimum font, Type3=0, all text spans inside page. Color and grayscale 250-dpi renders inspected.
- [VERIFIED] Main Table VII end collapse MedAE 9.02 MiB derives from audit Gamma-enabled end-collapse metric; Table IX analytical calibrated MaxAE 63.88 MiB uses the original lean peak references already used in Supp. Table XXII. No numerical lock modifications. Abstract 190 words, zero acronym/citation/equation tokens; corrected contribution and cosine/sine ULP wording and acknowledgment spacing. Rendered QD and SDPA parentheses, vLLM [26], Table III 28a term, both VI/VII closing parentheses and XI signs are clean. References [13], [25], [39] checked against source; supplement seven compiled entries exactly match corresponding main BBL entries.
- [VERIFIED] Supplementary table column spacing IX 1.8→3.5 pt, XIV 2→4 pt, XXVII 4→7 pt, XXXIX 2→4.5 pt. New table rule widths 426.93/418.78/293.64/363.90 pt; all within text margins. S1 Eqs. (1)–(8) renders completely. All requested main pages 2/3/5/6/8/9 and supplement pages 7/11/16/21/22 visually inspected from 250-dpi renders; additional main III, acknowledgments and Supplement S1 checked. Temporary PNGs removed.
- [VERIFIED] Isolated pdflatex → bibtex → pdflatex x2 for both manuscripts. 11/22 pages, zero LaTeX/BibTeX warnings, 0.00 pt overfull, no Type3, three clickable ORCID links each and no unresolved references. 11/11 + 41/41 actual caption/header coordinate checks, minimum gaps 6.69/9.18 pt. Full BBL three 72×90 pt portrait test remains on page 11, clearance 127.69 pt. All five lock --check commands PASS (lock_paper_numbers.py, build_tcsvt_lock.py, build_tcsvt_values.py, build_part3_lock.py, build_audit_closure.py). FROZEN_DIFF_COUNT = 0.
- [HYPOTHESIS] Modern long-cache residual mechanism, unexplained RoPE guards and safe headroom remain open. Next gate: co-author review and approval of the three-author release, actual portraits and submission.

## 227. Commit 28B — Final GPU closure archive and manuscript integration (2026-12-22)

- Trigger/objective: ingest completed Commit 28A G5 archive, verify P1–P4 receipts, independently rescore G4 and C1/C4, and integrate a strictly 11-page main manuscript and Supplement S6.
- Files: new GPU closure archive and manifest, build_gpu_closure_lock.py, gpu_closure_lock.json, append-only GPUClosure macros, generated Tables II/V/XI and XLII–XLVI, main.tex, supplementary.tex, PDFs, project status. Detailed [GPU closure audit](reports/2026-12-22_commit28b_gpu_closure.md).
- [VERIFIED] Outer 5fd13a7b61cb609e0bbf88c955a5cfe756596e7095b7c9afb8a53d5d01d30f82; protocol cab16b65a94753b07df5cf8c37707db8b604c627be142370d290a5971386e7f0; ZIP 81 physical entries including internal manifest, 80 verified payloads, 79 receipts and bad=0. P1/P2/P3/P4 10/10/23/36, all OK.
- [VERIFIED] P1 five matched allocator size inventories, 4/5 exact lean/traced peaks, one -1.618 MiB perturbation. Zero-parameter post-hoc G4 raw 128/128, 23.86/81.68 MiB and cal 128/128, 16.66/60.56 MiB; 16/16 distinct configs. C1+C4 26/26, raw 20.52/81.67 cal 17.39/60.55 MiB. Original prospective predictions unchanged. Rounded reconstruction discrepancy 14.16–53.58 MiB; shapes and semantics inferred from sizes, C++ frames truncated.
- [VERIFIED] P2 J=24 +1.48389 MiB, 0/3 handoffs, 24 × 95,232 B=2,285,568 B growth, J=1 +0.04248 MiB, 671,744 B event delta. P3 20/20 cold loads identical, GPU recomputation ±1 ULP, historical failing layer not reproduced; 492 retry completes 8/8 nulls, 158 retry completes 16/16 probes (combined MedAE 11.93 MiB). P4 36/36 workers, 18/18 greedy parity, six clip/order medians negative; pooled -167.11 ms, p=0.0120, +0.355 fps p=0.0077, QA p=0.580. Requested estimator is difference of arm medians; original median of question-paired differences -169.99 ms p=0.00019 recorded as sensitivity.
- [VERIFIED] All six lock --check commands pass. Isolated pdflatex → bibtex → pdflatex twice for both manuscripts; main 11, supplement 24, 185-word abstract, zero warnings and overfull/Type3/unresolved references; caption checks 11/11 and 46/46, cross-PDF references 36/36, references supplement p24, three portraits 72×90 pt on p11 with 127.69 pt clearance. Visually inspected all changed pages and final portrait test; temporary PNGs removed. FROZEN_DIFF_COUNT = 0.
- [HYPOTHESIS] Snapshot interpretations and historical guard mechanism are evidence-bounded; independent P1 prospective validation and allocator-safe fit remain open. Next gate: co-author review, actual author portraits, three-author artifact approval and submission.


## 228. Commit 28c — Final cross-PDF polish and binary unit homogeneity (2026-12-22)

- Trigger/objective: reconcile final GPU closure wording, references, table footnotes and display units across the main manuscript and supplementary material while maintaining frozen evidence and all numerical locks.
- Files modified: main.tex, supplementary.tex, main.pdf, supplementary.pdf, build_part3_tables.py, build_tcsvt_assets.py, tab_part3_cpu_g1_g3.tex, tab5_c1_c4_transfer.tex, tab_part3_g4_ablation.tex, supp_tab_gpu_closure.tex, PROJECT_STATUS.md and research_log.md.
- [VERIFIED] Abstract 189 words, zero acronyms/citations, calibrated 128/128 with median 16.7 and maximum 60.6 MiB, zero fitted parameters and over 327,000 times slower per warm prediction. Removed the misplaced printed introduction citation while retaining its bibliography order via nocite; all 39/7 citation mappings match Commit 28B. Fig. 1 QD parenthesis, vLLM [26], equal-clip MaxAE explicit dash and all requested S6 references and Table IX–XI footnotes checked.
- [VERIFIED] Supplement archive inventory includes S6. Table XLIV new peaks converted directly from 26,181,120/26,207,232 B to 24.97/24.99 MiB, with column separation increased from 3 to 4 pt. Visual inspection of 250-dpi main pages 1/2/8/9/10 and supplementary pages 22/23 confirms the requested Table XLII four-block count, XLIII 128/128 result, XLIV values and column spacing. Temporary PNGs removed.
- [VERIFIED] Full isolated pdflatex → bibtex → pdflatex twice for each PDF, 11/24 pages, zero LaTeX/BibTeX warnings, zero overfull boxes, zero Type3 fonts and all 57/57 caption/header tests (11 main, 46 supplement; minimum 6.69/9.18 pt). Three 72×90 pt portrait placeholders with full bibliography fit on page 11 with 127.69 pt clearance; 36 explicit source cross-reference occurrences verified. All six lock --check commands PASS (lock_paper_numbers.py, build_tcsvt_lock.py, build_tcsvt_values.py, build_part3_lock.py, build_audit_closure.py, build_gpu_closure_lock.py). FROZEN_DIFF_COUNT = 0. Existing locks, archives and figures excluded from the change.
- [HYPOTHESIS] Independent P1 prospective validation, historical guard root cause and allocator-safe fit remain open. Next gate: co-author review, actual portraits, three-author release approval and submission.


## 229. Commit 29 — Round-2 CPU audit and complete diagnostic lock (2026-12-23)

- Trigger/objective: evaluate multibudget/multiscale empirical baselines, CPU calibration, timing, Gamma suppression, modern intercept and mask sensitivities, screening and paired runtime diagnostics using immutable receipt evidence. Produce the standalone [Round-2 lock builder](../paper/paper_tcsvt/scripts/build_audit_round2_lock.py), [lock](../paper/paper_tcsvt/audit_round2_lock.json) and [report](reports/2026-12-23_round2_audit_cpu_closure.md).
- [VERIFIED] All 107 registered anchor/evaluation truths reconciled using successful receipt stage and full-precision lean peak. Empirical OLS, ridge alpha=1 and training-only CV-selected alpha produce 18 configurations across A (16), B (30) and nested C2 LOCO (24 clips); direct scalar peak fits and all stage predictions preserved. Pooled hit counts A 45/51/51, B 51/46/51, C 44/45/44 of 72. Compact scale fits and rank deficiencies documented. Best pooled C2 LOCO OLS MedAE 9.88897 MiB, direct peak 8.66114 MiB.
- [VERIFIED] Legacy analytical raw/cal 82/95 of 102 (50.10845/9.03174 MiB), FakeTensor 86/73 (45.29406/132.72034), Gamma-zero 79/97 (51.89495/8.08163). Zero rounded-reference stage-hit flips. C2 within model/arm stage LOCO legacy 64/72, Gamma-zero 66/72, FakeTensor 53/72. Fake anchor stage offset medians reverse the sign of the C2 CP/Comp/QP/QD raw residuals; all 30 measured anchor stage values recorded. Individual raw FakeTensor anchor vectors were never serialized and cannot be recovered from medians.
- [VERIFIED] Local AMD Ryzen 5 5500U with Radeon Graphics, Python 3.13.13, 10,000 uncached analytical calls first Clip-245 cell plus 10,000 round-robin all102 calls; median 0.0003309/0.0002448 s. Exact archived timing inputs at nine significant digits reproduce cold/batch/warm ratios 843.3/116,819.7/327,149.3. Wall-clock raw observations retained for read-only verification.
- [VERIFIED] C2 Gamma-zero calibrated 67/72 with equal-clip 89.58%, 6.92108/51.77353 MiB MedAE/MaxAE; legacy 65/72. Magnitude-qualified hits <=10/25/50 MiB 35/48/63; 55/72 underpredictions and all 16 7B cells underpredict. Explicit multiplicities, matched scale and margin tables, exact clip sign/permutation and cell McNemar with per-family Holm and clip cluster CIs. Gamma-zero End collapse p=0.25, Holm 0.75; legacy p=0.0625, Holm 0.25. G1 raw winning gap 42.65620, offset differential -6.64436, cal 36.01184 vs observed 26.39941, excess 9.61243 MiB. Final C2 EOS 291/360; 283/350 omits initial attribution guards 113-0.5b-f8-kv4000-all and 132-0.5b-f16-kv16000-all. Scale correlations and attribution limitations recorded.
- [VERIFIED] G4 9.125-MiB trace intercept sensitivity: Full 120/128 and cal MedAE 89.67319; P1 128/128 and cal MedAE 16.65979. Original 18.90 MiB is preregistered hypothesis without archived derivation. G4 exact target for 349/1B/16K 2542.74805 MiB matches traced, lean 2544.36621. Full 128-row ledger, 26-row Table XIV sign conversion, stage residual covariance, top-two gaps, mask 2qk and 10qd sensitivities, scalar LOCO baselines (305.5625/287.56653 MiB).
- [VERIFIED] C3 always-flag precision 16/17 and 10/11 distinct, recall 1.0; 48 historical confusion rows and 32 Table XIX rows verified. 9 expandable passes across 6 configs, exact ratio 1.0062668–1.0114588; framebuffer gaps 529.1875/479.6875 MiB (second uses common SKU framebuffer reference), CUDA context 257.125 MiB. InternVL 128/256 B rotary inv_freq identities; P2 95,232 B exact alignment verified across 96 native events. P4 18 pairs, pooled arm-med -167.10975 ms p=0.0120316, q-paired -169.99368 ms p=0.000190735; 3/3 negative clip medians, p=0.25. Clip 453 all 24 pairs, 0.5B/7B exact p=0.00244141/0.0009765625.
- [VERIFIED] No local tokenizer.json in the pinned OneVision cache. local_tokenizer_available=false; 2,495 lengths deferred to Commit 32. Round-2 --check and all six previous lock checks pass. FROZEN_DIFF_COUNT = 0; manuscript, PDFs, archives and prior lock files unchanged.
- [HYPOTHESIS] Missing raw FakeTensor anchor vectors, 18.90 MiB empirical derivation, physical attribution of scale-dependent stage residuals, historical guard cause and prospective P1 validation remain open. Next gate: Commit 30 supplementary integration, Commit 31 main manuscript, Commit 32 pinned tokenizer inventory.


## 230. Commit 30 — Complete Round-2 supplementary overhaul and printable ledgers (2026-12-23)

- Trigger/objective: integrate Round-2 CPU audit into the supplement only, preserve main and frozen evidence, print complete timing and per-cell ledgers, and publish an exact table-number/page map for Commit 31.
- Files modified: build_tcsvt_values.py, study_values_tcsvt.tex, build_tcsvt_assets.py, build_part3_tables.py, make_supp_fig1.py, supplementary figure PDF, generated supplementary table fragments, supplementary.tex/pdf, and project logs. New [audit and page map](reports/2026-12-23_commit30_supplementary_overhaul.md) and G4 round-2 table fragment.
- [VERIFIED] 880 RoundTwo macros appended, original 760 retained; all 29 generated table fragments checked with prior main-table bytes preserved. S1 primary Gamma-zero envelope retains persistent rotary growth; final EOS 291/360 vs 283/350 prior exclusions. Table II 5.98 MiB and vocabulary variants; Table III 128/256 B identity, two driver gaps and context overhead; reference 7 on page 1, crosswalk moved to S1. 18.90 MiB remains preregistered hypothesis; trace intercept 9.125 MiB measured. Fifth InternViT 2qd-sized attention block adds 7.00 MiB at 1B and 28.00 MiB at 8B. Historical per-anchor raw FakeTensor predictions unavailable; retained exact measured stage values / median residuals.
- [VERIFIED] Clip453 24 pairs (Table IX), C2 primary 72 cells (Table XII), C1/C4 unified residual signs (Table XIV), 40 screening rows (Table XIX), empirical regressions (Table XX), CPU timing precisions and LOCO (XXI/XXII), G1 decomposition (XXIII), G4 sensitivity and 128-cell longtable (XLII/XLIII), P1/P2/P3/P4 and 18-pair ledger (XLIV–XLIX). PDF extraction reproduces G4 calibrated MedAE/MaxAE 84.79/696.41 Full, 178.91/2766.26 Cache-only, 117.94/696.41 Full-minus-Vision, 16.66/60.56 P1. All 24 Clip453 and 18 P4 printed pair differences reproduce exact Wilcoxon p-values. Table XIX E/OOM=6, P1 7B four blocks, both 128/128 cells visually and programmatically confirmed.
- [VERIFIED] Full pdflatex → bibtex → pdflatex twice; 28 pages, 49 tables with two continued headers, 51/51 caption-above-header checks (4.21 pt minimum). Zero warnings/overfull/Type3/unresolved refs; three ORCID links. Final page 28 references [1]–[7] only. All 28 pages and Fig. 1 color/grayscale inspected at 250 dpi; Fig. 1 min native 9.0 pt and Type3=0. Temporary PNGs deleted. Main PDF SHA-256 ba41fbe50c0e1d05389f92123bc2d02904674ff7f527f458a1c75c5f1b0a6c37, byte-identical to Commit 29. All seven lock checks pass and FROZEN_DIFF_COUNT = 0.
- [HYPOTHESIS] Physical residual attribution and historical guard root cause are unresolved, P1 independent prospective confirmation and safe-fit certification remain open. Next gate: Commit 31 main integration using final page map, then Commit 32 tokenizer inventory.

## 231. Commit 31 — Round-2 main manuscript and figure overhaul (2026-12-23)

- Trigger and objective. Integrate the Round-2 audit into the main manuscript, regenerate all five main figures, and validate the typeset paper against the published supplementary page map.
- Changed `main.tex`, `main.pdf`, `references_tcsvt.bib`, ten main-table fragments, five main figure PDFs, and `build_tcsvt_assets.py`. Updated project status and added the [verification report](reports/2026-12-23_commit31_main_overhaul.md).
- [VERIFIED] `build_tcsvt_assets.py --main-figures-only` regenerated all five vector figures at 7.16 in with minimum native type of 9.0 pt. Checked color and grayscale figures and all 11 manuscript pages at 220 dpi. Temporary renders removed.
- [VERIFIED] Full `pdflatex`, `bibtex`, and two final `pdflatex` passes produced 11 pages and a 195-word abstract. Zero warnings, overfull boxes, unresolved references, Type 3 fonts, and floats after the conclusion. Three clickable ORCID links and 39 stable bibliography numbers. Coordinate audit passed for all 11 tables, five figures, 39 supplementary table-reference groups and 65 external PDF links. Three placeholder portraits fit on page 11 with 344.21 pt clearance.
- [VERIFIED] All seven lock `--check` commands passed. `FROZEN_DIFF_COUNT = 0`. The supplementary PDF matches Commit 30 byte for byte.
- [HYPOTHESIS] Historical guard cause, allocator-safe fit, and independent prospective validation of P1 remain open. The next gate is the Commit 32 pinned-tokenizer prompt-length inventory.

## 232. Commit 32A — Preregister final GPU closure modules (2026-12-23)

- Trigger and objective. Freeze the tokenizer inventory, prospective P1 replay, tensor trace, video-parameter sweep, allocator cap trials and 16K greedy parity in a standalone AutoDL runner.
- Added `scripts/part3_g6_final_gpu.py` and the [preregistration report](reports/2026-12-23_commit32a_final_gpu_protocol.md). Synchronized project status.
- [VERIFIED] `python -B scripts/part3_g6_final_gpu.py --dry-run` exited zero and returned the same SHA-256 on both invocations. The plan has 1/34/12/8/4 module jobs and 54 paired frozen predictions. CPU fixtures verified isolated interpreter and allocator routing, verified resume, fixture parity, all 63 archive payload hashes and tamper rejection. Existing lock checks passed 7/7. `FROZEN_DIFF_COUNT = 0`.
- [HYPOTHESIS] M1–M5 execution and evidence validation remain pending on AutoDL. The next gate is to execute and bundle the preregistered jobs under the pinned environments.

## 233. Commit 32B — Final GPU archive lock and cross-PDF integration (2026-12-23)

- Trigger and objective. Verify the final M1–M5 archive, integrate the locked evidence, and close the final manuscript and supplementary audit items.
- Added the final archive and digest, `build_final_gpu_lock.py`, `final_gpu_lock.json`, the extracted tokenizer inventory, Section S7 and its five table fragments. Updated the macro builder, main and supplementary sources and PDFs, project status and the [audit report](reports/2026-12-23_commit32b_final_gpu_integration.md).
- [VERIFIED] ZIP CRC and all 63 member digests passed. All 59 job receipts match the frozen protocol. M2 P1 reaches 32/32 at 11.63 MiB calibrated MedAE, M3 reaches 12/12 at 13.39 MiB, M4 rescues both 16 GiB runs, and M5 matches 10/10 at 16K. M1 covers 2,495 prompts with 175/175 exact matches.
- [VERIFIED] Full LaTeX/BibTeX builds produced 11 and 31 pages, 181 abstract words, 344.21 pt three-portrait clearance, 67 table and six figure caption checks, and 70 verified cross-PDF links. Checked all 18 P4 timing rows. Zero warnings, overfulls, unresolved references or Type 3 fonts. Eight lock checks passed. `FROZEN_DIFF_COUNT = 0`.
- [HYPOTHESIS] The two Python traces identify the peak operator without observing the exact allocator-peak coexistence. Target-device fit remains an operational check. The next gate is coauthor review and release approval.

- [VERIFIED] Commit 32B checkout follow-up adds `paper/paper_tcsvt/.gitattributes`. A Windows checkout export preserved both final GPU JSON digests byte for byte, and `build_final_gpu_lock.py --check` passed. The next gate remains coauthor review.

## 234. Commit 32c — Final cross-PDF wording sync (2026-12-23)

- Objective and files. Updated the contribution in `main.tex`, the main Table IX and XI fragments, and the supplementary Table III, IV, and XIX fragments. Rebuilt both PDFs and updated project status.
- [VERIFIED] Full `pdflatex`, `bibtex`, and two final `pdflatex` passes produced 11 and 31 pages with zero warnings, overfull boxes or Type 3 fonts. Checked 67 table captions and 71 cross-PDF links. Visually confirmed the `177 / 8b / 16,000` row in supplementary Table LI. All eight lock `--check` commands passed. `FROZEN_DIFF_COUNT = 0`.
- [HYPOTHESIS] Exact allocator-peak coexistence and target-device fit still need direct evidence. The next gate is coauthor review and release approval.

## 235. Commit 32d — Pre-handoff wording and verification (2026-12-23)

- Objective and files. Updated `main.tex`, `supplementary.tex`, and the Table LII note in `supp_tables/supp_tab_final_gpu.tex`. The abstract reports warm analytical CPU timing separately from the Transformers 4.57.1 accuracy result, matching the locked measurements. Existing typography passed inspection. Rebuilt PDF artifacts were retained outside the repository under the requested source-only scope.
- [VERIFIED] Full `pdflatex`, `bibtex`, and two final `pdflatex` passes produced 11 and 31 pages with zero warnings, overfull boxes, unresolved references or Type 3 fonts. The abstract is one paragraph and 198 words. Page 11 provides 344.21 pt clearance with three portrait placeholders. All 67 table captions, six figure captions, and 71 cross-PDF links passed. Both PDFs have three ORCID links, and the final supplementary page contains only references [1]–[7]. Visually inspected the requested pages and the reflowed Table I on page 3. All eight lock checks passed. `FROZEN_DIFF_COUNT = 0`.
- [HYPOTHESIS] Exact allocator-peak coexistence and target-device fit still need direct evidence. The next gate is coauthor review and release approval.

## 236. Commit 33 — Zero-GPU audit closure (2026-12-23)

- Objective and files. Closed the final audit across `main.tex`, the main table fragments, `supplementary.tex`, supplementary table fragments, and Figures 2–5 plus their builder. Rebuilt both repository PDFs and recorded the [audit results](reports/2026-12-23_commit33_round3_closure.md).
- [VERIFIED] Read-only evidence checks reproduced transition and probe errors, G1 stage winners, G4/M2/M3 baselines, and the M2 offset sign reversal. Preserved the factual-relocation result and citations [10] and [14]. No GPU runs or lock and archive edits.
- [VERIFIED] Full `pdflatex`, `bibtex`, and two final `pdflatex` passes produced 11 and 30 pages, a 192-word abstract, 344.21 pt portrait clearance, and zero warnings, overfull boxes, unresolved references or Type 3 fonts. All 67 table caption checks, six figure captions, 71 cross-PDF links, and eight locks passed. Visually inspected the rebuilt material in color and grayscale. `FROZEN_DIFF_COUNT = 0`.
- [HYPOTHESIS] Exact intra-operator coexistence and target-device fit remain unverified. Next gate is coauthor review and release approval.

## 237. Commit 33b — Figure caption and prospective wording (2026-12-23)

- Objective and files. Corrected the escaped multiplication sign in `main.tex` and synced S6/S7 and Tables XLV and LI in `supplementary.tex`, `supp_tab_gpu_closure.tex`, and `supp_tab_final_gpu.tex`. Rebuilt the repository PDFs. Contribution 4 already ended with a period, which renders cleanly in its first-page column.
- [VERIFIED] Full LaTeX/BibTeX passes produced 11 and 30 pages with no warnings, overfull boxes or Type 3 fonts. Fig. 4 renders `×` and `+`, with zero stray `imes` tokens. All 67 table captions, six figure captions, 71 cross-PDF links and eight lock checks passed. `FROZEN_DIFF_COUNT = 0`.
- [HYPOTHESIS] Exact intra-operator coexistence and target-device fit remain unverified. Next gate is coauthor review and release approval.

## 238. Commit 33c — Table production and video crossover audit (2026-12-23)

- Objective and files. Updated the main manuscript and table fragments, supplementary table typography and terminology, and added `build_video_crossover.py` with its vector Supplementary Fig. 2. Rebuilt both repository PDFs and updated project status and the [audit report](reports/2026-12-23_commit33c_production_audit.md).
- [VERIFIED] Table XI page 9 renders both locked M3 predictor rows. The integer crossover sweep matches 12/12 measured winners with 13.39 MiB calibrated MedAE and identifies a single modeled transition for each front-end and chunk-size combination. The font audit retains 8 pt on seven main and 53 supplementary tables.
- [VERIFIED] Full LaTeX/BibTeX builds give 11 and 32 pages, 344.21 pt portrait clearance, zero warnings, overfulls, unresolved references or Type 3 fonts, seven figure and 67 table captions, and 71 verified cross-PDF links. All eight lock checks pass. `FROZEN_DIFF_COUNT = 0`.
- [HYPOTHESIS] Modeled crossover locations between measured budgets and beyond the measured chunk sizes await direct testing. Next gate is coauthor review and release approval.
