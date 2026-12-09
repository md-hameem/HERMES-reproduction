# HERMES project status

Updated 9 December 2026 for the repository release of the CPU-verified memory optimizations.

**Active direction.** Direction B studies physical KV efficiency with measured whole-stream VRAM and synchronized TTFT and answer latency. Gate 0 is implemented and CPU-verified. Its first AutoDL run stopped on HERMES 4K archive parity at video 132, zero-based question 2. Gate 1 was put on hold under the original protocol. Direction A, the DROID selector, terminal-attention pilots, controlled filming, and the physical contextual short-cache arm are retired. The 4K RoPE compaction association is closed as a standalone claim. [Gate 0 parity failure](<reports/2026-11-30 gate0 archive parity failure.md>) · [Reset audit and Gate 0 spec](<reports/2026-11-28 direction-b reset and gate0 spec.md>) · [Gate 0 runner](../scripts/profile_streaming_gate0.py) · [CPU tests](../scripts/test_profile_streaming_gate0.py) · [Master research log](research_log.md)

The five historical reproduction stages culminated in the audited StreamingBench real-time visual comparison on 498 videos and 2,495 questions per method. The matched interleaved measurements used an RTX 4090 with 24,564 MiB. Gate 0 records the actual device, PyTorch/CUDA versions, and dtype on AutoDL.

The AutoDL terminal runbook uses the archived environment, the pinned model snapshot, and six individually hash-verified media files. The tracked evidence ZIP supplies the parity inputs. Extract the installer with `git -C /root/autodl-tmp/HERMES show <commit>:<runbook-path>` if the active terminal directory differs from the checkout. [AutoDL terminal runbook](<reports/2026-11-28 gate0 autodl terminal runbook.md>)

The pinned model is staged, all six media SHA-256 checks passed, and the PyTorch allocation probe reported an NVIDIA GeForce RTX 4080 SUPER. Gate 0 uses nohup on this container. Treat any stage timings as measurements on the RTX 4080 SUPER and use the same-session arms for timing comparisons. The historical interleaved baseline used an RTX 4090.

The full Gate 0 wall-time estimate was 25–35 minutes from launch. The first run stopped before completing all 24 arms, and its actual elapsed time was not shown in the supplied terminal output.

The sample 449 HERMES 4K artifact shows 4/5 correct versus the archived 5/5. Only question index 2 changed, from C to A. The recorded archive and source hashes and the model snapshot identifier match the archived run. The exact archived runner reproduced all five Gate 0 choices on the RTX 4080 SUPER. Gate 0 instrumentation is not required for the mismatch, and the hardware or environment cause remains unresolved. The next diagnostic is a single-clip archived-runner control on an RTX 4090 with the archived environment, before considering a full rerun. [Parity control findings](<reports/2026-11-30 gate0 archived runner parity control.md>)

Keep the original 4080 SUPER evidence and the exact-parity requirement. The archived GPU driver was 580.105.08. A 4090 control returning the full archived sequence allows a fresh Gate 0 attempt. Another disagreement leaves the gate blocked pending environment comparison.

The uploaded bundle revalidated 21 of 24 clip–arm runs, with one parity failure and two absent Small arms. On the five complete clips, chunk prefill contained the allocated peak in all 20 matched runs. Reducing the budget to 784 visual slots lowered median paired allocated peak by about 76 MiB for both policies. These are partial, same-session RTX 4080 SUPER measurements. [Uploaded bundle audit](<reports/2026-11-30 gate0 4080 evidence bundle audit.md>)

The user chose to continue on the RTX 4080 SUPER. The 4090 control was not run. A temporary offline validation of the sample 449 HERMES 4K artifact using the independently reproduced same-device answers passed the stage, latency, cache and RoPE checks. The original archive parity failure is unchanged. The supplement targeted the two missing Small arms on sample 449 and preserved the original evidence.

The supplemental upload contains and validates sample 449 FIFO 784. The six-clip FIFO comparison is available. Median paired changes at 784 slots were −75.96 MiB allocated, −184 MiB reserved, and −76.52 ms TTFT. The separate sample 449 HERMES 784 attempt stopped before artifact creation. The supplied log excerpt identifies profile choice C (gold) and warmed latency choice D at question index 2 (490 s). The cause of the disagreement is unresolved. Exclude this arm from the paired measurements. HERMES remains at five matched Gate 0 clips. The original archive-parity failure stands. [Supplement audit](<reports/2026-11-30 gate0 sample 449 supplement audit.md>)

The FIFO 784 split-prefill engineering smoke passed on sample 480 using the RTX 4080 SUPER. Both arms gave identical choices and scored 4/5, with byte-identical cache and RoPE traces for the original outer schedule. Peak allocated VRAM fell from 4,722.83 to 3,384.11 MiB (−28.35%). Median paired TTFT changed by −5.38 ms over five questions, while the arm medians were 4,106.09 and 4,181.31 ms. The smoke supports a memory result on this clip. Latency and generalization need replication. This smoke run was separate from the original Gate 0 archive-parity check. [AutoDL notebook](../notebooks/autodl/hermes-fifo784-split-prefill.ipynb) · [Smoke audit](<reports/2026-12-05 fifo784 split-prefill smoke audit.md>)

The five-clip FIFO 784 split-prefill replication passed its memory criterion on the RTX 4080 SUPER. All ten runs validated and both arms made the same 25 choices (16/25 correct), with byte-identical cache and RoPE traces within each pair. Split8 lowered whole-stream peak allocation by 1,338.72 MiB (28.35–28.40%) on all five clips. Median reserved peak fell by 1,354 MiB. The median clip-level paired TTFT and answer-latency changes were +63.07 ms and +26.35 ms. The five-clip result supports a memory claim on this configuration. This replication was separate from the original Gate 0 archive-parity check. [Replication audit](<reports/2026-12-05 fifo784 split-prefill replication audit.md>) · [Replication notebook](../notebooks/autodl/hermes-fifo784-split-prefill-replication.ipynb)


The visual-prefill logits control validated all 15 runs, with exact 25/25 choice parity and identical physical KV and RoPE traces. Limiting visual output to one vocabulary row in the full 16-frame path lowered peak allocated VRAM by 1,875.84 MiB (39.72–39.80%) versus baseline16 and by 537.12 MiB versus split8 on every clip. Peak allocation moved from LLM chunk prefill to the vision tower. Paired median TTFT versus split8 was −0.80 ms and answer latency was +3.77 ms, with wide clip variation. Use logits16 as the FIFO 784 memory reference. Fixed split8 remains an ablation. [Control audit](<reports/2026-12-05 fifo784 visual-prefill logits control audit.md>) · [AutoDL notebook](../notebooks/autodl/hermes-fifo784-logits-control.ipynb)

**Revised Gate 1 complete.** All 180 runs validated on the RTX 4080 SUPER. FIFO 4K, FIFO 784, and HERMES 784 each replayed 302 questions using the same logits-limited visual path. On the 30 Episodic focal questions they scored 21, 17, and 18. On the 30 Working Memory questions they scored 19, 21, and 21. FIFO 784 had four Episodic losses and zero wins versus FIFO 4K (exact paired p = .125), with a 38.27 MiB median allocated-peak saving. HERMES 784 recovered one Episodic answer versus FIFO 784 and added about 280–317 ms median paired TTFT across strata. The CPU forensic audit confirmed complete cue eviction in 0/4 regressions. Rule B closes the proposed KV-retention branch. [Gate 1 audit](<reports/2026-12-06 streamingbench gate1 capacity audit.md>) · [Runnable notebook](../notebooks/autodl/hermes-streamingbench-gate1-4080.ipynb) · [Runner](../scripts/run_streaming_gate1.py) · [Cohort](../results/gate1_preflight/candidate_cohort.json)

**SigLIP capture investigation closed.** On the RTX 4080 SUPER with FIFO 784, F=16 at the peak, SDPA and FP16, encoder capture saved 615.09 MiB allocated and 620 MiB reserved in the tower and full replay on all six clips. The identical saving is consistent with the fixed tensor geometry. All six real tensor gates passed, all 30 answer choices matched, and KV/RoPE traces were byte-identical within pairs. No detectable latency effect at this noise level. Lean TTFT confidence intervals include zero in both orders, and equivalence is unestablished. No further latency repeats. The OneVision loader now exposes default-off `vision_capture_pre_norm`. CPU tests passed the full-chunk pre-norm, projector and pooling guard, an unchanged flag-off path and exception-safe hook cleanup. Within the new 2,222.82–2,231.89 MiB allocated peak, the tower adds 294.02 MiB above 1,928.80–1,937.87 MiB already allocated. The audited FP16 parameter inventory totals 1,704.55 MiB and the initial runtime buffers total 192.01 MiB. After accounting for the KV, positions and pixels, 9.26–18.33 MiB at tower entry remains unassigned relative to the initial buffer inventory. Eliminating the tower transient at fixed downstream peaks leaves a 115.05 MiB reduction ceiling and moves the peak to LLM prefill. The remaining footprint is weight-dominated. No GPU work was run. [GPU evidence audit](<reports/2026-12-09 siglip six-clip and host-latency audit.md>) · [Integration and remaining memory](research_log.md#103-siglip-capture-investigation-closed)

**FIFO 784 rotary buffer audit [VERIFIED].** The pinned Qwen2 starts with 24 distinct FP16 cosine/sine pairs (192 MiB total) sized to the configured 32,768 positions. Chunk encoding can reach logical position 34,704 before compaction and therefore requires 34,705 rows in the audited schedule. Gate 0 reached 34,312 on its longest evaluated prefix (sample 449, 958 s). Gate 1 reached 34,704 on shorter clips. **[HYPOTHESIS]** A shared pair could remove 184 MiB of initial table storage while preserving growth. CPU parity is the proposed next gate, pending approval. There was no GPU run. [Rotary audit](research_log.md#105-fifo-784-rotary-buffer-inventory-and-position-limits)

**Shared RoPE integration [VERIFIED].** The loader exposes a separate default-off `share_rope_tables` flag. The real pinned model kept one shared cosine/sine pair across all 24 layers after loading, CPU dtype conversions and a move to the meta device. A three-layer CPU replay of archived sample 423 passed bit-exact table, logits and KV checks and matched all greedy tokens. Sharing grew once per crossing through 34,705 rows. **[HYPOTHESIS]** On sample 453, the pre-registered tower and full-replay allocated peak reductions versus logits16 are about 184 MiB for sharing and 799 MiB for capture plus sharing. The single-clip four-arm GPU check is on hold pending approval. [Implementation and pre-registration](research_log.md#106-shared-qwen2-rotary-tables-and-sample-453-pre-registration) · [Release audit](research_log.md#107-repository-release-of-the-direction-b-memory-optimizations)


## Main result

| Full real-time visual benchmark | Correct | Questions | Accuracy |
|---|---:|---:|---:|
| HERMES 4K | 1,555 | 2,495 | 62.3246% |
| FIFO 4K | 1,546 | 2,495 | 61.9639% |

The observed HERMES difference is +0.3607 percentage points. The 95% video-cluster bootstrap interval is −0.4810 to +1.1628 points using 10,000 resamples. HERMES alone answers 58 questions correctly and FIFO alone answers 49 correctly. The exploratory exact discordance test gives p = 0.43944. These measurements leave an accuracy advantage and equivalence unestablished for this model and budget. The evidence covers the benchmark's real-time visual annotations. Other StreamingBench tracks and other models require separate evaluation.

## Five completed stages

| Stage | Verified outcome |
|---|---|
| Real-video attention | One 16-frame chunk, 3,136 visual tokens, 24 layers and three pseudo-queries. Current versus native attention has mean cosine 0.5593. Mean retained-token Jaccard is 0.6503 at a constraining 256-token budget. The scorer changes which tokens are retained. The later selected 40-question causal-scorer screen below measured no correctness gain over current HERMES. |
| Generalization, samples 251–300 | HERMES 4K 59.2%, FIFO 4K 58.0%, HERMES 6K 57.6%, FIFO 6K 57.2%, HERMES 50K 56.4%. All five runs contain 250 questions. The 4K paired difference is +1.2 points with a clustered interval of −1.2 to +3.6. |
| Component ablations, samples 251–300 | No smoothing 59.2%, no summary 59.2%, uniform layers 58.4%, no position reindexing 57.6%. Full HERMES scores 59.2%. All four paired intervals include zero. Equal aggregate accuracy can still include changed predictions. |
| Interleaved efficiency | Ten videos, three repetitions and two methods produce 60 video runs. Median video wall time is 165.883 s for HERMES and 164.079 s for FIFO. Total compression-path time is 54.872 s versus 2.227 s over 30 runs each. Peak allocated memory is approximately 4.689 GiB for both. |
| Full real-time visual benchmark | Ten shards per method cover all 498 videos and 2,495 questions. Samples 201–250 reuse the audited October originals and 251–300 reuse the generalization stage. The other eight shards were run for both methods. |

Timing scopes are nested. Pruning is included within pseudo-forward time, which is included within the HERMES compression path. Adding those times would double count work. Whole-video wall time includes loading, decoding, CPU work and checkpoint validation within the analyzer measurement. The answer-event table measures the complete answering function. Its median is 0.13885 s for HERMES and 0.13693 s for FIFO. The efficiency summary's median-of-video-medians uses a different aggregation. Three repetitions reuse the same ten videos.

## Evidence organization

The GitHub copy stores one canonical five-stage ZIP alongside the executed work file and compact published results. The local extraction is ignored by Git. Notebook workflows are organized by environment and the research log, figures and literature are under `docs/`. [Repository README](../README.md) · [Notebook index](../notebooks/README.md) · [Evidence index](../evidence/README.md)

| Location | Role |
|---|---|
| `evidence/archives/HERMES_AutoDL_five_stage_evidence.zip` | Original uploaded five-stage archive, 2,921 manifest payloads |
| `evidence/local/five_stage/` | Local extraction of the archive, excluded from Git to avoid a duplicate payload |
| `results/five_stage/` | Published summary tables, report, figures and provenance for GitHub readers |
| `evidence/autodl_2026-10-25/` | Original AutoDL results, logs and derived analyses with historical internal paths preserved |
| `notebooks/executed/2026-11-18_hermes-five-stage-autodl.ipynb` | Uploaded executed work file, renamed from `hermes-five-stage-autodl-cache-fix (1).ipynb` with identical bytes |
| `notebooks/autodl/hermes-five-stage-autodl-cache-fix.ipynb` | Maintained workflow with permanent shard-count, CSV text and duplicate-option validator fixes |
| `evidence/autodl_2026-10-28/` | Earlier October evidence package |
| `evidence/archives/historical_evidence_supplement.zip` | Three recovered October payloads with hashes matching the historical manifest |
| `scripts/validate_five_stage_evidence.py` | CPU audit of archive integrity, annotations, predictions, checkpoints, statistics, timing events and retained-token sets |
| `evidence/audits/five_stage_local_audit.json` | Machine-readable outcome of the local audit |

The uploaded ZIP contains Python experiment code, JSON annotations, CSV predictions and Markdown analyses. It contains no R scripts.

The five-stage archive SHA-256 is `b8bc4cf8a3b28e6854b2e76b8c0239b12d3b5598ee1a07dafc03d0326a900518`. The executed notebook SHA-256 is `90174597f4132f3b116f3ab1f0d9410b92f655d9017d39b579c741ca1c3e0745`. Both match the supplied files and the archive hash printed in the notebook. The original archive's embedded notebook is an earlier source snapshot. The uploaded executed notebook is the execution record.

Run the current local audit from the project directory with Python, NumPy, pandas and SciPy installed.

```bash
python scripts/validate_five_stage_evidence.py
```

The audit verified every archived payload, all 53 earlier manifest payloads against the existing October evidence, 25 new complete runs, 1,246 video checkpoints and their timing totals, 18 master accuracy rows, task tables, all paired comparisons, 60 interleaved timing runs, and the attention/selection summaries. Run-completion logs agree with their saved completion records. Saved source hashes match the checkout after newline normalization. This is an audit of saved measurements.

## Recovery history and interpretation limits

The executed run required live notebook and runner fixes. Shard question counts are 250, 252, 253, 250, 250, 250, 240, 250, 250 and 250. Samples 301–350 contain 48 annotated videos, with samples 316 and 332 absent. Video IDs differ from sample IDs, so shard membership follows the sample ID in the source video path.

Numeric-looking gold answers require reading prediction CSVs as text. Sample 463, question index 4, repeats the gold text in options A and C. The validator now follows inference's existing first-match gold convention, A. The three runner hashes recorded across sessions reconstruct exactly from the original embedded runner, the CSV text fix, and the duplicate-option fix. They change validation rather than inference. The working notebook sources omit some patches applied through notebook history, so the saved execution record does not demonstrate a fresh Run All replay.

The full benchmark combines October results on samples 201–250 with November measurements for the other shards. Its primary accuracy comparison therefore uses multiple sessions and GPU types. The dedicated interleaved efficiency comparison uses its own matched session. The historical 60.4% memory reduction compares the October 4K and 50K HERMES runs. Both small-budget methods use approximately the same memory in the new matched comparison.

## Historical experiments and decisions

The archived natural DROID screen reviewed 14 candidate pairs and found zero eligible pairs. The associated profiling and filming materials remain historical evidence. The priorities and next steps in this section record decisions at the time. [Archived filming protocol](<reports/2026-11-28 controlled event pair protocol.md>) · [Matched-screen results](<reports/2026-11-28 droid matched event results.md>) · [Interior GPU results](<reports/2026-11-28 droid interior GPU results.md>)

The [research gap map](<reports/HERMES research gap map.md>) and [paper review ledger](<reports/HERMES paper review ledger.csv>) now account for all 51 local PDF files through selective method/evaluation/limitations review, with per-file depth and verified hashes. The [gap register](<reports/HERMES gap register.csv>) separates occupied directions, implementation fixes and conditional research questions. This 19 November review recommends evidence localization and a small corrected-scorer QA diagnostic before selecting a new method; it does not establish a validated original contribution.

The [failure-analysis pilot](FAILURE_PILOT.md) has started with a reproducible CPU casebook. All 2,495 paired outcomes reproduce the audited totals. Thirty target questions span 30 distinct videos, with 150 full-history questions retained for replay. The [review sheet](../results/failure_pilot/evidence_review.csv) is pending because benchmark videos are absent from this checkout. The separate eight-video GPU scorer screen has now completed; its 18-case follow-up queue still needs full support annotation. The builder, source hashes, selection limitations and execution protocol are saved alongside the outputs.

The [new AutoDL notebook](../notebooks/autodl/hermes-causal-scorer-pilot.ipynb) is prepared for a fresh container. A smaller eight-video screen from samples 201–250 defaults to 120 answers across three matched methods, selective downloads, shared features, a mandatory native-attention gate and resumable checkpoints. The maintained workflow has eleven local numerical/safety/monitor tests and separate setup tests. The supplied pre-heartbeat execution completed GPU preflight and QA; the later heartbeat version remains a maintained workflow rather than the preserved execution record.

The user's first AutoDL attempt reached dependency installation and timed out downloading the NVIDIA NCCL wheel before any QA experiment. Notebook setup now separates package-index traffic from turbo proxies, extends HTTP timeouts/retries, limits concurrent downloads and adds an alternate domestic index. Three additional mocked setup tests cover routing and fallback. The recovered execution subsequently completed installation, GPU preflight and all 120 answers; the original setup failure remains part of its recovery history.

Earlier 2–3-hour rental planning ranges were unmeasured and conservative. The completed RTX 4090 screen records 327.028 seconds for its post-model-load phase, including preflight, feature preparation and replay, while excluding installation, downloads, model loading and final packaging. Shared preparation totals 176.394 seconds and all three methods together replay in 54.580 seconds. Total container rental wall time is not established. Use the measured scopes to budget further diagnostics, not as a promise for fresh setup or larger workloads.

1. Complete thesis synthesis around the audited reproduction, component diagnostics and full-benchmark result, including the null accuracy finding.
2. Use the completed scorer, input, cache and visual controls to motivate the TwinPast diagnostic. A deployable improvement still needs validation against a simple baseline and the closest applicable published method.
3. Establish a matched native LLaVA baseline on a feasible, explicitly defined context range if making claims against the base model. Current 50K results use the HERMES pipeline.
4. Verify a clean replay of the maintained notebook. The existing evidence establishes a recovered completed run.
5. Develop an original method or improvement as required by the advisor, after the diagnostic pilot identifies a recoverable failure. Broad EDMI-style reinjection overlaps StreamFlow and is not an established original contribution. The user confirmed on 20 November 2026 that the professor accepts CCF B. Q1 remains mandatory. The user subsequently selected Neurocomputing as the working journal target; use the supplied author guide and the current publication roadmap for preparation. The applicable Q1 database/year and required publication milestone remain unspecified; additional models and workloads depend on the eventual claim and compute budget.

All three historical archival omissions have been recovered in the supplemental ZIP with their original hashes. The old bundles still document the omissions. Raw model weights, videos and full attention tensors are outside this evidence package. Attention tables and selection sets can be checked locally, while rerunning the GPU computation requires the pinned assets and environment.

Related documents are the detailed research log, the dated technical audit and the comprehensive research report. [Research log](research_log.md) · [Technical audit](HERMES_Reproduction_Audit_and_Next_Research_Plan_2026-10-09.md) · [Technical report](HERMES_Comprehensive_Technical_Research_Report.md)

## Publication-target clarification, 20 November 2026

The user clarified that Q1 is mandatory and requested a more attainable alternative to TCSVT. The [alternative journal comparison](<reports/HERMES alternative Q1 journal shortlist.md>) records TOMM as CCF B and Neurocomputing, ESWA and EAAI as CCF C, with separate source-qualified Q1 evidence. Their relative acceptance difficulty was not established. The final venue remains open; whether C journals qualify through Q1 and the applicable quartile database/year remain unspecified.

## Neurocomputing guide intake, 20 November 2026

The supplied 19-page author guide has been archived with its original SHA256 and reviewed across all pages using rendered-page OCR, with critical clauses visually checked. The [requirements and readiness assessment](<reports/Neurocomputing submission requirements and HERMES readiness.md>) separates journal rules from our proposed evidence plan. A regular article remains the preferred route under the original-method requirement. Replication/software tracks exist, with scope and graduation eligibility still to establish. No new GPU result, manuscript submission, quartile verification or acceptance probability is established by this intake.

## Neurocomputing preparation roadmap, 20 November 2026

The user selected Neurocomputing as the working target. The supplied eight-video GPU run has now completed and been audited; it does not establish an original improvement. The [publication roadmap](PUBLICATION_ROADMAP.md) defines ZIP integrity/completion checks, paired QA and cost analysis, evidence-based method-selection branches, novelty checks, budgeted validation and manuscript preparation. The [paper workspace](../paper/neurocomputing/README.md) contains an outline and claim/evidence ledger. Today’s default screen is 40 distinct questions across three methods, producing 120 answers; it is selected development evidence. A validated original contribution remains the main scientific gap.

## Completed causal-scorer pilot and decision, 20 November 2026

The [independent audit](../evidence/audits/causal_pilot_2026-11-20_audit.json) verifies 103 payloads, 24 checkpoints and all 120 predictions. All methods score 24/40; fresh causal versus HERMES changes one wrong choice and no correctness outcomes. Native preflight maximum attention error is zero before/after forced pruning on one 16-frame prefix. HERMES and FIFO predictions match historical replay exactly at this scope. Four HERMES/FIFO correctness discordances split two wins each. Fourteen failures are shared, including three before any eviction. Support visibility and actual failure causes remain unclassified.

The [publication decision](<reports/2026-11-20 causal scorer pilot analysis and publication decision.md>) deprioritizes probe-state reuse as the immediate main contribution and calls for the [next diagnostic protocol](../paper/neurocomputing/next_diagnostic_protocol.md): question-only, recent-4, recent-20, feasible native-prefix and a few verified-support controls. Continue Neurocomputing preparation, but do not launch a full-benchmark grid or claim a publishable new method from this null screen. The archived ZIP and executed notebook preserve the original bytes; compact tables live under `results/causal_pilot_2026-11-20/`. Human support review and original-method validation remain pending.

The [adversarial research plan](../paper/neurocomputing/research_execution_plan.md) records prior-art overlap and scientific gates. Its separate [input diagnostic notebook](../notebooks/autodl/hermes-input-diagnostic.ipynb) has now completed with reused assets; the current decision is below. Eighteen implementation tests and fourteen reused numerical/setup tests pass, with five new saved-evidence audit tests. [Run instructions](INPUT_DIAGNOSTIC.md)

## Completed input diagnostic and revised priority, 20 November 2026

The [audit](../evidence/audits/input_diagnostic_2026-11-20_audit.json) verifies 287 payloads, 200 case checkpoints, 134 answers and 66 explicit skips. Question-only scores 14/40, recent-4 25/40, recent-20 21/40, and native prefix 10/14. All three historical baselines also score 10/14 with identical choices on those native identities. The 26 native skips comprise 22 visual-token-cap cases and four context-limit cases; 40 support-oracle cases were not requested. All eight historical feature sets were verified/reused, and no answer checkpoints were reused. Recorded post-model time is 100.961 seconds, excluding setup/download/model load/final packaging.

Recent-4 has five gains and four regressions versus HERMES, not a validated general improvement. Sample 204/q0 recovers with four recent frames but fails with the full eight-frame uncompressed prefix, before eviction. Sample 203/q2 supplies another uncompressed/recent disagreement. The previously unresolved purple overlay is visible at sample 204, sampled index 69, 138 seconds. These observations prioritize support verification and controlled context/position/chunking interventions over a new retention score or automatically starting past-answer-feedback work. No unique interference cause, oracle QA result or original method is established. [Full analysis and next decision](<reports/2026-11-20 input diagnostic analysis and next decision.md>) · [Results](../results/input_diagnostic_2026-11-20/)

The follow-up [context diagnostic notebook](../notebooks/autodl/hermes-context-diagnostic.ipynb) has now completed. Its design and current run status are in [instructions](CONTEXT_DIAGNOSTIC.md), with fourteen implementation tests and five new saved-evidence audit tests. The latest result and next step are below.

## Completed context diagnostic and stage-attribution gate, 20 November 2026

The [audit](../evidence/audits/context_diagnostic_2026-11-20_audit.json) verifies all 140 payloads, 84 checkpoints, 74 answers and ten planned skips. All 26 comparable historical choices match; 19 answered original/fixed/framewise partition contrasts change zero choices. Five historical feature sets were reused and no answer checkpoints resumed. Original-resolution support candidates are exported; both selected model probes answer correctly. The recorded post-model phase is 75.330 seconds, excluding setup/download/model loading/final packaging.

Opening-frame replacement recovers three full-prefix errors at fixed input length and recent-frame positions (1/6 to 4/6 on six selected cases); local replacement has two recoveries and one regression. The recoveries come from two source videos and do not establish a population gain or deployable original method. Filler is not universally blank or certified neutral. The [analysis](<reports/2026-11-20 context diagnostic analysis and next decision.md>) calls for one [stage-attribution matrix](../paper/neurocomputing/stage_attribution_protocol.md): separate H's role in recent-cache construction from direct historical readout, include a compact recent-only position control and treat existing DSCache-style decoupling as a comparator. Main matrix coverage is 200 development answers at a recent-20 budget. Originality and independent confirmation remain pending.

**Stage attribution complete, 21 November:** The executed run used a strict FP32 reference and same-shape FP16 invariance checks, then completed 200 main answers and four separate long-case answers. All 81 historical choices replayed. Hiding direct history during answer readout with the same contextual cache gained seven answers and lost one (21/40 → 27/40). Compact recent-4 scored 25/40. [Analysis](<reports/2026-11-21 stage attribution analysis and next decision.md>) · [Audited results](../results/stage_attribution_2026-11-21/).

**Matched-boundary control complete:** The primary comparison isolates older-history visibility during recent encoding with the same frame groups, positions and starting cache. The result remains 27/40 versus 25/40, with both wins retained. All 120 required replays pass, and all 200 choices match the earlier run. Next, validate a physically short query cache against compact recent-four and a strong history baseline on source-separated footage. [Analysis](<reports/2026-11-21 matched-boundary results and next decision.md>) · [Audited tables](../results/matched_boundary_2026-11-21/).

**Short query-cache experiment complete:** All 40 saved masked answers match the short path. Median query K/V falls from 46.09 to 9.34 MiB. Median paired saving versus masked readout is 4.45 ms after extraction. Compact recent-four uses the same query bytes and is faster after extraction, with 25 correct versus 27 for short contextual. Freeze the candidate and establish source-separated confirmation. [Analysis](<reports/2026-11-21 short query-cache results and next decision.md>) · [Audited tables](../results/short_query_2026-11-21/).

**Construction selection complete:** Selected two, latest two and attention-mass two each score 26/40. The greedy selector costs 7.82 ms more than latest-two on a median paired question and loses one answer to all-history. Lower first-layer proxy error does not improve aggregate QA on these cases. Retire this selector and run frozen practical controls on different sources. [Analysis](<reports/2026-11-21 construction selection results and next decision.md>).

**Confirmation notebook ready:** The [next AutoDL run](../notebooks/autodl/hermes-short-query-confirmation.ipynb) compares compact recent-four, latest-two and all-history contextual short readout on 30 different benchmark clips. The frozen manifest has 150 questions. Original source overlap is unverified, so this is a clip-disjoint result within the same benchmark. [Protocol](../paper/neurocomputing/short_query_confirmation_protocol.md).

**Frozen confirmation audited:** The v2 ZIP verifies all 450 answers. Compact scores 74/150, latest-two 72/150 and all-history 70/150. The primary difference is −2.67 percentage points with a video-bootstrap interval of −7.33 to +1.33. The point estimate remains negative after omitting any one clip. Keep compact as the baseline and review visual support for the 12 primary discordances. [Analysis](<reports/2026-11-21 short query confirmation analysis.md>) · [Results](../results/short_query_confirmation_2026-11-21/).

**Visual review and chart checks complete:** The audit verifies 35 sheets across 12 discordances. The originals confirm an older-only chart match at 112/q3 and a benchmark value discrepancy at 121/q3. Excluding the discrepancy as an exploratory check leaves all-history 2.01 percentage points below compact recent-four. Next, isolate target matching across time before evaluating any new routing rule. [Analysis](<reports/2026-11-21 confirmation visual review analysis.md>) · [Notes](../results/confirmation_visual_review_2026-11-21/).

**Target-binding experiment complete:** The audit verified 1,800 outcomes across 300 questions and 60 clips. The minimum-score rule scored 147/269 versus 152/269 for mean and 156/269 for recent-only. A correct answer existed in an older window on 33 questions where recent was wrong. The fixed-window oracle scored 189/269. Next, label visual support before changing the verifier or spending on another GPU sweep. [Analysis](<reports/2026-11-22 target binding analysis.md>) · [Audit](../evidence/audits/target_binding_2026-11-22_audit.json).

**Blinded support review complete for one reviewer:** Of 147 reviewed windows, 17 were labeled visible support and 43 were uncertain. Two questions showed clear earlier support and both also showed it in recent frames. The same-clip pilot gate remains unmet. [First-pass findings](<reports/2026-11-23 blinded visual support first pass.md>)

**TwinPast development check complete:** Eleven of 12 frozen pairs had disjoint causal sample windows. All 44 sampled recent frame pairs were identical at decoded RGB resolution. Nine pairs showed clear earlier-evidence contrasts. All 12 inspected pairs are excluded from later confirmation. [CPU audit](<reports/2026-11-23 twinpast development review.md>)

**TwinPast GPU diagnostic complete.** The history swap produced 4/9 paired successes in canonical order and 3/9 in reversed order. Three pairs passed both orders, all on Attribute and Identity Recall. The numeric development gate failed. [GPU audit](<reports/2026-11-23 twinpast gpu diagnostic.md>)

**TwinPast history-only diagnostic complete.** The two-frame condition retained the same three robust pairs. The denser condition produced zero robust historical-state successes on four cases. All 52 score rows and native RGB hashes for 84 input frame slots were verified. [History-only audit](<reports/2026-11-23 twinpast history-only analysis.md>)

**TwinPast 7B check complete.** The stronger checkpoint recovered two historical-state pairs and preserved all three positive controls with exactly matched inputs. The development gate passed. The result concerns supplied earlier evidence without recent context. [7B audit](<reports/2026-11-23 twinpast 7b backbone analysis.md>)

**TwinPast fixed-recent check complete.** The same 2/4 historical-state pairs and 3/3 controls remained robust with recent frames added. All 70 score rows were verified and the predeclared gate passed. [Fixed-recent audit](<reports/2026-11-23 twinpast 7b fixed-recent analysis.md>)

**TwinPast automatic-selection screen complete.** Uniform and relevance passed 3/7 robust pairs each. The history-control rule regressed six branch-order answers and recovered one versus same-frames direct decoding. [Automatic-selection audit](<reports/2026-11-23 twinpast automatic selection analysis.md>)

**TwinPast candidate-pool diagnostic complete.** Broader annotation-guided coverage recovered the bottle and box cases (2/4) versus 0/4 from the capped pool. Curated scores replayed exactly and the advancement criterion passed. [Candidate-pool audit](<reports/2026-11-23 twinpast candidate-pool analysis.md>)

**TwinPast temporal-window screen complete.** Endpoints, individual and uniform scored 0/8 robust pairs. Endpoint branch-order accuracy was 18/32, compared with 17/32 for individual and 13/32 for uniform. [Temporal-window audit](<reports/2026-11-23 twinpast temporal windows analysis.md>)

**TwinPast sub-second evidence check complete.** Two of seven pairs were robust with annotated native-timestamp history, versus zero with uniform history. Neither recovery came from the three pairs whose intervals the 1 FPS pool missed on both branches. [Sub-second audit](<reports/2026-11-23 twinpast subsecond analysis.md>)
