# Changelog

All notable reproduction, evidence, control, and documentation changes for this project are recorded here. Dates use the evidence-update date; older sections are retained as historical milestones rather than rewritten.

## 2026-12-18 — Path C completion (`exp/path-c-v3`) & `IEEE TCSVT` phase setup

- Archived and verified all 4 Path C AutoDL evidence ZIPs (`238/238` workers, `dry=false`, `966/966` internal SHA-256s `bad=0`) and executed notebook under `evidence/archives/path-c-v3-2026-12-18/` on non-retail cloud-SKU 32 GiB RTX 4080 SUPER (`32,760 MiB`, driver `595.71.05`, CUDA `13.2`/`12.8`, VBIOS `95.03.44.00.02`, PCI `0x270210DE / 0x898610DE`), syncing `scripts/path_c_c3_worker.py` (`15/15` `c3/manifest.json` script hashes matched; Commit `c22d658`).
- Verified C2 unseen generalization (`65/72` = `90.3%`, `[81.26%, 95.21%]`, `7.27 MiB` MedAE; `42/42` = `100%` at margin `>= 10 MiB`; `4/4` causal schedule flips; `64/72` LOCO `3.72 MiB`), C2 `cos_cached` 1-ULP FP16 drift forensics (`c2-113`, `c2-132`), C3 `16/24` GiB OOM vs. `expandable_segments:True` rescue (separating `16,384 / 24,576` PyTorch pool cap from `257.12 MiB` CUDA driver context -> `kv48000-all` `24,188 <= 24,318.88 MiB` standalone-24G safe; `7B @ 50K` fits pool cap only with `all` + `expandable_segments:True`), and C1 (`7/10`) / C4 (`14/16`, `114.99 MiB`) `transformers==4.57.1` lifecycle diffs (`-4qV` & `-2κB`).
- Hardened fresh-clone portability (`sys.path` root insertion in `scripts/path_c_common.py`, `torchvision==0.25.0+cu128` + `numpy==1.26.4` in `hermes-path-c-v3.ipynb`, Commit `efad2a1`) and set up the IEEE TCSVT workspace (`paper/paper_tcsvt/`).

## 2026-11-28 — DROID temporal evidence experiments

- Archived and audited the six-scene run. All 48 parity checks passed. The selector scored 5/12 robust scene-question pairs and matched all question-only first/last predictions.
- Screened 14 episodes for interior evidence. The annotation-guided window covered all seven eligible clips versus five for the best static window.
- Archived the 56-score interior GPU comparison. Center-three scored 6/7 clips correct in both option orders versus 5/7 for annotated access. All 14 parity checks passed.
- Recovered 19 public RLDS records for the matched-event follow-up and recorded all 14 pair rejections.
- Added the controlled filming and review protocol to the publication plan.

## 2026-11-27 — TwinPast matched refinement

- Archived the executed notebook and recomputed 96 answer scores across eight matched development pairs. Both local refinements scored 0/8 robust pairs. Coarse uniform scored 1/8.
- Reviewed the selected frames from 16 branches and audited the fixed-frame readout follow-up. All 64 direct scores replayed exactly. The observation readout recovered no robust pairs.
- Ran the CPU boundary-coverage test. The combined ranking and sampling rule increased final-interval coverage from 0/12 to 8/12 at the same answer-frame budget.
- Archived the boundary GPU comparison. All 64 baseline scores replayed exactly. The boundary method recovered zero robust pairs and lost the coarse uniform baseline's only robust pair.
- Audited 96 scores for the controlled DROID pilot. The restored cue yielded 4/6 robust pairs. Identical-input controls replayed exactly.
- Audited the seven-pair DROID natural-history run. It verified 114 input frames and 28 exact uniform repeats. The annotated arm recovered one robust pair.
- Audited 84 DROID earlier-state masking scores. The target mask recovered no robust pairs and lost the pair both comparators solved.
- Audited 84 DROID terminal-context scores and 28 exact baseline replays. Robust scores were 6/7, 5/7 and 1/7 at three, seven and ten frames.
- Audited the 56-score DROID swap. It improved 23/28 gold margins and exchanged one robust pair for another after 28 exact baseline replays.
- Archived and audited the 112-score DROID terminal-attention experiment. The annotation-guided mask recovered three robust pairs and preserved the causal control's only robust pair.

## 2026-11-23 — TwinPast capability studies and automatic-selection results

- Archived and audited the fixed-recent 0.5B run, history-only follow-up, exact-frame 7B replay, and 7B fixed-recent and automatic-selection runs.
- Verified that 7B preserved both historical-state recoveries and all three positive controls when recent frames were added to curated histories.
- Recomputed all six automatic method paths. Uniform and relevance each passed 3/7 robust pairs. The history-control rule recovered one and regressed six branch-order answers versus direct decoding on the same frames.
- Ran and audited the four-pair candidate-pool diagnostic. The annotated dense pool recovered two pairs versus zero from the capped pool under a fixed ten-frame answer budget.
- Archived and audited the eight-pair temporal-window screen. All arms passed zero robust pairs, and six annotated branches lacked an interval-matched frame in the 1 FPS pool.
- Archived the sub-second check. It recovered 2/7 robust pairs with annotated inputs. All archived uniform scores reproduced exactly.

## 2026-11-23 — Blinded support review and TwinPast development screen

- Verified the 147-window review packet and preserved the executed CPU notebook. Recorded the single-reviewer labels and the two cases with clear earlier evidence, both also visible in the latest window.
- Pinned 12 TwinPast development pairs. Verified 44 matching recent frames at decoded RGB resolution across 11 checked pairs and recorded nine clear earlier-evidence contrasts. Defined the next paired GPU diagnostic.
- Updated the project status, publication roadmap, manuscript outline, research log, and evidence and notebook indexes.

## 2026-11-22 — Target-binding experiment and verifier audit

- Audited 1,800 outcomes across 300 questions. The weaker-score rule scored 147/269, versus 152/269 for mean and 156/269 for recent-only, on the fixed eligible subset.
- Replayed the saved scores. Binding-only ranking reproduced every weaker-score choice, and A/B option order reversed the binding margin sign in 815 of 1,264 windows.

## 2026-11-21 — Audited frozen short query confirmation

- Verified the completed v2 ZIP, all 450 answers and the registered comparison. Compact recent-four scores 74/150 versus all-history short readout at 70/150.
- Published paired outcomes, video sensitivity and the decision to inspect discordant visual evidence before developing another rule.

## 2026-11-21 — Completed construction selection evidence

- Verified 240 answers, 80 reference replays and paired cost and accuracy. The selector ties both simple rules at 26/40 and adds cost versus recency.
- Preserved the evidence ZIP and documented the decision to retire the scorer and evaluate simpler contextual controls on different footage.

## 2026-11-21 — Completed short query-cache evidence

- Preserved the uploaded ZIP and executed notebook. Verified 160 answers, 320 timed calls and all 120 required baseline replays.
- Reconstructed extraction-adjusted paired timing and confirmed that all 40 masked answers match the short path. Documented the source-separated confirmation gate.

## 2026-11-21 — Short query-cache AutoDL notebook

- Added a four-arm development comparison of physical history removal. It records actual query and decode positions, preserves the three baseline replay checks, and reports query bytes, answer latency and extraction time separately.
- Passed local notebook and CPU reference checks. The AutoDL result is pending.

## 2026-11-21 — Completed matched-boundary control

- Preserved the uploaded ZIP and executed notebook. Audited 274 payloads, 200 checkpoints, 120 required replays and matched construction traces.
- Confirmed the two construction wins under matched grouping and zero choice changes from the previous run. Documented the short query-cache experiment and independent confirmation plan.

## 2026-11-21 — Completed stage-attribution evidence

- Preserved the supplied evidence ZIP and executed notebook. Verified 271 payloads, 204 checkpoints and 81 historical replays.
- Recorded that masking direct history with the same contextualized cache moves accuracy from 21/40 to 27/40, versus 25/40 for compact recent-four.
- Published the paired counts, numerical validation details and matched-boundary next experiment.

## 2026-11-21 — Revised stage-attribution preflight

- The first AutoDL attempt stopped before QA on a single FP16 tensor entry outside the K/V tolerance.
- Added an FP32 reference pass, a separate FP16 K/V tolerance and per-layer diagnostics that are saved before the comparison can stop the run. The new work directory preserves the first attempt.
- Passed 16 local tests, including the two precision passes and rejection of an injected history leak. AutoDL verification is pending.

## 2026-11-20 — Stage-attribution AutoDL notebook

- Added a self-contained, resumable 200-answer construction/readout matrix with four separate optional long-case answers and existing verified asset/environment reuse.
- Added instance-local causal H masks covering every layer and question/decode call, independent-construction and physically removed-history numerical references, source-cache checks and strict per-question historical replay gates.
- Recorded shared control-cache preparation/residency separately from per-answer metrics; protected factor/position/source maps and kept compact-reference and long-case scopes explicit.
- Passed fourteen local numerical/safety/notebook tests, including the real answer path and mismatch-on-resume protection. Complete GPU execution and scientific outcomes remain pending; no original-method claim is made.

## 2026-11-20 — Completed context diagnostic intake and stage decision

- Preserved uploaded context ZIP/notebook bytes under canonical archive/executed paths; kept extraction ignored and published compact original/derived tables and source review images.
- Added a standard-library independent validator and five rejection/control tests. Verified 140 payloads, 84 checkpoints, 74 answers, ten skips, all 26 comparable replay choices and 19 answer-stable chunk-partition contrasts.
- Documented three fixed-position full-prefix recoveries, a local-filler regression and two successful analyst support probes without population/oracle/original-method claims.
- Updated current research/paper/status documents and defined a bounded construction-versus-readout attribution protocol with an existing decoupling comparator. No new stage runner, broad benchmark or submission was produced.

## 2026-11-20 — Targeted AutoDL context diagnostic notebook

- Added an upload-alone, resumable context/partition notebook for seven selected questions: 84 arm records and up to 74 default answers, with explicit candidate/context skips.
- Added original/fixed/framewise replay controls, equal-length replacements preserving recent-frame token positions, explicit repeated source-slot maps and historical replay checks. Filler neutrality and human-oracle status are not assumed.
- Included source-only review pages and original-resolution images for two analyst-selected support candidates. Reused pinned environment/asset verification, stage/heartbeat logging, safe checkpoint/config handling and final evidence packaging.
- Passed fourteen local tests, including CPU native-decoder numerical partition checks, counterfactual execution/resume and headless notebook cells. Complete GPU execution and scientific effects remain pending.

## 2026-11-20 — Completed input diagnostic intake and analysis

- Preserved the uploaded ZIP/notebook under canonical archive/executed paths with unchanged hashes; kept the full extraction ignored and published compact original/derived tables plus two unchanged review images.
- Added an independent saved-evidence validator and five rejection/control tests. Verified 287 payloads, 200 checkpoints, 134 answers, 66 explicit skips, original feature reuse and exact-subset historical comparisons without executing archived code.
- Recorded question-only 14/40, recent-4 25/40, recent-20 21/40 and native 10/14, matching historical baselines on the native subset. No support-oracle answers were requested.
- Located the sampled 204/q3 overlay and documented an unpruned 204/q0 input-extent recovery. Prioritized controlled support/context/position tests while preserving regressions; no original-method or population gain claim is made.
- Updated current status, instructions, paper plans/claims, technical Markdown reports and research log. The maintained runner/notebook and historical execution bytes remain unchanged.

## 2026-11-20 — AutoDL input/capability diagnostic notebook

- Added an upload-alone notebook and reproducible builder for 120 mandatory fresh-state question-only/recent-frame answers, explicitly feasible uncompressed prefixes and optional human-verified support inputs.
- Added verified historical video/feature/environment reuse, missing-video-only downloads, pinned sparse source setup with retries, stage/liveness output, question checkpoints, native skip reasons and final failure/success evidence packaging.
- Added complete original sampled-prefix review pages for seven priority cases, pending support annotations and exact-subset historical paired comparisons. No original-method or same-session speed claim is made.
- Passed eighteen new local tests, including native small-decoder numerical checks and headless execution of all notebook cells; eleven reused utility and three setup tests also passed. Complete fresh AutoDL GPU execution remains pending.

## 2026-11-20 — Adversarial research and publication plan

- Added a gated research execution plan with reviewer objections, support/capability tests, conditional feedback/retention hypotheses, matched controls, independent confirmation and compute stopping rules.
- Rechecked primary sources and recorded MemInStream's direct overlap with evidence-solvability/necessity diagnostics, plus selective-access and memory-method overlaps. Controls are not claimed as original contributions.
- Linked the plan from current paper/status documents and corrected one stale pre-pilot QA statement. No new notebook, original method, GPU result or submission was produced in this planning step.

## 2026-11-20 — Completed causal scorer pilot intake and publication decision

- Moved the uploaded ZIP to the canonical evidence archive and the uploaded notebook to dated executed records, preserving exact bytes. Kept the full extraction local/ignored and published compact original/derived tables.
- Added an independent standard-library validator and five evidence-rejection tests. Verified 103 payloads, 24 checkpoints, 120 predictions, exported tables/timings and exact historical FIFO/HERMES replay.
- Recorded all methods at 24/40, zero correctness changes from fresh causal scoring, and three shared failures before any eviction. Native GPU preflight passed on its checked prefix.
- Updated current indexes, research log, audit, technical reports and paper claim ledger. Added an 18-case review queue and a next diagnostic protocol; a validated original method remains pending for Neurocomputing.
- Replaced unmeasured planning assumptions with scoped observed timings where available. No claim of a whole-system speedup, general accuracy benefit or publication readiness is made.

## 2026-11-20 — AutoDL startup and download visibility

- Recorded a user report of more than ten minutes without visible run-cell output; the actual remote process/network state remains unconfirmed.
- Added immediate stage messages, dataset byte-range progress, feature-chunk progress and a 30-second heartbeat with a separate progress JSON file. Liveness is distinguished from successful work.
- Added monitor lifecycle/failure tests and a frozen progress snapshot in the evidence archive. Launched the embedded runner unbuffered and regenerated the main notebook.

## 2026-11-20 — Neurocomputing manuscript preparation roadmap

- Recorded Neurocomputing as the user's working target and the latest AutoDL run as planned for today, with no new completed results supplied.
- Added a post-run roadmap covering package auditing, decision branches, original-method selection, matched validation and submission preparation.
- Added a paper workspace with manuscript outline and a claim/evidence ledger, leaving all unmeasured method/results claims pending.

## 2026-11-20 — Neurocomputing author-guide intake

- Archived the supplied 19-page guide for authors with exact file hash and reading provenance.
- Added a page-referenced submission checklist and HERMES readiness assessment covering regular, replication and software routes; editable sources; abstract/keywords/highlights; data sharing; AI disclosure; and figures.
- Kept original-method, quartile and institutional-eligibility checks distinct from journal formatting. No manuscript submission or new GPU result was produced.

## 2026-11-20 — Advisor publication-category confirmation

- Recorded the user's report that the professor accepts CCF B and retained Q1 as the journal objective.
- Prioritized TCSVT using the supplied CCF B classification and previously retrieved publisher JIF Q1 evidence. Kept other venues conditional on scope and ranking checks.
- Updated the publication strategy, catalogue interpretation, project status, README and literature-note crossreference. The Q1/B condition logic, applicable quartile database/year and recognition milestone remain unspecified. No new ranking search or GPU result is claimed.

## 2026-11-19 — Literature gap register and diagnostic pilot

- Added a review ledger for all 51 local PDF files, a 39-entry gap register, detailed source notes and a publication strategy with the supplied CCF catalogue.
- Updated the technical report's historical EDMI proposal with StreamFlow's implemented attention-guided memory-injection overlap. Originality remains unverified for conditional candidates.
- Started a CPU-only failure pilot with validated joins for all 2,495 HERMES/FIFO predictions and 30 outcome-selected cases across distinct videos. Full conversations preserve 150 questions for replay.
- Added a reproducible standard-library builder, identity/selection safeguard tests, source provenance and a human evidence-review sheet. Existing review entries are preserved on regeneration.
- Documented evidence-review, sampling, causal-scorer and separate history-feedback controls. Video inspection and GPU treatments remain pending; no new accuracy improvement is claimed.
- Added a self-contained fresh-container AutoDL notebook for an eight-video, three-method causal-scorer screen, with pinned isolated setup, sparse source checkout, selective ZIP downloads and full-archive fallback.
- Added shared-feature ingestion, a layerwise native causal scorer, mandatory GPU preflight, atomic checkpoints, contact sheets and hashed evidence packaging. Nine CPU tests and notebook flow validation pass; complete AutoDL execution remains pending.
- Documented unmeasured RTX 4090 planning ranges, the optional four-video screen, soft-budget boundaries, resumption and evidence-download steps across the README, notebook index, project status and pilot protocol.
- Recorded the first AutoDL setup failure, a timeout downloading the NCCL dependency. Separated domestic package downloads from turbo proxies, added longer timeouts/retries and index fallback, and cached GitHub source separately. Added three mocked routing/fallback tests; GPU QA remains pending.

## 2026-11-19 — Five-stage intake, full-benchmark audit and organization

### Repository organization

- Collected AutoDL/Kaggle workflows, historical notebooks and execution records under `notebooks/` with an index.
- Collected original AutoDL evidence under dated `evidence/` directories and archived the original ZIP once under `evidence/archives/`.
- Excluded the local full ZIP extraction under `evidence/local/` from Git and published compact summary tables and figures under `results/five_stage/`.
- Moved the chronological log, experimental figures and related papers under `docs/`, and historical Kaggle outputs under `results/kaggle/` and `logs/kaggle/`.
- Updated validator defaults, the maintained AutoDL notebook, Markdown links and the Word report for the new paths. Removed generated bytecode from Git tracking.

### Added

- Original `evidence/archives/HERMES_AutoDL_five_stage_evidence.zip` with 2,921 manifest payloads, a local extraction and compact published summaries.
- Executed work file organized under `notebooks/executed/2026-11-18_hermes-five-stage-autodl.ipynb`, preserving its uploaded bytes.
- Independent `scripts/validate_five_stage_evidence.py`, machine-readable audit in `evidence/audits/five_stage_local_audit.json`, and current index in `docs/PROJECT_STATUS.md`.
- `evidence/archives/historical_evidence_supplement.zip` with the three old omitted artifacts verified against their original manifest.

### Verified findings

- All five execution stages completed. Full HERMES/FIFO comparison covers 498 videos and 2,495 questions per method.
- HERMES 4K scores 1,555/2,495, 62.3246%. FIFO 4K scores 1,546/2,495, 61.9639%. Difference +0.3607 pp, clustered 95% interval −0.4810 to +1.1628 pp, exploratory exact paired p = 0.43944.
- Samples 251–300 generalization, five configurations, and four separate component ablations completed. All four ablation intervals include zero.
- Real-video current-versus-native attention cosine is 0.5593 and retained-set Jaccard is 0.6503.
- All 60 interleaved timing runs validated. Median video wall time is 165.883 s HERMES and 164.079 s FIFO, with approximately 4.689 GiB peak allocated memory for both.
- All 25 new complete runs and 1,246 per-video checkpoints validate against annotations, configuration/source hashes and completion logs. All 53 October payloads are identical to the previous local evidence.

### Changed

- README, research log, technical audit and Markdown/Word research report updated for the completed five-stage study.
- Maintained notebook incorporates dynamic shard counts, CSV text preservation and duplicate-option validation consistent with inference's first-match gold convention.
- Evidence and executed-notebook paths are marked for exact-byte preservation in Git attributes.

### Remaining limits

- Uploaded execution sources omit live recovery patches, and a clean Run All replay remains unverified.
- Full accuracy combines sessions/hardware through deliberate reuse of October samples 201–250.
- Native full-prefix LLaVA and corrected-attention QA treatments remain unmeasured. EDMI remains a proposal.

## 2026-10-28 — Final AutoDL Controls and Evidence Audit

### Added

- Executed final AutoDL control workflow in `notebooks/autodl/hermes-final-autodl.ipynb`.
- Extracted `evidence/autodl_2026-10-28/` with raw repeat/FIFO CSVs, logs, scripts, paired analyses, attention metrics, figures, provenance, and `exports/final/master_manifest_sha256.csv`.
- Added `scripts/validate_final_evidence.py`, an independent validator for manifest hashes, question identity, seven prediction files, recomputed accuracy/efficiency, paired statistics, attention artifacts, FIFO source isolation, final summaries, figures, and executed-notebook state.
- Added same-hardware HERMES KV=4000/6000 repeat predictions and budget-matched FIFO KV=4000/6000 predictions.
- Added pseudo-query attention differential outputs for current manual, causal-masked frozen-hidden, and native transformer attention.

### Findings

- Original AutoDL HERMES: 57.6% at 4K and 6K; 55.2% at 50K.
- AutoDL repeats: 57.2% at both 4K and 6K, with 4–5 changed choices and three correctness changes per budget. Same-environment nondeterminism is now demonstrated.
- FIFO matches HERMES aggregate accuracy at both budgets: exact paired p = 1.000 for 4K and 6K.
- HERMES/FIFO versus 50K remains an observed +2.4-point subset difference, not statistically conclusive (paired p ≈ 0.210).
- Manual pseudo-query attention is an approximation, not native-equivalent: mean cosine similarity is 0.637 current-versus-native and 0.724 causal-frozen-versus-native.
- Peak allocated memory and maximum cache reductions are stable; median TTFT varies between sessions and should not be overinterpreted as a single-process measurement.

### Known issues

- The uploaded final evidence directory verifies 53 payload files, but the original `HERMES_AutoDL_final_evidence.zip` byte stream is not present locally.
- Three files referenced by the embedded historical manifest were omitted from the final bundle: `evidence/autodl_2026-10-25/exports/figures/accuracy_50.png`, `evidence/autodl_2026-10-25/exports/figures/paired_differences_50.png`, and `evidence/autodl_2026-10-25/exports/hermes_50_by_task.csv`.
- The executed final notebook differs from repository commit `af79580` through AutoDL network setup, direct PyTorch wheel installation, and a `DynamicCache` compatibility patch for the native attention reference. Outputs remain internally validated, but the run should not be described as an unmodified one-click execution of that commit.

## 2026-10-26 — AutoDL Efficiency Extraction

### Added

- `scripts/extract_efficiency.py` and hash-checked exports under `evidence/autodl_2026-10-25/exports/efficiency/`.
- Question-level, video-level, and summary TTFT/memory/cache tables derived from the three preserved AutoDL logs.

### Findings

- Every original AutoDL run has 250 TTFT values, 829 chunks, and 11,434 encoded frames.
- 4K reduces peak allocated memory by 60.4% and maximum cache length by 92.0% relative to the 50K near-uncompressed HERMES control.
- TTFT is not end-to-end latency, reserved memory was not logged, and encoding/compression durations are not isolated.

## 2026-10-25 — AutoDL Preservation and Kaggle Comparison

### Added

- Fresh three-budget AutoDL generation preserved separately under `evidence/autodl_2026-10-25/HERMES/results/`, `evidence/autodl_2026-10-25/logs/`, and `evidence/audits/`.
- Positional Kaggle–AutoDL comparison using validated `(video_id, qa_index)` keys.

### Findings

- AutoDL accuracy: 57.6% at 4K and 6K; 55.2% at 50K.
- Kaggle-to-AutoDL changes: 4K has three choice changes and three correctness reversals; 6K has ten choice changes and nine correctness reversals; 50K is identical.
- The small cross-platform differences were plausible nondeterminism but remained unproven until the 28 October same-environment repeats.

## 2026-10-16 — Comprehensive Technical Research Report

### Added

- `docs/HERMES_Comprehensive_Technical_Research_Report.md` with literature taxonomy, paper-level technical reviews, HERMES mechanism analysis, cross-paper comparison, research gaps, and the EDMI research proposal.

### Changed

- The EDMI proposal was explicitly marked as an unvalidated research idea contingent on native controls, component ablations, and compressed-only failure analysis.

## 2026-10-13 — Artifact Intake and Paired-Analysis Verification

### Added

- Local intake and verification of 43 Kaggle artifact files, including six 10-video budget CSVs, the 50-video 4K CSV, aggregate result tables, figures, and inference logs.

### Findings

- Raw-row recomputation confirmed 57.2% at 4K and 6K and 55.2% at 50K for the preserved Kaggle generation.
- The 50-video paired table showed 4, 13, and 15 discordant questions for 4K–6K, 4K–50K, and 6K–50K respectively.
- Historical 6K and 50K Kaggle logs remained missing locally, so their memory/TTFT values could not be re-parsed.

## 2026-10-09 — Reproduction Audit and Next Research Plan

### Added

- `docs/HERMES_Reproduction_Audit_and_Next_Research_Plan_2026-10-09.md` as the living technical audit.
- Evidence-grading framework, chronology, source review, dataset representativeness analysis, statistical guidance, risk register, phased controls, and next research plan.

### Findings

- The project was assessed as a successful subset reproduction and systems study, but not yet a complete component-level reproduction.
- Missing native non-HERMES controls, unresolved source-fidelity questions, single-shard generalization, and uninstrumented efficiency boundaries were recorded as major limitations.
