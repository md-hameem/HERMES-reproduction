# Neurocomputing Type 1 mock peer review, round 3

13 December 2026 • Path A • Local manuscript, 19-page CAS proof

**Internal verdict — 29/35, scientific pass at narrow scope, submission on hold.** This is a simulation of three blinded perspectives by one reviewer system. The scores are judgments, not external referee reports or a journal acceptance probability. The internal rule requires at least 28, no dimension below 3 and no blocking scientific item. Separate administrative checks still block submission. The [saved journal assessment](Neurocomputing%20submission%20requirements%20and%20HERMES%20readiness.md) asks for a substantial, original contribution directly relevant to neural networks or learning systems. The numerical rubric is internal.

## Scorecard

Prior rounds follow [round 2](2026-12-12%20neurocomputing%20mock%20peer%20review%20r2.md). Round 3 uses the dimension-wise median. No points for proposed measurements.

| Criterion | R1 | R2 | Domain | Theory | Audit | R3 |
|---|---:|---:|---:|---:|---:|---:|
| Originality | 2 | 4 | 3 | 4 | 4 | 4 |
| Claim–evidence alignment | 3 | 5 | 5 | 5 | 5 | 5 |
| Literature positioning | 2 | 4 | 4 | 4 | 4 | 4 |
| Methodology and rigor | 3 | 4 | 4 | 5 | 5 | 5 |
| Experimental validation | 3 | 3 | 3 | 3 | 3 | 3 |
| Writing and presentation | 4 | 4 | 4 | 4 | 4 | 4 |
| Technical and citation integrity | 3 | 4 | 4 | 4 | 5 | 4 |
| **Total** | **20** | **28** | **27** | **29** | **30** | **29** |

The single point reflects the explicit residue-dependent proof, falsifiable counterexample to monotonicity, and executable decision rule. Rigor here concerns correctness within stated assumptions. The scan uses the same model as the proof and supplies no independent validation. Better typesetting and two new comparison rows do not by themselves earn a higher novelty or literature rating.

## Referee 1 — streaming systems and editorial fit

**Major revision, 27.** The strongest desk-rejection argument remains that an implementation-specific tensor inventory and familiar storage changes look like an engineering note. The defensible contribution is predicting which allocation wins before replay as position state, slot retention and temporary query state diverge. Remove that claim and the stack alone would not clear the Type 1 bar. Section 2.3 and Table 1 (main.tex 96–130) now separate training-memory estimation from tier placement and streaming eviction. [xMem](https://arxiv.org/abs/2510.21048) uses dynamic CPU analysis. [FlexGen](https://proceedings.mlr.press/v202/sheng23a.html) schedules offloading. Neither comparison is a matched performance trial. Read NR narrowly. The work cannot claim to beat other planners on their workloads.

**Minor.** Table 1 is readable but dense. Reference [24] renders xLM in the proof and BBL. Existing numbered records are retained. This targeted check is not a new bibliographic audit of all 35 publications.

## Referee 2 — theory and method

**Minor revision, 29.** Section 4.4 and [MATH_SPEC](../../paper/MATH_SPEC.md) distinguish a strict slope criterion from a guaranteed physical crossing. The latter would be false for a short schedule or growing table. At fixed residue the unaligned mask branch can outrun attention. Ignoring it changes the condition. The transient win at 16,330 and sustained win at 16,335 illustrate the danger of binary search. The short-budget scale contrast applies to the stack at F=16. On 7B at 4K, tower minus chunk is +66.685 MiB for logits alone and −574.038 MiB for the stack. Only the latter has a measured sweep counterpart.

**Major limit.** The seven fitted constants summarize related arms from one schedule. They cannot identify invariant runtime costs. A small comparator residual in one configuration cannot demonstrate that its underlying decomposition is right. Likewise, the full model's aggregate advantage does not prove per-cell superiority. Algorithm 1 (main.tex 388–418) tests strict slack after caller-supplied allowance. No calibrated reserve distribution or OOM guarantee follows. **Minor.** Preserve the distinction between the asymptotic bound and enumerated onset if shortening the proof.

## Referee 3 — evidence, reproducibility and compliance

**Minor scientific revision, administrative hold, 30.** [VERIFIED] The lock separates 15 scored configurations from 16 observations including the capacity control. Median absolute errors are 23.98 and 26.56 MiB respectively. All stage labels agree, yet every sweep cell shares one video. The 100 paired model-question comparisons measure output identity, not 100 independent memory trials. The linked continuation preserves the original lean result. A successful retry cannot resolve the cause of a prior rotary-buffer rejection. The order-specific capture audit does not establish equivalence, throughput or full-stack latency.

**Major limit.** Reference-line crossings on one primary GPU are not observed outcomes on lower-capacity GPUs. CPU screening tests verify decisions conditional on headroom, not allocator behavior. **Minor.** The draft PDF author field is legible but still illustrative. Replace all personal metadata, biographies and deposit details before submission.

## Reverse outline and evidence boundary

| Sections | Role | Check and limit |
|---|---|---|
| 1–2 | Explain the prospective target and nearest precedents | Table 1 compares scope, not benchmark rankings |
| 3 | Motivate a transient-memory model | Paired StreamingBench outcomes and isolated HERMES probe do not establish FIFO accuracy superiority |
| 4 | Derive stages and screen configurations | Frozen predictor, handoffs lock and CPU screen tests. No reserve fit |
| 5 | Explain guarded interventions | Exact parity is empirical under the pinned path |
| 6 | Test prediction and controls | Tables 4–7 separate calibration, sweep, parity and supporting GPU controls |
| 7–8 | Bound interpretation | One family, one primary GPU and one sweep clip |

**Residual decision.** No scientific blocker for this conditional forecast. Cross-family transfer, hardware portability, schedule-level prediction variability, actual target-device capacity safety and full-stack latency remain outside the evidence (Path B). No new GPU result is inferred. The only current submission blockers are author placeholders, vitae and declarations/deposit. Keep the package local.

---

## Resolution Status (2026-12-18 — Path C Completed on `exp/path-c-v3`)

- **[VERIFIED] Path C execution (`238/238` workers, `966/966` archive SHA-256 verified) resolves the empirical evidence gaps noted above:**
  - *Schedule-level & unseen-clip variability (`C2`):* `65/72` (`90.3%`, `7.27 MiB` MedAE) frozen transfer and `64/72` (`3.72 MiB` MedAE) LOCO across 24 unseen clips, plus `4/4` controlled schedule-only causal flips.
  - *Target-device OOM boundary & allocator fragmentation (`C3`):* `12/12` OOM on hard allocated exceedances and `4/4` OOM vs. `4/4` rescue via `expandable_segments:True` in the fragmentation zone (`16 GiB` and `24 GiB` `set_per_process_memory_fraction` pool caps, with `257.12 MiB` CUDA driver context accounted separately).
  - *Cross-runtime (`4.57.1`, `C1`) & cross-VLM (`InternVL3-1B/8B-hf`, `C4`):* Naive frozen transfer does not hold across runtimes (`C1`: `7/10`; `C4`: `14/16`, `MaxAE 4,025.63 MiB`) because `transformers>=4.46`/`4.57.1` drops FP32 logit upcasting (`-4qV`) and legacy `3x KV` tuple duplication (`-2\kappa B` via mutable `DynamicCache`), which accounting isolates cleanly across both Qwen2/Qwen2.5-backed VLM stacks.
- **[VERIFIED] Remaining non-experimental deliverables:** Reconstruct manuscript directly into `IEEEtran` (`<= 11` pages) for **IEEE TCSVT** (finalized target journal) and collect co-author portrait photos / Diwei Su bio details / B.Sc. year confirmation.

