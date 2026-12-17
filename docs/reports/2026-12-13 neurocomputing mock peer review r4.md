# Neurocomputing Type 1 mock review, round 4

13 December 2026 · exp/path-b-v2 · [CAS manuscript](../../paper/main.tex) · [Proof](../../paper/submission_package/manuscript_preview.pdf)

**[HYPOTHESIS] Scientific pass at bounded scope, 30/35. Submission on hold.** Three simulated referee perspectives from one system, without independent human blinding. This is an internal editorial judgment, not an acceptance probability. The internal bar is 28, no dimension below 3 and no blocking scientific issue. Administrative holds remain separate.

## Comparison

[VERIFIED] Previous scorecards are [R1](<2026-12-12 neurocomputing mock peer review.md>), [R2](<2026-12-12 neurocomputing mock peer review r2.md>) and [R3](<2026-12-13 neurocomputing mock peer review r3.md>). [HYPOTHESIS] R4 uses the median per dimension.

| Dimension | R1 | R2 | R3 | Domain | Theory | Audit | R4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Originality | 2 | 4 | 4 | 3 | 4 | 4 | 4 |
| Claim alignment | 3 | 5 | 5 | 5 | 5 | 4 | 5 |
| Literature | 2 | 4 | 4 | 4 | 4 | 4 | 4 |
| Methodology | 3 | 4 | 5 | 5 | 5 | 4 | 5 |
| Experimental validation | 3 | 3 | 3 | 4 | 4 | 3 | 4 |
| Writing | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| Technical and citation integrity | 3 | 4 | 4 | 4 | 4 | 5 | 4 |
| **Total** | **20** | **28** | **29** | **29** | **30** | **28** | **30** |

[HYPOTHESIS] Only validation earns an extra point. The additional data test predicted transitions and the timing of the complete stack. The method, closest predictors and underlying architecture have not changed. Three checks make the stage claim stronger than aggregate agreement alone.

### Referee A · Domain and originality · minor revision

[VERIFIED] Section 6.6 and Table 8 hold scale, frame cap, policy and budget fixed in the final contrast. Clips 408 and 227 have different winning stages. Section 4 separates the analytic estimator from the deployment screen.

[HYPOTHESIS] This is the paper's strongest answer to the objection that the stack combines familiar techniques. A weights-plus-budget estimator cannot distinguish these forecasts. The contrast does not establish superiority to every liveness estimator. The baseline cannot emit stage labels at all. Table 1 is a qualitative comparison. Avoid any novelty claim about inventing the individual optimizations. The proceedings and software references were retained. A targeted [Qwen2 technical report](https://arxiv.org/abs/2407.10671) lookup did not establish a replacement publication. Citation-order checks do not revalidate every DOI.

### Referee B · Theory and measurement · minor revision

[VERIFIED] The [prospective plan](<2026-12-13 Path B CPU preregistration.md>) chose endpoints using predicted margins. The smallest measured lead is 1.90 MiB. All additional larger-scale signed errors are negative. The median absolute error of 8.27 MiB applies to the targeted cohort. The original median is 26.56 MiB.

[HYPOTHESIS] These cohorts have different difficulty and cannot support an improved-error trend. A small total peak error puts no general bound on runner-up ordering. Endpoint success is compatible with a misplaced onset or extra reversals inside a bracket. The observed negative bias argues against using the forecast as a hard upper bound. The allocation-versus-reservation distinction in Section 7.1 is necessary even if every stage matches.

### Referee C · Evidence and statistics · major caution, narrow pass

[VERIFIED] [Session audit](<2026-12-13 Path B 32g execution audit.md>), Table 9 and the [validator](../../scripts/validate_path_b_evidence.py) distinguish paired medians from marginal medians. Each order resamples 6 repeat pairs. All questions involve ingestion. Session A used a different driver from the original sweep. The calibration hash stayed fixed. The original guard rejection remains disclosed.

[HYPOTHESIS] The two orders help with drift but cannot exclude autocorrelation, thermal effects or interference. Percentile intervals with this few units have coarse support. The two throughput measures are functions of the same duration. Streaming and total latency share almost their entire interval. These are correlated outcomes without a family-wise guarantee. Ingestion is a plausible location for the gain. Assigning it to a particular intervention would exceed the evidence. Output agreement measures reproducibility under these settings, not improved QA accuracy.

## Revision priorities

- **Blocking before submission** — complete author identity, declarations, biographies and archival identifier, then clear all human checks. No scientific blocker under the narrow claim.
- **Major** — preserve separate cohort denominators in all summaries. If space is limited, keep the signed bias, small winning margin, selection rule and visual-active restriction ahead of secondary throughput metrics. Avoid converting the screen into a physical fit guarantee.
- **Minor** — inspect Figure 5 and Tables 8–9 at journal proof size. Keep the full scale and units visible in either panel if reproduced separately.

## Reverse outline of revisions

| Passage | Core message | Function |
|---|---|---|
| Abstract | Original transfer, schedule contrast and bounded timing effect | State scope and outcomes |
| 6.1 additional session | Same software and offsets, different driver | Identify provenance |
| 6.6 paragraphs 1–3 | Endpoint selection, fixed-configuration contrast, separate errors | Test dependence on schedule |
| 6.7 paragraphs 1–3 | Clock boundaries, paired unit, order-specific results | Separate ingestion and QA evidence |
| 7.2 and 8 | Long inputs, one family and tier, one timing clip | Bound conclusions |

## Claim-to-evidence map

| Claim | Evidence | Status |
|---|---|---|
| 30/30 stage matches | Tables 5 and 8, [lock](../../paper/numbers_lock.json) | [VERIFIED] Descriptive total only |
| 6 switched brackets and fixed-configuration contrast | Figure 5a, Table 8 | [VERIFIED] Endpoints only |
| Larger-scale TTFT and rate changes | Figure 5b, Table 9 | [VERIFIED] Timed schedule only |
| 120 exact paired outputs | Validator and Session A receipts | [VERIFIED] Repeated comparisons |
| Physical smaller-device fit or causal attribution | No corresponding measurement | [HYPOTHESIS] Excluded |

**Tools applied** — q1-paper-writer, q1-figures-and-tables, q1-journal-style-and-deai, q1-latex-and-submission-pack, q1-peer-review-and-refs and supplementary nature-figure guidance.

---

## Resolution Status (2026-12-18 — Path C Completed on `exp/path-c-v3`)

- **[VERIFIED] Superseded by Path C empirical closure (`238/238` workers, `966/966` SHA-256 verified) and IEEE TCSVT venue pivot:**
  - `C2` provides 72 unseen stratified evaluations (`90.3%` stage acc, `7.27 MiB` MedAE), LOCO (`64/72`, `3.72 MiB`), and `4/4` controlled schedule-only causal flips.
  - `C3` characterizes 16/24 GiB OOM boundaries and `expandable_segments:True` rescue (`4/4` OOM default vs. `4/4` OK expandable in the fragmentation zone; explicit `pool_cap` vs. `257.12 MiB`-adjusted `usable_cap`).
  - `C1` (`4.57.1` OneVision) and `C4` (`InternVL3-1B/8B-hf`) isolate exact `-4qV` and `-2\kappa B` lifecycle changes rather than claiming naive cross-runtime transfer.
  - Target venue pivoted cleanly from *Neurocomputing* to **IEEE TCSVT** (`paper/paper_tcsvt/`), keeping frozen `paper/` Neurocomputing files intact until the single unified `IEEEtran` reconstruction.

