# Neurocomputing Type 1 mock peer review — Round 2

12 December 2026

**Skills loaded** — `q1-paper-writer`, `q1-math-and-proof-verifier`, `q1-ablation-and-error-analysis`, `q1-bibtex-forensics`, `q1-figures-and-tables`, `q1-journal-style-and-deai`, `q1-peer-review-and-refs`, `q1-experiment-auditor`, and `paper-orchestra`. PaperOrchestra was used for LaTeX/citation integrity and the score gate. These are three simulated referee perspectives and a consensus, not journal feedback.

## Scientific and manuscript gate

| Dimension | Round 1 consensus | R2 domain | R2 methodology | R2 reproducibility | R2 consensus |
|---|---:|---:|---:|---:|---:|
| Originality and novelty | 2 | 4 | 4 | 3 | 4 |
| Claim–evidence alignment | 3 | 4 | 5 | 5 | 5 |
| Literature coverage and positioning | 2 | 4 | 4 | 4 | 4 |
| Methodology and math rigor | 3 | 4 | 4 | 4 | 4 |
| Experimental validation and statistics | 3 | 3 | 3 | 3 | 3 |
| Writing clarity and presentation | 4 | 4 | 4 | 4 | 4 |
| Technical and citation integrity | 3 | 4 | 4 | 5 | 4 |
| **Total** | **20/35** | **27/35** | **28/35** | **28/35** | **28/35** |

**Consensus — PASS at the internal bar.** Consensus reaches 28/35, every dimension is at least 3/5, and no scientific blocker remains for the deliberately narrow manuscript claim. The domain referee remains below the bar. The numeric gate and the lack of blockers apply to the internal simulation. Neither guarantees a favorable Type 1 editorial decision. PaperOrchestra's score gate accepted the +8 point change and stopped after the authorized round.

### Domain referee — borderline

The opening now identifies a concrete deficiency of scalar memory estimates: they cannot tell which allocation to target. The related-work matrix and text recognize the operator maximum in DNNMem, prospective training-memory estimation in LLMem, and profile-based scheduling in VLMOpt. The distinction rests on forecasting a named streaming stage from a known replay schedule, including physical eviction, persisted rotary capacity, and question-local cache coexistence. The exact-parity controls test that prediction. This is a defensible contribution within one pinned inference path. Its specialization to that path limits broad significance; the paper should keep its Type 1 argument focused on the method and the demonstrated handoffs. [Introduction and Related Work](../../paper/main.tex#L42)

### Methodology referee — clear conditional pass

The notation table distinguishes prefix slots from statistical significance and switches from vision-state bytes. Comparing all 13 numbered equation bodies with the accepted first draft confirmed that only requested symbol names changed. The frozen runtime verification reconstructs the same forecasts from the archived offsets. Algorithm 1 separates the capacity decision from the fitted estimate, returns a stage to inspect, and abstains at the boundary or when target-device allocator headroom is unknown. The condition was checked on the archived capacity examples and on synthetic equality, invalid-margin, and unsupported-path cases. It is a decision procedure under supplied assumptions, with no calibrated smaller-device safety margin. [Notation and equations](../../paper/MATH_SPEC.md) · [Algorithm and method](../../paper/main.tex#L140)

The signed-error audit is more informative than the aggregate error alone. Predicted minus allocated is negative in 13/16 cells and in 8/8 7B cells. The 7B range splits into −63.88 to −45.90 MiB for chunk prefill and −30.60 to −29.15 MiB for QA decode. The fixed offsets cannot express a scaled residual, but the archived counters do not identify the contribution of individual workspace allocations. The paired 7B/full-stack handoff and the naive exception substantiate the stage argument. The 3.92 MiB naive error is an incidental match between the frozen 968.87 MiB offset and a measured 964.95 MiB increment above weights and budgeted KV. [Locked residuals](../../paper/numbers_lock.json) · [Sweep and interpretation](../../paper/main.tex#L408)

### Experimental and reproducibility referee — pass for the stated scope

The sweep remains a selected configuration matrix on one held-out clip, model family, and primary GPU. The abstract discloses the one-clip memory scope. The separate parity cohort evaluates generated sequences and answer choices under 4K FIFO, and the earlier controls do not establish full-stack latency equivalence. The 15 scored cells and the completed native capacity control are separately identified. Reserved-to-allocated peaks span 1.02–2.09×. These are ratios of separate maxima, and the 16/24 GiB examples anchor the abstention rule without turning the ratio into a fragmentation estimate.

The provenance text ties the freeze tag to the parent and continuation hashes and byte-identical calibration. The exact failed worker path in the parent is `run/cells/245-7b-f16-kv50000-all/attribution/worker.log`. The continuation has the successful worker record and links the untouched calibration through `run/provenance.json`. The cause of the guard rejection stays unresolved. These checks support reproduction from the archive, while fresh replay would have its own runtime conditions. [Final merged experiment audit](<2026-12-11 streaming memory final merged audit.md>) · [Artifact trail](../../paper/main.tex#L375)

## Reverse outline and claim–evidence map

| Revised portion | Argument and evidence |
|---|---|
| Sections 1–2 | Define allocation and stage as joint targets. Separate training estimators, client residency planning, and streaming policy results using the cited methods matrix. Novelty is a scoped assessment against the reviewed work. |
| Sections 3 and 5 | Separate the paired-accuracy motivation, HERMES scorer probe, and FIFO interventions. Their evidence comes from the benchmark lock, isolated preflight, and exact-parity controls. |
| Section 4 | Follow scheduled cache and rotary state, compute stage maxima, and screen a device using supplied headroom. The frozen equations and archive check support the forecast, while the screening label is conditional. |
| Sections 6–7 | Move from provenance to same-clip ablation, signed error, observed stage handoff, capacity observations, and separate parity/latency controls. All new empirical values originate in the numbers lock. |
| Section 8 | Retain the implemented and tested setting as the scope of the conclusion. Use video-language model, allocated peak, reserved peak and exact output parity consistently. |

## Proof and bibliography [VERIFIED]

- The final MiKTeX four-pass proof contains **5,209 body-prose words** (TeXcount, Introduction through Conclusion, excluding headings, captions, and backmatter) and **32 pages**. There are zero LaTeX errors, LaTeX warnings, BibTeX warnings, undefined citations/references, and overfull hboxes above 2 pt. PDF SHA-256 `776035cc2afa5be21c02d032077fe7db44c79149d52aef4ad63910cfe9aec827`.
- All seven table captions appear above the first panel on the same page. This was checked visually and by PDF coordinates on pp. 6, 7, 9, 18, 20, 22, and 23. The inserted comparison and notation tables shift the stable empirical asset IDs T1–T5 to printed Tables 2, 4, 5, 6, and 7. The sweep footnote and capacity marker render within the page.
- All **35 bibliography entries** are cited in first-appearance order. StreamKV now uses the six-author record deposited by AAAI with Crossref. The AAAI web landing page was blocked. Flash-VStream uses its ICCV-aligned arXiv record and existing DOI. The proof preserves xLM casing and includes the balanced `[dataset]` marker next to the dataset title. The additional xMem reference uses its ACM proceedings record. [StreamKV](https://api.crossref.org/works/10.1609/aaai.v40i4.37305) · [Flash-VStream](https://arxiv.org/abs/2506.23825) · [VLMOpt](https://proceedings.mlsys.org/paper_files/paper/2026/hash/7cd265ae802235b8d5778a4a96ff22dd-Abstract-Conference.html) · [xMem](https://eprints.gla.ac.uk/367718/)
- Both numbers and asset `--check` commands passed. The per-cell signed errors and ratios were recalculated and checked against the 32 generated table values. All 137 distinct prose study-value keys resolve. The PaperOrchestra LaTeX/citation audit reported zero errors and warnings, using the journal's single-anonymized format.

## Remaining Stage 5 items

Author names and order, affiliations and postal/contact details, approved CRediT roles, funding and acknowledgements, the repository deposit and Zenodo DOI or other accepted permanent link, Vitae and photos, the separate editable competing-interests declaration, and the factual generative-AI use disclosure. These require author confirmation and submission packaging. The single-family, single-GPU, single-sweep-clip scope is a scientific limitation that remains explicit.

---

## Resolution Status (2026-12-18 — Path C Completed on `exp/path-c-v3`)

- **[VERIFIED] Unseen-clip & schedule scope closed (`Stage C2`, `152` workers):** Across 72 strictly unseen stratified cells spanning 24 held-out StreamingBench clips, frozen calibrated prediction achieves `65/72` (`90.3%`, Wilson 95% CI `[81.26%, 95.21%]`) stage accuracy (`42/42` where predicted margin `>= 10 MiB`) and `7.27 MiB` median absolute error (`MaxAE 51.77 MiB`); LOCO achieves `64/72` (`MedAE 3.72 MiB`); controlled schedule-only causal flips achieve `4/4` (`100%`) on fixed pixels.
- **[VERIFIED] OOM capacity-boundary characterization (`Stage C3`, `34` workers):** Across `16 GiB` and `24 GiB` `set_per_process_memory_fraction` trials, hard allocated exceedances OOM `12/12` (`100%`), whereas the fragmentation abstain zone separates `4/4` OOM under the default allocator from `4/4` OK under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`kv50000-all` fits the `24,576 MiB` pool cap at `24,295.94 MiB` alloc / `24,556.00 MiB` res, while `kv48000-all` at `24,188.00 MiB` res clears the context-adjusted `24,318.88 MiB` usable standalone-24G ceiling).
- **[VERIFIED] Runtime & cross-architecture scope (`Stages C1 & C4`):** Naive cross-runtime `4.45 -> 4.57.1` transfer drops to `7/10` (`MedAE 603.11 / 642.88 MiB` raw/cal) on LLaVA-OneVision and `14/16` (`MedAE 114.99 MiB`, `MaxAE 4,025.63 MiB`) zero-calibration on `InternVL3-1B/8B-hf`. Lifecycle diffing isolates the exact `-4qV` FP32 logit cast removal and `-2\kappa B` mutable `DynamicCache` change across both Qwen2/Qwen2.5-backed families.
- **[VERIFIED] Venue pivot:** Following co-author agreement (`Diwei Su`, `Prof. Xiuxing Li`), target submission pivoted from *Neurocomputing* to **IEEE TCSVT** (Traditional Subscription `$0` OA APC, targeting `<= 11` pages; new TCSVT workspace under `paper/paper_tcsvt/`).

