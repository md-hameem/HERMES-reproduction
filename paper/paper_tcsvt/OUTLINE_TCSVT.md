# IEEE TCSVT Manuscript Outline & `<= 11`-Page Budget

**Target Venue:** *IEEE Transactions on Circuits and Systems for Video Technology (IEEE TCSVT)* — Regular Transactions Paper (Traditional Subscription `$0` OA APC, online-only color, `IEEEtran` two-column journal format).  
**Hard Page Ceiling:** Target **10.5–11.0 pages** (staying strictly `<= 11` pages so mandatory over-length fees starting on Page 12 remain `$0`, pending editorial-office confirmation of the Page 9 vs. Page 12 threshold discrepancy).  
**Unified Narrative Spine (per Co-Author Directive — Diwei Su & Prof. Xiuxing Li):** One cohesive story centered on **schedule-aware tensor-lifecycle accounting** as the diagnostic and predictive lens that (1) predicts peak allocated GPU memory and bottleneck transitions across streaming video-LLM workloads, (2) guides orthogonal memory-saving interventions and allocator configuration (`expandable_segments:True`), and (3) pinpoints exact byte-level runtime lifecycle changes (`-4qV`, `-2\kappa B`) across Transformers releases and model families.

---

## Page-by-Page Allocation (`IEEEtran` 2-Column, 11.0 Pages Total)

| Section | Target Budget | Core Content, Visuals & Exact Scope |
|---|---:|---|
| **Title, Authors, Abstract & Keywords** | **0.45 pp** | 150–200 word self-contained Abstract (zero abbreviations, citations, equations, or tables) following Diwei's 4-part arc; 3–4 EDICS/domain keywords. |
| **I. Introduction** | **1.15 pp** | Cohesive 4-paragraph problem-motivation-contribution arc (merging Intro ¶1–¶2 seamlessly); why KV cache budgets fail to isolate streaming peaks; why short-prefix / `FakeTensor` tracing misses long-horizon schedule coexistence; 4 crisp TCSVT-aligned contributions + Fig. 1 (`fig1_lifecycle_overview.pdf`, `7.16 in`). |
| **II. Related Work** | **0.85 pp** | Streaming video MLLMs & KV compression; GPU memory modeling / static shape & `FakeTensor` estimation vs. multi-stage replay; PyTorch allocator fragmentation; 2–3 verified 2025–2026 TCSVT video-LLM efficiency papers (read and verify before citing). Explicit distinction table/paragraph vs. prior work. |
| **III. Accuracy-Neutral FIFO Regime & Empirical Lifecycle Bottlenecks** | **0.95 pp** | Condensed StreamingBench evaluation (`2,495` QA / `498` videos: HERMES-784 `62.32%` vs. FIFO-784 `61.96%`, McNemar `p = 0.439`, 95.71% correctness agreement) justifying focus on deterministic FIFO; stage-isolated empirical probe revealing the 3 overlapping `4.45` transient bottlenecks (`logits32`, per-layer RoPE, `3x tuple KV`) + compact `tab1_study_matrix.tex`. |
| **IV. Schedule-Aware Tensor-Lifecycle Model** | **2.20 pp** | Formal streaming schedule & discrete stage-peak equations (`Eqs. 1–13`), compact tensor-lifetime accounting summary, Proposition 1 / Lemma 1 crossover analysis (`B*` regime transitions), model-implied vs. calibrated boundary regimes, Algorithm 1 (`EXCEEDS` capacity screen + `BOUNDARY ABSTAIN`, zero unvalidated `PROJECTED SAFE`), and `fig2_stage_crossover_mitigations.pdf` (`3.5 in`). |
| **V. Bottleneck-Guided Interventions & Allocator Co-Design** | **1.10 pp** | Three targeted interventions (`logits16`, `shared_rope` + `31,744`-slot compaction guard, `capture_mode`), exact greedy token parity (`100/100` on 50 questions at `4K` slots, `120/120` across 10 deterministic pairs × 12 runs, exact Wilcoxon host latency), 1-ULP `cos_cached` fail-closed forensics (`c2-113`, `c2-132`), and `tab2_calibration_mitigations.tex`. |
| **VI. Experimental Validation** | **2.75 pp** | Unified evaluation across Path A/B (16 clip-245 + 14 transition cells + Table 7 baselines) and Path C (`238/238` workers on 32 GiB RTX 4080 SUPER cloud SKU): (A) **C2 Unseen Generalization (`72` cells / 24 clips, LOCO, 5 baselines, margin bins)** + **`4/4` Controlled Causal Flips** (`fig3_c2_generalization.pdf`, `tab3_c2_generalization.tex`); (B) **C3 16/24 GiB OOM & Allocator Fragmentation** (`fig4_c3_oom_allocator.pdf`, `tab4_c3_oom_summary.tex`, explicit `pool_cap` vs. `257.12 MiB` context-adjusted `usable_cap`); (C) **C1 (`4.57.1`) & C4 (`InternVL3-1B/8B-hf`) Cross-Runtime/Arch Accounting** (`fig5_c1_c4_runtime_arch.pdf`, `tab5_c1_c4_transfer.tex`), strictly separating preregistered results from the zero-parameter post-hoc `-4qV`/`-2\kappa B` lifecycle-diff audit. |
| **VII. Threats to Validity, Limitations & Conclusion** | **0.55 pp** | Single decoder family (`Qwen2`/`Qwen2.5`), 32 GiB non-retail cloud SKU provenance, allocator `pool_cap` vs. driver context boundary, runtime-coupled interventions (`RoPE` sharing on `4.45`), and concise conclusion. |
| **Acknowledgments, References & IEEE Biographies** | **1.00 pp** | IEEE CASS generative-AI disclosure inside Acknowledgments; ~32–38 verified BibTeX references (`IEEEtran.bst`); 3 concise `IEEEbiography` blocks + portrait photos inside the `<= 11.0`-page envelope. |
| **Total Main Paper** | **11.00 pp** | Target range **10.5–11.0 pages** (`0` overfull hboxes, `<= 11` hard fee ceiling). |

---

## Supplementary Material PDF Offload List (`IEEEtran` Companion)

To hold the main paper cleanly at `<= 11` pages without losing auditability, move secondary/exhaustive tables into the companion **Supplementary PDF**:
1. **S1:** Full 498-video / 2,495-question StreamingBench sub-category table (HERMES-784 vs. FIFO-784 parity across all 18 tasks, moving old `Table 2`).
2. **S2:** Extended 32 GiB Path A/B per-cell & per-stage tables (16 clip-245 cells + 14 transition-targeted cells + full `FakeTensor` single-forward & schedule-aware benchmark comparison).
3. **S3 (`supp_tables/supp_tab_c2_72cells.tex`):** Complete 72-row C2 unseen-clip ledger + 4-row controlled schedule-flip table + LOCO residuals.
4. **S4 (`supp_tables/supp_tab_c3_34runs.tex`):** Complete 34-row C3 `16 GiB / 24 GiB` OOM & allocator matrix (`r1`/`r2` repeatability, `stage_at_oom`, `pool_cap`, `effective_usable_cap`).
5. **S5 (`supp_tables/supp_tab_c1_c4_cells.tex`):** Complete 10-row C1 (`OneVision 4.57.1`) and 16-row C4 (`InternVL3-1B/8B-hf`) per-stage measured vs. predicted breakdown (preregistered + zero-parameter post-hoc `4.57.1` lifecycle diff).
6. **S6 (`supp_tables/supp_tab_cos_cached.tex`):** Live `cos_cached` 1-ULP FP16 byte-diff forensics (`c2-113`, `c2-132`).
