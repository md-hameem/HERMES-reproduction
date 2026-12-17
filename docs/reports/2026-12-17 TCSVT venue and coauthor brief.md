# IEEE TCSVT Venue Pivot, Co-Author Directives & Free-Route Specification (Planning Brief)

**Date:** 2026-12-18 (updated after Path C GPU completion on `exp/path-c-v3`)  
**Branch / Scope:** `exp/path-c-v3` (IEEE TCSVT development inside `paper/paper_tcsvt/`; frozen `paper/` Neurocomputing baseline, `calibration.json`, `evidence/archives/streaming-memory-32g-2026-12-11/`, `main`, and protected tags untouched)  
**Finalized / Locked Post-Path-C Target Venue:** **IEEE Transactions on Circuits and Systems for Video Technology (`IEEE TCSVT`) — Regular Transactions Paper, Traditional Subscription / `$0` Free Publication Route**

> **Path C Completion & Scope Alignment (`[VERIFIED]`):** All `238/238` Path C GPU workers (`C1`–`C4`, `966/966` archive SHA-256s `bad=0`) finished on a cloud-SKU 32 GiB RTX 4080 SUPER (`fb_memory_total = 32,760 MiB`, PyTorch `32,230.81 MiB`, driver `595.71.05`, CUDA `13.2`/`12.8`, VBIOS `95.03.44.00.02`, PCI `0x270210DE / 0x898610DE`). In the IEEE TCSVT reconstruction (`paper/paper_tcsvt/`), drop naive cross-runtime transfer claims (`C1` naive = `7/10`, `603.11 / 642.88 MiB`; `C4` zero-cal = `14/16`, `114.99 MiB`) and frame the analytical model as schedule-aware tensor-lifecycle accounting that exposes exact byte-level runtime diffs (`-4qV` and `-2κB`), while explicitly reporting C3's PyTorch pool-cap vs. `257.12 MiB` CUDA driver context boundary (`kv48000-all` `24,188 <= 24,318.88 MiB` context-safe on standalone 24 GiB) and non-retail 32 GiB cloud-SKU provenance.

---

## 1. Venue Pivot & Target Ranking

- **Co-Author Directive (`Diwei Su` + `Prof. Xiuxing Li`):** Target a stronger multimodal/AI/video journal with **IF > 10** instead of *Neurocomputing*, and perform one larger narrative reconstruction directly into the final venue format once Path C completes (do not rewrite `paper/main.tex` twice).
- **Hard Venue Exclusion — Exclude IEEE TMM:** Prof. Xiuxing Li's group has already submitted several manuscripts to *IEEE Transactions on Multimedia* (`IEEE TMM`) in this calendar year, increasing editorial-volume rejection risk for the corresponding author.
- **Finalized / Locked Target (`IEEE TCSVT` — Traditional Subscription / `$0` Free Publication Route):**
  - Web of Science / 2025 JCR IF ~10.8 (some trackers/Wikipedia cite 11.1; Scopus impact score ~11.15), Q1, ISSN `1051-8215` (print) / `1558-2205` (online), EiC Shan Liu (Tencent), single-blind review, aligned with video understanding, storage, and hardware/software video systems `[HYPOTHESIS: external Web of Science / Scopus metadata to be re-verified at submission]`.
  - **Previously evaluated backup candidates (retained only as fallback notes):** *Information Fusion*, *IEEE TKDE*, *IEEE TCYB* (*Pattern Recognition* noted as ~9.1 and less systems-aligned).
- **Local LaTeX Template & Toolchain Readiness `[VERIFIED]`:**
  - `C:\Users\Hamim\Downloads\IEEE-Transactions-LaTeX2e-templates-and-instructions.zip` (`607,664` bytes) contains `IEEEtran.cls`, `bare_jrnl_new_sample4.tex`, `bare_jrnl_new_sample4.pdf`, `New_IEEEtran_how-to.tex`, `New_IEEEtran_how-to.pdf`, and `fig1.png`.
  - `kpsewhich IEEEtran.bst` resolves locally to `C:/Users/Hamim/AppData/Local/Programs/MiKTeX/bibtex/bst/ieeetran/IEEEtran.bst`.
  - Local IEEE PDF references saved in `Downloads/`: `Guidelines for Authors _ IEEE CASS.pdf` (`792,387` B) and `TCSVT Manuscript Submission Guide _ IEEE CASS.pdf` (`433,267` B).
  - **Now Ready Inside `paper/paper_tcsvt/`:** Path C experiments are complete (`efad2a1`); `IEEEtran.cls` + unified TCSVT lock, figures, tables, and `<= 11`-page manuscript are organized strictly under `paper/paper_tcsvt/` so the frozen Neurocomputing baseline in `paper/` remains untouched.

---

## 2. Strict `$0` Free Publication Route & TCSVT Desk-Gate Constraints

- **Publishing & Color Options (`$0` Fee Route):**
  - Select **traditional subscription publishing** (`$0` Open-Access APC; decline Hybrid OA — 2027 APC is US `$2,995`, no student discounts).
  - Select **online-only color** (grayscale print; decline print color fees `$1,045–$3,135 + $62.50/image` and optional print reprints). Rebuild all vector PDF figures cleanly for exact IEEE column widths (`3.5 in` single-column / `7.16 in` double-column), verify grayscale legibility, and validate through the IEEE Graphics Checker Tool.
- **Page Limit & Free-Page Cutoff Discrepancy (Confirm by Email Before Final Layout):**
  - Hard cap: **14 pages** two-column `IEEEtran` (including figures, tables, references, biographies, and portraits).
  - **Discrepancy to confirm in writing with the TCSVT editorial office before layout freeze:** IEEE CASS guidelines state over-length charges begin on **Page 12**, the Transactions Paper policy also references **$175/page in excess of 9 pages** if voluntary page charges are declined, and a Sept 2026 special-section CFP references **beyond Page 10**.
  - **Target length:** **9–11 pages** in `IEEEtran` (ideally ≤ 10–11 pages pending written editorial confirmation), moving secondary tables/artifacts (e.g., `Table 2` HERMES-vs.-FIFO reproduction, extended per-clip logs, full raw tables) into Supplementary Material. Confirm whether a separate supplementary PDF is accepted on `https://ieee.atyponrex.com/journal/TCSVT`.
- **Abstract & Structure Rules:**
  - Single paragraph, **150–200 words** target (IEEE general guide: 150–250 words), self-contained, **zero abbreviations/acronyms, zero footnotes, zero citations, zero displayed equations, zero tables**; include 3–4 non-repeating EDICS / index keywords.
  - Explicitly address TCSVT's four mandatory contribution dimensions in the Introduction/Method: (1) problem & contribution, (2) why novel, (3) closest literature, and (4) exact technical distinction (cite 2–3 verified 2025–2026 TCSVT VLM-efficiency papers only after direct reading—zero fabricated citations).
- **CrossRef Similarity Check (`<= 30%`):**
  - Audit self-overlap against public GitHub `README.md` / `OUTLINE.md` / Zenodo `v2.0` text (`"Preprint submitted to Elsevier"` footer must be removed cleanly; keep single-blind repo disclosure `HERMES-reproduction` consistent).
- **AI Disclosure Placement:**
  - Per IEEE CASS policy, move the generative-AI disclosure into **Acknowledgments**, naming exact systems (`ChatGPT`, `OpenAI Codex`, `Gemini`, `Google Antigravity`), sections touched, and level of use (editing/grammar vs. code/draft assistance).

---

## 3. Co-Author Feedback & Exact PDF Annotations (`manuscript_preview_v2.pdf`)

### WeChat Directives (`Diwei Su` & `Prof. Xiuxing Li`)
1. **Reply #1 (`Diwei Su`):** Approved running Path C GPU experiments; noted the current draft reads **fragmented**; requested a **larger narrative reconstruction** organized cleanly around the core innovation (**schedule-aware tensor-lifecycle model -> efficiency**) before final polishing.
2. **Reply #2 (`Diwei Su` + `Prof. Xiuxing Li`):** Aim for an IF > 10 journal (e.g., TCSVT, PR, etc.), **exclude TMM**, and execute one unified reconstruction directly into `IEEEtran` after Path C finishes.

### Exact Page-1 PDF Annotations by `苏迪威` (2026-12-16, on `manuscript_preview_v2.pdf`)
1. **Abstract (224-word v2 abstract at review time):** Reorganize into a crisp **4-part arc**: (1) 1 sentence context -> (2) 1–2 sentences prior limitations -> (3) 2–3 sentences core idea -> (4) concise advantages/efficiency gains; cut dense metric overload.
2. **Introduction ¶1 end** (*"Peak allocated memory depends on the point in the replay where the largest set of live tensors coexists."*): Abrupt transition — merge ¶1 and ¶2 into one cohesive problem paragraph.
3. **Introduction ¶2 start** (*"Consider changing only the number of visual logit rows written by the language model."*): Connection between KV-cache budgeting and our tensor-lifecycle contribution is unclear; rephrase concisely as problem framing before specifics.

---

## 4. Live-Repo Sanity Check & Pending Human Action Items

- **Live `paper/` State Read-Only Audit `[VERIFIED]` (`main` @ `6cfe4db` / `exp/path-c-v3`):**
  - `paper/submission_package/manuscript_preview.pdf`: **`25` pages** compiled from `paper/main.tex` (`694` lines).
  - `PROJECTED SAFE`: **0 matches** in `paper/main.tex` (Algorithm 1 returns `BOUNDARY ABSTAIN (target-device allocator verification required)` whenever $\widehat{M} \le C_{\mathrm{dev}}$, matching line 649).
  - Post-hoc `>= 25 MiB` cutoff: **0 matches** in `paper/main.tex` (lines 75 & 662 report the three `0.5B` cells whose measured leads fell below worst-case residuals directly).
  - Unnumbered tensor-lifetime table (`Stage tensor-lifetime accounting (pinned runtime 66bc4def)`): **present** in Section 4.2 (`paper/main.tex:318-334`).
  - Current abstract (`paper/abstract.tex`): **`239` words** / dense Path A+B summary in `cas-sc` format (still awaits post-Path-C `IEEEtran` 4-part rewrite).
- **Pending Human / Co-Author & Editorial Gates (Tracked in `author_checklist.md`):**
  1. **TCSVT Editorial-Office Email Check:** Confirm in writing the exact `$0` free-page cutoff (`9/10/12` discrepancy) and Supplementary Material PDF acceptance on `https://ieee.atyponrex.com/journal/TCSVT` before final `IEEEtran` layout freeze (`IEEE TCSVT` itself is finalized and locked as the target journal).
  2. **Diwei Su:** BNU school/department name, postal code, updated 50–70 word IEEE bio, and high-res portrait `.jpg`.
  3. **Mohammad Hamim:** High-res portrait `.jpg` and confirmation of `B.Sc.` graduation year **`2026`** in [vitae.txt](../paper/submission_package/vitae.txt#L2).
  4. **Prof. Xiuxing Li:** High-res portrait `.jpg` and final submission sign-off.
  5. **Post-Path-C Archive Minting:** Mint Zenodo `v3.0` (`10.5281/zenodo.25161133` currently 2-author `v2.0`) and sync 3-author `CITATION.cff` + Reference `[35]` only during the post-Path-C manuscript merge.
