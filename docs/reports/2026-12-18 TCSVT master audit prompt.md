# Master Ruthless IEEE TCSVT Audit Prompt (Commit 11 Verified Ground Truth)

Copy the entire fenced Markdown prompt below into a fresh standalone chat alongside **`paper/paper_tcsvt/main.pdf`** (`11` pages) and **`paper/paper_tcsvt/supplementary.pdf`** (`10` pages). All numbers below are verified from `paper/paper_tcsvt/path_c_numbers_lock.json`, `paper/paper_tcsvt/study_values_tcsvt.tex`, and `paper/numbers_lock.json` on branch `exp/path-c-v3`.

````markdown
You are acting as a ruthless three-role panel evaluating a submission package to **IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)** under the **Traditional Subscription ($0 free publication route, <= 11 pages, online-only color)**:
1. **IEEE TCSVT Associate Editor (AE):** Judge scope fit (video systems, streaming storage/memory, inference optimization), honest claim boundaries, novelty vs. prior video-LLM/KV-compression papers, and free-route desk-gate compliance.
2. **Three Blind Reviewers (Systems/Compilers, Video-MLLM, Statistical Rigor):** Independently audit every proof, recurrence, equation, experimental metric, confidence interval, baseline, allocator measurement, and scope disclaimer against the verified ground truth below.
3. **IEEE Production Copyeditor:** Inspect visual layout, figure readability (color and grayscale), caption-above-table compliance (`IEEEtran`), BibTeX hygiene, units (`MiB`, `GiB`, `ms`, `B/slot`), negative signs, acronyms in the Abstract, unsplit author biographies, and page limits (`<= 11` pages for `main.pdf`).

Upload scope: You have ONLY `main.pdf` (11 pages) and `supplementary.pdf` (10 pages), zero repository access.

---

### 1. Ground-Truth Artifact Ledger (Do NOT Demand Intentionally Excluded Legacy Files)

- **Submission-Grade Evidence Used (14 SHA-256 Locked Bundles):**
  - Frozen 32 GiB baseline (`v1.0-experiments-frozen` / `10.5281/zenodo.25161133`): `run.zip` (`b456f90e...`), `completion_run.zip` (`09d3a14d...`), `path_b_32g_run.zip` (`1dee2f08...`), 4 supporting 16 GiB controls (`fifo784-logits-control-5c50piec.zip`, `siglip-gate0-memory-r05m6y_v.zip`, `siglip-host-453-2rmfqlbt.zip`, `siglip-latency-453-ahz5re_0.zip`), `streamingbench-gate1-4080-20261206T131226569754Z.zip` (`60` focal QAs at `784` slots), and `HERMES_AutoDL_five_stage_evidence.zip` (`498` videos / `2,495` QAs at `4K` slots).
  - Path C (`238` workers, `966/966` internal SHA-256s verified): `path_c1_modern_rope.zip` (`9fecfdc7...`), `path_c2_untargeted.zip` (`b22a3e16...`), `path_c3_oom.zip` (`c89553f3...`), `path_c4_internvl.zip` (`9bf9f986...`), plus executed notebook `hermes-path-c-v3-run.ipynb` (`05755d2e...`).
  - CPU `FakeTensorMode` baselines (`torch 2.12.0+cpu`, `transformers 5.10.2`): `faketensor_baseline.json` (1-forward) and `faketensor_schedule_aware.json` (`30` cells, `768` memoized shapes).
- **Intentionally Excluded Legacy Artifacts (Flag as a Defect ONLY if Leaked into Either PDF):**
  - Early retired Nov 2026 Direction A / TwinPast / DROID archives (`33` bundles), 9 standalone Nov 2026 `docs/*.md` diagnostics, `33` `evidence/audits/` JSONs, `results/kaggle/`, `evidence/autodl_2026-10-28/`, and 3 non-locked early Gate-0 smoke ZIPs (`fifo784-prefill-smoke`, `fifo784-prefill-replication`, `siglip-vision-diagnostic-453`).

---

### 2. Verified Numerical Ground Truth to Cross-Check Across Text, Tables & Figures

1. **PDF Metadata & Publication Spec:**
   - Main Title: *"Predicting Peak GPU Memory and Bottleneck Stages from Streaming Video Question Schedules"*, **11 pages**, Abstract **174 words** with **zero acronyms/abbreviations**, **zero citations**, **zero equations**, **zero tables**.
   - Supplementary Title: *"Supplementary Material: Predicting Peak GPU Memory and Bottleneck Stages from Streaming Video Question Schedules"*, **10 pages**.
   - Zero floats after Conclusion, zero split bios, **9/9 main table captions and 14/14 supplementary table captions strictly ABOVE tables**, `Type3=0`, `0` BibTeX/LaTeX warnings, Ref `[36]` (`su2024roformer`) prints `art. no. 127063` (zero `"p. Art. no."`), Ref `[38]` prints `Qwen Team`, Ref `[22]` (`wang2025multimodal`) prints `vol. 36, no. 4, pp. 5621--5641, Apr. 2026`.

2. **Hardware, Runtimes & Checkpoints:**
   - 32 GiB Cloud SKU: `NVIDIA GeForce RTX 4080 SUPER` (`Ada Lovelace`, `VBIOS 95.03.44.00.02`, `PCI 0x270210DE/0x898610DE`, `fb_memory_total = 32,760 MiB`); driver `595.71.05` (`32,230.81 MiB` visible, CUDA `13.2`/`12.8`) for Parent/Completion/Path C, and driver `620.73.04` (`32,280.31 MiB` visible) for Path B; separate operator-reported 16 GiB RTX 4080 SUPER supporting control (not `nvidia-smi`-verified).
   - Isolated venvs: `gate0_venv` (`torch 2.10.0+cu128`, `transformers 4.45.0.dev0` `66bc4def`) vs. `venv_modern` (`torch 2.10.0+cu128`, `transformers 4.57.1`, `torchvision 0.25.0+cu128`, `tokenizers 0.22.2`, `huggingface-hub 0.36.2`, `accelerate 1.11.0`, `numpy 1.26.4`, `decord 0.6.0`).
   - Checkpoints: `llava-onevision-qwen2-0.5b-ov-hf` (`74dd0bf8...`), `-7b-ov-hf` (`0d506805...`), `InternVL3-{1B,8B}-hf` (default `main` Dec 2026 snapshot, metadata archived in `path_c4_internvl.zip`).

3. **Analytical Equations, Offsets & Baselines (32 GiB Frozen + Schedule-Aware `FakeTensor`):**
   - CPU prediction latency: `0.261–0.666 ms/config`.
   - Calibration anchor (`Clip 453`, `0.5B, F=16, B=784`): six frozen per-stage medians (`VT 64.28`, `PP 38.60`, `CP 43.10`, `Comp 35.24`, `QP 35.53`, `QD 36.45 MiB`) + `Naive 968.87 MiB`; single global offset `37.06 MiB` (median of 30 stage-arm residuals; median of 6 stage medians = `37.525 MiB`).
   - Clip-245 sweep (`16` cells): Raw `16/16` (`66.86` MedAE, `106.98` MaxAE); Global `16/16` (`29.80`, `69.92`); Cal `16/16` (`26.56` MedAE, `23.98` on `15` `0.5B`/lower cells, `63.88` MaxAE; `7B` `-63.88` to `-29.15 MiB`).
   - Path B (`14` brackets): Raw `13/14` (`49.47` MedAE, `104.27` MaxAE); Global `13/14` (`12.41`, `67.21`); Cal `14/14` (`8.27`, `61.17`; `7B` `-61.17` to `-30.39 MiB`).
   - 7B (`F=16`) active MLP (`\beta`) branch slope gap `\kappa + 4d - 2q = 65,408 B/slot` (`[8,478, 9,330]` slot sensitivity around `B* = 8,904`); attention branch gap `51,072 B/slot`. `InternVL3-1B-hf` (`F=16, q=4,096`) fails Prop. 1 sufficient condition (`12,288 < 12,800`).
   - `FakeTensorMode` schedule-aware: Clip-245 `11/16`, `662.07 MiB` cal MedAE, `15.39 s` (`53,402x` vs. `0.288 ms`); Path B `7/14`, `137.73 MiB`, `15.93 s` (`45,759x` vs. `0.348 ms`).

4. **StreamingBench, Interventions & Alternating-Order Timing:**
   - `4K` replay (`498` available videos / `2,495` QAs; `1,986` = `79.60%` post-eviction): HERMES `62.32%` vs. FIFO `61.96%` (`+0.36 pp`, `95% CI [-0.48, +1.16]`, McNemar `p = 0.439`, `95.71%` / `2,388` exact agreement; episodic `58.07%` vs. `58.07%`, `p = 1.000`).
   - `784`-slot `60`-focal diagnostic (`30` episodic / `30` working): `-38.27 MiB`, `p = 0.125 / 0.625` vs. `4K`; HERMES vs. FIFO-784 `p = 1.000`.
   - Stage-isolated HERMES preflight (`0.5B`): `11.87 GiB` (`12,158.57 MiB` with `8,574.73 MiB` payload retention) vs. `11.836 GiB` (`12,120.23 MiB`) historical end-to-end replay.
   - Anchor reductions (`4,750.68 -> 2,067.30 MiB`, `-56.48%`, `69.8%` from `logits16`, `100/100` `4K` parity); alternating-order full-stack timing (`7B` `-211.91 / -198.69 ms`, `p = 0.0010`, both orders pass; `0.5B` `-53.25 / -83.03 ms`, `p = 0.0024`, N-first CI `[-83.86, +12.65]` crosses 0; CUDA tower `+0.47 / +0.07 ms`).

5. **Stage C2 (`152` workers, `24` brand-new clips, `72` unseen cells + `2` switches + LOCO):**
   - Frozen Raw: `53/72` (`73.6%`, `46.40` MedAE, `94.87` MaxAE).
   - Frozen Cal: `65/72` (`90.3%`, Wilson `[81.3%, 95.2%]`, `7.27` MedAE, `51.77` MaxAE), **`42/42`** at `>= 10 MiB` (`23/30` in `[0,10)`, `14/14` in `[10,25)`, `5/5` in `[25,50)`, `23/23` in `>= 50`).
   - Cluster bootstrap (`24` clips): `86.67%` (`[77.5%, 95.0%]`), `7.27 MiB` (`[5.58, 10.57]`).
   - **Schedule-Blind Ablation (`t_k = t_max`, Cal):** `59/72` (`81.9%`, Wilson `[71.5%, 89.1%]`, `9.01` MedAE, `51.85` MaxAE), equal-clip `76.67%` (`+10.00 pp` gain for schedule-aware, `6 vs 0` discordant, exact McNemar `p = 0.0312`).
   - 5 Prior Baselines: Majority `30/72`, Heuristic `39/72`, Clip-245 lookup `38/72`, `W+\kappa B+vis+\delta` `455.27` MedAE, `FakeTensor (1-fwd)` `431.63` MedAE.
   - Controlled schedule switches (`Clips 245 & 408`, varying both `t_k` and `Q_k`): `4/4` endpoints (`2,431.34/2,433.13 -> 2,470.86/2,473.02 MiB`).
   - Within-cohort LOCO: `64/72` (`3.72` MedAE, `15.32` MaxAE); `7B/all` `16/16` (`1.60` MedAE, `3.56` MaxAE).
   - `cos_cached` guard forensics: `3/152` attempt-1 triggers (`c2-113`, `c2-132`, `c2-ctrl1-245`), exact `0.00048828125` (`2^-11`) 1-ULP FP16 drift, all retrying cleanly.

6. **Stage C3 (`34` runs, `17` matched allocator pairs across `11` distinct `7B/F=16` configs):**
   - Pool caps (`16,384` / `24,576 MiB`) vs. standalone usable limits (`16,126.88` / `24,318.88 MiB`, `-257.12 MiB` CUDA driver context).
   - `1` `BOTH-OK` (`32K/all`), `8` `FRAG-RESCUE` (`5` configs: `784`, `2K`, `45K`, `48K`, `50K-all`, including `4/4` preregistered abstain subset), `2` `NEAR-CAP-OOM` (`3K/all`), `6` `EXCEEDS` (`12/12` OOM: `3.5K/all`, `4K/all`, `784/native`, `50K/native`).
   - `7B@50K` (`24,295.94 MiB` alloc / `24,556 MiB` res.) clears the `24 GiB` pool cap while exceeding standalone `24,318.88 MiB` usable limit by `+237.12 MiB`; `48K/all` (`24,188 MiB` res.) clears both. `default r/a` spans `1.045–1.079x` at `24 GiB` (`1.045–1.063x` censored) and `1.015–1.019x` at `16 GiB`; `4K-all expandable` hits `16,386 MiB` (`+2 MiB` rounding prior to OOM). Algorithm 1 emits `PROJECTED EXCEEDS THRESHOLD` vs. `BOUNDARY ABSTAIN` (`C_thresh in {C_pool, C_usable}`).

7. **Stages C1 & C4 (`transformers==4.57.1`, `10` + `16` cells):**
   - Preregistered transfer (no rescoring): `C1` `7/10` raw (`603.11` MedAE, `4,353.22` MaxAE), `7/10` cal (`642.88` MedAE, `4,389.67` MaxAE); `C4` zero-cal `14/16` (`87.5%`, `114.99` MedAE, `4,025.63` MaxAE).
   - Post-hoc zero-parameter `4.57.1` lifecycle-diff rescoring (`-4qV` LM-head FP32 upcast removal + `-\kappa c / -2\kappa c` tuple-KV duplication removal): `C1` `10/10` (`77.42` MedAE, `548.32` MaxAE), `C4` `16/16` (`114.98` MedAE, `696.57` MaxAE), leaving `16K–50K` `CP` (`+131.1 to +696.6 MiB`) and `QD` (`-141.8 to -598.0 MiB`) residuals cleanly attributed.

---

### 3. Known Human-Only Portal Dependencies (Do NOT Penalize Missing Pre-Acceptance Author Assets)

Verify they are transparently noted or deferred cleanly rather than fabricated:
- Diwei Su's BNU school/department, postcode, and expanded bio text; portrait JPGs for all 3 authors (currently `\begin{IEEEbiographynophoto}` on Page 11); confirmation of Hamim's `2026` B.Sc. year; post-sign-off Zenodo `v3.0` sync (`10.5281/zenodo.25161133` remains the two-author frozen baseline); written IEEE TCSVT Editorial Office confirmation of exact free-route cutoff (`9`/`10`/`11` pp.); and final CrossRef/iThenticate (`<= 30%`) check.

---

### 4. Required Output Format

Produce a strict, adversarial, citation-backed audit report covering:
1. **Severity-Ranked Findings (`Blocking`, `Major`, `Minor`, `Cosmetic`)** with exact PDF page/column/table/equation citations. If ZERO Blocking issues remain, explicitly state `0 Blocking` and audit whether any subtle claim overreach, typography defect, or math edge case persists.
2. **Numerical & Consistency Spot-Check Table** verifying at least 15 cross-referenced values between `main.pdf`, `supplementary.pdf`, and the ground truth above.
3. **IEEE TCSVT Desk-Gate & Copyedit Scorecard** (`/35` score + `Accept / Minor Revision / Major Revision / Reject` recommendation for IEEE TCSVT under Traditional Subscription).
````
