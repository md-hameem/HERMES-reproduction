# Path C CPU Preregistration Report (Workstreams C0–C5)

> **Post-Execution Closure (2026-12-18 — Path C Completed, `[VERIFIED]`):** Stages **C1–C4 (`238/238` workers, `dry=false`)** completed cleanly on AutoDL 32 GiB RTX 4080 SUPER (`fb_memory_total = 32,760 MiB`, driver `595.71.05`, VBIOS `95.03.44.00.02`, PCI `0x270210DE / 0x898610DE`), and all 4 evidence archives (`966/966` files, `bad=0`) + `hermes-path-c-v3-run.ipynb` are verified under [`evidence/archives/path-c-v3-2026-12-18/`](../../evidence/archives/path-c-v3-2026-12-18/). Pre-run predictions below are preserved verbatim for full preregistration provenance (optional stock-24 GiB `--stage c5` remains an optional future run).

**Date:** 2026-12-17 (pre-launch hardening & audit closure)  
**Branch:** `exp/path-c-v3` (forked cleanly from `main` at `6cfe4db`)  
**Protected baselines (unchanged):** `v1.0-experiments-frozen` (`1db4bc1`), `v1.0-path-a-paper-ready` (`4d879de`), `v2.0-paper-submission` (`cb78c91`), `paper/`, `calibration.json`, `evidence/`, `scripts/streaming_memory_model.py`, and `results/faketensor_baseline.json`

---

## 1. Frozen Artifact & Matrix Digests [VERIFIED]

| Artifact | Bytes | SHA-256 | Role |
|---|---:|---|---|
| `scripts/path_c1_matrix.json` | 10,590 | `5f067ca2d9ffe1e5b1a2baf32585fa6cf3d2c37e82242066b1037a3b24d1e0aa` | C1 dynamic-RoPE ($J=0$, `transformers==4.57.1`) (`10` cells, `20` workers) |
| `scripts/path_c2_matrix.json` | 122,397 | `f2674102f2c5ae0726490e50287dd4c5c81290941e39bdef42cb9982af4b0f6d` | C2 `72` untargeted (`24` unseen clips) + `4` controlled pairs (`152` workers) |
| `scripts/path_c3_oom_matrix.json` | 35,192 | `78cf8afaaf089515c93cb40a89638a131efa162ee46dff3272de0801eb04fba3` | C3 margin-spaced 16/24 GiB OOM matrix (`11` cells, `34` workers) |
| `scripts/path_c4_matrix.json` | 28,611 | `f1718cfed4642bd10d36ca3989251652f3f0c0c9773b0b20d0a9cd594a8429ff` | C4 `InternVL3-1B-hf` + `8B-hf` (`16` cells, `32` workers, Lemma 1 tagged) |
| `scripts/path_c5_stock24g_matrix.json` | 10,240 | `cf77c3d16646a871947e66029d41c3472552094ca699cabcb74285c30f384af4` | C5 optional retail 24 GiB RTX 4090 replication (`10` cells, `14` workers) |
| `results/faketensor_baseline.json` | 11,500 | `693c8c4e8620ddd13d448b8219f79efbd6097d9d69cdde06a842bcff45e299a3` | C0 isolated single-forward `FakeTensorMode` baseline (frozen) |
| `results/faketensor_schedule_aware.json` | 17,989 | `6c2988e2d30a437375a34994ad154ca3477913c61e3c447dc9e67fce2075fbe2` | C0 schedule-aware self-calibrated `FakeTensorMode` + 5 baselines |

---

## 2. Workstream C0: Self-Calibrated Schedule-Aware `FakeTensor` vs. 5 Baselines & Analytical Model [VERIFIED]

`eval_faketensor_baseline.py --schedule-aware` fits `FakeTensorMode`'s **own** 7 per-stage median residuals on the 5 clip-453 anchor arms (`vision_tower: +251.01`, `projector_pool: +30.58`, `chunk_prefill: +272.76`, `compression: +248.62`, `qa_prefill: +272.31`, `qa_decode: +264.45`, `naive: +968.87 MiB`), leaving `results/faketensor_baseline.json` untouched. Both **standalone intra-replay memoized time** (summing unique event times per config, order-independent) and **uncached replay time** are reported against our analytical equations measured on the exact same CPU session (`0.288 ms` median on Table 6, `0.348 ms` on Table 10):

| Method / Baseline | Table 6 Stage Acc. | Table 6 MedAE / MaxAE (MiB) | Table 10 Stage Acc. | Table 10 MedAE / MaxAE (MiB) | CPU Latency / Speedup |
|---|---:|---:|---:|---:|---|
| 1. Majority class (`chunk_prefill` / `qa_decode`) | `8/16` | — | `7/14` | — | — |
| 2. Heuristic stage rule | `15/16` | — | `7/14` | — | — |
| 3. Clip-245 lookup rule (frozen offsets) | `16/16` *(same clip)* | `26.56` / `63.88` | `13/14` | `8.90` / `61.08` | — |
| 4. Best scalar (`W + KV + logits + offset`) | — | `314.52` / `5,751.70` | — | `287.12` / `916.20` | — |
| 5a. `FakeTensor (single forward)` | — | `1,911.14` / `8,610.66` | — | `440.09` / `1,441.33` | ~`1,977 ms` (`11.86 s / 6`) |
| 5b. `FakeTensor (schedule-aware, raw δ=0)` | `11/16` | `934.83` / `3,113.61` | `7/14` | `140.54` / `445.39` | `15,393.5` / `15,934.0 ms` memo (`70.5–78.9 s` uncached) |
| 5c. `FakeTensor (schedule-aware, self-cal.)` | **`11/16`** | `662.07` / `2,840.85` | **`7/14`** | `137.73` / `200.07` | **`53,402×` / `45,759×` slower** memoized (`244,477×` / `226,568×` uncached) |
| **Analytical model (raw `δ_s = 0`)** | **`16/16`** | **`66.86`** / `106.98` | **`13/14`** | **`49.47`** / `104.27` | **`0.288 ms`** (T6) / **`0.348 ms`** (T10) |
| **Analytical model (frozen clip-453 offsets)** | **`16/16`** | **`26.56`** / `63.88` | **`14/14`** | **`8.27`** / `61.17` | **`0.288 ms`** (T6) / **`0.348 ms`** (T10) |

---

## 2b. Crossover Math & Active Slope Branch Audit (`F1` / `F2`, Clip 245 `all` Arm) [VERIFIED]

Direct inspection of Eqs. (3)–(9) on clip `245` confirms every discrete model-implied crossover `B*` (`4,529`, `16,335`, `3,774`, `8,904`) and reveals which branch of `max(attention, mlp, projection, mask_copy)` actually governs the crossover slope:

| Scale, $F$ | `first_qd` | Sustained $B^*$ | Active Branches at $B^*$ | Exact 8-Slot-Aligned Slope Gap (QD $-$ CP) | `|QD - CP| <= 8.27 MiB` Span (Intervals) | `|QD - CP| <= 26.56 MiB` Span (Intervals) |
|---|---:|---:|---|---:|---|---|
| `0.5B, F=8` | `4,529` | **`4,529`** | `QD = alpha`, `CP = growth_1` | **`9,152 B/slot`** | `[3,583, 5,477]` (`1`, `1,895` slots) | `[797, 7,573]` (`1`, `6,777` slots) |
| `0.5B, F=16` | `16,330` | **`16,335`** | `QD = alpha`, `CP = growth_1` | **`6,016 B/slot`** *(Prop. 1 min = `3,328`)* | `[14,890, 18,173]` (`52`; contig `[14,989, 17,777]`) | `[11,704, 20,000]` (`2`; contig `[11,708, 20,000]`) |
| `7B, F=8` | `3,774` | **`3,774`** | `QD = alpha`, **`CP = beta`** | **`68,544 B/slot`** ($\kappa+4d-2q$) | `[3,647, 3,899]` (`1`, `253` slots) | `[3,367, 4,179]` (`1`, `813` slots) |
| `7B, F=16` | `8,904` | **`8,904`** | `QD = alpha`, **`CP = beta`** | **`65,408 B/slot`** ($\kappa+4d-2q$, not `51,072`) | `[8,772, 9,036]` (`1`, `265` slots) | **`[8,478, 9,329]`** (`1`, `852` slots) |

Note for post-Path-C `IEEEtran` writeup: at `7B, F=16, B*=8,904`, `k <= 12,053 < 24,864`, so MLP branch `beta` still exceeds attention branch `alpha`; therefore the local active slope gap is **`65,408 B/slot`** ($\kappa + 4d - 2q$), whereas `51,072 B/slot` ($\kappa - 2q$) is the large-$k$ asymptotic attention slope. Both C2 `7B` budgets (`8,000` and `9,500`) sit strictly outside `[8,478, 9,329]`, and all discrete `B*` values remain exact.

---

## 3. Workstream C3: Policy Lock, Measured Headroom & Falsifiable Outcome Rule (`34` Workers) [VERIFIED]

- **Policy Lock:** `PROJECTED SAFE` is permanently removed from Algorithm 1. Future manuscript prose will not call $\widehat{M}$ "conservative" unless an explicit upper-bound estimator is validated. Every worker computes `fraction = (target_capacity_mib * 2**20) / torch.cuda.get_device_properties(0).total_memory`, logs both `target_pool_cap_mib` and `effective_usable_cap_mib = target_pool_cap_mib - init_context_overhead_mib`, records `stage_at_oom` without `reset_peak_memory_stats()`, and records `nvidia-smi -q` hardware provenance + `cos_cached` guard forensics.
- **Falsifiable C3 Decision Rule:**
  1. Every `EXCEEDS` cell ($\widehat{M}_{\mathrm{cal}} > C_{\mathrm{pool}}$) whose true allocated peak exceeds `effective_usable_cap_mib` must trigger `OutOfMemoryError` under both `default` and `expandable_segments:True` (zero false-negative safe predictions).
  2. Any `ABSTAIN` cell ($\widehat{M}_{\mathrm{cal}} \le C_{\mathrm{pool}}$) whose measured 32 GiB `default`-allocator reserved peak exceeds `target_pool_cap_mib` (`784-all` `16,744 > 16,384` MiB; `50K-all` `27,272 > 24,576` MiB) tests `default` OOM vs. `expandable_segments:True` behavior.

| Cell (`clip 245, 7B, F=16`) | Cap | Decision | Raw / Cal $\widehat{M}$ (MiB) | Headroom vs. Cal (MiB) | Meas. 32G Alloc / Res (MiB) | Headroom vs. Meas. Alloc / Res (MiB) | Rep × Alloc |
|---|---:|---|---:|---:|---:|---:|---:|
| `245-7b-f16-kv784-all` | 16G | `ABSTAIN` | `16,034.55` / `16,077.64` | `+306.36` | `16,125.74` / `16,744.0` | `+258.26` / `-360.0` | `2×2=4` |
| `245-7b-f16-kv2000-all` | 16G | `ABSTAIN` | `16,175.08` / `16,218.18` | `+165.82` | `—` | `—` | `2×2=4` |
| `245-7b-f16-kv3000-all` | 16G | `ABSTAIN` | `16,290.65` / `16,333.75` | `+50.25` | `—` | `—` | `2×2=4` |
| `245-7b-f16-kv3500-all` | 16G | `EXCEEDS` | `16,348.46` / `16,391.55` | `-7.55` | `—` | `—` | `2×2=4` |
| `245-7b-f16-kv4000-all` | 16G | `EXCEEDS` | `16,406.22` / `16,449.32` | `-65.32` | `16,501.96` / `16,812.0` | `-117.96` / `-428.0` | `2×2=4` |
| `245-7b-f16-kv784-native` | 16G | `EXCEEDS` | `18,812.98` / `18,856.08` | `-2,472.08` | `18,906.53` / `20,976.0` | `-2,522.53` / `-4,592.0` | `1×2=2` |
| `245-7b-f16-kv32000-all` | 24G | `ABSTAIN` | `21,089.86` / `21,126.31` | `+3,449.69` | `—` | `—` | `1×2=2` |
| `245-7b-f16-kv45000-all` | 24G | `ABSTAIN` | `23,394.05` / `23,430.50` | `+1,145.50` | `—` | `—` | `1×2=2` |
| `245-7b-f16-kv48000-all` | 24G | `ABSTAIN` | `23,929.36` / `23,965.81` | `+610.19` | `—` | `—` | `1×2=2` |
| `245-7b-f16-kv50000-all` | 24G | `ABSTAIN` | `24,286.23` / `24,322.69` | `+253.31` | `24,353.28` / `27,272.0` | `+222.72` / `-2,696.0` | `2×2=4` |
| `245-7b-f16-kv50000-native` | 24G | `EXCEEDS` | `24,986.93` / `25,023.38` | `-447.38` | `25,052.53` / `26,292.0` | `-476.53` / `-1,716.0` | `1×2=2` |

---

## 4. Workstream C2: Untargeted Cohort (`72` Cells), Saturation Split, Same-Clip Causal Pairs (`4` Cells) & LOCO (`152` Workers) [VERIFIED]

- **Stratum & Saturation Definition:** Strata group clips strictly by `final_question_cutoff_end_time_s` (`max_end_time_s = schedule[-1][0]`). KV-fill cutoff time is `(B / 196) * 2.0` s (`40.82 s` for `4K`; `81.63 s` for `8K`; `96.94 s` for `9.5K`; `163.27 s` for `16K`), yielding `is_saturated = (ceil(max_end_time_s / 2) * 196 > B)`:
  - `0.5b_f8_kv4k_all` (`24` clips): **`24 sat / 0 unsat`** (cal split: `12 vision_tower / 8 qa_decode / 4 chunk_prefill`).
  - `0.5b_f16_kv16k_all` (`24` clips): **`19 sat / 5 unsat`** (cal split: `13 qa_decode / 11 chunk_prefill`).
  - `7b_f16_kv8k_all` (`8` clips): **`8 sat / 0 unsat`** (cal split: `7 chunk_prefill / 1 qa_decode`).
  - `7b_f16_kv9.5k_all` (`8` clips): **`8 sat / 0 unsat`** (cal split: `8 qa_decode`).
  - `0.5b_f16_kv16k_native` (`8` clips): **`7 sat / 1 unsat`** (cal split: `8 chunk_prefill`).
  - **All `24 / 24` untargeted clips** have `0` overlap with `HOLDOUT` (`overlap_parity = []`) and `0` overlap with Path B (`overlap_path_b = []`), totaling **`66` saturated / `6` unsaturated** untargeted cells.
- **Controlled Schedule-Only Causal Pairs (`2` pairs / `4` cells / `8` workers, reported separately):** At fixed `0.5B, F=16, KV=16,000, all` on identical video pixels and identical `max_t` (`556.0 s` on clip `245`, `702.0 s` on clip `408`), only `(t, Q)` varies cleanly using Qwen2-tokenizer-verified MCQ prompts (`Q_cp = 11`, `Q_qd = 161`):
  - `ctrl1-245-*-cp` (`t = [10, 20, 30, 40, 556]`, `Q=11`): `chunk_prefill`, `QD - CP = -39.27 MiB` raw / **`-45.91 MiB` cal**.
  - `ctrl1-245-*-qd` (`t = [180, 260, 340, 420, 556]`, `Q=161`): `qa_decode`, `QD - CP = +51.76 MiB` raw / **`+45.12 MiB` cal**.
  - `ctrl2-408-*-cp` (`t = [10, 20, 30, 40, 702]`, `Q=11`): `chunk_prefill`, `QD - CP = -39.27 MiB` raw / **`-45.91 MiB` cal**.
  - `ctrl2-408-*-qd` (`t = [180, 260, 340, 420, 702]`, `Q=161`): `qa_decode`, `QD - CP = +51.76 MiB` raw / **`+45.12 MiB` cal**.
- **LOCO & Analysis Lock (`validate_path_c_evidence.py`):** Within each `(model, arm)` C2 untargeted cohort, fit per-stage median residuals on the remaining `N - 1` clips and evaluate on held-out clip `i`; report `raw (delta=0)`, `frozen clip-453 transfer`, and `within-(model,arm) LOCO` in three separate rows alongside Wilson 95% CIs, `[0,10)/[10,25)/[25,50)/>=50` margin bins, saturation split, unique trace counts, clip-clustered bootstrap CIs, and all 5 baselines.

---

## 5. Workstream C1 & C4 Prospective Model Equations & Lemma 1 Check [VERIFIED]

- **What Transfers vs. Changes (`C1` & `C4`):**
  - *Verbatim transfer:* 6-stage replay structure, physical KV bytes (`4*L*H_kv*d_h`), position arrays (`8*L*n`), sliding-window compaction & 1D RoPE delta rerotation workspace (`2r(d + 12d_h + 3H_kv d_h)`), 8-element aligned SDPA causal mask buffers, `qa_prefill`, and 16-step `qa_decode`.
  - *Changed for C1 (`transformers==4.57.1` dynamic RoPE):* Removes static $32{,}768 \times J$ RoPE tables (`J=0`), shrinks persistent `inv_freq` to one shared buffer (`2*d_h` B), and models `Qwen2RotaryEmbedding.forward` explicit float32 transient workspace (`max(18*q*d_h, 4*q*d_h + max(alpha, beta, lambda, mask_copy))`).
  - *Changed for C4 (`OpenGVLab/InternVL3-1B-hf` + `8B-hf`):* Replaces `SigLIP-384` (196 tok/frame) with `InternViT-300M-448` + `pixel_shuffle(0.5)` (`256` tok/frame, `a_v = 2*f*1025*1024`, `mlp_v = 2*f*1025*4096`, `a_grid = 2*f*1024*1024`), removes `25a` tuples because `vision_feature_layer == -1` omits `hidden_states`, uses untied BF16 `lm_head` + `embed_tokens` weights (`1,876,386,048` B for `1B`, `15,888,747,520` B for `8B`) because `Qwen2Config.tie_word_embeddings == False` in `4.57.1`, reports **raw (`δ=0`) first** (with optional 1B clip-453 anchor-only calibration), and scopes C4 explicitly as **one Qwen2/Qwen2.5 decoder family across two vision stacks, two dtypes, and two runtimes**.
- **Lemma 1 / Proposition 1 Slope Audit on C4:**
  - `InternVL3-1B-hf` at `F=8` (`q=2,048`): `4q - 4d = 4,608 < kappa = 12,288` -> **`all_hold = True`**.
  - `InternVL3-1B-hf` at **`F=16`** (`q=4,096`, `9` cells): **`4q - 4d = 12,800 > kappa = 12,288` -> `chunk_slope_ok = False` (`all_hold = False`)**, which explains why `1b-f16-kv50000-all` stays on `chunk_prefill` (`3,890.69` vs `3,778.77 MiB`).
  - `InternVL3-8B-hf` (`F=8` and `F=16`, `6` cells): `4q - 4d = -6,144` / `2,048 < kappa = 57,344` -> **`all_hold = True`**.

---

## 6. Optional Stock-`24 GiB` RTX 4090 Spec (`C5`), Hardware Provenance & Execution Budget [VERIFIED]

- **Optional `--stage c5` (`scripts/path_c5_stock24g_matrix.json`, `10` cells / `14` workers, ~`15` min on retail 24 GiB RTX 4090):** Tests `6` physical `24 GiB` clip-245 `7B` lean runs (`784-all`, `16K-all`, `45K-all`, `48K-all`, `50K-all` [`24.35G` alloc / `27.27G` res], `50K-native` [`25.05G` alloc]), `2` fixed-config `408`/`227` flip cells (`lean + attr`), and `2` controlled `245` schedule-only cells (`lean + attr`), with zero refitting.
- **Hardware Provenance & Guard Forensics:** `gpu_provenance()` logs `nvidia-smi -q` (`VBIOS`, `PCI Device Id`, `PCI Sub System Id`, `Driver Version`, `FB Memory Total`) into every manifest and worker JSON; `capture_rope_guard_forensics()` logs failing layer, buffer name, byte-diff count, first byte offset, and tensor element coordinates on any `cos_cached` guard rejection without touching frozen `inference/`.
- **32 GiB RTX 4080 SUPER AutoDL Execution Plan (`hermes-path-c-v3.ipynb`, `11` cells):**
  - Sequence: `Cell 1 (prov & sync) -> Cell 2 (venvs + 15s 4.57.1 meta smoke) -> Cell 3 (fetch 28 MP4s / 4.85 GiB + 4 checkpoints) -> Cell 4 (C3 synthetic OOM smoke) -> Cell 4b (1x 7B timing pilot) -> Cell 5 (C1: 20w) -> Cell 6 (C2: 152w) -> Cell 7 (C3: 34w) -> Cell 8 (C4: 32w) -> Cell 9 (validate & pack)`.
  - **Total Path C Workers (32 GiB):** **`238` workers** (`20` C1 + `152` C2 + `34` C3 + `32` C4); optional `--stage c5` adds `14` workers on a retail 24 GiB RTX 4090. Estimated 32 GiB runtime: ~`120–170 min` `[HYPOTHESIS]`.
