# Path C CPU Preregistration Report (Workstreams C0–C4)

**Date:** 2026-12-17 (updated pre-execution audit closure)  
**Branch:** `exp/path-c-v3` (forked cleanly from `main` at `6cfe4db`)  
**Protected baselines (unchanged):** `v1.0-experiments-frozen` (`1db4bc1`), `v1.0-path-a-paper-ready` (`4d879de`), `v2.0-paper-submission` (`cb78c91`), `paper/`, `calibration.json`, `evidence/`, and `scripts/streaming_memory_model.py`

---

## 1. Frozen Artifact & Matrix Digests [VERIFIED]

| Artifact | Bytes | SHA-256 | Role |
|---|---:|---|---|
| `scripts/path_c1_matrix.json` | 10,308 | `9f9d8da4bb6942867dcf39724dda59a78a4a18bca6e1ebfb909fdd65ef2c4cf3` | C1 dynamic-RoPE ($J=0$) matrix (`10` cells, `20` workers) |
| `scripts/path_c2_matrix.json` | 91,857 | `5cd25a8d77e0e759d76f31f36acc8360193e61ba0a4c2b6285fe46fab83ccdb2` | C2 threshold-targeted 24-unseen-clip matrix (`72` cells, `144` workers) |
| `scripts/path_c3_oom_matrix.json` | 25,794 | `0b2672787ff3d605d9972fd93592cf58585f1c4897a1d9527e6a352f3e01fcc5` | C3 margin-spaced 16/24 GiB OOM matrix (`11` pairs + boundary repeats = `34` workers) |
| `scripts/path_c4_matrix.json` | 21,846 | `264f8a465e931018cf7478c6b1f88235142d91f4192d4ca546d2fc55d1643400` | C4 `InternVL3-1B-hf` + `8B-hf` matrix (`16` cells, `32` workers) |
| `results/faketensor_baseline.json` | 11,500 | `693c8c4e8620ddd13d448b8219f79efbd6097d9d69cdde06a842bcff45e299a3` | C0 isolated single-forward `FakeTensorMode` baseline (frozen for `numbers_lock.json --check`) |
| `results/faketensor_schedule_aware.json` | — | generated via `--schedule-aware` | C0 schedule-aware `FakeTensorMode` baseline (`768` canonical events across Tables 6 & 10) |

---

## 2. Workstream C0: Schedule-Aware `FakeTensor` vs. Analytical Model (CPU Head-to-Head) [VERIFIED]

Evaluated cleanly on CPU across all `16` Table 6 sweep cells and all `14` Table 10 extra-schedule cells (`torch==2.12.0+cpu`, `transformers==5.10.2`), comparing isolated single-forward `FakeTensorMode`, **schedule-aware `FakeTensorMode`** (step-by-step chunk + compression + QA prefill + QA decode `step=0/15` replay with `DynamicCache`, evaluated both raw and with 7 clip-453 anchor offsets), and our analytical equations (`scripts/streaming_memory_model.py`). Note: `results/faketensor_baseline.json` stays untouched on `exp/path-c-v3` so `paper/numbers_lock.json` and `lock_paper_numbers.py --check` remain valid; schedule-aware results are stored in `results/faketensor_schedule_aware.json`.

| Method | Table 6 Stage Acc. | Table 6 MedAE / MaxAE (MiB) | Table 10 Stage Acc. | Table 10 MedAE / MaxAE (MiB) | CPU Latency / Config |
|---|---|---|---|---|---|
| `FakeTensor (single forward)` | — (no QA/KV states) | `1,911.14` / `8,610.66` | — (no QA/KV states) | `440.09` / `1,441.33` | ~`1,977 ms` (`11.86 s / 6`) |
| `FakeTensor (schedule-aware, raw δ_s=0)` | **`10/16`** | `963.18` / `3,113.61` | **`7/14`** | `108.42` / `445.39` | `61.4–66.4 s` uncached (`8.5–10.1 s` memoized) |
| `FakeTensor (schedule-aware + clip-453 offsets)` | **`10/16`** | `676.73` / `2,827.16` | **`7/14`** | `178.02` / `204.41` | `61.4–66.4 s` uncached (`8.5–10.1 s` memoized) |
| **Analytical model (raw `δ_s = 0`)** | **`16/16`** | **`66.86`** / `106.98` | **`13/14`** | **`49.47`** / `104.27` | **`0.258 ms`** median (`0.232–0.563 ms`) |
| **Analytical model (frozen clip-453 offsets)** | **`16/16`** | **`26.56`** / `63.88` | **`14/14`** | **`8.27`** / `61.17` | **`0.258 ms`** median (`0.232–0.563 ms`) |

Why generic schedule-aware `FakeTensorMode` still misses `6/16` Table 6 and `7/14` Table 10 stage winners (`2.8 GiB` max error on Table 6 even after clip-453 offset calibration): generic `Qwen2ForCausalLM` tracing lacks pinned `4.45.0.dev0` `32,768 × J` `cos_cached`/`sin_cached` persistence, caller-side KV tuple coexistence (`2× KV` during chunk prefill and `3× KV` + `qa_prefill` logits during `qa_decode` step 0), and 8-byte aligned mask buffers, while taking **`~240,000×`** more CPU time uncached (`~35,000×` even with cross-call event memoization).

---

## 3. Workstream C3: Policy Lock, Synthetic Smoke Test & Margin-Spaced Matrix (`34` Workers) [VERIFIED]

- **Policy Lock:** **`PROJECTED SAFE` is permanently removed from Algorithm 1.** C3 does not revive `PROJECTED SAFE`; instead, it empirically validates **`EXCEEDS`** (`\hat{M} > C_{\text{dev}}`) and characterizes the physical **reserved-vs.-allocated OOM boundary** under `default` vs. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Pool vs. Effective Cap Semantics:** Each worker strictly computes `fraction = (target_capacity_mib * 2**20) / torch.cuda.get_device_properties(0).total_memory` prior to tensor allocations (never using `mem_get_info` in the fraction numerator), and records **both** `target_pool_cap_mib` and `effective_usable_cap_mib = target_pool_cap_mib - init_context_overhead_mib` from `cuda.mem_get_info(0)`. Lightweight zero-allocation pre-hooks record **`stage_at_oom`** without touching `reset_peak_memory_stats()`.
- **Pre-Replay Smoke Test:** `scripts/path_c_c3_worker.py --smoke-test --target-mib 2048` runs in Cell 4 under both `default` and `expandable_segments:True` to confirm PyTorch traps synthetic `OutOfMemoryError` cleanly before running GPU studies.
- **Clip-245 Saturation Check (`F = 16`):** Clip 245 has `278` frames (`556.0 s`) = `54,501` total tokens (`13` prefix + `54,488` visual), so none of the budgets below (`<= 50,000`) saturate. Boundary cells within **`±350 MiB`** of `16,384` or `24,576 MiB` run **`2` repeats** per allocator (`6` boundary cells × `4` + `5` exterior cells × `2` = **`34` lean workers**).

| Cell (`clip 245, 7B, F=16`) | Cap | Raw $\hat{M}$ (MiB) | Cal. $\hat{M}$ (MiB) | Headroom (MiB) | Pred. Stage | Repeats × Alloc | Rationale |
|---|---:|---:|---:|---:|---|---:|---|
| `245-7b-f16-kv784-all` | 16 GiB | 16,034.55 | 16,077.64 | `+306.36` | `chunk_prefill` | `2 × 2 = 4` | Table 8 16 GiB straddler (`±350` boundary) |
| `245-7b-f16-kv2000-all` | 16 GiB | 16,175.08 | 16,218.18 | `+165.82` | `chunk_prefill` | `2 × 2 = 4` | Margin step (`±350` boundary) |
| `245-7b-f16-kv3000-all` | 16 GiB | 16,290.65 | 16,333.75 | `+50.25` | `chunk_prefill` | `2 × 2 = 4` | Tight positive margin (`±350` boundary) |
| `245-7b-f16-kv3500-all` | 16 GiB | 16,348.46 | 16,391.55 | `-7.55` | `chunk_prefill` | `2 × 2 = 4` | Near-zero crossover (`±350` boundary) |
| `245-7b-f16-kv4000-all` | 16 GiB | 16,406.22 | 16,449.32 | `-65.32` | `chunk_prefill` | `2 × 2 = 4` | Negative alloc exceeder (`±350` boundary) |
| `245-7b-f16-kv784-native` | 16 GiB | 18,812.98 | 18,856.08 | `-2,472.08` | `chunk_prefill` | `1 × 2 = 2` | Positive `EXCEEDS` control |
| `245-7b-f16-kv32000-all` | 24 GiB | 21,089.86 | 21,126.31 | `+3,449.69` | `qa_decode` | `1 × 2 = 2` | Comfortable fit step |
| `245-7b-f16-kv45000-all` | 24 GiB | 23,394.05 | 23,430.50 | `+1,145.50` | `qa_decode` | `1 × 2 = 2` | Reserved-ratio step (`>24 GiB` if `res/alloc > 1.05x`) |
| `245-7b-f16-kv48000-all` | 24 GiB | 23,929.36 | 23,965.81 | `+610.19` | `qa_decode` | `1 × 2 = 2` | `+610 MiB` upper step below 50K |
| `245-7b-f16-kv50000-all` | 24 GiB | 24,286.23 | 24,322.69 | `+253.31` | `qa_decode` | `2 × 2 = 4` | Table 8 24 GiB straddler (`±350` boundary) |
| `245-7b-f16-kv50000-native` | 24 GiB | 24,986.93 | 25,023.38 | `-447.38` | `qa_decode` | `1 × 2 = 2` | Unambiguous `EXCEEDS` control |

---

## 4. Workstream C2: Threshold-Targeted `72`-Cell Untargeted Design (`144` Workers) & Preregistered Analysis Rules [VERIFIED]

- **Strict Unseen Draw (`seed = 20261217`):** All **`24 / 24`** sampled clips (`6` per `[60,180)`, `[180,300)`, `[300,600)`, `[600,10000)` s stratum: `[1, 3, 9, 158, 161, 376, 22, 41, 207, 213, 342, 500, 83, 181, 226, 333, 404, 429, 112, 113, 130, 132, 194, 282]`) have **`0` overlap** with the 10 parity `HOLDOUT` clips (`245, 255, 228, 111, 227, 127, 193, 408, 16, 415`) and **`0` overlap** with the 8 Path B clips (`453, 245, 227, 16, 193, 408, 228, 111`). `overlap_parity = []`, `overlap_path_b = []`, `unseen_clip_count = 24`. MP4 total = `3.74 GiB` (`4,019,102,911` bytes).
- **Threshold-Targeted Sub-Arms (`72` cells × `2` modes = `144` workers):**

| Sub-Arm | Clips | Raw ($\delta_s=0$) Pred. Split | Frozen-Cal Pred. Split | Purpose |
|---|---:|---|---|---|
| `0.5b, F=8, KV=4,000, Full stack` | 24 | `20 qa_decode / 4 chunk_prefill` | **`12 vision_tower / 8 qa_decode / 4 chunk_prefill`** | Straddles clip 245 `4,529` threshold; tests 3-way split & offset shift |
| `0.5b, F=16, KV=16,000, Full stack` | 24 | `15 qa_decode / 9 chunk_prefill` | **`13 qa_decode / 11 chunk_prefill`** | Cross-duration `chunk_prefill` vs. `qa_decode` flip |
| `7b, F=16, KV=8,000, Full stack` | 8 (`2`/stratum) | `7 chunk_prefill / 1 qa_decode` | `7 chunk_prefill / 1 qa_decode` | Just below clip 245's `8,904` 7B threshold |
| `7b, F=16, KV=9,500, Full stack` | 8 (`2`/stratum) | `8 qa_decode` | `8 qa_decode` | Crosses above clip 245's `8,904` 7B threshold |
| `0.5b, F=16, KV=16,000, Native` | 8 (`2`/stratum) | `8 chunk_prefill` | `8 chunk_prefill` | Covers `Native` (unmodified logits/RoPE/ViT) untargeted error |

- **Preregistered Statistical & Baseline Protocol (`scripts/validate_path_c_evidence.py`):**
  1. Fixed margin bins: **`[0, 10)`**, **`[10, 25)`**, **`[25, 50)`**, **`>= 50 MiB`** (reported for both raw and calibrated predicted margins).
  2. Exact **Wilson 95% CIs** for stage accuracy across full C2, per-subarm, and per-margin bin.
  3. **Clip-clustered accuracy & error (`10,000`-draw clip-cluster bootstrap, `seed=20261217`)** across the 24 independent clips.
  4. Strict separation between **frozen transfer** (`calibration.json`, zero target fitting) and **LOCO** (`24`-fold leave-one-clip-out).
  5. Mandatory C2 comparators: **`clip-245 lookup rule`**, **`FakeTensor` (single-forward)**, and **`Weights + KV + visual logits + naive offset`**.

---

## 5. Workstream C1 (`transformers==4.57.1` Dynamic RoPE, `J=0`) & C4 (`InternVL` / Non-Qwen2 Audit) [VERIFIED]

- **C1 Matrix (`scripts/path_c1_matrix.json`, SHA-256 `9f9d8da4...`):** `10` clip-245 cells × `2` modes = `20` workers (`0.5B`/`7B`, `F∈{8,16}`, `KV∈{784,4K,16K,50K}`, `native` & `all`). Verified via `15`-second `path_c_modern_runtime.py --smoke-test` in `venv_modern`.
- **C4 Non-Qwen2 Decoder Check (Zero Weight Downloads):**
  - `OpenGVLab/InternVL3-9B-hf`: **`HTTP Error 401: Unauthorized`** (not publicly available).
  - `llava-hf/llama3-llava-next-8b-hf`: Public (`LlavaNextForConditionalGeneration`, `F16` `8,355,276,800` params = `15.56 GiB`, `Llama-3-8B` decoder `vocab=128,320, kv_heads=8, intermediate=14,336, tie=False`, `CLIP ViT-L/336` `576` tokens/tile, `5` `image_grid_pinpoints` requiring 1-tile bypass). Critically, **`max_position_embeddings = 8,192`**: `F=16` single chunk (`9,216` tokens) and `KV=16K/50K` exceed native Llama-3 RoPE context unless modified!
  - `OpenGVLab/InternVL3-1B-hf` & `8B-hf`: Confirmed `text_config.model_type = qwen2`, `InternVLVisionAttention` uses PyTorch **`sdpa`**, `256` tokens/frame (`448×448` + `pixel_shuffle` `0.5`). Checkpoint safetensors store distinct `language_model.lm_head.weight` and `language_model.model.embed_tokens.weight` tensors (`1B` = `1,876,386,048` B / `1,789.46 MiB`; `8B` = `15,888,747,520` B / `15,152.69 MiB`), and in target `transformers==4.57.1` `PreTrainedModel.tie_embeddings_and_encoder_decoder` checks `config.get_text_config(decoder=True).tie_word_embeddings` (`Qwen2Config` defaults `False`), so `from_pretrained` leaves both tensors untied in VRAM (`+259.21 MiB` on `1B`, `+1,036.84 MiB` on `8B` over `meta` tied init). `INTERNVL_MODELS` in `scripts/path_c_memory_models.py` and `scripts/path_c4_matrix.json` were updated accordingly before GPU execution, and `path_c_c4_worker.py` still logs exact runtime `deduped_param_bytes`.
- **Locked C4 Decision:** Per decision rule (`InternVL3-9B-hf` unavailable), C4 stays locked on **`OpenGVLab/InternVL3-1B-hf` + `OpenGVLab/InternVL3-8B-hf`** (`16` cells / `32` workers, SHA-256 `264f8a46...`), scoping C4 cleanly to **two vision stacks (`SigLIP` 196 tok vs. `InternViT-300M` + `pixel_shuffle` 256 tok) and two runtimes (`4.45.0.dev0` vs. `4.57.1`)**, while presenting `llama3-llava-next-8b-hf` (`8,192` RoPE ceiling) clearly for optional user sign-off.

---

## 6. Execution Sequence (`hermes-path-c-v3.ipynb`) & Resource Budget

Locked hardware target: **32 GiB NVIDIA GeForce RTX 4080 SUPER** (`>= 65 GiB` free on `/root/autodl-tmp`, with `CLEAR_ONEVISION_AFTER_C2` toggle if needed). Execution order: **Cell 4 (`C3` synthetic OOM smoke test) -> Cell 5 (`C1`: `20` workers) -> Cell 6 (`C2`: `144` workers) -> Cell 7 (`C3`: `34` workers) -> Cell 8 (`C4`: `32` workers) -> Cell 9 (`validate_path_c_evidence.py`)**.

- **Total Path C Workers:** **`230` workers** (`20` C1 + `144` C2 + `34` C3 + `32` C4) across **`28` unique MP4s (`4.85 GiB`)**.
- **Estimated RTX 4080 SUPER Runtime:** ~`115–165 min` (`~12–18 min` C1 + `~55–80 min` C2 + `~23–32 min` C3 + `~25–35 min` C4) `[HYPOTHESIS]`.
