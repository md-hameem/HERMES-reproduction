# Path C CPU Preregistration Report (Workstreams C0–C4)

**Date:** 2026-12-17  
**Branch:** `exp/path-c-v3` (forked cleanly from `main` at `6cfe4db`)  
**Protected baselines (unchanged):** `v1.0-experiments-frozen` (`1db4bc1`), `v1.0-path-a-paper-ready` (`4d879de`), `v2.0-paper-submission` (`cb78c91`), `paper/`, `calibration.json`, and `evidence/`

---

## 1. Frozen Artifact & Matrix Digests [VERIFIED]

| Artifact | Bytes | SHA-256 | Role |
|---|---:|---|---|
| `scripts/path_c1_matrix.json` | 10,308 | `9f9d8da4bb6942867dcf39724dda59a78a4a18bca6e1ebfb909fdd65ef2c4cf3` | C1 dynamic-RoPE ($J=0$) matrix (10 cells, 20 workers) |
| `scripts/path_c2_matrix.json` | 75,229 | `5ef238baccf197e2baf5703d8a48893c4721357bdccb405d6ca1e3d5888df335` | C2 seed-locked 24-clip untargeted matrix (64 cells, 128 workers) |
| `scripts/path_c3_oom_matrix.json` | 9,960 | `ba44c1a1097e650b69723a723352e77e99a4cddaa3bd3e6f3f42d6617d9d399d` | C3 controlled 16/24 GiB OOM matrix (7 pairs, 14 lean workers) |
| `scripts/eval_faketensor_baseline.py` | 11,063 | `72f09082592aeb8472181503b775fedccbbeba10bfd4f64df9667b0a4c30c629` | C0 offline CPU `FakeTensorMode` single-forward dry-run script |
| `results/faketensor_baseline.json` | 11,500 | `693c8c4e8620ddd13d448b8219f79efbd6097d9d69cdde06a842bcff45e299a3` | C0 baseline output (`sweep=1911.14/8610.66`, `extra=440.09/1441.33` MiB) |

**Workstream C0 check (`python -B scripts/eval_faketensor_baseline.py --check`):** `FAKETENSOR CHECK PASS | sweep=1911.14/8610.66 MiB | extra=440.09/1441.33 MiB`. Ready for `numbers_lock.json` on branch/merge.

---

## 2. Workstream C3: Controlled 16/24 GiB OOM & Allocator Matrix [VERIFIED]

Runs in pinned `/root/autodl-tmp/gate0_venv` on clip `245` (`7B`, `F=16`, lean workers only; **14 workers total**). Each worker computes:
```python
total_bytes = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(target_capacity_mib * (2**20) / total_bytes, 0)
free_init_bytes, total_init_bytes = torch.cuda.mem_get_info()
```
prior to model load, and is executed under both `allocator_conf = default` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, recording `status` (`ok` or `OOM`), `free_init_mib`, `peak_allocated_MiB`, `peak_reserved_MiB`, and OOM failure site.

| Cell (`clip 245, 7B, F=16`) | Target Cap | Allocator Modes | Raw $\delta_s=0$ Peak (MiB) | Frozen Cal. Peak (MiB) | Headroom vs. Cal. (MiB) | Pred. Stage | Rationale |
|---|---:|---|---:|---:|---:|---|---|
| `245-7b-f16-kv784-all` | 16,384 MiB (16 GiB) | `default` + `expandable_segments` | 16,034.55 | 16,077.64 | `+306.36` | `chunk_prefill` | Table 8 16 GiB straddler (alloc < 16 GiB < res) |
| `245-7b-f16-kv4000-all` | 16,384 MiB (16 GiB) | `default` + `expandable_segments` | 16,406.22 | 16,449.32 | `-65.32` | `chunk_prefill` | Bracketing 16 GiB exceeder (alloc 16,502 > 16,384 MiB) |
| `245-7b-f16-kv784-native` | 16,384 MiB (16 GiB) | `default` + `expandable_segments` | 18,812.98 | 18,856.08 | `-2,472.08` | `chunk_prefill` | Table 8 16 GiB full exceeder |
| `245-7b-f16-kv16000-all` | 24,576 MiB (24 GiB) | `default` + `expandable_segments` | 18,242.38 | 18,278.83 | `+6,297.17` | `qa_decode` | Bracketing 24 GiB safe margin (alloc 18,309 / res 19,190 MiB) |
| `245-7b-f16-kv32000-all` | 24,576 MiB (24 GiB) | `default` + `expandable_segments` | 21,089.86 | 21,126.31 | `+3,449.69` | `qa_decode` | Bracketing 24 GiB upper intermediate budget |
| `245-7b-f16-kv50000-all` | 24,576 MiB (24 GiB) | `default` + `expandable_segments` | 24,286.23 | 24,322.69 | `+253.31` | `qa_decode` | Table 8 24 GiB straddler (alloc < 24 GiB < res) |
| `245-7b-f16-kv50000-native` | 24,576 MiB (24 GiB) | `default` + `expandable_segments` | 24,986.93 | 25,023.38 | `-447.38` | `qa_decode` | Table 8 24 GiB full exceeder |

---

## 3. Workstream C2: 24 Seed-Locked Stratified Untargeted Clips (`seed = 20261217`) [VERIFIED]

Sampled with `random.Random(20261217)` from `data/streamingbench/streamingbench_realtime.json`, excluding anchor `453` and original sweep clip `245` (both belong to `[300, 600) s`; `[0, 60) s` contains `0/498` clips). All **24 clips** run at `0.5B` (`F=16`, `KV ∈ (4000, 16000)`, Full stack), and an **8-clip subset** (2 per stratum) runs at `7B` (`F=16`, `KV ∈ (4000, 16000)`, Full stack): **64 cells × 2 modes (`lean`, `attribution`) = 128 workers**. Exact MP4 media download size across all 24 clips is **`3.74 GiB` (`4,019,102,911` bytes)** via HTTP byte-range extraction from StreamingBench shards; `frames.npy` is staged one clip at a time.

### 3.1 Stratum Summary
| Stratum (`max end_time`) | Eligible Clips (excl. 245, 453) | Sampled (`0.5B`) | Subset (`7B`) |
|---|---:|---:|---:|
| `60_180` (`[60, 180) s`) | 12 | 6 | 2 |
| `180_300` (`[180, 300) s`) | 41 | 6 | 2 |
| `300_600` (`[300, 600) s`) | 328 | 6 | 2 |
| `600_plus` (`[600, 10000) s`) | 115 | 6 | 2 |

### 3.2 All 24 Selected Clips & Media Verification
| Sample | Video ID | Stratum | Max `end_time` (s) | Frames (0.5 FPS) | Qs | `7B` Subset | Shard ZIP | MP4 Size (MiB) | SHA-256 prefix |
|---:|---:|---|---:|---:|---:|:---:|---|---:|---|
| 1 | 392 | `60_180` | 128.0 | 64 | 5 | No | `Real-Time Visual Understanding_1-50.zip` | 91.37 | `ba1aa1242318` |
| 3 | 284 | `60_180` | 171.0 | 86 | 5 | Yes | `Real-Time Visual Understanding_1-50.zip` | 70.35 | `c0956fe6948c` |
| 9 | 165 | `60_180` | 75.0 | 38 | 5 | No | `Real-Time Visual Understanding_1-50.zip` | 23.27 | `3a50e5b745fe` |
| 158 | 12 | `60_180` | 100.0 | 50 | 5 | Yes | `Real-Time Visual Understanding_151-200.zip` | 29.92 | `33e595abc13b` |
| 161 | 28 | `60_180` | 162.0 | 81 | 5 | No | `Real-Time Visual Understanding_151-200.zip` | 42.81 | `4cc8a0fae95a` |
| 376 | 324 | `60_180` | 162.0 | 81 | 5 | No | `Real-Time Visual Understanding_351-400.zip` | 117.40 | `7822200a03ac` |
| 22 | 156 | `180_300` | 276.0 | 138 | 5 | No | `Real-Time Visual Understanding_1-50.zip` | 100.35 | `8be76f340654` |
| 41 | 221 | `180_300` | 244.0 | 122 | 5 | No | `Real-Time Visual Understanding_1-50.zip` | 61.77 | `f6f9da4f4a30` |
| 207 | 170 | `180_300` | 199.0 | 100 | 5 | No | `Real-Time Visual Understanding_201-250.zip` | 37.58 | `89cf4aa5165b` |
| 213 | 447 | `180_300` | 241.0 | 121 | 5 | Yes | `Real-Time Visual Understanding_201-250.zip` | 11.92 | `e0c106a2d58b` |
| 342 | 163 | `180_300` | 182.0 | 91 | 5 | Yes | `Real-Time Visual Understanding_301-350.zip` | 135.02 | `663b40ecf3e7` |
| 500 | 65 | `180_300` | 298.0 | 149 | 5 | No | `Real-Time Visual Understanding_451-500.zip` | 147.22 | `4926ceeecef8` |
| 83 | 14 | `300_600` | 333.0 | 167 | 5 | Yes | `Real-Time Visual Understanding_51-100.zip` | 125.12 | `2657fd72c1ae` |
| 181 | 144 | `300_600` | 499.0 | 250 | 5 | No | `Real-Time Visual Understanding_151-200.zip` | 422.01 | `a97e4faed84a` |
| 226 | 330 | `300_600` | 521.0 | 261 | 5 | No | `Real-Time Visual Understanding_201-250.zip` | 33.61 | `583ea4f59fb8` |
| 333 | 419 | `300_600` | 485.0 | 243 | 5 | Yes | `Real-Time Visual Understanding_301-350.zip` | 251.37 | `d277300dfb64` |
| 404 | 52 | `300_600` | 506.0 | 253 | 5 | No | `Real-Time Visual Understanding_401-450.zip` | 435.25 | `d3a4cb22f4bb` |
| 429 | 271 | `300_600` | 482.0 | 241 | 5 | No | `Real-Time Visual Understanding_401-450.zip` | 302.46 | `5f90741a890c` |
| 112 | 78 | `600_plus` | 673.0 | 337 | 5 | Yes | `Real-Time Visual Understanding_101-150.zip` | 164.98 | `614aee17550e` |
| 113 | 357 | `600_plus` | 631.0 | 316 | 5 | No | `Real-Time Visual Understanding_101-150.zip` | 85.32 | `71f39111a811` |
| 130 | 377 | `600_plus` | 642.0 | 321 | 5 | No | `Real-Time Visual Understanding_101-150.zip` | 74.85 | `87007d7ae7ef` |
| 132 | 62 | `600_plus` | 765.0 | 383 | 5 | No | `Real-Time Visual Understanding_101-150.zip` | 92.01 | `47af9b718b24` |
| 194 | 297 | `600_plus` | 788.0 | 394 | 5 | No | `Real-Time Visual Understanding_151-200.zip` | 614.22 | `fa280ca43024` |
| 282 | 140 | `600_plus` | 607.0 | 304 | 5 | Yes | `Real-Time Visual Understanding_251-300.zip` | 362.74 | `3bf4d7537f6f` |

### 3.3 Prospective Predictions Summary (64 Cells)
- **`0.5B` Full stack, `KV = 4,000` (24 clips):** Raw `24/24` `vision_tower`; Calibrated `24/24` `vision_tower` (calibrated range `2,056.59`–`2,081.36 MiB`).
- **`0.5B` Full stack, `KV = 16,000` (24 clips):** Raw **`15` `qa_decode` / `9` `chunk_prefill`**; Calibrated **`13` `qa_decode` / `11` `chunk_prefill`** (natural untargeted cross-stage split across durations without selection).
- **`7B` Full stack, `KV = 4,000` (8 clips):** Raw `8/8` `chunk_prefill`; Calibrated `8/8` `chunk_prefill`.
- **`7B` Full stack, `KV = 16,000` (8 clips):** Raw `8/8` `qa_decode`; Calibrated `8/8` `qa_decode`.

| Cell | Stratum | Raw Peak (MiB) | Raw Stage | Raw Margin (MiB) | Cal. Peak (MiB) | Cal. Stage | Cal. Margin (MiB) |
|---|---|---:|---|---:|---:|---|---:|
| `1-0.5b-f16-kv4000-all` | `60_180` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `1-0.5b-f16-kv16000-all` | `60_180` | 2,230.81 | `qa_decode` | 107.58 | 2,267.26 | `qa_decode` | 100.93 |
| `3-0.5b-f16-kv4000-all` | `60_180` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `3-0.5b-f16-kv16000-all` | `60_180` | 2,365.97 | `qa_decode` | 120.92 | 2,402.42 | `qa_decode` | 114.27 |
| `3-7b-f16-kv4000-all` | `60_180` | 16,405.37 | `chunk_prefill` | 316.10 | 16,448.47 | `chunk_prefill` | 322.75 |
| `3-7b-f16-kv16000-all` | `60_180` | 18,221.13 | `qa_decode` | 805.00 | 18,257.58 | `qa_decode` | 798.36 |
| `9-0.5b-f16-kv4000-all` | `60_180` | 1,992.30 | `vision_tower` | 48.96 | 2,056.59 | `vision_tower` | 70.15 |
| `9-0.5b-f16-kv16000-all` | `60_180` | 2,049.08 | `qa_decode` | 56.78 | 2,085.53 | `qa_decode` | 28.95 |
| `158-0.5b-f16-kv4000-all` | `60_180` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `158-0.5b-f16-kv16000-all` | `60_180` | 2,137.81 | `qa_decode` | 112.85 | 2,174.26 | `qa_decode` | 85.02 |
| `158-7b-f16-kv4000-all` | `60_180` | 16,405.37 | `chunk_prefill` | 305.55 | 16,448.47 | `chunk_prefill` | 312.19 |
| `158-7b-f16-kv16000-all` | `60_180` | 17,131.92 | `qa_decode` | 580.81 | 17,168.37 | `qa_decode` | 581.73 |
| `161-0.5b-f16-kv4000-all` | `60_180` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `161-0.5b-f16-kv16000-all` | `60_180` | 2,355.70 | `qa_decode` | 116.43 | 2,392.15 | `qa_decode` | 109.78 |
| `376-0.5b-f16-kv4000-all` | `60_180` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `376-0.5b-f16-kv16000-all` | `60_180` | 2,400.61 | `qa_decode` | 149.73 | 2,437.06 | `qa_decode` | 143.09 |
| `22-0.5b-f16-kv4000-all` | `180_300` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `22-0.5b-f16-kv16000-all` | `180_300` | 2,375.51 | `chunk_prefill` | 4.68 | 2,418.60 | `chunk_prefill` | 11.32 |
| `41-0.5b-f16-kv4000-all` | `180_300` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `41-0.5b-f16-kv16000-all` | `180_300` | 2,375.51 | `chunk_prefill` | 8.32 | 2,418.60 | `chunk_prefill` | 14.97 |
| `207-0.5b-f16-kv4000-all` | `180_300` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `207-0.5b-f16-kv16000-all` | `180_300` | 2,374.47 | `qa_decode` | 18.93 | 2,410.92 | `qa_decode` | 12.29 |
| `213-0.5b-f16-kv4000-all` | `180_300` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `213-0.5b-f16-kv16000-all` | `180_300` | 2,375.51 | `chunk_prefill` | 2.25 | 2,418.60 | `chunk_prefill` | 8.90 |
| `213-7b-f16-kv4000-all` | `180_300` | 16,405.37 | `chunk_prefill` | 311.18 | 16,448.47 | `chunk_prefill` | 317.82 |
| `213-7b-f16-kv16000-all` | `180_300` | 18,229.57 | `qa_decode` | 437.36 | 18,266.02 | `qa_decode` | 430.71 |
| `342-0.5b-f16-kv4000-all` | `180_300` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `342-0.5b-f16-kv16000-all` | `180_300` | 2,396.92 | `qa_decode` | 95.55 | 2,433.37 | `qa_decode` | 88.90 |
| `342-7b-f16-kv4000-all` | `180_300` | 16,405.37 | `chunk_prefill` | 275.29 | 16,448.47 | `chunk_prefill` | 281.94 |
| `342-7b-f16-kv16000-all` | `180_300` | 18,257.01 | `qa_decode` | 705.62 | 18,293.46 | `qa_decode` | 698.98 |
| `500-0.5b-f16-kv4000-all` | `180_300` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `500-0.5b-f16-kv16000-all` | `180_300` | 2,377.50 | `qa_decode` | 2.00 | 2,418.60 | `chunk_prefill` | 4.65 |
| `83-0.5b-f16-kv4000-all` | `300_600` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `83-0.5b-f16-kv16000-all` | `300_600` | 2,375.51 | `chunk_prefill` | 7.71 | 2,418.60 | `chunk_prefill` | 14.36 |
| `83-7b-f16-kv4000-all` | `300_600` | 16,405.37 | `chunk_prefill` | 317.51 | 16,448.47 | `chunk_prefill` | 324.15 |
| `83-7b-f16-kv16000-all` | `300_600` | 18,223.24 | `qa_decode` | 431.03 | 18,259.69 | `qa_decode` | 424.38 |
| `181-0.5b-f16-kv4000-all` | `300_600` | 2,016.63 | `vision_tower` | 12.85 | 2,080.91 | `vision_tower` | 34.04 |
| `181-0.5b-f16-kv16000-all` | `300_600` | 2,390.25 | `qa_decode` | 12.90 | 2,426.70 | `qa_decode` | 6.26 |
| `226-0.5b-f16-kv4000-all` | `300_600` | 2,017.01 | `vision_tower` | 12.85 | 2,081.29 | `vision_tower` | 34.04 |
| `226-0.5b-f16-kv16000-all` | `300_600` | 2,379.26 | `chunk_prefill` | 3.15 | 2,422.35 | `chunk_prefill` | 9.79 |
| `333-0.5b-f16-kv4000-all` | `300_600` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `333-0.5b-f16-kv16000-all` | `300_600` | 2,375.51 | `chunk_prefill` | 4.07 | 2,418.60 | `chunk_prefill` | 10.72 |
| `333-7b-f16-kv4000-all` | `300_600` | 16,405.37 | `chunk_prefill` | 313.29 | 16,448.47 | `chunk_prefill` | 319.93 |
| `333-7b-f16-kv16000-all` | `300_600` | 18,227.46 | `qa_decode` | 435.25 | 18,263.91 | `qa_decode` | 428.60 |
| `404-0.5b-f16-kv4000-all` | `300_600` | 2,017.06 | `vision_tower` | 12.85 | 2,081.34 | `vision_tower` | 34.04 |
| `404-0.5b-f16-kv16000-all` | `300_600` | 2,395.57 | `qa_decode` | 16.08 | 2,432.03 | `qa_decode` | 9.43 |
| `429-0.5b-f16-kv4000-all` | `300_600` | 2,017.01 | `vision_tower` | 12.85 | 2,081.29 | `vision_tower` | 34.04 |
| `429-0.5b-f16-kv16000-all` | `300_600` | 2,379.26 | `chunk_prefill` | 17.53 | 2,422.35 | `chunk_prefill` | 24.18 |
| `112-0.5b-f16-kv4000-all` | `600_plus` | 2,017.01 | `vision_tower` | 12.85 | 2,081.29 | `vision_tower` | 34.04 |
| `112-0.5b-f16-kv16000-all` | `600_plus` | 2,396.74 | `qa_decode` | 17.48 | 2,433.19 | `qa_decode` | 10.84 |
| `112-7b-f16-kv4000-all` | `600_plus` | 16,406.22 | `chunk_prefill` | 284.44 | 16,449.32 | `chunk_prefill` | 291.09 |
| `112-7b-f16-kv16000-all` | `600_plus` | 18,257.16 | `qa_decode` | 458.83 | 18,293.61 | `qa_decode` | 452.18 |
| `113-0.5b-f16-kv4000-all` | `600_plus` | 2,016.58 | `vision_tower` | 12.69 | 2,080.87 | `vision_tower` | 33.88 |
| `113-0.5b-f16-kv16000-all` | `600_plus` | 2,376.92 | `qa_decode` | 1.39 | 2,418.63 | `chunk_prefill` | 5.26 |
| `130-0.5b-f16-kv4000-all` | `600_plus` | 2,016.72 | `vision_tower` | 12.85 | 2,081.01 | `vision_tower` | 34.04 |
| `130-0.5b-f16-kv16000-all` | `600_plus` | 2,390.85 | `qa_decode` | 11.07 | 2,427.30 | `qa_decode` | 4.42 |
| `132-0.5b-f16-kv4000-all` | `600_plus` | 2,016.58 | `vision_tower` | 12.85 | 2,080.87 | `vision_tower` | 34.04 |
| `132-0.5b-f16-kv16000-all` | `600_plus` | 2,390.75 | `qa_decode` | 11.10 | 2,427.20 | `qa_decode` | 4.46 |
| `194-0.5b-f16-kv4000-all` | `600_plus` | 2,017.08 | `vision_tower` | 12.85 | 2,081.36 | `vision_tower` | 34.04 |
| `194-0.5b-f16-kv16000-all` | `600_plus` | 2,379.65 | `chunk_prefill` | 4.68 | 2,422.74 | `chunk_prefill` | 11.32 |
| `282-0.5b-f16-kv4000-all` | `600_plus` | 2,016.67 | `vision_tower` | 12.85 | 2,080.96 | `vision_tower` | 34.04 |
| `282-0.5b-f16-kv16000-all` | `600_plus` | 2,379.74 | `chunk_prefill` | 3.36 | 2,422.83 | `chunk_prefill` | 10.00 |
| `282-7b-f16-kv4000-all` | `600_plus` | 16,405.55 | `chunk_prefill` | 307.66 | 16,448.65 | `chunk_prefill` | 314.30 |
| `282-7b-f16-kv16000-all` | `600_plus` | 18,233.27 | `qa_decode` | 433.98 | 18,269.72 | `qa_decode` | 427.33 |

---

## 4. Workstream C1: `transformers==4.57.1` Dynamic RoPE (`J = 0`) Matrix [VERIFIED]

Implemented additively in `scripts/path_c_memory_models.py` (`prediction_dynamic`, keeping `scripts/streaming_memory_model.py` 100% byte-identical to `main` on all `16/16` original sweep cells). Runs in isolated `/root/autodl-tmp/venv_modern` (`4.57.1`, `2.10.0+cu128`, **20 workers** = `10` cells × `lean` + `attribution`). Because dynamic `Qwen2RotaryEmbedding.forward(self, x, position_ids)` removes `seq_len=` and persistent `cos_cached`/`sin_cached` buffers (`J = 0`), persistent table rows drop from `4 * d_h * copies * P` to `0`, while `Forward` charges transient `4 * q * d_h` FP16 rotary bytes.

| Cell (`clip 245`) | Pinned Cal. Peak (MiB) | Pinned Stage | Dynamic Raw Peak (MiB) | Dynamic Raw Stage | Dynamic Cal. Peak (MiB) | Dynamic Cal. Stage | $\Delta_{\mathrm{dyn}-\mathrm{pin}}$ Cal. (MiB) |
|---|---:|---|---:|---|---:|---|---:|
| `245-0.5b-f8-kv784-native` | 3,351.07 | `chunk_prefill` | 3,115.34 | `chunk_prefill` | 3,158.44 | `chunk_prefill` | `-192.63` |
| `245-0.5b-f16-kv784-native` | 4,751.83 | `chunk_prefill` | 4,507.30 | `chunk_prefill` | 4,550.39 | `chunk_prefill` | `-201.44` |
| `245-0.5b-f16-kv784-all` | 2,043.02 | `vision_tower` | 1,970.31 | `vision_tower` | 2,034.59 | `vision_tower` | `-8.43` |
| `245-0.5b-f16-kv4000-all` | 2,081.29 | `vision_tower` | 2,008.58 | `vision_tower` | 2,072.87 | `vision_tower` | `-8.43` |
| `245-0.5b-f16-kv50000-all` | 3,729.40 | `qa_decode` | 3,679.97 | `qa_decode` | 3,716.42 | `qa_decode` | `-12.98` |
| `245-7b-f16-kv784-native` | 18,856.08 | `chunk_prefill` | 18,342.71 | `chunk_prefill` | 18,385.80 | `chunk_prefill` | `-470.27` |
| `245-7b-f16-kv784-all` | 16,077.64 | `chunk_prefill` | 16,019.23 | `chunk_prefill` | 16,062.32 | `chunk_prefill` | `-15.32` |
| `245-7b-f16-kv4000-all` | 16,449.32 | `chunk_prefill` | 16,390.90 | `chunk_prefill` | 16,434.00 | `chunk_prefill` | `-15.32` |
| `245-7b-f16-kv16000-all` | 18,278.83 | `qa_decode` | 18,225.53 | `qa_decode` | 18,261.98 | `qa_decode` | `-16.85` |
| `245-7b-f16-kv50000-all` | 24,322.69 | `qa_decode` | 24,260.28 | `qa_decode` | 24,296.73 | `qa_decode` | `-25.95` |

---

## 5. Workstream C4: `InternVL` Config Audit (Zero Weight Downloads) [VERIFIED]

Queried Hugging Face Hub `config.json` + blob metadata without downloading weights:

| Candidate Repo | Public Access | `model_type` / Arch | Native `transformers==4.57.1` (No `trust_remote_code`)? | Vision Tower (`patch`, `img`) & Projector | LLM Backbone (`L, H, H_kv, d_h, d, d_ff, V`, `dtype`) | Safetensors Size |
|---|---|---|---|---|---|---|
| `OpenGVLab/InternVL2_5-1B` | Yes | `InternVLChatModel` | No (`internvl_chat`; requires `trust_remote_code=True`) | `intern_vit_6b` (24L, 1024d, 4096ff, p=14, img=448), `downsample=0.5` (`256 tok/frame` @ 448px) | `qwen2` (24L, H=14, H_kv=2, d_h=64, d=896, d_ff=4864, V=151,674, `bfloat16`) | 1.75 GiB (`1,876,463,472` B) |
| `OpenGVLab/InternVL2_5-8B` | Yes | `InternVLChatModel` | No (`internvl_chat`; requires `trust_remote_code=True`) | `intern_vit_6b` (24L, 1024d, 4096ff, p=14, img=448), `downsample=0.5` (`256 tok/frame` @ 448px) | `internlm2` (32L, H=32, H_kv=8, d_h=128, d=4096, d_ff=14336, V=92,553, `bfloat16`) | 15.04 GiB (`16,150,800,432` B) |
| `OpenGVLab/InternVL2_5-1B-hf` | No (`HTTP 401: Unauthorized`) | — | — | — | — | — |
| `OpenGVLab/InternVL2_5-8B-hf` | No (`HTTP 401: Unauthorized`) | — | — | — | — | — |
| `OpenGVLab/InternVL3-1B-hf` | Yes | `InternVLForConditionalGeneration` | Yes (`InternVLForConditionalGeneration`) | `internvl_vision` (24L, 1024d, 4096ff, p=[14, 14], img=[448, 448]), `downsample=0.5` (`256 tok/frame` @ 448px) | `qwen2` (24L, H=14, H_kv=2, d_h=64, d=896, d_ff=4864, V=151,674, `bfloat16`) | 1.75 GiB (`1,876,478,048` B) |
| `OpenGVLab/InternVL3-8B-hf` | Yes | `InternVLForConditionalGeneration` | Yes (`InternVLForConditionalGeneration`) | `internvl_vision` (24L, 1024d, 4096ff, p=[14, 14], img=[448, 448]), `downsample=0.5` (`256 tok/frame` @ 448px) | `qwen2` (28L, H=28, H_kv=4, d_h=128, d=3584, d_ff=18944, V=151,674, `bfloat16`) | 14.80 GiB (`15,888,846,496` B) |

### 5.1 C4 Decision Options `[HYPOTHESIS]`
- **Option A (`OpenGVLab/InternVL3-1B-hf` + `OpenGVLab/InternVL3-8B-hf`):** Native `transformers==4.57.1` (`InternVLForConditionalGeneration`), zero `trust_remote_code`, tests cross-vision-encoder generalization (`InternViT-300M` + `pixel_shuffle` 256 tok/frame vs. SigLIP 196 tok/frame) on native `Qwen2` backbones (`1.75` + `14.80 GiB` = `16.55 GiB`).
- **Option B (`OpenGVLab/InternVL2_5-1B` + `OpenGVLab/InternVL2_5-8B`):** Exact `InternVL2.5` branding; requires `trust_remote_code=True` (`InternVLChatModel`) and switches 8B LLM to **`InternLM2ForCausalLM`** (`32L, H=32, H_kv=8, d_h=128, d=4096, d_ff=14336, V=92,553`; `1.75` + `15.04 GiB` = `16.79 GiB`), adding non-Qwen LLM family coverage alongside custom `wqkv` hook engineering.

---

## 6. Total Resource Budget Summary `[HYPOTHESIS]`

| Workstream | Scope | Env | Disk / Download | Workers | Est. GPU Time |
|---|---|---|---|---:|---|
| C1 (`J=0` Dynamic RoPE) | Clip 245, 10 cells | `venv_modern` (`4.57.1`) | Reuses OneVision weights + clip 245 | 20 | ~12–18 min `[HYPOTHESIS]` |
| C2 (Untargeted + LOCO) | 24 clips (`0.5B`) + 8 clips (`7B`), `4K`/`16K` Full stack | `gate0_venv` (`4.45.0.dev0`) | `3.74 GiB` (24 MP4s) + `~225 MiB` temp `frames.npy` | 128 | ~45–70 min `[HYPOTHESIS]` |
| C3 (Controlled OOM) | Clip 245, 7 pairs × 2 allocators (`16`/`24 GiB`) | `gate0_venv` (`4.45.0.dev0`) | Reuses `7B` + clip 245 | 14 | ~10–14 min `[HYPOTHESIS]` |
| **C1–C3 Subtotal** | — | 2 venvs | **`3.74 GiB` media** (plus OneVision weights) | **162** | **~67–102 min `[HYPOTHESIS]`** |
| **C4 (`InternVL3-hf` port)** | 16 cells (clips `453`, `245`, `408`, `227`; `1B` + `8B`) | `venv_modern` (`4.57.1`) | **`~16.55 GiB` weights** + reuses clips `453`, `245`, `408`, `227` (`~1.10 GiB`) | **32** | **~25–35 min `[HYPOTHESIS]`** |
| **Path C Total** | **104 cells** (`10` C1 + `64` C2 + `14` C3 + `16` C4) | 2 venvs | **`4.85 GiB` unique MP4s** (`28` clips) + OneVision + `InternVL3-hf` weights | **194** | **~92–137 min `[HYPOTHESIS]`** |

---

## 7. Workstream C4 Decision Gate & Frozen `InternVL3-hf` Matrix `[VERIFIED]`

- **Gate Result:** **Option A (`OpenGVLab/InternVL3-1B-hf` + `OpenGVLab/InternVL3-8B-hf`) locked.**
  - **Why Option B (`OpenGVLab/InternVL2_5-1B` + `OpenGVLab/InternVL2_5-8B`) failed the `transformers>=4.50` CPU gate:**
    1. `PreTrainedModel.generate` was removed from `PreTrainedModel` in `transformers>=4.50` (`hasattr(PreTrainedModel, "generate") == False` in `5.10.2`), breaking `InternVLChatModel` / `InternLM2ForCausalLM` generation inheritance without `GenerationMixin`.
    2. `INTERNLM2_ATTENTION_CLASSES` only registers `eager` and `flash_attention_2` (zero PyTorch `sdpa` backend), forcing an `eager` O($N^2$) attention fallback unless a custom `flash-attn` wheel is compiled.
  - **Why Option A passed cleanly:** Native `InternVLForConditionalGeneration` in `transformers>=4.52` (`4.57.1`), zero `trust_remote_code`, native PyTorch SDPA, native `DynamicCache`, native `logits_to_keep`, native `bfloat16` (`1B = 1,604,586,240` B deduped parameter bytes; `8B = 14,801,548,288` B deduped parameter bytes), `InternViT-300M` (`24L`, `1024d`, `4096ff`, `14x14` patch on `448x448`, `downsample_ratio=0.5` -> `256` tokens/frame), and shared Qwen2 chat prefix `<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n` (`14` tokens, `<img>=151665`, `<IMG_CONTEXT>=151667`, `</img>=151666`).
- **Frozen matrix:** `scripts/path_c4_matrix.json` (`sha256: 418e3bf63df0b71ca04847a28ab3ebee755591faee312e180b5730cbb692d8b5`, `16` cells × `{lean, attribution}` = `32` workers, dynamic RoPE `J = 0`, `l-1 > 31,744` compaction).

| Cell | Group | Clip | Model | $F$ | Budget | Arm | Raw $\hat{M}$ (MiB) | Pred. Stage | Margin (MiB) |
|---|---|---:|---|---:|---:|---|---:|---|---:|
| `iv3-453-1b-f16-kv784-native` | `anchor` | 453 | `1b` | 16 | 784 | `native` | 5,178.34 | `chunk_prefill` | 3,299.90 |
| `iv3-453-1b-f16-kv784-all` | `anchor` | 453 | `1b` | 16 | 784 | `all` | 1,878.44 | `vision_tower` | 88.71 |
| `iv3-245-1b-f8-kv784-all` | `sweep` | 245 | `1b` | 8 | 784 | `all` | 1,709.10 | `vision_tower` | 47.68 |
| `iv3-245-1b-f16-kv784-native` | `sweep` | 245 | `1b` | 16 | 784 | `native` | 5,178.34 | `chunk_prefill` | 3,299.90 |
| `iv3-245-1b-f16-kv784-all` | `sweep` | 245 | `1b` | 16 | 784 | `all` | 1,878.44 | `vision_tower` | 88.71 |
| `iv3-245-1b-f16-kv4000-all` | `sweep` | 245 | `1b` | 16 | 4,000 | `all` | 1,916.72 | `vision_tower` | 25.90 |
| `iv3-245-1b-f16-kv16000-all` | `sweep` | 245 | `1b` | 16 | 16,000 | `all` | 2,297.13 | `chunk_prefill` | 95.32 |
| `iv3-245-1b-f16-kv50000-all` | `sweep` | 245 | `1b` | 16 | 50,000 | `all` | 3,631.48 | `chunk_prefill` | 111.93 |
| `iv3-245-8b-f8-kv784-all` | `sweep` | 245 | `8b` | 8 | 784 | `all` | 14,600.63 | `chunk_prefill` | 271.61 |
| `iv3-245-8b-f16-kv784-native` | `sweep` | 245 | `8b` | 16 | 784 | `native` | 18,030.55 | `chunk_prefill` | 3,532.19 |
| `iv3-245-8b-f16-kv784-all` | `sweep` | 245 | `8b` | 16 | 784 | `all` | 15,013.94 | `chunk_prefill` | 515.58 |
| `iv3-245-8b-f16-kv4000-all` | `sweep` | 245 | `8b` | 16 | 4,000 | `all` | 15,391.50 | `chunk_prefill` | 502.31 |
| `iv3-245-8b-f16-kv16000-all` | `sweep` | 245 | `8b` | 16 | 16,000 | `all` | 17,024.57 | `qa_decode` | 224.25 |
| `iv3-245-8b-f16-kv50000-all` | `sweep` | 245 | `8b` | 16 | 50,000 | `all` | 23,074.80 | `qa_decode` | 1,987.06 |
| `iv3-408-1b-f16-kv16000-all` | `schedule_flip` | 408 | `1b` | 16 | 16,000 | `all` | 2,297.13 | `chunk_prefill` | 73.52 |
| `iv3-227-1b-f16-kv16000-all` | `schedule_flip` | 227 | `1b` | 16 | 16,000 | `all` | 2,297.13 | `chunk_prefill` | 105.62 |

