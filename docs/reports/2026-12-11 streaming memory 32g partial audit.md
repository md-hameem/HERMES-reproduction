# Streaming OneVision 32 GiB session audit

11 December 2026

## 1. Session and hardware integrity

[VERIFIED] ZIP SHA-256 `b456f90e26e19d0424e2df67b1bb9d5dd6f28301c208dd9034f2bb6791bc9f16` matches the receipt. All 272 ZIP entries passed the CRC check. The supplied preparation manifest has SHA-256 `96bc2fae87b790b523fa7ad5dce000535d2a548b27f54a171e2ffd72c18593d8`, equal to the session manifest. All ten source hashes match the operator-recorded Git commit `8cf54ff3cfd58f7166e1e4a5db3bdd74803d117c`. All 40 saved worker receipts, including preflight, match their outputs, and the corresponding workers agree on hardware and versions. The GPU is **NVIDIA GeForce RTX 4080 SUPER**, **32,230.8125 MiB** visible to PyTorch and **32,760 MiB** reported by `nvidia-smi` in the supplied notebook. Driver **595.71.05**, PyTorch **2.10.0+cu128**, runtime CUDA **12.8**, Transformers **4.45.0.dev0**. The archive preserves the source data. [Run ZIP](../../evidence/archives/streaming-memory-32g-2026-12-11/run.zip) · [Prepared manifest](../../evidence/archives/streaming-memory-32g-2026-12-11/prepared.json) · [Receipt](../../evidence/archives/streaming-memory-32g-2026-12-11/archive.json)

| Block | Elapsed or duration from saved evidence | Deadline outcome |
|---|---|---|
| Preflight | 40.89 s since session clock start | Passed by 00:15 |
| Anchor | 6 min 27.85 s after preflight; finished at 00:07:08.74 | Passed by 00:45 |
| Sweep | About 13 min 41 s after anchor to the failed worker log at about 00:20:50 | Stopped on worker exception, before 02:30 |
| Parity | Unrun | Gate unevaluated |
| Archive | Receipt and verified ZIP exist. Exact packaging duration and billing shutdown time are absent | Hard shutdown time unverifiable |

[VERIFIED] Recorded session start was **13:08:18 UTC**. The failed worker's timestamp comes from the ZIP modification timestamp and is approximate. The saved coordinator log ends at the start of archival and the worker log preserves its exception. No executed block is documented as overrunning its deadline.

## 2. Preflight and historical 50K gap

[VERIFIED] The isolated short/long probe used 4,013 and 50,013 slots before prefill. MiB values below are entry allocated and peak allocated/reserved.

| Stage | Short entry | Short alloc/res | Long entry | Long alloc/res | Dispatched attention or scoring kernels |
|---|---:|---:|---:|---:|---|
| Visual prefill | 1,983.40 | 3,948.48 / 4,078 | 2,531.27 | 5,150.07 / 5,796 | Efficient SDPA at both lengths, `aten::_scaled_dot_product_efficient_attention`, `aten::_efficient_attention_forward`, CUTLASS `fmha_cutlassF_f16_aligned_64x64_rf_sm80` |
| HERMES scoring | 2,022.04 | 3,159.71 / 4,078 | 2,684.56 | 12,158.57 / 13,316 | Manual dense path, `aten::bmm` allocation, FP32 `aten::_softmax` and CUTLASS GEMMs. CUDA softmax `cunn_SoftMaxForwardReg` short, `cunn_SoftMaxForward<4>` long. |
| HERMES pruning | 3,051.38 | 3,107.98 / 4,084 | 11,262.48 | 11,989.79 / 13,316 | No attention kernel reported. Allocating ops include `aten::empty`, `aten::resize_`, and `aten::cat`. |

[VERIFIED] The scoring peak grows **8,998.85 MiB**, or **8,336.33 MiB after subtracting the change in stage entry allocation**. The saved score shapes and the code's cast to FP16 give **1,027.85 → 8,574.73 MiB** of retained scorer tensors, an increase of **7,546.88 MiB**. Pruning's long-context peak is large because it enters with the score lists already live. Visual prefill increases by **1,201.59 MiB** and uses the same efficient attention backend at both lengths. [Manual scorer code](../../inference/llavaov_hermes.py#L522)

[HYPOTHESIS] **Yes, retained HERMES scoring tensors are sufficient to explain the historical 6.62 GiB residual.** The probe establishes the mechanism and shows a retained-payload increase larger than the historical residual. The archived historical cumulative counter still cannot assign an exact share of that run's peak to the scorer. [Historical residual calculation](<2026-12-11 streaming memory CPU gate.md#2-original-hermes-50k-peak>)

## 3. Five-arm anchor and RoPE GPU verification

[VERIFIED] Sample 453, 0.5B, FIFO 784, F=16. All five arms have exact matching greedy tokens, choices, cache/RoPE traces and the saved tensor hash. Peak values are from lean replay. Winning stages come from the matching attribution pass. Negative deltas are reductions from the native arm.

| Arm | Alloc MiB | Res MiB | Winning stage | RoPE rows at peak | Δ allocated vs native | Δ reserved vs native |
|---|---:|---:|---|---|---:|---:|
| Native | 4,750.6812 | 6,016 | chunk_prefill | 24 × 34,313 | 0 | 0 |
| logits16 | 2,876.3682 | 3,326 | vision_tower | 24 × 34,313 | −1,874.3130 | −2,690 |
| logits16 + capture | 2,262.8350 | 2,558 | vision_tower | 24 × 34,313 | −2,487.8462 | −3,458 |
| logits16 + share_rope | 2,682.7612 | 3,148 | vision_tower | 1 × 34,313 | −2,067.9199 | −2,868 |
| All three | 2,067.2964 | 2,284 | vision_tower | 1 × 34,313 | −2,683.3848 | −3,732 |

[VERIFIED] The registered sharing and combined comparisons use logits16 as their reference. Capture alone saved **613.5332 MiB allocated / 768 MiB reserved**. Sharing saved **193.6069 / 178 MiB**, **9.6069 MiB above 184** and **1.3931 MiB below 195**. Capture plus sharing saved **809.0718 / 1,042 MiB**, **10.0718 MiB above 799** and **0.9282 MiB below 810**. Both allocated values are inside their registered ranges. Reserved savings had no registered numerical targets. [Pre-registration](../research_log.md#106-shared-qwen2-rotary-tables-and-sample-453-pre-registration)

[VERIFIED] The anchor records reproduce the saved calibration anchor hash. The saved calibration predates the held-out records. The seven offsets in MiB were **vision_tower 64.2849655151**, **projector_pool 38.5984420776**, **chunk_prefill 43.0950241089**, **compression 35.2421798706**, **qa_prefill 35.5342788696**, **qa_decode 36.4506683350**, and **naive 968.8705444336**. No offsets were re-fit.

## 4. Blind held-out sweep

[VERIFIED] The first 15 cell forecasts match independent evaluation with the saved offsets and schedules. Fourteen cells have complete lean and attribution results. The 15th has a valid lean receipt. The 16th never entered the scheduler. All memory values are MiB. Percent error divides by measured allocated peak. The Native 50K forecast marked with an asterisk was reconstructed from frozen inputs and was never logged as dispatched.

| Model | F | KV | Arm | Predicted peak | Measured alloc/res | Abs error | % error | Naive error | Predicted stage | Actual stage | Pass/Fail |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| 0.5B | 8 | 784 | Native | 3,351.07 | 3,348.09 / 3,952 | 2.98 | 0.089 | 665.33 | chunk_prefill | chunk_prefill | Pass |
| 0.5B | 8 | 784 | All | 1,914.50 | 1,911.45 / 2,076 | 3.05 | 0.160 | 771.31 | vision_tower | vision_tower | Pass |
| 0.5B | 16 | 784 | Native | 4,751.83 | 4,752.68 / 6,528 | 0.85 | 0.018 | 2,069.92 | chunk_prefill | chunk_prefill | Pass |
| 0.5B | 16 | 784 | All | 2,043.02 | 2,066.98 / 2,392 | 23.97 | 1.160 | 615.78 | vision_tower | vision_tower | Pass |
| 0.5B | 16 | 4,000 | Native | 4,827.79 | 4,836.55 / 6,608 | 8.76 | 0.181 | 2,116.10 | chunk_prefill | chunk_prefill | Pass |
| 0.5B | 16 | 4,000 | All | 2,081.29 | 2,105.27 / 2,472 | 23.98 | 1.139 | 615.18 | vision_tower | vision_tower | Pass |
| 0.5B | 8 | 16,000 | All | 2,420.06 | 2,423.41 / 2,700 | 3.34 | 0.138 | 437.67 | qa_decode | qa_decode | Pass |
| 0.5B | 16 | 50,000 | All | 3,729.40 | 3,729.39 / 7,794 | 0.002 | 0.000054 | 469.88 | qa_decode | qa_decode | Pass |
| 7B | 16 | 784 | Native | 18,856.08 | 18,906.53 / 20,976 | 50.45 | 0.267 | 2,576.52 | chunk_prefill | chunk_prefill | Pass |
| 7B | 16 | 784 | All | 16,077.64 | 16,125.74 / 16,744 | 48.09 | 0.298 | 204.27 | chunk_prefill | chunk_prefill | Pass |
| 7B | 16 | 4,000 | Native | 19,208.51 | 19,272.40 / 20,816 | 63.88 | 0.331 | 2,766.52 | chunk_prefill | chunk_prefill | Pass |
| 7B | 16 | 4,000 | All | 16,449.32 | 16,501.96 / 16,812 | 52.65 | 0.319 | 3.92 | chunk_prefill | chunk_prefill | Pass |
| 7B | 16 | 16,000 | Native | 20,523.58 | 20,569.48 / 22,636 | 45.90 | 0.223 | 3,407.34 | chunk_prefill | chunk_prefill | Pass |
| 7B | 16 | 16,000 | All | 18,278.83 | 18,309.04 / 19,190 | 30.21 | 0.165 | 1,146.91 | qa_decode | qa_decode | Pass |
| 7B | 16 | 50,000 | All | 24,322.69 | 24,353.28 / 27,272 | 30.60 | 0.126 | 5,331.78 | qa_decode | Unverified | Peak pass; attribution failed |
| 7B | 16 | 50,000 | Native | 25,023.38* | — | — | — | — | qa_decode* | — | Unrun |

[VERIFIED] **Stage accuracy was 14/14** among attributable cells, with all three predicted winning stages observed. Those 14 had median/max staged errors **23.97/63.88 MiB**, versus **718.32/3,407.34 MiB** for naive. Including the valid boundary lean result gives **15/15** peak measurements within both thresholds, a median/max error of **23.98/63.88 MiB** versus **771.31/5,331.78 MiB** naive, and a maximum percent error of **1.16%**. The normal sweep summary was never written. These are offline comparisons against unmodified frozen forecasts.

[VERIFIED] **7B/784/All** was below **16,384 MiB** allocated by **258.26 MiB** and above it in reserved memory by **360 MiB**. **7B/50K/All** lean fit on this GPU with **24,353.28 MiB allocated**, **222.72 MiB below 24,576**, and **27,272 MiB reserved**, **2,696 MiB above 24,576**. Its attribution worker exited at model load with `ValueError: Shared RoPE requires identical cos_cached buffers across layers`. It was not a CUDA OOM. **7B/50K/Native** has no job, prediction or measurement record in the ZIP.

[HYPOTHESIS] The attribution worker's RoPE error does not isolate whether unequal values, buffer shape, device or dtype triggered the guard. The lean peak alone cannot establish its bottleneck stage.

## 5. Held-out parity

[VERIFIED] Block 3 was never reached. Zero of the registered 100 model-question pairs were evaluated under the Block 3 protocol. No Block 3 mismatch list exists, and neither backbone has a verified 50-question full-stack parity result from this session. The anchor parity and the earlier successful lean/attribution comparisons are scoped to their recorded arms.

## 6. Binary kill-criteria verdict

- **(a) PASS for available measurements [VERIFIED].** All **15/15** eligible saved allocated peaks are within **both 300 MiB and 5%**.
- **(b) PASS for attributable cells [VERIFIED].** The staged predictor clearly beat naive on median and maximum absolute error, and matched **14/14** observed winning stages. Actual stage at the 50K full-stack boundary remains unavailable.
- **(c) NOT MET [VERIFIED].** Block 3 was unrun. Exact held-out greedy-token and answer-choice parity cannot pass without the registered comparisons.

**FAIL overall [VERIFIED].** The registered study did not complete. Stop GPU work and diagnose the exact RoPE guard miss before deciding between a thesis chapter and revised publication scope. The saved measurements support a strong scoped predictor result. They do not establish the full-stack cross-backbone parity claim.
