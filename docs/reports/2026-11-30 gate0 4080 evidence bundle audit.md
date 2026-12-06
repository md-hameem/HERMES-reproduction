# Gate 0 RTX 4080 SUPER evidence bundle audit

30 November 2026

[VERIFIED] The uploaded gate0-4080-evidence.tgz is 9,197,046 bytes. SHA-256 f01f4330a5dda724b4242743c9d32e16dcd4e691cc7554fd54388f8059652478. The bundle contains 147 regular files and 33 directories. The audit copied only expected artifact members into a temporary directory and ran the existing Gate 0 validator against the frozen archive inputs.

[VERIFIED] Of 24 expected clip–arm runs, 21 passed offline validation. HERMES 4K failed archive answer parity on sample 449, video 132, question index 2. Both Small arms on that clip are absent. The saved archived-runner control agrees with all five failed-arm choices, B, B, A, C, B. The original archive predicted C at question index 2. The parent log contains the parity error and no Gate 0 PASS marker. [Incident report](<2026-11-30 gate0 archive parity failure.md>) · [Control report](<2026-11-30 gate0 archived runner parity control.md>) · [Artifact validator](../../scripts/profile_streaming_gate0.py)

## Five matched clips

[VERIFIED] Samples 290, 278, 480, 200 and 453 have all four arms. Their validated run metadata share NVIDIA GeForce RTX 4080 SUPER, PyTorch 2.10.0+cu128, CUDA 12.8 and FP16. The table reports medians of the five per-clip absolute peaks and medians of all 25 warmed query latencies per arm.

| Arm | Correct | Peak allocated MiB | Peak reserved MiB | TTFT s | Answer completion s |
|---|---:|---:|---:|---:|---:|
| FIFO 4K | 15/25 | 4,790.75 | 4,984 | 3.249 | 3.451 |
| HERMES 4K | 15/25 | 4,791.20 | 4,988 | 3.833 | 4.015 |
| FIFO 784 | 16/25 | 4,714.79 | 4,800 | 3.023 | 3.195 |
| HERMES 784 | 16/25 | 4,714.94 | 4,802 | 3.560 | 3.758 |

[VERIFIED] The overall allocated peak occurs in chunk_prefill in every one of the 20 matched runs. Median per-clip sums were 7.72–8.45 s for preprocessing, 3.02–3.05 s for vision, and 1.46–1.83 s for chunk prefill. HERMES compression took 1.98–2.25 s versus about 0.11 s for FIFO. One-time media staging took 179.5–216.9 s per clip. TTFT begins at question arrival and includes frame catch-up. These time scopes are reported separately.

[VERIFIED] The median paired changes on shrinking to 784 visual slots were −75.96 MiB allocated, −184 MiB reserved, and −52.97 ms TTFT for FIFO. HERMES changes were −76.25 MiB allocated, −204 MiB reserved, and −75.13 ms TTFT. The 784 arms retained the same compaction counts as 4K on each matched clip. On three clips their second compaction occurred one chunk later.

[HYPOTHESIS] The five-clip profile identifies chunk prefill as the memory allocation to investigate and preprocessing as the largest timed model-pipeline stage. It does not establish a population accuracy effect or pass Gate 0. The frozen next check remains the single-clip RTX 4090 parity control. Gate 1 is on hold.
