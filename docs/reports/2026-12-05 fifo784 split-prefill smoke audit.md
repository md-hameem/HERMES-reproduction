# FIFO 784 split-prefill smoke audit

5 December 2026 (Asia/Shanghai)

[VERIFIED] Both AutoDL workers exited successfully on the RTX 4080 SUPER using pinned checkout 0caa1c14c3e49ab74989ee3adbcd67980d5c1953, model snapshot 74dd0bf867a4cda7950c17663794267c60cf4b40, PyTorch 2.10.0+cu128, CUDA 12.8, and FP16. The evidence bundle is 87,298 bytes and has SHA-256 0146a6cee76f8df5ac3e9e8d8db51a1c33a118d4c5781212ce0702d5efb6a936. The executed notebook sources match the maintained notebook. The extracted worker matches the recorded SHA and the notebook worker source. [Evidence ZIP](../../evidence/archives/fifo784-prefill-smoke-129iv9gb.zip) · [Executed notebook](../../notebooks/executed/2026-12-05_hermes-fifo784-split-prefill.ipynb) · [Maintained notebook](../../notebooks/autodl/hermes-fifo784-split-prefill.ipynb)

[VERIFIED] Both arms independently passed the existing artifact validator. On sample 480, the same 338 frames were passed through 24 outer chunks at FIFO 784. The recorded LLM forwards changed from 24 to 45 per measured pass. Cache and RoPE traces are byte-identical across the two arms, including resets on chunks 12 and 23. Both profiling and warmed latency passes gave the same five choices, A, A, A, B, B. Both arms scored 4/5.

| Metric | Baseline 16 | Split 8 | Change |
|---|---:|---:|---:|
| Peak allocated VRAM | 4,722.83 MiB | 3,384.11 MiB | −1,338.72 MiB (−28.35%) |
| Peak reserved VRAM | 4,816 MiB | 3,442 MiB | −1,374 MiB (−28.53%) |
| Total chunk-prefill time | 1.481 s | 1.571 s | +90.46 ms |
| Median question-arrival TTFT | 4,106.09 ms | 4,181.31 ms | +75.23 ms between arm medians |
| Median answer-completion latency | 4,329.47 ms | 4,395.59 ms | +66.12 ms between arm medians |

[VERIFIED] Chunk prefill contained the allocated peak in both arms. The prespecified median of paired per-question TTFT differences was −5.38 ms and the corresponding completion latency change was −8.35 ms. Split TTFT was lower on three questions and higher on two. The five paired TTFT changes in order were −26.49, −5.38, +75.23, +3.41 and −615.18 ms. The frozen criteria therefore gave SMOKE_PASS. The arm medians summarize each set of measurements separately.

[HYPOTHESIS] The within-clip memory reduction is worth checking across further clips. This single fixed-order run is insufficient to establish a reliable latency improvement or a population accuracy result. A subsequent bounded replication should balance arm order, report paired latency distributions, and retain the same frame order, outer evictions, and answer-parity checks. The original Gate 0 remains failed and Gate 1 stays on hold.
