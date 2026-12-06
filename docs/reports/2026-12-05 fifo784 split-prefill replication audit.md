# FIFO 784 split-prefill replication audit

**5 December 2026 · Direction B**

## Evidence and validation

[VERIFIED] The uploaded `fifo784-prefill-replication-u6okqzzp.zip` passed ZIP CRC verification. Its SHA-256 is `af045c2d865ab3407bc28d062a8a679c4940a7e904fa5d95512f0e9386564f40`. All executed notebook cell sources match the maintained notebook. The embedded and archived worker sources match byte for byte. The worker SHA-256 is `5a3cfefa2be694746bfea05b03dda57f145e2fc3ede47a5a77a5be7bf124b30a`. [Notebook](../../notebooks/autodl/hermes-fifo784-split-prefill-replication.ipynb) · [Evidence ZIP](../../evidence/archives/fifo784-prefill-replication-u6okqzzp.zip) · [Executed notebook](../../notebooks/executed/2026-12-05_hermes-fifo784-split-prefill-replication.ipynb)

[VERIFIED] All five staging jobs and all ten workers exited successfully. The existing Gate 0 artifact validator passed for both arms on each clip using the canonical annotations and media hashes. The runner commit was `0caa1c14c3e49ab74989ee3adbcd67980d5c1953` and the model snapshot was `74dd0bf867a4cda7950c17663794267c60cf4b40`. Run metadata recorded RTX 4080 SUPER, PyTorch 2.10.0+cu128, CUDA 12.8 and FP16 on all ten arms. Source hashes matched the archived configuration.

[VERIFIED] Both arms ingested 1,839 frames over 128 unchanged outer chunks. The split used 242 LLM forwards per measured replay versus 128 for the baseline. Each pair's physical cache trace and RoPE compaction trace were byte-identical, with eight compactions per arm across five clips. Each worker's profiled and warmed replay choices also matched. The two arms agreed on all 25 choices and each scored 16/25. Sample 480 was the previous smoke and is excluded here.

## Paired results

[VERIFIED] Values are measured whole-stream peaks using PyTorch allocator counters. Latency columns report the median of five within-question differences for each clip. Positive latency differences mean split8 took longer.

| Sample | First arm | Choices | Allocated peak 16 → 8 (MiB) | Reserved peak 16 → 8 (MiB) | TTFT change (ms) | Answer latency change (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 290 | baseline16 | DDDDD | 4,713.76 → 3,375.04 | 4,736 → 3,402 | −82.66 | −152.73 |
| 278 | split8 | BCAAA | 4,713.76 → 3,375.04 | 4,738 → 3,402 | +63.07 | +26.35 |
| 200 | baseline16 | DDBCA | 4,714.79 → 3,376.07 | 4,800 → 3,442 | +129.89 | +117.25 |
| 453 | split8 | AAADA | 4,722.82 → 3,384.09 | 4,818 → 3,440 | +220.70 | +226.89 |
| 449 | baseline16 | BBDCB | 4,722.83 → 3,384.11 | 4,836 → 3,482 | −20.45 | −38.91 |

[VERIFIED] The recomputed status is **MEMORY_REPLICATED**. Allocated peak fell by 1,338.72 MiB on every clip (28.35–28.40%) and occurred in chunk prefill on both arms. Median reserved peak fell by 1,354 MiB. Total profiled chunk-prefill time across five clips increased from 7.879 to 8.445 s (+7.18%). The median of the five clip-level paired medians was +63.07 ms for TTFT and +26.35 ms for total answer latency. Three clips had positive TTFT changes, including both clips where split8 ran first. The recorded run took 21 min 37 s from protocol start through completion of the arm loop, including 14 min 24 s of CPU staging.

## Scope and next decision

[HYPOTHESIS] The measured memory reduction may generalize to other clips and configurations. The five fixed clips, one hardware and software configuration, and one arm ordering per clip leave the latency effect and broader accuracy behavior unresolved. The benchmark supports a whole-stream memory result with observed answer parity on this cohort. The original Gate 0 archive-parity failure stands. Gate 1 remains on hold pending a separate decision.
