# SigLIP encoder-output diagnostic on sample 453

**8 December 2026 · Direction B**

[VERIFIED] The supplied ZIP passed CRC verification and has SHA-256 `aa9746ef9563451f690693cd0fb4d738d730a973629b52e22eeb9fd5db60cabb`. The executed cell sources and embedded worker match the maintained files. Both timed workers exited successfully, and the Gate 0 artifact validator and recomputed diagnostic summary agreed with the archived results. Both arms ran on the RTX 4080 SUPER with the pinned FP16 model and matched `sdpa` / `SiglipSdpaAttention` in the tensor and profiling phases. [Evidence ZIP](../../evidence/archives/siglip-vision-diagnostic-453-zrxtll27.zip) · [Executed notebook](../../notebooks/executed/2026-12-08_hermes-siglip-vision-diagnostic-453.ipynb) · [Runnable notebook](../../notebooks/autodl/hermes-siglip-vision-diagnostic-453.ipynb)

[VERIFIED] The untimed gate reported a byte-for-byte match for the real `[16,729,1152]` FP16 pre-normalization tensor on the 16 staged frames in chunk 24 (sampled indices 335–350). The archived input, pre-normalization and pooled-output hashes match across arms. The source performs the raw byte comparison before launching the two profiles. The raw comparison tensors were temporary, so offline verification covers the recorded hashes and the passing gate. The unpooled projector output was not hashed separately. The timed arms agreed on all five answers (`A A A D A`, 2/5 correct each), and their physical KV and RoPE files were byte-identical.

| Peak metric | logits16 (MiB) | Encoder capture (MiB) | Capture minus logits16 (MiB) |
| --- | ---: | ---: | ---: |
| Vision tower allocated | 2,846.97314453125 | 2,231.87939453125 | −615.09375 |
| Vision tower reserved | 2,998 | 2,378 | −620 |
| Full replay allocated | 2,846.97314453125 | 2,231.87939453125 | −615.09375 |
| Full replay reserved | 2,998 | 2,378 | −620 |

[VERIFIED] **Both thresholds passed.** Allocated VRAM fell by 615.09 MiB (21.6%) in both scopes, clearing the 128 MiB tower and 64 MiB full-replay thresholds. The reduction is 76.89 MiB below the 691.98 MiB hidden-state storage estimate. The tower still contained the high-water mark. LLM chunk-prefill peak remained 2,116.83 MiB in both arms. The profiled vision-stage sum was 3.509 s for logits16 and 3.517 s for encoder capture across 29 chunks.

[VERIFIED] In the warmed lean replay, median within-question TTFT increased by 183.01 ms and total answer latency by 182.84 ms. The five TTFT changes ranged from −307.78 to +705.87 ms. The run lasted 5 min 15 s, including 3 min 36 s of shared CPU staging.

[HYPOTHESIS] This is a one-clip engineering result. Latency variation, fixed arm order and the single hardware configuration leave generalization and the latency effect unresolved. The difference from the tensor-storage estimate does not identify particular allocator blocks. No wider run is part of this diagnostic.
