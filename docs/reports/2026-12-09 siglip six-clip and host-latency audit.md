# SigLIP six-clip memory and sample 453 host latency audit

**9 December 2026 · Direction B**

## Gate 0 six-clip memory and parity

[VERIFIED] The memory/parity bundle finished first on 8 December at 23:40 China time. ZIP CRC passed. SHA-256 is `8aab37f45e23c655349ff0b39d2bf1f31d678afde78dad6e4c848fc70562aaa9`. Both embedded workers and the executed notebook matched the maintained sources. All six first-full-chunk FP16 gates recorded matching pre-norm and pooled-output hashes and a passing byte comparison. Raw comparison tensors were temporary. Both arms used SDPA. All 30 choices matched across arms and all six pairs had byte-identical physical KV and RoPE traces. [Memory bundle](../../evidence/archives/siglip-gate0-memory-r05m6y_v.zip)

[VERIFIED] Within each clip the recorded tower and full-replay peaks yield the same deltas. The baseline peak vision call was 16 frames on every clip.

| Sample | Allocated baseline → capture (MiB) | Reserved baseline → capture (MiB) | Allocated saving (MiB) | Allocated shortfall vs. estimate (MiB) | Parity and thresholds |
| --- | ---: | ---: | ---: | ---: | --- |
| 290 | 2,837.91 → 2,222.82 | 2,938 → 2,318 | 615.09 | 51.26 | Pass |
| 278 | 2,837.91 → 2,222.82 | 2,938 → 2,318 | 615.09 | 51.26 | Pass |
| 480 | 2,846.98 → 2,231.89 | 2,998 → 2,378 | 615.09 | 51.26 | Pass |
| 200 | 2,838.95 → 2,223.85 | 2,978 → 2,358 | 615.09 | 51.26 | Pass |
| 453 | 2,846.97 → 2,231.88 | 2,998 → 2,378 | 615.09 | 51.26 | Pass |
| 449 | 2,846.98 → 2,231.89 | 3,018 → 2,398 | 615.09 | 51.26 | Pass |

[VERIFIED] All six cleared the 128 MiB tower and 64 MiB replay thresholds. The exact allocated saving was 615.09375 MiB and the reserved saving was 620 MiB in both scopes. The allocated saving was 92.31% of the 666.3515625 MiB estimate, so no clip triggered the descriptive below-90% flag. The 51.2578125 MiB difference remains unexplained allocator or peak-timing slack. The original HERMES 4K archive-parity failure is a separate historical result.

## Sample 453 host latency

[VERIFIED] The host run started after the six-clip check and finished on 9 December at 00:13 China time. Its protocol names the audited memory bundle. ZIP CRC passed. SHA-256 is `dfccc9654af663c1744e93ffd0b0e565e326897244e2194734336feb45cf9d6c`. The executed notebook and both workers matched the maintained sources. The tensor gate passed, both arms used SDPA, and all 12 alternating lean pairs and 24 attributed replays validated. All 48 worker exit codes were zero. The summary exactly reproduced from the raw artifacts. [Host bundle](../../evidence/archives/siglip-host-453-2rmfqlbt.zip) · [Preregistered rules](../research_log.md#99-ordered-siglip-memory-and-host-checks-approved)

[VERIFIED] Headline lean q1–q4 TTFT below is capture minus logits16. Each repeat contributes the median of its four matched question deltas. The interval is the prespecified 95% percentile bootstrap over six repeat pairs within each order.

| Order | Lean median TTFT delta (ms) | 95% interval (ms) |
| --- | ---: | ---: |
| Baseline first | +44.97 | −425.48 to +229.29 |
| Capture first | +52.29 | −154.26 to +120.78 |

[VERIFIED] **Not detectable at this noise level.** Both intervals include zero. The attributed split accounted for at least 98.89% of TTFT in all 96 measured question records. Its largest absolute residual was 44.03 ms (1.108%) in baseline-first pair 3, logits16, q4. The attributed total medians were +2.78 ms [−101.09, +211.50] and −6.93 ms [−94.41, +213.87], respectively. The instrumented hook bucket was about +0.40/+0.44 ms by order. The other recorded stage intervals did not establish a consistently positive effect in both orders. No stage was attributed as the cause of a lean TTFT slowdown under the preregistered rule.

[HYPOTHESIS] Repeatability of the allocated saving is supported across the six tested clips on this one hardware configuration. The host diagnostic leaves latency equivalence and the cause of the positive lean point estimates unresolved. Both runs stopped at their approved scopes.
