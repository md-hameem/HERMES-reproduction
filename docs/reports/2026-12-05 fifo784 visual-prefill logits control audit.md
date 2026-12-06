# FIFO 784 visual-prefill logits control audit

**5 December 2026 · Direction B**

[VERIFIED] The uploaded `fifo784-logits-control-5c50piec.zip` passed CRC verification. ZIP SHA-256 is `caf168ffba137dde2f134a82af61bd0ea231d49c86cd70ccc8bc512a6d3fee16`. Executed and maintained notebook sources match. The worker SHA-256 is `3e4f878aff31c6dd6b3e7d3002dab88b1d01c1875234cfe41e505707e3cd8626`. All five staging jobs and 15 arm workers exited successfully on the RTX 4080 SUPER with PyTorch 2.10.0+cu128, CUDA 12.8, and FP16. Runner, model config, archive, media, and source provenance checks passed. The maintained summary recomputed exactly from files revalidated with `validate_outputs`. [AutoDL notebook](../../notebooks/autodl/hermes-fifo784-logits-control.ipynb) · [Evidence ZIP](../../evidence/archives/fifo784-logits-control-5c50piec.zip) · [Executed notebook](../../notebooks/executed/2026-12-05_hermes-fifo784-logits-control.ipynb)

[VERIFIED] All three arms agreed on all 25 answers and scored 16/25 each. The physical KV and RoPE traces matched byte for byte within each clip. Baseline16 and logits16 each used 128 measured LLM visual forwards per replay. Split8 used 242. The logits16 trace shows one vocabulary row for every visual prefill. Both other arms retained their full-width behavior.

| Arm | Whole-stream allocated peak (MiB, range) | Reserved peak (MiB, range) | Stage containing allocated peak | Profiled LLM chunk prefill across clips (s) |
| --- | ---: | ---: | --- | ---: |
| baseline16 | 4,713.76–4,722.83 | 4,736–4,836 | chunk_prefill | 7.852 |
| split8 | 3,375.04–3,384.11 | 3,402–3,482 | chunk_prefill | 8.361 |
| logits16 | 2,837.91–2,846.98 | 2,938–3,018 | vision_tower | 6.501 |

[VERIFIED] Logits16 lowered peak allocation by 1,875.84 MiB (39.72–39.80%) versus baseline16 and by 537.12 MiB versus split8 on every clip. Median reserved peak fell by 1,818 MiB and 464 MiB, respectively. LLM chunk-prefill peak under logits16 was 2,107.77–2,116.84 MiB, about 730.14 MiB below the vision-tower peak on each clip. Total profiled chunk prefill fell by 17.20% versus baseline16. The run took 23 min 25 s, including 13 min 29 s of CPU staging.

[VERIFIED] Across clip medians, logits16 changed synchronized TTFT by −15.76 ms versus baseline16 and −0.80 ms versus split8. Corresponding total answer-latency changes were −13.11 ms and +3.77 ms. Against split8, clip-level TTFT differences ranged from −484.89 to +233.53 ms. These five clips give a descriptive latency comparison.

[HYPOTHESIS] The control isolates the effect of limiting the visual output projection on this implementation. It does not directly measure the lifetime of each allocator block. The observed reduction and shift to the vision tower make unused visual logits a sufficient explanation for why splitting the prior baseline appeared valuable. Whether the vision-tower peak can be lowered without reducing accuracy or moving the peak elsewhere requires a separate check.

**Decision.** Use logits16 as the memory reference for subsequent FIFO 784 profiling. Retain fixed split8 as an ablation and close it as a standalone research claim on this evidence. Preserve the latency uncertainty. The original Gate 0 archive-parity failure stands. Gate 1 remains on hold.
