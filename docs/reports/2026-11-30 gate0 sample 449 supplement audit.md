# Gate 0 sample 449 supplement audit

30 November 2026

[VERIFIED] The supplemental tarball is 42,541 bytes, SHA-256 14976fc6b77f924b44353da5e38de4680c05826d92db5c631bd7cc882d9d65a7. Its only clip–arm directory is sample 449 FIFO 784. It has all six expected artifacts and passes the existing Gate 0 validator. The bundle contains no HERMES 784 directory. Absence from this archive leaves the remote arm status unknown. [Validator](../../scripts/profile_streaming_gate0.py)

[VERIFIED] Combining the original and supplemental bundles gives 22 passing clip–arm validations, one HERMES 4K archive-parity failure, and one missing HERMES 784 artifact. The 12 FIFO runs have matching recorded GPU, PyTorch/CUDA versions, dtype, model path and config hash, inference-source hashes, archive hash, measurement mode, and RoPE threshold. Media hashes match within every clip pair. The supplemental profile was collected later.

## Six matched FIFO clips

| FIFO budget | Correct | Median allocated peak | Median reserved peak | Median TTFT | Median answer latency |
|---|---:|---:|---:|---:|---:|
| 4,000 visual slots | 19/30 | 4,794.77 MiB | 4,992 MiB | 3,399.19 ms | 3,574.96 ms |
| 784 visual slots | 20/30 | 4,718.80 MiB | 4,808 MiB | 3,255.41 ms | 3,408.65 ms |

[VERIFIED] Median paired changes (784 minus 4K) were −75.96 MiB allocated, −184 MiB reserved, −76.52 ms question-arrival TTFT, and −76.91 ms answer latency. FIFO 784 was faster to the first token on 22/30 questions. Correctness outcomes were 18 both right, 9 both wrong, 2 FIFO 784 only and 1 FIFO 4K only. Chunk prefill contained the allocated peak in all 12 FIFO runs. Absolute medians above and median paired differences use different aggregations. [Original five-clip audit](<2026-11-30 gate0 4080 evidence bundle audit.md>)

[HYPOTHESIS] The six-clip FIFO profile is descriptive. The six-clip HERMES comparison awaits the missing artifact. The original archive-parity failure stands, and Gate 1 remains on hold.
