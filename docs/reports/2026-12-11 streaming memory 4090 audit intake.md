# RTX 4090 audit intake

11 December 2026. The user reported that the session completed and the archive was downloaded. The audit is blocked pending access to the archive.

## 1. Session and hardware integrity

[VERIFIED] The repository, chat attachments, and local searches for `run.zip` and common renamed variants yielded no study archive. The repository commit `bbc63b26215ee98872cb2a5e8031a65c2523ad2c` contains the registered runner. The run commit, GPU identity, VRAM, runtime versions, block durations and deadline compliance remain unverified. [Registered runbook](<2026-12-11 streaming memory 4090 runbook.md>)

## 2. Preflight and historical 50K gap

[VERIFIED] No session probe records were accessible. The short and 50K stage peaks, CUDA dispatch and the scorer's contribution to the historical gap remain unverified. [Registered preflight](<2026-12-11 streaming memory 4090 runbook.md#session-clock>)

## 3. Five-arm anchor and frozen offsets

[VERIFIED] The five arm records and `calibration.json` were unavailable. Allocated and reserved peaks, winning stages, RoPE row counts, deltas and the seven frozen offset values remain unverified. [Registered anchor](<2026-12-11 streaming memory 4090 runbook.md#session-clock>)

## 4. Blind held-out sweep

[VERIFIED] The registered 16-cell matrix is available. The session's measured peaks, frozen forecasts, naive errors, stage hits, 7B/784 footprint and 7B/50K outcomes require `sweep.json` and the per-cell records. [Registered matrix](<2026-12-11 streaming memory 4090 runbook.md#held-out-sweep-matrix>)

## 5. Held-out parity

[VERIFIED] No paired worker records or parity summary were accessible. The exact greedy-token and answer-choice counts and any mismatches remain unverified. [Registered parity](<2026-12-11 streaming memory 4090 runbook.md#session-clock>)

## 6. Kill criteria

[VERIFIED] All three gates are unevaluated pending the archive. A binary scientific verdict requires the saved evidence. Inference and calibration were untouched.
