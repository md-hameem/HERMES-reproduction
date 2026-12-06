# Gate 0 archived-runner parity control

30 November 2026

[VERIFIED] Sample 449, StreamingBench video 132, produced the same five HERMES 4K choices with the Gate 0 profiler and the exact archived runner on the current RTX 4080 SUPER container.

| Run | Choices, in question order | Correct |
|---|---|---:|
| Original archive | B, B, C, C, B | 5/5 |
| Gate 0, current container | B, B, A, C, B | 4/5 |
| Exact archived runner, current container | B, B, A, C, B | 4/5 |

[VERIFIED] The supplied recheck output shows question index 2 returns A, “Leaves them on the floor.” The archived choice and gold answer were C, “Puts them back in the shelf.” The recheck finished in 240.879 seconds. The archived runner file matched the SHA-256 stored in the original shard config. This reproduces the mismatch without Gate 0 instrumentation. [Initial incident](<2026-11-30 gate0 archive parity failure.md>) · [Canonical archive](../../evidence/archives/HERMES_AutoDL_five_stage_evidence.zip)

[HYPOTHESIS] Hardware and other environment differences remain possible explanations. The result does not isolate GPU model as the cause.

The first Gate 0 run did not meet exact parity. Preserve the run outputs and repeat only sample 449 with the archived runner on an RTX 4090 using the archived environment before considering a full rerun. Gate 1 remains on hold.
