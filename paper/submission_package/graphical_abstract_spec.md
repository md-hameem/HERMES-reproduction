# Optional graphical abstract

One wide, horizontal panel with three groups. Use the manuscript's sans-serif type and the existing figure palette.

1. **Inputs** — a video stream and timed questions feeding a fixed FIFO replay. Label the checkpoint dimensions, chunk and KV budgets, and frozen offsets.
2. **Predict peak and stage** — show competing allocated-memory peaks for vision, chunk prefill, and QA decode, with the largest stage visibly selected. Put the allocated/reserved distinction in a small capacity inset.
3. **Check against replay** — show stage agreement and exact greedy-token/answer parity using values read from `paper/numbers_lock.json`. Label the memory sweep as one held-out clip and the parity cohort separately.

Use the existing stage markers or add redundant shape labels so color is not the only encoding. Do not depict device-fit certification or use benchmark frames. If produced, export as a separate vector PDF.
