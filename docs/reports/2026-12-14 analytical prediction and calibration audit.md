# Analytical prediction and calibration audit

14 December 2026 · CPU only · Local advisor proof

[VERIFIED] The [lock generator](../../scripts/lock_paper_numbers.py) replays each stored schedule with zero offsets and separately checks the complete frozen stage vector against the archived forecast. The [numbers lock](../../paper/numbers_lock.json) adds `diagnostics` and replaces the abstract. Every other top-level value equals its counterpart at `86d15a2`. No changes to inference, weights, measurements, calibration or evidence.

[VERIFIED] Table B summarizes retrospective comparisons separately. The first set includes the native capacity control in descriptive statistics. Only the original 15 cells enter the numeric gate. Errors are median / maximum absolute differences from lean allocated peaks in MiB. Stage labels and runner-up gaps use attribution peaks.

| Method | Clip 245 | Additional schedules |
|---|---:|---:|
| Weights, cache and anchor offset | 959.11 / 6,031.02 | 476.69 / 770.91 |
| Weights, cache and visual logits | 789.64 / 6,299.78 | 545.60 / 1,464.27 |
| Same with its own anchor residual | 314.52 / 5,751.70 | 287.12 / 916.20 |
| Rule, winners only | 15/16 | 7/14 |
| Raw lifetimes | 16/16, 66.86 / 106.98 | 13/14, 49.47 / 104.27 |
| Frozen lifetimes | 16/16, 26.56 / 63.88 | 14/14, 8.27 / 61.17 |

[VERIFIED] The logits comparator alone uses a new median anchor residual of 548.07 MiB. The rule uses the fixed contrast budget as its threshold. Neither comparison changes the frozen predictor. The raw model chose QA decode over vision by 1.96 MiB for clip 16 at 0.5B, eight frames and 3,000 slots. Measured vision led chunk prefill by 13.49 MiB. No other raw stage flipped.

[VERIFIED] The QA-prefill values in Proposition 1 are ceilings over operator branches at the largest measured prompt length. They are not universal slopes. Timing is the previously recorded CPU check in research log entry 157, excluding input loading. The pinned runtime uses per-layer rotary buffers. The [4.45.2](https://github.com/huggingface/transformers/blob/v4.45.2/src/transformers/models/qwen2/modeling_qwen2.py#L201-L207) and [4.57.1](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2/modeling_qwen2.py#L275-L278) Qwen2 sources instead compute trigonometric values during forward. No performance transfer is assumed.

[VERIFIED] Tables A and B preserve numbered references. All 23 pages and the two updated figures were visually inspected. Minimum placed figure lettering was 7.2848 pt. The proof retains 35 citations in order and 324 used study macros. The archived rejection cause and driver-specific visibility difference remain unresolved. See [local proof](../../paper/submission_package/manuscript_preview.pdf).

---

## Resolution Status (2026-12-18 — Path C Completed on `exp/path-c-v3`)

- **[VERIFIED] Path C (`exp/path-c-v3`, `238/238` workers on 32 GiB RTX 4080 SUPER) expands and resolves key open questions:**
  - *Cross-clip & causal schedule transfer (`C2`):* `65/72` (`90.3%`, `7.27 MiB` MedAE) frozen transfer across 24 unseen clips (`42/42` when predicted margin `>= 10 MiB`), `64/72` (`3.72 MiB`) LOCO, and `4/4` controlled schedule-only flips.
  - *Why the guard tripped (`C2` forensics):* `2/152` workers tripped the fail-closed `cos_cached` guard on `attempt1` and passed on `attempt2`; byte-diff inspection proved exact 1-ULP FP16 drift ($2^{-11}$) between layer 0 and deeper layers (`24,858 B` and `28,070 B`).
  - *Cross-runtime (`C1`) & cross-architecture (`C4`):* Naive `4.45 -> 4.57.1` transfer yields `7/10` (`C1`) and `14/16` (`C4`, `InternVL3-1B/8B-hf`), isolating exact `-4qV` and `-2\kappa B` lifecycle removals.
  - *Venue pivot:* Frozen `paper/` baseline preserved intact on `main`; new **IEEE TCSVT** manuscript assets live under `paper/paper_tcsvt/`.

