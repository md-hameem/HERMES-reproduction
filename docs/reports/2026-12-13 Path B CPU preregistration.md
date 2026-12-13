# Path B • CPU preregistration, 13 December 2026

The approved scope on `exp/path-b-v2` is B1, B2a and B2b only. The [matrix](../../scripts/path_b_matrix.json) is prospective. No GPU evidence is claimed. The two v1 tags are immutable. The archived [parent](../../evidence/archives/streaming-memory-32g-2026-12-11/run.zip) supplies `run/calibration.json` with SHA-256 `3cd9b030e47adc735e05ee0dbb6ac81d3c276c09f9d3cb13da0bd43b42807952`. Recompute forecasts from the archived schedules and check all fields against this matrix before launching. Never refit.

## B1 and B2b

The original F8 candidate 3,500 left only 1.99 MiB on 227. Moving to 3,000 raises that margin to 23.50 MiB. All selected B1 leads exceed 10 MiB. The B1 brackets contain each schedule's predicted sustained onset. The two same-configuration controls differ only by schedule and content. The sweep clips previously supplied parity records, so these are held out from calibration, not unseen media. The endpoints test the predicted handoffs, not exact single-slot transition locations. Report every signed error, absolute error relative to measured lean allocation and winning-stage match, including small-margin misses. Preserve the 300 MiB and 5% limits separately from attribution accuracy.

| Cell | Forecast MiB | Stage | Lead MiB |
|---|---:|---|---:|
| 227-0.5b-f8-kv3000-all | 1,940.84 | vision_tower | 23.50 |
| 227-0.5b-f8-kv6000-all | 2,022.13 | qa_decode | 24.96 |
| 16-0.5b-f8-kv3000-all | 1,940.84 | vision_tower | 23.50 |
| 16-0.5b-f8-kv6000-all | 2,031.23 | qa_decode | 34.06 |
| 193-7b-f16-kv7500-all | 16,853.74 | chunk_prefill | 99.52 |
| 193-7b-f16-kv10500-all | 17,288.06 | qa_decode | 87.61 |
| 408-7b-f16-kv7500-all | 16,853.45 | chunk_prefill | 62.23 |
| 408-7b-f16-kv10500-all | 17,325.06 | qa_decode | 124.90 |
| 228-0.5b-f16-kv13000-all | 2,321.93 | chunk_prefill | 21.22 |
| 228-0.5b-f16-kv20000-all | 2,572.02 | qa_decode | 10.75 |
| 111-0.5b-f16-kv13000-all | 2,322.22 | chunk_prefill | 14.62 |
| 111-0.5b-f16-kv20000-all | 2,579.07 | qa_decode | 17.76 |
| 408-0.5b-f16-kv16000-all | 2,442.13 | qa_decode | 20.35 |
| 227-0.5b-f16-kv16000-all | 2,422.02 | chunk_prefill | 12.32 |
| 245-7b-f16-kv16000-all | 18,278.83 | qa_decode | 437.41 |
| 245-7b-f16-kv50000-all | 24,322.69 | qa_decode | 2032.64 |
| 245-7b-f16-kv50000-native | 25,023.38 | qa_decode | 518.95 |

B1 groups by clip for staging. B2b uses a physical RTX 4090 in the final three rows' order. An OOM is an outcome, not a completed peak measurement. Log partial counters and the exception, skip attribution after a lean OOM and preserve the lean outcome if attribution alone fails. Only the specific cos_cached guard rejection permits a second attempt. No tolerance or table replacement is permitted.

## B2a

Use sample 453 at FIFO 4K, cap 16. Per backbone alternate native-first and all-first for 12 pairs in isolated warmed processes. Start streaming TTFT immediately before scheduled ingestion. Start QA-only TTFT after synchronizing ingestion. Stop both at first greedy selection with a CUDA fence. Answer latency ends after the synchronized QA return. Decode throughput counts selected tokens after the first through last selection, including the stop token if selected. Single-token replies have no decode rate. Replay rates count staged frames and completed questions per elapsed replay second excluding staging, model load, warm-up and initialization. No raw-video throughput claim.

For each model and order report native and all medians, and median paired all-minus-native differences with percentile 95% intervals from 10,000 resamples of six repeat pairs (seed 20261213). Reduce question-wise paired differences within each replay by median before resampling. Separate pending-visual and cached-visual queries. All five archived cutoffs advance the cursor, so the cached group is empty. Require exact tokens and parsed choices for all 120 pairs. A nonzero effect needs consistent direction and intervals excluding zero in both orders. Otherwise report no detectable effect at this noise level. No equivalence inference.

## Operator sequence

Use the existing Linux Python 3.12 gate0_venv and HERMES checkout. In a fresh No-GPU terminal run

~~~bash
set -e
cd /root/autodl-tmp/HERMES
git fetch origin refs/heads/exp/path-b-v2:refs/remotes/origin/exp/path-b-v2
git switch exp/path-b-v2 || git switch --track origin/exp/path-b-v2
git pull --ff-only origin exp/path-b-v2
df -h /root/autodl-tmp
CUDA_VISIBLE_DEVICES="" HF_ENDPOINT=https://hf-mirror.com /root/autodl-tmp/gate0_venv/bin/python -u -B scripts/fetch_path_b_assets.py
~~~

Wait for READY. Only missing assets are downloaded. Existing mismatches require inspection. Keep 15 GiB free after downloads. Switch GPU, open [the notebook](../../notebooks/autodl/hermes-path-b-v2.ipynb) and run all cells. Use `32g_b1_b2a` on a GPU with at least 30,000 MiB visible and `24g_b2b` on the RTX 4090 with 22,000–25,500 MiB visible. The quick identity gate has a 4.9-second timeout. Full SHA-256 and runtime verification are separate checks and take disk-dependent time. No automatic shutdown. Rerun all cells in the same environment to resume. Different hardware identities cannot silently reuse the same mode directory. A replacement workspace needs preparation again.

Archive and JSON receipt paths are `/root/autodl-tmp/path-b-out/path_b_32g_run.*` and `/root/autodl-tmp/path-b-out/path_b_24g_run.*`. Download both before releasing the instance. Dry runs are confined to separate mock outputs. CPU tests use `python -B scripts/test_path_b_study.py` and `python -B scripts/test_path_b_study.py --notebook` with a local python3 Jupyter kernel, nbclient and nbformat.
