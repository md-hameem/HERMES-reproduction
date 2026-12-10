# OneVision streaming memory study on RTX 4090

11 December 2026. GPU authorization is pending. This schedule supersedes the matrix and capacity stop in the earlier CPU gate.

[VERIFIED] The runner uses isolated, warmed workers, stages one clip at a time, fingerprints inputs and code, and checks native/full-stack pre-norm, projector and pooling outputs against the common reference before replay. The study backend is fused Flash or efficient SDPA. The runner aligns causal-mask backing strides to eight elements while keeping the logical tensor unchanged. A CPU test checks this equality. The backend and actual dispatch still need GPU preflight. [Runner](../../scripts/run_streaming_memory_study.py) · [Worker](../../scripts/streaming_memory_worker.py) · [CPU tests](../../scripts/test_streaming_memory_study.py)

## Session clock

| Billing time | Block | Planned work | Estimated wall time [HYPOTHESIS] |
|---|---|---|---|
| 00:00–00:15 | Preflight | Check RTX 4090, pinned runtime/source hashes and prepared asset identities. Give the isolated 0.5B short/50K probe at most 120 seconds. Record live allocation, dispatched CUDA kernels, and separate visual prefill, HERMES scoring and pruning for 4,013 and 50,013 slots. | 3–8 min |
| 00:15–00:45 | 1 · Anchor | Sample 453, 0.5B, F=16, KV=784. Native, logits16, logits16+capture, logits16+sharing, all three. Log peak allocated/reserved, stage peaks, answer/token and cache traces, and RoPE rows at or bracketing the peak. Fit six per-stage median residuals and one naive median residual on these five arms and freeze them in calibration.json. | 12–25 min |
| 00:45–02:30 | 2 · Sweep | Run the table below in order. Write the frozen peak, winning stage and naive peak before launching each cell. Score the 14 in-bounds cells and the full-stack 7B/50K cell if its lean replay completes. Report stage accuracy and both allocated/reserved comparisons to 16,384 MiB for 7B/all/784. | 65–95 min |
| 02:30–03:45 | 3 · Parity | Native vs. full stack at 4K, F=16, 10 held-out clips and all 50 questions on both models. Require exact generated token IDs, answer choices and cache/RoPE traces. Reuse the four matching sample 245 cells from Block 2. | 55–72 min |
| 03:45–04:00 | Archive | Zip the manifest, logs, calibration, predictions, completed cells and any failed attempt. Record the archive SHA-256 and shut down the rental by 04:00. | 3–10 min |

[VERIFIED] Deadline enforcement uses one persisted billing timestamp across resumes. A phase may start early when the previous phase completes. Subprocesses use the remaining deadline. The operator shuts down the AutoDL container. A forecast fails when absolute error exceeds 300 MiB **or** relative error exceeds 5%. Both 7B/50K arms run last in isolated processes, full stack first and native last. A genuine CUDA OOM in either lean replay is recorded as a capacity limit and permits parity if the remaining scored cells pass. A successful full-stack lean replay enters the normal numeric gate even if its separate attribution pass OOMs. In that case its winning stage remains unmeasured. Native 7B/50K serves as a capacity control outside the numeric gate. Other failures, including an OOM in an in-bounds cell, stop the sweep. [Coordinator and scoring](../../scripts/run_streaming_memory_study.py)

## Held-out sweep matrix

[HYPOTHESIS] All rows use sample 245 with the pinned-tokenizer question schedule and the provisional **zero-offset** forecast in MiB. The eight 0.5B cells cover every winner predicted anywhere in its full grid. Stage profiling still measures all six candidate stages. `all` enables all three flags.

| Model | F | KV | Arm | Allocated peak | Winning stage | Naive |
|---|---:|---:|---|---:|---|---:|
| 0.5B | 8 | 784 | native | 3,307.97 | chunk_prefill | 1,713.89 |
| 0.5B | 8 | 784 | all | 1,850.22 | vision_tower | 1,713.89 |
| 0.5B | 16 | 784 | native | 4,708.73 | chunk_prefill | 1,713.89 |
| 0.5B | 16 | 784 | all | 1,978.73 | vision_tower | 1,713.89 |
| 0.5B | 16 | 4,000 | native | 4,784.70 | chunk_prefill | 1,751.58 |
| 0.5B | 16 | 4,000 | all | 2,017.01 | vision_tower | 1,751.58 |
| 0.5B | 8 | 16,000 | all | 2,383.61 | qa_decode | 1,892.20 |
| 0.5B | 16 | 50,000 | all | 3,692.94 | qa_decode | 2,290.64 |
| 7B | 16 | 784 | native | 18,812.98 | chunk_prefill | 15,361.14 |
| 7B | 16 | 784 | all | 16,034.55 | chunk_prefill | 15,361.14 |
| 7B | 16 | 4,000 | native | 19,165.42 | chunk_prefill | 15,537.01 |
| 7B | 16 | 4,000 | all | 16,406.22 | chunk_prefill | 15,537.01 |
| 7B | 16 | 16,000 | native | 20,480.48 | chunk_prefill | 16,193.26 |
| 7B | 16 | 16,000 | all | 18,242.38 | qa_decode | 16,193.26 |
| 7B | 16 | 50,000 | all · capacity boundary | 24,286.23 | qa_decode | 18,052.64 |
| 7B | 16 | 50,000 | native · capacity boundary | 24,986.93 | qa_decode | 18,052.64 |

[HYPOTHESIS] The earlier 23.89 GiB native and 21.60 GiB full-stack forecasts cover visual prefill. On this clip the pre-calibration QA-decode forecast is 23.72 GiB for full stack, about 278 MiB below the archived 24,564 MiB device total before allocator and context costs. Full-stack 7B/16K remains the in-bounds QA-decode handoff. The registered matrix omits 32K because the unmeasured runtime does not establish spare time before 02:30. Reserved and usable capacity remain open. [Frozen model](../../scripts/streaming_memory_model.py)

[VERIFIED] Sample 245 has final `end_time=556.0` s, 278 frames at 0.5 FPS and 54,488 ingested visual tokens. The stage forecast cumulatively counts actual input and caps retained visual KV at the budget. Its 50K QA-decode forecast is 1,402.30 MiB above naive for 0.5B and 6,233.60 MiB above naive for 7B. HERMES retains the stream KV during QA, while the input QA KV and the newly appended output KV coexist. Qwen2 allocates updated KV with concatenation and expands K/V to query heads for SDPA. Those are distinct allocations. Their peak overlap remains a prediction. [Stage equations](../../scripts/streaming_memory_model.py#L151) · [QA loop](../../inference/llavaov_hermes.py#L924) · [Qwen2 SDPA](https://github.com/huggingface/transformers/blob/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/src/transformers/models/qwen2/modeling_qwen2.py#L554)

## Local Git commands after approval

```powershell
git add -- scripts/run_streaming_memory_study.py scripts/streaming_memory_model.py scripts/streaming_memory_worker.py scripts/test_streaming_memory_study.py docs/research_log.md docs/PROJECT_STATUS.md 'docs/reports/2026-12-11 streaming memory 4090 runbook.md' 'docs/reports/2026-12-11 streaming memory CPU gate.md' 'docs/reports/2026-12-11 streaming memory paper assessment.md' docs/reports/7b_memory_predictions.md docs/reports/claims_ledger.md
git diff --cached --check
git commit -m "Prepare bounded OneVision memory study runner"
git push origin HEAD:refs/heads/main
```

## AutoDL preparation before the GPU billing clock

[VERIFIED] Use the pinned Python 3.12.3 and Gate 0 environment at `/root/autodl-tmp/gate0_venv`. For a fresh container, follow the existing pinned installer through dependency installation and `uv pip check`. The new preflight does the CUDA hardware check. [Pinned dependency commands](<2026-11-28 gate0 autodl terminal runbook.md>)

```bash
WORK=/root/autodl-tmp
if [ ! -d "$WORK/HERMES/.git" ]; then
  git clone -b main https://github.com/md-hameem/HERMES-reproduction.git "$WORK/HERMES"
fi
cd "$WORK/HERMES" || exit 1
git pull --ff-only origin main || exit 1
mkdir -p "$WORK"/{cache/pip,cache/hf,cache/xdg,tmp,memory-study/run}
export PIP_CACHE_DIR="$WORK/cache/pip" HF_HOME="$WORK/cache/hf"
export XDG_CACHE_HOME="$WORK/cache/xdg" TMPDIR="$WORK/tmp"
export HF_ENDPOINT=https://hf-mirror.com
PY="$WORK/gate0_venv/bin/python"
"$PY" -u -B scripts/run_streaming_memory_study.py --block fetch &&
"$PY" -u -B scripts/run_streaming_memory_study.py --block prepare &&
"$PY" -u -B scripts/run_streaming_memory_study.py --block plan
```

[VERIFIED] Fetch targets `/root/autodl-tmp/memory-study/models/0.5b` (revision `74dd0bf867a4cda7950c17663794267c60cf4b40`) and `/root/autodl-tmp/memory-study/models/7b` (revision `0d50680527681998e456c7b78950205bedd8a068`). It range-fetches these 11 media files, totaling 3,206.80 MiB by the archive manifest, into `/root/autodl-tmp/memory-study/media/`. Preparation verifies the registered SHA-256 hashes. Scratch uses `/root/autodl-tmp/memory-study/scratch/`. [Asset registry](../../scripts/run_streaming_memory_study.py)

[VERIFIED] The pinned Hub client uses direct `local_dir` downloads on a fresh cache, with download metadata under the model directory. If the pinned 7B shards already exist in the Hub blob cache, the client copies them into the local model directory and keeps the original blobs. The two checkpoint payloads and the 11 selected videos total about 21.2 GB before environment, caches and scratch. An existing 7B Hub copy can add about 16.1 GB to that total. Check actual free space with `df -h /root/autodl-tmp` before fetching. [Hub 0.34.4 download path](https://github.com/huggingface/huggingface_hub/blob/v0.34.4/src/huggingface_hub/file_download.py#L1180-L1211)

```text
sample_453_real.mp4
sample_245_real.mp4
sample_255_real.mp4
sample_228_real.mp4
sample_111_real.mp4
sample_227_real.mp4
sample_127_real.mp4
sample_193_real.mp4
sample_408_real.mp4
sample_16_real.mp4
sample_415_real.mp4
```

## Start only after approval

[VERIFIED] Set `START` to the actual billing-start Unix timestamp if the GPU has already been switched on. For a session starting now, take the timestamp as billing begins.

```bash
WORK=/root/autodl-tmp
START=$(date +%s)
cd "$WORK/HERMES" || exit 1
export HF_HOME="$WORK/cache/hf" XDG_CACHE_HOME="$WORK/cache/xdg" TMPDIR="$WORK/tmp"
# Use one launcher. The fallback is for containers without tmux.
if command -v tmux >/dev/null; then
  tmux new-session -d -s hermes-memory "cd '$WORK/HERMES' && CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 '$WORK/gate0_venv/bin/python' -u -B scripts/run_streaming_memory_study.py --block all --session-start '$START' >>'$WORK/memory-study/run/session.log' 2>&1"
else
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 nohup "$WORK/gate0_venv/bin/python" -u -B scripts/run_streaming_memory_study.py --block all --session-start "$START" >>"$WORK/memory-study/run/session.log" 2>&1 </dev/null &
fi
tail -F "$WORK/memory-study/run/session.log"
```

[VERIFIED] To resume an interrupted job after the original coordinator has exited, use the same launcher and omit the `--session-start` option and its value. To run a single pending phase instead, use `--block preflight`, `anchor`, `sweep`, `parity`, or `archive`. Keep the original billing clock and prepared assets. On exit, inspect `memory-study/run/archive.json` and copy `memory-study/run.zip` before shutting down.
