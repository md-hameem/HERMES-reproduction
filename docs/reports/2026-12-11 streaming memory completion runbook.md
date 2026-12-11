# AutoDL completion of the partial streaming memory study

This continuation uses the verified parent archive SHA-256 `b456f90e26e19d0424e2df67b1bb9d5dd6f28301c208dd9034f2bb6791bc9f16`. The existing GPU, checkpoint directories, media, virtual environment and parent preparation manifest must remain available. No asset download or preparation refresh is required. The driver checks the ten parent source hashes, local asset identities and exact archived GPU/runtime record before continuing. A changed driver, different total memory or different GPU model stops execution and preserves a linked failure archive.

## Check out and verify on CPU

```bash
(
  set -euo pipefail
  cd /root/autodl-tmp/HERMES
  git diff --quiet HEAD --
  GIT_TERMINAL_PROMPT=0 timeout 120s git fetch origin main
  git checkout --detach FETCH_HEAD
  git rev-parse HEAD
  CUDA_VISIBLE_DEVICES="" /root/autodl-tmp/gate0_venv/bin/python -u -B scripts/run_streaming_memory_completion.py --check
)
```

The success line is `CPU CHECK OK: original parent, runtime hashes, frozen calibration and local assets`. Place the original `run.zip` and its untouched `prepared.json` at `/root/autodl-tmp/memory-study/`. The earlier `run/` and both files stay read-only. In the event of an asset identity mismatch, preserve the original manifest and stop for investigation.

## Launch once

**Notebook.** Upload [the completion notebook](../../notebooks/autodl/hermes-streaming-memory-completion.ipynb) to `/root/autodl-tmp/hermes-streaming-memory-completion.ipynb`. Run cell 1 for CPU checks, cell 2 for explicit GPU launch, and cell 3 for status and download links. The notebook launches a detached subprocess.

**Terminal alternative.**

```bash
(
  set -euo pipefail
  WORK=/root/autodl-tmp
  STUDY="$WORK/memory-study"
  cd "$WORK/HERMES"
  test ! -e "$STUDY/completion-32g"
  test ! -e "$STUDY/completion_session.log"
  tmux new-session -d -s hermes-completion +    "cd '$WORK/HERMES' && CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_HOME='$WORK/cache/hf' XDG_CACHE_HOME='$WORK/cache/xdg' TMPDIR='$WORK/tmp' '$WORK/gate0_venv/bin/python' -u -B scripts/run_streaming_memory_completion.py >>'$STUDY/completion_session.log' 2>&1"
  tail -n 40 -F "$STUDY/completion_session.log"
)
```

The driver uses one monotonic **60-minute hard stop** from its launch and reserves the last two minutes for archiving. It stages each required clip once at a time and uses a separate scratch folder. The operator controls AutoDL billing.

The first worker is one fresh 7B/50K/All attribution attempt. If the same guard rejects the tables, the worker captures the exact failing initialization before exiting. A separate CPU diagnostic reports the failing layer, device, dtype, shape, maximum float difference and maximum ULP difference when comparable. The driver saves both failure logs and stops. The guard follows the original pinned implementation. The diagnostic does not attempt any additional GPU load.

On success the driver verifies attribution against the archived lean output, runs 7B/50K/Native under the original capacity rule and writes the combined sweep verdict before parity. It reuses four sample-245 lean records and runs 36 new parity workers. A successful result contains 100 exact model-question pairs for each parity metric.

## Download

Download `/root/autodl-tmp/memory-study/completion-32g/completion_run.zip` and `/root/autodl-tmp/memory-study/completion-32g/completion_archive.json`. A stopped result can have a valid archive. The receipt gives its SHA-256, status and verified parent ZIP hash. The original session and any partial completion remain separate.
