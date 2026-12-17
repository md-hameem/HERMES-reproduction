# Predicting Peak GPU Memory and Bottleneck Stages in Streaming LLaVA-OneVision Inference

![Target](https://img.shields.io/badge/Target-IEEE_TCSVT-23476b)
![Branch](https://img.shields.io/badge/Branch-exp%2Fpath--c--v3-1d4ed8)
![Python](https://img.shields.io/badge/Python-3.13_CPU_and_3.12_replay-306998)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-ee4c2c)
![CUDA](https://img.shields.io/badge/CUDA-12.8-547e1b)
[![License](https://img.shields.io/badge/Code-MIT-23785c)](LICENSE)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25161133-blue)](https://doi.org/10.5281/zenodo.25161133)

[Mohammad Hamim](https://orcid.org/0009-0000-9034-9027)<sup>a</sup>, [Diwei Su](https://orcid.org/0000-0002-2503-4202)<sup>b</sup>, and [Xiuxing Li](https://orcid.org/0000-0002-1178-7422)<sup>a,*</sup>

<sup>a</sup> School of Computer Science and Technology, Beijing Institute of Technology, No. 5 South Zhongguancun Street, Haidian District, Beijing, 100081, China
<sup>b</sup> Beijing Normal University, Beijing, China

Corresponding author: Xiuxing Li (xxl@bit.edu.cn)

**Research artifact (`exp/path-c-v3`) — Path C completed (`238/238` workers, `966/966` archive SHA-256s verified); IEEE TCSVT reconstruction in `paper/paper_tcsvt/`** | [Frozen Baseline Preview](paper/submission_package/manuscript_preview.pdf) - [Model specification](paper/MATH_SPEC.md) - [Path C Evidence](evidence/archives/path-c-v3-2026-12-18/ARCHIVE_SHA256SUMS.txt) - [Deposit inventory](paper/submission_package/zenodo_upload_manifest.md)

A streaming model can exceed device capacity even when its retained key-value (KV) cache is small.
We estimate the peak allocated memory and the stage responsible before replay by tracking which tensors coexist.
A single calibration clip at 0.5B supplies the offsets for a held-out comparison across two LLaVA-OneVision scales.
The intervention stack limits visual logits, captures the pre-normalization vision state and shares identical rotary tables.

![Streaming pipeline and tensor lifetimes, reproduced from Figure 1](assets/overview.png)

## What the evidence supports

| Measure | Observed result | Scope |
|---|---:|---|
| StreamingBench accuracy, HERMES vs FIFO | 62.32% vs 61.96% | 2,495 paired questions across 498 videos, paired 95% interval -0.48 to +1.16 pp |
| Winning stage | 16/16 | One held-out clip, including the native 7B/50K capacity control |
| Absolute allocated-peak error, median / maximum | 26.56 / 63.88 MiB | All 16 configurations, maximum relative error 1.16% |
| Weights + KV + fixed offset, median / maximum | 959.11 / 6,031.02 MiB | Same configurations |
| Registered numeric gate | 15/15 | Maximum 63.88 MiB and 1.16%, excluding the native capacity control |
| Anchor allocated peak, native -> full stack | 4,750.68 -> 2,067.30 MiB | Clip 453, 0.5B, 16 frames, 784 visual slots |
| Exact greedy tokens and choices | 100/100 for each | 10 clips, 50 questions answered by both models at 4K |

The 16 cells share clip 245. They measure configuration coverage, not independent video replication. Allocation alone cannot certify fit. Reserved peaks crossed the 16 and 24 GiB reference lines in configurations whose allocated peaks stayed below them. The separate capture timing controls found no detectable latency effect at this noise level. Equivalence remains unestablished.

**Prospective schedule test.** Across 14 transition-targeted configurations on 6 additional schedules, raw zero-offset equations matched 13/14 stages (49.47 MiB median error), and the original 0.5B frozen offsets resolved one 1.96 MiB near-tie to reach 14/14 (median absolute error 8.27 MiB). At fixed settings the winner changed from QA decode to chunk prefill across schedules. This tests endpoints, not the exact crossing slot, and three small-gap 0.5B cells had measured leads smaller than worst-case residuals (no deployment separation threshold is claimed). In a separate single-pass dry-run check (`scripts/eval_faketensor_baseline.py`), an isolated CPU `FakeTensorMode` trace yielded 1,911.14 / 8,610.66 MiB median/max error on clip 245 and 440.09 / 1,441.33 MiB on the 6 additional schedules.

**Full-stack timing.** On clip 453, the 7B stack lowered streaming TTFT by about 200 ms and increased frame throughput by about 3% in both orders (pooled exact Wilcoxon $p = 0.0010$ and $0.0005$). No smaller-scale metric cleared both orders. The 120 comparisons repeat 10 distinct deterministic comparisons (5 questions × 2 scales) 12 times. Session A used driver 620.73.04 and 32,280.31 MiB visible memory on the same GPU tier. The 24 GiB lines are reference values only.

**Path C generalization, controlled OOM & cross-architecture study (`exp/path-c-v3`, `238/238` workers, `dry=false`, `966/966` archive SHA-256s `bad=0`).** Executed on a non-retail cloud-SKU 32 GiB RTX 4080 SUPER (`fb_memory_total = 32,760 MiB`, PyTorch `32,230.81 MiB`, driver `595.71.05`, CUDA `13.2` driver / `12.8` runtime, VBIOS `95.03.44.00.02`, PCI `0x270210DE / 0x898610DE`):
- **Stage C2 (`152` workers, `gate0_venv`, [`path_c2_untargeted.zip`](evidence/archives/path-c-v3-2026-12-18/path_c2_untargeted.zip)):** Across `72` strictly unseen cells (`24` stratified clips), frozen calibrated achieved **`65/72` (`90.3%`, Wilson 95% CI `[81.26%, 95.21%]`)** and `7.27 MiB` MedAE (`42/42 = 100%` for margin `>= 10 MiB`; raw `53/72`, `46.40 MiB`; LOCO `64/72`, `3.72 MiB`, `7b/all` = `16/16` `1.60 MiB`; clip-clustered cal `86.67%` `[77.50%, 95.00%]`), outperforming all 5 baselines (`30/72`, `39/72`, `38/72`, `455.27 MiB`, `431.63 MiB`). Controlled same-clip schedule-only flips achieved **`4/4` (`100%`)** both raw and cal (`2,431–2,433` `chunk_prefill` -> `2,471–2,473 MiB` `qa_decode`). Live `cos_cached` guard forensics localized `2/152` attempt-1 retries (`c2-113`, `c2-132`) to exact 1-ULP FP16 drift ($2^{-11}$); both passed on attempt 2.
- **Stage C3 (`34` workers, `gate0_venv`, [`path_c3_oom.zip`](evidence/archives/path-c-v3-2026-12-18/path_c3_oom.zip)):** `10 OK / 24 OOM`, `0.00 MiB` repeat variance. Hard `EXCEEDS` OOMed **`12/12` (`100%`)** under both allocators; the fragmentation-abstain zone split **`4/4` OOM (`default`) vs. `4/4` OK (`expandable_segments:True`)** (`res/alloc` `1.047–1.079×` -> `1.006–1.011×`). *Pool-vs.-context caveat:* `set_per_process_memory_fraction` caps PyTorch's caching allocator pool at `16,384 / 24,576 MiB` while `257.12 MiB` CUDA driver context resides outside that fraction (`effective_usable_cap_mib = 16,126.88 / 24,318.88 MiB`). Under `expandable_segments:True`, `kv2000-all` (`16,308` res) and `kv50000-all` (`24,556` res, fitting only when combining `all` mitigations + `expandable_segments:True`) fit the pool cap, whereas `kv48000-all` (`24,188 <= 24,318.88 MiB`) is strictly context-safe on a standalone 24 GiB GPU.
- **Stages C1 (`20` workers, [`path_c1_modern_rope.zip`](evidence/archives/path-c-v3-2026-12-18/path_c1_modern_rope.zip)) & C4 (`32` workers, [`path_c4_internvl.zip`](evidence/archives/path-c-v3-2026-12-18/path_c4_internvl.zip)) in `venv_modern` (`transformers==4.57.1`):** Naive cross-runtime transfer (`4.45 -> 4.57.1`) scored `7/10` (`603.11 / 642.88 MiB`) on OneVision (`C1`) and **`14/16` (`87.5%`, `[63.98%, 96.50%]`, MedAE `114.99 MiB` raw)** on `InternVL3-1B/8B-hf` (`C4`). Rather than claiming zero-change cross-runtime transfer, the lifecycle model isolates the exact two `4.57.1` runtime removals driving all large residuals (`-4qV` FP32 logit cast removal and `-2κB` mutable `DynamicCache` vs. legacy `3× KV` duplication).

## Offline verification from the Zenodo files

Put all nine payloads and `SHA256SUMS.txt` in a new directory. Use the CPU environment
and complete offline TeX installation described below. The bundle includes the
manuscript inputs and supporting study evidence. No Git checkout, GPU, model
weights or benchmark videos are needed. Check the downloaded hashes against
the deposit before executing code. Run these commands from that directory.

~~~sh
python -B -m zipfile -e hermes-manuscript-repro-bundle.zip .
python -B scripts/prepare_offline.py
python -B scripts/verify_artifact.py
~~~

Preparation verifies the download list, installs copies of the original frozen
Python sources and places the six study files and numbers lock at their
repository paths. It refuses conflicting files. The offline flight check compares
the runtime against the pinned Git archive and checks the evidence digests.
In a checkout, the original Git tag comparison still applies. Original research
notebook tests and GPU replay are outside this offline manuscript check.

## Capacity decisions on CPU

The [frozen experiment](scripts/streaming_memory_model.py) evaluates Eq. (12) with frozen offsets. The [companion screen](scripts/screen_streaming_config.py) implements Algorithm 1 over that forecast for pre-replay stage targeting and conservative capacity-exceedance screening (`peak > capacity_mib`). Call `screen` with a frozen cell, schedule, prefix, offsets and usable capacity in MiB, certifying runtime support and schedule completeness. Because allocator headroom is unmodeled and `7B` forecasts exhibit negative bias, estimates at or below `capacity_mib` return `BOUNDARY ABSTAIN` for target-device allocator verification.

Run `python -B scripts/test_screen_streaming_config.py` after preparation. The artifact verifier includes these tests. The [derivation](paper/MATH_SPEC.md) distinguishes fixed-capacity slopes from the post hoc integer-budget scan in `numbers_lock.json` under `handoffs`. The latter forecasts intermediate budgets without adding measurements or refitting offsets.

## Five-minute CPU verification

Allow additional time for first-time installation. Use a full Git checkout with tags and the tracked evidence archives. Run from the repository root in an activated Python 3.13 environment. The verification scripts need no model weights, video downloads or CUDA runtime.

~~~sh
python -m pip install -r requirements-cpu.txt
python -B scripts/verify_artifact.py
~~~

The verifier computes SHA-256 for every ZIP in the lock, checks the deposit digest and overview, then runs the flight suite including both regeneration checks. Missing evidence fails verification. To inspect the two primary digests and rerun individual stages:

~~~sh
python -c "from pathlib import Path; import hashlib; print(*(str(p)+'  '+hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('evidence/archives').glob('streaming-memory-*32g*/*.zip'))), sep=chr(10))"
python -B scripts/lock_paper_numbers.py --check
python -B paper/scripts/build_assets.py --check
python -B paper/scripts/flight_check.py
~~~

The numbers check uses the standard library. Byte-exact charts require the original Arial family (regular, bold and italic), PyMuPDF and matching rendering libraries. The five plotted figures are generated as PDFs and editable SVGs. Figure 3 reads the frozen predictor, prepared schedules and archived calibration. Its schedule contrast evaluates every integer from 10,000 through 21,000. The two [Draw.io sources](paper/figure_sources/) and their approved PDF exports are SHA-256 pinned. The ordinary build and `--check` use the saved exports offline. Only an intentional diagram revision needs `python -B paper/scripts/build_assets.py --rebuild-drawio` with Draw.io Desktop installed. Review the exports and manifest together before accepting a change. The full flight check needs Git in a checkout only. Both modes require pdfLaTeX, BibTeX, kpsewhich, the Elsevier bibliography style, STIX, Latin Modern, Bera Mono and Poppler utilities (pdfinfo, pdftotext and pdffonts). Use a complete TeX installation. Local validation used MiKTeX on Windows. Different fonts or rendering builds may fail byte comparison.

The standalone flight check exits nonzero on any outstanding item. The reviewer command reports author-only holds separately and fails on technical errors. Use `python -B scripts/verify_artifact.py --strict` for submission clearance.

### Optional research regression tests

The archive audit above is independent of the model test environment. Historical notebook tests compare embedded inference hashes with their original source. A single discovery run on the current source therefore reports ten historical hash failures. Use separate LF exports, with Git history available. The original 16 test files are unchanged across the two revisions.

* At `7b806a7c8219b3364ba9e8d2217d0561c3fc0c00`, run `python -B -m unittest discover -s scripts` for the 107 historical cases.
* At `v1.0-experiments-frozen`, run `python -B -m unittest discover -s scripts -p "test_streaming_memory*.py"` and the same command with `test_vision_capture_pre_norm.py` and `test_shared_rope_tables.py` for the 21 newer cases. Set `HERMES_ROPE_TEST_MODEL` to the local [0.5B checkpoint](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/tree/74dd0bf867a4cda7950c17663794267c60cf4b40) to include the real CPU model-load test. Without it that test skips.

The model tests require a CPU PyTorch environment with the pinned Transformers source and model dependencies. The lightweight reviewer requirements exclude these packages.

## Reproduce the paper

[Lock builder](scripts/lock_paper_numbers.py) reads the raw archives and checks the linked continuation. [Asset builder](paper/scripts/build_assets.py) renders the empirical tables and figures from that lock. [Package builder](paper/scripts/build_submission_package.py) compiles the flat manuscript. Keys below link to exact paths and hashes in the [source index](paper/numbers_lock.json).

| Item | Source or generator | Evidence keys or definitions |
|---|---|---|
| Table 1 - prior work | [Manuscript](paper/main.tex), tab:related-work | [Bibliography](paper/references.bib), qualitative comparison |
| Table 2 - accuracy and budget | streamingbench -> tab1_streamingbench.tex | prediction_csvs, annotations, audited_cluster_interval, gate1 |
| Table 3 - notation | [Manuscript](paper/main.tex), tab:notation | [Replay equations](scripts/streaming_memory_model.py) |
| Table 4 - setup and controls | [Manuscript](paper/main.tex), diag:setup | Checkpoint revisions, runtime flags, arm definitions |
| Table 5 - calibration | calibration -> tab2_calibration.tex | parent, prepared, frozen run/calibration.json |
| Table 6 - sweep | sweep -> tab3_sweep.tex | parent + completion, run/sweep.json |
| Table 7 - retrospective ablations | [Manuscript](paper/main.tex), diag:ablation | `diagnostics`, raw, single global offset, per-stage frozen, and scalar baselines |
| Table 8 - boundaries and parity | capacity -> tab4_capacity_parity.tex | parent + completion, run/parity.json |
| Table 9 - controls | latency -> tab5_capture_latency.tex | gate0_logits, gate0_capture, latency_tower (raw n=3 pairs), latency_host |
| Table 10 - schedules | schedules -> tab6_schedules.tex | session_a.rows (predicted vs. observed stage margins) |
| Table 11 - timing | stack_latency -> tab7_stack.tex | session_a.latency (bootstrap CIs + pooled exact Wilcoxon p) |
| Figure 1 - lifetimes and screening | Figure_1.drawio -> Figure_1.pdf | Worker, model and Algorithm 1 |
| Figure 2 - stage peaks | preflight -> Figure_2.pdf | parent probe and historical KV change |
| Figure 3 - stage envelopes and schedule flip | handoff -> Figure_3.pdf | prepared, parent calibration, handoffs, merged.sweep and session_a.rows |
| Figure 4 - activation-aware stack | Figure_4.drawio -> Figure_4.pdf | Intervention guards and Tables 5 and 9 |
| Figure 5 - anchor | anchor -> Figure_5.pdf | parent, sample 453 results |
| Figure 6 - transfer | validation -> Figure_6.pdf | parent + completion, measured peaks and frozen forecasts |
| Figure 7 - paired contrasts | schedule_figure -> Figure_7.pdf | session_a.rows and latency |

## Hardware and provenance

The primary cloud instance reported NVIDIA GeForce RTX 4080 SUPER, 32,760 MiB total and 32,230.81 MiB visible to PyTorch. The separate capture and latency instance reported the same GPU name. Its 16 GiB capacity is operator-reported. Driver 595.71.05, PyTorch 2.10.0+cu128, CUDA 12.8 and Transformers 4.45.0.dev0 describe the primary runtime.

| Archive | SHA-256 |
|---|---|
| [session_a](evidence/archives/path-b-32g-2026-12-13/path_b_32g_run.zip) | `1dee2f08bfb2ba783f6c571ecab01e5915f9b78fcd42ec39048a46212fd42956` |
| [completion](evidence/archives/streaming-memory-completion-32g-2026-12-11/completion_run.zip) | `09d3a14de672482281c404a57fe9c8ba9f23a66cccefb24fa49b08be2d1be0f5` |
| [gate0_capture](evidence/archives/siglip-gate0-memory-r05m6y_v.zip) | `8aab37f45e23c655349ff0b39d2bf1f31d678afde78dad6e4c848fc70562aaa9` |
| [gate0_logits](evidence/archives/fifo784-logits-control-5c50piec.zip) | `caf168ffba137dde2f134a82af61bd0ea231d49c86cd70ccc8bc512a6d3fee16` |
| [gate1](evidence/archives/streamingbench-gate1-4080-20261206T131226569754Z.zip) | `8f608801293aff25b6dfb1b600dadca5423224c17a23f73f2ffa1e949919b96a` |
| [latency_host](evidence/archives/siglip-host-453-2rmfqlbt.zip) | `dfccc9654af663c1744e93ffd0b0e565e326897244e2194734336feb45cf9d6c` |
| [latency_tower](evidence/archives/siglip-latency-453-ahz5re_0.zip) | `a8275fd80cd80e62c8c0c25d8388d28f96a4ff13c8e72aed54fe2dc5f834ee76` |
| [parent](evidence/archives/streaming-memory-32g-2026-12-11/run.zip) | `b456f90e26e19d0424e2df67b1bb9d5dd6f28301c208dd9034f2bb6791bc9f16` |
| [prediction_csvs](evidence/archives/HERMES_AutoDL_five_stage_evidence.zip) | `b8bc4cf8a3b28e6854b2e76b8c0239b12d3b5598ee1a07dafc03d0326a900518` |

The original 7B/50K full-stack attribution load stopped at the rotary-table equality guard. The linked continuation retained the original lean measurement and byte-identical calibration. Its single attribution retry matched tokens, choices, tensor hash and cache traces. The native control and parity block completed in the continuation.

## GPU replay reference

Use a separate Linux x86_64 environment with Python 3.12.3. [GPU requirements](requirements-gpu.txt) transcribe the archived installer inputs with portable direct references. Install with `python -m pip install --no-deps -r requirements-gpu.txt` and check with `python -m pip check`. For the original two-stage install see the [environment runbook](<docs/reports/2026-11-28 gate0 autodl terminal runbook.md>). Transformers revision `66bc4def9505fa7c7fe4aa7a248c34a026bb552b` is required.

1. Consult the [preparation manifest](evidence/archives/streaming-memory-32g-2026-12-11/prepared.json) and [study runbook](<docs/reports/2026-12-11 streaming memory 4090 runbook.md>). Use an LF checkout for byte-level runtime hashes. The historical runbook name reflects the planned rental. The measured hardware is recorded above.
2. [Study driver](scripts/run_streaming_memory_study.py) accepts `--block fetch`, `--block prepare` and `--block plan` in order. It pins both checkpoints and checks the 11 required clips. Acquire [StreamingBench](https://huggingface.co/datasets/mjuicem/StreamingBench) under its source terms. Do not redistribute the benchmark MP4s.
3. A fresh replay uses `--block all --session-start` with a Unix timestamp in a separate workspace. The [completion driver](scripts/run_streaming_memory_completion.py) is specific to the archived parent hash. See the [continuation protocol](<docs/reports/2026-12-11 streaming memory completion runbook.md>). Never replace the published measurements with replay output.

## Repository guide

~~~text
inference/  video_qa/  eval/    Model integration, ingestion and evaluation
scripts/                         Replay drivers, tests, audits and evidence lock
assets/  asset/                  Paper overview and upstream artwork
data/  notebooks/                Annotations, smoke-test inputs and operator notebooks
evidence/archives/               Original evidence packages and receipts
results/  logs/                  Supporting analyses and historical logs
paper/                           Frozen Neurocomputing v2.0 baseline, lock, figures and tables
paper/paper_tcsvt/               IEEE TCSVT IEEEtran lock, scripts, figures, tables and manuscript
paper/submission_package/        Flat v2.0 baseline ZIP, separate preview and editable companions
evidence/archives/path-c-v3-2026-12-18/  Path C v3 archives (C1-C4, 966/966 verified) & run notebook
docs/                            Research history, audits, and decision records
~~~

[Research log](docs/research_log.md) - [Current status](docs/PROJECT_STATUS.md) - [Evidence index](evidence/README.md) - [Upstream HERMES paper](https://arxiv.org/abs/2601.14724) - [Third-party notices](THIRD_PARTY_NOTICES.md)

## Citation

The Zenodo version DOI identifies the manuscript reproduction package. The frozen tag identifies the experimental runtime. The manuscript and verification tools live in the later artifact checkout.

~~~bibtex
@unpublished{streamingMemoryManuscript,
  author = {Mohammad Hamim and Xiuxing Li},
  title = {Predicting Peak GPU Memory and Bottleneck Stages in Streaming Video-Language Model Inference},
  note = {Manuscript in preparation}
}
@software{streamingMemoryArtifact,
  author = {Mohammad Hamim and Xiuxing Li},
  title = {Predicting Peak GPU Memory and Bottleneck Stages in Streaming Video-Language Model Inference},
  version = {v2.0-paper-submission},
  doi = {10.5281/zenodo.25161133},
  url = {https://github.com/md-hameem/HERMES-reproduction}
}
~~~
