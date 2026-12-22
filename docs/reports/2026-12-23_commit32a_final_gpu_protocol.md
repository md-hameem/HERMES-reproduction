# Commit 32A — Final GPU closure preregistration

[VERIFIED] The standalone runner freezes 59 isolated jobs and both predictor variants for all 54 M2–M4 jobs. Two independent CPU dry runs produced protocol SHA-256 `ee1f01aac71f37a2a9f6eef4804c75d3ca35334ad931a0284272d68c0998ebe4`. The M2 replay cohort was checked against C1, C4, G4 and the G5 P1 snapshots. M1's 175 length references agree with the corresponding frozen input schedules. No media acquisition is used.

| Module | Jobs | Interpreter | Registered result |
| --- | ---: | --- | --- |
| M1 | 1 | `gate0_venv` | Offline tokenizer hashes, all 2,495 formatted lengths, 175 exact comparisons |
| M2 | 34 | `venv_modern` | 32 held-out samples by model and budget, plus two synthetic prefill tensor traces |
| M3 | 12 | `venv_modern` | Attributed front-end and chunk-size sweep with lean references |
| M4 | 8 | `venv_modern` | Matched allocator trials at emulated caps and recorded pool and usable-capacity screens |
| M5 | 4 | `gate0_venv` | Exact greedy token and answer-choice comparisons on Clip 245 at 16K |

[VERIFIED] A CPU fixture exercised all 59 subprocess invocations and both interpreter routes, allocator environment isolation, one staging operation per clip, receipt-verified resume, paired parity, deterministic ZIP assembly and rejection of a modified receipt. The bundle contains 63 hashed payloads plus the internal SHA-256 manifest. All seven existing lock checks passed and `FROZEN_DIFF_COUNT = 0`.

Run on AutoDL from the repository root with the two pinned environments, cached models and staged clips:

```bash
CUDA_VISIBLE_DEVICES=0 /root/autodl-tmp/gate0_venv/bin/python -u -B scripts/part3_g6_final_gpu.py --execute --module all
/root/autodl-tmp/gate0_venv/bin/python -B scripts/part3_g6_final_gpu.py --bundle
```

[HYPOTHESIS] The runtime measurements are pending. Prospective P1 agreement, mask/KV/hidden-state coexistence, allocator outcomes and 16K parity require the AutoDL receipts. The trace records whether Python-level observations coincide with the allocator peak and marks observations that fall short of that gate.
