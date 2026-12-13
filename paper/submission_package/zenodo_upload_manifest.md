# Zenodo upload manifest

**Status** — PENDING_ZENODO_DOI. This is a verified local file inventory. The record has not been deposited.

The experiment release is [v1.0-experiments-frozen](https://github.com/md-hameem/HERMES-reproduction/tree/v1.0-experiments-frozen) at 9ddee8be4bb62327be79731d4977203f4d9dd68c. The current numbers lock includes the corrected CAS abstract. Its scientific fields match the earlier lock at revision 38735219edafe3254a6bea7244551f710e12fe8e (SHA-256 cf95fd3865a3421699cba35d88f9eca3efb112b531f4c2e2e6711ae5ac49a8c7). Use the current digest below for the deposit. The frozen archive hashes below are exact. The code archive checksum is for the locally verified archive produced with this command. If a different Git implementation changes the packaging bytes, regenerate the code archive's checksum before upload and preserve the tagged content.

| Upload filename | Repository source | SHA-256 |
|---|---|---|
| `hermes-v1.0-experiments-frozen-code.zip` | Generated from the frozen tag using the command below | `de76930205abb9c968d1b6a0c91715304d480953bbf148bc68d9b7af157ed841` |
| `run.zip` | `evidence/archives/streaming-memory-32g-2026-12-11/run.zip` | `b456f90e26e19d0424e2df67b1bb9d5dd6f28301c208dd9034f2bb6791bc9f16` |
| `completion_run.zip` | `evidence/archives/streaming-memory-completion-32g-2026-12-11/completion_run.zip` | `09d3a14de672482281c404a57fe9c8ba9f23a66cccefb24fa49b08be2d1be0f5` |
| `prepared.json` | `evidence/archives/streaming-memory-32g-2026-12-11/prepared.json` | `96bc2fae87b790b523fa7ad5dce000535d2a548b27f54a171e2ffd72c18593d8` |
| `archive.json` | `evidence/archives/streaming-memory-32g-2026-12-11/archive.json` | `25355befda47c8d018172edac78958028af9c35b2567a3bea6d6632493667979` |
| `completion_archive.json` | `evidence/archives/streaming-memory-completion-32g-2026-12-11/completion_archive.json` | `28f07dc75f7c67ade88eddfc9ab84a090a0eecf82a61b74ace26005e3279368b` |
| `numbers_lock.json` | `paper/numbers_lock.json` | `c18eed2fc666ba0436cfcc7eb8eea9e8c3221f80fc5f8cb73fa8cc97b2fed4fb` |

Also attach `SHA256SUMS.txt` with these seven checksums in standard hash-and-filename form. A sidecar must match the exact files uploaded.

## Prepare the code archive from the repository root

```powershell
git archive --format=zip --output=hermes-v1.0-experiments-frozen-code.zip v1.0-experiments-frozen -- LICENSE README.md inference scripts video_qa eval requirements_cpu.txt requirements_kaggle.txt requirements_llava.txt requirements_qwen.txt
Get-FileHash -Algorithm SHA256 hermes-v1.0-experiments-frozen-code.zip
```

The archival ZIPs were checked for CRC integrity and for video members. Exclude copyrighted StreamingBench MP4s and derivative stills, video bundles, downloaded checkpoints, and scratch files from this deposit. Use the benchmark's public source for obtaining media under its applicable terms. The archived preparation manifest provides the public identifiers and media hashes.

The two run archives and receipts are the primary frozen sweep/parity evidence. The numbers-lock verifier at the manuscript revision also references auxiliary benchmark and diagnostic evidence listed under `sources` in `numbers_lock.json`. Those inputs can be located in the repository. The code ZIP is intentionally a code snapshot and the deposit is not a self-contained mirror of the full research repository.
