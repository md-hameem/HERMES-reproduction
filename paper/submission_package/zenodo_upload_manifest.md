# Zenodo upload manifest

**Zenodo draft [10.5281/zenodo.25161133](https://doi.org/10.5281/zenodo.25161133)** — Mohammad Hamim and Xiuxing Li. Upload the nine files below plus `SHA256SUMS.txt` with their original basenames. The checksum file is external to avoid a self-referential digest.

The experiment code is the immutable `v1.0-experiments-frozen` export at `9ddee8be4bb62327be79731d4977203f4d9dd68c`. The separate manuscript bundle supplies the later verifier, lock and artwork generators, TeX build and flight checks, source and preview package, CPU dependency pins, supporting inputs and six non-video evidence ZIPs. The additional Session A ZIP is both a standalone payload and a byte-identical bundle member. Its receipt, preregistration, executed notebook and CPU validation scripts accompany it inside the bundle. The original parent and continuation archives remain separate. The verifier uses only section 108 of the research log, included as an excerpt. The benchmark loader also needs the duration CSV. No model weights or benchmark videos belong in this deposit.

| Upload name | Bytes | SHA-256 | Local path |
|---|---:|---|---|
<!-- payloads -->
| hermes-v1.0-experiments-frozen-code.zip | 597,794 | de76930205abb9c968d1b6a0c91715304d480953bbf148bc68d9b7af157ed841 | paper/submission_package/deposit/hermes-v1.0-experiments-frozen-code.zip |
| path_b_32g_run.zip | 322,455 | 1dee2f08bfb2ba783f6c571ecab01e5915f9b78fcd42ec39048a46212fd42956 | evidence/archives/path-b-32g-2026-12-13/path_b_32g_run.zip |
| run.zip | 466,321 | b456f90e26e19d0424e2df67b1bb9d5dd6f28301c208dd9034f2bb6791bc9f16 | evidence/archives/streaming-memory-32g-2026-12-11/run.zip |
| completion_run.zip | 224,660 | 09d3a14de672482281c404a57fe9c8ba9f23a66cccefb24fa49b08be2d1be0f5 | evidence/archives/streaming-memory-completion-32g-2026-12-11/completion_run.zip |
| prepared.json | 63,085 | 96bc2fae87b790b523fa7ad5dce000535d2a548b27f54a171e2ffd72c18593d8 | evidence/archives/streaming-memory-32g-2026-12-11/prepared.json |
| archive.json | 137 | 25355befda47c8d018172edac78958028af9c35b2567a3bea6d6632493667979 | evidence/archives/streaming-memory-32g-2026-12-11/archive.json |
| completion_archive.json | 237 | 28f07dc75f7c67ade88eddfc9ab84a090a0eecf82a61b74ace26005e3279368b | evidence/archives/streaming-memory-completion-32g-2026-12-11/completion_archive.json |
| numbers_lock.json | 324,974 | 4bb3e091b31517377ac5cc1ab7be6675109b8e732330e173721beef50e84fe10 | paper/numbers_lock.json |
| hermes-manuscript-repro-bundle.zip | 16,301,659 | 6a81bb99f59e5e517529c318b58c9cb65a24178df10ddc12ccb33c8dcf732de5 | paper/submission_package/deposit/hermes-manuscript-repro-bundle.zip |
<!-- payloads -->

## Offline verification

Start with all downloads together in an empty directory. Verify their hashes against this list before execution. Use Python 3.13 with the packages in requirements-cpu.txt, Arial regular and bold, a complete local TeX installation including Elsevier styles, and Poppler as specified in README.md. These system dependencies are prerequisites and are not redistributed. No Git or remote dataset retrieval is needed.

~~~sh
python -B -m zipfile -e hermes-manuscript-repro-bundle.zip .
python -B scripts/prepare_offline.py
python -B scripts/verify_artifact.py
~~~

The verifier checks the frozen code digest, runtime files, archived evidence, numbers, figures and submission package. Metadata holds are reported separately. Use --strict for submission clearance.

## Maintainer rebuild

After changing any inputs, rebuild the submission package, then run `python -B paper/scripts/build_deposit.py` from the full checkout. This writes both ZIPs under deposit/, updates this inventory and regenerates SHA256SUMS.txt. Keep the full tagged export unchanged. Recheck the extracted download set before deposit.
