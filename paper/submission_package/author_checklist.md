# Neurocomputing submission handoff

- [x] Mohammad Hamim (Beijing Institute of Technology), Diwei Su (Beijing Normal University), and Xiuxing Li (corresponding author, xxl@bit.edu.cn, Beijing Institute of Technology). All three ORCIDs, emails, and affiliations are in the manuscript. Note: Diwei Su's full biography and author photo await his input before Editorial Manager upload.
- [x] CRediT, no-specific-grant statement, no acknowledgments, competing interests and AI disclosure included as confirmed.
- [x] Cover letter, highlights and biographies prepared as editable DOCX files.
- [ ] Complete the Elsevier Declarations Tool and attach its editable output separately.
- [ ] Supply separate passport-style author photographs in byline order (Author1_photo.jpg, Author2_photo.jpg, and Author3_photo.jpg).
- [ ] Upload the [deposit inventory](zenodo_upload_manifest.md) to the reserved [Zenodo record](https://doi.org/10.5281/zenodo.25161133) and verify its public state before claiming availability.
- [ ] Inspect the portal-generated proof, byline and correspondence fields before submitting. The local preview is separate from the flat source ZIP.

## Rebuild

The commands below rebuild the three Word documents, flat sources, ZIP and separate PDF. They do not invent or insert author information.

## Rebuild from the repository root

```powershell
$docxDeps = Join-Path $env:TEMP 'hermes-stage5-node'
npm install --prefix $docxDeps --no-audit --no-fund --ignore-scripts docx@9.7.0
$env:NODE_PATH = Join-Path $docxDeps 'node_modules'
node paper/scripts/build_submission_documents.cjs
python -B paper/scripts/build_submission_package.py
python -B paper/scripts/flight_check.py
```

The LaTeX commands require `pdflatex`, `bibtex`, and `kpsewhich` on PATH. The flight check also uses Poppler's `pdffonts` and `pdftotext` plus `pdfinfo`. The source ZIP is flat. Keep the Word companions and separate photographs outside it and select their corresponding Editorial Manager item types.
