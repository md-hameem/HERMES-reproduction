# Before clicking Submit

- [ ] Confirm the exact author order, full postal affiliations and countries, and the corresponding-author email. Update the root manuscript frontmatter and PDF author metadata.
- [ ] Approve CRediT roles per author, funding and sponsor involvement, competing interests, acknowledgements, and the generative-AI tools, uses, and human oversight.
- [ ] Read and approve the originality, publication status, exclusivity, and all-author approval statements in the cover letter. Remove its draft marker and replace the signature.
- [ ] Complete the official Elsevier Declarations Tool form. Upload the resulting editable DOCX separately in Editorial Manager. Match the manuscript statement to the completed form.
- [ ] Replace the draft slots in `vitae.txt` with the final authors and their biographies, in order. Keep each biography within 100 words, then regenerate `vitae.docx`. Upload separate passport-style photos named `Author1_photo.jpg`, `Author2_photo.jpg`, and so on, with author permissions.
- [ ] Deposit the permitted files listed in [Zenodo upload manifest](zenodo_upload_manifest.md). Verify the record and version DOI, then update Data availability, the software entry in `paper/references.bib`, and the cover letter.
- [ ] Rebuild the flat bundle and editable Word companions after the metadata edits. Run the flight check and inspect the resulting PDF and separate files.

The files in this directory are draft submission materials pending the confirmations above. The two Vitae slots are editable examples and do not establish the author count.

## Stage 5 source checklist

Update the title-page metadata, PDF author string, credit, funding, acknowledgments and deposit in `paper/main.tex`. Update the software record in `paper/references.bib`, the README badge and BibTeX entries, and the structured authors, message and version DOI in `CITATION.cff`. Replace the draft fields in `cover_letter.md`, `vitae.txt` and `zenodo_upload_manifest.md`. Check the same version DOI in all sources. The commands below rebuild the three Word documents, flat sources, ZIP and separate PDF. They do not invent or insert author information.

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
