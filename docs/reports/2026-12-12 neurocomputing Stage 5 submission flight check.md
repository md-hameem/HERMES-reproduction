# Neurocomputing Type 1 submission flight check

12 December 2026

**Verdict — HOLD for author inputs.** The flat LaTeX package, editable Word companions, and deposit inventory are prepared. The attachments supplied examples for the author fields. The manuscript and references retain their pending fields because the authors have yet to confirm them. [Author checklist](../../paper/submission_package/author_checklist.md)

## Local verification

| Check | Result | Evidence |
|---|---|---|
| Flat LaTeX, BibTeX, and ZIP | PASS | Sixteen top-level files, clean rebuild, matching bibliography and PDF text, and valid ZIP CRCs. Zero errors, LaTeX or BibTeX warnings, undefined citations or references, or overfull hboxes above 2 pt. |
| Zero placeholder leaks | FAIL | Author, declaration, acknowledgement, Vitae, and DOI placeholders remain. |
| Abstract | PASS | 189 words and zero citations. |
| Keywords | PASS | Six terms, zero standalone uses of “and” or “of.” |
| Research Highlights | PASS | Five genuine Word bullets. Text character counts are 80, 80, 76, 69, and 69, excluding the bullet marker. |
| Vitae | FAIL | Editable slots are within the word limit. No completed biographies were supplied. |
| Standalone figures | PASS | Four checked PDFs with embedded Arial TrueType fonts and no figure-level titles. Panel labels are retained. |
| Declarations and permanent deposit | FAIL | Author approvals, declarations, repository deposit, and version DOI require confirmation. |
| Numbers lock | PASS | Archive-derived values and abstract verified. |
| Generated assets | PASS | Figures, tables, and generated includes verified. |
| Experiment freeze | PASS | Frozen inference, model, calibration, and evidence paths have no changes. The scientific manuscript, bibliography, and numbers also match the accepted Stage 4 revision. |

[VERIFIED] Microsoft Word rendered the cover letter, Highlights, and Vitae drafts as one page each. The cover letter records the planned declarations as author-confirmation items. The flat archive includes the abstract and five table inputs alongside the manuscript, style, and figures. Elsevier's Editorial Manager instructions require LaTeX submission files at one folder level. [Flat bundle](../../paper/submission_package/neurocomputing_em_source.zip) · [Elsevier LaTeX instructions](https://www.elsevier.com/en-gb/researcher/author/policies-and-guidelines/latex-instructions)

[VERIFIED] The deposit inventory records the frozen tag and three accompanying provenance manifests or receipts. SHA-256 values for the code snapshot, numbers lock, two run archives, and three JSON files were independently checked. The primary archives and the code snapshot contain no recognized video members. No publication or upload was performed. [Upload inventory](../../paper/submission_package/zenodo_upload_manifest.md) · [SHA-256 sidecar](../../paper/submission_package/SHA256SUMS.txt)

**Next gate** — Complete the author-controlled information, deposit the approved archive and verify its DOI, regenerate the package, and rerun the flight check. Editorial Manager submission requires the author's review and action.
