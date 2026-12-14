---
trigger: always_on
---

# HERMES Research Invariants

1. **CPU-Only Execution by Default:** Run CPU-only analysis, verification, and build checks unless the user explicitly approves a GPU job.
2. **Protect Frozen Artifacts and Tags:** Never mutate frozen Git tags (`v1.0-experiments-frozen`, `v1.0-path-a-paper-ready`, `v2.0-paper-submission`), `evidence/`, or `calibration.json` (and do not rewrite `paper/` numbers or measurements outside explicitly authorized CPU-only revisions). Never commit or push without explicit user instruction.
3. **Evidence Tagging Discipline:** Strictly separate `[VERIFIED]` facts (directly observed tool outputs, file contents, command results) from `[HYPOTHESIS]` items (open hypotheses, unverified inferences, pending reviews, and blockers). Record observed evidence strictly as facts.
4. **Synchronized Research Documentation (`AGENTS.md`):** After every completed analysis, code change, experiment, or research decision, append a numbered entry to `docs/research_log.md` and synchronize `docs/PROJECT_STATUS.md`. Each entry must record the date, trigger/objective, files or scripts created or modified, verified commands and results tagged `[VERIFIED]`, open hypotheses and blockers tagged `[HYPOTHESIS]`, and the next gate or action while preserving prior dated reports.
