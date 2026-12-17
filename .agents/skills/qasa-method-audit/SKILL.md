---
name: qasa-method-audit
description: "Audit this project's scientific QA/RAG submission against its locally saved research papers. Use when deciding how to improve the QASA competition pipeline; not for generic literature summaries."
---

# Qasa Method Audit

Use the local literature-to-code packet to connect specific paper findings to concrete code and prior evaluation evidence.

## Workflow

1. Establish the active submission path and its runtime constraints. Read the current code and prompt, plus relevant previous run reports. Treat the competition result, local answer-level evaluations, evidence recall, and paper-reported results as separate evidence sources.
2. Build a packet from the local Paper Atlas library and source tree:

   ```powershell
   .\.venv\Scripts\python.exe optimizer\literature_code_audit.py "<method or failure mode>" --out results\code_literature_audit.md
   ```

   Add `--file <path>` for specific implementation files and `--collection <id>` when the question should be limited to a saved Atlas collection. The tool retrieves separate views for findings, benefits, limitations/costs, and mixed/conflicting evidence; its lexical ranking is a discovery aid, not a relevance guarantee.

3. For each useful paper claim, check the abstract or full text, exact task, baseline, metric, model, and conditions. Mark whether the record is abstract-only. Do not infer a direct contradiction from different benchmarks or workloads; explain whether the difference is scope, metric, population, or setup.
4. Map a proposed technique to exact source locations. Classify it as present, partial, absent, or not comparable. Distinguish a paper's reported result from a transfer hypothesis for this corpus.
5. Weigh gains against costs, added latency, runtime/dependency risk, context distraction, and the known failure modes of this implementation. Prefer one reversible ablation over a bundle of simultaneous changes.
6. State a falsifiable expected outcome and a metric. Do not claim a score improvement from retrieval recall or a small local judge alone. If the competition benchmark is unavailable, label the candidate unverified and package it separately from the current best artifact.

## Tool limits

`optimizer/literature_code_audit.py` produces a source-linked evidence packet; it does not decide that a method is implemented, validate an abstract's claims, or prove that a technique will transfer. Its local database can be noisy or incomplete. Inspect source code and paper evidence before making recommendations, and preserve contrary results and costs in the audit.
