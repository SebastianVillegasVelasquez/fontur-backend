# RAG Ops console: design

Status: approved on 2026-12-23.

## Intent
Give the team an internal console to run ingestions, evaluate the RAG and see
whether it improves or degrades over time, instead of relying on scripts. The
`ragops-front` prototype and its `openapi.json` are a visual guide, not a
specification.

## Goals
- Run and follow ingestions, with errors per file.
- Compare chunking configurations and inspect the worst answers.
- Keep a long-term history of usage, index health and evaluations.

## Non-goals
The conversational chat (its UI and answers do not change), S3, OCR, pausing a
job, a semantic strategy, promoting a configuration to production, document
metadata forms, human review of the judge, CSV export, user accounts.

## Anti-goals
- Showing invented figures: a metric without data says so.
- Storing what students ask.
- Emptying the index because the data directory was missing.

## Decisions taken with the owner
- Every chat query records date, latency, number of chunks and outcome. The text
  of the question is never stored.
- One operator key (`OPS_API_KEY`) protects `/api/v1/ops/*` and the existing
  routes that ingest or generate the golden set. Without a key they are closed.
- `openapi.json` stays generated from FastAPI and guarded by its test. The
  frontend generates its types from a copy of it.

## Approaches
1. **Jobs inside the backend, one at a time, state in Postgres (chosen).** Nothing
   new to deploy. A large ingestion can slow the chat down.
2. A separate worker process. Isolates the load, but loads the models twice.
3. FastAPI background tasks, as today. No history, no recovery after a restart.

## Behaviour
**Configurations.** Production is `recursive-256-20` (table `document_chunks`).
The seven laboratory combinations keep their tables. Sizes are characters.

**Jobs.** One runner per deployment, elected with a Postgres advisory lock, takes
the oldest queued ingestion, reconciliation or evaluation. If the process dies, the
next runner marks the job as failed and it can be retried. Cancelling keeps what
was already written.

**Ingestion.** Reads the data directory of the server. Each document is one
transaction per configuration. Its chunks are compared with the stored ones, so
unchanged documents are not embedded again. Documents missing from the directory
are reported, and removed only when the operator asks for it. An empty directory
fails the job.

**Index health.** A reconciliation counts orphan chunks, repeated chunks, outdated
documents, documents not indexed and vectors of another model. The server decides
ok, warning or critical. Every result is kept.

**Single upload.** `.md`, `.docx` or `.pdf` up to 20 MB. A draft lives 24 hours
outside the data directory. The operator sees its chunks, tries a query against
them and indexes it. Replacing a file needs explicit confirmation.

**Evaluation.** One run per configuration over the golden set, optionally limited.
Runs compare only with a previous run of the same configuration, dataset and number
of questions. Thresholds: faithfulness 0.85, answer relevancy 0.80, context precision
0.75, context recall 0.75. Gate: pass; review when at most 0.05 below; else fail.
The console states the approximate LLM calls before starting.

**Errors.** `/api/v1/ops` answers `application/problem+json` (RFC 9457).

## Left to the builder
Layout details, polling intervals, chart style.
