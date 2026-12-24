# RAG Ops console implementation plan

**Goal:** an internal console to ingest, evaluate and monitor the RAG over time.
**Architecture:** a `rag_ops` package exposes `/api/v1/ops`; a single in-process
runner executes jobs stored in Postgres; the React app consumes it with generated types.
**Spec:** `docs/superpowers/specs/2026-12-23-rag-ops-console-design.md`

## Global constraints
- Conventional Commits in English, atomic, without AI trailers.
- One backend branch per task, stacked in this order. Regenerate `openapi.json`.
- Unit tests run without services; database tests need `RUN_INTEGRATION=1`.

## Review focus
- Missing or empty data directory with removal enabled: nothing is deleted.
- Process killed during a job: the job ends as failed and can be retried.
- Client leaves in the middle of an answer: recorded as cancelled, chat unaffected.
- Upload named `../x.md` or repeating an existing file: rejected / needs confirmation.
- LLM quota exhausted during an evaluation: the run can be completed later.

## Backend
- [ ] 1. `feat/ops-access-and-metrics`: `require_operator`, problem responses,
      `query_events`, `QueryOutcome` callback in `AnswerQueryUseCase`,
      `GET /ops/session`, `GET /ops/summary`, `GET /ops/configurations`.
- [ ] 2. `feat/ops-ingestion-jobs`: `ingestion_jobs`, `ingestion_job_documents`,
      `JobRunner`, list, create, detail, documents, cancel and retry.
- [ ] 3. `feat/ops-index-health`: `index_health_snapshots`, reconciliation job,
      `GET /ops/index-health`.
- [ ] 4. `feat/ops-single-upload`: draft, chunk preview, probe, commit, discard.
- [ ] 5. `feat/ops-evaluations`: run status and configuration, create, list,
      comparison, cases, cancel and retry.

## Frontend
- [ ] 6. `feat/ops-access-and-summary`: generated types, key screen, layout, Resumen.
- [ ] 7. `feat/ops-ingestion`: Ingesta masiva, job detail, Carga individual.
- [ ] 8. `feat/ops-evaluation`: comparison, trend, worst cases.

## Verification
- [ ] 9. Unit, integration, lint, type check; browser run against a copy of the
      development database.
