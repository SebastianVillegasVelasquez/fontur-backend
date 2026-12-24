"""Reads and requests about evaluations. The work itself is in 'queue'."""

from collections import defaultdict
from datetime import UTC, datetime

from fastapi import HTTPException
from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import _ProjectConfig
from app.core.shared import AnswerQueryInput
from app.rag.evaluation.adapters.jsonl_golden_set import (
    golden_set_version,
    load_golden_set,
)
from app.rag.evaluation.models.orm import RagEvaluationResult, RagEvaluationRun
from app.rag_ops.configurations import PRODUCTION, count_chunks
from app.rag_ops.evaluations.gate import (
    THRESHOLDS,
    MetricKey,
    evaluate_gate,
    passes,
    worst_margin,
)
from app.rag_ops.evaluations.schemas import (
    CaseMetric,
    ContextResponse,
    CreateEvaluationRequest,
    DatasetResponse,
    EvaluationCase,
    EvaluationResponse,
    MetricResult,
)
from app.rag_ops.ingestion.service import ensure_known_configurations

ENDED_WITH_RESULTS = ("completed", "completed_with_errors")
# The answer, two for faithfulness, three for relevancy, one per context (three)
# for precision and one for recall.
LLM_CALLS_PER_QUESTION = 10

Averages = dict[MetricKey, float | None]


def describe_dataset() -> DatasetResponse:
    return DatasetResponse(
        version=golden_set_version(),
        question_count=len(load_golden_set()),
        llm_calls_per_question=LLM_CALLS_PER_QUESTION,
    )


async def list_runs(session: AsyncSession) -> list[EvaluationResponse]:
    """Describes every run, most recent first.

    All of them are read because each one is compared with an earlier one. There
    is one row per run after the aggregation, and runs are started by hand.
    """
    result = RagEvaluationResult
    columns = {key: getattr(result, key) for key in THRESHOLDS}
    rows = await session.execute(
        select(
            RagEvaluationRun,
            func.count(result.id),
            func.count(result.id).filter(or_(*(c.is_(None) for c in columns.values()))),
            func.count(result.id).filter(
                or_(*(c < THRESHOLDS[key] for key, c in columns.items()))
            ),
            *(func.avg(c) for c in columns.values()),
        )
        .outerjoin(result, result.run_id == RagEvaluationRun.id)
        .group_by(RagEvaluationRun.id)
        .order_by(RagEvaluationRun.number)
    )

    described = []
    previous: dict[tuple, Averages] = defaultdict(lambda: dict.fromkeys(THRESHOLDS))
    for run, answered, incomplete, below, *averages in rows:
        values: Averages = dict(zip(columns, averages, strict=True))
        comparable = (run.configuration_id, run.dataset_version, run.question_count)
        described.append(
            _describe(
                run, answered, incomplete, below, values, dict(previous[comparable])
            )
        )
        if run.status in ENDED_WITH_RESULTS:
            previous[comparable] = values
    return described[::-1]


def _describe(
    run: RagEvaluationRun,
    answered: int,
    incomplete: int,
    below: int,
    values: Averages,
    previous: Averages,
) -> EvaluationResponse:
    return EvaluationResponse(
        id=run.number,
        status=run.status,  # ty: ignore[invalid-argument-type]
        cancel_requested=run.cancel_requested,
        configuration_id=run.configuration_id,
        is_production=run.configuration_id == PRODUCTION.id,
        dataset_version=run.dataset_version,
        question_count=run.question_count or answered,
        answered_count=answered,
        incomplete_count=incomplete,
        below_threshold_count=below,
        judge_model=run.llm_model,
        created_at=run.created_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
        error_code=run.error_code,
        error_message=run.error_message,
        metrics=[
            MetricResult(
                key=key,
                value=(value := values[key]),
                previous_value=previous[key],
                threshold=threshold,
                passed=None if value is None else passes(key, value),
            )
            for key, threshold in THRESHOLDS.items()
        ],
        gate=evaluate_gate(values) if run.status in ENDED_WITH_RESULTS else None,
    )


async def describe_run(session: AsyncSession, number: int) -> EvaluationResponse:
    for run in await list_runs(session):
        if run.id == number:
            return run
    raise HTTPException(404, f"Evaluation {number} does not exist")


async def _get_run(session: AsyncSession, number: int) -> RagEvaluationRun:
    run = await session.scalar(
        select(RagEvaluationRun).where(RagEvaluationRun.number == number)
    )
    if run is None:
        raise HTTPException(404, f"Evaluation {number} does not exist")
    return run


async def create_runs(
    session: AsyncSession, request: CreateEvaluationRequest, config: _ProjectConfig
) -> list[EvaluationResponse]:
    """Queues one run per configuration."""
    configuration_ids = ensure_known_configurations(request.configuration_ids)
    chunks = await count_chunks(session)
    if empty := [id_ for id_ in configuration_ids if not chunks[id_]]:
        raise HTTPException(422, f"Not indexed yet: {', '.join(empty)}")

    await session.execute(
        select(func.pg_advisory_xact_lock(func.hashtext("evaluations.create")))
    )
    active = await session.scalars(
        select(RagEvaluationRun.configuration_id).where(
            RagEvaluationRun.configuration_id.in_(configuration_ids),
            RagEvaluationRun.status.in_(("queued", "running")),
        )
    )
    if busy := sorted(set(active)):
        raise HTTPException(409, f"Already being evaluated: {', '.join(busy)}")

    dataset = describe_dataset()
    question_count = min(
        request.question_limit or dataset.question_count, dataset.question_count
    )
    runs = [
        RagEvaluationRun(
            status="queued",
            configuration_id=configuration_id,
            dataset_version=dataset.version,
            question_count=question_count,
            llm_model=config.LLM_MODEL,
            embedding_model=config.EMBEDDING_MODEL,
            reranker_model=config.RERANKER_MODEL,
            top_k=AnswerQueryInput(query="").top_k,
            top_n=config.RERANKER_TOP_N,
            similarity_cutoff=config.RERANK_SIMILARITY_CUTOFF,
        )
        for configuration_id in configuration_ids
    ]
    session.add_all(runs)
    await session.commit()
    created = {run.id for run in runs}
    numbers = set(
        await session.scalars(
            select(RagEvaluationRun.number).where(RagEvaluationRun.id.in_(created))
        )
    )
    return [run for run in await list_runs(session) if run.id in numbers]


async def cancel_run(session: AsyncSession, number: int) -> EvaluationResponse:
    run = await _get_run(session, number)
    changes = (
        ("queued", {"status": "cancelled", "finished_at": datetime.now(UTC)}),
        ("running", {"cancel_requested": True}),
    )
    for status, values in changes:
        changed = await session.execute(
            update(RagEvaluationRun)
            .where(RagEvaluationRun.id == run.id, RagEvaluationRun.status == status)
            .values(**values)
            .returning(RagEvaluationRun.id)
        )
        if changed.first():
            await session.commit()
            return await describe_run(session, number)
    raise HTTPException(409, "The evaluation has already finished")


async def retry_run(session: AsyncSession, number: int) -> EvaluationResponse:
    """Queues again a run, to complete only the questions without every metric."""
    run = await _get_run(session, number)
    if run.status not in ("completed_with_errors", "failed", "cancelled"):
        raise HTTPException(409, "The evaluation has nothing to complete")
    if run.dataset_version != golden_set_version():
        raise HTTPException(409, "The golden set changed; start a new evaluation")
    run.status = "queued"
    run.cancel_requested = False
    await session.commit()
    return await describe_run(session, number)


async def list_cases(session: AsyncSession, number: int) -> list[EvaluationCase]:
    """Lists the answers of a run, the worst first."""
    run = await _get_run(session, number)
    results = await session.scalars(
        select(RagEvaluationResult)
        .where(RagEvaluationResult.run_id == run.id)
        .order_by(RagEvaluationResult.question_id)
    )
    scored = [
        (worst_margin(values), result, values)
        for result in results
        for values in [{key: getattr(result, key) for key in THRESHOLDS}]
    ]
    return [
        EvaluationCase(
            question_id=result.question_id,
            question=result.question,
            reference=result.reference,
            answer=result.answer,
            contexts=[
                ContextResponse(text=text, source=source)
                for text, source in zip(
                    result.contexts,
                    result.context_sources or [None] * len(result.contexts),
                    strict=True,
                )
            ],
            metrics=[
                CaseMetric(
                    key=key,
                    value=value,
                    passed=None if value is None else passes(key, value),
                )
                for key, value in values.items()
            ],
            error=result.error,
        )
        for _, result, values in sorted(scored, key=lambda item: item[0])
    ]
