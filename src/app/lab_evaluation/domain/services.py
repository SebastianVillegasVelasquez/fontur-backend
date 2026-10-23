from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.lab_evaluation.domain.models import EvaluationCatalog
from app.lab_evaluation.presentation.schemas import LabEvaluationCatalog


async def get_catalog_from_db(session: AsyncSession) -> list[LabEvaluationCatalog]:
    """Return the catalog lab to test the RAG.

    Args:
        session: AsyncSession for database operations.

    Returns:
        List of evaluation catalog entries from the database.
    """
    query = select(EvaluationCatalog)
    catalog: Sequence[EvaluationCatalog] = (
        (await session.execute(query)).scalars().all()
    )
    return [LabEvaluationCatalog.model_validate(row) for row in catalog]
