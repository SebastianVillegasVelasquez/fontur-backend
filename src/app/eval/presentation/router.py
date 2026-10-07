from typing import Annotated

from fastapi import Depends
from fastapi.routing import APIRouter
from llama_index.core import VectorStoreIndex
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_async_session, get_vector_index
from app.eval.domain.services import run_evaluation

router = APIRouter(prefix="/eval", tags=["eval"])


@router.get("")
async def start_evaluation(
    index: Annotated[VectorStoreIndex, Depends(get_vector_index)],
    session: Annotated[AsyncSession, Depends(get_async_session)],
):
    return await run_evaluation(index=index, session=session)


@router.get("/health")
def evaluate_query():
    return {"status": "ok"}
