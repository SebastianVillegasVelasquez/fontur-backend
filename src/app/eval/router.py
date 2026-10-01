from typing import Annotated

from fastapi import Depends
from fastapi.routing import APIRouter
from llama_index.core import VectorStoreIndex

from app.core.dependencies import get_vector_index
from app.eval.services import run_evaluation

router = APIRouter(prefix="/eval", tags=["eval"])


@router.get("")
async def start_evaluation(
    index: Annotated[VectorStoreIndex, Depends(get_vector_index)],
):
    return await run_evaluation(index=index)


@router.get("/health")
def evaluate_query():
    return {"status": "ok"}
