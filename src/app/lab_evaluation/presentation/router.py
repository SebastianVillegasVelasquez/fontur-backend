from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_async_session

router = APIRouter(prefix="/lab")


@router.get("/catalog", status_code=200)
async def get_catalog(session: Annotated[AsyncSession, Depends(get_async_session)]):
    from app.lab_evaluation.domain.services import get_catalog_from_db

    return await get_catalog_from_db(session=session)
