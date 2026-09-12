import structlog
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.core.exceptions import (
    GenerationError,
    NoRelevantContextError,
    RagException,
    RetrievalError,
)
from app.core.lifespan import lifespan
from app.rag.router import router as rag_router

app = FastAPI(lifespan=lifespan)


@app.exception_handler(NoRelevantContextError)
async def rag_exception_handler(exc: RagException):
    logger = structlog.get_logger()
    logger.error("rag_exception", exception_type=type(exc).__name__, detail=str(exc))

    status_map: dict[type[RagException], int] = {
        RetrievalError: 503,
        NoRelevantContextError: 404,
        GenerationError: 502,
    }
    status_code = status_map.get(type(exc), 500)

    return JSONResponse(
        status_code=status_code,
        content={"error": type(exc).__name__, "message": str(exc)},
    )


@app.get("/health")
async def health_check():
    return {"status": "ok"}


# Exceptions
app.include_router(rag_router, prefix="/api/v1")
