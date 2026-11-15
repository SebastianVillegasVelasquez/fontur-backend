import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_config
from app.core.exceptions import (
    GenerationError,
    NoRelevantContextError,
    RagException,
    RetrievalError,
    UnknownChunkingStrategyError,
)
from app.core.lifespan import lifespan
from app.lab_evaluation.presentation.router import router as lab_router
from app.rag.evaluation.presentation.router import router as eval_router
from app.rag.presentation.router import router as rag_router

logger = structlog.get_logger()

# TEMPORARY: ragas_evaluation is under refactor; the app must boot without it.
ragas_eval_router = None
try:
    from app.ragas_evaluation.presentation.router import router as ragas_eval_router
except Exception as exc:
    logger.warning("ragas_evaluation_disabled", error=repr(exc))

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,  # type: ignore
    allow_origins=get_config().allowed_origin,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RagException)
async def rag_exception_handler(_request: Request, exc: RagException):
    logger = structlog.get_logger()
    logger.error("rag_exception", exception_type=type(exc).__name__, detail=str(exc))

    status_map: dict[type[RagException], int] = {
        RetrievalError: 503,
        NoRelevantContextError: 404,
        GenerationError: 502,
        UnknownChunkingStrategyError: 400,
    }
    status_code = status_map.get(type(exc), 500)

    return JSONResponse(
        status_code=status_code,
        content={"error": type(exc).__name__, "message": str(exc)},
    )


@app.get("/api/v1/health")
async def health_check():
    return {"status": "ok"}


app.include_router(eval_router, prefix="/api/v1")

# Exceptions
app.include_router(rag_router, prefix="/api/v1")
if ragas_eval_router is not None:
    app.include_router(ragas_eval_router, prefix="/api/v1")
app.include_router(lab_router, prefix="/api/v1")
