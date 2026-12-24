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
from app.core.schemas import StatusResponse
from app.lab_evaluation.presentation.router import router as lab_router
from app.rag.evaluation.presentation.router import router as eval_router
from app.rag.presentation.router import router as rag_router
from app.rag_ops.problems import register_problem_handlers
from app.rag_ops.router import router as ops_router

# Both live under /api/v1, the only prefix the reverse proxy sends to the backend.
_docs_enabled = get_config().ENABLE_API_DOCS

app = FastAPI(
    title="Fontur Tutor API",
    description="Virtual tutor of the PCTUR training program.",
    version="1.0.0",
    lifespan=lifespan,
    openapi_url="/api/v1/openapi.json" if _docs_enabled else None,
    docs_url="/api/v1/docs" if _docs_enabled else None,
    redoc_url=None,
)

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


@app.get("/api/v1/health", tags=["health"])
async def health_check() -> StatusResponse:
    return {"status": "ok"}


app.include_router(eval_router, prefix="/api/v1")

# Exceptions
app.include_router(rag_router, prefix="/api/v1")
app.include_router(lab_router, prefix="/api/v1")
app.include_router(ops_router, prefix="/api/v1")
register_problem_handlers(app)
