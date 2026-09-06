from fastapi import FastAPI

from app.core.lifespan import lifespan
from app.rag.router import router as rag_router

app = FastAPI(lifespan=lifespan)
app.include_router(rag_router, prefix="/api/v1")
