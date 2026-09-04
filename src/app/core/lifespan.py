from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.rag.service import connect_to_index


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Turning on the system...")
    
    app.state.vector_index = connect_to_index()
    yield
    print("Apagando el sistema...")
