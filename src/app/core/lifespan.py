from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import ProjectConfig
from app.rag.service import connect_to_index


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Turning on the system...")
    try:
        print("Downloading the HuggingFace model...")

        app.state.hg_model = ProjectConfig.embedding_model

        print("Model downloaded successfully!")

    except ValueError as e:
        print(f"Error occurred while downloading the model: {e}")

    app.state.vector_index = await connect_to_index(app.state.hg_model)

    print("System turned on successfully!")

    yield
    print("Turning off the system...")

    print("Deleting the HuggingFace model...")
    del app.state.hg_model
    print("Model deleted successfully!")

    print("System turned off successfully!")
