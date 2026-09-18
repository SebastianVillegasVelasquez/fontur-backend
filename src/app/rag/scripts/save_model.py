from pathlib import Path

from sentence_transformers import SentenceTransformer

from app.core.config import ProjectConfig
from app.core.utils import MODELS_PATH


def save_model() -> None:
    """
    Saves the sentence_transformers model into a local folder.
    :return: None
    """
    if (Path(MODELS_PATH).is_dir()) and (Path(MODELS_PATH).exists()):
        raise ValueError(f"Model {ProjectConfig.EMBEDDING_MODEL} already exists.")
    model = SentenceTransformer(ProjectConfig.EMBEDDING_MODEL)
    model.save(path=str(MODELS_PATH))


save_model()
