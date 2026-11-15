from app.rag.evaluation.adapters.file_system_corpus import FileSystemCorpus
from app.rag.evaluation.adapters.jsonl_golden_set_store import JsonlGoldenSetStore
from app.rag.evaluation.adapters.toml_draft_source import TOMLDraftSource
from app.rag.evaluation.use_cases.golden_set_generator import GenerateGoldenSetUseCase


def generate_golden_dependency() -> GenerateGoldenSetUseCase:
    from app.core.utils import DATA_DIR, DRAFT_PATH, JSONL_PATH

    kwargs = {
        "corpus": FileSystemCorpus(DATA_DIR),
        "store": JsonlGoldenSetStore(JSONL_PATH),
        "draft_source": TOMLDraftSource(DRAFT_PATH),
    }

    return GenerateGoldenSetUseCase(**kwargs)
