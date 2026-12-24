from datetime import date

from app.lab_evaluation.seed.evaluation_catalog_seed import build_catalog_rows
from app.rag_ops.configurations import CONFIGURATIONS, PRODUCTION
from app.rag_ops.summary import fill_days


def test_there_is_one_production_configuration_using_the_chat_table():
    production = [c for c in CONFIGURATIONS.values() if c.is_production]
    assert production == [PRODUCTION]
    assert PRODUCTION.id == "recursive-256-20"
    assert PRODUCTION.model.__tablename__ == "document_chunks"


def test_every_option_of_the_laboratory_catalog_is_available():
    options = {
        (c.strategy, c.chunk_size, c.chunk_overlap)
        for c in CONFIGURATIONS.values()
        if not c.is_production
    }
    assert options == {
        (row["strategy"], row["chunk_size"], row["chunk_overlap"])
        for row in build_catalog_rows()
    }


def test_each_configuration_builds_its_own_splitter():
    splitter = CONFIGURATIONS["simple-512-70"].build_splitter()
    assert (splitter._chunk_size, splitter._chunk_overlap) == (512, 70)


def test_days_without_queries_are_filled():
    days = fill_days(
        {date(2026, 12, 2): (4, 1500.4)}, date(2026, 12, 1), date(2026, 12, 3)
    )
    assert [(d.queries, d.latency_p95_ms) for d in days] == [
        (0, None),
        (4, 1500),
        (0, None),
    ]
