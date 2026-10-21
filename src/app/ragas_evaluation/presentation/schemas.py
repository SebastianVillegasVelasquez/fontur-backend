from pydantic import BaseModel


class EvalResult(BaseModel):
    query: str | None
    reference: str | None
    answer: str | None
    answer_relevancy: float | None
    context_precision: float | None
    context_recall: float | None
    faithfulness: float | None
