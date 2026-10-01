from pydantic import BaseModel


class EvalResult(BaseModel):
    answer_relevancy: float | None
    context_precision: float | None
    context_recall: float | None
    faithfulness: float | None
