from pydantic import BaseModel


class EvalResult(BaseModel):
    answer_relevancy: float | None
    context_precision: float
    context_recall: float
    faithfulness: float
