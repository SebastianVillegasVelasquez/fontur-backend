from app.lab_evaluation.domain.models import StrategyFeedBack
from app.lab_evaluation.presentation.schemas import StrategyFeedBackRequest
from app.rag.domain.ports import BaseRepository


class StrategyFeedBackUseCase:
    def __init__(self, repository: BaseRepository):
        self.repository = repository

    async def execute(self, data: StrategyFeedBackRequest) -> str:
        orm = self._convert_to_ORM(data)
        await self.repository.create(obj=orm)
        return "Feedback saved successfully!"

    @staticmethod
    def _convert_to_ORM(data: StrategyFeedBackRequest) -> StrategyFeedBack:
        return StrategyFeedBack(**data.model_dump())
