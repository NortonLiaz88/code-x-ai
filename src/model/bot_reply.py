from pydantic import BaseModel
from typing import Optional, List
from pydantic import BaseModel, Field
from datetime import datetime


class BotReply(BaseModel):
    answer: str
    tooltip: Optional[List[str]]
    created_at: datetime = Field(default_factory=datetime.utcnow)
