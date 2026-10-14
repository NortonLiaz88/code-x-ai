from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional
from typing import  List

class Message(BaseModel):
    role: str
    content:  str
    tooltip: Optional[List[str]] = None

class Session(BaseModel):
    id: str
    messages: List[Message] = []
    topic: Optional[str] = None
    # The learning scenario (see src/infra/llm/scenarios.py) and the index of
    # the message where it began, which sets the hint level.
    scenario: Optional[str] = None
    scenario_start: int = 0
    # The subject agent (see src/infra/llm/subjects.py), None until known.
    subject: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()  # Custom 
        }
        
    def getBotContent(self):
       messages = []
       for message in self.messages:
          print(f"Message {message}")
          messages.append({"role": message.role,"content": message.content })
       return messages 