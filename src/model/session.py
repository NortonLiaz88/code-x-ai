from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional
from typing import  List
from uuid import uuid4

class Message(BaseModel):
    role: str
    content:  str
    tooltip: Optional[List[str]] = None

class Session(BaseModel):
    id: str
    messages: List[Message] = []
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_encoders = {
           datetime: lambda v: v.isoformat() if isinstance(v, datetime) else v
        }
        
    def getBotContent(self):
       messages = []
       for message in self.messages:
          print(f"Message {message}")
          messages.append({"role": message.role,"content": message.content })
       return messages 