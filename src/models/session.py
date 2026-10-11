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