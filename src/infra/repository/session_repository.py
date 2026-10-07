from pymongo import MongoClient
from src.infra.persistance.mongo import get_database
import json

from src.models.session import Session

class SessionRepository:
    _db = get_database()
    _collection = _db['sessions']

    @classmethod
    def create_session(cls, session: Session):
        result = cls._collection.insert_one(session)
        # result = cls._collection.insert_one(session)

        return result.inserted_id

    @classmethod
    def get_session(cls, session_id: str):
        session_data = cls._collection.find_one({"id": session_id})
        if session_data:
            return Session(**session_data)
        else:
            return None

    @classmethod
    def update_session(cls, session_id: str, updates: dict):
        result =  cls._collection.update_one({"id": session_id}, {"$set": updates})
        return result.modified_count

    @classmethod
    def push_message(cls, session_id: str, message: dict):
        result = cls._collection.update_one(
            {"id": session_id},
            {"$push": {"messages": json.loads(message.json()) }}
        )
        return result

    @classmethod
    def delete_session(cls, session_id: str):
        result = cls._collection.delete_one({"id": session_id})
        return result.deleted_count
