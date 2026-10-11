import os

from pymongo import MongoClient

class MongoDB:
    def __init__(self, uri):
        self.client = MongoClient(uri)
        self.db = self.client['codex']

    def get_db(self):
        return self.db

mongo_uri = os.environ['MONGO_URL']
mongo_connection = MongoDB(mongo_uri)

def get_database():
    return mongo_connection.get_db()