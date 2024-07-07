from pymongo import MongoClient

class MongoDB:
    def __init__(self, uri):
        self.client = MongoClient(uri)
        self.db = self.client['codex']

    def get_db(self):
        return self.db

# Substitua a URI abaixo com sua string de conexão
mongo_uri = 'mongodb://admin:adminadmin@82.197.92.146:27017/'
mongo_connection = MongoDB(mongo_uri)

def get_database():
    return mongo_connection.get_db()