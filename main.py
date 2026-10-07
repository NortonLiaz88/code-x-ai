# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import logging
from src.ui.routes.chat import router
from src.infra.persistance.mongo import get_database

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    expose_headers=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)

@app.on_event("startup")
async def on_start_up():
    get_database()
    logging.info('Application started')
