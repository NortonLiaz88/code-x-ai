# main.py
from fastapi import FastAPI
import logging
import os
from src.ui.routes.chat import router
from src.infra.persistance.mongo import get_database

# Only the CodeX API calls this service, and never from a browser: there are
# no CORS headers. The docs pages are for a developer's machine.
SHOW_DOCS = os.environ.get("TUTOR_DOCS") == "on"

app = FastAPI(
    docs_url="/docs" if SHOW_DOCS else None,
    redoc_url=None,
    openapi_url="/openapi.json" if SHOW_DOCS else None,
)
app.include_router(router)

@app.on_event("startup")
async def on_start_up():
    get_database()
    logging.info('Application started')
