"""
This module contains the main API for the RAG system.

Copyright 2024 Igor Vorona

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import logging
import os

import gradio as gr
from fastapi import FastAPI, HTTPException

from zoterorag.db.mongo import MongoClient
from zoterorag.rag.qa import generate_answer
from zoterorag.rag.retriever import Retriever
from zoterorag.schedule.scheduler import create_scheduler
from zoterorag.schemas.requests import (
    AskRequest,
    AskResponse,
    LoadRequest,
    LoadResponse,
)
from zoterorag.ui.gradio import create_gradio_app
from zoterorag.utils.config import load_config

# Load configuration
config_path = os.getenv("CONFIG_PATH", "config/config.toml")
configs = load_config(config_path)

# Setup logging
logging.basicConfig(
    level=getattr(logging, configs["app"].log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="ZoteroRAG API", version="1.0.0")

# Initialize components
rag_config = configs["rag"]
mongodb_config = configs["mongodb"]
mongo_client = MongoClient(
    mongodb_config.uri, mongodb_config.db_name, mongodb_config.collection_name
)
retriever = Retriever(rag_config)

# Initialize scheduler
try:
    scheduler = create_scheduler(configs["zotero"], configs["mongodb"])
    scheduler.start()
    logger.info("Scheduler started successfully")
except Exception as e:
    logger.error(f"Failed to start scheduler: {e}")

# Mount Gradio UI
gradio_app = create_gradio_app()
app = gr.mount_gradio_app(app, gradio_app, path="/ui")

logger.info("Gradio UI mounted at /ui")


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    """
    Ask a question and get an answer based on the document collection.
    """
    try:
        # Get context from retriever
        context = retriever.get_context_for_query(request.query)

        # Generate answer using QA system
        answer = generate_answer(request.query, context)

        return AskResponse(answer=answer)
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}") from e


@app.post("/load", response_model=LoadResponse)
async def load(request: LoadRequest) -> LoadResponse:
    """
    Add a document to the MongoDB collection.
    """
    try:
        mongo_client.insert_document(request.document)
        return LoadResponse(message="Document loaded successfully")
    except Exception as e:
        logger.error(f"Error loading document: {e}")
        raise HTTPException(status_code=500, detail=f"Error loading document: {str(e)}") from e


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    """
    return {"status": "healthy", "service": "ZoteroRAG"}


@app.get("/stats")
async def get_stats():
    """
    Get statistics about the system.
    """
    try:
        stats = retriever.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting stats: {str(e)}") from e
