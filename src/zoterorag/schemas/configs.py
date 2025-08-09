"""
This module contains the configuration for the RAG system.
"""

from datetime import datetime

from pydantic import BaseModel


class RAGConfig(BaseModel):
    chunk_size: int = 500
    chunk_overlap: int = 2
    faiss_index_path: str = "faiss_index"
    embedding_model: str = "all-MiniLM-L6-v2"


class ZoteroSettings(BaseModel):
    zotero_data_path: str
    pdf_folder: str
    batch_size: int
    last_processed_time: datetime | None = None


class MongoDBConfig(BaseModel):
    uri: str = "mongodb://localhost:27017"
    db_name: str = "zoterorag"
    collection_name: str = "documents"


class OllamaConfig(BaseModel):
    host: str = "http://localhost:11434"
    model: str = "gemma:2b-it"
    timeout: int = 60
    max_retries: int = 2


class AppConfig(BaseModel):
    log_level: str = "INFO"
    environment: str = "development"
