from datetime import datetime

from pydantic import BaseModel


class ZoteroDocument(BaseModel):
    key: str
    title: str
    type: str  # "pdf", "note", "attachment", etc.
    date_added: datetime
    date_modified: datetime
    item_type: str  # "journalArticle", "book", "thesis", etc.
    url: str | None = None
    abstract: str | None = None
    authors: list[str] | None = None
    tags: list[str] | None = None
    notes: str | None = None
    file_path: str | None = None
    extracted_text: str | None = None
