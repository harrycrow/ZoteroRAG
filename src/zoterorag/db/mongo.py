from collections.abc import Generator
from datetime import datetime

import pymongo

from zoterorag.schemas.zotero import ZoteroDocument


class MongoClient:
    def __init__(self, uri: str, db_name: str, collection_name: str):
        self.client = pymongo.MongoClient(uri)
        self.db = self.client[db_name]
        self.collection = self.db[collection_name]

    def insert_document(self, document: dict):
        self.collection.insert_one(document)

    def get_document(self, document_id: str):
        return self.collection.find_one({"_id": document_id})

    def get_all_documents(self):
        return self.collection.find().to_list(length=None)

    def get_new_documents(
        self, last_processed_time: datetime | None = None
    ) -> Generator[ZoteroDocument, None, None]:
        """
        Get new documents from MongoDB since last processed time.

        Args:
            last_processed_time: Optional datetime to filter documents added after this time

        Yields:
            ZoteroDocument objects containing document metadata and extracted text
        """
        try:
            query_filter = {}
            if last_processed_time:
                query_filter["date_added"] = {"$gt": last_processed_time}

            cursor = self.collection.find(query_filter).sort("date_added", -1)
            for doc in cursor:
                try:
                    zotero_doc = ZoteroDocument(
                        key=doc.get("key", ""),
                        title=doc.get("title", "Untitled"),
                        type=doc.get("type", "unknown"),
                        date_added=doc.get("date_added", datetime.now()),
                        date_modified=doc.get("date_modified", datetime.now()),
                        item_type=doc.get("item_type", "unknown"),
                        url=doc.get("url"),
                        abstract=doc.get("abstract"),
                        authors=doc.get("authors"),
                        tags=doc.get("tags"),
                        notes=doc.get("notes"),
                        file_path=doc.get("file_path"),
                        extracted_text=doc.get("extracted_text"),
                    )
                    yield zotero_doc
                except Exception as e:
                    print(f"Error processing document {doc.get('key', 'unknown')}: {e}")
                    continue
        except Exception as e:
            print(f"Error getting new documents from MongoDB: {e}")

    def close(self):
        """Close the MongoDB connection."""
        self.client.close()
