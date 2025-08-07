import logging
import os
import sqlite3
from datetime import datetime

from pymongo import MongoClient

from zoterorag.schemas.configs import ZoteroSettings
from zoterorag.schemas.zotero import ZoteroDocument

logger = logging.getLogger(__name__)


def update_zotero_library(config: ZoteroSettings, mongo_client: MongoClient):
    """
    Update the Zotero library.
    """
    logger.info(f"Updating Zotero library with config: {config}")
    try:
        new_documents = fetch_documents(config.zotero_data_path, datetime.now())
        for document in new_documents:
            if document.type == "pdf":
                pdf_path = os.path.join(config.pdf_folder, document.key + ".pdf")
                extracted_text = extract_text(pdf_path, document.key)
                if extracted_text:
                    logger.info(f"Successfully extracted text from {document.title}")
                    document.extracted_text = extracted_text
                    mongo_client.insert_document(document.model_dump())
                else:
                    logger.warning(f"Failed to extract text from {document.title}")

        # Update last processed time if documents were found
        if new_documents:
            config.last_processed_time = datetime.now()
            logger.info(f"Updated last processed time to: {config.last_processed_time}")

    except Exception as e:
        logger.error(f"Error updating Zotero library: {e}")
        return f"Error updating Zotero library: {e}"
    logger.info(f"Updated Zotero library with {len(new_documents)} new documents")
    return f"Updated Zotero library with {len(new_documents)} new documents"


def fetch_documents(
    zotero_data_path: str, last_processed_time: datetime | None = None
) -> list[ZoteroDocument]:
    """
    Fetch new documents from the Zotero library since last processed time.
    """
    documents = []
    sqlite_path = os.path.join(zotero_data_path, "zotero.sqlite")

    if not os.path.exists(sqlite_path):
        logger.error(f"Zotero database not found at {sqlite_path}")
        return documents

    try:
        conn = sqlite3.connect(sqlite_path)
        cursor = conn.cursor()

        # Query to get items with their metadata, filtered by date if last_processed_time is provided
        if last_processed_time:
            query = """
            SELECT 
                i.itemID,
                i.key,
                i.itemTypeID,
                i.dateAdded,
                i.dateModified,
                it.typeName,
                f.path,
                f.contentType
            FROM items i
            LEFT JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
            LEFT JOIN itemAttachments ia ON i.itemID = ia.parentItemID
            LEFT JOIN itemAttachments ia2 ON ia.itemID = ia2.itemID
            LEFT JOIN files f ON ia2.itemID = f.itemID
            WHERE i.itemID NOT IN (
                SELECT itemID FROM deletedItems
            )
            AND i.dateAdded > ?
            ORDER BY i.dateAdded DESC
            """
            cursor.execute(query, (last_processed_time.isoformat(),))
        else:
            query = """
            SELECT 
                i.itemID,
                i.key,
                i.itemTypeID,
                i.dateAdded,
                i.dateModified,
                it.typeName,
                f.path,
                f.contentType
            FROM items i
            LEFT JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
            LEFT JOIN itemAttachments ia ON i.itemID = ia.parentItemID
            LEFT JOIN itemAttachments ia2 ON ia.itemID = ia2.itemID
            LEFT JOIN files f ON ia2.itemID = f.itemID
            WHERE i.itemID NOT IN (
                SELECT itemID FROM deletedItems
            )
            ORDER BY i.dateAdded DESC
            """
            cursor.execute(query)

        rows = cursor.fetchall()

        for row in rows:
            (
                item_id,
                key,
                item_type_id,
                date_added,
                date_modified,
                type_name,
                file_path,
                content_type,
            ) = row

            # Get title
            cursor.execute(
                """
                SELECT value FROM itemData 
                WHERE itemID = ? AND fieldID = (
                    SELECT fieldID FROM fields WHERE fieldName = 'title'
                )
            """,
                (item_id,),
            )
            title_result = cursor.fetchone()
            title = title_result[0] if title_result else "Untitled"

            # Get abstract
            cursor.execute(
                """
                SELECT value FROM itemData 
                WHERE itemID = ? AND fieldID = (
                    SELECT fieldID FROM fields WHERE fieldName = 'abstractNote'
                )
            """,
                (item_id,),
            )
            abstract_result = cursor.fetchone()
            abstract = abstract_result[0] if abstract_result else None

            # Get URL
            cursor.execute(
                """
                SELECT value FROM itemData 
                WHERE itemID = ? AND fieldID = (
                    SELECT fieldID FROM fields WHERE fieldName = 'url'
                )
            """,
                (item_id,),
            )
            url_result = cursor.fetchone()
            url = url_result[0] if url_result else None

            # Get authors
            cursor.execute(
                """
                SELECT value FROM itemData 
                WHERE itemID = ? AND fieldID = (
                    SELECT fieldID FROM fields WHERE fieldName = 'firstName' OR fieldName = 'lastName'
                )
            """,
                (item_id,),
            )
            authors_result = cursor.fetchall()
            authors = (
                [author[0] for author in authors_result] if authors_result else None
            )

            # Get tags
            cursor.execute(
                """
                SELECT name FROM tags t
                JOIN itemTags it ON t.tagID = it.tagID
                WHERE it.itemID = ?
            """,
                (item_id,),
            )
            tags_result = cursor.fetchall()
            tags = [tag[0] for tag in tags_result] if tags_result else None

            # Get notes
            cursor.execute(
                """
                SELECT text FROM itemNotes 
                WHERE itemID = ?
            """,
                (item_id,),
            )
            notes_result = cursor.fetchone()
            notes = notes_result[0] if notes_result else None

            # Determine document type
            doc_type = "pdf" if content_type == "application/pdf" else "other"

            # Convert timestamps
            date_added_dt = (
                datetime.fromisoformat(date_added.replace("Z", "+00:00"))
                if date_added
                else datetime.now()
            )
            date_modified_dt = (
                datetime.fromisoformat(date_modified.replace("Z", "+00:00"))
                if date_modified
                else datetime.now()
            )

            document = ZoteroDocument(
                key=key,
                title=title,
                type=doc_type,
                date_added=date_added_dt,
                date_modified=date_modified_dt,
                item_type=type_name,
                url=url,
                abstract=abstract,
                authors=authors,
                tags=tags,
                notes=notes,
                file_path=file_path,
            )

            documents.append(document)

        conn.close()
        logger.info(f"Fetched {len(documents)} new documents from Zotero database")

    except BaseException as e:
        logger.error(f"Error fetching documents from Zotero database: {e}")
        if "conn" in locals():
            conn.close()

    return documents


def extract_text(pdf_path: str) -> str:
    """
    Extract the text from the PDF file using multiple methods for better results.
    """

    if not os.path.exists(pdf_path):
        error_msg = f"PDF file not found: {pdf_path}"
        logger.error(error_msg)
        return None

    # Try PyMuPDF first (better text extraction)
    try:
        import fitz  # PyMuPDF

        text = _extract_with_pymupdf(pdf_path)
        if text.strip():
            logger.info(f"Successfully extracted text using PyMuPDF from {pdf_path}")
            return text
    except ImportError:
        logger.warning("PyMuPDF not available, trying alternative methods")
    except Exception as e:
        logger.warning(f"PyMuPDF extraction failed: {e}")

    # Try PyPDF as fallback
    try:
        import pypdf

        text = _extract_with_pypdf(pdf_path)
        if text.strip():
            logger.info(f"Successfully extracted text using PyPDF from {pdf_path}")
            return text
    except ImportError:
        logger.warning("PyPDF not available")
    except Exception as e:
        logger.warning(f"PyPDF extraction failed: {e}")

    # If all methods fail
    error_msg = "All PDF extraction methods failed"
    logger.error(f"{error_msg} for {pdf_path}")
    return None


def _extract_with_pymupdf(pdf_path: str) -> str:
    """
    Extract text using PyMuPDF (fitz).
    """
    import fitz

    doc = fitz.open(pdf_path)
    text_parts = []
    page_count = len(doc)

    for page_num in range(page_count):
        page = doc.load_page(page_num)

        # Try to get text with layout preservation
        text = page.get_text("text")
        if not text.strip():
            # Fallback to raw text extraction
            text = page.get_text("raw")

        if text.strip():
            text_parts.append(f"--- Page {page_num + 1} ---\n{text.strip()}\n")

    doc.close()

    full_text = "\n".join(text_parts)
    return full_text


def _extract_with_pypdf(pdf_path: str) -> str:
    """
    Extract text using PyPDF.
    """
    import pypdf

    with open(pdf_path, "rb") as file:
        reader = pypdf.PdfReader(file)
        text_parts = []

        for page_num, page in enumerate(reader.pages):
            try:
                text = page.extract_text()
                if text.strip():
                    text_parts.append(f"--- Page {page_num + 1} ---\n{text.strip()}\n")
            except Exception as e:
                logger.warning(f"Failed to extract text from page {page_num + 1}: {e}")
                continue

    full_text = "\n".join(text_parts)
    return full_text
