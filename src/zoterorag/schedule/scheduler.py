from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from zoterorag.db.mongo import MongoClient
from zoterorag.schedule.faiss import process_documents_to_faiss
from zoterorag.schedule.zotero import update_zotero_library
from zoterorag.schemas.configs import MongoDBConfig, ZoteroSettings


def create_scheduler(
    zotero_config: ZoteroSettings, mongodb_config: MongoDBConfig
) -> BackgroundScheduler:
    """
    Create and configure the scheduler with the provided configuration.

    Args:
        zotero_config: Zotero configuration settings
        mongodb_config: MongoDB configuration settings

    Returns:
        Configured BackgroundScheduler instance
    """
    scheduler = BackgroundScheduler()

    # Create MongoDB client for the scheduler
    mongo_client = MongoClient(
        mongodb_config.uri, mongodb_config.db_name, mongodb_config.collection_name
    )

    # Schedule Zotero library updates - every Monday at 00:00
    scheduler.add_job(
        update_zotero_library,
        trigger=CronTrigger(day_of_week="mon", hour=0, minute=0),
        id="weekly_zotero_update",
        replace_existing=True,
        name="Weekly Zotero Update",
        description="Update Zotero library every week",
        args=[zotero_config, mongo_client],
    )

    # Schedule FAISS processing - every Monday at 12:00
    # We need to create a wrapper function since process_documents_to_faiss needs RAGConfig
    def process_documents_wrapper(mongo_client: MongoClient):
        from zoterorag.utils.config import load_config
        configs = load_config("config/config.toml")
        process_documents_to_faiss(configs["rag"], mongo_client)

    scheduler.add_job(
        process_documents_wrapper,
        trigger=CronTrigger(day_of_week="mon", hour=12, minute=0),
        id="weekly_process_documents_to_faiss",
        replace_existing=True,
        name="Weekly Process Documents to FAISS",
        description="Process documents to FAISS every week",
        args=[mongo_client],
    )

    return scheduler
