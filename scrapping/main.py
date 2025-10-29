# ======================================================
# main.py
# ======================================================
"""
This script orchestrates the full pipeline for scraping and storing medical research articles.
It loads configuration settings (MongoDB, scraping sources, logging), connects to MongoDB,
and performs article retrieval from various sources (e.g., PubMed).

Main components:
----------------
1. **Configuration loading**:
   - Loads global, MongoDB, scraping, and logging settings from a YAML or JSON config file.
2. **Logging setup**:
   - Creates a log file and displays progress both in the console and in a log file.
3. **MongoDB connection**:
   - Connects to the database, ensures a unique index on the `doi` field to prevent duplicates.
4. **Scraping loop**:
   - Iterates through all configured sources and diseases (keywords),
     calling each client (e.g., `pubmed_client.search()`).
   - Inserts data into MongoDB in batches while ignoring duplicate entries.
5. **Summary report**:
   - Displays a summary of inserted articles per pathology and the global total.

Author: (Antoine Boukhelifa)
# Date: 2025-11
"""

import os
import logging
from datetime import datetime
from pymongo import MongoClient, errors
from utils.config_loader import (
    load_config,
    get_mongo_config,
    get_scraping_config,
    get_logging_config
)
from scrapping import pubmed_client

# ======================================================
# LOAD GLOBAL CONFIGURATION
# ======================================================
config = load_config()
mongo_cfg = get_mongo_config(config)
scraping_cfg = get_scraping_config(config)
logging_cfg = get_logging_config(config)

# ======================================================
# LOGGING CONFIGURATION
# ======================================================
os.makedirs(logging_cfg.get("log_dir", "logs"), exist_ok=True)
log_filename = os.path.join(
    logging_cfg.get("log_dir", "logs"),
    logging_cfg.get("file_name", f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
)

logging.basicConfig(
    filename=log_filename,
    level=getattr(logging, logging_cfg.get("level", "INFO")),
    format="%(asctime)s - %(levelname)s - %(message)s"
)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
logging.getLogger().addHandler(console_handler)

logging.info("🚀 Starting scraping process")
logging.info(f"Enabled sources: {scraping_cfg.get('source', 'pubmed')}")

# ======================================================
# MONGODB CONNECTION
# ======================================================
client = MongoClient(mongo_cfg["uri"])
db = client[mongo_cfg["db_name"]]
collection = db[mongo_cfg["collection_name"]]
collection.create_index("doi", unique=True, sparse=True)

# ======================================================
# SCRAPING BY SOURCE
# ======================================================
batch_size = scraping_cfg.get("batch_size", 50)
total_inserted = 0
recap = {}

# --- PUBMED ---
if "pubmed" in scraping_cfg.get("source", ["pubmed"]):
    logging.info("📡 Starting PubMed scraping...")
    for disease, articles in zip(scraping_cfg["keywords"], pubmed_client.search(scraping_cfg)):
        inserted = 0
        batch = [doc for doc in articles if doc.get("doi")]
        for i in range(0, len(batch), batch_size):
            sub_batch = batch[i:i + batch_size]
            if not sub_batch:
                continue
            try:
                collection.insert_many(sub_batch, ordered=False)
                inserted += len(sub_batch)
            except errors.BulkWriteError as bwe:
                dup_count = sum(1 for e in bwe.details["writeErrors"] if e.get("code") == 11000)
                success_count = len(sub_batch) - dup_count
                inserted += success_count
                logging.info(f"⚠️ {dup_count} duplicates ignored, {success_count} inserted for {disease}.")
        total_inserted += inserted
        recap[f"pubmed::{disease}"] = inserted
        logging.info(f"✅ PubMed {disease} ➤ {inserted} articles inserted.")

# ======================================================
# FINAL SUMMARY
# ======================================================
logging.info("=== Final summary by pathology ===")
for disease, count in recap.items():
    logging.info(f"{disease} ➤ {count} articles inserted")

logging.info(f"🎯 Total articles inserted: {total_inserted}")
print(f"\n🎯 Total articles inserted: {total_inserted}")


