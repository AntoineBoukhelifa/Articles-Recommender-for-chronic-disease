# main.py
import os
import logging
from datetime import datetime
from pymongo import MongoClient, errors
from utils.config_loader import load_config, get_mongo_config, get_scraping_config, get_logging_config
from scrapping import pubmed_client

# ======================================================
# CHARGEMENT DE LA CONFIGURATION GLOBALE
# ======================================================
config = load_config()
mongo_cfg = get_mongo_config(config)
scraping_cfg = get_scraping_config(config)
logging_cfg = get_logging_config(config)

# ======================================================
# CONFIGURATION DU LOGGING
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

logging.info("🚀 Lancement du scraping")
logging.info(f"Sources activées : {scraping_cfg.get('source', 'pubmed')}")

# ======================================================
# CONNEXION MONGODB
# ======================================================
client = MongoClient(mongo_cfg["uri"])
db = client[mongo_cfg["db_name"]]
collection = db[mongo_cfg["collection_name"]]
collection.create_index("doi", unique=True, sparse=True)

# ======================================================
# SCRAPING PAR SOURCE
# ======================================================
batch_size = scraping_cfg.get("batch_size", 50)
total_inserted = 0
recap = {}

# --- PUBMED ---
if "pubmed" in scraping_cfg.get("source", ["pubmed"]):
    logging.info("📡 Démarrage du scraping PubMed...")
    for maladie, articles in zip(scraping_cfg["keywords"], pubmed_client.search(scraping_cfg)):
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
                logging.info(f"⚠️ {dup_count} doublons ignorés, {success_count} insérés pour {maladie}.")
        total_inserted += inserted
        recap[f"pubmed::{maladie}"] = inserted
        logging.info(f"✅ PubMed {maladie} ➤ {inserted} articles insérés.")

# ======================================================
# RÉCAPITULATIF FINAL
# ======================================================
logging.info("=== Récapitulatif final par pathologie ===")
for maladie, count in recap.items():
    logging.info(f"{maladie} ➤ {count} articles insérés")

logging.info(f"🎯 Total général inséré : {total_inserted}")
print(f"\n🎯 Total général inséré : {total_inserted}")


