from Bio import Entrez
from utils.helpers import construire_requete_pubmed, detecter_tags
import time
import logging
from utils.config_loader import load_config, get_scraping_config
import os
import logging

# Charger la configuration
config = load_config()
scraping_cfg = get_scraping_config(config)

# Configurer Entrez avec les infos du YAML
Entrez.email = scraping_cfg.get("email")
Entrez.api_key = scraping_cfg.get("api_key")

logger = logging.getLogger("pubmed")

def get_logger():
    """Configure un logger pour le module PubMed (créé à la demande)."""
    os.makedirs("logs", exist_ok=True)
    logger = logging.getLogger("pubmed")
    if not logger.handlers:
        file_handler = logging.FileHandler("logs/pubmed.log")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.setLevel(logging.INFO)
    return logger


def search(params):
    for maladie in params["keywords"]:
        try:
            query = construire_requete_pubmed(
                maladie,
                params["start_year"],
                params["end_year"]
            )
            logger.info(f"Requête pour {maladie} : {query}")
            handle = Entrez.esearch(db="pubmed", term=query, retmax=params["max_per_disease"], sort="relevance")
            record = Entrez.read(handle)
            handle.close()
            ids = record.get("IdList", [])
            logger.info(f"{maladie}: {len(ids)} articles trouvés")
            if ids:
                yield recuperer_details(ids, maladie, params)
            else:
                yield []
            time.sleep(0.5)
        except Exception as e:
            logger.warning(f"Erreur PubMed pour {maladie} : {e}")
            yield []

def recuperer_details(pubmed_ids, maladie, params, batch_size=100):
    articles = []
    for start in range(0, len(pubmed_ids), batch_size):
        batch_ids = pubmed_ids[start:start + batch_size]
        try:
            handle = Entrez.efetch(db="pubmed", id=",".join(batch_ids), rettype="xml", retmode="xml")
            records = Entrez.read(handle)
            handle.close()
            for record in records["PubmedArticle"]:
                try:
                    article_data = record["MedlineCitation"]["Article"]
                    title = article_data.get("ArticleTitle", "")
                    abstract = article_data.get("Abstract", {}).get("AbstractText", [""])[0]
                    doi = None
                    for id_elem in article_data.get("ELocationID", []):
                        if id_elem.attributes.get("EIdType") == "doi":
                            doi = str(id_elem)
                            break
                    if not doi:
                        continue
                    authors = [f"{a.get('ForeName', '')} {a.get('LastName', '')}".strip()
                               for a in article_data.get("AuthorList", [])]
                    pub_date = article_data.get("Journal", {}).get("JournalIssue", {}).get("PubDate", {})
                    year = pub_date.get("Year", "2023")
                    month = pub_date.get("Month", "01")
                    day = pub_date.get("Day", "01")
                    publication_date = f"{year}-{month.zfill(2)}-{day.zfill(2)}"

                    article = {
                        "doi": doi,
                        "title": title,
                        "abstract": abstract,
                        "pathologies": [maladie.lower()],
                        "disease_category": params["category_mapping"].get(maladie, "unknown"),
                        "tags": detecter_tags(title, abstract),
                        "source": "pubmed",
                        "authors": authors,
                        "publication_date": publication_date,
                        "lang": "eng"
                    }
                    articles.append(article)
                except Exception as e:
                    logger.warning(f"Erreur parsing article: {e}")
        except Exception as e:
            logger.warning(f"Erreur batch {batch_ids}: {e}")
        time.sleep(0.5)
    return articles

