# ======================================================
# pubmed_client.py
# ======================================================
"""
This module handles all interactions with the PubMed API using Biopython’s `Entrez` interface.
It performs searches, retrieves detailed metadata for each article, and formats the results
for direct MongoDB insertion.

Main components:
----------------
1. **Configuration loading**:
   - Loads scraping parameters (API key, email, search years, keywords) from the YAML configuration file.
   - Initializes the Entrez client accordingly.

2. **Logging system**:
   - Configures a dedicated logger for PubMed scraping.
   - Logs every query, result count, and potential errors.

3. **Core functions**:
   - `search_articles(params)`: Iterates through all diseases (keywords) and queries PubMed.
       - Uses `Entrez.esearch` to fetch PubMed IDs.
       - Calls `fetch_article_details()` to retrieve metadata for each article batch.
   - `fetch_article_details(pubmed_ids, disease, params)`: 
       - Uses `Entrez.efetch` to download and parse article details (title, abstract, DOI, authors, publication date, etc.).
       - Adds automatic tagging with `detect_tags()` and metadata enrichment (disease category, language, etc.).
"""

from Bio import Entrez
from utils.helpers import build_pubmed_query, detect_tags
import time
import logging
from utils.config_loader import load_config, get_scraping_config
import os

# ======================================================
# LOAD CONFIGURATION
# ======================================================
config = load_config()
scraping_cfg = get_scraping_config(config)

# Configure Entrez with credentials from YAML
Entrez.email = scraping_cfg.get("email")
Entrez.api_key = scraping_cfg.get("api_key")

logger = logging.getLogger("pubmed")


def get_logger():
    """Configure and return a dedicated logger for the PubMed module (created on demand)."""
    os.makedirs("logs", exist_ok=True)
    logger = logging.getLogger("pubmed")
    if not logger.handlers:
        file_handler = logging.FileHandler("logs/pubmed.log")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.setLevel(logging.INFO)
    return logger


# ======================================================
# MAIN SEARCH FUNCTION
# ======================================================
def search_articles(params):
    """
    Perform a PubMed search for each disease keyword defined in the parameters.
    Yields a list of articles (as dictionaries) for each pathology.
    """
    for disease in params["keywords"]:
        try:
            query = build_pubmed_query(
                disease,
                params["start_year"],
                params["end_year"]
            )
            logger.info(f"Query for {disease}: {query}")

            handle = Entrez.esearch(
                db="pubmed",
                term=query,
                retmax=params["max_per_disease"],
                sort="relevance"
            )
            record = Entrez.read(handle)
            handle.close()

            ids = record.get("IdList", [])
            logger.info(f"{disease}: {len(ids)} articles found")

            if ids:
                yield fetch_article_details(ids, disease, params)
            else:
                yield []
            time.sleep(0.5)

        except Exception as e:
            logger.warning(f"PubMed error for {disease}: {e}")
            yield []


# ======================================================
# ARTICLE DETAILS RETRIEVAL
# ======================================================
def fetch_article_details(pubmed_ids, disease, params, batch_size=100):
    """
    Retrieve detailed metadata for each PubMed article.
    Splits the list of IDs into batches to comply with API limits.
    """
    articles = []
    for start in range(0, len(pubmed_ids), batch_size):
        batch_ids = pubmed_ids[start:start + batch_size]
        try:
            handle = Entrez.efetch(
                db="pubmed",
                id=",".join(batch_ids),
                rettype="xml",
                retmode="xml"
            )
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

                    authors = [
                        f"{a.get('ForeName', '')} {a.get('LastName', '')}".strip()
                        for a in article_data.get("AuthorList", [])
                    ]

                    pub_date = (
                        article_data.get("Journal", {})
                        .get("JournalIssue", {})
                        .get("PubDate", {})
                    )
                    year = pub_date.get("Year", "2023")
                    month = pub_date.get("Month", "01")
                    day = pub_date.get("Day", "01")
                    publication_date = f"{year}-{month.zfill(2)}-{day.zfill(2)}"

                    article = {
                        "doi": doi,
                        "title": title,
                        "abstract": abstract,
                        "pathologies": [disease.lower()],
                        "disease_category": params["category_mapping"].get(disease, "unknown"),
                        "tags": detect_tags(title, abstract),
                        "source": "pubmed",
                        "authors": authors,
                        "publication_date": publication_date,
                        "lang": "eng",
                    }
                    articles.append(article)

                except Exception as e:
                    logger.warning(f"Error parsing article: {e}")

        except Exception as e:
            logger.warning(f"Batch error for {batch_ids}: {e}")

        time.sleep(0.5)

    return articles
