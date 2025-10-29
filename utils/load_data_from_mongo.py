# ======================================================
# load_data_from_mongo.py
# ======================================================
"""
This module handles the loading of scraped articles from a MongoDB collection
and prepares them for text processing or model training.

Main components:
----------------
1. **list_to_string(lst)**:
   - Converts a list of strings into a single lowercase string.
   - Replaces spaces with underscores for normalization.

2. **load_articles_from_mongo(uri, db_name, collection_name)**:
   - Connects to MongoDB and retrieves all articles.
   - Cleans and normalizes key fields (title, abstract, pathologies, tags).
   - Builds a combined "hybrid text" column aggregating all textual data.

Returns:
    pandas.DataFrame: A structured DataFrame containing preprocessed article data.
"""

from pymongo import MongoClient
import pandas as pd


# ======================================================
# LIST TO STRING HELPER
# ======================================================
def list_to_string(lst):
    """
    Convert a list of strings into a single normalized lowercase string.
    Underscores replace spaces to ensure text consistency.

    Example:
        ["Chronic Kidney Disease", "Hypertension"] 
        → "chronic_kidney_disease hypertension"
    """
    return " ".join([str(x).lower().replace(" ", "_") for x in lst]) if isinstance(lst, list) else ""


# ======================================================
# LOAD ARTICLES FROM MONGODB
# ======================================================
def load_articles_from_mongo(uri, db_name, collection_name):
    """
    Load and preprocess all articles stored in a MongoDB collection.

    Args:
        uri (str): MongoDB connection URI.
        db_name (str): Database name.
        collection_name (str): Collection containing article data.

    Returns:
        pandas.DataFrame: DataFrame containing normalized and combined article text.
    """
    client = MongoClient(uri)
    collection = client[db_name][collection_name]
    articles = list(collection.find())
    df = pd.DataFrame(articles)

    # Normalize and fill missing text fields
    df["title"] = df.get("title", "").fillna("")
    df["abstract"] = df.get("abstract", "").fillna("")
    df["pathologies_str"] = df.get("pathologies", "").apply(list_to_string)
    df["tags_str"] = df.get("tags", "").apply(list_to_string)

    # Build a combined hybrid text (title + abstract + pathology + tags)
    df["hybrid_text"] = (
        df["title"].str.lower() + " " +
        df["abstract"].str.lower() + " " +
        df["pathologies_str"] + " " +
        df["tags_str"]
    )

    return df
