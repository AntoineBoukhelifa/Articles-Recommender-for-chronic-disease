from pymongo import MongoClient
import pandas as pd

def list_to_string(lst):
    """
    Transforme une liste de chaînes en une seule chaîne (avec underscore pour les espaces).
    """
    return " ".join([str(x).lower().replace(" ", "_") for x in lst]) if isinstance(lst, list) else ""

def load_articles_from_mongo(uri, db_name, collection_name):
    client = MongoClient(uri)
    collection = client[db_name][collection_name]
    articles = list(collection.find())
    df = pd.DataFrame(articles)

    # Normalisation et remplissage des champs
    df["title"] = df.get("title", "").fillna("")
    df["abstract"] = df.get("abstract", "").fillna("")
    df["pathologies_str"] = df.get("pathologies", "").apply(list_to_string)
    df["tags_str"] = df.get("tags", "").apply(list_to_string)

    # Texte hybride combiné
    df["hybrid_text"] = (
        df["title"].str.lower() + " " +
        df["abstract"].str.lower() + " " +
        df["pathologies_str"] + " " +
        df["tags_str"]
    )

    return df



