# ======================================================
# model_bert.py
# ======================================================
"""
This module defines the main recommendation pipeline using a fine-tuned
Sentence-BERT (SBERT) model. It retrieves medical articles from MongoDB,
encodes them with SBERT, and generates weighted recommendations based on
both pathology and tag similarity.

Main components:
----------------
1. **get_weighted_recommendations(alpha, top_k)**:
   - Loads configuration parameters (MongoDB, model paths).
   - Loads and prepares article data.
   - Encodes pathology-based and tag-enhanced texts.
   - Combines both embedding similarities using a weighted approach.
   - Returns top recommendations for a randomly selected test article.

Dependencies:
-------------
- load_articles_from_mongo : Loads and normalizes MongoDB data.
- build_texts              : Generates text fields for patho and patho+tags.
- load_sbert_model         : Loads a fine-tuned SBERT model.
- encode_corpus            : Encodes a corpus of texts into embeddings.
- combine_embeddings_similarity : Combines and ranks recommendations.
"""

from load_data_from_mongo import load_articles_from_mongo
from recommendation_sbert import load_sbert_model, encode_corpus, combine_embeddings_similarity
from sklearn.model_selection import train_test_split
from utils.helpers import detect_tags, build_texts
from sentence_transformers import util
import torch
import pandas as pd
from utils.config_loader import load_config, get_mongo_config, get_model_config


# ======================================================
# 🚀 MAIN RECOMMENDATION PIPELINE
# ======================================================
def get_weighted_recommendations(alpha: float = 0.7, top_k: int = 5):
    """
    Generate weighted (pathology + tag) recommendations for a random test article.

    Args:
        alpha (float): Weight between pathology-only and pathology+tags embeddings.
                       Example: alpha=0.7 means 70% weight on pathology similarity.
        top_k (int): Number of top recommendations to return.

    Returns:
        dict: A dictionary containing:
            - test_article: The randomly selected article
            - recommendations: A list of recommended articles with similarity scores
    """
    # 1️⃣ Load configuration
    config = load_config()
    mongo_cfg = get_mongo_config(config)
    model_cfg = get_model_config(config)

    uri = mongo_cfg["uri"]
    db_name = mongo_cfg["db_name"]
    collection_name = mongo_cfg["collection_name"]
    model_path = model_cfg["finetuned_dir"]

    # 2️⃣ Load articles from MongoDB
    df = load_articles_from_mongo(uri, db_name, collection_name)
    df = build_texts(df)

    # 3️⃣ Split dataset into train/test
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # 4️⃣ Load fine-tuned SBERT model
    model = load_sbert_model(model_path)

    # 5️⃣ Encode corpus (pathology-only and pathology+tags)
    train_embeddings_patho = encode_corpus(model, train_df["text_patho"].tolist())
    train_embeddings_tag = encode_corpus(model, train_df["text_patho_tag"].tolist())

    # 6️⃣ Select a sample test article
    example_index = 1
    test_article = test_df.iloc[example_index]

    # 7️⃣ Build query texts
    query_text_patho = f"{test_article['pathologies[0]']} {test_article['title']} {test_article['abstract']}"
    query_text_tag = f"{test_article['pathologies[0]']} {' '.join(test_article['tags_detected'])} {test_article['title']} {test_article['abstract']}"

    # 8️⃣ Encode query texts
    query_emb_patho = model.encode(query_text_patho, convert_to_tensor=True)
    query_emb_tag = model.encode(query_text_tag, convert_to_tensor=True)

    # 9️⃣ Compute weighted recommendations
    results = combine_embeddings_similarity(
        query_emb_patho=query_emb_patho,
        query_emb_tag=query_emb_tag,
        corpus_emb_patho=train_embeddings_patho,
        corpus_emb_tag=train_embeddings_tag,
        df=train_df,
        alpha=alpha,
        top_k=top_k
    )

    # 🔟 Return results
    return {
        "test_article": {
            "title": test_article["title"],
            "pathology": test_article["pathologies[0]"],
            "tags": test_article["tags_detected"],
            "abstract": test_article["abstract"]
        },
        "recommendations": results
    }

