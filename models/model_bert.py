from load_data_from_mongo import load_articles_from_mongo
from recommendation_sbert import load_sbert_model, encode_corpus
from sklearn.model_selection import train_test_split
from utils.helpers import detecter_tags, build_texts
from sentence_transformers import util
import torch
import pandas as pd
from utils.config_loader import load_config, get_mongo_config, get_model_config
from recommendation_sbert import combine_embeddings_similarity



# ===============================================
# 🚀 PIPELINE PRINCIPAL
# ===============================================
def get_weighted_recommendations(alpha: float = 0.7, top_k: int = 5):
    """
    Fonction principale : renvoie les recommandations pondérées (pathologie + tag)
    pour un article de test tiré aléatoirement.
    """
    # Chargement de la configuration
    config = load_config()
    mongo_cfg = get_mongo_config(config)
    model_cfg = get_model_config(config)

    uri = mongo_cfg["uri"]
    db_name = mongo_cfg["db_name"]
    collection_name = mongo_cfg["collection_name"]
    model_path = model_cfg["finetuned_dir"]


    # 1️⃣ Chargement des données
    df = load_articles_from_mongo(uri, db_name, collection_name)
    df = build_texts(df)

    # 2️⃣ Split train/test
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # 3️⃣ Chargement du modèle fine-tuné
    model = load_sbert_model(model_path)

    # 4️⃣ Encodage du corpus (patho + patho+tag)
    train_embeddings_patho = encode_corpus(model, train_df["text_patho"].tolist())
    train_embeddings_tag = encode_corpus(model, train_df["text_patho_tag"].tolist())

    # 5️⃣ Sélection d'un article test
    example_index = 1
    test_article = test_df.iloc[example_index]

    # 6️⃣ Préparation des textes de requête
    query_text_patho = f"{test_article['pathologies[0]']} {test_article['title']} {test_article['abstract']}"
    query_text_tag = f"{test_article['pathologies[0]']} {' '.join(test_article['tags_detected'])} {test_article['title']} {test_article['abstract']}"

    # 7️⃣ Encodage des requêtes
    query_emb_patho = model.encode(query_text_patho, convert_to_tensor=True)
    query_emb_tag = model.encode(query_text_tag, convert_to_tensor=True)

    # 8️⃣ Calcul des recommandations pondérées
    results = combine_embeddings_similarity(
        query_emb_patho=query_emb_patho,
        query_emb_tag=query_emb_tag,
        corpus_emb_patho=train_embeddings_patho,
        corpus_emb_tag=train_embeddings_tag,
        df=train_df,
        alpha=alpha,
        top_k=top_k
    )

    # 9️⃣ Retour des résultats + article de test
    return {
        "test_article": {
            "title": test_article["title"],
            "pathology": test_article["pathologies[0]"],
            "tags": test_article["tags_detected"],
            "abstract": test_article["abstract"]
        },
        "recommendations": results
    }

