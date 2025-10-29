from sentence_transformers import SentenceTransformer, util
import torch
from utils.config_loader import load_config, get_model_config


# ====================================
# Configuration
# ====================================
# Chemin vers ton modèle fine-tuné
config = load_config()
model_cfg = get_model_config(config)

# On récupère le chemin du modèle fine-tuné depuis le YAML
FINETUNED_MODEL_PATH = model_cfg.get(
    "finetuned_dir", 
    "models/fine_tuning/superbert_finetuned"  # valeur par défaut
)


# ====================================
# Chargement du modèle
# ====================================
def load_sbert_model(model_path=FINETUNED_MODEL_PATH):
    model = SentenceTransformer(model_path)
    return model

# ====================================
# Encodage du corpus
# ====================================
def encode_corpus(model, texts, batch_size=16):
    """
    Encode une liste de textes (articles, abstracts, etc.) en embeddings.
    """
    return model.encode(texts, convert_to_tensor=True, batch_size=batch_size, show_progress_bar=True)

# ====================================
# Recommandation d’articles similaires
# ====================================
def get_similar_articles_sbert(query_embedding, corpus_embeddings, top_k=15):
    """
    Calcule les top_k articles les plus similaires à une requête.
    Retourne les indices et les scores.
    """
    cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
    top_results = torch.topk(cos_scores, k=top_k)
    indices = top_results.indices.cpu().numpy()
    scores = top_results.values.cpu().numpy()
    return indices, scores

def combine_embeddings_similarity(
    query_emb_patho,
    query_emb_tag,
    corpus_emb_patho,
    corpus_emb_tag,
    df,
    alpha=0.5,
    top_k=5
):
    """
    Combine les similarités pathologie et pathologie+tag pour générer un score final.
    alpha contrôle l’importance de la similarité pathologique par rapport à la similarité tag.
    """
    cos_patho = util.cos_sim(query_emb_patho, corpus_emb_patho)[0]
    cos_tag = util.cos_sim(query_emb_tag, corpus_emb_tag)[0]
    combined = alpha * cos_patho + (1 - alpha) * cos_tag

    top_results = torch.topk(combined, k=top_k)
    indices = top_results.indices.tolist()
    scores = top_results.values.tolist()

    results = df.iloc[indices].copy()
    results["similarity_score"] = [float(s) for s in scores]
    return results[["pathologies[0]", "tags_detected", "title", "similarity_score"]]



