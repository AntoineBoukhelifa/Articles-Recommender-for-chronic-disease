# ======================================================
# recommendation_sbert.py
# ======================================================
"""
This module provides all SBERT-based recommendation utilities, including:
- Model loading
- Corpus encoding
- Similarity computation between embeddings
- Weighted combination of similarity scores (pathology + tags)

Main components:
----------------
1. **load_sbert_model(model_path)**:
   Loads a fine-tuned Sentence-BERT model from the specified directory.

2. **encode_corpus(model, texts, batch_size)**:
   Encodes a list of texts (titles, abstracts, etc.) into dense embeddings.

3. **get_similar_articles_sbert(query_embedding, corpus_embeddings, top_k)**:
   Finds the most similar articles to a query using cosine similarity.

4. **combine_embeddings_similarity(...)**:
   Combines pathology-based and tag-based similarity scores using a weighted mean.
"""

from sentence_transformers import SentenceTransformer, util
import torch
from utils.config_loader import load_config, get_model_config


# ======================================================
# LOAD CONFIGURATION
# ======================================================
config = load_config()
model_cfg = get_model_config(config)

# Retrieve fine-tuned model path from YAML (with default fallback)
FINETUNED_MODEL_PATH = model_cfg.get(
    "finetuned_dir",
    "models/fine_tuning/superbert_finetuned"  # default path
)


# ======================================================
# MODEL LOADING
# ======================================================
def load_sbert_model(model_path: str = FINETUNED_MODEL_PATH):
    """
    Load a Sentence-BERT (SBERT) model from the specified directory.

    Args:
        model_path (str): Path to the fine-tuned SBERT model.

    Returns:
        SentenceTransformer: Loaded model ready for encoding.
    """
    return SentenceTransformer(model_path)


# ======================================================
# CORPUS ENCODING
# ======================================================
def encode_corpus(model, texts, batch_size: int = 16):
    """
    Encode a list of texts (articles, abstracts, etc.) into vector embeddings.

    Args:
        model (SentenceTransformer): Pretrained or fine-tuned SBERT model.
        texts (list[str]): List of texts to encode.
        batch_size (int): Number of items to encode per batch.

    Returns:
        torch.Tensor: Tensor of embeddings (N x D).
    """
    return model.encode(
        texts,
        convert_to_tensor=True,
        batch_size=batch_size,
        show_progress_bar=True
    )


# ======================================================
# TOP-K SIMILARITY RECOMMENDATION
# ======================================================
def get_similar_articles_sbert(query_embedding, corpus_embeddings, top_k: int = 15):
    """
    Compute cosine similarity between a query and a corpus, and return the top-K most similar items.

    Args:
        query_embedding (torch.Tensor): Embedding vector of the query.
        corpus_embeddings (torch.Tensor): Tensor containing corpus embeddings.
        top_k (int): Number of top results to return.

    Returns:
        tuple: (indices, scores)
            - indices (np.ndarray): Indices of top matching articles.
            - scores (np.ndarray): Corresponding cosine similarity scores.
    """
    cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
    top_results = torch.topk(cos_scores, k=top_k)
    indices = top_results.indices.cpu().numpy()
    scores = top_results.values.cpu().numpy()
    return indices, scores


# ======================================================
# COMBINED SIMILARITY (PATHOLOGY + TAG)
# ======================================================
def combine_embeddings_similarity(
    query_emb_patho,
    query_emb_tag,
    corpus_emb_patho,
    corpus_emb_tag,
    df,
    alpha: float = 0.5,
    top_k: int = 5
):
    """
    Combine pathology-based and tag-based similarities to generate a final weighted score.

    Args:
        query_emb_patho (torch.Tensor): Query embedding (pathology only).
        query_emb_tag (torch.Tensor): Query embedding (pathology + tags).
        corpus_emb_patho (torch.Tensor): Corpus embeddings for pathology texts.
        corpus_emb_tag (torch.Tensor): Corpus embeddings for pathology + tag texts.
        df (pd.DataFrame): DataFrame containing article metadata.
        alpha (float): Weight for pathology similarity (0.5 = equal weighting).
        top_k (int): Number of top recommendations to return.

    Returns:
        pd.DataFrame: DataFrame containing top-K recommended articles with similarity scores.
    """
    # Compute cosine similarities
    cos_patho = util.cos_sim(query_emb_patho, corpus_emb_patho)[0]
    cos_tag = util.cos_sim(query_emb_tag, corpus_emb_tag)[0]

    # Weighted combination
    combined = alpha * cos_patho + (1 - alpha) * cos_tag

    # Retrieve top results
    top_results = torch.topk(combined, k=top_k)
    indices = top_results.indices.tolist()
    scores = top_results.values.tolist()

    # Format output DataFrame
    results = df.iloc[indices].copy()
    results["similarity_score"] = [float(s) for s in scores]

    return results[["pathologies[0]", "tags_detected", "title", "similarity_score"]]



