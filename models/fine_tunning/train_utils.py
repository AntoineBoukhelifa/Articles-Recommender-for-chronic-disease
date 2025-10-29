# ======================================================
# train_utils.py
# ======================================================
"""
Utility functions for fine-tuning and evaluating SuperBERT
on medical article recommendation tasks.

Includes:
----------
1. set_seed() — Ensures reproducibility.
2. build_text() — Combines article fields into one clean string.
3. build_pairs() — Creates positive and negative training pairs.
4. compute_recall_at_k() — Evaluates model performance with Recall@K.
"""

import random
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sentence_transformers import util
from utils.preprocessing import preprocess


# ======================================================
# REPRODUCIBILITY
# ======================================================
def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.

    Args:
        seed (int): Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ======================================================
# TEXT PREPARATION
# ======================================================
def build_text(row: pd.Series, max_len_chars: int = 3000) -> str:
    """
    Combine the title, abstract, and tags of an article into a single
    preprocessed text string.

    Args:
        row (pd.Series): Row of a DataFrame containing article metadata.
        max_len_chars (int): Maximum number of characters for truncation.

    Returns:
        str: Preprocessed concatenated text.
    """
    parts = []
    for field in ["title", "abstract"]:
        if field in row and isinstance(row[field], str):
            parts.append(row[field])

    for i in range(6):
        tag = f"tags[{i}]"
        if tag in row and isinstance(row[tag], str):
            parts.append(row[tag])

    text = " ".join(parts)
    text = preprocess(text)
    return text[:max_len_chars]


# ======================================================
# PAIR GENERATION
# ======================================================
def build_pairs(df: pd.DataFrame, label_col: str, max_per_label: int = None, seed: int = 42):
    """
    Create positive and negative training pairs based on pathology labels.

    Args:
        df (pd.DataFrame): DataFrame containing article data.
        label_col (str): Column name used as label (e.g., 'pathologies[0]').
        max_per_label (int, optional): Max number of samples per label.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple: (positives, negatives)
            - positives: list of (a, b) pairs with the same label.
            - negatives: list of (a, b) pairs with different labels.
    """
    rng = random.Random(seed)
    ids_by_label = defaultdict(list)

    for i, row in df.iterrows():
        label = str(row.get(label_col, "")).strip()
        if label:
            ids_by_label[label].append(i)

    if max_per_label:
        for lbl, ids in ids_by_label.items():
            if len(ids) > max_per_label:
                ids_by_label[lbl] = rng.sample(ids, max_per_label)

    positives, negatives = [], []
    labels = list(ids_by_label.keys())

    # Positive pairs (same pathology)
    for lbl, ids in ids_by_label.items():
        if len(ids) < 2:
            continue
        ids_shuffled = ids.copy()
        rng.shuffle(ids_shuffled)
        for a, b in zip(ids_shuffled[:-1], ids_shuffled[1:]):
            positives.append((a, b))

    # Negative pairs (different pathologies)
    if len(labels) > 1:
        for _ in range(len(positives)):
            l1, l2 = rng.sample(labels, 2)
            a = rng.choice(ids_by_label[l1])
            b = rng.choice(ids_by_label[l2])
            negatives.append((a, b))

    return positives, negatives


# ======================================================
# MODEL EVALUATION
# ======================================================
def compute_recall_at_k(
    model,
    df: pd.DataFrame,
    val_ids: list,
    label_col: str,
    k_list=(1, 5, 10),
    batch_size: int = 32
):
    """
    Compute Recall@K metric for semantic similarity evaluation.

    Args:
        model (SentenceTransformer): Trained SBERT model.
        df (pd.DataFrame): Validation dataset.
        val_ids (list): List of validation indices.
        label_col (str): Column name for labels.
        k_list (tuple): List of K values for Recall@K.
        batch_size (int): Batch size for encoding.

    Returns:
        dict: Recall@K scores (e.g., {"R@1": 0.72, "R@5": 0.89, ...})
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    texts, labels = [], []
    for i in val_ids:
        text = build_text(df.loc[i])
        if text:
            texts.append(text)
            labels.append(str(df.loc[i][label_col]))

    embeddings = model.encode(texts, batch_size=batch_size, convert_to_tensor=True)
    recalls = {f"R@{k}": [] for k in k_list}

    for idx in range(len(texts)):
        sims = util.cos_sim(embeddings[idx:idx + 1], embeddings)[0]
        sims[idx] = -1e9  # Exclude self-match
        topk = torch.topk(sims, k=min(max(k_list), len(sims))).indices.tolist()
        true_label = labels[idx]
        for k in k_list:
            hits = any(labels[j] == true_label for j in topk[:k])
            recalls[f"R@{k}"].append(1.0 if hits else 0.0)

    return {k: float(np.mean(v)) for k, v in recalls.items()}
