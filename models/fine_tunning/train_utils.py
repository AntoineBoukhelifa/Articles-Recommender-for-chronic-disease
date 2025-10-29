import os
import random
import math
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, InputExample, losses, util
from torch.utils.data import DataLoader
from utils.preprocessing import preprocess




# ==============================
# ⚙️ FONCTIONS UTILITAIRES
# ==============================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_text(row, max_len_chars=3000):
    """Combine titre, résumé et tags, puis applique preprocess()."""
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


def build_pairs(df, label_col, max_per_label=None, seed=42):
    """Crée des paires positives et négatives à partir du label."""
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

    # Paires positives (même pathologie)
    for lbl, ids in ids_by_label.items():
        if len(ids) < 2:
            continue
        ids_shuffled = ids.copy()
        rng.shuffle(ids_shuffled)
        for a, b in zip(ids_shuffled[:-1], ids_shuffled[1:]):
            positives.append((a, b))

    # Paires négatives (pathologies différentes)
    if len(labels) > 1:
        for _ in range(len(positives)):
            l1, l2 = rng.sample(labels, 2)
            a = rng.choice(ids_by_label[l1])
            b = rng.choice(ids_by_label[l2])
            negatives.append((a, b))

    return positives, negatives


def compute_recall_at_k(model, df, val_ids, label_col, k_list=(1, 5, 10), batch_size=32):
    """Évalue la qualité du modèle (similarité sémantique)."""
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
        sims = util.cos_sim(embeddings[idx:idx+1], embeddings)[0]
        sims[idx] = -1e9  # exclure soi-même
        topk = torch.topk(sims, k=min(max(k_list), len(sims))).indices.tolist()
        true_label = labels[idx]
        for k in k_list:
            hits = any(labels[j] == true_label for j in topk[:k])
            recalls[f"R@{k}"].append(1.0 if hits else 0.0)

    return {k: float(np.mean(v)) for k, v in recalls.items()}