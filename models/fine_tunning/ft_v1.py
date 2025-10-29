#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fine-tuning local de SuperBERT pour la recommandation d’articles médicaux.
- Chargement automatique du CSV
- Nettoyage et lemmatisation via ta fonction preprocess()
- Entraînement et évaluation sans aucun argument en ligne de commande
"""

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
from models.fine_tunning.train_utils import set_seed, build_text, build_pairs, compute_recall_at_k
from utils.config_loader import load_config, get_model_config


# ==============================
# ⚙️ CHARGEMENT DE LA CONFIG
# ==============================

config = load_config()
model_cfg = get_model_config(config)

# Variables du YAML
CSV_PATH = model_cfg.get("csv_path", "data/recommendation_articles.csv")
MODEL_NAME = model_cfg.get("base_model", "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb")
OUTPUT_DIR = model_cfg.get("finetuned_dir", "models/fine_tuning/superbert_finetuned")
LABEL_COL = model_cfg.get("label_col", "pathologies[0]")
EPOCHS = model_cfg.get("epochs", 15)
BATCH_SIZE = model_cfg.get("batch_size", 8)
VAL_RATIO = model_cfg.get("val_ratio", 0.1)
MAX_PER_LABEL = model_cfg.get("max_per_label", 1000)
SEED = model_cfg.get("seed", 42)
DEVICE = model_cfg.get("device", "cuda")


# ==============================
# 🚀 PIPELINE COMPLET
# ==============================
def main():
    print("Lancement du fine-tuning SuperBERT (local)...")
    set_seed(SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Chargement du CSV...")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    df = df[df["title"].notna() | df["abstract"].notna()]
    df.reset_index(drop=True, inplace=True)
    print(f"{len(df)} articles chargés.")

    # Création des paires
    positives, negatives = build_pairs(df, LABEL_COL, MAX_PER_LABEL)
    print(f"Paires générées : {len(positives)} positives, {len(negatives)} négatives")

    # Split train/val
    all_ids = list(df.index)
    random.shuffle(all_ids)
    n_val = int(len(all_ids) * VAL_RATIO)
    val_ids = all_ids[:n_val]
    train_ids = set(all_ids[n_val:])

    # Préparation des exemples
    train_examples = []
    for (a, b) in positives + negatives:
        if a in train_ids and b in train_ids:
            label = 1.0 if (a, b) in positives else 0.0
            text_a = build_text(df.loc[a])
            text_b = build_text(df.loc[b])
            if text_a and text_b:
                train_examples.append(InputExample(texts=[text_a, text_b], label=label))

    print(f"{len(train_examples)} exemples pour l'entraînement")

    # Chargement du modèle
    print(f"Chargement du modèle : {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    # Entraînement
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)
    loss = losses.CosineSimilarityLoss(model)

    print("Démarrage de l'entraînement...")
    model.fit(
        train_objectives=[(train_loader, loss)],
        epochs=EPOCHS,
        warmup_steps=int(0.1 * len(train_loader)),
        show_progress_bar=True,
        use_amp=True
    )

    # Évaluation
    print("Évaluation du modèle...")
    metrics = compute_recall_at_k(model, df, val_ids, LABEL_COL)
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    # Sauvegarde
    print("Sauvegarde du modèle et des métriques...")
    model.save(OUTPUT_DIR)
    with open(os.path.join(OUTPUT_DIR, "val_metrics.txt"), "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n")

    print(f"Terminé — modèle sauvegardé dans {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
