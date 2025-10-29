#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ======================================================
# ft_v1.py
# ======================================================
"""
Fine-tuning SuperBERT locally for medical article recommendation.

This script performs the full fine-tuning pipeline:
---------------------------------------------------
1. Loads a CSV dataset of medical articles.
2. Cleans, structures, and builds positive/negative pairs.
3. Fine-tunes a Sentence-BERT model (SuperBERT variant).
4. Evaluates performance using Recall@K metrics.
5. Saves the fine-tuned model and evaluation metrics.

No command-line arguments are required; all parameters are loaded
from a configuration YAML file.
"""

import os
import random
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from models.fine_tunning.train_utils import (
    set_seed,
    build_text,
    build_pairs,
    compute_recall_at_k,
)
from utils.config_loader import load_config, get_model_config


# ======================================================
# LOAD CONFIGURATION
# ======================================================
config = load_config()
model_cfg = get_model_config(config)

# Variables from YAML config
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


# ======================================================
# MAIN TRAINING PIPELINE
# ======================================================
def main():
    """Main function to fine-tune SuperBERT locally."""
    print("Starting SuperBERT fine-tuning (local)...")
    set_seed(SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Loading CSV dataset...")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    df = df[df["title"].notna() | df["abstract"].notna()]
    df.reset_index(drop=True, inplace=True)
    print(f"{len(df)} articles loaded.")

    # --------------------------------------------
    # BUILD PAIRS
    # --------------------------------------------
    positives, negatives = build_pairs(df, LABEL_COL, MAX_PER_LABEL)
    print(f"Generated pairs: {len(positives)} positive, {len(negatives)} negative")

    # --------------------------------------------
    # TRAIN/VALIDATION SPLIT
    # --------------------------------------------
    all_ids = list(df.index)
    random.shuffle(all_ids)
    n_val = int(len(all_ids) * VAL_RATIO)
    val_ids = all_ids[:n_val]
    train_ids = set(all_ids[n_val:])

    # --------------------------------------------
    # BUILD TRAINING EXAMPLES
    # --------------------------------------------
    train_examples = []
    for (a, b) in positives + negatives:
        if a in train_ids and b in train_ids:
            label = 1.0 if (a, b) in positives else 0.0
            text_a = build_text(df.loc[a])
            text_b = build_text(df.loc[b])
            if text_a and text_b:
                train_examples.append(InputExample(texts=[text_a, text_b], label=label))

    print(f"{len(train_examples)} examples prepared for training.")

    # --------------------------------------------
    # MODEL LOADING
    # --------------------------------------------
    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    # --------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)
    loss = losses.CosineSimilarityLoss(model)

    print("Starting training...")
    model.fit(
        train_objectives=[(train_loader, loss)],
        epochs=EPOCHS,
        warmup_steps=int(0.1 * len(train_loader)),
        show_progress_bar=True,
        use_amp=True
    )

    # --------------------------------------------
    # EVALUATION
    # --------------------------------------------
    print("Evaluating model...")
    metrics = compute_recall_at_k(model, df, val_ids, LABEL_COL)
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    # --------------------------------------------
    # SAVE MODEL & METRICS
    # --------------------------------------------
    print("Saving model and validation metrics...")
    model.save(OUTPUT_DIR)
    with open(os.path.join(OUTPUT_DIR, "val_metrics.txt"), "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n")

    print(f"✅ Done — model saved to {OUTPUT_DIR}")


# ======================================================
# ENTRY POINT
# ======================================================
if __name__ == "__main__":
    main()

