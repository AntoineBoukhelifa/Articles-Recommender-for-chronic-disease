# ======================================================
# helpers.py
# ======================================================
"""
This module provides helper functions for building PubMed queries,
detecting semantic tags in articles, and preparing textual data for NLP tasks.

Main functions:
---------------
1. **build_pubmed_query(disease, start_year, end_year)**:
   Builds a structured PubMed query including MeSH and Title/Abstract filters,
   thematic filters (treatment, prevention, etc.), and a publication date range.

2. **detect_tags(title, abstract)**:
   Detects relevant semantic tags based on keyword occurrences in the title and abstract.

3. **build_texts(df)**:
   Prepares textual versions of articles (pathology-only and pathology+tags)
   for downstream NLP or embedding models.
"""

from datetime import datetime


# ======================================================
# PUBMED QUERY CONSTRUCTION
# ======================================================
def build_pubmed_query(disease, start_year, end_year):
    """
    Build a PubMed search query for a given disease, combining:
      - MeSH and Title/Abstract search terms
      - thematic keywords (e.g., treatment, prevention)
      - and a publication date filter
    """
    terms = [f'"{disease}"[MeSH Terms]', f'"{disease}"[Title/Abstract]']
    thematic_filters = "(" + " OR ".join([
        "treatment[Title/Abstract]",
        "prevention[Title/Abstract]",
        "diagnosis[Title/Abstract]",
        "screening[Title/Abstract]",
        "follow-up[Title/Abstract]",
        "management[Title/Abstract]",
        "education[Title/Abstract]",
        "biomarkers[Title/Abstract]",
        "rehabilitation[Title/Abstract]",
        "recommendations[Title/Abstract]"
    ]) + ")"
    date_filter = f'("{start_year}"[PDAT] : "{end_year}"[PDAT])'
    return f"({' OR '.join(terms)}) AND {thematic_filters} AND {date_filter}"


# ======================================================
# TAG DETECTION
# ======================================================
def detect_tags(title, abstract):
    """
    Detect semantic tags (e.g., treatment, prevention, education) based on
    keyword occurrences within the title and abstract.
    """
    tags = []
    text = f"{title} {abstract}".lower()
    keyword_map = {
        "symptom": ["symptom", "sign"],
        "prevention": ["prevention", "prevent"],
        "education": ["education", "awareness", "self-management"],
        "treatment": ["treatment", "therapy", "management"],
        "early detection": ["screening", "early detection"],
        "monitoring": ["follow-up", "monitoring"]
    }

    for tag, keywords in keyword_map.items():
        if any(kw in text for kw in keywords):
            tags.append(tag)

    return tags if tags else ["unknown"]


# ======================================================
# TEXT BUILDING FOR NLP PIPELINES
# ======================================================
def build_texts(df):
    """
    Construct two text versions for each article:
      - pathology only
      - pathology + detected tags
    This is useful for training embedding models or fine-tuning BERT.
    """
    # Detect tags if not already present
    if "tags_detected" not in df.columns:
        df["tags_detected"] = df.apply(lambda r: detect_tags(r["title"], r["abstract"]), axis=1)

    # Pathology-only text
    df["text_patho"] = (
        df["pathologies[0]"].fillna("") + " " +
        df["title"].fillna("") + " " +
        df["abstract"].fillna("")
    )

    # Pathology + tags text
    df["text_patho_tag"] = (
        df["pathologies[0]"].fillna("") + " " +
        df["tags_detected"].apply(lambda tags: " ".join(tags) if isinstance(tags, list) else str(tags)) + " " +
        df["title"].fillna("") + " " +
        df["abstract"].fillna("")
    )

    return df


