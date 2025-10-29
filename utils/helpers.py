from datetime import datetime

def construire_requete_pubmed(maladie, start_year, end_year):
    termes = [f'"{maladie}"[MeSH Terms]', f'"{maladie}"[Title/Abstract]']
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
    return f"({' OR '.join(termes)}) AND {thematic_filters} AND {date_filter}"

def detecter_tags(title, abstract):
    tags = []
    texte = f"{title} {abstract}".lower()
    mots_cles = {
        "symptom": ["symptom", "sign"],
        "prevention": ["prevention", "prevent"],
        "education": ["education", "awareness", "self-management"],
        "treatment": ["treatment", "therapy", "management"],
        "early detection": ["screening", "early detection"],
        "monitoring": ["follow-up", "monitoring"]
    }
    for tag, keywords in mots_cles.items():
        if any(kw in texte for kw in keywords):
            tags.append(tag)
    return tags if tags else ["unknown"]

def build_texts(df):
    """Construit deux versions du texte : patho seule et patho+tags."""
    # Détection des tags si non présents
    if "tags_detected" not in df.columns:
        df["tags_detected"] = df.apply(lambda r: detecter_tags(r["title"], r["abstract"]), axis=1)

    # Texte pathologie seule
    df["text_patho"] = (
        df["pathologies[0]"].fillna("") + " " +
        df["title"].fillna("") + " " +
        df["abstract"].fillna("")
    )

    # Texte pathologie + tags
    df["text_patho_tag"] = (
        df["pathologies[0]"].fillna("") + " " +
        df["tags_detected"].apply(lambda tags: " ".join(tags) if isinstance(tags, list) else str(tags)) + " " +
        df["title"].fillna("") + " " +
        df["abstract"].fillna("")
    )

    return df

