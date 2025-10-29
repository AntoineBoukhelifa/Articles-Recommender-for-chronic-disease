import streamlit as st
from pymongo import MongoClient
from utils.preprocessing import preprocess
from utils.load_data_from_mongo import load_articles_from_mongo
from models.recommendation_sbert import load_sbert_model, encode_corpus, get_similar_articles_sbert
import pandas as pd
from utils.config_loader import load_config, get_mongo_config


# --------------------------
# ⚙️ CONFIGURATION MONGO
# --------------------------
config = load_config()
mongo_cfg = get_mongo_config(config)


# --------------------------
# ⚙️ CONFIG STREAMLIT
# --------------------------
st.set_page_config(page_title="Articles Recommender for chronic disease", page_icon="🩺", layout="wide")
st.title("🧠 Articles Recommender for chronic disease")
st.markdown("### Recommandations d’articles par pathologie et tag (modèle fine-tuné)")



model = load_sbert_model()

# --------------------------
# 🔌 CONNEXION À MONGO
# --------------------------
@st.cache_resource
def get_collection():
    client = MongoClient(mongo_cfg["uri"])
    db = client[mongo_cfg["db_name"]]
    return db[mongo_cfg["collection_name"]]

collection = get_collection()

# --------------------------
# 🩺 LISTE DES PATHOLOGIES
# --------------------------
pathologies = [
    "Chronic Kidney Disease",
    "Diabetic Nephropathy",
    "Hypertensive Nephropathy",
    "Glomerulonephritis",
    "Polycystic Kidney, Autosomal Dominant",
    "Interstitial Nephritis",
    "Lupus Nephritis",
    "Graft Rejection",
    "Obstructive Uropathy",
    "Lupus Erythematosus, Systemic",
    "Hypertension",
    "Heart Failure",
    "Coronary Disease",
    "Stroke",
    "Heart Valve Diseases",
    "Arrhythmias, Cardiac",
    "Cardiomyopathies",
    "Peripheral Arterial Disease",
]

# --------------------------
# LISTE DES TAGS (à adapter selon ta base)
# --------------------------
tags = [
    "symptom",
    "prevention",
    "education",
    "treatment",
    "early detection",
    "monitoring"
]


# --------------------------
# SÉLECTION UTILISATEUR
# --------------------------
col1, col2 = st.columns(2)
with col1:
    selected_pathology = st.selectbox("🩺 Choisis une pathologie :", pathologies)
with col2:
    selected_tag = st.selectbox("🏷️ Choisis un tag :", tags)

if selected_pathology and selected_tag:
    clean_path = preprocess(selected_pathology)
    clean_tag = preprocess(selected_tag)

    # --------------------------
    # RECHERCHE DES ARTICLES
    # --------------------------
    query = {"$and": [
        {"pathologies": {"$regex": clean_path, "$options": "i"}},
        {"tags": {"$regex": clean_tag, "$options": "i"}},
    ]}

    results = list(collection.find(
        query,
        {"_id": 0, "title": 1, "abstract": 1, "source": 1, "pathologies": 1, "tags": 1}
    ).limit(5))

    if results:
        st.success(f"{len(results)} article(s) trouvé(s) pour : **{selected_pathology}** — *{selected_tag}*")

        titles = [r["title"] for r in results]
        selected_title = st.selectbox("📰 Sélectionne un article :", titles)

        article = next(r for r in results if r["title"] == selected_title)
        st.subheader(article["title"])
        st.caption(f"Source : {article.get('source', 'inconnue')}")
        st.write(article.get("abstract", "Pas de résumé disponible."))
        if "tags" in article:
            st.markdown(f"**Tags :** {', '.join(article['tags']) if isinstance(article['tags'], list) else article['tags']}")

        # --------------------------
        # RECOMMANDATIONS SBERT
        # --------------------------
        st.markdown("---")
        st.subheader("Articles recommandés par le modèle fine-tuné")

        excluded_titles = [r["title"] for r in results]

        corpus = list(
            collection.aggregate([
                {"$sample": {"size": 200}},
                {"$project": {"_id": 0, "title": 1, "abstract": 1, "source": 1, "pathologies": 1, "tags": 1}}
            ])
        )

        df = pd.DataFrame(corpus)
        df["text"] = (
            df["title"].fillna("") + " " +
            df["abstract"].fillna("") + " " +
            df["pathologies"].astype(str) + " " +
            df["tags"].astype(str)
        )

        query_text = (
            article["title"] + " " +
            article.get("abstract", "") + " " +
            selected_pathology + " " + selected_tag
        )

        query_embedding = encode_corpus(model, [query_text])[0]
        corpus_embeddings = encode_corpus(model, df["text"].tolist())

        indices, scores = get_similar_articles_sbert(query_embedding, corpus_embeddings, top_k=5)
        recommended_articles = df.iloc[indices]
        recommended_articles = recommended_articles[~recommended_articles["title"].isin(excluded_titles)]

        if recommended_articles.empty:
            st.warning("Aucune recommandation pertinente trouvée.")
        else:
            for idx, row in recommended_articles.iterrows():
                with st.expander(f"{row['title']} (score: {scores[list(recommended_articles.index).index(idx)]:.2f})"):
                    st.caption(f"Source : {row.get('source', 'inconnue')}")
                    st.write(row.get("abstract", "Pas de résumé disponible."))

                    # ✅ Affichage clair des tags associés
                    tags_display = row.get("tags", [])
                    if isinstance(tags_display, list):
                        st.markdown(f"**Tags :** {', '.join(tags_display)}")
                    elif isinstance(tags_display, str) and tags_display.strip():
                        st.markdown(f"**Tags :** {tags_display}")
                    else:
                        st.markdown("_Aucun tag disponible._")

    else:
        st.warning(f"Aucun article trouvé pour **{selected_pathology}** avec le tag **{selected_tag}**.")
else:
    st.info("Choisis une pathologie et un tag pour commencer.")