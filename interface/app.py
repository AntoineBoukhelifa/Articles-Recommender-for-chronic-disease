# ======================================================
# app.py
# ======================================================
"""
Streamlit web application for the medical article recommender system.

This interface allows users to:
--------------------------------
1. Select a **pathology** and a **semantic tag** (e.g., "treatment", "education").
2. Retrieve matching articles from a MongoDB database.
3. Display details (title, abstract, tags).
4. Generate AI-based **recommendations** using a fine-tuned SBERT model.

The app connects directly to MongoDB, preprocesses input text,
and uses semantic similarity between embeddings to recommend the most relevant articles.
"""

import streamlit as st
from pymongo import MongoClient
from utils.preprocessing import preprocess
from utils.load_data_from_mongo import load_articles_from_mongo
from models.recommendation_sbert import load_sbert_model, encode_corpus, get_similar_articles_sbert
import pandas as pd
from utils.config_loader import load_config, get_mongo_config


# ======================================================
# ⚙️ MONGODB CONFIGURATION
# ======================================================
config = load_config()
mongo_cfg = get_mongo_config(config)


# ======================================================
# ⚙️ STREAMLIT CONFIGURATION
# ======================================================
st.set_page_config(
    page_title="Medical Articles Recommender",
    page_icon="🩺",
    layout="wide"
)

st.title("🧠 Medical Articles Recommender")
st.markdown("### Find articles and AI-based recommendations by pathology and tag (fine-tuned model)")


# ======================================================
# MODEL LOADING
# ======================================================
model = load_sbert_model()


# ======================================================
# 🔌 MONGODB CONNECTION
# ======================================================
@st.cache_resource
def get_collection():
    """Establish a MongoDB connection and return the target collection."""
    client = MongoClient(mongo_cfg["uri"])
    db = client[mongo_cfg["db_name"]]
    return db[mongo_cfg["collection_name"]]

collection = get_collection()


# ======================================================
# 🩺 PATHOLOGY AND TAG SELECTION
# ======================================================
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

tags = [
    "symptom",
    "prevention",
    "education",
    "treatment",
    "early detection",
    "monitoring"
]


# ======================================================
# USER SELECTION
# ======================================================
col1, col2 = st.columns(2)
with col1:
    selected_pathology = st.selectbox("🩺 Choose a pathology:", pathologies)
with col2:
    selected_tag = st.selectbox("🏷️ Choose a tag:", tags)

# ======================================================
# QUERY EXECUTION
# ======================================================
if selected_pathology and selected_tag:
    clean_path = preprocess(selected_pathology)
    clean_tag = preprocess(selected_tag)

    # MongoDB query for matching articles
    query = {"$and": [
        {"pathologies": {"$regex": clean_path, "$options": "i"}},
        {"tags": {"$regex": clean_tag, "$options": "i"}},
    ]}

    results = list(collection.find(
        query,
        {"_id": 0, "title": 1, "abstract": 1, "source": 1, "pathologies": 1, "tags": 1}
    ).limit(5))

    # ======================================================
    # DISPLAY RESULTS
    # ======================================================
    if results:
        st.success(f"{len(results)} article(s) found for: **{selected_pathology}** — *{selected_tag}*")

        titles = [r["title"] for r in results]
        selected_title = st.selectbox("📰 Select an article:", titles)

        article = next(r for r in results if r["title"] == selected_title)
        st.subheader(article["title"])
        st.caption(f"Source: {article.get('source', 'Unknown')}")
        st.write(article.get("abstract", "No abstract available."))
        if "tags" in article:
            st.markdown(f"**Tags:** {', '.join(article['tags']) if isinstance(article['tags'], list) else article['tags']}")

        # ======================================================
        # 🧩 SBERT RECOMMENDATIONS
        # ======================================================
        st.markdown("---")
        st.subheader("🔎 AI-Based Recommendations (Fine-Tuned SBERT Model)")

        excluded_titles = [r["title"] for r in results]

        # Sample corpus from MongoDB for similarity search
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

        # Generate embeddings
        query_embedding = encode_corpus(model, [query_text])[0]
        corpus_embeddings = encode_corpus(model, df["text"].tolist())

        indices, scores = get_similar_articles_sbert(query_embedding, corpus_embeddings, top_k=5)
        recommended_articles = df.iloc[indices]
        recommended_articles = recommended_articles[~recommended_articles["title"].isin(excluded_titles)]

        # ======================================================
        # DISPLAY RECOMMENDATIONS
        # ======================================================
        if recommended_articles.empty:
            st.warning("No relevant recommendations found.")
        else:
            for idx, row in recommended_articles.iterrows():
                with st.expander(f"{row['title']} (score: {scores[list(recommended_articles.index).index(idx)]:.2f})"):
                    st.caption(f"Source: {row.get('source', 'Unknown')}")
                    st.write(row.get("abstract", "No abstract available."))

                    tags_display = row.get("tags", [])
                    if isinstance(tags_display, list):
                        st.markdown(f"**Tags:** {', '.join(tags_display)}")
                    elif isinstance(tags_display, str) and tags_display.strip():
                        st.markdown(f"**Tags:** {tags_display}")
                    else:
                        st.markdown("_No tags available._")

    else:
        st.warning(f"No articles found for **{selected_pathology}** with tag **{selected_tag}**.")
else:
    st.info("Please select a pathology and a tag to start.")
