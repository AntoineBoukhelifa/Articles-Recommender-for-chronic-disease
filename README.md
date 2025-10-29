# 🧠 Articles Recommender for Chronic Diseases (Beta Version)

This repository contains the **beta version** of an end-to-end system designed to **collect, fine-tune, and recommend medical research articles** related to **chronic kidney and cardiovascular diseases**.

It will combines:
- **Automated article scraping** (from PubMed)
- **Fine-tuned language models (BioBERT/SBERT)** trained by **pathology** (tag soon)
- **A Streamlit web interface** for exploring recommendations interactively
- **Full automation planned** via daily scheduled updates (soon)

---

## 🚀 Overview

### 🔹 Current Features (Beta)
| Module | Description |
|---------|-------------|
| **`scrapping/`** | Automatically retrieves and parses PubMed articles using Biopython and stores them in MongoDB. |
| **`models/`** | Contains fine-tuning scripts (SuperBERT) and recommendation logic based on embeddings. |
| **`interface/`** | Streamlit app for selecting pathologies and tags, and visualizing recommended articles. |
| **`utils/`** | Configuration loader, preprocessing, and database utilities. |

---

## ⚙️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/AntoineBoukhelifa/Articles-Recommender-for-chronic-disease.git
cd Articles-Recommender-for-chronic-disease
```

### 2️⃣ Create and activate a Python environment
```bash
conda create -n env
conda activate env
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```
---

## ⚙️ Configuration

All global parameters are centralized in:
```bash
config.yaml
```

---

## 🧩 Running the Pipeline

### 1️⃣ Scrape PubMed Articles
```bash
python -m scrapping.main
```
Fetches and stores articles in MongoDB based on diseases and years defined in config.yaml.

### 2️⃣ Fine-tune the Model
```bash
python -m models.fine_tunning.fine_tunning
```

### 3️⃣ Launch the Streamlit App
```bash
python -m streamlit run interface/app.py
```

---

## 💻 Streamlit Interface

- Select a pathology (e.g., “Chronic Kidney Disease”)
- Select a tag (e.g., “Treatment”, “Monitoring”)
- View the top 5 matching articles and model-based semantic recommendations
- Articles, abstracts, and detected tags are displayed in a clean interface

---

## 📈 Upcoming Features (Planned for v1.1)

- Fine-tuning per pathology + tag
- Regular article updates via cron job
- Full end-to-end automation (scraping → training → deployment)
- Dockerized deployment
- Model hosting on Hugging Face Hub

---

## 📄 Project Status

Version: Beta 0.9
Current Focus: Core model validation and Streamlit UI
Next Step: Automated daily update & deployment pipeline

---

## 👤 Author
Antoine Boukhelifa
antoine.boukhelifa@hotmail.com