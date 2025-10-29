# utils/config_loader.py
import yaml
from pathlib import Path

def load_config(config_path: str = "config.yaml") -> dict:
    """Charge la configuration YAML globale."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"❌ Fichier de configuration introuvable : {path.resolve()}")

    with open(path, "r") as f:
        return yaml.safe_load(f)

# --- Fonctions d'accès rapides ---
def get_scraping_config(cfg): return cfg.get("scraping", {})
def get_mongo_config(cfg): return cfg.get("mongodb", {})
def get_model_config(cfg): return cfg.get("model", {})
def get_interface_config(cfg): return cfg.get("interface", {})
def get_logging_config(cfg): return cfg.get("logging", {})
