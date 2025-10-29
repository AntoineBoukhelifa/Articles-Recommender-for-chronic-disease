# ======================================================
# utils/config_loader.py
# ======================================================
"""
This module provides utility functions to load and access configuration
settings from a YAML file. It supports modular access for different
components of the project such as scraping, MongoDB, logging, model,
and interface configurations.
"""

import yaml
from pathlib import Path


# ======================================================
# GLOBAL CONFIGURATION LOADING
# ======================================================
def load_config(config_path: str = "config.yaml") -> dict:
    """
    Load the global YAML configuration file.

    Args:
        config_path (str): Path to the configuration file (default: "config.yaml").

    Returns:
        dict: Parsed YAML configuration as a Python dictionary.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"❌ Configuration file not found: {path.resolve()}")

    with open(path, "r") as f:
        return yaml.safe_load(f)


# ======================================================
# QUICK ACCESS FUNCTIONS
# ======================================================
def get_scraping_config(cfg): 
    """Return the scraping configuration block."""
    return cfg.get("scraping", {})

def get_mongo_config(cfg): 
    """Return the MongoDB configuration block."""
    return cfg.get("mongodb", {})

def get_model_config(cfg): 
    """Return the model configuration block."""
    return cfg.get("model", {})

def get_interface_config(cfg): 
    """Return the interface configuration block."""
    return cfg.get("interface", {})

def get_logging_config(cfg): 
    """Return the logging configuration block."""
    return cfg.get("logging", {})
