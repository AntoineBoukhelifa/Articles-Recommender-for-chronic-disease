# ======================================================
# preprocessing.py
# ======================================================
"""
This module provides text preprocessing utilities for NLP pipelines.

Main function:
---------------
**preprocess(text)**:
    - Cleans raw text by:
        • Lowercasing
        • Removing non-alphabetic characters
        • Tokenizing
        • Lemmatizing each word (using NLTK WordNet)
    - Returns the cleaned and lemmatized text as a string.

Example:
---------
Input:  "Patients' Treatments improved in 2023!"
Output: "patient treatment improve"
"""

import re
import nltk
from nltk.stem import WordNetLemmatizer

# ======================================================
# DOWNLOAD REQUIRED NLTK RESOURCES
# ======================================================
nltk.data.path.append('/media/aboukhelifa/HDD2/nltk_data')
nltk.download('omw-1.4', download_dir='/media/aboukhelifa/HDD2/nltk_data')
nltk.download('wordnet', download_dir='/media/aboukhelifa/HDD2/nltk_data')



lemmatizer = WordNetLemmatizer()


# ======================================================
# TEXT PREPROCESSING FUNCTION
# ======================================================
def preprocess(text: str) -> str:
    """
    Clean and lemmatize a given text string.

    Steps:
        1. Convert to lowercase
        2. Remove all non-alphabetic characters
        3. Tokenize into words
        4. Lemmatize each token

    Args:
        text (str): The input text.

    Returns:
        str: The cleaned and lemmatized text.
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation, numbers, and special characters
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Tokenize and lemmatize
    tokens = text.split()
    lemmatized = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(lemmatized)

