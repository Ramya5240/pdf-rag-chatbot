import os
import pickle
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

STORE_DIR = os.path.join(os.path.dirname(__file__), "..", ".vector_store")
VECTORIZER_PATH = os.path.join(STORE_DIR, "vectorizer.pkl")
_vectorizer = None

def get_vectorizer():
    global _vectorizer
    if _vectorizer is None:
        if os.path.exists(VECTORIZER_PATH):
            with open(VECTORIZER_PATH, "rb") as f:
                _vectorizer = pickle.load(f)
        else:
            _vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1,2), sublinear_tf=True, min_df=1)
    return _vectorizer

def fit_and_embed(texts):
    v = get_vectorizer()
    matrix = v.fit_transform(texts)
    os.makedirs(STORE_DIR, exist_ok=True)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(v, f)
    return matrix.toarray().astype(np.float32)

def embed_query(query):
    v = get_vectorizer()
    return v.transform([query]).toarray().astype(np.float32)[0]

def reset_vectorizer():
    global _vectorizer
    _vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1,2), sublinear_tf=True, min_df=1)
    if os.path.exists(VECTORIZER_PATH):
        os.remove(VECTORIZER_PATH)
