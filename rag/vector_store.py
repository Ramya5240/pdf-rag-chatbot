import os
import json
import shutil
from typing import List, Dict
import numpy as np
from rag.embeddings import fit_and_embed, embed_query, reset_vectorizer

STORE_DIR = os.path.join(os.path.dirname(__file__), "..", ".vector_store")

class VectorStore:
    def __init__(self, collection_name):
        self.collection_name = collection_name
        self.store_path = os.path.join(STORE_DIR, collection_name)
        self.embeddings = None
        self.documents = []
        self.metadatas = []
        self._load()

    def _load(self):
        emb_path = self.store_path + ".npy"
        meta_path = self.store_path + ".json"
        if os.path.exists(emb_path) and os.path.exists(meta_path):
            self.embeddings = np.load(emb_path)
            with open(meta_path) as f:
                data = json.load(f)
            self.documents = data["documents"]
            self.metadatas = data["metadatas"]

    def _save(self):
        os.makedirs(STORE_DIR, exist_ok=True)
        np.save(self.store_path + ".npy", self.embeddings)
        with open(self.store_path + ".json", "w") as f:
            json.dump({"documents": self.documents, "metadatas": self.metadatas}, f)

    def add_chunks(self, chunks):
        if not chunks:
            return
        reset_vectorizer()
        texts = [c["text"] for c in chunks]
        self.documents = texts
        self.metadatas = [{"page_num": c["page_num"], "char_start": c.get("char_start", 0)} for c in chunks]
        self.embeddings = fit_and_embed(texts)
        self._save()

    def query(self, question, top_k=5):
        if self.embeddings is None or len(self.documents) == 0:
            return []
        q_vec = embed_query(question)
        q_norm = q_vec / (np.linalg.norm(q_vec) + 1e-10)
        chunk_norms = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-10)
        scores = chunk_norms @ q_norm
        k = min(top_k, len(self.documents))
        top_indices = np.argsort(scores)[::-1][:k]
        return [{"text": self.documents[i], "page_num": self.metadatas[i].get("page_num","?"), "score": round(float(scores[i]),3)} for i in top_indices]

    def count(self):
        return len(self.documents)

    def clear(self):
        self.embeddings = None
        self.documents = []
        self.metadatas = []
        for ext in (".npy", ".json"):
            path = self.store_path + ext
            if os.path.exists(path):
                os.remove(path)

def clear_all_collections():
    if os.path.exists(STORE_DIR):
        shutil.rmtree(STORE_DIR)
