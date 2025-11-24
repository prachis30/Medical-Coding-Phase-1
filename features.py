# features.py
# TF-IDF pipeline + optional SVD reduction + BERT embedding wrapper
# Provides fit/transform and precompute utilities.

import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from typing import List, Optional, Tuple
import os
import torch
from transformers import AutoTokenizer, AutoModel
from utils import save_pickle, load_pickle, ensure_dir
import config

# ---------- TF-IDF class ----------
class TFIDFPipeline:
    def __init__(self, max_features=config.TFIDF_MAX_FEATURES, ngram_range=config.TFIDF_NGRAM, min_df=config.TFIDF_MIN_DF, svd_dims=config.SVD_DIMS):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, min_df=min_df)
        self.svd = TruncatedSVD(n_components=svd_dims, random_state=config.RANDOM_SEED) if svd_dims else None
        self.fitted = False

    def fit(self, texts: List[str]):
        X = self.vectorizer.fit_transform(texts)
        if self.svd:
            X = self.svd.fit_transform(X)
        self.fitted = True
        return X

    def transform(self, texts: List[str]):
        if not self.fitted:
            raise RuntimeError("TFIDFPipeline not fitted. Call fit() first.")
        X = self.vectorizer.transform(texts)
        if self.svd:
            X = self.svd.transform(X)
        return X

    def fit_transform(self, texts: List[str]):
        X = self.vectorizer.fit_transform(texts)
        if self.svd:
            X = self.svd.fit_transform(X)
        self.fitted = True
        return X

    def save(self, path_prefix: str):
        ensure_dir(os.path.dirname(path_prefix) or ".")
        joblib.dump(self.vectorizer, path_prefix + "_tfidf.joblib")
        if self.svd:
            joblib.dump(self.svd, path_prefix + "_svd.joblib")

    def load(self, path_prefix: str):
        self.vectorizer = joblib.load(path_prefix + "_tfidf.joblib")
        if self.svd:
            self.svd = joblib.load(path_prefix + "_svd.joblib")
        self.fitted = True

# ---------- BERT embedder ----------
class BERTEmbedder:
    def __init__(self, model_name: str, device: str = config.DEVICE, max_length: int = 256):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def embed(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        all_embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self.model(**enc, return_dict=True)
                pooled = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out.last_hidden_state[:, 0, :]
                emb = pooled.detach().cpu().numpy()
                all_embeddings.append(emb)
        return np.vstack(all_embeddings)

    def save_embeddings(self, emb: np.ndarray, path: str):
        ensure_dir(os.path.dirname(path) or ".")
        np.save(path, emb)

    def load_embeddings(self, path: str) -> np.ndarray:
        return np.load(path)

# ---------- convenience: precompute all features ----------
def precompute_features(df, tfidf_pipe: TFIDFPipeline, pubmed_embedder: BERTEmbedder, bio_embedder: BERTEmbedder, prefix: str):
    # assume df has 'Description' and 'Keyword' and possibly combined 'text'
    texts = (df["Description"].fillna("") + " " + df["Keyword"].fillna("")).tolist()
    # TF-IDF
    X_tfidf = tfidf_pipe.fit_transform(texts) if not tfidf_pipe.fitted else tfidf_pipe.transform(texts)
    save_pickle(X_tfidf, os.path.join(config.ARTIFACTS_DIR, f"{prefix}_tfidf.pkl"))
    # Embeddings
    emb_pub = pubmed_embedder.embed(texts)
    emb_bio = bio_embedder.embed(texts)
    np.save(os.path.join(config.ARTIFACTS_DIR, f"{prefix}_emb_pubmed.npy"), emb_pub)
    np.save(os.path.join(config.ARTIFACTS_DIR, f"{prefix}_emb_bio.npy"), emb_bio)
    return X_tfidf, emb_pub, emb_bio
