# model.py
# Fusion model (simple MLP), KNN retriever helpers using sklearn, and simple predict utilities.

import numpy as np
import os
import joblib
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple
import config
from utils import save_pickle, load_pickle, save_json, ensure_dir

# ---------- small MLP FusionModel (PyTorch) ----------
class FusionMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_labels: int, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(4, hidden_dim//2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(4, hidden_dim//2), num_labels)
        )

    def forward(self, x):
        return self.net(x)

class FusionModel:
    def __init__(self, input_dim: int, num_labels: int, hidden_dim: int = 512, device: str = config.DEVICE):
        self.device = device
        self.model = FusionMLP(input_dim=input_dim, hidden_dim=hidden_dim, num_labels=num_labels).to(self.device)
        self.num_labels = num_labels

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray = None, y_val: np.ndarray = None,
            epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, lr=config.LR, head_lr=config.HEAD_LR):
        """
        Train the fusion MLP. Prints training loss and train/val accuracy each epoch.
        X_train: (N, D) numpy, y_train: (N,) integer labels
        """
        X = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y = torch.tensor(y_train, dtype=torch.long).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=head_lr)
        criterion = nn.CrossEntropyLoss()
        n = X.shape[0]

        for ep in range(epochs):
            self.model.train()
            perm = np.random.permutation(n)
            losses = []
            for i in range(0, n, batch_size):
                idx = perm[i:i+batch_size]
                xb = X[idx]
                yb = y[idx]
                logits = self.model(xb)
                loss = criterion(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            avg_loss = float(np.mean(losses)) if losses else 0.0

            # compute train accuracy on full training set
            self.model.eval()
            with torch.no_grad():
                train_preds = self.predict(X_train)
                train_acc = float(accuracy_score(y_train, train_preds))

            print(f"[Epoch {ep+1}/{epochs}] loss={avg_loss:.4f} train_acc={train_acc:.4f}")

            # optional validation
            if X_val is not None and y_val is not None:
                val_preds = self.predict(X_val)
                val_acc = float(accuracy_score(y_val, val_preds))
                print(f"  Val acc: {val_acc:.4f}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            xb = torch.tensor(X, dtype=torch.float32).to(self.device)
            logits = self.model(xb).cpu().numpy()
            # softmax numerically stable
            logits = logits - np.max(logits, axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / np.sum(exp, axis=1, keepdims=True)
            return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def save(self, path: str):
        ensure_dir(os.path.dirname(path) or ".")
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        self.model.load_state_dict(torch.load(path, map_location=self.device))

# ---------- simple KNN Retriever (TF-IDF or embeddings) ----------
class SimpleKNN:
    def __init__(self, metric='cosine', n_neighbors=10):
        self.knn = None
        self.metric = metric
        self.n_neighbors = n_neighbors
        self.ids = None

    def fit(self, matrix: np.ndarray, ids: List):
        # matrix: (N, dim)
        # If matrix is sparse, convert to dense (expected small-to-medium dataset)
        if hasattr(matrix, "toarray"):
            mat = matrix.toarray()
        else:
            mat = matrix
        self.knn = NearestNeighbors(n_neighbors=min(self.n_neighbors, mat.shape[0]), metric=self.metric)
        self.knn.fit(mat)
        self.ids = list(ids)

    def query(self, query_vec: np.ndarray, k=5) -> List[Tuple]:
        # query_vec: (d,) or (1,d)
        q = query_vec.reshape(1, -1)
        dist, idx = self.knn.kneighbors(q, n_neighbors=min(k, len(self.ids)))
        # sklearn's 'cosine' returns distances in [0,2], convert to similarity = 1 - dist (approx)
        sim = 1.0 - dist[0]
        result = [(self.ids[i], float(sim[j])) for j, i in enumerate(idx[0])]
        return result

# ---------- label encoder helpers ----------
def build_label_encoder(codes: List[str]):
    le = LabelEncoder()
    le.fit(codes)
    return le

def encode_labels(le: LabelEncoder, codes: List[str]) -> np.ndarray:
    return le.transform(codes)

def decode_label(le: LabelEncoder, idx: int) -> str:
    return le.inverse_transform([idx])[0]
