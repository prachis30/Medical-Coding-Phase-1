# config.py
# Single source of truth for paths, model names, and hyperparameters.

import os

# === CHANGE THIS ROOT IF YOU MOVE THE PROJECT ===
ROOT = r"C:/Users/HP/Documents/B.Tech Final Year Project - Medical Coding/Project"

# Data
# Put your CSV at: C:\Users\HP\Documents\B.Tech Final Year Project - Medical Coding\Project\data\raw\dataset.csv
RAW_CSV = os.path.join(ROOT, "data", "raw", "dataset.csv")   # <-- change this path if your CSV is elsewhere
PROC_DIR = os.path.join(ROOT, "data", "processed")
ARTIFACTS_DIR = os.path.join(ROOT, "models")

# Models (HuggingFace names)
PUBMED_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
BIOBERT_MODEL = "dmis-lab/biobert-base-cased-v1.1"

# TF-IDF
TFIDF_MAX_FEATURES = 50000
TFIDF_NGRAM = (1, 2)
TFIDF_MIN_DF = 2
SVD_DIMS = 256   # set to None to skip SVD

# Training
BATCH_SIZE = 8
EPOCHS = 30
LR = 2e-5
HEAD_LR = 1e-3
RANDOM_SEED = 42

# Runtime
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Ensure directories exist
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
