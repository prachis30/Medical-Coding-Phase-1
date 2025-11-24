# run.py
# Top-level training and prediction entrypoint for the minimal 5-file pipeline.
# Includes evaluate_split() to compute accuracy for a CSV split.

import os
import numpy as np
from utils import load_csv, save_csv, save_pickle, load_pickle, save_json
from features import TFIDFPipeline, BERTEmbedder, precompute_features
from model import FusionModel, SimpleKNN, build_label_encoder, encode_labels, decode_label
import config
from utils import batch_clean
from sklearn.metrics import accuracy_score

# -------------------------
# High-level train pipeline
# -------------------------
def train_all():
    print("Loading CSV...")
    df = load_csv(config.RAW_CSV)
    # Expect columns: Code, Description, Keyword
    if "Description" not in df.columns or "Keyword" not in df.columns or "Code" not in df.columns:
        raise ValueError("CSV must contain columns: Code, Description, Keyword")
    df["Description"] = df["Description"].fillna("")
    df["Keyword"] = df["Keyword"].fillna("")
    df["text"] = (df["Description"] + " " + df["Keyword"]).tolist()
    print(f"Total examples: {len(df)}")

    # Clean text
    print("Cleaning text...")
    df["text_clean"] = batch_clean(df["text"].tolist(), lowercase=True)

    # Label encoding
    le = build_label_encoder(df["Code"].tolist())
    labels = encode_labels(le, df["Code"].tolist())
    save_pickle(le, os.path.join(config.ARTIFACTS_DIR, "label_encoder.joblib"))

    # TF-IDF
    print("Fitting TF-IDF + SVD...")
    tfidf = TFIDFPipeline()
    X_tfidf = tfidf.fit_transform(df["text_clean"].tolist())
    save_pickle(tfidf, os.path.join(config.ARTIFACTS_DIR, "tfidf_pipeline.joblib"))

    # BERT embedders
    print("Building BERT embedders (this can take time)...")
    pubmed = BERTEmbedder(config.PUBMED_MODEL, device=config.DEVICE)
    bio = BERTEmbedder(config.BIOBERT_MODEL, device=config.DEVICE)
    emb_pub = pubmed.embed(df["text_clean"].tolist(), batch_size=8)
    emb_bio = bio.embed(df["text_clean"].tolist(), batch_size=8)
    np.save(os.path.join(config.ARTIFACTS_DIR, "emb_pubmed.npy"), emb_pub)
    np.save(os.path.join(config.ARTIFACTS_DIR, "emb_bio.npy"), emb_bio)

    # Build KNN on TF-IDF reduced or on one of embeddings
    print("Building KNN index (TF-IDF)...")
    knn = SimpleKNN(metric="cosine", n_neighbors=10)
    if not isinstance(X_tfidf, np.ndarray):
        X_knn = X_tfidf.toarray()
    else:
        X_knn = X_tfidf
    knn.fit(X_knn, df["Code"].tolist())
    save_pickle(knn, os.path.join(config.ARTIFACTS_DIR, "knn_tfidf.joblib"))

    # Build fused features for training: concatenate TF-IDF + embeddings
    print("Building fused features (concatenate tfidf + emb_pub + emb_bio)...")
    # Ensure X_tfidf is dense
    if not isinstance(X_tfidf, np.ndarray):
        X_tfidf = X_tfidf.toarray()
    X_fused = np.concatenate([X_tfidf, emb_pub, emb_bio], axis=1)
    print("Fused dim:", X_fused.shape)

    # Train FusionModel
    num_labels = len(le.classes_)
    fusion = FusionModel(input_dim=X_fused.shape[1], num_labels=num_labels, hidden_dim=512)
    print("Training fusion model...")
    fusion.fit(X_fused, labels, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE)
    fusion_path = os.path.join(config.ARTIFACTS_DIR, "fusion_model.pt")
    fusion.save(fusion_path)
    print(f"Saved fusion model to {fusion_path}")

    # Save small artifacts
    save_pickle({"classes": list(le.classes_)}, os.path.join(config.ARTIFACTS_DIR, "meta_classes.joblib"))
    print("Training complete.")

# -------------------------
# Prediction pipeline
# -------------------------
def predict_text(text: str, top_k: int = 3):
    # Load artifacts
    tfidf = load_pickle(os.path.join(config.ARTIFACTS_DIR, "tfidf_pipeline.joblib"))
    le = load_pickle(os.path.join(config.ARTIFACTS_DIR, "label_encoder.joblib"))
    emb_pub = np.load(os.path.join(config.ARTIFACTS_DIR, "emb_pubmed.npy"))
    emb_bio = np.load(os.path.join(config.ARTIFACTS_DIR, "emb_bio.npy"))
    knn = load_pickle(os.path.join(config.ARTIFACTS_DIR, "knn_tfidf.joblib"))

    # compute dims for fusion model input
    tfidf_dim = tfidf.svd.n_components if tfidf.svd else tfidf.vectorizer.max_features
    fusion_input_dim = tfidf_dim + emb_pub.shape[1] + emb_bio.shape[1]

    fusion = FusionModel(input_dim=fusion_input_dim, num_labels=len(le.classes_))
    fusion.load(os.path.join(config.ARTIFACTS_DIR, "fusion_model.pt"))

    # Clean
    t_clean = batch_clean([text], lowercase=True)[0]
    # TF-IDF vector and reduce
    X_t = tfidf.transform([t_clean])
    X_t_arr = X_t.toarray() if not isinstance(X_t, np.ndarray) else X_t
    # BERT embeddings (on-the-fly)
    pubmed = BERTEmbedder(config.PUBMED_MODEL, device=config.DEVICE)
    bio = BERTEmbedder(config.BIOBERT_MODEL, device=config.DEVICE)
    emb_pub_q = pubmed.embed([t_clean], batch_size=1)
    emb_bio_q = bio.embed([t_clean], batch_size=1)

    # Build fused vector consistent with training (tfidf + emb_pub + emb_bio)
    fused_q = np.concatenate([X_t_arr, emb_pub_q, emb_bio_q], axis=1)
    probs = fusion.predict_proba(fused_q)[0]  # (num_labels,)
    top_idx = np.argsort(probs)[::-1][:top_k]
    top_codes = [le.inverse_transform([int(i)])[0] for i in top_idx]
    top_scores = [float(probs[i]) for i in top_idx]

    # For "similar codes" use KNN on TF-IDF
    knn_candidates = knn.query(X_t_arr.flatten(), k=top_k)
    similar_codes = [{"code": c, "score": s} for c, s in knn_candidates[:top_k]]

    # Get description placeholders (if you maintain a codebook, you can look up real descriptions)
    def get_desc(code):
        return f"Description for {code} (from your codebook)"

    result = {
        "predicted_code": top_codes[0],
        "confidence": float(top_scores[0]),
        "predicted_code_description": get_desc(top_codes[0]),
        "top_k": [{"code": c, "score": s, "desc": get_desc(c)} for c, s in zip(top_codes, top_scores)],
        "top_3_similar": similar_codes
    }
    return result

# -------------------------
# Evaluation helper
# -------------------------
def evaluate_split(csv_path: str):
    """
    Loads the CSV (must have Code, Description, Keyword),
    builds fused features using saved TF-IDF & BERT embedders, and computes accuracy.
    """
    print(f"Evaluating split: {csv_path}")
    df = load_csv(csv_path)
    if "Description" not in df.columns or "Keyword" not in df.columns or "Code" not in df.columns:
        raise ValueError("CSV must contain columns: Code, Description, Keyword")

    df["Description"] = df["Description"].fillna("")
    df["Keyword"] = df["Keyword"].fillna("")
    texts = (df["Description"] + " " + df["Keyword"]).tolist()
    texts_clean = batch_clean(texts, lowercase=True)

    # load artifacts
    tfidf = load_pickle(os.path.join(config.ARTIFACTS_DIR, "tfidf_pipeline.joblib"))
    le = load_pickle(os.path.join(config.ARTIFACTS_DIR, "label_encoder.joblib"))

    # get saved full-collection embeddings shape for dims
    emb_pub_all = np.load(os.path.join(config.ARTIFACTS_DIR, "emb_pubmed.npy"))
    emb_bio_all = np.load(os.path.join(config.ARTIFACTS_DIR, "emb_bio.npy"))

    tfidf_dim = tfidf.svd.n_components if tfidf.svd else tfidf.vectorizer.max_features
    fusion_input_dim = tfidf_dim + emb_pub_all.shape[1] + emb_bio_all.shape[1]

    # load fusion model
    fusion = FusionModel(input_dim=fusion_input_dim, num_labels=len(le.classes_))
    fusion.load(os.path.join(config.ARTIFACTS_DIR, "fusion_model.pt"))

    # transform inputs
    X_tfidf = tfidf.transform(texts_clean)
    X_tfidf_arr = X_tfidf.toarray() if not isinstance(X_tfidf, np.ndarray) else X_tfidf
    # compute on-the-fly embeddings
    pubmed = BERTEmbedder(config.PUBMED_MODEL, device=config.DEVICE)
    bio = BERTEmbedder(config.BIOBERT_MODEL, device=config.DEVICE)
    emb_pub_q = pubmed.embed(texts_clean, batch_size=8)
    emb_bio_q = bio.embed(texts_clean, batch_size=8)

    X_fused = np.concatenate([X_tfidf_arr, emb_pub_q, emb_bio_q], axis=1)
    preds = fusion.predict(X_fused)
    true_labels = le.transform(df["Code"].tolist())
    acc = accuracy_score(true_labels, preds)
    print(f"Accuracy on {os.path.basename(csv_path)}: {acc:.4f} ({len(df)} examples)")
    return acc

# -------------------------
# CLI friendly
# -------------------------
if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "predict", "eval"], required=True)
    parser.add_argument("--text", type=str, default="")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--eval_csv", type=str, default=None, help="Path to CSV for evaluation")
    args = parser.parse_args()
    if args.mode == "train":
        train_all()
        if args.eval_csv:
            evaluate_split(args.eval_csv)
    elif args.mode == "predict":
        if not args.text:
            raise ValueError("Provide --text for predict mode")
        res = predict_text(args.text)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
            print(f"Saved output to {args.out}")
        else:
            print(json.dumps(res, indent=2, ensure_ascii=False))
    else:  # eval
        if not args.eval_csv:
            raise ValueError("Provide --eval_csv for eval mode")
        evaluate_split(args.eval_csv)
