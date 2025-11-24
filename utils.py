# utils.py
# IO helpers and basic text cleaning utilities.

import os
import json
import joblib
import pandas as pd
import re
from typing import List, Dict

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def save_csv(df: pd.DataFrame, path: str):
    ensure_dir(os.path.dirname(path))
    df.to_csv(path, index=False)

def save_json(obj: dict, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_pickle(obj, path: str):
    ensure_dir(os.path.dirname(path))
    joblib.dump(obj, path)

def load_pickle(path: str):
    return joblib.load(path)

# -------------------------
# Text cleaning utilities
# -------------------------
# Keep it conservative for BERT: lowercase optionally and basic normalization.

_MEDICAL_PUNCT_RE = re.compile(r"([A-Za-z0-9])[-/](?=[A-Za-z0-9])")  # keep hyphenated tokens

def normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def clean_text(text: str, lowercase: bool = True, expand_abbrev: Dict[str, str] = None) -> str:
    if not isinstance(text, str):
        return ""
    s = text.strip()
    # normalize unicode spaces etc
    s = normalize_whitespace(s)
    # preserve medical joins like "IL-6" but normalize slashes/hyphens where safe
    s = _MEDICAL_PUNCT_RE.sub(r"\1-", s)
    # remove weird control characters
    s = re.sub(r"[\x00-\x1f\x7f]", " ", s)
    if expand_abbrev and isinstance(expand_abbrev, dict):
        # naive replace whole-word abbreviations
        for a, full in expand_abbrev.items():
            s = re.sub(rf"\b{re.escape(a)}\b", full, s, flags=re.IGNORECASE)
    if lowercase:
        s = s.lower()
    s = normalize_whitespace(s)
    return s

def batch_clean(texts: List[str], **kwargs) -> List[str]:
    return [clean_text(t, **kwargs) for t in texts]
