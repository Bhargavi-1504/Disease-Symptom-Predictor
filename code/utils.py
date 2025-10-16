
import os
import pickle
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict

def _project_paths() -> Dict[str, str]:
    """Resolve project paths relative to this file (code/)."""
    here = os.path.dirname(__file__)
    root = os.path.abspath(os.path.join(here, os.pardir))
    return {
        "root": root,
        "artifacts": os.path.join(root, "artifacts"),
        "data": os.path.join(root, "data"),
    }

def load_artifacts(artifacts_dir: str | None = None):
    paths = _project_paths()
    if artifacts_dir is None:
        artifacts_dir = paths["artifacts"]
    model_path = os.path.join(artifacts_dir, "model.pkl")
    le_path = os.path.join(artifacts_dir, "label_encoder.pkl")
    mlb_path = os.path.join(artifacts_dir, "symptoms_encoder.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(le_path, "rb") as f:
        label_enc = pickle.load(f)
    with open(mlb_path, "rb") as f:
        mlb = pickle.load(f)
    return model, label_enc, mlb

def symptoms_to_vector(symptoms: List[str], mlb) -> np.ndarray:
    """Convert list of symptom names into a 2D vector (1 x n_features)."""
    classes = list(mlb.classes_)
    index = {name: i for i, name in enumerate(classes)}
    vec = np.zeros(len(classes), dtype=int)
    for s in symptoms:
        s = (s or "").strip()
        if not s:
            continue
        if s in index:
            vec[index[s]] = 1
    return vec.reshape(1, -1)

def load_knowledge(data_dir: str | None = None):
    """Load disease descriptions and precautions as dictionaries keyed by disease."""
    paths = _project_paths()
    if data_dir is None:
        data_dir = paths["data"]
    desc_df = pd.read_csv(os.path.join(data_dir, "symptom_Description.csv"))
    prec_df = pd.read_csv(os.path.join(data_dir, "symptom_precaution.csv"))
    desc_map = dict(zip(desc_df["Disease"], desc_df["Description"]))
    prec_map = {}
    for _, row in prec_df.iterrows():
        disease = row["Disease"]
        steps = []
        for i in range(1, 5):
            val = row.get(f"Precaution_{i}")
            if isinstance(val, str) and val.strip():
                steps.append(val.strip())
        prec_map[disease] = steps
    return desc_map, prec_map
