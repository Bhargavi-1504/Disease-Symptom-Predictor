
import argparse
import numpy as np
from utils import load_artifacts, symptoms_to_vector

def predict_cli(symptom_str: str, artifacts_dir: str, topk: int):
    model, le, mlb = load_artifacts(artifacts_dir)
    symptoms = [s.strip() for s in symptom_str.split(",") if s.strip()]
    X = symptoms_to_vector(symptoms, mlb)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
    else:
        # Fallback: pseudo-probabilities from decision_function or uniform
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X)
            # Convert to positive scores
            scores = scores - scores.min() + 1e-6
            probs = scores / scores.sum()
        else:
            probs = np.ones(len(le.classes_)) / len(le.classes_)
    idx = np.argsort(probs)[::-1][:topk]
    labels = le.inverse_transform(idx)
    return list(zip(labels, (probs[idx] * 100).round(1)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symptoms", required=True, help="Comma-separated symptoms (use exact names from training)")
    parser.add_argument("--artifacts", default=None, help="Path to artifacts dir (default: project artifacts)")
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()
    preds = predict_cli(args.symptoms, args.artifacts, args.topk)
    for label, pct in preds:
        print(f"{label}: {pct:.1f}%")
