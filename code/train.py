
import os
import pickle
import argparse
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

def preprocess(data_path: str):
    df = pd.read_csv(data_path)
    # Identify symptom columns (Symptom_1 ... Symptom_17) and target (Disease)
    symptom_cols = [c for c in df.columns if c.lower().startswith("symptom_")]
    y = df["Disease"].astype(str)

    # Create list of symptoms per row
    symptom_lists = []
    for _, row in df[symptom_cols].iterrows():
        items = [str(x).strip() for x in row.values if isinstance(x, str) and x.strip() and x.lower() != "nan"]
        symptom_lists.append(items)

    # Encode X using MultiLabelBinarizer
    mlb = MultiLabelBinarizer()
    X = mlb.fit_transform(symptom_lists)

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    return X, y_enc, le, mlb

def main(data_path: str, outdir: str):
    X, y, le, mlb = preprocess(data_path)

    # Split to see basic metrics (optional)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train
    clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Validation accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Save artifacts
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "model.pkl"), "wb") as f:
        pickle.dump(clf, f)
    with open(os.path.join(outdir, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    with open(os.path.join(outdir, "symptoms_encoder.pkl"), "wb") as f:
        pickle.dump(mlb, f)
    print(f"Saved model and encoders to: {outdir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "dataset.csv"))
    parser.add_argument("--outdir", type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts"))
    args = parser.parse_args()
    main(args.data, args.outdir)
