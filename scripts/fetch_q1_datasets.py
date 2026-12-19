"""Fetch and cache 20 diverse, authentic OpenML/UCI tabular classification datasets
strictly disjoint from the 7 historical meta-training datasets.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, load_iris, load_wine

from src.data.loader import get_project_root

# Historical meta-training datasets (MUST BE STRICTLY EXCLUDED):
# adult, bank-marketing, credit-g, phoneme, spambase, vehicle, wdbc

# Curated list of 20+ real OpenML / UCI tabular classification datasets
# Chosen for diversity in N (150 - 5000), P (4 - 500), binary & multiclass, and domains.
Q1_OPENML_CANDIDATES = [
    # Existing 4 unseen benchmark datasets (cached or OpenML)
    {"name": "diabetes", "openml_id": 37, "domain": "Clinical (Pima Indians)"},
    {"name": "ilpd", "openml_id": 1480, "domain": "Clinical (Indian Liver Patient)"},
    {"name": "steel-plates-fault", "openml_id": 1504, "domain": "Industrial"},
    {"name": "madelon", "openml_id": 1485, "domain": "High-Dim Feature Selection"},
    # 16+ Additional authentic OpenML datasets (disjoint from the 7 training sets)
    {"name": "blood-transfusion", "openml_id": 1464, "domain": "Clinical"},
    {"name": "haberman", "openml_id": 43, "domain": "Clinical"},
    {"name": "heart-statlog", "openml_id": 53, "domain": "Clinical"},
    {"name": "hepatitis", "openml_id": 55, "domain": "Clinical"},
    {"name": "breast-w", "openml_id": 15, "domain": "Clinical"},
    {"name": "ionosphere", "openml_id": 59, "domain": "Physics/Radar"},
    {"name": "sonar", "openml_id": 40, "domain": "Signal Processing"},
    {"name": "kc2", "openml_id": 1063, "domain": "Software Engineering"},
    {"name": "pc1", "openml_id": 1068, "domain": "Software Engineering"},
    {"name": "qsar-biodeg", "openml_id": 1494, "domain": "Cheminformatics"},
    {"name": "climate-simulation", "openml_id": 1467, "domain": "Climate Science"},
    {"name": "tic-tac-toe", "openml_id": 50, "domain": "Game/Categorical"},
    {"name": "kr-vs-kp", "openml_id": 3, "domain": "Game/Categorical"},
    {"name": "balance-scale", "openml_id": 11, "domain": "Psychology"},
    {"name": "cmc", "openml_id": 23, "domain": "Demographic"},
    {"name": "ecoli", "openml_id": 39, "domain": "Bioinformatics"},
    {"name": "glass", "openml_id": 41, "domain": "Forensics"},
    {"name": "segment", "openml_id": 36, "domain": "Vision"},
]


def fetch_and_cache_q1_datasets() -> None:
    root = get_project_root()
    cache_dir = root / "data" / "q1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for item in Q1_OPENML_CANDIDATES:
        name = item["name"]
        oid = item["openml_id"]
        out_path = cache_dir / f"{name}.csv"
        if out_path.exists():
            df = pd.read_csv(out_path)
            manifest.append({
                "name": name,
                "openml_id": oid,
                "domain": item["domain"],
                "n_samples": int(len(df)),
                "n_features": int(df.shape[1] - 1),
                "n_classes": int(df["__target__"].nunique()),
                "path": str(out_path),
            })
            print(f"[CACHED] {name}: {df.shape[0]}x{df.shape[1]-1} ({df['__target__'].nunique()} classes)")
            continue

        try:
            bunch = fetch_openml(data_id=oid, as_frame=True, parser="auto")
            X = bunch.data.copy()
            y = bunch.target.copy()
            df = X.copy()
            df["__target__"] = y.values
            # Drop rows with missing target
            df = df.dropna(subset=["__target__"]).reset_index(drop=True)
            df.to_csv(out_path, index=False)
            manifest.append({
                "name": name,
                "openml_id": oid,
                "domain": item["domain"],
                "n_samples": int(len(df)),
                "n_features": int(df.shape[1] - 1),
                "n_classes": int(df["__target__"].nunique()),
                "path": str(out_path),
            })
            print(f"[FETCHED] {name} (id={oid}): {df.shape[0]}x{df.shape[1]-1} ({df['__target__'].nunique()} classes)")
        except Exception as e:
            print(f"[FAILED] {name} (id={oid}): {e}")

    manifest_path = cache_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nTotal cached datasets: {len(manifest)} -> {manifest_path}")


if __name__ == "__main__":
    fetch_and_cache_q1_datasets()
