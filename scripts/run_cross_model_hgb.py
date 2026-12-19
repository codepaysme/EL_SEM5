"""Cross-Model Generalization Experiment: HistGradientBoostingClassifier (LightGBM-equivalent).

Tests whether MetaHPO-C's 22-D X-only fingerprint, surrogate warm-starting, and
Fingerprint-Guided Search-Space Pruning transfer zero-shot to a different GBDT
implementation (HistGradientBoostingClassifier) across 10 unseen datasets x 5 seeds.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from src.confidence.acquisition import (
    HPO_SEARCH_SPACE,
    recommend_hyperparameters,
)
from src.meta_learning.meta_dataset import HPO_PARAMETER_NAMES
from src.confidence.pruning import prune_search_space
from src.data.loader import get_project_root, preprocess_features
from src.features.meta_features import extract_meta_features, meta_features_to_array

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEEDS = [42, 101, 202, 303, 404]
N_TRIALS = 20
N_WARM_START = 5
N_CANDIDATES = 200
N_CV_FOLDS = 3

CROSS_MODEL_DATASETS = [
    "ilpd",
    "diabetes",
    "heart-statlog",
    "hepatitis",
    "blood-transfusion",
    "ionosphere",
    "sonar",
    "kc2",
    "qsar-biodeg",
    "ecoli",
]


def map_xgb_to_hgb_params(xgb_params: Dict[str, Any]) -> Dict[str, Any]:
    """Map canonical 8-D GBDT search space parameters to HistGradientBoostingClassifier."""
    return {
        "max_iter": int(xgb_params["n_estimators"]),
        "max_depth": int(xgb_params["max_depth"]),
        "learning_rate": float(xgb_params["learning_rate"]),
        "min_samples_leaf": max(1, int(xgb_params["min_child_weight"]) * 2),
        "l2_regularization": float(xgb_params["reg_lambda"]),
        "max_features": float(xgb_params["colsample_bytree"]),
    }


def suggest_from_space(trial: optuna.Trial, space: Dict[str, Tuple[Any, Any, str]]) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for name, (low, high, ptype) in space.items():
        if ptype == "int":
            params[name] = trial.suggest_int(name, int(low), int(high))
        elif ptype == "float":
            params[name] = trial.suggest_float(name, float(low), float(high))
        elif ptype == "log_float":
            params[name] = trial.suggest_float(name, float(low), float(high), log=True)
    return params


def evaluate_hgb_cv(
    X_train_df: pd.DataFrame,
    y_train_enc: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    xgb_params: Dict[str, Any],
    seed: int,
) -> float:
    hgb_params = map_xgb_to_hgb_params(xgb_params)
    scores: List[float] = []
    for tr, va in splits:
        X_tr_proc, X_va_proc, _ = preprocess_features(X_train_df.iloc[tr], X_train_df.iloc[va])
        clf = HistGradientBoostingClassifier(random_state=seed, **hgb_params)
        clf.fit(X_tr_proc, y_train_enc[tr])
        y_pred = clf.predict(X_va_proc)
        scores.append(float(f1_score(y_train_enc[va], y_pred, average="macro")))
    return float(np.mean(scores))


def process_hgb_dataset_seed(args: Tuple[str, str, int]) -> List[Dict[str, Any]]:
    dataset_name, csv_path, seed = args
    root = get_project_root()
    meta_model = joblib.load(root / "results" / "experiments" / "meta_learning" / "meta_model.joblib")

    df = pd.read_csv(csv_path)
    X_df = df.drop(columns=["__target__"])
    y_enc = LabelEncoder().fit_transform(df["__target__"].astype(str))

    X_train_df, X_test_df, y_train_enc, y_test_enc = train_test_split(
        X_df, y_enc, test_size=0.20, stratify=y_enc, random_state=seed
    )
    X_train_df = X_train_df.reset_index(drop=True)
    X_test_df = X_test_df.reset_index(drop=True)

    splits = list(StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed).split(X_train_df, y_train_enc))
    meta_dict = extract_meta_features(X_train_df, y=None, dataset_name=dataset_name)
    meta_arr = meta_features_to_array(meta_dict)

    rows = []
    for method in ["hgb_random_search", "hgb_optuna_tpe", "hgb_metahpo_c_pruned"]:
        active_space = HPO_SEARCH_SPACE
        warm_configs: List[Dict[str, Any]] = []
        vol_red = 0.0

        if method == "hgb_metahpo_c_pruned":
            active_space, _, vol_red = prune_search_space(meta_arr)
            rec_df = recommend_hyperparameters(
                meta_model=meta_model,
                dataset_meta_features=meta_arr,
                n_candidates=N_CANDIDATES,
                n_select=N_WARM_START,
                beta=0.1,
                search_space=active_space,
                seed=seed,
            )
            warm_configs = [
                {
                    p: (int(row[p]) if active_space[p][2] == "int" else float(row[p]))
                    for p in HPO_PARAMETER_NAMES
                }
                for _, row in rec_df.iterrows()
            ]

        sampler = optuna.samplers.RandomSampler(seed=seed) if method == "hgb_random_search" else optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        for cfg in warm_configs:
            study.enqueue_trial(cfg)

        trial_scores: List[float] = []
        t0 = time.perf_counter()

        def objective(trial: optuna.Trial) -> float:
            p = suggest_from_space(trial, active_space)
            sc = evaluate_hgb_cv(X_train_df, y_train_enc, splits, p, seed=seed)
            trial_scores.append(sc)
            return sc

        study.optimize(objective, n_trials=N_TRIALS)
        hpo_time = float(time.perf_counter() - t0)

        best_hgb = map_xgb_to_hgb_params(study.best_params)
        X_tr_proc, X_te_proc, _ = preprocess_features(X_train_df, X_test_df)
        clf = HistGradientBoostingClassifier(random_state=seed, **best_hgb)
        clf.fit(X_tr_proc, y_train_enc)
        y_pred = clf.predict(X_te_proc)

        bsf = np.maximum.accumulate(trial_scores)
        rows.append({
            "dataset_name": dataset_name,
            "seed": seed,
            "method": method,
            "best_cv_macro_f1": float(study.best_value),
            "test_macro_f1": float(f1_score(y_test_enc, y_pred, average="macro")),
            "test_accuracy": float(accuracy_score(y_test_enc, y_pred)),
            "bsf_t1": float(bsf[0]),
            "bsf_t5": float(bsf[4]),
            "bsf_t10": float(bsf[9]),
            "bsf_t20": float(bsf[19]),
            "hpo_runtime_seconds": hpo_time,
            "volume_reduction_pct": float(vol_red),
        })
    return rows


def main() -> None:
    root = get_project_root()
    cache_dir = root / "data" / "q1_cache"
    out_dir = root / "results" / "q1_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "q1_cross_model_hgb.csv"

    tasks = []
    for ds in CROSS_MODEL_DATASETS:
        p = cache_dir / f"{ds}.csv"
        if p.exists():
            for seed in SEEDS:
                tasks.append((ds, str(p), seed))

    print(f"Cross-model HistGBDT tasks: {len(tasks)}")
    t0 = time.perf_counter()
    all_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for i, fut in enumerate(concurrent.futures.as_completed([ex.submit(process_hgb_dataset_seed, t) for t in tasks]), 1):
            all_rows.extend(fut.result())
            pd.DataFrame(all_rows).to_csv(out_csv, index=False)
            print(f"[{i}/{len(tasks)}] HistGBDT completed ({time.perf_counter()-t0:.1f}s)")

    print(f"Saved cross-model results -> {out_csv}")


if __name__ == "__main__":
    main()
