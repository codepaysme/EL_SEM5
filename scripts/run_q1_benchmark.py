"""Q1-Scale Multi-Seed Benchmark, Ablation Study, and Stronger Baseline Runner.

Evaluates 6 methods across 22 unseen OpenML/UCI datasets x 5 random seeds:
1. random_search      : Uniform random sampling (20 trials)
2. optuna_tpe         : Cold-start Optuna TPE (20 trials)
3. nn_meta_warmstart  : Nearest-Neighbor Meta-Warm-Start in 22-D X-only space + TPE
4. metahpo_beta0      : MetaHPO ablation (beta=0.0, no pruning)
5. metahpo_c_noprune  : MetaHPO-C ablation (beta=0.1, no pruning)
6. metahpo_c_pruned   : Full MetaHPO-C + Fingerprint-Guided Search-Space Pruning (beta=0.1)

Outputs results to results/q1_benchmark/ without altering Phase 10-12 artifacts.
"""

import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from src.confidence.acquisition import (
    HPO_SEARCH_SPACE,
    generate_candidate_configs,
    recommend_hyperparameters,
)
from src.confidence.pruning import prune_search_space
from src.data.loader import get_project_root, preprocess_features
from src.features.meta_features import (
    X_ONLY_META_FEATURE_NAMES,
    extract_meta_features,
    meta_features_to_array,
)
from src.hpo.optimizer import evaluate_fold
from src.meta_learning.meta_dataset import HPO_PARAMETER_NAMES

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEEDS = [42, 101, 202, 303, 404]
N_TRIALS = 20
N_WARM_START = 5
N_CANDIDATES = 200
N_CV_FOLDS = 3


def suggest_from_space(
    trial: optuna.Trial,
    space: Dict[str, Tuple[Any, Any, str]],
) -> Dict[str, Any]:
    """Sample XGBoost params from an arbitrary (possibly pruned) search space."""
    params: Dict[str, Any] = {}
    for name, (low, high, ptype) in space.items():
        if ptype == "int":
            params[name] = trial.suggest_int(name, int(low), int(high))
        elif ptype == "float":
            params[name] = trial.suggest_float(name, float(low), float(high))
        elif ptype == "log_float":
            params[name] = trial.suggest_float(name, float(low), float(high), log=True)
        else:
            raise ValueError(f"Unsupported param type: {ptype}")
    return params


def evaluate_cv(
    X_train_df: pd.DataFrame,
    y_train_enc: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    params: Dict[str, Any],
    seed: int,
) -> Tuple[float, float]:
    t0 = time.perf_counter()
    scores = [
        evaluate_fold(
            X_train_df.iloc[tr],
            y_train_enc[tr],
            X_train_df.iloc[va],
            y_train_enc[va],
            params=params,
            random_state=seed,
        )
        for tr, va in splits
    ]
    return float(np.mean(scores)), float(time.perf_counter() - t0)


def evaluate_test(
    X_train_df: pd.DataFrame,
    y_train_enc: np.ndarray,
    X_test_df: pd.DataFrame,
    y_test_enc: np.ndarray,
    best_params: Dict[str, Any],
    seed: int,
) -> Tuple[float, float]:
    X_tr_proc, X_te_proc, _ = preprocess_features(X_train_df, X_test_df)
    num_classes = len(np.unique(y_train_enc))
    objective = "binary:logistic" if num_classes == 2 else "multi:softprob"
    clf = XGBClassifier(
        objective=objective,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
        **best_params,
    )
    clf.fit(X_tr_proc, y_train_enc)
    y_pred = clf.predict(X_te_proc)
    return (
        float(f1_score(y_test_enc, y_pred, average="macro")),
        float(accuracy_score(y_test_enc, y_pred)),
    )


def get_nn_warm_start_configs(
    target_meta_arr: np.ndarray,
    meta_df: pd.DataFrame,
    n_select: int = 5,
) -> List[Dict[str, Any]]:
    """Nearest-Neighbor Meta-Warm-Start baseline in standardized 22-D X-only space."""
    ds_meta = meta_df.groupby("dataset_name")[X_ONLY_META_FEATURE_NAMES].first()
    scaler = StandardScaler()
    hist_scaled = scaler.fit_transform(ds_meta.values)
    target_scaled = scaler.transform(target_meta_arr.reshape(1, -1))
    dists = np.linalg.norm(hist_scaled - target_scaled, axis=1)
    nearest_ds = ds_meta.index[int(np.argmin(dists))]

    top_rows = (
        meta_df[meta_df["dataset_name"] == nearest_ds]
        .sort_values("cv_macro_f1", ascending=False)
        .head(n_select)
    )
    configs: List[Dict[str, Any]] = []
    for _, row in top_rows.iterrows():
        cfg: Dict[str, Any] = {}
        for p in HPO_PARAMETER_NAMES:
            low, high, ptype = HPO_SEARCH_SPACE[p]
            val = row[p]
            if ptype == "int":
                cfg[p] = int(np.clip(round(val), int(low), int(high)))
            else:
                cfg[p] = float(np.clip(val, float(low), float(high)))
        configs.append(cfg)
    return configs


def run_single_method(
    dataset_name: str,
    method: str,
    X_train_df: pd.DataFrame,
    y_train_enc: np.ndarray,
    X_test_df: pd.DataFrame,
    y_test_enc: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    meta_arr: np.ndarray,
    meta_model: Any,
    meta_df: pd.DataFrame,
    seed: int,
) -> Dict[str, Any]:
    """Run one 20-trial HPO study for a given (dataset, seed, method)."""
    t_overhead_start = time.perf_counter()
    active_space = HPO_SEARCH_SPACE
    vol_reduction = 0.0
    n_rules = 0
    warm_configs: List[Dict[str, Any]] = []

    if method == "nn_meta_warmstart":
        warm_configs = get_nn_warm_start_configs(meta_arr, meta_df, n_select=N_WARM_START)
    elif method in ("metahpo_beta0", "metahpo_c_noprune", "metahpo_c_pruned"):
        beta = 0.0 if method == "metahpo_beta0" else 0.1
        if method == "metahpo_c_pruned":
            active_space, triggered_rules, vol_reduction = prune_search_space(meta_arr)
            n_rules = len(triggered_rules)
        rec_df = recommend_hyperparameters(
            meta_model=meta_model,
            dataset_meta_features=meta_arr,
            n_candidates=N_CANDIDATES,
            n_select=N_WARM_START,
            beta=beta,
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

    overhead_sec = float(time.perf_counter() - t_overhead_start)

    if method == "random_search":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    else:
        sampler = optuna.samplers.TPESampler(seed=seed)

    study = optuna.create_study(direction="maximize", sampler=sampler)
    for cfg in warm_configs:
        study.enqueue_trial(cfg)

    trial_scores: List[float] = []
    hpo_time = 0.0

    def objective(trial: optuna.Trial) -> float:
        nonlocal hpo_time
        params = suggest_from_space(trial, active_space)
        score, dur = evaluate_cv(X_train_df, y_train_enc, splits, params, seed=seed)
        hpo_time += dur
        trial_scores.append(score)
        return score

    study.optimize(objective, n_trials=N_TRIALS)

    best_cv = float(study.best_value)
    best_trial_num = int(study.best_trial.number)
    best_params = dict(study.best_params)

    test_f1, test_acc = evaluate_test(
        X_train_df, y_train_enc, X_test_df, y_test_enc, best_params, seed=seed
    )

    bsf = np.maximum.accumulate(trial_scores)
    return {
        "dataset_name": dataset_name,
        "seed": seed,
        "method": method,
        "best_cv_macro_f1": best_cv,
        "best_trial_number": best_trial_num,
        "test_macro_f1": test_f1,
        "test_accuracy": test_acc,
        "bsf_t1": float(bsf[0]),
        "bsf_t5": float(bsf[min(4, len(bsf) - 1)]),
        "bsf_t10": float(bsf[min(9, len(bsf) - 1)]),
        "bsf_t20": float(bsf[min(19, len(bsf) - 1)]),
        "hpo_runtime_seconds": float(hpo_time),
        "overhead_seconds": overhead_sec,
        "total_runtime_seconds": float(hpo_time + overhead_sec),
        "volume_reduction_pct": float(vol_reduction),
        "n_triggered_rules": int(n_rules),
    }


def process_dataset_seed(args: Tuple[str, str, int]) -> List[Dict[str, Any]]:
    """Worker function for one (dataset, seed) across all 6 methods."""
    dataset_name, csv_path, seed = args
    root = get_project_root()
    meta_model = joblib.load(root / "results" / "experiments" / "meta_learning" / "meta_model.joblib")
    meta_df = pd.read_csv(root / "results" / "experiments" / "meta_learning" / "meta_dataset.csv")

    df = pd.read_csv(csv_path)
    X_df = df.drop(columns=["__target__"])
    y_raw = df["__target__"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw.astype(str))

    X_train_df, X_test_df, y_train_enc, y_test_enc = train_test_split(
        X_df, y_enc, test_size=0.20, stratify=y_enc, random_state=seed
    )
    X_train_df = X_train_df.reset_index(drop=True)
    X_test_df = X_test_df.reset_index(drop=True)

    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
    splits = list(skf.split(X_train_df, y_train_enc))

    # Extract 22 X-only meta-features strictly on training X (y=None)
    meta_dict = extract_meta_features(X_train_df, y=None, dataset_name=dataset_name)
    meta_arr = meta_features_to_array(meta_dict)

    methods = [
        "random_search",
        "optuna_tpe",
        "nn_meta_warmstart",
        "metahpo_beta0",
        "metahpo_c_noprune",
        "metahpo_c_pruned",
    ]
    rows = []
    for m in methods:
        row = run_single_method(
            dataset_name=dataset_name,
            method=m,
            X_train_df=X_train_df,
            y_train_enc=y_train_enc,
            X_test_df=X_test_df,
            y_test_enc=y_test_enc,
            splits=splits,
            meta_arr=meta_arr,
            meta_model=meta_model,
            meta_df=meta_df,
            seed=seed,
        )
        rows.append(row)
    return rows


def main() -> None:
    root = get_project_root()
    manifest_path = root / "data" / "q1_cache" / "manifest.json"
    out_dir = root / "results" / "q1_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "q1_summary_all_runs.csv"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    completed_keys = set()
    existing_rows: List[Dict[str, Any]] = []
    if out_csv.exists():
        df_ex = pd.read_csv(out_csv)
        existing_rows = df_ex.to_dict("records")
        for _, r in df_ex.iterrows():
            completed_keys.add((r["dataset_name"], int(r["seed"])))

    tasks = []
    for item in manifest:
        for seed in SEEDS:
            if (item["name"], seed) not in completed_keys:
                tasks.append((item["name"], item["path"], seed))

    print(f"Total dataset-seed pairs: {len(manifest) * len(SEEDS)}, Remaining: {len(tasks)}")
    if not tasks:
        print("All Q1 benchmark runs already completed.")
        return

    t0 = time.perf_counter()
    all_rows = list(existing_rows)

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as executor:
        future_to_task = {executor.submit(process_dataset_seed, t): t for t in tasks}
        done_count = 0
        for fut in concurrent.futures.as_completed(future_to_task):
            t = future_to_task[fut]
            done_count += 1
            try:
                rows = fut.result()
                all_rows.extend(rows)
                pd.DataFrame(all_rows).to_csv(out_csv, index=False)
                print(f"[{done_count}/{len(tasks)}] Completed {t[0]} (seed={t[2]}) in {time.perf_counter() - t0:.1f}s")
            except Exception as e:
                print(f"[{done_count}/{len(tasks)}] FAILED {t[0]} (seed={t[2]}): {e}")

    print(f"\nFinished Q1 XGBoost benchmark in {time.perf_counter() - t0:.1f}s -> {out_csv}")


if __name__ == "__main__":
    main()
