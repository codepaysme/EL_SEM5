"""Meta-Feature Subset Ablation (k = 1, 5, 10, 15, 22) for MetaHPO-C.

Evaluates both:
1. Surrogate LODO metrics (MAE, RMSE, R2, uncertainty Spearman r_s) on 140 historical trials.
2. End-to-end downstream HPO across 22 unseen OpenML datasets x 5 seeds (Trial 5, Trial 10, Trial 20, Held-Out Test Macro-F1).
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

import numpy as np
import optuna
import pandas as pd
from scipy.stats import friedmanchisquare, pearsonr, rankdata, spearmanr, studentized_range, wilcoxon
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.confidence.acquisition import HPO_SEARCH_SPACE, generate_candidate_configs
from src.confidence.uncertainty import predict_with_uncertainty
from src.data.loader import get_project_root, preprocess_features
from src.features.meta_features import X_ONLY_META_FEATURE_NAMES, extract_meta_features, meta_features_to_array
from src.hpo.optimizer import evaluate_fold
from src.meta_learning.meta_dataset import HPO_PARAMETER_NAMES

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEEDS = [42, 101, 202, 303, 404]
N_TRIALS = 20
N_WARM_START = 5
N_CANDIDATES = 200
N_CV_FOLDS = 3
BETA = 0.1

# 5 nested X-only meta-feature subsets
META_SUBSETS: Dict[int, List[str]] = {
    1: ["n_samples"],
    5: [
        "n_samples",
        "n_features",
        "feature_to_sample_ratio",
        "log_n_samples",
        "log_n_features",
    ],
    10: [
        "n_samples",
        "n_features",
        "feature_to_sample_ratio",
        "log_n_samples",
        "log_n_features",
        "missing_value_ratio",
        "features_with_missing_ratio",
        "mean_absolute_correlation",
        "max_absolute_correlation",
        "mean_coefficient_of_variation",
    ],
    15: [
        "n_samples",
        "n_features",
        "feature_to_sample_ratio",
        "log_n_samples",
        "log_n_features",
        "missing_value_ratio",
        "features_with_missing_ratio",
        "mean_absolute_correlation",
        "max_absolute_correlation",
        "mean_coefficient_of_variation",
        "numeric_feature_count",
        "numeric_feature_ratio",
        "categorical_feature_count",
        "categorical_feature_ratio",
        "mean_categorical_cardinality",
    ],
    22: list(X_ONLY_META_FEATURE_NAMES),
}


def run_lodo_surrogate_eval(meta_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate LODO surrogate accuracy for k = 1, 5, 10, 15, 22."""
    datasets = sorted(meta_df["dataset_name"].unique().tolist())
    rows = []

    for k, feat_cols in META_SUBSETS.items():
        input_cols = feat_cols + HPO_PARAMETER_NAMES
        y_true_all, y_pred_all, u_all = [], [], []

        for holdout_ds in datasets:
            tr_df = meta_df[meta_df["dataset_name"] != holdout_ds]
            te_df = meta_df[meta_df["dataset_name"] == holdout_ds]

            model = ExtraTreesRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=1,
            )
            model.fit(tr_df[input_cols].to_numpy(), tr_df["cv_macro_f1"].to_numpy())
            up = predict_with_uncertainty(model, te_df[input_cols].to_numpy())

            y_true_all.extend(te_df["cv_macro_f1"].to_numpy().tolist())
            y_pred_all.extend(up.mean.tolist())
            u_all.extend(up.std.tolist())

        y_true_arr = np.asarray(y_true_all)
        y_pred_arr = np.asarray(y_pred_all)
        u_arr = np.asarray(u_all)
        abs_err = np.abs(y_true_arr - y_pred_arr)
        rs, p_rs = spearmanr(u_arr, abs_err)
        rp, _ = pearsonr(u_arr, abs_err)

        rows.append({
            "k_meta_features": k,
            "lodo_mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
            "lodo_rmse": float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))),
            "lodo_r2": float(r2_score(y_true_arr, y_pred_arr)),
            "mean_uncertainty_u": float(np.mean(u_arr)),
            "spearman_u_vs_err": float(rs),
            "spearman_pval": float(p_rs),
            "pearson_u_vs_err": float(rp),
        })
    return pd.DataFrame(rows)


def train_subset_models(meta_df: pd.DataFrame) -> Dict[int, ExtraTreesRegressor]:
    """Train 300-tree ExtraTrees surrogates on 140 historical rows for each k."""
    models: Dict[int, ExtraTreesRegressor] = {}
    y = meta_df["cv_macro_f1"].to_numpy()
    for k, feat_cols in META_SUBSETS.items():
        input_cols = feat_cols + HPO_PARAMETER_NAMES
        m = ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        )
        m.fit(meta_df[input_cols].to_numpy(), y)
        models[k] = m
    return models


def suggest_from_space(trial: optuna.Trial) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for name, (low, high, ptype) in HPO_SEARCH_SPACE.items():
        if ptype == "int":
            params[name] = trial.suggest_int(name, int(low), int(high))
        elif ptype == "float":
            params[name] = trial.suggest_float(name, float(low), float(high))
        elif ptype == "log_float":
            params[name] = trial.suggest_float(name, float(low), float(high), log=True)
    return params


def process_dataset_seed(args: Tuple[str, str, int]) -> List[Dict[str, Any]]:
    dataset_name, csv_path, seed = args
    root = get_project_root()
    meta_df = pd.read_csv(root / "results" / "experiments" / "meta_learning" / "meta_dataset.csv")
    models = train_subset_models(meta_df)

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
    m_arr = meta_features_to_array(meta_dict)
    idx_map = {name: i for i, name in enumerate(X_ONLY_META_FEATURE_NAMES)}

    candidates = generate_candidate_configs(n_candidates=N_CANDIDATES, search_space=HPO_SEARCH_SPACE, seed=seed)
    cand_df = pd.DataFrame(candidates)[HPO_PARAMETER_NAMES]

    rows: List[Dict[str, Any]] = []
    for k, feat_cols in META_SUBSETS.items():
        # Build (200, k + 8) candidate matrix
        m_vals = np.array([[float(m_arr[idx_map[c]]) for c in feat_cols]], dtype=np.float64)
        m_rep = np.repeat(m_vals, len(candidates), axis=0)
        X_cand = np.hstack([m_rep, cand_df.to_numpy(dtype=np.float64)])

        up = predict_with_uncertainty(models[k], X_cand)
        acq = up.mean + BETA * up.std
        top_idx = np.argsort(-acq)[:N_WARM_START]
        warm_configs = [candidates[int(idx)] for idx in top_idx]

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        for cfg in warm_configs:
            study.enqueue_trial(cfg)

        trial_scores: List[float] = []
        t0 = time.perf_counter()

        def objective(trial: optuna.Trial) -> float:
            p = suggest_from_space(trial)
            fold_scores = [
                evaluate_fold(
                    X_train_df.iloc[tr],
                    y_train_enc[tr],
                    X_train_df.iloc[va],
                    y_train_enc[va],
                    params=p,
                    random_state=seed,
                )
                for tr, va in splits
            ]
            sc = float(np.mean(fold_scores))
            trial_scores.append(sc)
            return sc

        study.optimize(objective, n_trials=N_TRIALS)
        hpo_time = float(time.perf_counter() - t0)

        # Evaluate best params on held-out test split
        X_tr_proc, X_te_proc, _ = preprocess_features(X_train_df, X_test_df)
        num_classes = len(np.unique(y_train_enc))
        obj = "binary:logistic" if num_classes == 2 else "multi:softprob"
        clf = XGBClassifier(
            objective=obj,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
            **study.best_params,
        )
        clf.fit(X_tr_proc, y_train_enc)
        y_pred = clf.predict(X_te_proc)

        bsf = np.maximum.accumulate(trial_scores)
        rows.append({
            "dataset_name": dataset_name,
            "seed": seed,
            "k_meta_features": k,
            "best_cv_macro_f1": float(study.best_value),
            "test_macro_f1": float(f1_score(y_test_enc, y_pred, average="macro")),
            "test_accuracy": float(accuracy_score(y_test_enc, y_pred)),
            "bsf_t1": float(bsf[0]),
            "bsf_t5": float(bsf[4]),
            "bsf_t10": float(bsf[9]),
            "bsf_t20": float(bsf[19]),
            "hpo_runtime_seconds": hpo_time,
        })
    return rows


def main() -> None:
    root = get_project_root()
    out_dir = root / "results" / "q1_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(root / "results" / "experiments" / "meta_learning" / "meta_dataset.csv")

    # 1. Surrogate LODO metrics
    lodo_df = run_lodo_surrogate_eval(meta_df)
    lodo_df.to_csv(out_dir / "q1_metafeature_lodo_ablation.csv", index=False)
    print("=== LODO Surrogate Metrics (140 Historical Trials) ===")
    print(lodo_df.to_string(index=False))

    # 2. Downstream 22-dataset x 5-seed HPO runs
    manifest = json.loads((root / "data" / "q1_cache" / "manifest.json").read_text(encoding="utf-8"))
    # Run smaller/medium datasets first, madelon last so parallel workers stay busy
    manifest_sorted = sorted(manifest, key=lambda x: x["n_samples"] * x["n_features"])

    out_csv = out_dir / "q1_metafeature_ablation_runs.csv"
    completed = set()
    all_rows: List[Dict[str, Any]] = []
    if out_csv.exists():
        ex = pd.read_csv(out_csv)
        all_rows = ex.to_dict("records")
        for _, r in ex.iterrows():
            completed.add((r["dataset_name"], int(r["seed"])))

    tasks = [
        (item["name"], item["path"], seed)
        for item in manifest_sorted
        for seed in SEEDS
        if (item["name"], seed) not in completed
    ]
    print(f"\nDownstream HPO tasks: {len(manifest) * len(SEEDS)}, Remaining: {len(tasks)}")

    t0 = time.perf_counter()
    if tasks:
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(process_dataset_seed, t): t for t in tasks}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                t = futs[fut]
                all_rows.extend(fut.result())
                pd.DataFrame(all_rows).to_csv(out_csv, index=False)
                print(f"[{i}/{len(tasks)}] Completed {t[0]} (seed={t[2]}) in {time.perf_counter()-t0:.1f}s")

    # 3. Aggregate summary + Friedman / Nemenyi
    df_all = pd.read_csv(out_csv)
    ks = [1, 5, 10, 15, 22]
    summary_rows = []
    for metric in ["bsf_t5", "bsf_t10", "best_cv_macro_f1", "test_macro_f1"]:
        ds_m = df_all.groupby(["dataset_name", "k_meta_features"])[metric].mean().unstack("k_meta_features")[ks]
        ranks = ds_m.apply(lambda r: rankdata(-r.values, method="average"), axis=1, result_type="expand")
        ranks.columns = ks
        stat, fp = friedmanchisquare(*[ds_m[k].values for k in ks])
        for k in ks:
            summary_rows.append({
                "metric": metric,
                "k_meta_features": k,
                "mean_score": float(ds_m[k].mean()),
                "avg_rank": float(ranks[k].mean()),
                "friedman_stat": float(stat),
                "friedman_p": float(fp),
            })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "q1_metafeature_ablation_summary.csv", index=False)
    print("\n=== Downstream 22-Dataset x 5-Seed Summary ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
