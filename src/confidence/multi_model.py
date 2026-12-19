"""Multi-algorithm hyperparameter recommendation engine for MetaHPO-C.

Supports:
1. XGBoost (XGBClassifier) - 300-tree ExtraTrees surrogate + acquisition
2. HistGradientBoosting (HistGradientBoostingClassifier) - zero-shot transfer
3. Random Forest (RandomForestClassifier) - 22-D fingerprint-guided classical configurator
4. Logistic Regression (LogisticRegression) - 22-D fingerprint-guided linear configurator
5. Support Vector Machine (SVC) - 22-D fingerprint-guided kernel configurator
"""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from src.features.meta_features import X_ONLY_META_FEATURE_NAMES

SUPPORTED_ALGORITHMS: List[str] = [
    "XGBoost (XGBClassifier)",
    "HistGradientBoosting (LightGBM-style)",
    "Random Forest (Classical)",
    "Logistic Regression (Classical)",
    "Support Vector Machine (SVC)",
]


def _meta_to_dict(meta_features: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(meta_features, dtype=np.float64).flatten()
    return {name: float(arr[i]) for i, name in enumerate(X_ONLY_META_FEATURE_NAMES)}


def recommend_best_algorithm(meta_features: np.ndarray) -> Tuple[str, str, List[Tuple[str, str]]]:
    """Recommend the most suitable ML algorithm for a dataset using its 22-D X-only fingerprint.

    Returns
    -------
    best_algo : str
        Top recommended algorithm name matching SUPPORTED_ALGORITHMS.
    reason : str
        Concise geometric explanation based on N, P/N, missingness, and correlation.
    ranked_notes : list of (algo, note)
        Suitability notes across algorithms.
    """
    m = _meta_to_dict(meta_features)
    n = m["n_samples"]
    p = m["n_features"]
    p_n = m["feature_to_sample_ratio"]
    miss = m["missing_value_ratio"]
    corr = m["mean_absolute_correlation"]
    cat_ratio = m["categorical_feature_ratio"]

    if miss > 0.01:
        best = "XGBoost (XGBClassifier)"
        reason = (
            f"Dataset has {miss:.2%} missing values and {int(n):,} rows. "
            "XGBoost handles missing entries natively via learned default split directions."
        )
    elif n < 250 and p_n > 0.08:
        best = "Logistic Regression (Classical)"
        reason = (
            f"Very small/wide geometry (N={int(n)}, P={int(p)}, P/N={p_n:.3f}). "
            "L2-regularized Logistic Regression avoids tree memorization on sparse rows."
        )
    elif n < 400 and p <= 15:
        best = "Random Forest (Classical)"
        reason = (
            f"Small low-dimensional dataset (N={int(n)}, P={int(p)}). "
            "Bagged Random Forest trees provide stable variance reduction without aggressive boosting."
        )
    elif n < 500 and p > 15 and cat_ratio == 0.0:
        best = "Support Vector Machine (SVC)"
        reason = (
            f"Medium-small continuous high-dimensional space (N={int(n)}, P={int(p)}, P/N={p_n:.3f}). "
            "RBF-kernel SVM constructs smooth max-margin boundaries without overfitting individual splits."
        )
    elif n >= 1500 and cat_ratio < 0.2:
        best = "HistGradientBoosting (LightGBM-style)"
        reason = (
            f"Larger numeric tabular matrix (N={int(n):,}, P={int(p)}). "
            "Histogram-binned gradient boosting trains fast while matching XGBoost accuracy."
        )
    else:
        best = "XGBoost (XGBClassifier)"
        reason = (
            f"Well-suited tabular regime (N={int(n):,}, P={int(p)}, mean |r|={corr:.2f}). "
            "MetaHPO-C's 300-tree surrogate provides direct confidence-aware warm-starting for XGBoost."
        )

    notes = [
        ("XGBoost (XGBClassifier)", "Strong all-rounder; backed by MetaHPO-C's 300-tree surrogate."),
        ("HistGradientBoosting (LightGBM-style)", "Fast histogram GBDT for N >= 1,500; zero-shot mapped from MetaHPO-C."),
        ("Random Forest (Classical)", "Low-variance bagging baseline for small/noisy clinical tables."),
        ("Logistic Regression (Classical)", "Best linear baseline when P/N is high or features are collinear."),
        ("Support Vector Machine (SVC)", "Effective margin classifier on small/medium continuous datasets (N < 1,500)."),
    ]
    return best, reason, notes


def explain_recommendation_reasoning(
    algorithm: str,
    top_row: Dict[str, Any],
    meta_features: np.ndarray,
) -> List[str]:
    """Generate concise, data-grounded bullet reasons for why the algorithm & Rank #1 params fit."""
    m = _meta_to_dict(meta_features)
    n = int(m["n_samples"])
    p = int(m["n_features"])
    p_n = m["feature_to_sample_ratio"]
    miss = m["missing_value_ratio"]
    corr = m["mean_absolute_correlation"]

    reasons: List[str] = [
        f"<b>Dataset Geometry:</b> <code>N={n:,}</code>, <code>P={p}</code> (<code>P/N={p_n:.3f}</code>), missingness <code>{miss:.2%}</code>, mean correlation <code>|r|={corr:.2f}</code>."
    ]
    if algorithm == "XGBoost (XGBClassifier)":
        depth = int(top_row.get("max_depth", 4))
        lr = float(top_row.get("learning_rate", 0.1))
        col = float(top_row.get("colsample_bytree", 0.8))
        reasons.append(
            f"<b>Why {algorithm}:</b> Selected by MetaHPO-C's 300-tree surrogate (predicted Macro-F1 <code>{top_row.get('predicted_cv_macro_f1', 0):.3f}</code>, uncertainty <code>{top_row.get('prediction_uncertainty', 0):.3f}</code>)."
        )
        reasons.append(
            f"<b>Why These Parameters:</b> <code>max_depth={depth}</code> balances tree complexity against <code>N={n:,}</code>, <code>learning_rate={lr:.3f}</code> stabilizes gradient steps, and <code>colsample_bytree={col:.2f}</code> decorrelates feature splits."
        )
    elif algorithm == "HistGradientBoosting (LightGBM-style)":
        reasons.append("<b>Why HistGradientBoosting:</b> Histogram binning scales fast on larger numeric matrices and transfers MetaHPO-C's Top-5 XGBoost settings zero-shot.")
        reasons.append(f"<b>Why These Parameters:</b> <code>max_depth={int(top_row.get('max_depth', 4))}</code>, <code>learning_rate={float(top_row.get('learning_rate', 0.1)):.3f}</code>, and <code>min_samples_leaf={int(top_row.get('min_samples_leaf', 4))}</code> prevent leaf memorization.")
    elif algorithm == "Random Forest (Classical)":
        reasons.append("<b>Why Random Forest:</b> Bagged trees reduce variance cleanly on smaller or noisy tabular sets without boosting overfitting.")
        reasons.append(f"<b>Why These Parameters:</b> <code>max_depth={int(top_row.get('max_depth', 6))}</code> and <code>max_features={top_row.get('max_features')}</code> enforce diverse splits across <code>P={p}</code> features.")
    elif algorithm == "Logistic Regression (Classical)":
        reasons.append("<b>Why Logistic Regression:</b> High-bias linear boundary with L2 regularization resists overfitting when sample count is small relative to features.")
        reasons.append(f"<b>Why These Parameters:</b> <code>C={float(top_row.get('C', 1.0)):.3f}</code> and <code>solver='{top_row.get('solver')}'</code> control coefficient shrinkage under collinearity <code>|r|={corr:.2f}</code>.")
    else:
        reasons.append("<b>Why SVC:</b> Margin-based boundary handles continuous feature spaces effectively when <code>N &lt; 1,500</code>.")
        reasons.append(f"<b>Why These Parameters:</b> <code>kernel='{top_row.get('kernel')}'</code> and <code>C={float(top_row.get('C', 1.0)):.3f}</code> match the <code>P/N={p_n:.3f}</code> aspect ratio.")
    return reasons


def map_xgb_df_to_histgb(df_xgb: pd.DataFrame) -> pd.DataFrame:
    """Zero-shot map Top-5 XGBoost recommendations to HistGradientBoostingClassifier."""
    rows: List[Dict[str, Any]] = []
    for _, r in df_xgb.iterrows():
        rows.append({
            "Rank": int(r["Rank"]),
            "max_iter": int(r["n_estimators"]),
            "max_depth": int(r["max_depth"]),
            "learning_rate": round(float(r["learning_rate"]), 4),
            "min_samples_leaf": max(1, int(r["min_child_weight"]) * 2),
            "l2_regularization": round(float(r["reg_lambda"]), 4),
            "max_features": round(float(r["colsample_bytree"]), 4),
            "source_acq_score": round(float(r["acquisition_score"]), 4),
        })
    return pd.DataFrame(rows)


def recommend_classical_configs(
    algorithm: str,
    meta_features: np.ndarray,
    n_select: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Generate 5 fingerprint-conditioned hyperparameter configs for classical ML models."""
    m = _meta_to_dict(meta_features)
    n_samples = m["n_samples"]
    n_features = m["n_features"]
    p_n = m["feature_to_sample_ratio"]
    mean_corr = m["mean_absolute_correlation"]
    cv = m["mean_coefficient_of_variation"]

    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []

    if algorithm == "Random Forest (Classical)":
        # Condition bounds on sample size and collinearity
        max_d_high = 8 if n_samples < 600 else 20
        max_feat_opts = ["sqrt", "log2"] if mean_corr > 0.35 or n_features > 20 else ["sqrt", 0.7]
        min_leaf_low = 2 if n_samples < 600 else 1
        rationale = (
            f"Fingerprint conditioning: N={int(n_samples)}, P={int(n_features)}, mean |r|={mean_corr:.2f} -> "
            f"max_depth<={max_d_high}, min_samples_leaf>={min_leaf_low}, max_features in {max_feat_opts}."
        )
        for rank in range(1, n_select + 1):
            rows.append({
                "Rank": rank,
                "n_estimators": int(rng.integers(100, 351)),
                "max_depth": int(rng.integers(3, max_d_high + 1)),
                "min_samples_split": int(rng.integers(2, 8)),
                "min_samples_leaf": int(rng.integers(min_leaf_low, 6)),
                "max_features": str(max_feat_opts[int(rng.integers(0, len(max_feat_opts)))]),
                "class_weight": "balanced" if rank % 2 == 1 else "None",
            })
        return pd.DataFrame(rows), rationale

    if algorithm == "Logistic Regression (Classical)":
        # Stronger regularization (smaller C) when P/N is high or collinearity is elevated
        c_low, c_high = (0.01, 2.0) if (p_n > 0.03 or mean_corr > 0.40) else (0.1, 10.0)
        solver = "saga" if n_samples > 2000 else "lbfgs"
        rationale = (
            f"Fingerprint conditioning: P/N={p_n:.4f}, mean |r|={mean_corr:.2f}, CV={cv:.2f} -> "
            f"L2 regularization C in [{c_low}, {c_high}], solver='{solver}'."
        )
        for rank in range(1, n_select + 1):
            c_val = float(np.exp(rng.uniform(np.log(c_low), np.log(c_high))))
            rows.append({
                "Rank": rank,
                "C": round(c_val, 4),
                "penalty": "l2",
                "solver": solver,
                "max_iter": 1000 if n_features > 30 else 500,
                "class_weight": "balanced" if rank <= 3 else "None",
            })
        return pd.DataFrame(rows), rationale

    if algorithm == "Support Vector Machine (SVC)":
        # Linear kernel preferred when P/N is very high (e.g., wide datasets)
        kernel_opts = ["linear", "rbf"] if p_n > 0.08 else ["rbf"]
        c_low, c_high = (0.1, 5.0) if n_samples < 600 else (0.5, 20.0)
        rationale = (
            f"Fingerprint conditioning: N={int(n_samples)}, P/N={p_n:.4f} -> "
            f"kernels={kernel_opts}, C in [{c_low}, {c_high}]."
        )
        for rank in range(1, n_select + 1):
            c_val = float(np.exp(rng.uniform(np.log(c_low), np.log(c_high))))
            rows.append({
                "Rank": rank,
                "C": round(c_val, 4),
                "kernel": str(kernel_opts[int(rng.integers(0, len(kernel_opts)))]),
                "gamma": "scale" if rank % 2 == 1 else "auto",
                "class_weight": "balanced" if rank <= 3 else "None",
            })
        return pd.DataFrame(rows), rationale

    raise ValueError(f"Unsupported classical algorithm: {algorithm}")


def format_code_snippet(algorithm: str, top_config: Dict[str, Any]) -> str:
    """Generate a ready-to-run Python snippet for the Rank #1 configuration."""
    clean = {k: (None if v == "None" else v) for k, v in top_config.items() if k != "Rank"}
    if algorithm == "XGBoost (XGBClassifier)":
        clean.pop("predicted_score", None)
        clean.pop("prediction_uncertainty", None)
        clean.pop("relative_confidence", None)
        clean.pop("acquisition_score", None)
        return f"from xgboost import XGBClassifier\nmodel = XGBClassifier({', '.join(f'{k}={repr(v)}' for k, v in clean.items())}, random_state=42)"
    if algorithm == "HistGradientBoosting (LightGBM-style)":
        clean.pop("source_acq_score", None)
        return f"from sklearn.ensemble import HistGradientBoostingClassifier\nmodel = HistGradientBoostingClassifier({', '.join(f'{k}={repr(v)}' for k, v in clean.items())}, random_state=42)"
    if algorithm == "Random Forest (Classical)":
        return f"from sklearn.ensemble import RandomForestClassifier\nmodel = RandomForestClassifier({', '.join(f'{k}={repr(v)}' for k, v in clean.items())}, random_state=42)"
    if algorithm == "Logistic Regression (Classical)":
        return f"from sklearn.linear_model import LogisticRegression\nmodel = LogisticRegression({', '.join(f'{k}={repr(v)}' for k, v in clean.items())}, random_state=42)"
    if algorithm == "Support Vector Machine (SVC)":
        return f"from sklearn.svm import SVC\nmodel = SVC({', '.join(f'{k}={repr(v)}' for k, v in clean.items())}, random_state=42)"
    return ""
