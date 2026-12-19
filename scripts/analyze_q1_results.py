"""Statistical Analysis for Q1 Benchmark: Mean ± Std, Friedman + Nemenyi CD, and Wilcoxon Tests."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon

from src.data.loader import get_project_root


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in row.values]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def compute_nemenyi_cd(k: int, n_datasets: int, alpha: float = 0.05) -> float:
    """Exact Nemenyi Critical Difference: CD = q_alpha * sqrt(k*(k+1) / (6*N))."""
    # q_alpha for Nemenyi = studentized_range.ppf(1 - alpha, k, inf) / sqrt(2)
    q_alpha = float(studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))
    return float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_datasets)))


def analyze_table(
    df: pd.DataFrame,
    metric: str,
    methods: List[str],
    proposed: str,
) -> Dict[str, object]:
    """Compute per-dataset means, average ranks, Friedman test, Nemenyi CD, and pairwise Wilcoxon."""
    # Aggregate across seeds per (dataset, method) -> independent experimental units = datasets
    ds_means = df.groupby(["dataset_name", "method"])[metric].mean().unstack("method")[methods]
    n_ds = len(ds_means)

    # Higher metric is better -> rank 1 is best (highest value)
    ranks = ds_means.apply(lambda row: rankdata(-row.values, method="average"), axis=1, result_type="expand")
    ranks.columns = methods
    avg_ranks = ranks.mean(axis=0).to_dict()

    # Friedman test
    stat, friedman_p = friedmanchisquare(*[ds_means[m].values for m in methods])
    cd_05 = compute_nemenyi_cd(len(methods), n_ds, alpha=0.05)

    # Pairwise Wilcoxon vs proposed
    wilcoxon_rows = []
    for other in methods:
        if other == proposed:
            continue
        diff = ds_means[proposed].values - ds_means[other].values
        wins = int(np.sum(diff > 1e-9))
        ties = int(np.sum(np.abs(diff) <= 1e-9))
        losses = int(np.sum(diff < -1e-9))
        if np.all(np.abs(diff) <= 1e-9):
            w_stat, p_val = 0.0, 1.0
        else:
            w_stat, p_val = wilcoxon(ds_means[proposed].values, ds_means[other].values, zero_method="wilcox")
        wilcoxon_rows.append({
            "comparison": f"{proposed} vs {other}",
            "mean_diff": float(np.mean(diff)),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "wilcoxon_stat": float(w_stat),
            "p_value": float(p_val),
            "rank_diff": float(avg_ranks[other] - avg_ranks[proposed]),
            "exceeds_nemenyi_cd": bool((avg_ranks[other] - avg_ranks[proposed]) > cd_05),
        })

    return {
        "n_datasets": n_ds,
        "friedman_stat": float(stat),
        "friedman_p": float(friedman_p),
        "nemenyi_cd_05": float(cd_05),
        "avg_ranks": avg_ranks,
        "overall_means": ds_means.mean(axis=0).to_dict(),
        "wilcoxon": pd.DataFrame(wilcoxon_rows),
        "ds_means": ds_means,
    }


def main() -> None:
    root = get_project_root()
    out_dir = root / "results" / "q1_benchmark"
    xgb_csv = out_dir / "q1_summary_all_runs.csv"
    hgb_csv = out_dir / "q1_cross_model_hgb.csv"

    df = pd.read_csv(xgb_csv)
    methods = [
        "random_search",
        "optuna_tpe",
        "nn_meta_warmstart",
        "metahpo_beta0",
        "metahpo_c_noprune",
        "metahpo_c_pruned",
    ]

    # Per-dataset mean +- std summary
    agg = df.groupby(["dataset_name", "method"]).agg(
        cv_f1_mean=("best_cv_macro_f1", "mean"),
        cv_f1_std=("best_cv_macro_f1", "std"),
        test_f1_mean=("test_macro_f1", "mean"),
        test_f1_std=("test_macro_f1", "std"),
        t5_mean=("bsf_t5", "mean"),
        t5_std=("bsf_t5", "std"),
        t10_mean=("bsf_t10", "mean"),
        t10_std=("bsf_t10", "std"),
        vol_pruned=("volume_reduction_pct", "mean"),
    ).reset_index()
    agg.to_csv(out_dir / "q1_per_dataset_mean_std.csv", index=False)

    metrics_to_test = [
        ("bsf_t5", "Early Search Trial 5 (Best-So-Far CV Macro-F1)"),
        ("bsf_t10", "Mid Search Trial 10 (Best-So-Far CV Macro-F1)"),
        ("best_cv_macro_f1", "Final Trial 20 (Best CV Macro-F1)"),
        ("test_macro_f1", "Held-Out Test Macro-F1"),
    ]

    lines: List[str] = [
        "# Q1-Scale Empirical & Statistical Benchmark Report",
        "",
        f"- **Unseen Datasets:** {df['dataset_name'].nunique()}",
        f"- **Random Seeds per Dataset:** {df['seed'].nunique()} (`{sorted(df['seed'].unique().tolist())}`)",
        f"- **Total HPO Studies:** {len(df)} (each 20 trials x 3-fold CV = {len(df)*60:,} model fits)",
        "",
    ]

    for metric, title in metrics_to_test:
        res = analyze_table(df, metric, methods, proposed="metahpo_c_pruned")
        lines.append(f"## {title}")
        lines.append(
            f"- **Friedman Test:** $\\chi^2 = {res['friedman_stat']:.4f}$, $p = {res['friedman_p']:.4e}$ "
            f"| **Nemenyi CD ($\\alpha=0.05$):** `{res['nemenyi_cd_05']:.4f}`"
        )
        lines.append("")
        lines.append("| Method | Mean Score across 22 Datasets | Average Rank (1 = Best) |")
        lines.append("| --- | :---: | :---: |")
        for m in sorted(methods, key=lambda x: res["avg_ranks"][x]):
            lines.append(f"| `{m}` | {res['overall_means'][m]:.4f} | {res['avg_ranks'][m]:.3f} |")
        lines.append("")
        lines.append("### Pairwise Wilcoxon Signed-Rank Tests (`metahpo_c_pruned` vs Others)")
        lines.append(df_to_md(res["wilcoxon"]))
        lines.append("")

    if hgb_csv.exists():
        df_hgb = pd.read_csv(hgb_csv)
        hgb_methods = ["hgb_random_search", "hgb_optuna_tpe", "hgb_metahpo_c_pruned"]
        lines.append("## Cross-Model Generalization: HistGradientBoostingClassifier (10 Datasets x 5 Seeds)")
        for metric, title in [("bsf_t5", "HistGBDT Trial 5 CV Macro-F1"), ("test_macro_f1", "HistGBDT Held-Out Test Macro-F1")]:
            res_h = analyze_table(df_hgb, metric, hgb_methods, proposed="hgb_metahpo_c_pruned")
            lines.append(f"### {title}")
            lines.append(
                f"- **Friedman Test:** $\\chi^2 = {res_h['friedman_stat']:.4f}$, $p = {res_h['friedman_p']:.4e}$ "
                f"| **Nemenyi CD ($\\alpha=0.05$):** `{res_h['nemenyi_cd_05']:.4f}`"
            )
            for m in sorted(hgb_methods, key=lambda x: res_h["avg_ranks"][x]):
                lines.append(f"  - `{m}`: Mean = {res_h['overall_means'][m]:.4f}, Avg Rank = {res_h['avg_ranks'][m]:.3f}")
            lines.append("")
            lines.append(df_to_md(res_h["wilcoxon"]))
            lines.append("")

    report_path = out_dir / "q1_statistical_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved statistical report -> {report_path}")


if __name__ == "__main__":
    main()
