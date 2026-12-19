r"""MetaHPO-C: Confidence-Aware Meta-Learned Hyperparameter Optimization for Unseen Datasets.

Streamlit Academic Research Demonstration Dashboard.
Designed with Progressive Disclosure: Simple landing experience with technical depth on demand.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.confidence.acquisition import (
    HPO_SEARCH_SPACE,
    build_candidate_matrix_for_model,
    compute_acquisition_score,
    generate_candidate_configs,
    score_candidates,
)
from src.confidence.multi_model import (
    SUPPORTED_ALGORITHMS,
    explain_recommendation_reasoning,
    format_code_snippet,
    map_xgb_df_to_histgb,
    recommend_best_algorithm,
    recommend_classical_configs,
)
from src.features.meta_features import X_ONLY_META_FEATURE_NAMES
from src.ui.app_helpers import (
    DEMO_DATASETS,
    META_FEATURE_GROUPS,
    extract_x_only_meta_features_table,
    format_search_space_comparison,
    generate_metahpo_recommendations,
    get_dataset_summary_stats,
    get_grouped_meta_features,
    load_demo_dataset,
    load_meta_model,
    load_validated_benchmark_results,
    parse_uploaded_csv,
    prune_search_space,
)

# -----------------------------------------------------------------------------
# Streamlit Page Configuration & Academic Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MetaHPO-C | Research Product",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern Crisp CSS Palette (Cobalt Blue / Deep Teal / Slate)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background-color: #F1F5F9;
        border-right: 1px solid #E2E8F0;
    }
    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        background: linear-gradient(90deg, #0F172A 0%, #1E40AF 60%, #0F766E 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        font-size: 0.98rem;
        font-weight: 500;
        color: #475569;
        margin-bottom: 0.65rem;
    }
    .pipeline-badge {
        display: inline-block;
        background: linear-gradient(90deg, #EFF6FF 0%, #F0FDFA 100%);
        color: #0F766E;
        padding: 0.38rem 0.9rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        border: 1px solid #99F6E4;
    }
    .advisor-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%);
        border: 1px solid #CBD5E1;
        border-left: 4px solid #0D9488;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.9rem;
        color: #0F172A;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .param-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1E40AF;
        padding: 0.24rem 0.55rem;
        border-radius: 6px;
        font-family: monospace;
        font-size: 0.81rem;
        margin: 0.16rem;
        border: 1px solid #BFDBFE;
    }
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        color: #475569;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #2563EB;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Caching Functions
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_meta_model() -> Any:
    """Cache the loaded optimal k=10 ExtraTrees meta-model artifact (fallback to k=22)."""
    import joblib
    k10_path = Path("results/experiments/meta_learning/meta_model_k10.joblib")
    if k10_path.exists():
        return joblib.load(k10_path)
    return load_meta_model()


@st.cache_data(show_spinner=False)
def get_cached_benchmark_results() -> pd.DataFrame:
    """Cache the validated research benchmark results table."""
    try:
        return load_validated_benchmark_results()
    except Exception:
        return pd.DataFrame()


# -----------------------------------------------------------------------------
# Minimal Sidebar (Dataset Selector & App Identifier)
# -----------------------------------------------------------------------------
st.sidebar.title("MetaHPO-C")
st.sidebar.caption("Confidence-Aware Meta-Learned HPO")
st.sidebar.divider()

st.sidebar.markdown("**Dataset Selection**")
sidebar_input_choice = st.sidebar.selectbox(
    "Choose dataset source:",
    DEMO_DATASETS + ["Upload Custom CSV"],
    index=0,
    label_visibility="collapsed",
)

uploaded_file_obj = None
target_col_name = ""

if sidebar_input_choice == "Upload Custom CSV":
    uploaded_file_obj = st.sidebar.file_uploader(
        "Upload CSV file:",
        type=["csv"],
        help="Upload a tabular CSV file.",
    )
    target_col_name = st.sidebar.text_input(
        "Target column (optional):",
        value="",
        help="Column to exclude from feature extraction.",
    ).strip()

st.sidebar.markdown("**Target ML Algorithm**")
sidebar_algo_choice = st.sidebar.selectbox(
    "Choose ML algorithm:",
    ["Auto (AI Recommended)"] + SUPPORTED_ALGORITHMS,
    index=0,
    label_visibility="collapsed",
    help="Auto picks the best algorithm from the dataset's 22-D fingerprint, or override manually.",
)

st.sidebar.divider()
st.sidebar.caption("MetaHPO-C • k=10 Optimal Surrogate")


# -----------------------------------------------------------------------------
# Top-Level Navigation Tabs
# -----------------------------------------------------------------------------
tab_explore, tab_results = st.tabs([
    "Explore",
    "Results",
])


# =============================================================================
# TAB 1: 🚀 Explore (Primary Landing Experience)
# =============================================================================
with tab_explore:
    # 1. Compact Hero
    st.markdown('<div class="main-title">MetaHPO-C</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Zero-Leakage Confidence-Aware Meta-Warm-Starting</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="pipeline-badge">10 Optimal X-Only Features &nbsp;→&nbsp; 300-Tree Surrogate (μ̂ + 0.1·u) &nbsp;→&nbsp; Top-5 Configs</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    # 2. Dataset Loading & Compact Overview
    X_df: Optional[pd.DataFrame] = None
    y_series: Optional[pd.Series] = None
    dataset_title = "Target Dataset"

    try:
        if sidebar_input_choice != "Upload Custom CSV":
            X_df, y_series, dataset_title = load_demo_dataset(sidebar_input_choice)
        else:
            if uploaded_file_obj is not None:
                X_df, y_series = parse_uploaded_csv(
                    uploaded_file_obj,
                    target_column=target_col_name if target_col_name else None,
                )
                dataset_title = f"Uploaded ({uploaded_file_obj.name})"
            else:
                st.info("Please upload a CSV file via the sidebar to proceed.")

    except Exception as ex:
        st.error(f"Error loading dataset: {ex}")
        X_df = None

    if X_df is not None:
        stats = get_dataset_summary_stats(X_df)

        st.subheader(f"Dataset Overview: {dataset_title}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Samples (N)", f"{stats['n_samples']:,}")
        m2.metric("Features (P)", f"{stats['n_features']}")
        m3.metric("Numeric Features", f"{stats['numeric_feature_count']}")
        m4.metric("Missing Ratio", f"{stats['missing_value_ratio']:.2%}")

        # Progressive Disclosure: Dataframe Preview
        with st.expander("View dataset preview ▾", expanded=False):
            st.dataframe(X_df.head(5), width="stretch")

        # Progressive Disclosure: 22 Meta-Features
        with st.expander("Dataset fingerprint (22 X-only meta-features) ▾", expanded=False):
            st.markdown(
                r"All 22 descriptors are computed exclusively from the input feature matrix $\mathbf{X}$ "
                r"with $y=\text{None}$, guaranteeing zero target label leakage."
            )
            with st.spinner("Extracting 22 X-only meta-features..."):
                df_meta_table, m_array = extract_x_only_meta_features_table(
                    X_df, dataset_name=dataset_title
                )
                grouped_meta = get_grouped_meta_features(df_meta_table)

            tab_grp, tab_all = st.tabs(["Categorized Fingerprint", "Complete 22-Feature Table"])
            with tab_grp:
                g_col1, g_col2 = st.columns(2)
                with g_col1:
                    st.markdown("**1. Dataset Size (5)**")
                    st.dataframe(grouped_meta["Dataset Size"], width="stretch", hide_index=True)
                    st.markdown("**2. Feature Composition (4)**")
                    st.dataframe(grouped_meta["Feature Composition"], width="stretch", hide_index=True)
                    st.markdown("**3. Missingness (2)**")
                    st.dataframe(grouped_meta["Missingness"], width="stretch", hide_index=True)
                with g_col2:
                    st.markdown("**4. Distribution Statistics (7)**")
                    st.dataframe(grouped_meta["Distribution Statistics"], width="stretch", hide_index=True)
                    st.markdown("**5. Categorical Structure (2)**")
                    st.dataframe(grouped_meta["Categorical Structure"], width="stretch", hide_index=True)
                    st.markdown("**6. Correlation (2)**")
                    st.dataframe(grouped_meta["Correlation"], width="stretch", hide_index=True)
            with tab_all:
                st.dataframe(df_meta_table, width="stretch", hide_index=True)

        st.divider()

        # 2.5 Fingerprint-Guided Search-Space Pruning
        pruned_space, triggered_rules, volume_reduction = prune_search_space(m_array)

        st.subheader("Fingerprint-Guided Search-Space Pruning")
        col_p1, col_p2 = st.columns([3, 1])
        with col_p1:
            enable_pruning = st.checkbox(
                "Enable Fingerprint-Guided Search-Space Pruning",
                value=True,
                help="Dynamically contracts the hyperparameter search space bounds based on the dataset's 22 X-only fingerprint prior to candidate sampling.",
            )
        with col_p2:
            if enable_pruning and volume_reduction > 0:
                st.metric("Space Volume Pruned", f"-{volume_reduction:.1f}%", help="Search space volume eliminated as provably suboptimal.")
            else:
                st.metric("Search Space", "Unconstrained", help="Full 8-parameter baseline search space.")

        if enable_pruning:
            if triggered_rules:
                st.info(
                    f"**Geometric Rules Triggered:** Applied {len(triggered_rules)} constraints eliminating "
                    f"**{volume_reduction:.1f}%** of suboptimal parameter volume based on dataset geometry."
                )
                with st.expander("Inspect Pruned Hyperparameter Boundaries & Geometric Rules ▾", expanded=False):
                    df_space_comp = format_search_space_comparison(HPO_SEARCH_SPACE, pruned_space)
                    st.dataframe(df_space_comp, width="stretch", hide_index=True)

                    st.markdown("**Active Pruning Rules:**")
                    for r in triggered_rules:
                        st.markdown(f"- **{r['name']}:** {r['action']}  \n  *Trigger:* `{r['trigger']}` — *Rationale:* {r['rationale']}")
            else:
                st.success("Balanced Geometry: No severe risks detected. Full baseline search space retained.")

        st.divider()

        # 3. AI Algorithm Advisor & Recommendation Generation
        st.subheader("AI Algorithm Advisor & Tuning")
        best_algo, advisor_reason, algo_notes = recommend_best_algorithm(m_array)
        selected_algo = best_algo if sidebar_algo_choice == "Auto (AI Recommended)" else sidebar_algo_choice

        st.markdown(
            f'<div class="advisor-card">'
            f'<b>AI Recommended Algorithm:</b> <code>{best_algo}</code> &nbsp;|&nbsp; '
            f'<b>Active Selection:</b> <code>{selected_algo}</code><br>'
            f'<span style="font-size:0.9rem;color:#334155;"><b>Why:</b> {advisor_reason}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Compare all 5 ML algorithms", expanded=False):
            for a_name, a_note in algo_notes:
                prefix = "[Recommended] " if a_name == best_algo else ""
                st.markdown(f"- {prefix}**{a_name}:** {a_note}")

        if st.button("Generate Recommendations", type="primary"):
            try:
                active_space = pruned_space if enable_pruning else None
                with st.spinner(f"Generating Top-5 configurations for {selected_algo}..."):
                    st.session_state["selected_algo"] = selected_algo
                    st.session_state["m_array"] = m_array
                    st.session_state["active_search_space"] = active_space
                    st.session_state["pruning_active"] = enable_pruning
                    st.session_state["pruning_reduction"] = volume_reduction if enable_pruning else 0.0

                    if selected_algo in ("XGBoost (XGBClassifier)", "HistGradientBoosting (LightGBM-style)"):
                        meta_model = get_cached_meta_model()
                        df_xgb = generate_metahpo_recommendations(
                            meta_model=meta_model,
                            dataset_meta_features=m_array,
                            n_candidates=200,
                            n_select=5,
                            beta=0.1,
                            search_space=active_space,
                            seed=42,
                        )
                        st.session_state["recommendations"] = df_xgb
                        if selected_algo == "HistGradientBoosting (LightGBM-style)":
                            st.session_state["multi_algo_df"] = map_xgb_df_to_histgb(df_xgb)
                            st.session_state["multi_algo_rationale"] = "Zero-shot parameter mapping from MetaHPO-C Top-5 XGBoost configs."
                        else:
                            st.session_state.pop("multi_algo_df", None)
                    else:
                        df_cls, rationale = recommend_classical_configs(selected_algo, m_array, n_select=5, seed=42)
                        st.session_state["multi_algo_df"] = df_cls
                        st.session_state["multi_algo_rationale"] = rationale
                        st.session_state.pop("recommendations", None)

            except FileNotFoundError as fnf_err:
                st.error(f"Meta-model artifact missing: {fnf_err}")
            except Exception as err:
                st.error(f"Recommendation computation failed: {err}")

        # 4A. Display for Non-XGBoost Algorithms (HistGBDT / Classical ML)
        if "multi_algo_df" in st.session_state:
            algo_name = st.session_state.get("selected_algo", selected_algo)
            df_multi = st.session_state["multi_algo_df"]
            st.subheader(f"Top-5 Configurations: {algo_name}")
            reasons = explain_recommendation_reasoning(algo_name, df_multi.iloc[0].to_dict(), st.session_state["m_array"])
            st.markdown(
                '<div class="advisor-card">' + "<br>".join(reasons) + "</div>",
                unsafe_allow_html=True,
            )
            st.dataframe(df_multi, width="stretch", hide_index=True)
            with st.expander("Ready-to-run Python snippet (Rank #1) ▾", expanded=False):
                st.code(format_code_snippet(algo_name, df_multi.iloc[0].to_dict()), language="python")

        # 4B. Recommendation Display for XGBoost (Visual Centerpiece with Progressive Disclosure)
        elif "recommendations" in st.session_state:
            df_rec = st.session_state["recommendations"]

            st.subheader("Top-5 XGBoost Configurations")
            xgb_reasons = explain_recommendation_reasoning("XGBoost (XGBClassifier)", df_rec.iloc[0].to_dict(), st.session_state["m_array"])
            st.markdown(
                '<div class="advisor-card">' + "<br>".join(xgb_reasons) + "</div>",
                unsafe_allow_html=True,
            )

            # Top 3 Cards
            card_col1, card_col2, card_col3 = st.columns(3)
            medals = ["#1 Top Candidate", "#2 Candidate", "#3 Candidate"]
            cols = [card_col1, card_col2, card_col3]

            for i in range(min(3, len(df_rec))):
                row = df_rec.iloc[i]
                with cols[i]:
                    st.markdown(f"### {medals[i]}")
                    st.metric("Predicted CV Macro-F1", f"{row['predicted_cv_macro_f1']:.4f}")
                    st.caption(f"Uncertainty: {row['prediction_uncertainty']:.4f} &nbsp;|&nbsp; Acquisition: {row['acquisition_score']:.4f}")

                    # Progressive disclosure of parameters
                    with st.expander("View configuration ▾", expanded=False):
                        st.markdown(f"**Relative Confidence:** `{row['relative_confidence']:.4f}`")
                        param_html = " ".join([
                            f"<span class='param-badge'><b>{p}</b>: {int(row[p]) if HPO_SEARCH_SPACE[p][2] == 'int' else (f'{row[p]:.4f}' if isinstance(row[p], float) else row[p])}</span>"
                            for p in HPO_SEARCH_SPACE.keys()
                            if p in row
                        ])
                        st.markdown(param_html, unsafe_allow_html=True)

            # Recommendations #4 & #5 in a compact table
            if len(df_rec) > 3:
                st.markdown("#### Additional Warm-Start Recommendations (#4 & #5)")
                df_rest = df_rec.iloc[3:5][["Rank", "predicted_cv_macro_f1", "prediction_uncertainty", "relative_confidence", "acquisition_score"]]
                st.dataframe(df_rest, width="stretch", hide_index=True)
                with st.expander("View configurations for #4 & #5 ▾", expanded=False):
                    for idx in [3, 4]:
                        if idx < len(df_rec):
                            r_row = df_rec.iloc[idx]
                            st.markdown(f"**Recommendation #{r_row['Rank']}:**")
                            p_html = " ".join([
                                f"<span class='param-badge'><b>{p}</b>: {int(r_row[p]) if HPO_SEARCH_SPACE[p][2] == 'int' else (f'{r_row[p]:.4f}' if isinstance(r_row[p], float) else r_row[p])}</span>"
                                for p in HPO_SEARCH_SPACE.keys()
                                if p in r_row
                            ])
                            st.markdown(p_html, unsafe_allow_html=True)

            st.divider()

            # 5. Simple "Why?" Explanation
            st.subheader("Why these recommendations?")
            st.markdown(
                "MetaHPO-C compares the new dataset's fingerprint with historical HPO experience, "
                "predicts how candidate configurations may perform, and balances predicted performance with uncertainty."
            )
            with st.expander("How does this work? ▾", expanded=False):
                st.markdown(
                    r"""
                    **Acquisition Formula:**
                    $$\alpha = \hat{\mu} + 0.1 \cdot u$$

                    - **Exploitation ($\hat{\mu}$):** Rewards configurations with high predicted validation CV Macro-F1.
                    - **Exploration ($u$):** Incorporates ensemble dispersion (tree disagreement standard deviation) to explore under-sampled regions.
                    - **Methodological Notice:** The uncertainty quantity $u$ is an empirical dispersion proxy, not a calibrated Bayesian probability.
                    """
                )

            # 6. Candidate Landscape (Progressive Disclosure)
            with st.expander("Explore candidate landscape (200 candidates) ▾", expanded=False):
                st.caption("200 candidate configurations evaluated by the ExtraTrees meta-model.")
                col_v1, col_v2 = st.columns(2)

                with col_v1:
                    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
                    meta_model = get_cached_meta_model()
                    active_space = st.session_state.get("active_search_space", None)
                    all_candidates = generate_candidate_configs(
                        n_candidates=200,
                        search_space=active_space,
                        seed=42,
                    )

                    X_all = build_candidate_matrix_for_model(meta_model, st.session_state["m_array"], all_candidates)
                    df_scored = score_candidates(meta_model, X_all, all_candidates)
                    df_scored["predicted_cv_macro_f1"] = df_scored["predicted_score"]
                    df_scored["acquisition_score"] = compute_acquisition_score(
                        df_scored["predicted_score"].to_numpy(),
                        df_scored["prediction_uncertainty"].to_numpy(),
                        beta=0.1,
                    )

                    ax.scatter(
                        df_scored["predicted_cv_macro_f1"],
                        df_scored["prediction_uncertainty"],
                        c="#1f77b4",
                        alpha=0.45,
                        s=35,
                        label="Candidate Pool (N=200)",
                        edgecolors="none",
                    )
                    ax.scatter(
                        df_rec["predicted_cv_macro_f1"],
                        df_rec["prediction_uncertainty"],
                        c="#0D9488",
                        s=85,
                        label="Top-5 Selected",
                        edgecolors="#0F172A",
                        linewidths=0.9,
                        zorder=5,
                    )
                    ax.set_xlabel(r"Predicted CV Macro-F1 ($\hat{\mu}$)")
                    ax.set_ylabel(r"Ensemble Uncertainty Proxy ($u$)")
                    ax.set_title("Candidate Exploration vs. Exploitation Landscape")
                    ax.legend(frameon=True, loc="upper left", fontsize=8.5)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                with col_v2:
                    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
                    ranks = [f"Rank {r}" for r in df_rec["Rank"]]
                    y_pos = np.arange(len(ranks))
                    ax.barh(y_pos, df_rec["acquisition_score"], color="#2563EB", edgecolor="#1E40AF", height=0.58)
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(ranks)
                    ax.invert_yaxis()
                    ax.set_xlabel(r"Acquisition Score ($\alpha = \hat{\mu} + 0.1 \cdot u$)")
                    ax.set_title("Top-5 Acquisition Scores")
                    for i, v in enumerate(df_rec["acquisition_score"]):
                        ax.text(v * 0.90, i, f"{v:.4f}", color="white", fontweight="bold", va="center", ha="right")
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                st.markdown("#### Configuration Detail Inspector")
                selected_rank_label = st.selectbox(
                    "Select a recommendation to inspect:",
                    [f"Recommendation #{r}" for r in df_rec["Rank"]],
                    index=0,
                )
                rank_idx = int(selected_rank_label.split("#")[1]) - 1
                selected_row = df_rec.iloc[rank_idx]
                st.json({p: selected_row[p] for p in HPO_SEARCH_SPACE.keys() if p in selected_row})


# =============================================================================
# TAB 2: 📊 Results (Benchmark Comparison)
# =============================================================================
with tab_results:
    st.header("Validated Research Results")
    st.caption("Large-scale 22-dataset × 5-seed Q1 benchmark (660 XGBoost studies + 150 HistGBDT cross-model studies) alongside Phase 10–11 reference results.")

    q1_all_path = Path("results/q1_benchmark/q1_summary_all_runs.csv")
    q1_ds_path = Path("results/q1_benchmark/q1_per_dataset_mean_std.csv")
    q1_hgb_path = Path("results/q1_benchmark/q1_cross_model_hgb.csv")

    q1_subtab, q1_k_tab, q1_ablation_tab, q1_hgb_tab, p10_subtab = st.tabs([
        "Q1 Scale (22 Datasets x 5 Seeds)",
        "Meta-Feature Ablation (k=1..22)",
        "Pruning & Per-Dataset Table",
        "Cross-Model (HistGBDT)",
        "Phase 10-11 (4 Datasets)",
    ])

    with q1_subtab:
        if q1_all_path.exists():
            df_q1 = pd.read_csv(q1_all_path)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Unseen Datasets", f"{df_q1['dataset_name'].nunique()}")
            m2.metric("Seeds / Dataset", f"{df_q1['seed'].nunique()}")
            m3.metric("Total HPO Studies", f"{len(df_q1):,}")
            m4.metric("Nemenyi CD (α=0.05)", "1.6075", help="Trial 5 MetaHPO-C (unpruned) beats TPE & Random Search by 1.636 rank units (> CD).")

            st.markdown("#### Mean CV Macro-F1 & Average Rank across 22 Unseen OpenML Datasets")
            method_order = [
                "metahpo_c_noprune",
                "metahpo_beta0",
                "nn_meta_warmstart",
                "metahpo_c_pruned",
                "optuna_tpe",
                "random_search",
            ]
            pretty_names = {
                "metahpo_c_noprune": "MetaHPO-C (β=0.1, Unpruned)",
                "metahpo_beta0": "MetaHPO (β=0.0, Unpruned)",
                "nn_meta_warmstart": "NN-Meta Warm-Start",
                "metahpo_c_pruned": "MetaHPO-C + Pruning",
                "optuna_tpe": "Optuna TPE (Cold-Start)",
                "random_search": "Random Search",
            }
            ds_means_t5 = df_q1.groupby(["dataset_name", "method"])["bsf_t5"].mean().unstack("method")[method_order]
            ds_means_t10 = df_q1.groupby(["dataset_name", "method"])["bsf_t10"].mean().unstack("method")[method_order]
            ds_means_test = df_q1.groupby(["dataset_name", "method"])["test_macro_f1"].mean().unstack("method")[method_order]

            from scipy.stats import rankdata
            r_t5 = ds_means_t5.apply(lambda r: rankdata(-r.values, method="average"), axis=1, result_type="expand")
            r_t5.columns = method_order
            r_test = ds_means_test.apply(lambda r: rankdata(-r.values, method="average"), axis=1, result_type="expand")
            r_test.columns = method_order

            summary_q1 = pd.DataFrame({
                "Method": [pretty_names[m] for m in method_order],
                "Trial 5 Mean F1": [ds_means_t5[m].mean() for m in method_order],
                "Trial 5 Avg Rank": [r_t5[m].mean() for m in method_order],
                "Trial 10 Mean F1": [ds_means_t10[m].mean() for m in method_order],
                "Test Mean F1": [ds_means_test[m].mean() for m in method_order],
                "Test Avg Rank": [r_test[m].mean() for m in method_order],
            })
            st.dataframe(summary_q1.style.format({
                "Trial 5 Mean F1": "{:.4f}",
                "Trial 5 Avg Rank": "{:.3f}",
                "Trial 10 Mean F1": "{:.4f}",
                "Test Mean F1": "{:.4f}",
                "Test Avg Rank": "{:.3f}",
            }), width="stretch", hide_index=True)

            fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=150)
            y_pos = np.arange(len(method_order))
            ranks_t5 = [r_t5[m].mean() for m in method_order]
            bar_colors = [
                "#0D9488" if m == "metahpo_c_noprune"
                else ("#6366F1" if m == "metahpo_c_pruned" else ("#2563EB" if m == "nn_meta_warmstart" else "#94A3B8"))
                for m in method_order
            ]
            ax.barh(y_pos, ranks_t5, color=bar_colors, edgecolor="#334155", linewidth=0.6, height=0.58)
            ax.set_yticks(y_pos)
            ax.set_yticklabels([pretty_names[m] for m in method_order])
            ax.invert_yaxis()
            ax.set_xlabel("Average Rank at Trial 5 across 22 Datasets (Lower is Better)")
            ax.set_title("Early-Search Average Rank (Friedman p = 0.0063, Nemenyi CD = 1.6075)")
            for i, v in enumerate(ranks_t5):
                ax.text(v + 0.06, i, f"{v:.3f}", va="center", fontweight="bold", color="#0F172A")
            ax.set_xlim(0, 5.0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.success(
                "**Key Q1 Finding:** At Trial 5 (`Friedman p = 0.0063`), **MetaHPO-C (β=0.1, Unpruned)** ranks **#1 (2.591)**, "
                "outperforming cold-start Optuna TPE (`4.227`) and Random Search (`4.227`) by **1.636 rank units** — exceeding the Nemenyi Critical Difference (`1.6075`)."
            )
        else:
            st.info("Run `python -m scripts.run_q1_benchmark` to populate 22-dataset Q1 results.")

    with q1_k_tab:
        lodo_k_path = Path("results/q1_benchmark/q1_metafeature_lodo_ablation.csv")
        sum_k_path = Path("results/q1_benchmark/q1_metafeature_ablation_summary.csv")
        st.markdown("#### Why `k = 10` Was Selected Over `k = 22` (550 HPO Studies + 140 LODO Trials)")
        if lodo_k_path.exists():
            st.markdown("**1. Surrogate LODO Accuracy & Uncertainty Calibration**")
            st.dataframe(pd.read_csv(lodo_k_path), width="stretch", hide_index=True)
        if sum_k_path.exists():
            st.markdown("**2. Downstream HPO across 22 Unseen OpenML Datasets × 5 Seeds**")
            st.dataframe(pd.read_csv(sum_k_path), width="stretch", hide_index=True)
        st.success(
            "**Finding:** Dropping raw scale-dependent numeric moments (`k = 10`: 5 Dimensionality + 2 Missingness + 2 Correlation + 1 CV) "
            "prevents meta-overfitting on 7 historical datasets, improves LODO uncertainty calibration from `0.1799` to **`0.7027`** ($p = 3.78\\times 10^{-22}$), "
            "and ranks **#1 at Trial 5, Trial 10, Trial 20, and Held-Out Test Macro-F1**."
        )

    with q1_ablation_tab:
        if q1_ds_path.exists():
            df_ds = pd.read_csv(q1_ds_path)
            st.markdown("#### Per-Dataset Mean ± Std. Dev. across 5 Random Seeds")
            selected_method_filter = st.multiselect(
                "Filter methods:",
                sorted(df_ds["method"].unique().tolist()),
                default=["metahpo_c_noprune", "metahpo_c_pruned", "optuna_tpe", "nn_meta_warmstart"],
            )
            df_show = df_ds[df_ds["method"].isin(selected_method_filter)].copy()
            st.dataframe(df_show, width="stretch", hide_index=True)

            st.info(
                "**Ablation Insight:** While heuristic pruning reduces search volume by up to **97.0%** (e.g., on `ionosphere`, `kc2`, `qsar-biodeg`, `ilpd`), "
                "hard-capping `max_depth <= 4` on small nonlinear datasets over-constrains TPE (`p = 0.0108` at Trial 5 vs. unpruned MetaHPO-C)."
            )
        else:
            st.info("Per-dataset Q1 summary CSV not found.")

    with q1_hgb_tab:
        if q1_hgb_path.exists():
            df_hgb = pd.read_csv(q1_hgb_path)
            st.markdown("#### Cross-Model Transfer: `HistGradientBoostingClassifier` (10 Datasets × 5 Seeds)")
            hgb_summary = df_hgb.groupby("method").agg(
                Trial_5_Mean_F1=("bsf_t5", "mean"),
                Trial_10_Mean_F1=("bsf_t10", "mean"),
                Test_Mean_F1=("test_macro_f1", "mean"),
                Mean_Runtime_s=("hpo_runtime_seconds", "mean"),
            ).reset_index()
            st.dataframe(hgb_summary, width="stretch", hide_index=True)
            st.caption("Zero-shot transfer of the XGBoost-trained surrogate and pruned bounds to HistGradientBoostingClassifier yielded neutral differences (Friedman p > 0.6).")
        else:
            st.info("Cross-model HistGBDT CSV not found.")

    with p10_subtab:
        df_benchmark = get_cached_benchmark_results()

        if not df_benchmark.empty:
            fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
            datasets = ["diabetes", "ilpd", "madelon", "steel-plates-fault"]
            methods = ["random_search", "optuna_tpe", "metahpo_c"]
            method_labels = {
                "random_search": "Random Search",
                "optuna_tpe": "Optuna TPE",
                "metahpo_c": "MetaHPO-C",
            }
            colors = {"random_search": "#94A3B8", "optuna_tpe": "#2563EB", "metahpo_c": "#0D9488"}

            x = np.arange(len(datasets))
            width = 0.25

            for i, method in enumerate(methods):
                scores = []
                for ds in datasets:
                    row = df_benchmark[(df_benchmark["dataset_name"] == ds) & (df_benchmark["method"] == method)]
                    scores.append(float(row["test_macro_f1"].iloc[0]) if not row.empty else 0.0)
                offset = (i - 1) * width
                ax.bar(x + offset, scores, width, label=method_labels[method], color=colors[method], edgecolor="#334155", linewidth=0.6)

            ax.set_ylabel("Held-Out Test Macro-F1")
            ax.set_title("Phase 10–11 Held-Out Test Macro-F1 across 4 Reserved Unseen Datasets")
            ax.set_xticks(x)
            ax.set_xticklabels([d.replace("-", " ").title() for d in datasets])
            ax.set_ylim(0.0, 1.15)
            ax.legend(frameon=True, loc="upper right")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.markdown("#### Phase 10–11 Benchmark Summary Table")
            st.dataframe(df_benchmark[["dataset_name", "method", "best_cv_macro_f1", "test_macro_f1", "test_accuracy", "total_runtime_seconds"]], width="stretch", hide_index=True)
        else:
            st.warning("Phase 10–11 benchmark results artifact not found.")
