from collections import Counter
from typing import Dict, List, Optional


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .data import AMINO_ACIDS

def plot_aspect_and_top_terms(terms_df: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """
    plot 1 annotation distribution across GO subontologies (BPO, CCO, MFO)
    and 2 most frequent GO terms.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    aspect_counts = terms_df["aspect"].value_counts()
    sns.barplot(
        x=aspect_counts.index,
        y=aspect_counts.values,
        hue=aspect_counts.index,
        palette="viridis",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("GO Annotations by Sub-Ontology (Aspect)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Sub-Ontology Aspect")
    axes[0].set_ylabel("Number of Annotations")
    for idx, val in enumerate(aspect_counts.values):
        axes[0].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=10)

    top_terms = terms_df["term"].value_counts().head(top_n)
    sns.barplot(
        x=top_terms.values,
        y=top_terms.index,
        hue=top_terms.index,
        palette="magma",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title(f"Top {top_n} Most Frequent GO Terms", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Annotated Proteins")
    axes[1].set_ylabel("GO Term ID")

    plt.tight_layout()
    return fig


def plot_long_tail_and_labels_per_protein(terms_df: pd.DataFrame) -> plt.Figure:
    """
    plot 1 long tail distribution of GO terms (log-log scale)
    and 2 number of GO labels assigned per protein.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    term_freqs = terms_df["term"].value_counts().values
    axes[0].plot(np.arange(1, len(term_freqs) + 1), term_freqs, color="#1f77b4", lw=2)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Long-Tail Distribution of GO Term Frequencies (Log-Log)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("GO Term Rank (log scale)")
    axes[0].set_ylabel("Protein Frequency (log scale)")
    axes[0].grid(True, which="both", ls="--", alpha=0.4)

    labels_per_prot = terms_df.groupby("EntryID")["term"].count()
    clipped = np.clip(labels_per_prot.values, 1, np.percentile(labels_per_prot.values, 99))
    sns.histplot(clipped, bins=40, kde=True, color="#2ca02c", ax=axes[1])
    axes[1].set_title("Distribution of GO Terms per Protein (up to 99th pct)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Assigned GO Terms")
    axes[1].set_ylabel("Number of Proteins")

    plt.tight_layout()
    return fig


def plot_sequence_length_and_aa_composition(
    train_seq_df: pd.DataFrame,
    test_seq_df: Optional[pd.DataFrame] = None,
) -> plt.Figure:
    """
    plot 1 sequence length distribution comparing train vs test sets
    and 2 amino acid frequency distribution.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    train_lens = np.clip(train_seq_df["length"].values, 0, 2500)
    sns.kdeplot(train_lens, fill=True, label="Train Sequences", color="#1f77b4", ax=axes[0])
    if test_seq_df is not None and not test_seq_df.empty:
        test_lens = np.clip(test_seq_df["length"].values, 0, 2500)
        sns.kdeplot(test_lens, fill=True, label="Test Sequences", color="#ff7f0e", ax=axes[0])
    axes[0].set_title("Protein Sequence Length Distribution (Clipped at 2500 aa)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Sequence Length (Amino Acids)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    sample_seqs = train_seq_df["sequence"].sample(
        n=min(10000, len(train_seq_df)), random_state=42
    )
    counts: Counter = Counter()
    for s in sample_seqs:
        counts.update(s)
    total_aa = max(sum(counts[aa] for aa in AMINO_ACIDS), 1)
    aa_freqs = [counts[aa] / total_aa * 100.0 for aa in AMINO_ACIDS]

    sns.barplot(
        x=AMINO_ACIDS,
        y=aa_freqs,
        hue=AMINO_ACIDS,
        palette="coolwarm",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Canonical Amino Acid Composition (%) in Training Set", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Amino Acid (1-Letter Code)")
    axes[1].set_ylabel("Percentage (%)")

    plt.tight_layout()
    return fig


def plot_taxonomy_and_ia(
    tax_df: Optional[pd.DataFrame],
    ia_df: Optional[pd.DataFrame],
    top_n_taxa: int = 15,
) -> plt.Figure:
    """
    plot 1 n most frequent species/taxon IDs in the training set
    and 2 distribution of information accretion (IA) weights.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    if tax_df is not None and not tax_df.empty:
        top_taxa = tax_df["taxon_id"].astype(str).value_counts().head(top_n_taxa)
        sns.barplot(
            x=top_taxa.values,
            y=top_taxa.index,
            hue=top_taxa.index,
            palette="crest",
            legend=False,
            ax=axes[0],
        )
        axes[0].set_title(f"Top {top_n_taxa} Organism Taxon IDs in Train Set", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Number of Proteins")
        axes[0].set_ylabel("NCBI Taxon ID")
    else:
        axes[0].text(0.5, 0.5, "Taxonomy file not loaded", ha="center", va="center")

    if ia_df is not None and not ia_df.empty:
        sns.histplot(ia_df["ia"].values, bins=50, kde=True, color="#d62728", ax=axes[1])
        axes[1].set_title("Information Accretion (IA) Weight Distribution", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Information Accretion (IA) Weight")
        axes[1].set_ylabel("Number of GO Terms")
    else:
        axes[1].text(0.5, 0.5, "IA weights file not loaded", ha="center", va="center")

    plt.tight_layout()
    return fig


def compute_fmax(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    weights: Optional[np.ndarray] = None,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, float | np.ndarray]:
    """
    Compute the official CAFA maximum F measure (F_max) across decision thresholds.
    Supports both unweighted and IA weighted precision/recall.

    Args:
        y_true: Binary ground truth matrix of shape (n_proteins, n_terms)
        y_prob: Predicted probability matrix of shape (n_proteins, n_terms) in [0, 1]
        weights: Optional 1D array of shape (n_terms,) with IA weights
        thresholds: Optional 1D array of thresholds to sweep (default: 0.01 to 0.99)

    Returns:
        Dictionary with keys: 'fmax', 'best_threshold', 'precision', 'recall',
        'thresholds', 'f_scores', 'precisions', 'recalls'.
    """
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.95, 48)
    thresholds_arr = np.asarray(thresholds, dtype=np.float64)

    y_true_f = np.asarray(y_true, dtype=np.float32)
    y_prob_f = np.asarray(y_prob, dtype=np.float32)
    n_proteins, n_terms = y_true_f.shape

    if weights is not None:
        w_1d = np.maximum(np.asarray(weights, dtype=np.float32).ravel(), 1e-6)
    else:
        w_1d = np.ones(n_terms, dtype=np.float32)

    weighted_true = y_true_f * w_1d[None, :]
    true_per_protein = weighted_true.sum(axis=1, dtype=np.float64)
    valid_rc_mask = true_per_protein > 0
    n_valid_rc = int(np.sum(valid_rc_mask))

    # Fast exact threshold sweep via histogram accumulation on nonzero probabilities
    # when thresholds are sorted ascending (standard case).
    is_sorted = bool(np.all(thresholds_arr[:-1] <= thresholds_arr[1:]))
    if is_sorted and len(thresholds_arr) > 0:
        t_min = float(thresholds_arr[0])
        n_t = len(thresholds_arr)

        # Accumulate into per-threshold bins using float64 to match per-threshold sums accurately
        tp_bins = np.zeros((n_proteins, n_t), dtype=np.float64)
        pred_bins = np.zeros((n_proteins, n_t), dtype=np.float64)

        nz_rows, nz_cols = np.nonzero(y_prob_f >= t_min)
        if len(nz_rows) > 0:
            nz_probs = y_prob_f[nz_rows, nz_cols].astype(np.float64)
            # Entry is active for all thresholds k <= max_k where thresholds[max_k] <= prob
            max_k = np.searchsorted(thresholds_arr, nz_probs, side="right") - 1
            active = max_k >= 0
            if np.any(active):
                r_act = nz_rows[active]
                c_act = nz_cols[active]
                k_act = max_k[active]
                w_act = w_1d[c_act].astype(np.float64)
                np.add.at(pred_bins, (r_act, k_act), w_act)
                wt_act = weighted_true[r_act, c_act].astype(np.float64)
                tp_mask = wt_act > 0
                if np.any(tp_mask):
                    np.add.at(tp_bins, (r_act[tp_mask], k_act[tp_mask]), wt_act[tp_mask])

        # Reverse cumulative sum along thresholds gives exact sum for (y_prob >= t_k)
        pred_cum = np.cumsum(pred_bins[:, ::-1], axis=1)[:, ::-1]
        tp_cum = np.cumsum(tp_bins[:, ::-1], axis=1)[:, ::-1]

        f_scores: List[float] = []
        precisions: List[float] = []
        recalls: List[float] = []

        best_f = -1.0
        best_t = 0.5
        best_pr = 0.0
        best_rc = 0.0

        inv_true = np.zeros(n_proteins, dtype=np.float64)
        inv_true[valid_rc_mask] = 1.0 / true_per_protein[valid_rc_mask]

        for k, t in enumerate(thresholds_arr):
            pred_k = pred_cum[:, k]
            tp_k = tp_cum[:, k]
            valid_pr = pred_k > 0
            if np.any(valid_pr):
                pr = float(np.mean(tp_k[valid_pr] / pred_k[valid_pr]))
            else:
                pr = 0.0

            if n_valid_rc > 0:
                rc = float(np.mean(tp_k[valid_rc_mask] * inv_true[valid_rc_mask]))
            else:
                rc = 0.0

            f = (2.0 * pr * rc) / (pr + rc) if (pr + rc) > 0 else 0.0
            f_scores.append(f)
            precisions.append(pr)
            recalls.append(rc)

            if f > best_f:
                best_f = f
                best_t = float(t)
                best_pr = pr
                best_rc = rc

        return {
            "fmax": float(best_f),
            "best_threshold": best_t,
            "precision": best_pr,
            "recall": best_rc,
            "thresholds": thresholds_arr,
            "f_scores": np.array(f_scores),
            "precisions": np.array(precisions),
            "recalls": np.array(recalls),
        }

    # Fallback for arbitrary unsorted threshold arrays
    w = w_1d.reshape(1, -1)
    f_scores = []
    precisions = []
    recalls = []

    best_f = -1.0
    best_t = 0.5
    best_pr = 0.0
    best_rc = 0.0

    for t in thresholds_arr:
        pred_bin = (y_prob_f >= t).astype(np.float32)
        weighted_pred = pred_bin * w
        tp_per_protein = (pred_bin * weighted_true).sum(axis=1)
        pred_per_protein = weighted_pred.sum(axis=1)

        valid_pr_mask = pred_per_protein > 0
        if np.any(valid_pr_mask):
            pr = float(np.mean(tp_per_protein[valid_pr_mask] / pred_per_protein[valid_pr_mask]))
        else:
            pr = 0.0

        if np.any(valid_rc_mask):
            rc = float(np.mean(tp_per_protein[valid_rc_mask] / true_per_protein[valid_rc_mask]))
        else:
            rc = 0.0

        f = (2.0 * pr * rc) / (pr + rc) if (pr + rc) > 0 else 0.0
        f_scores.append(f)
        precisions.append(pr)
        recalls.append(rc)

        if f > best_f:
            best_f = f
            best_t = float(t)
            best_pr = pr
            best_rc = rc

    return {
        "fmax": float(best_f),
        "best_threshold": best_t,
        "precision": best_pr,
        "recall": best_rc,
        "thresholds": thresholds_arr,
        "f_scores": np.array(f_scores),
        "precisions": np.array(precisions),
        "recalls": np.array(recalls),
    }


def compute_ontology_fmax(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    selected_terms: List[str],
    term_to_aspect: Dict[str, str],
    ia_map: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Evaluate F_max and IA weighted F_max separately for each Gene Ontology aspect
    as well as their macro average (official CAFA metric).
    """
    aspects = sorted(set(term_to_aspect.values()))
    rows = []

    for asp in aspects:
        idx = [i for i, term in enumerate(selected_terms) if term_to_aspect.get(term) == asp]
        if not idx:
            continue
        sub_true = y_true[:, idx]
        sub_prob = y_prob[:, idx]
        res_unw = compute_fmax(sub_true, sub_prob, weights=None)

        if ia_map is not None:
            w = np.array([ia_map.get(selected_terms[i], 1.0) for i in idx], dtype=np.float32)
            res_ia = compute_fmax(sub_true, sub_prob, weights=w)
            ia_fmax = res_ia["fmax"]
            ia_thresh = res_ia["best_threshold"]
        else:
            ia_fmax = res_unw["fmax"]
            ia_thresh = res_unw["best_threshold"]

        rows.append(
            {
                "Aspect": asp,
                "Num_Terms": len(idx),
                "Fmax_Unweighted": res_unw["fmax"],
                "Best_Threshold": res_unw["best_threshold"],
                "Precision": res_unw["precision"],
                "Recall": res_unw["recall"],
                "Fmax_IA_Weighted": ia_fmax,
                "IA_Best_Threshold": ia_thresh,
            }
        )

    df_res = pd.DataFrame(rows)
    if not df_res.empty:
        mean_row = {
            "Aspect": "MEAN (CAFA Official Style)",
            "Num_Terms": int(df_res["Num_Terms"].sum()),
            "Fmax_Unweighted": float(df_res["Fmax_Unweighted"].mean()),
            "Best_Threshold": float(df_res["Best_Threshold"].mean()),
            "Precision": float(df_res["Precision"].mean()),
            "Recall": float(df_res["Recall"].mean()),
            "Fmax_IA_Weighted": float(df_res["Fmax_IA_Weighted"].mean()),
            "IA_Best_Threshold": float(df_res["IA_Best_Threshold"].mean()),
        }
        df_res = pd.concat([df_res, pd.DataFrame([mean_row])], ignore_index=True)

    return df_res


# ---------------------------------------------------------------------------
# Assignment 2 Visualization Helpers (dpi=110, seaborn whitegrid, value labels)
# ---------------------------------------------------------------------------

_ASPECT_FULL_NAMES: Dict[str, str] = {
    "P": "P (BPO)",
    "C": "C (CCO)",
    "F": "F (MFO)",
    "MEAN": "MEAN",
}


def _short_model_label(name: str) -> str:
    """Compact two-line display label for bar-chart axes."""
    mapping = {
        "Taxonomy Prior (EB)": "TaxPrior\n(EB)",
        "Fast Ridge (Enriched 5-Fold)": "Fast Ridge\n(5-Fold)",
        "Residual MLP (Enriched 5-Fold)": "Residual MLP\n(No PLM)",
        "Residual MLP (Phase-3, No PLM)": "Residual MLP\n(No PLM)",
        "DIAMOND (Phase 1+2 Prev)": "DIAMOND\n(Global)",
        "DIAMOND (Aspect-Tuned + TaxPrior)": "DIAMOND\n(Tuned)",
        "Static Ensemble (power)": "Phase-3\nStatic",
        "Adaptive Ensemble (bucket_linear_cal)": "Phase-3\nAdaptive",
        "Phase-3 Adaptive Ensemble": "Phase-3\nAdaptive",
        "Phase-3 Adaptive Ensemble (Baseline)": "Phase-3\nAdaptive",
        "PLM Ridge (5-Fold)": "PLM\nRidge",
        "PLM Cosine k-NN (Aspect-Tuned)": "PLM\nk-NN",
        "PLM Label-Graph MLP (5-Fold, IA-BCE)": "PLM\nDAG-MLP",
        "PLM Residual MLP (5-Fold)": "PLM\nResMLP",
        "PLM MultiModal FusionNet (5-Fold)": "PLM\nFusionNet",
        "PLM-Only Ensemble (4 PLM Models)": "PLM-Only\nEnsemble",
        "Full Static Ensemble (power)": "Full Static\nEnsemble",
        "Full Adaptive Ensemble (bucket_power_cal)": "Full Adaptive\nEnsemble",
    }
    return mapping.get(name, name)


def plot_go_dag_and_target_coverage(
    terms_df: pd.DataFrame,
    selected_terms: List[str],
    term_to_aspect: Dict[str, str],
    dag_stage_scores: Dict[str, Dict[str, float]],
    top_300_terms: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Two-panel Assignment 2 summary plot:
      Left:  Aspect-level annotation coverage (%) and term balance comparing
             Assignment 1 Top-300 vs. Assignment 2 Aspect-Balanced Top-1500 (700/400/400).
      Right: GO DAG True-Path propagation gain across aspects (P, C, F, MEAN IA-Fmax):
             Train=Raw/Pred=Raw -> +Post-hoc DAG -> Train=Prop+DAG.
    """
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.6), dpi=110)

    # --- Left Panel: Target Coverage (Top-300 vs Top-1500) ---
    if top_300_terms is None:
        top_300_terms = terms_df["term"].value_counts().head(300).index.tolist()
    top_300_set = set(top_300_terms)
    top_1500_set = set(selected_terms)

    aspects = ["P", "C", "F", "ALL"]
    labels_left = ["P (BPO)", "C (CCO)", "F (MFO)", "ALL\n(Total)"]
    cov_300, cov_1500 = [], []
    cnt_300, cnt_1500 = [], []

    for asp in aspects:
        sub = terms_df if asp == "ALL" else terms_df[terms_df["aspect"] == asp]
        total_ann = max(len(sub), 1)
        m300 = sub["term"].isin(top_300_set)
        m1500 = sub["term"].isin(top_1500_set)
        cov_300.append(float(m300.sum()) / total_ann * 100.0)
        cov_1500.append(float(m1500.sum()) / total_ann * 100.0)
        if asp == "ALL":
            cnt_300.append(len(top_300_set))
            cnt_1500.append(len(top_1500_set))
        else:
            cnt_300.append(int(sub.loc[m300, "term"].nunique()))
            cnt_1500.append(sum(1 for t in selected_terms if term_to_aspect.get(t) == asp))

    x = np.arange(len(aspects))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, cov_300, width=w, label="Assignment 1: Top-300 (Global)", color="#7f8c8d", edgecolor="#2c3e50", linewidth=0.8)
    b2 = axes[0].bar(x + w / 2, cov_1500, width=w, label="Assignment 2: Top-1500 (P=700, C=400, F=400)", color="#1f77b4", edgecolor="#0f3d5e", linewidth=0.8)

    for rect, val, n_t in zip(b1, cov_300, cnt_300):
        axes[0].text(
            rect.get_x() + rect.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%\n({n_t})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#34495e",
        )
    for rect, val, n_t in zip(b2, cov_1500, cnt_1500):
        axes[0].text(
            rect.get_x() + rect.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%\n({n_t})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0f3d5e",
        )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_left, fontsize=10)
    axes[0].set_ylim(0, max(cov_1500) + 30)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].set_ylabel("Raw Training Annotation Coverage (%)", fontsize=10.5)
    axes[0].set_title("Target Expansion: Top-300 vs. Aspect-Balanced Top-1500\n(Bar labels show % coverage and # GO terms)", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True, fontsize=9)

    # --- Right Panel: GO DAG True-Path Propagation Gain ---
    stage_names = list(dag_stage_scores.keys())
    stage_colors = ["#e74c3c", "#f39c12", "#27ae60"]
    groups = ["P", "C", "F", "MEAN"]
    group_labels = [_ASPECT_FULL_NAMES[g] for g in groups]

    x2 = np.arange(len(groups))
    n_stages = len(stage_names)
    w2 = 0.78 / max(n_stages, 1)

    for s_idx, stage in enumerate(stage_names):
        vals = [float(dag_stage_scores[stage].get(g, 0.0)) for g in groups]
        offset = (s_idx - (n_stages - 1) / 2.0) * w2
        bars = axes[1].bar(
            x2 + offset,
            vals,
            width=w2 * 0.94,
            label=stage,
            color=stage_colors[s_idx % len(stage_colors)],
            edgecolor="#222222",
            linewidth=0.7,
        )
        for rect, v in zip(bars, vals):
            axes[1].text(
                rect.get_x() + rect.get_width() / 2,
                v + 0.008,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if s_idx == n_stages - 1 else "normal",
                rotation=0,
            )

    # Highlight net MEAN gain when >= 3 stages are provided
    if n_stages >= 3:
        m0 = float(dag_stage_scores[stage_names[0]].get("MEAN", 0.0))
        m1 = float(dag_stage_scores[stage_names[1]].get("MEAN", 0.0))
        m2 = float(dag_stage_scores[stage_names[-1]].get("MEAN", 0.0))
        axes[1].annotate(
            f"Post-hoc: +{m1 - m0:.4f}\nFull Prop: +{m2 - m0:.4f}",
            xy=(3 + ((n_stages - 1) / 2.0) * w2, m2 + 0.032),
            xytext=(2.48, 0.595),
            fontsize=8.8,
            fontweight="bold",
            color="#1e8449",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#eafaf1", edgecolor="#27ae60", lw=1.0),
            arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.2),
        )

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(group_labels, fontsize=10)
    axes[1].set_ylim(0.0, 0.69)
    axes[1].set_ylabel("IA-Weighted F_max (All Val, 16,481)", fontsize=10.5)
    axes[1].set_title("GO DAG True-Path Propagation Gain (Top-1500 CAFA Protocol)", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.8)

    plt.tight_layout()
    return fig


def plot_model_progression_by_aspect(
    val_all_df: pd.DataFrame,
    val_clean_df: Optional[pd.DataFrame] = None,
    cafa_first_place: Optional[float] = 0.5243,
) -> plt.Figure:
    """
    Grouped model-progression visualization across all Assignment 2 models:
      Left:  Per-aspect (P, C, F) and MEAN IA-Fmax on All Val (16,481).
      Right: MEAN IA-Fmax comparison between All Val (16,481) and Clean Val (16,115)
             verifying minimal sequence-overlap inflation.
    """
    sns.set_theme(style="whitegrid")
    n_models = len(val_all_df)
    n_panels = 2 if val_clean_df is not None else 1
    if n_panels == 2:
        fig_w = 18.2 if n_models > 8 else 17.0
        fig_h = 6.6 if n_models > 8 else 6.2
        fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h), dpi=110, gridspec_kw={"width_ratios": [1.62, 1.0]})
        ax_left, ax_right = axes[0], axes[1]
    else:
        fig, ax_left = plt.subplots(1, 1, figsize=(13.5 if n_models > 8 else 12.5, 5.8), dpi=110)
        ax_right = None

    models = val_all_df["Model"].tolist()
    short_labels = [_short_model_label(m) for m in models]
    x = np.arange(len(models))
    metrics = [
        ("P_IA", "P (BPO)", "#5dade2"),
        ("C_IA", "C (CCO)", "#58d68d"),
        ("F_IA", "F (MFO)", "#f5b041"),
        ("MEAN_IA_Fmax", "MEAN IA-Fmax", "#1b4f72"),
    ]
    w = 0.20 if n_models <= 8 else 0.195
    max_bar_val = 0.0

    for m_idx, (col, lbl, color) in enumerate(metrics):
        vals = val_all_df[col].to_numpy(dtype=float)
        if len(vals):
            max_bar_val = max(max_bar_val, float(np.nanmax(vals)))
        offset = (m_idx - 1.5) * w
        is_mean = col == "MEAN_IA_Fmax"
        bars = ax_left.bar(
            x + offset,
            vals,
            width=w * 0.94,
            label=lbl,
            color=color,
            edgecolor="#111111" if is_mean else "#444444",
            linewidth=1.1 if is_mean else 0.6,
        )
        lbl_fs = (6.8 if not is_mean else 7.3) if n_models > 8 else (7.3 if not is_mean else 7.8)
        for rect, v in zip(bars, vals):
            ax_left.text(
                rect.get_x() + rect.get_width() / 2,
                v + 0.008,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=lbl_fs,
                fontweight="bold" if is_mean else "normal",
                rotation=90,
            )

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(short_labels, fontsize=8.5 if n_models > 8 else 9.2)
    ax_left.set_ylim(0.0, max(0.68, max_bar_val + 0.135))
    ax_left.set_ylabel("IA-Weighted F_max", fontsize=10.5)
    ax_left.set_title("Model Progression by GO Aspect (All Val, 16,481 Proteins)", fontsize=11.8, fontweight="bold")
    ax_left.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.8)

    if ax_right is not None and val_clean_df is not None:
        clean_lookup = val_clean_df.set_index("Model")["MEAN_IA_Fmax"].to_dict()
        all_means = val_all_df["MEAN_IA_Fmax"].to_numpy(dtype=float)
        clean_means = np.array([float(clean_lookup.get(m, np.nan)) for m in models], dtype=float)

        y = np.arange(len(models))
        h = 0.37
        b_all = ax_right.barh(y + h / 2, all_means, height=h, label="All Val (16,481)", color="#1b4f72", edgecolor="#0d2c40", linewidth=0.7)
        b_cln = ax_right.barh(y - h / 2, clean_means, height=h, label="Clean Val (16,115, 0 exact dup)", color="#48c9b0", edgecolor="#117864", linewidth=0.7)

        val_fs = 7.8 if n_models > 8 else 8.3
        txt_bbox = dict(facecolor="white", alpha=0.78, edgecolor="none", pad=0.5)
        for rect, v in zip(b_all, all_means):
            ax_right.text(v + 0.004, rect.get_y() + rect.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=val_fs, fontweight="bold", color="#1b4f72", bbox=txt_bbox, zorder=4)
        for rect, v in zip(b_cln, clean_means):
            if np.isfinite(v):
                ax_right.text(v + 0.004, rect.get_y() + rect.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=val_fs, color="#117864", bbox=txt_bbox, zorder=4)

        if cafa_first_place is not None:
            ax_right.axvline(cafa_first_place, color="#c0392b", linestyle="--", linewidth=1.3, zorder=2, label=f"CAFA 6 1st Place ({cafa_first_place:.4f})")

        ax_right.set_yticks(y)
        ax_right.set_yticklabels([s.replace("\n", " ") for s in short_labels], fontsize=8.6 if n_models > 8 else 9.2)
        right_hi = max(0.585, float(np.nanmax(all_means)) + 0.075)
        ax_right.set_xlim(0.20, right_hi)
        ax_right.set_xlabel("MEAN IA-Weighted F_max", fontsize=10.5)
        ax_right.set_title("Generalization Check: All Val vs. Clean Val", fontsize=11.8, fontweight="bold")
        ax_right.legend(loc="lower right", frameon=True, fontsize=8.3)

    plt.tight_layout()
    return fig


def plot_homology_bucket_comparison(
    bucket_df: pd.DataFrame,
    models_to_plot: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Homology-stratified IA-Fmax breakdown across sequence-identity regimes
    (`no-hit`, `<35%`, `35-60%`, `60-85%`, `>=85%`) comparing DIAMOND (Tuned),
    Residual MLP, and Adaptive Ensemble, paired with a bottom subplot showing
    each bucket's protein share (%).
    """
    sns.set_theme(style="whitegrid")
    bucket_order = ["no-hit", "<35%", "35-60%", "60-85%", ">=85%"]
    present_buckets = [b for b in bucket_order if b in set(bucket_df["Bucket"])]

    if models_to_plot is None:
        preferred = ["DIAMOND (Aspect-Tuned)", "Residual MLP (5-Fold)", "Adaptive Ensemble"]
        available = list(dict.fromkeys(bucket_df["Model"].tolist()))
        models_to_plot = [m for m in preferred if m in available]
        if not models_to_plot:
            models_to_plot = available

    palette = {
        "DIAMOND (Aspect-Tuned)": "#e67e22",
        "Residual MLP (5-Fold)": "#3498db",
        "Phase-3 Adaptive Ensemble": "#5dade2",
        "PLM Cosine k-NN": "#8e44ad",
        "PLM Residual MLP": "#2980b9",
        "PLM MultiModal Fusion": "#16a085",
        "PLM-Only Ensemble": "#7d3c98",
        "Static Ensemble": "#9b59b6",
        "Full Static Ensemble": "#9b59b6",
        "Adaptive Ensemble": "#1e8449",
        "Full Adaptive Ensemble": "#1e8449",
    }
    fallback_colors = ["#e67e22", "#3498db", "#7d3c98", "#1e8449", "#c0392b"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(14.8, 7.4),
        dpi=110,
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.15], "hspace": 0.12},
    )

    x = np.arange(len(present_buckets))
    n_m = len(models_to_plot)
    w = 0.80 / max(n_m, 1)
    max_bar_v = 0.0

    for m_idx, model in enumerate(models_to_plot):
        sub = bucket_df[bucket_df["Model"] == model].set_index("Bucket")
        vals = [float(sub.loc[b, "MEAN_IA_Fmax"]) if b in sub.index else np.nan for b in present_buckets]
        if any(np.isfinite(vals)):
            max_bar_v = max(max_bar_v, float(np.nanmax(vals)))
        offset = (m_idx - (n_m - 1) / 2.0) * w
        color = palette.get(model, fallback_colors[m_idx % len(fallback_colors)])
        is_ens = m_idx == n_m - 1 and "Adaptive" in model
        bars = ax_top.bar(
            x + offset,
            vals,
            width=w * 0.94,
            label=model,
            color=color,
            edgecolor="#111111" if is_ens else "#333333",
            linewidth=1.1 if is_ens else 0.7,
        )
        for rect, v in zip(bars, vals):
            if np.isfinite(v):
                ax_top.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + 0.006,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.9 if n_m >= 4 else 8.3,
                    fontweight="bold" if is_ens else "normal",
                )

    # Annotate the critical no-hit gain for Full Adaptive Ensemble or Adaptive Ensemble
    target_ens = "Full Adaptive Ensemble" if "Full Adaptive Ensemble" in models_to_plot else (
        "Adaptive Ensemble" if "Adaptive Ensemble" in models_to_plot else None
    )
    if "no-hit" in present_buckets and target_ens is not None:
        nh_sub = bucket_df[bucket_df["Bucket"] == "no-hit"].set_index("Model")
        a_val = float(nh_sub.loc[target_ens, "MEAN_IA_Fmax"])
        ens_idx = models_to_plot.index(target_ens)
        ens_x = 0 + (ens_idx - (n_m - 1) / 2.0) * w
        if "Phase-3 Adaptive Ensemble" in models_to_plot and "DIAMOND (Aspect-Tuned)" in models_to_plot:
            p3_val = float(nh_sub.loc["Phase-3 Adaptive Ensemble", "MEAN_IA_Fmax"])
            d_val = float(nh_sub.loc["DIAMOND (Aspect-Tuned)", "MEAN_IA_Fmax"])
            ann_text = f"No-hit gain:\n+{a_val - p3_val:.4f} vs Phase-3\n+{a_val - d_val:.4f} vs DIAMOND"
            txt_xy = (0.36, min(0.585, a_val + 0.072))
        elif "DIAMOND (Aspect-Tuned)" in models_to_plot:
            d_val = float(nh_sub.loc["DIAMOND (Aspect-Tuned)", "MEAN_IA_Fmax"])
            ann_text = f"No-hit gain: +{a_val - d_val:.4f}\n({d_val:.4f} → {a_val:.4f})"
            txt_xy = (0.42, min(0.56, a_val + 0.115))
        else:
            ann_text = None
            txt_xy = (0.42, a_val + 0.08)

        if ann_text is not None:
            ax_top.annotate(
                ann_text,
                xy=(ens_x, a_val + 0.022),
                xytext=txt_xy,
                fontsize=8.8,
                fontweight="bold",
                color="#145a32",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#eafaf1", edgecolor="#1e8449", lw=1.0),
                arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.3),
            )

    ax_top.set_ylim(0.24, max(0.58, max_bar_v + 0.105))
    ax_top.set_ylabel("MEAN IA-Weighted F_max", fontsize=10.5)
    title_str = (
        "Homology-Stratified Performance Across Sequence-Identity Regimes (All Val, 16,481)"
        if target_ens == "Full Adaptive Ensemble"
        else "Homology-Stratified Performance: DIAMOND (Tuned) vs. Residual MLP vs. Adaptive Ensemble"
    )
    ax_top.set_title(title_str, fontsize=12, fontweight="bold")
    ax_top.legend(loc="upper left", frameon=True, fontsize=9.0, ncol=min(n_m, 4))

    # --- Bottom Panel: Bucket Protein Share (%) ---
    meta = (
        bucket_df[["Bucket", "Num_Proteins", "Share_Pct"]]
        .drop_duplicates(subset=["Bucket"])
        .set_index("Bucket")
    )
    shares = [float(meta.loc[b, "Share_Pct"]) for b in present_buckets]
    counts = [int(meta.loc[b, "Num_Proteins"]) for b in present_buckets]

    bars_bot = ax_bot.bar(x, shares, width=0.52, color="#5d6d7e", edgecolor="#2c3e50", linewidth=0.8, alpha=0.88)
    for rect, sh, cnt in zip(bars_bot, shares, counts):
        ax_bot.text(
            rect.get_x() + rect.get_width() / 2,
            sh + 1.0,
            f"{sh:.2f}% (n={cnt:,})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#2c3e50",
        )

    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(present_buckets, fontsize=10.5, fontweight="bold")
    ax_bot.set_xlabel("Max Sequence Identity to Training Set (DIAMOND Homology Regime)", fontsize=10.5)
    ax_bot.set_ylabel("Val Share (%)", fontsize=10)
    ax_bot.set_ylim(0, max(shares) + 9.5)

    fig.subplots_adjust(left=0.065, right=0.985, top=0.925, bottom=0.09, hspace=0.12)
    return fig


def plot_threshold_fmax_curves(
    y_true: np.ndarray,
    model_prob_map: Dict[str, np.ndarray],
    selected_terms: List[str],
    term_to_aspect: Dict[str, str],
    ia_map: Dict[str, float],
    thresholds: Optional[np.ndarray] = None,
) -> plt.Figure:
    """
    Plot IA-weighted F(t) curves across decision thresholds t in [0, 1] for each GO aspect
    (P, C, F), marking each model's optimal (t*, F_max) operating point.
    """
    sns.set_theme(style="whitegrid")
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.95, 48)

    aspect_specs = [
        ("P", "P — Biological Process (BPO, 700 terms)"),
        ("C", "C — Cellular Component (CCO, 400 terms)"),
        ("F", "F — Molecular Function (MFO, 400 terms)"),
    ]
    colors = ["#7f8c8d", "#2980b9", "#e67e22", "#9b59b6", "#16a085", "#1e8449"]
    linestyles = [":", "-.", "--", "--", "-", "-"]

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.4), dpi=110, sharey=False)

    for ax, (asp, title) in zip(axes, aspect_specs):
        idx = [i for i, t in enumerate(selected_terms) if term_to_aspect.get(t) == asp]
        sub_true = y_true[:, idx]
        w_ia = np.array([ia_map.get(selected_terms[i], 1.0) for i in idx], dtype=np.float32)

        best_overall_f = -1.0
        best_overall_t = 0.0
        n_curves = len(model_prob_map)

        for m_idx, (model_name, probs) in enumerate(model_prob_map.items()):
            res = compute_fmax(sub_true, probs[:, idx], weights=w_ia, thresholds=thresholds)
            t_arr = res["thresholds"]
            f_arr = res["f_scores"]
            f_opt = float(res["fmax"])
            t_opt = float(res["best_threshold"])

            is_best_model = m_idx == n_curves - 1
            col = "#1e8449" if is_best_model else colors[m_idx % (len(colors) - 1)]
            ls = "-" if is_best_model else linestyles[m_idx % len(linestyles)]
            lw = 2.7 if is_best_model else 1.75

            ax.plot(
                t_arr,
                f_arr,
                color=col,
                linestyle=ls,
                linewidth=lw,
                label=f"{model_name} (t*={t_opt:.2f}, {f_opt:.4f})",
            )
            ax.scatter(
                [t_opt],
                [f_opt],
                color=col,
                edgecolor="white",
                s=72 if is_best_model else 46,
                zorder=5,
                linewidth=1.1,
            )

            if f_opt > best_overall_f:
                best_overall_f = f_opt
                best_overall_t = t_opt

        ax.axvline(best_overall_t, color="#1e8449", linestyle="--", alpha=0.45, linewidth=1.1)
        ax.set_title(title, fontsize=11.2, fontweight="bold")
        ax.set_xlabel("Decision Threshold (t)", fontsize=10)
        ax.set_ylabel("IA-Weighted F1(t)", fontsize=10)
        ax.set_xlim(0.0, 0.96)
        ax.set_ylim(0.0, min(0.78, best_overall_f + 0.165))
        ax.legend(loc="upper right", frameon=True, fontsize=7.9)

    fig.suptitle("Decision Threshold Sweeps (IA-Weighted F(t) vs. t) Across GO Sub-Ontologies", fontsize=12.8, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


def plot_ablation_summary(
    feature_ablation_df: pd.DataFrame,
    loss_ablation_df: pd.DataFrame,
    diamond_tuning_df: pd.DataFrame,
) -> plt.Figure:
    """
    Three-panel ablation summary figure:
      Panel A: Fold-0 Feature Representation Ablation (Dense 3000 TF-IDF vs. SVD-384).
      Panel B: Fold-0 Loss Function Ablation (BCE vs. IA-BCE vs. IA-Norm).
      Panel C: DIAMOND Aspect-Specific Tuning Gain (Global vs. Aspect-Tuned + TaxPrior).
    """
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.4), dpi=110)

    # --- Panel A: Feature Representation Ablation (Fold-0 ResMLP) ---
    ax0 = axes[0]
    metrics_a = [("P_IA", "P"), ("C_IA", "C"), ("F_IA", "F"), ("MEAN_IA_Fmax", "MEAN")]
    x_a = np.arange(len(metrics_a))
    w_a = 0.36
    feat_colors = ["#1f77b4", "#95a5a6"]
    feat_labels = {
        "tfidf_3000_dense": "Dense 3000 TF-IDF (3,302d)",
        "tfidf_3000_svd384": "Truncated SVD-384 (686d)",
    }

    for r_idx, (_, row) in enumerate(feature_ablation_df.iterrows()):
        vals = [float(row[c]) for c, _ in metrics_a]
        lbl = feat_labels.get(str(row.get("kmer_mode", row.get("Model", ""))), str(row.get("Model", "")))
        offset = (r_idx - 0.5) * w_a
        bars = ax0.bar(x_a + offset, vals, width=w_a * 0.94, label=lbl, color=feat_colors[r_idx % len(feat_colors)], edgecolor="#2c3e50", linewidth=0.7)
        for rect, v in zip(bars, vals):
            ax0.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold" if r_idx == 0 else "normal")

    ax0.set_xticks(x_a)
    ax0.set_xticklabels([lbl for _, lbl in metrics_a], fontsize=10)
    ax0.set_ylim(0.0, 0.57)
    ax0.set_ylabel("IA-Weighted F_max (Fold-0 OOF)", fontsize=10)
    ax0.set_title("A. Feature Ablation: Dense TF-IDF vs. SVD-384", fontsize=11.2, fontweight="bold")
    ax0.legend(loc="upper left", frameon=True, fontsize=8.5)

    # --- Panel B: Loss Function Ablation (Fold-0 ResMLP) ---
    ax1 = axes[1]
    loss_names = loss_ablation_df["loss_label"].tolist() if "loss_label" in loss_ablation_df.columns else loss_ablation_df["Model"].tolist()
    pretty_loss = {
        "bce": "Standard\nBCE",
        "ia_bce_beta1.0": "IA-BCE\n(β=1.0)",
        "ia_bce_beta2.0": "IA-BCE\n(β=2.0)",
        "ia_norm": "IA-Norm\nBCE",
    }
    x_b = np.arange(len(loss_names))
    vals_b = loss_ablation_df["MEAN_IA_Fmax"].to_numpy(dtype=float)
    best_b = int(np.argmax(vals_b))
    bar_cols_b = ["#27ae60" if i == best_b else "#5dade2" for i in range(len(loss_names))]

    bars_b = ax1.bar(x_b, vals_b, width=0.56, color=bar_cols_b, edgecolor="#222222", linewidth=0.8)
    for i, (rect, v) in enumerate(zip(bars_b, vals_b)):
        suffix = " ★" if i == best_b else ""
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.0007, f"{v:.4f}{suffix}", ha="center", va="bottom", fontsize=9.0, fontweight="bold" if i == best_b else "normal")

    ax1.set_xticks(x_b)
    ax1.set_xticklabels([pretty_loss.get(n, n) for n in loss_names], fontsize=9.5)
    y_min_b = max(0.0, float(vals_b.min()) - 0.012)
    y_max_b = float(vals_b.max()) + 0.007
    ax1.set_ylim(y_min_b, y_max_b)
    ax1.set_ylabel("MEAN IA-Weighted F_max (Fold-0 OOF)", fontsize=10)
    ax1.set_title("B. Loss Function Ablation (Fold-0 ResMLP)", fontsize=11.2, fontweight="bold")

    # --- Panel C: DIAMOND Aspect-Specific Tuning Gain (All Val) ---
    ax2 = axes[2]
    x_c = np.arange(len(metrics_a))
    w_c = 0.36
    dia_colors = ["#e67e22", "#1e8449"]
    for r_idx, (_, row) in enumerate(diamond_tuning_df.iterrows()):
        vals = [float(row[c]) for c, _ in metrics_a]
        offset = (r_idx - 0.5) * w_c
        bars = ax2.bar(x_c + offset, vals, width=w_c * 0.94, label=str(row["Model"]), color=dia_colors[r_idx % len(dia_colors)], edgecolor="#222222", linewidth=0.7)
        for rect, v in zip(bars, vals):
            ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold" if r_idx == 1 else "normal")

    if len(diamond_tuning_df) >= 2:
        delta_d = float(diamond_tuning_df.iloc[1]["MEAN_IA_Fmax"]) - float(diamond_tuning_df.iloc[0]["MEAN_IA_Fmax"])
        ax2.annotate(
            f"Δ MEAN: +{delta_d:.4f}",
            xy=(3 + w_c / 2, float(diamond_tuning_df.iloc[1]["MEAN_IA_Fmax"]) + 0.03),
            xytext=(2.15, 0.60),
            fontsize=9.0,
            fontweight="bold",
            color="#1e8449",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#eafaf1", edgecolor="#1e8449", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.2),
        )

    ax2.set_xticks(x_c)
    ax2.set_xticklabels(["P\n(α=125,k=15)", "C\n(α=300,k=35)", "F\n(α=250,k=50)", "MEAN"], fontsize=9.2)
    ax2.set_ylim(0.0, 0.66)
    ax2.set_ylabel("IA-Weighted F_max (All Val, 16,481)", fontsize=10)
    ax2.set_title("C. DIAMOND Aspect-Specific Tuning Gain", fontsize=11.2, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.3)

    plt.tight_layout()
    return fig
