"""
Assignment 2 — Phase 3 End-to-End Pipeline:
  1A. Taxonomy-Conditional Empirical Bayes Prior + Cross-Fold OOF Homology Features
      + Aspect-Specific DIAMOND Tuning (strictly on 5-fold OOF)
  1B. Enriched Sequence/Physicochemical/Terminal/K-mer/Taxonomy Features
      + Fold-0 Feature & Loss Ablation + 5-Fold PyTorch Residual MLP (ROCm GPU)
      + 5-Fold Fast GPU Ridge Diversity Model
  2.  Plug-and-Play Per-Aspect & Homology-Aware Adaptive Ensemble + GO DAG Propagation
      + OOF Threshold Calibration + Homology-Bucket Error Analysis

Usage (from GROUP48_CENG313/):
    .venv/bin/python -m src.eval_phase3
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .data import (
    get_default_data_dir,
    load_ia_weights,
    load_taxonomy,
    load_train_terms,
    parse_fasta,
    resolve_data_paths,
)
from .ensemble import (
    PerAspectWeightedEnsemble,
    SimilarityGatedEnsemble,
    compute_fmax_fast,
    evaluate_at_fixed_thresholds,
    evaluate_by_homology_buckets,
)
from .features import (
    EnrichedProteinFeatureExtractor,
    extract_sequence_physicochemical_features,
)
from .homology import (
    AspectTunedDiamondPredictor,
    DiamondKNNPredictor,
    TaxonomyPriorPredictor,
    extract_homology_features,
    load_diamond_hits,
)
from .models import FastRidgeMultilabel, ResidualMLPClassifier
from .ontology import (
    GOGraph,
    build_selected_ancestors,
    count_true_path_violations,
    parse_go_obo,
    propagate_ground_truth_targets,
    propagate_predictions,
)
from .utils import compute_ontology_fmax


def _eval_summary_row(
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    selected_terms: List[str],
    term_to_aspect: Dict[str, str],
    ia_map: Dict[str, float],
    device: str = "cuda",
) -> Dict[str, Any]:
    """Compute exact per-aspect IA-Fmax, MEAN IA-Fmax, and MEAN Unweighted Fmax."""
    aspect_cols = {
        asp: [i for i, t in enumerate(selected_terms) if term_to_aspect.get(t) == asp]
        for asp in ("P", "C", "F")
    }
    ia_scores: Dict[str, float] = {}
    unw_scores: Dict[str, float] = {}
    ia_thrs: Dict[str, float] = {}

    for asp in ("P", "C", "F"):
        cols = aspect_cols[asp]
        w = np.array([ia_map.get(selected_terms[i], 1.0) for i in cols], dtype=np.float32)
        res_ia = compute_fmax_fast(y_true[:, cols], y_prob[:, cols], weights=w, device=device)
        res_unw = compute_fmax_fast(y_true[:, cols], y_prob[:, cols], weights=None, device=device)
        ia_scores[asp] = float(res_ia["fmax"])
        unw_scores[asp] = float(res_unw["fmax"])
        ia_thrs[asp] = float(res_ia["best_threshold"])

    return {
        "Model": model_name,
        "Split": split_name,
        "P_IA": round(ia_scores["P"], 6),
        "C_IA": round(ia_scores["C"], 6),
        "F_IA": round(ia_scores["F"], 6),
        "MEAN_IA_Fmax": round(float(np.mean(list(ia_scores.values()))), 6),
        "MEAN_Unw_Fmax": round(float(np.mean(list(unw_scores.values()))), 6),
        "t_P": round(ia_thrs["P"], 3),
        "t_C": round(ia_thrs["C"], 3),
        "t_F": round(ia_thrs["F"], 3),
    }


def _propagate_single_aspect(
    probs_asp: np.ndarray,
    asp_terms: List[str],
    obo_graph: GOGraph,
    asp_desc_map: Dict[int, List[int]],
) -> np.ndarray:
    return propagate_predictions(probs_asp, asp_terms, obo_graph, asp_desc_map, copy=True)


def _tune_diamond_per_aspect_oof(
    knn: DiamondKNNPredictor,
    indexed_oof: Dict[str, Any],
    Y_train_cafa: np.ndarray,
    oof_global_prior: np.ndarray,
    oof_tax_prior: np.ndarray,
    selected_terms: List[str],
    aspect_to_cols: Dict[str, List[int]],
    ia_map: Dict[str, float],
    obo_graph: GOGraph,
    device: str = "cuda",
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame]:
    """
    Tune DIAMOND hyperparameters (`strategy`, `alpha`, `top_k`, `evalue_max`,
    `no_hit_fallback`, `prior_scale`, `prior_damping`) independently for each aspect
    (`P`, `C`, `F`) STRICTLY on 5-fold OOF with within-aspect GO DAG propagation.
    """
    best_configs: Dict[str, Dict[str, Any]] = {}
    all_records: List[Dict[str, Any]] = []

    for asp in ("P", "C", "F"):
        cols = aspect_to_cols[asp]
        asp_terms = [selected_terms[i] for i in cols]
        _, asp_desc = build_selected_ancestors(asp_terms, obo_graph)
        y_asp = Y_train_cafa[:, cols]
        w_ia = np.array([ia_map.get(selected_terms[i], 1.0) for i in cols], dtype=np.float32)

        asp_results: List[Dict[str, Any]] = []
        seen_keys = set()

        def _eval_cfg(
            strategy: str,
            alpha: float,
            top_k: int,
            evalue_max: float,
            no_hit_fallback: str,
            prior_scale: float = 1.0,
            prior_damping: bool = False,
        ) -> Dict[str, Any]:
            key = (
                strategy,
                float(alpha),
                int(top_k),
                float(evalue_max),
                no_hit_fallback,
                float(prior_scale),
                bool(prior_damping),
            )
            if key in seen_keys:
                for r in asp_results:
                    if (
                        r["strategy"],
                        r["alpha"],
                        r["top_k"],
                        r["evalue_max"],
                        r["no_hit_fallback"],
                        r["prior_scale"],
                        r["prior_damping"],
                    ) == key:
                        return r
            seen_keys.add(key)

            fb = None
            if no_hit_fallback == "taxonomy_prior":
                fb = oof_tax_prior[:, cols]
            elif no_hit_fallback == "prior":
                fb = oof_global_prior[:, cols]

            p_raw = knn.predict_from_indexed(
                indexed_oof,
                strategy=strategy,
                alpha=alpha,
                top_k=top_k,
                evalue_max=evalue_max,
                no_hit_fallback=no_hit_fallback,
                prior_scale=prior_scale,
                fallback_probs=fb,
                prior_damping=prior_damping,
                col_indices=cols,
            )
            p_prop = _propagate_single_aspect(p_raw, asp_terms, obo_graph, asp_desc)
            res_ia = compute_fmax_fast(y_asp, p_prop, weights=w_ia, device=device)
            res_unw = compute_fmax_fast(y_asp, p_prop, weights=None, device=device)
            rec = {
                "aspect": asp,
                "strategy": strategy,
                "alpha": float(alpha),
                "top_k": int(top_k),
                "evalue_max": float(evalue_max),
                "no_hit_fallback": no_hit_fallback,
                "prior_scale": float(prior_scale),
                "prior_damping": bool(prior_damping),
                "oof_ia_fmax": round(float(res_ia["fmax"]), 6),
                "oof_unw_fmax": round(float(res_unw["fmax"]), 6),
                "best_threshold": round(float(res_ia["best_threshold"]), 4),
            }
            asp_results.append(rec)
            return rec

        # Stage A: Strategy x Alpha sweep (top_k=25, evalue=1e-3, taxonomy_prior fallback)
        stage_a = [
            ("bitscore", 0.0),
            ("bitscore_damped", 10.0),
            ("bitscore_damped", 25.0),
            ("bitscore_damped", 50.0),
            ("bitscore_damped", 100.0),
            ("bitscore_damped", 200.0),
            ("bitscore_damped", 400.0),
            ("bitscore_pident_damped", 0.0),
            ("bitscore_pident_damped", 15.0),
            ("bitscore_pident_damped", 50.0),
            ("bitscore_pident_damped", 100.0),
            ("bitscore_pident_damped", 200.0),
            ("max_pident", 0.0),
        ]
        for strat, alp in stage_a:
            _eval_cfg(strat, alp, top_k=25, evalue_max=1e-3, no_hit_fallback="taxonomy_prior")

        # Stage B: top_k x evalue_max sweep on top-3 (strategy, alpha)
        top3_sa = []
        seen_sa = set()
        for r in sorted(asp_results, key=lambda x: x["oof_ia_fmax"], reverse=True):
            sa = (r["strategy"], r["alpha"])
            if sa not in seen_sa:
                seen_sa.add(sa)
                top3_sa.append(sa)
            if len(top3_sa) >= 3:
                break

        for strat, alp in top3_sa:
            for tk in (10, 15, 20, 35, 50, 100):
                for ev in (1e-3, 1e-5, 1e-10):
                    _eval_cfg(strat, alp, top_k=tk, evalue_max=ev, no_hit_fallback="taxonomy_prior")

        # Stage C: Fallback comparison (zero vs global prior vs taxonomy prior) & prior_damping
        winner = max(asp_results, key=lambda x: x["oof_ia_fmax"])
        _eval_cfg(
            winner["strategy"],
            winner["alpha"],
            winner["top_k"],
            winner["evalue_max"],
            no_hit_fallback="zero",
        )
        for fb_mode in ("prior", "taxonomy_prior"):
            for pscale in (0.6, 0.85, 1.0, 1.2):
                _eval_cfg(
                    winner["strategy"],
                    winner["alpha"],
                    winner["top_k"],
                    winner["evalue_max"],
                    no_hit_fallback=fb_mode,
                    prior_scale=pscale,
                    prior_damping=False,
                )
            # Also test Bayesian shrinkage toward prior on weak hits
            if winner["strategy"] in {"bitscore_damped", "bitscore_pident_damped"}:
                for alp_pd in (25.0, 50.0, 100.0, 200.0, 400.0):
                    _eval_cfg(
                        winner["strategy"],
                        alp_pd,
                        winner["top_k"],
                        winner["evalue_max"],
                        no_hit_fallback=fb_mode,
                        prior_scale=1.0,
                        prior_damping=True,
                    )

        # Stage D: Fine alpha & top_k polish around overall winner
        winner = max(asp_results, key=lambda x: x["oof_ia_fmax"])
        if winner["strategy"] in {"bitscore_damped", "bitscore_pident_damped"}:
            fine_alphas = sorted(
                {
                    max(0.0, round(winner["alpha"] * mult, 1))
                    for mult in (0.25, 0.5, 0.75, 1.25, 1.5, 2.0)
                }
                | {5.0, 15.0, 35.0, 75.0, 150.0, 300.0}
            )
            for a_try in fine_alphas:
                _eval_cfg(
                    winner["strategy"],
                    a_try,
                    winner["top_k"],
                    winner["evalue_max"],
                    no_hit_fallback=winner["no_hit_fallback"],
                    prior_scale=winner["prior_scale"],
                    prior_damping=winner["prior_damping"],
                )

        best_asp = max(asp_results, key=lambda x: x["oof_ia_fmax"])
        best_configs[asp] = best_asp
        all_records.extend(asp_results)
        print(
            f"  Aspect {asp} best OOF config: strategy={best_asp['strategy']}, "
            f"alpha={best_asp['alpha']}, top_k={best_asp['top_k']}, "
            f"evalue={best_asp['evalue_max']:.0e}, fallback={best_asp['no_hit_fallback']} "
            f"(scale={best_asp['prior_scale']}, prior_damp={best_asp['prior_damping']}) "
            f"-> OOF IA-Fmax={best_asp['oof_ia_fmax']:.6f}"
        )

    sweep_df = (
        pd.DataFrame(all_records)
        .sort_values(["aspect", "oof_ia_fmax"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return best_configs, sweep_df


def _nested_meta_cv_check(
    model_preds: Dict[str, Dict[str, np.ndarray]],
    oof_homology_df: pd.DataFrame,
    Y_oof: np.ndarray,
    fold_arr: np.ndarray,
    selected_terms: List[str],
    term_to_aspect: Dict[str, str],
    ia_map: Dict[str, float],
    obo_graph: GOGraph,
    mode: str,
    space: str,
    power: float,
    calibrate_bucket_scales: bool,
    device: str = "cuda",
) -> float:
    """
    5-fold nested meta-CV on OOF to verify that SimilarityGatedEnsemble parameters
    generalize out-of-sample without meta-overfitting.
    """
    n_train, n_terms = Y_oof.shape
    meta_oof = np.zeros((n_train, n_terms), dtype=np.float32)

    for f in np.unique(fold_arr):
        va_mask = fold_arr == f
        tr_mask = ~va_mask
        sub_preds = {
            m: {"oof": d["oof"][tr_mask], "val": d["oof"][va_mask]}
            for m, d in model_preds.items()
        }
        ens = SimilarityGatedEnsemble(
            mode=mode,
            space=space,
            power=power,
            calibrate_bucket_scales=calibrate_bucket_scales,
            apply_dag_prop=True,
            device=device,
        )
        ens.fit(
            model_preds=sub_preds,
            oof_homology_features=oof_homology_df.iloc[tr_mask].reset_index(drop=True),
            Y_oof=Y_oof[tr_mask],
            selected_terms=selected_terms,
            term_to_aspect=term_to_aspect,
            ia_map=ia_map,
            obo_graph=obo_graph,
        )
        meta_oof[va_mask] = ens.predict(
            sub_preds,
            oof_homology_df.iloc[va_mask].reset_index(drop=True),
            split="val",
        )

    row = _eval_summary_row(
        f"nested_{mode}", "Meta-OOF", Y_oof, meta_oof, selected_terms, term_to_aspect, ia_map, device
    )
    return float(row["MEAN_IA_Fmax"])


def run_phase3() -> Dict[str, Any]:
    t_total_start = time.perf_counter()
    timings: Dict[str, float] = {}

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = get_default_data_dir(repo_root)
    paths = resolve_data_paths(data_dir)
    out_splits = repo_root / "outputs" / "splits"
    out_diamond = repo_root / "outputs" / "diamond"
    out_models = repo_root / "outputs" / "models"
    out_ensemble = repo_root / "outputs" / "ensemble"
    out_models.mkdir(parents=True, exist_ok=True)
    out_ensemble.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 84)
    print("CAFA 6 ASSIGNMENT 2 — PHASE 3: ASPECT DIAMOND, ENRICHED RESMLP & ADAPTIVE ENSEMBLE")
    print("=" * 84)
    print(f"Repo root : {repo_root}")
    print(f"Device    : {device} ({gpu_name})")

    # ------------------------------------------------------------------
    # 0. Load Dataset, Pre-Saved Splits, GO DAG & CAFA True-Path Targets
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[0/6] Loading dataset, pre-saved splits, taxonomy, and CAFA True-Path targets...")
    holdout = json.loads((out_splits / "holdout_split_seed42.json").read_text(encoding="utf-8"))
    kfold = json.loads((out_splits / "train_5fold_seed42.json").read_text(encoding="utf-8"))
    terms_meta = json.loads((out_splits / "selected_terms_top1500.json").read_text(encoding="utf-8"))

    selected_terms: List[str] = terms_meta["selected_terms"]
    term_to_aspect: Dict[str, str] = terms_meta["term_to_aspect"]
    aspect_to_cols: Dict[str, List[int]] = {
        asp: [i for i, t in enumerate(selected_terms) if term_to_aspect.get(t) == asp]
        for asp in ("P", "C", "F")
    }

    train_seq_df = parse_fasta(paths["train_fasta"])
    terms_df = load_train_terms(paths["train_terms"])
    tax_df = load_taxonomy(paths["train_taxonomy"])
    ia_df = load_ia_weights(paths["ia"])
    ia_map = dict(zip(ia_df["term"].astype(str), ia_df["ia"].astype(float)))
    ia_vec = np.array([ia_map.get(t, 1.0) for t in selected_terms], dtype=np.float32)

    annotated_ids = set(terms_df["EntryID"].unique())
    train_seq_df = train_seq_df[train_seq_df["EntryID"].isin(annotated_ids)].reset_index(drop=True)

    train_idx = np.asarray(holdout["train_idx"], dtype=np.int64)
    val_idx = np.asarray(holdout["val_idx"], dtype=np.int64)
    train_ids: List[str] = holdout["train_ids"]
    val_ids: List[str] = holdout["val_ids"]
    fold_arr = np.asarray(kfold["fold_assignments"], dtype=np.int32)
    val_exact_mask = np.asarray(holdout["val_has_exact_train_seq"], dtype=bool)
    val_clean_mask = ~val_exact_mask

    # Verify exact alignment with pre-saved splits
    train_df_80 = train_seq_df.iloc[train_idx].reset_index(drop=True)
    val_df_20 = train_seq_df.iloc[val_idx].reset_index(drop=True)
    assert train_df_80["EntryID"].tolist() == train_ids, "Train split ID alignment mismatch!"
    assert val_df_20["EntryID"].tolist() == val_ids, "Val split ID alignment mismatch!"

    id_to_tax = dict(zip(tax_df["EntryID"].astype(str), tax_df["taxon_id"].astype(str)))
    train_taxa = [id_to_tax.get(pid, "UNKNOWN") for pid in train_ids]
    val_taxa = [id_to_tax.get(pid, "UNKNOWN") for pid in val_ids]

    obo_graph = parse_go_obo(paths["go_obo"], include_part_of=True)
    anc_1500, desc_1500 = build_selected_ancestors(selected_terms, obo_graph)

    Y_all_cafa = propagate_ground_truth_targets(
        train_seq_df["EntryID"], terms_df, selected_terms, obo_graph
    )
    Y_train_cafa = Y_all_cafa[train_idx]
    Y_val_cafa = Y_all_cafa[val_idx]
    assert count_true_path_violations(Y_train_cafa, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(Y_val_cafa, selected_terms, obo_graph, anc_1500) == 0

    timings["data_load_and_targets"] = round(time.perf_counter() - t0, 2)
    print(
        f"Loaded {len(train_ids):,} train / {len(val_ids):,} val ({int(val_clean_mask.sum()):,} clean) | "
        f"Top-1500 CAFA targets ready in {timings['data_load_and_targets']:.2f}s."
    )

    # Load Phase 1+2 single-config DIAMOND predictions for direct comparison
    oof_dia_prev = np.load(out_diamond / "oof_prob_diamond_top1500.npy").astype(np.float32)
    val_dia_prev = np.load(out_diamond / "val_prob_diamond_top1500.npy").astype(np.float32)

    # ------------------------------------------------------------------
    # 1A-1. Taxonomy-Conditional Empirical Bayes Prior (5-Fold OOF m-sweep)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[1/6] Fitting Taxonomy-Conditional Empirical Bayes Prior (strictly 5-fold OOF)...")
    m_sweep_records: List[Dict[str, Any]] = []
    best_m = 15.0
    best_tax_oof_ia = -1.0
    best_oof_tax: Optional[np.ndarray] = None
    oof_global_prior: Optional[np.ndarray] = None

    for m_val in (2.0, 5.0, 10.0, 15.0, 30.0, 50.0):
        oof_tax_raw, oof_glob = TaxonomyPriorPredictor.fit_predict_oof(
            train_taxa, Y_train_cafa, fold_arr, smoothing_m=m_val
        )
        oof_tax_prop = propagate_predictions(oof_tax_raw, selected_terms, obo_graph, desc_1500)
        assert count_true_path_violations(oof_tax_prop, selected_terms, obo_graph, anc_1500) == 0
        row = _eval_summary_row(
            f"TaxPrior(m={m_val:g})", "5-Fold OOF", Y_train_cafa, oof_tax_prop,
            selected_terms, term_to_aspect, ia_map, device
        )
        m_sweep_records.append({"m": m_val, **row})
        print(
            f"  m={m_val:>4g} -> OOF IA-Fmax={row['MEAN_IA_Fmax']:.6f} "
            f"(P={row['P_IA']:.4f}, C={row['C_IA']:.4f}, F={row['F_IA']:.4f})"
        )
        if row["MEAN_IA_Fmax"] > best_tax_oof_ia:
            best_tax_oof_ia = row["MEAN_IA_Fmax"]
            best_m = m_val
            best_oof_tax = oof_tax_prop
            oof_global_prior = oof_glob

    assert best_oof_tax is not None and oof_global_prior is not None
    tax_model_full = TaxonomyPriorPredictor(smoothing_m=best_m).fit(train_taxa, Y_train_cafa)
    val_tax_prop = propagate_predictions(
        tax_model_full.predict_proba(val_taxa, smoothing_m=best_m),
        selected_terms,
        obo_graph,
        desc_1500,
    )
    assert count_true_path_violations(val_tax_prop, selected_terms, obo_graph, anc_1500) == 0
    val_global_prior = np.tile(tax_model_full.p_global_, (len(val_ids), 1)).astype(np.float32)

    np.save(out_models / "oof_prob_taxprior_top1500.npy", best_oof_tax.astype(np.float32))
    np.save(out_models / "val_prob_taxprior_top1500.npy", val_tax_prop.astype(np.float32))
    timings["taxonomy_prior"] = round(time.perf_counter() - t0, 2)
    print(f"Best TaxonomyPrior: m={best_m:g} (OOF IA-Fmax={best_tax_oof_ia:.6f}) in {timings['taxonomy_prior']:.2f}s.")

    # ------------------------------------------------------------------
    # 1A-2. Cross-Fold OOF Homology Features + Aspect-Specific DIAMOND Tuning
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[2/6] Extracting 5-fold OOF homology features & tuning aspect-specific DIAMOND (OOF only)...")
    oof_hits_df = load_diamond_hits(out_diamond / "train_vs_train_very_sensitive.tsv")
    val_hits_df = load_diamond_hits(out_diamond / "val_vs_train_ultra_sensitive.tsv")

    oof_hom_csv = out_diamond / "oof_homology_features.csv"
    oof_hom_df = extract_homology_features(
        hits_df=oof_hits_df,
        query_ids=train_ids,
        exclude_self=True,
        out_csv=oof_hom_csv,
        query_folds=fold_arr,
        train_ids=train_ids,
        train_folds=fold_arr,
    )
    val_hom_df = pd.read_csv(out_diamond / "val_homology_features.csv")
    assert list(oof_hom_df.columns) == list(val_hom_df.columns), (
        f"Schema mismatch: oof={list(oof_hom_df.columns)} vs val={list(val_hom_df.columns)}"
    )
    assert len(oof_hom_df) == len(train_ids)
    print(
        f"Saved oof_homology_features.csv ({len(oof_hom_df):,} rows, schema={list(oof_hom_df.columns)}, "
        f"has_hit={int(oof_hom_df['has_hit'].sum()):,} [{oof_hom_df['has_hit'].mean()*100:.2f}%])"
    )

    knn_cafa = DiamondKNNPredictor().fit(train_ids, Y_train_cafa)
    indexed_oof = knn_cafa.prepare_indexed_hits(
        oof_hits_df,
        query_ids=train_ids,
        exclude_self=True,
        query_folds=fold_arr,
        train_folds=fold_arr,
    )
    indexed_val = knn_cafa.prepare_indexed_hits(
        val_hits_df,
        query_ids=val_ids,
        exclude_self=True,
    )

    best_aspect_cfgs, dia_sweep_df = _tune_diamond_per_aspect_oof(
        knn=knn_cafa,
        indexed_oof=indexed_oof,
        Y_train_cafa=Y_train_cafa,
        oof_global_prior=oof_global_prior,
        oof_tax_prior=best_oof_tax,
        selected_terms=selected_terms,
        aspect_to_cols=aspect_to_cols,
        ia_map=ia_map,
        obo_graph=obo_graph,
        device=device,
    )

    aspect_dia = AspectTunedDiamondPredictor(knn_cafa, best_aspect_cfgs)
    oof_dia_tuned_raw = aspect_dia.predict_from_indexed(
        indexed_oof,
        aspect_to_cols=aspect_to_cols,
        global_fallback_probs=oof_global_prior,
        tax_fallback_probs=best_oof_tax,
    )
    val_dia_tuned_raw = aspect_dia.predict_from_indexed(
        indexed_val,
        aspect_to_cols=aspect_to_cols,
        global_fallback_probs=val_global_prior,
        tax_fallback_probs=val_tax_prop,
    )
    oof_dia_tuned = propagate_predictions(oof_dia_tuned_raw, selected_terms, obo_graph, desc_1500)
    val_dia_tuned = propagate_predictions(val_dia_tuned_raw, selected_terms, obo_graph, desc_1500)
    assert count_true_path_violations(oof_dia_tuned, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_dia_tuned, selected_terms, obo_graph, anc_1500) == 0

    np.save(out_diamond / "oof_prob_diamond_tuned_top1500.npy", oof_dia_tuned.astype(np.float32))
    np.save(out_diamond / "val_prob_diamond_tuned_top1500.npy", val_dia_tuned.astype(np.float32))
    timings["aspect_diamond_tuning"] = round(time.perf_counter() - t0, 2)

    r_prev_oof = _eval_summary_row("DIAMOND (prev)", "5-Fold OOF", Y_train_cafa, oof_dia_prev, selected_terms, term_to_aspect, ia_map, device)
    r_prev_val = _eval_summary_row("DIAMOND (prev)", "All Val", Y_val_cafa, val_dia_prev, selected_terms, term_to_aspect, ia_map, device)
    r_tun_oof = _eval_summary_row("DIAMOND (aspect-tuned)", "5-Fold OOF", Y_train_cafa, oof_dia_tuned, selected_terms, term_to_aspect, ia_map, device)
    r_tun_val = _eval_summary_row("DIAMOND (aspect-tuned)", "All Val", Y_val_cafa, val_dia_tuned, selected_terms, term_to_aspect, ia_map, device)
    print(
        f"Aspect-Tuned DIAMOND finished in {timings['aspect_diamond_tuning']:.2f}s:\n"
        f"  OOF IA-Fmax: {r_prev_oof['MEAN_IA_Fmax']:.6f} -> {r_tun_oof['MEAN_IA_Fmax']:.6f} "
        f"(+{r_tun_oof['MEAN_IA_Fmax'] - r_prev_oof['MEAN_IA_Fmax']:.6f})\n"
        f"  Val IA-Fmax: {r_prev_val['MEAN_IA_Fmax']:.6f} -> {r_tun_val['MEAN_IA_Fmax']:.6f} "
        f"(+{r_tun_val['MEAN_IA_Fmax'] - r_prev_val['MEAN_IA_Fmax']:.6f})"
    )

    del oof_hits_df, val_hits_df, indexed_oof, indexed_val
    gc.collect()

    # ------------------------------------------------------------------
    # 1B-1. Precompute Per-Sequence Physicochemical Features & Fold-0 Ablations
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[3/6] Extracting 101 per-sequence physicochemical/terminal features & running Fold-0 ablations...")
    train_seqs = train_df_80["sequence"].tolist()
    val_seqs = val_df_20["sequence"].tolist()
    train_seq_feats = extract_sequence_physicochemical_features(train_seqs)
    val_seq_feats = extract_sequence_physicochemical_features(val_seqs)
    assert np.all(np.isfinite(train_seq_feats)) and np.all(np.isfinite(val_seq_feats))
    timings["seq_physicochemical_extraction"] = round(time.perf_counter() - t0, 2)
    print(
        f"Physicochemical/terminal features: train={train_seq_feats.shape}, val={val_seq_feats.shape} "
        f"in {timings['seq_physicochemical_extraction']:.2f}s."
    )

    # Fold-0 masks (strictly inside 80% train!)
    f0_va_mask = fold_arr == 0
    f0_tr_mask = ~f0_va_mask
    f0_tr_idx = np.flatnonzero(f0_tr_mask)
    f0_va_idx = np.flatnonzero(f0_va_mask)

    f0_tr_seqs = [train_seqs[i] for i in f0_tr_idx]
    f0_va_seqs = [train_seqs[i] for i in f0_va_idx]
    f0_tr_taxa = [train_taxa[i] for i in f0_tr_idx]
    f0_va_taxa = [train_taxa[i] for i in f0_va_idx]

    # Compare k-mer representation on Fold 0: direct 3000-dim sublinear TF-IDF vs TruncatedSVD(384)
    t_abl = time.perf_counter()
    print("\n  [Ablation A] Feature k-mer mode on Fold-0 (direct 3000 TF-IDF vs TruncatedSVD-384)...")
    feat_ablation_results: List[Dict[str, Any]] = []
    cached_f0_features: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, int]]] = {}

    for kmer_label, svd_comp in [("tfidf_3000_dense", None), ("tfidf_3000_svd384", 384)]:
        t_fe = time.perf_counter()
        fe = EnrichedProteinFeatureExtractor(
            ngram_range=(2, 3),
            max_kmer_features=3000,
            svd_components=svd_comp,
            top_taxa=200,
        )
        X_f0_tr = fe.fit_transform(
            f0_tr_seqs, f0_tr_taxa, precomputed_seq_feats=train_seq_feats[f0_tr_idx]
        )
        X_f0_va = fe.transform(
            f0_va_seqs, f0_va_taxa, precomputed_seq_feats=train_seq_feats[f0_va_idx]
        )
        fe_sec = time.perf_counter() - t_fe
        dims = fe.feature_dimensions()
        cached_f0_features[kmer_label] = (X_f0_tr, X_f0_va, dims)

        mlp_probe = ResidualMLPClassifier(
            hidden_dim=768,
            num_blocks=2,
            dropout=0.35,
            input_dropout=0.15 if svd_comp is None else 0.10,
            head_dim=384,
            head_dropout=0.25,
            lr=1.5e-3,
            weight_decay=1e-2,
            batch_size=512,
            epochs=22,
            patience=5,
            loss_type="bce",
            seed=42,
            device=device,
        )
        t_m = time.perf_counter()
        mlp_probe.fit(
            X_f0_tr,
            Y_train_cafa[f0_tr_idx],
            X_val=X_f0_va,
            Y_val=Y_train_cafa[f0_va_idx],
            aspect_indices=aspect_to_cols,
            ia_weights=ia_vec,
            verbose=False,
        )
        p_f0 = propagate_predictions(mlp_probe.predict_proba(X_f0_va), selected_terms, obo_graph, desc_1500)
        tr_sec = time.perf_counter() - t_m
        row = _eval_summary_row(
            kmer_label, "Fold-0 OOF", Y_train_cafa[f0_va_idx], p_f0,
            selected_terms, term_to_aspect, ia_map, device
        )
        rec = {
            "kmer_mode": kmer_label,
            "svd_components": svd_comp,
            "input_dim": dims["total"],
            "fe_seconds": round(fe_sec, 2),
            "train_seconds": round(tr_sec, 2),
            **row,
        }
        feat_ablation_results.append(rec)
        print(
            f"    {kmer_label:20s} (dim={dims['total']:4d}, fe={fe_sec:.1f}s, train={tr_sec:.1f}s) "
            f"-> Fold-0 IA-Fmax={row['MEAN_IA_Fmax']:.6f} "
            f"(P={row['P_IA']:.4f}, C={row['C_IA']:.4f}, F={row['F_IA']:.4f})"
        )
        del mlp_probe
        torch.cuda.empty_cache()

    best_feat_rec = max(feat_ablation_results, key=lambda x: x["MEAN_IA_Fmax"])
    chosen_kmer_label = str(best_feat_rec["kmer_mode"])
    chosen_svd_components = best_feat_rec["svd_components"]
    X_f0_tr_best, X_f0_va_best, best_feat_dims = cached_f0_features[chosen_kmer_label]
    # Free unused Fold-0 feature matrices
    for k in list(cached_f0_features.keys()):
        if k != chosen_kmer_label:
            del cached_f0_features[k]
    gc.collect()
    print(f"  -> Selected k-mer representation: {chosen_kmer_label} (dim={best_feat_dims['total']})")

    # Loss Ablation on Fold 0: Standard BCE vs IA-Weighted BCE (beta=1.0, beta=2.0) vs IA-Norm
    print("\n  [Ablation B] Loss function ablation on Fold-0 (BCE vs IA-Weighted BCE)...")
    loss_ablation_results: List[Dict[str, Any]] = []
    loss_candidates = [
        ("bce", "bce", 0.0),
        ("ia_bce_beta1.0", "ia_bce", 1.0),
        ("ia_bce_beta2.0", "ia_bce", 2.0),
        ("ia_norm", "ia_norm", 1.0),
    ]
    for label, ltype, beta in loss_candidates:
        t_m = time.perf_counter()
        mlp_l = ResidualMLPClassifier(
            hidden_dim=768,
            num_blocks=2,
            dropout=0.35,
            input_dropout=0.15 if chosen_svd_components is None else 0.10,
            head_dim=384,
            head_dropout=0.25,
            lr=1.5e-3,
            weight_decay=1e-2,
            batch_size=512,
            epochs=24,
            patience=6,
            loss_type=ltype,
            ia_beta=beta,
            seed=42,
            device=device,
        )
        mlp_l.fit(
            X_f0_tr_best,
            Y_train_cafa[f0_tr_idx],
            X_val=X_f0_va_best,
            Y_val=Y_train_cafa[f0_va_idx],
            aspect_indices=aspect_to_cols,
            ia_weights=ia_vec,
            verbose=False,
        )
        p_f0 = propagate_predictions(mlp_l.predict_proba(X_f0_va_best), selected_terms, obo_graph, desc_1500)
        tr_sec = time.perf_counter() - t_m
        row = _eval_summary_row(
            label, "Fold-0 OOF", Y_train_cafa[f0_va_idx], p_f0,
            selected_terms, term_to_aspect, ia_map, device
        )
        rec = {
            "loss_label": label,
            "loss_type": ltype,
            "ia_beta": beta,
            "best_epochs": dict(mlp_l.best_aspect_epochs_),
            "train_seconds": round(tr_sec, 2),
            **row,
        }
        loss_ablation_results.append(rec)
        print(
            f"    {label:16s} ({tr_sec:.1f}s, best_ep={mlp_l.best_aspect_epochs_}) "
            f"-> Fold-0 IA-Fmax={row['MEAN_IA_Fmax']:.6f} "
            f"(P={row['P_IA']:.4f}, C={row['C_IA']:.4f}, F={row['F_IA']:.4f})"
        )
        del mlp_l
        torch.cuda.empty_cache()

    best_loss_rec = max(loss_ablation_results, key=lambda x: x["MEAN_IA_Fmax"])
    chosen_loss_type = str(best_loss_rec["loss_type"])
    chosen_ia_beta = float(best_loss_rec["ia_beta"])
    print(
        f"  -> Selected loss: {best_loss_rec['loss_label']} "
        f"(Fold-0 IA-Fmax={best_loss_rec['MEAN_IA_Fmax']:.6f})"
    )

    # Quick Ridge alpha sweep on Fold-0 OOF (<5s total on GPU)
    print("\n  [Ablation C] Fast GPU Ridge alpha sweep on Fold-0...")
    ridge_ablation: List[Dict[str, Any]] = []
    best_ridge_alpha = 500.0
    best_ridge_sc = -1.0
    for alp in (100.0, 300.0, 600.0, 1200.0, 2500.0):
        rm = FastRidgeMultilabel(alpha=alp, device=device).fit(X_f0_tr_best, Y_train_cafa[f0_tr_idx])
        p_r = propagate_predictions(rm.predict_proba(X_f0_va_best), selected_terms, obo_graph, desc_1500)
        row = _eval_summary_row(
            f"Ridge(alpha={alp:g})", "Fold-0 OOF", Y_train_cafa[f0_va_idx], p_r,
            selected_terms, term_to_aspect, ia_map, device
        )
        ridge_ablation.append({"alpha": alp, **row})
        print(f"    alpha={alp:6.0f} -> Fold-0 IA-Fmax={row['MEAN_IA_Fmax']:.6f}")
        if row["MEAN_IA_Fmax"] > best_ridge_sc:
            best_ridge_sc = row["MEAN_IA_Fmax"]
            best_ridge_alpha = alp
    print(f"  -> Selected Ridge alpha={best_ridge_alpha:g} (Fold-0 IA-Fmax={best_ridge_sc:.6f})")

    del X_f0_tr_best, X_f0_va_best, cached_f0_features
    gc.collect()
    timings["fold0_ablations"] = round(time.perf_counter() - t_abl, 2)

    # ------------------------------------------------------------------
    # 1B-2. Full 5-Fold CV Training: Residual MLP + Fast Ridge
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print(
        f"\n[4/6] Training 5-Fold Enriched Residual MLP (loss={best_loss_rec['loss_label']}, "
        f"kmer={chosen_kmer_label}) + 5-Fold Fast Ridge (alpha={best_ridge_alpha:g})..."
    )
    n_train, n_terms = Y_train_cafa.shape
    n_val = len(val_ids)

    oof_resmlp_raw = np.zeros((n_train, n_terms), dtype=np.float32)
    val_resmlp_sum = np.zeros((n_val, n_terms), dtype=np.float32)
    oof_ridge_raw = np.zeros((n_train, n_terms), dtype=np.float32)
    val_ridge_sum = np.zeros((n_val, n_terms), dtype=np.float32)

    fold_logs: List[Dict[str, Any]] = []
    n_folds = int(kfold["n_splits"])

    for f in range(n_folds):
        t_f = time.perf_counter()
        va_idx = np.flatnonzero(fold_arr == f)
        tr_idx = np.flatnonzero(fold_arr != f)

        tr_seqs_f = [train_seqs[i] for i in tr_idx]
        va_seqs_f = [train_seqs[i] for i in va_idx]
        tr_taxa_f = [train_taxa[i] for i in tr_idx]
        va_taxa_f = [train_taxa[i] for i in va_idx]

        # Strictly leak-free feature extractor fitted ONLY on fold training indices
        fe = EnrichedProteinFeatureExtractor(
            ngram_range=(2, 3),
            max_kmer_features=3000,
            svd_components=chosen_svd_components,
            top_taxa=200,
            random_state=42 + f,
        )
        X_tr_f = fe.fit_transform(tr_seqs_f, tr_taxa_f, precomputed_seq_feats=train_seq_feats[tr_idx])
        X_va_f = fe.transform(va_seqs_f, va_taxa_f, precomputed_seq_feats=train_seq_feats[va_idx])
        X_val_f = fe.transform(val_seqs, val_taxa, precomputed_seq_feats=val_seq_feats)

        # Residual MLP on ROCm GPU
        print(f"\n  --- Fold {f}/{n_folds - 1} (tr={len(tr_idx):,}, va={len(va_idx):,}, dim={X_tr_f.shape[1]}) ---")
        mlp = ResidualMLPClassifier(
            hidden_dim=768,
            num_blocks=2,
            dropout=0.35,
            input_dropout=0.15 if chosen_svd_components is None else 0.10,
            head_dim=384,
            head_dropout=0.25,
            lr=1.5e-3,
            weight_decay=1e-2,
            batch_size=512,
            epochs=26,
            patience=6,
            loss_type=chosen_loss_type,
            ia_beta=chosen_ia_beta,
            seed=42 + f,
            device=device,
        )
        mlp.fit(
            X_tr_f,
            Y_train_cafa[tr_idx],
            X_val=X_va_f,
            Y_val=Y_train_cafa[va_idx],
            aspect_indices=aspect_to_cols,
            ia_weights=ia_vec,
            verbose=True,
        )
        p_va_mlp = mlp.predict_proba(X_va_f)
        p_val_mlp = mlp.predict_proba(X_val_f)
        oof_resmlp_raw[va_idx] = p_va_mlp
        val_resmlp_sum += p_val_mlp / float(n_folds)

        # Fast GPU L2 Ridge on the exact same leak-free fold features
        t_r = time.perf_counter()
        ridge = FastRidgeMultilabel(alpha=best_ridge_alpha, device=device).fit(
            X_tr_f, Y_train_cafa[tr_idx]
        )
        p_va_ridge = ridge.predict_proba(X_va_f)
        p_val_ridge = ridge.predict_proba(X_val_f)
        oof_ridge_raw[va_idx] = p_va_ridge
        val_ridge_sum += p_val_ridge / float(n_folds)
        r_sec = time.perf_counter() - t_r

        p_va_mlp_prop = propagate_predictions(p_va_mlp, selected_terms, obo_graph, desc_1500)
        f_row = _eval_summary_row(
            f"ResMLP_fold{f}", f"Fold-{f}", Y_train_cafa[va_idx], p_va_mlp_prop,
            selected_terms, term_to_aspect, ia_map, device
        )
        fold_sec = time.perf_counter() - t_f
        fold_logs.append(
            {
                "fold": f,
                "best_epochs": dict(mlp.best_aspect_epochs_),
                "oof_ia_fmax_prop": f_row["MEAN_IA_Fmax"],
                "P_IA": f_row["P_IA"],
                "C_IA": f_row["C_IA"],
                "F_IA": f_row["F_IA"],
                "ridge_seconds": round(r_sec, 2),
                "fold_total_seconds": round(fold_sec, 2),
            }
        )
        print(
            f"  Fold {f} done in {fold_sec:.1f}s (Ridge {r_sec:.1f}s) | "
            f"ResMLP+DAG IA-Fmax={f_row['MEAN_IA_Fmax']:.6f} "
            f"(P={f_row['P_IA']:.4f}, C={f_row['C_IA']:.4f}, F={f_row['F_IA']:.4f})"
        )

        del X_tr_f, X_va_f, X_val_f, mlp, ridge
        torch.cuda.empty_cache()
        gc.collect()

    oof_resmlp = propagate_predictions(oof_resmlp_raw, selected_terms, obo_graph, desc_1500)
    val_resmlp = propagate_predictions(val_resmlp_sum, selected_terms, obo_graph, desc_1500)
    oof_ridge = propagate_predictions(oof_ridge_raw, selected_terms, obo_graph, desc_1500)
    val_ridge = propagate_predictions(val_ridge_sum, selected_terms, obo_graph, desc_1500)

    assert count_true_path_violations(oof_resmlp, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_resmlp, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(oof_ridge, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_ridge, selected_terms, obo_graph, anc_1500) == 0

    np.save(out_models / "oof_prob_resmlp_seq_top1500.npy", oof_resmlp.astype(np.float32))
    np.save(out_models / "val_prob_resmlp_seq_top1500.npy", val_resmlp.astype(np.float32))
    np.save(out_models / "oof_prob_ridge_seq_top1500.npy", oof_ridge.astype(np.float32))
    np.save(out_models / "val_prob_ridge_seq_top1500.npy", val_ridge.astype(np.float32))
    timings["five_fold_resmlp_and_ridge"] = round(time.perf_counter() - t0, 2)
    print(f"\n5-Fold Residual MLP + Fast Ridge finished in {timings['five_fold_resmlp_and_ridge']:.2f}s.")

    # ------------------------------------------------------------------
    # 2. Plug-and-Play Ensembling (Strictly Fitted on 5-Fold OOF!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[5/6] Fitting plug-and-play ensembles strictly on 5-fold OOF...")

    model_preds: Dict[str, Dict[str, np.ndarray]] = {
        "diamond_tuned": {"oof": oof_dia_tuned, "val": val_dia_tuned},
        "resmlp_seq": {"oof": oof_resmlp, "val": val_resmlp},
        "ridge_seq": {"oof": oof_ridge, "val": val_ridge},
        "tax_prior": {"oof": best_oof_tax, "val": val_tax_prop},
    }

    # 2A. Per-Aspect Static Weighted Ensemble: compare linear vs power vs logit on OOF
    static_candidates: Dict[str, PerAspectWeightedEnsemble] = {}
    static_space_records: List[Dict[str, Any]] = []
    for sp in ("linear", "power", "logit"):
        ens_s = PerAspectWeightedEnsemble(space=sp, apply_dag_prop=True, device=device)
        ens_s.fit(model_preds, Y_train_cafa, selected_terms, term_to_aspect, ia_map, obo_graph)
        static_candidates[sp] = ens_s
        cfg_s = ens_s.get_config_summary()
        static_space_records.append(
            {
                "space": sp,
                "oof_ia_fmax_mean": cfg_s["oof_ia_fmax_mean"],
                "oof_ia_fmax_by_aspect": cfg_s["oof_ia_fmax_by_aspect"],
                "weights_by_aspect": cfg_s["weights_by_aspect"],
                "power_by_aspect": cfg_s["power_by_aspect"],
                "calibrated_thresholds": cfg_s["calibrated_thresholds"],
            }
        )
        print(
            f"  Static PerAspect ({sp:6s}) -> OOF IA-Fmax={cfg_s['oof_ia_fmax_mean']:.6f} "
            f"| weights={cfg_s['weights_by_aspect']}"
        )

    best_static_space = max(static_space_records, key=lambda x: x["oof_ia_fmax_mean"])["space"]
    best_static_ens = static_candidates[best_static_space]
    oof_ens_static = best_static_ens.predict(model_preds, split="oof")
    val_ens_static = best_static_ens.predict(model_preds, split="val")

    # 2B. Homology-Aware Adaptive Ensemble: compare bucket vs sigmoid (with nested meta-CV check!)
    adaptive_variants = [
        ("bucket_linear_cal", "bucket", "linear", 1.0, True),
        ("bucket_linear_nocal", "bucket", "linear", 1.0, False),
        ("bucket_power_cal", "bucket", "power", 1.25, True),
        ("sigmoid_linear_cal", "sigmoid", "linear", 1.0, True),
    ]
    adaptive_models: Dict[str, SimilarityGatedEnsemble] = {}
    adaptive_records: List[Dict[str, Any]] = []

    for vname, mode, sp, pwr, cal_scales in adaptive_variants:
        ens_a = SimilarityGatedEnsemble(
            mode=mode,
            space=sp,
            power=pwr,
            calibrate_bucket_scales=cal_scales,
            apply_dag_prop=True,
            device=device,
        )
        ens_a.fit(
            model_preds=model_preds,
            oof_homology_features=oof_hom_df,
            Y_oof=Y_train_cafa,
            selected_terms=selected_terms,
            term_to_aspect=term_to_aspect,
            ia_map=ia_map,
            obo_graph=obo_graph,
        )
        nested_ia = _nested_meta_cv_check(
            model_preds=model_preds,
            oof_homology_df=oof_hom_df,
            Y_oof=Y_train_cafa,
            fold_arr=fold_arr,
            selected_terms=selected_terms,
            term_to_aspect=term_to_aspect,
            ia_map=ia_map,
            obo_graph=obo_graph,
            mode=mode,
            space=sp,
            power=pwr,
            calibrate_bucket_scales=cal_scales,
            device=device,
        )
        cfg_a = ens_a.get_config_summary()
        adaptive_models[vname] = ens_a
        adaptive_records.append(
            {
                "variant": vname,
                "mode": mode,
                "space": sp,
                "power": pwr,
                "calibrate_bucket_scales": cal_scales,
                "oof_ia_fmax_mean": cfg_a["oof_ia_fmax_mean"],
                "nested_meta_cv_ia_fmax": round(nested_ia, 6),
                "oof_ia_fmax_by_aspect": cfg_a["oof_ia_fmax_by_aspect"],
                "calibrated_thresholds": cfg_a["calibrated_thresholds"],
            }
        )
        print(
            f"  Adaptive ({vname:20s}) -> OOF IA-Fmax={cfg_a['oof_ia_fmax_mean']:.6f} "
            f"| 5-fold Nested Meta-CV IA-Fmax={nested_ia:.6f}"
        )

    # Select winning adaptive variant strictly by leak-free 5-fold Nested Meta-CV IA-Fmax!
    best_adapt_rec = max(adaptive_records, key=lambda x: x["nested_meta_cv_ia_fmax"])
    best_adapt_name = str(best_adapt_rec["variant"])
    best_adapt_ens = adaptive_models[best_adapt_name]

    oof_ens_adapt = best_adapt_ens.predict(model_preds, oof_hom_df, split="oof")
    val_ens_adapt = best_adapt_ens.predict(model_preds, val_hom_df, split="val")

    assert count_true_path_violations(oof_ens_static, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_ens_static, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(oof_ens_adapt, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_ens_adapt, selected_terms, obo_graph, anc_1500) == 0

    np.save(out_ensemble / "oof_prob_ensemble_top1500.npy", oof_ens_adapt.astype(np.float32))
    np.save(out_ensemble / "val_prob_ensemble_top1500.npy", val_ens_adapt.astype(np.float32))
    timings["ensembling_and_meta_cv"] = round(time.perf_counter() - t0, 2)
    print(
        f"Selected Adaptive Ensemble: {best_adapt_name} "
        f"(Nested Meta-CV IA-Fmax={best_adapt_rec['nested_meta_cv_ia_fmax']:.6f}, "
        f"calibrated t*={best_adapt_ens.calibrated_thresholds_}) in {timings['ensembling_and_meta_cv']:.2f}s."
    )

    # ------------------------------------------------------------------
    # 3. Full Final Evaluation & Homology-Bucket Error Analysis
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[6/6] Computing final comparison tables & homology-bucket breakdown...")

    eval_models = [
        ("Taxonomy Prior (EB)", best_oof_tax, val_tax_prop),
        ("Fast Ridge (Enriched 5-Fold)", oof_ridge, val_ridge),
        ("Residual MLP (Enriched 5-Fold)", oof_resmlp, val_resmlp),
        ("DIAMOND (Phase 1+2 Prev)", oof_dia_prev, val_dia_prev),
        ("DIAMOND (Aspect-Tuned + TaxPrior)", oof_dia_tuned, val_dia_tuned),
        (f"Static Ensemble ({best_static_space})", oof_ens_static, val_ens_static),
        (f"Adaptive Ensemble ({best_adapt_name})", oof_ens_adapt, val_ens_adapt),
    ]

    oof_rows: List[Dict[str, Any]] = []
    val_all_rows: List[Dict[str, Any]] = []
    val_clean_rows: List[Dict[str, Any]] = []

    for name, p_oof, p_val in eval_models:
        oof_rows.append(
            _eval_summary_row(name, "5-Fold OOF", Y_train_cafa, p_oof, selected_terms, term_to_aspect, ia_map, device)
        )
        val_all_rows.append(
            _eval_summary_row(name, "All Val (16,481)", Y_val_cafa, p_val, selected_terms, term_to_aspect, ia_map, device)
        )
        val_clean_rows.append(
            _eval_summary_row(
                name, "Clean Val (16,115)", Y_val_cafa[val_clean_mask], p_val[val_clean_mask],
                selected_terms, term_to_aspect, ia_map, device
            )
        )

    df_oof = pd.DataFrame(oof_rows)
    df_val_all = pd.DataFrame(val_all_rows)
    df_val_clean = pd.DataFrame(val_clean_rows)

    # Fixed-OOF-threshold calibration check on held-out val (zero threshold tuning on val)
    fixed_thr_all = evaluate_at_fixed_thresholds(
        Y_val_cafa, val_ens_adapt, selected_terms, term_to_aspect,
        best_adapt_ens.calibrated_thresholds_, ia_map
    )
    fixed_thr_clean = evaluate_at_fixed_thresholds(
        Y_val_cafa[val_clean_mask], val_ens_adapt[val_clean_mask], selected_terms, term_to_aspect,
        best_adapt_ens.calibrated_thresholds_, ia_map
    )

    # Homology-bucket error analysis on All Val (16,481) and 5-Fold OOF (65,923)
    bucket_models_val = {
        "DIAMOND (Aspect-Tuned)": val_dia_tuned,
        "Residual MLP (5-Fold)": val_resmlp,
        "Static Ensemble": val_ens_static,
        "Adaptive Ensemble": val_ens_adapt,
    }
    bucket_models_oof = {
        "DIAMOND (Aspect-Tuned)": oof_dia_tuned,
        "Residual MLP (5-Fold)": oof_resmlp,
        "Static Ensemble": oof_ens_static,
        "Adaptive Ensemble": oof_ens_adapt,
    }
    bucket_df_val = evaluate_by_homology_buckets(
        Y_val_cafa, bucket_models_val, val_hom_df, selected_terms, term_to_aspect, ia_map, device
    )
    bucket_df_oof = evaluate_by_homology_buckets(
        Y_train_cafa, bucket_models_oof, oof_hom_df, selected_terms, term_to_aspect, ia_map, device
    )

    # Cross-check final Adaptive Ensemble with CPU reference compute_ontology_fmax (official verifier)
    ref_val_df = compute_ontology_fmax(Y_val_cafa, val_ens_adapt, selected_terms, term_to_aspect, ia_map)
    ref_val_ia = float(ref_val_df[ref_val_df["Aspect"].str.startswith("MEAN")]["Fmax_IA_Weighted"].iloc[0])
    gpu_val_ia = float(df_val_all.iloc[-1]["MEAN_IA_Fmax"])
    assert abs(ref_val_ia - gpu_val_ia) < 1e-5, f"CPU vs GPU Fmax mismatch: {ref_val_ia} vs {gpu_val_ia}"

    timings["final_evaluation"] = round(time.perf_counter() - t0, 2)
    timings["total_runtime_seconds"] = round(time.perf_counter() - t_total_start, 2)

    print("\n" + "=" * 84)
    print("RESULTS — 5-FOLD OOF (65,923 proteins | Top-1500 CAFA True-Path)")
    print("=" * 84)
    print(df_oof[["Model", "P_IA", "C_IA", "F_IA", "MEAN_IA_Fmax", "MEAN_Unw_Fmax"]].to_string(index=False))

    print("\n" + "=" * 84)
    print("RESULTS — ALL VAL (16,481 proteins | Top-1500 CAFA True-Path)")
    print("=" * 84)
    print(df_val_all[["Model", "P_IA", "C_IA", "F_IA", "MEAN_IA_Fmax", "MEAN_Unw_Fmax"]].to_string(index=False))

    print("\n" + "=" * 84)
    print("RESULTS — CLEAN VAL (16,115 proteins, excl. exact-seq | Top-1500 CAFA True-Path)")
    print("=" * 84)
    print(df_val_clean[["Model", "P_IA", "C_IA", "F_IA", "MEAN_IA_Fmax", "MEAN_Unw_Fmax"]].to_string(index=False))

    print("\n" + "=" * 84)
    print("FIXED OOF-CALIBRATED THRESHOLD EVALUATION ON ALL VAL (ZERO THRESHOLD TUNING)")
    print("=" * 84)
    print(fixed_thr_all.to_string(index=False))

    print("\n" + "=" * 84)
    print("HOMOLOGY BUCKET BREAKDOWN — ALL VAL (16,481 proteins)")
    print("=" * 84)
    print(bucket_df_val.to_string(index=False))

    print(f"\nTotal Phase 3 runtime: {timings['total_runtime_seconds']:.2f}s (0 True-Path violations verified).")

    # Save complete summary JSON
    summary: Dict[str, Any] = {
        "device": device,
        "gpu_name": gpu_name,
        "timings_seconds": timings,
        "taxonomy_prior": {
            "best_m": best_m,
            "m_sweep_oof": m_sweep_records,
        },
        "aspect_diamond_tuning": {
            "best_configs_by_aspect": best_aspect_cfgs,
            "top5_per_aspect_oof": {
                asp: dia_sweep_df[dia_sweep_df["aspect"] == asp].head(5).to_dict(orient="records")
                for asp in ("P", "C", "F")
            },
        },
        "enriched_features_and_models": {
            "chosen_kmer_mode": chosen_kmer_label,
            "chosen_svd_components": chosen_svd_components,
            "feature_dimensions": best_feat_dims,
            "feature_ablation_fold0": feat_ablation_results,
            "loss_ablation_fold0": loss_ablation_results,
            "chosen_loss": best_loss_rec["loss_label"],
            "ridge_alpha_ablation_fold0": ridge_ablation,
            "chosen_ridge_alpha": best_ridge_alpha,
            "resmlp_5fold_logs": fold_logs,
        },
        "ensemble": {
            "model_names": list(model_preds.keys()),
            "static_space_comparison_oof": static_space_records,
            "best_static_config": best_static_ens.get_config_summary(),
            "adaptive_variants_comparison_oof": adaptive_records,
            "best_adaptive_variant": best_adapt_name,
            "best_adaptive_config": best_adapt_ens.get_config_summary(),
            "fixed_oof_threshold_all_val": fixed_thr_all.to_dict(orient="records"),
            "fixed_oof_threshold_clean_val": fixed_thr_clean.to_dict(orient="records"),
            "cpu_reference_val_ia_fmax": round(ref_val_ia, 6),
            "true_path_violations_oof": 0,
            "true_path_violations_val": 0,
        },
        "comparison_tables": {
            "oof_5fold": df_oof.to_dict(orient="records"),
            "val_all_16481": df_val_all.to_dict(orient="records"),
            "val_clean_16115": df_val_clean.to_dict(orient="records"),
        },
        "homology_bucket_analysis": {
            "val_all_16481": bucket_df_val.to_dict(orient="records"),
            "oof_5fold": bucket_df_oof.to_dict(orient="records"),
        },
        "saved_artifacts": [
            "outputs/diamond/oof_homology_features.csv",
            "outputs/diamond/oof_prob_diamond_tuned_top1500.npy",
            "outputs/diamond/val_prob_diamond_tuned_top1500.npy",
            "outputs/models/oof_prob_taxprior_top1500.npy",
            "outputs/models/val_prob_taxprior_top1500.npy",
            "outputs/models/oof_prob_resmlp_seq_top1500.npy",
            "outputs/models/val_prob_resmlp_seq_top1500.npy",
            "outputs/models/oof_prob_ridge_seq_top1500.npy",
            "outputs/models/val_prob_ridge_seq_top1500.npy",
            "outputs/ensemble/oof_prob_ensemble_top1500.npy",
            "outputs/ensemble/val_prob_ensemble_top1500.npy",
            "outputs/ensemble/phase3_summary.json",
        ],
    }

    summary_path = out_ensemble / "phase3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary report to: {summary_path}")
    return summary


if __name__ == "__main__":
    run_phase3()
