"""
Assignment 2 — Phase 4 PLM Modeling & Full Plug-and-Play Ensemble Pipeline.

Loads cached PLM embeddings from `outputs/embeddings/` (e.g. ESM-2 650M and/or ProtT5-XL),
reads shared Phase-3 splits and baseline predictions in read-only mode, trains four diverse
strictly leak-free 5-fold PLM models on Top-1500 CAFA True-Path targets, and evaluates
the full DIAMOND + Enriched ResMLP + PLM adaptive ensemble across All Val, Clean Val,
fixed OOF-calibrated thresholds, and all 5 homology regimes.

Usage (from GROUP48_CENG313_plm/):
    ../GROUP48_CENG313/.venv/bin/python -m src.eval_plm
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from .data import (
    load_ia_weights,
    load_taxonomy,
    load_train_terms,
    parse_fasta,
    resolve_data_paths,
)
from .embeddings import (
    load_and_verify_embeddings,
    resolve_default_data_and_ref_dirs,
    split_embeddings_by_holdout,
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
from .models import FastRidgeMultilabel
from .ontology import (
    GOGraph,
    build_selected_ancestors,
    count_true_path_violations,
    parse_go_obo,
    propagate_ground_truth_targets,
    propagate_predictions,
)
from .plm_models import (
    PLMCosineKNN,
    PLMLabelGraphMLP,
    PLMMultiModalFusionNet,
    PLMResidualMLP,
    build_normalized_go_adjacency,
    concat_normalized_streams,
    normalize_embedding_streams,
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


def _extract_homology_confidence_matrix(hom_df: pd.DataFrame) -> np.ndarray:
    """Convert homology summary CSV into a compact 5-feature leak-free confidence matrix."""
    has_hit = hom_df["has_hit"].to_numpy(dtype=np.float32)
    max_pident = (hom_df["max_pident"].to_numpy(dtype=np.float32) / 100.0).clip(0.0, 1.0)
    log_max_bs = np.log1p(np.maximum(hom_df["max_bitscore"].to_numpy(dtype=np.float32), 0.0))
    log_num_hits = np.log1p(np.maximum(hom_df["num_hits"].to_numpy(dtype=np.float32), 0.0))
    log_top5_bs = np.log1p(np.maximum(hom_df["mean_top5_bitscore"].to_numpy(dtype=np.float32), 0.0))
    return np.column_stack([has_hit, max_pident, log_max_bs, log_num_hits, log_top5_bs]).astype(
        np.float32
    )


def _discover_plm_embeddings(
    emb_dir: Path,
    expected_ids: List[str],
    holdout: Dict[str, Any],
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Dict[str, Any]]]:
    """
    Auto-discover verified cached PLM embeddings in `emb_dir` and split each into
    `(X_train_65923, X_val_16481)` aligned with `holdout_split_seed42.json`.
    """
    preferred_order = [
        ("esm2_650m_mean", "train_all_esm2_t33_650m_mean.npy"),
        ("esm2_650m_max", "train_all_esm2_t33_650m_max.npy"),
        ("prott5_xl_mean", "train_all_prott5_xl_mean.npy"),
        ("prott5_xl_max", "train_all_prott5_xl_max.npy"),
        ("ankh_base_mean", "train_all_ankh_base_mean.npy"),
        ("ankh_base_max", "train_all_ankh_base_max.npy"),
        ("esm2_150m_mean", "train_all_esm2_t30_150m_mean.npy"),
        ("esm2_150m_max", "train_all_esm2_t30_150m_max.npy"),
    ]
    streams: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    metas: Dict[str, Dict[str, Any]] = {}

    for key, fname in preferred_order:
        fpath = emb_dir / fname
        if not fpath.exists():
            continue
        arr, meta = load_and_verify_embeddings(fpath, expected_ids=expected_ids, as_float32=True)
        x_tr, x_va = split_embeddings_by_holdout(arr, expected_ids, holdout)
        streams[key] = (x_tr, x_va)
        metas[key] = {
            "path": str(fpath),
            "hf_name": meta.get("hf_name"),
            "pooling": meta.get("pooling"),
            "dim": int(arr.shape[1]),
            "dtype_on_disk": meta.get("dtype"),
            "elapsed_seconds": meta.get("elapsed_seconds"),
            "id_list_sha256": meta.get("id_list_sha256"),
        }
        del arr
        gc.collect()

    if not streams:
        raise FileNotFoundError(
            f"No cached PLM embeddings found in {emb_dir}. Run `python -m src.embeddings` first."
        )
    return streams, metas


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


def _nested_static_meta_cv_check(
    model_preds: Dict[str, Dict[str, np.ndarray]],
    Y_oof: np.ndarray,
    fold_arr: np.ndarray,
    selected_terms: List[str],
    term_to_aspect: Dict[str, str],
    ia_map: Dict[str, float],
    obo_graph: GOGraph,
    space: str,
    device: str = "cuda",
) -> float:
    n_train, n_terms = Y_oof.shape
    meta_oof = np.zeros((n_train, n_terms), dtype=np.float32)
    for f in np.unique(fold_arr):
        va_mask = fold_arr == f
        tr_mask = ~va_mask
        sub_preds = {
            m: {"oof": d["oof"][tr_mask], "val": d["oof"][va_mask]}
            for m, d in model_preds.items()
        }
        ens = PerAspectWeightedEnsemble(space=space, apply_dag_prop=True, device=device)
        ens.fit(sub_preds, Y_oof[tr_mask], selected_terms, term_to_aspect, ia_map, obo_graph)
        meta_oof[va_mask] = ens.predict(sub_preds, split="val")
    row = _eval_summary_row(
        f"nested_static_{space}",
        "Meta-OOF",
        Y_oof,
        meta_oof,
        selected_terms,
        term_to_aspect,
        ia_map,
        device,
    )
    return float(row["MEAN_IA_Fmax"])


def run_plm_phase4(
    n_seeds_mlp: int = 2,
    epochs_mlp: int = 26,
    epochs_fusion: int = 26,
    epochs_dagmlp: int = 26,
) -> Dict[str, Any]:
    t_total_start = time.perf_counter()
    timings: Dict[str, float] = {}

    repo_root = Path(__file__).resolve().parent.parent
    data_dir, ref_out_dir = resolve_default_data_and_ref_dirs(repo_root)
    paths = resolve_data_paths(data_dir)

    ref_splits = ref_out_dir / "splits"
    ref_diamond = ref_out_dir / "diamond"
    ref_models = ref_out_dir / "models"
    ref_ensemble = ref_out_dir / "ensemble"

    # ALL outputs written strictly inside the PLM worktree!
    out_emb = repo_root / "outputs" / "embeddings"
    out_models = repo_root / "outputs" / "models"
    out_ensemble = repo_root / "outputs" / "ensemble"
    out_models.mkdir(parents=True, exist_ok=True)
    out_ensemble.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 88)
    print("CAFA 6 ASSIGNMENT 2 — PHASE 4: PLM EMBEDDING MODELS & FULL ADAPTIVE ENSEMBLE")
    print("=" * 88)
    print(f"Worktree root : {repo_root}")
    print(f"Data dir (RO) : {data_dir}")
    print(f"Ref out  (RO) : {ref_out_dir}")
    print(f"Device        : {device} ({gpu_name})")

    # ------------------------------------------------------------------
    # 0. Load Splits, GO DAG, Targets, Phase-3 Baselines & PLM Embeddings
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[0/7] Loading shared splits, Top-1500 CAFA targets, Phase-3 baselines & PLM caches...")
    holdout = json.loads((ref_splits / "holdout_split_seed42.json").read_text(encoding="utf-8"))
    kfold = json.loads((ref_splits / "train_5fold_seed42.json").read_text(encoding="utf-8"))
    terms_meta = json.loads((ref_splits / "selected_terms_top1500.json").read_text(encoding="utf-8"))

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
    all_annotated_ids = train_seq_df["EntryID"].astype(str).tolist()

    train_idx = np.asarray(holdout["train_idx"], dtype=np.int64)
    val_idx = np.asarray(holdout["val_idx"], dtype=np.int64)
    train_ids: List[str] = holdout["train_ids"]
    val_ids: List[str] = holdout["val_ids"]
    fold_arr = np.asarray(kfold["fold_assignments"], dtype=np.int32)
    n_folds = int(kfold["n_splits"])
    val_exact_mask = np.asarray(holdout["val_has_exact_train_seq"], dtype=bool)
    val_clean_mask = ~val_exact_mask

    train_df_80 = train_seq_df.iloc[train_idx].reset_index(drop=True)
    val_df_20 = train_seq_df.iloc[val_idx].reset_index(drop=True)
    assert train_df_80["EntryID"].tolist() == train_ids
    assert val_df_20["EntryID"].tolist() == val_ids

    id_to_tax = dict(zip(tax_df["EntryID"].astype(str), tax_df["taxon_id"].astype(str)))
    train_taxa = [id_to_tax.get(pid, "UNKNOWN") for pid in train_ids]
    val_taxa = [id_to_tax.get(pid, "UNKNOWN") for pid in val_ids]
    train_seqs = train_df_80["sequence"].tolist()
    val_seqs = val_df_20["sequence"].tolist()

    obo_graph = parse_go_obo(paths["go_obo"], include_part_of=True)
    anc_1500, desc_1500 = build_selected_ancestors(selected_terms, obo_graph)

    Y_all_cafa = propagate_ground_truth_targets(
        all_annotated_ids, terms_df, selected_terms, obo_graph
    )
    Y_train_cafa = Y_all_cafa[train_idx]
    Y_val_cafa = Y_all_cafa[val_idx]
    assert count_true_path_violations(Y_train_cafa, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(Y_val_cafa, selected_terms, obo_graph, anc_1500) == 0

    # Read-only load of Phase-3 baseline artifacts
    oof_hom_df = pd.read_csv(ref_diamond / "oof_homology_features.csv")
    val_hom_df = pd.read_csv(ref_diamond / "val_homology_features.csv")
    assert oof_hom_df["EntryID"].astype(str).tolist() == train_ids
    assert val_hom_df["EntryID"].astype(str).tolist() == val_ids

    oof_dia_tuned = np.load(ref_diamond / "oof_prob_diamond_tuned_top1500.npy").astype(np.float32)
    val_dia_tuned = np.load(ref_diamond / "val_prob_diamond_tuned_top1500.npy").astype(np.float32)
    oof_resmlp_seq = np.load(ref_models / "oof_prob_resmlp_seq_top1500.npy").astype(np.float32)
    val_resmlp_seq = np.load(ref_models / "val_prob_resmlp_seq_top1500.npy").astype(np.float32)
    oof_ridge_seq = np.load(ref_models / "oof_prob_ridge_seq_top1500.npy").astype(np.float32)
    val_ridge_seq = np.load(ref_models / "val_prob_ridge_seq_top1500.npy").astype(np.float32)
    oof_taxprior = np.load(ref_models / "oof_prob_taxprior_top1500.npy").astype(np.float32)
    val_taxprior = np.load(ref_models / "val_prob_taxprior_top1500.npy").astype(np.float32)
    oof_ens_p3 = np.load(ref_ensemble / "oof_prob_ensemble_top1500.npy").astype(np.float32)
    val_ens_p3 = np.load(ref_ensemble / "val_prob_ensemble_top1500.npy").astype(np.float32)

    # Load and strictly verify PLM embedding caches
    plm_streams, plm_metas = _discover_plm_embeddings(out_emb, all_annotated_ids, holdout)
    mean_stream_keys = [k for k in plm_streams.keys() if k.endswith("_mean")]
    all_stream_keys = list(plm_streams.keys())
    if not mean_stream_keys:
        mean_stream_keys = all_stream_keys

    timings["load_data_and_embeddings"] = round(time.perf_counter() - t0, 2)
    print(f"Loaded {len(plm_streams)} verified PLM embedding stream(s) in {timings['load_data_and_embeddings']:.2f}s:")
    for k, m in plm_metas.items():
        print(f"  - {k:18s}: dim={m['dim']:4d} | hf={m['hf_name']} | sha256={str(m['id_list_sha256'])[:12]}...")

    n_train, n_terms = Y_train_cafa.shape
    n_val = len(val_ids)

    # ------------------------------------------------------------------
    # 1. PLMCosineKNN (GPU Exact Multi-PLM Cosine k-NN with OOF Tuning)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print(f"\n[1/7] Training & OOF-tuning PLMCosineKNN on mean stream(s): {mean_stream_keys}...")
    tr_mean_list = [plm_streams[k][0] for k in mean_stream_keys]
    va_mean_list = [plm_streams[k][1] for k in mean_stream_keys]

    # If multiple PLM mean streams exist (e.g. ESM-2 + ProtT5), tune similarity fusion weights on OOF
    knn_weight_candidates: List[List[float]]
    if len(mean_stream_keys) == 2:
        knn_weight_candidates = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.6, 0.4], [0.4, 0.6]]
    elif len(mean_stream_keys) > 2:
        unif = [1.0 / len(mean_stream_keys)] * len(mean_stream_keys)
        knn_weight_candidates = [unif]
    else:
        knn_weight_candidates = [[1.0]]

    best_knn_w = knn_weight_candidates[0]
    best_knn_probe_ia = -1.0
    knn_stream_ablation: List[Dict[str, Any]] = []

    if len(knn_weight_candidates) > 1:
        print("  Sweeping multi-PLM cosine similarity fusion weights on 5-fold OOF...")
        for w_cand in knn_weight_candidates:
            knn_probe = PLMCosineKNN(stream_weights=w_cand, device=device).fit(
                tr_mean_list, Y_train_cafa, ref_folds=fold_arr
            )
            oof_idx_p, oof_sim_p = knn_probe.precompute_topk_neighbors(
                tr_mean_list, query_folds=fold_arr, max_k=45
            )
            p_probe = knn_probe.predict_from_neighbors(
                oof_idx_p, oof_sim_p, top_k=35, kernel="power_damped",
                power=8.0, sim_floor=0.30, alpha=0.20, prior_probs=oof_taxprior, prior_damping=True
            )
            p_probe = propagate_predictions(p_probe, selected_terms, obo_graph, desc_1500)
            row = _eval_summary_row(
                f"kNN_w={w_cand}", "5-Fold OOF", Y_train_cafa, p_probe,
                selected_terms, term_to_aspect, ia_map, device
            )
            knn_stream_ablation.append({"weights": w_cand, **row})
            print(f"    weights={w_cand} -> probe OOF IA-Fmax={row['MEAN_IA_Fmax']:.6f}")
            if row["MEAN_IA_Fmax"] > best_knn_probe_ia:
                best_knn_probe_ia = row["MEAN_IA_Fmax"]
                best_knn_w = w_cand

    knn_model = PLMCosineKNN(stream_weights=best_knn_w, device=device).fit(
        tr_mean_list, Y_train_cafa, ref_folds=fold_arr
    )
    oof_nb_idx, oof_nb_sim = knn_model.precompute_topk_neighbors(
        tr_mean_list, query_folds=fold_arr, max_k=80
    )
    val_nb_idx, val_nb_sim = knn_model.precompute_topk_neighbors(
        va_mean_list, query_folds=None, max_k=80
    )
    oof_plm_knn, val_plm_knn, knn_best_cfgs = knn_model.tune_and_predict_per_aspect(
        oof_idx=oof_nb_idx,
        oof_sim=oof_nb_sim,
        val_idx=val_nb_idx,
        val_sim=val_nb_sim,
        Y_oof=Y_train_cafa,
        selected_terms=selected_terms,
        aspect_to_cols=aspect_to_cols,
        ia_map=ia_map,
        obo_graph=obo_graph,
        oof_prior=oof_taxprior,
        val_prior=val_taxprior,
        verbose=True,
    )
    assert count_true_path_violations(oof_plm_knn, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_plm_knn, selected_terms, obo_graph, anc_1500) == 0
    np.save(out_models / "oof_prob_plm_knn.npy", oof_plm_knn.astype(np.float32))
    np.save(out_models / "val_prob_plm_knn.npy", val_plm_knn.astype(np.float32))
    timings["plm_cosine_knn"] = round(time.perf_counter() - t0, 2)
    r_knn = _eval_summary_row("PLM Cosine k-NN", "5-Fold OOF", Y_train_cafa, oof_plm_knn, selected_terms, term_to_aspect, ia_map, device)
    print(
        f"PLMCosineKNN finished in {timings['plm_cosine_knn']:.2f}s | "
        f"OOF IA-Fmax={r_knn['MEAN_IA_Fmax']:.6f} (P={r_knn['P_IA']:.4f}, C={r_knn['C_IA']:.4f}, F={r_knn['F_IA']:.4f})"
    )
    del oof_nb_idx, oof_nb_sim, val_nb_idx, val_nb_sim, knn_model
    gc.collect()

    # ------------------------------------------------------------------
    # 2. Fast PLM Ridge Linear Probe (5-Fold CV, GPU Cholesky)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print(f"\n[2/7] Training 5-Fold Fast PLM Ridge linear probe on {all_stream_keys}...")
    X_tr_plm_all = concat_normalized_streams([plm_streams[k][0] for k in all_stream_keys])
    X_va_plm_all = concat_normalized_streams([plm_streams[k][1] for k in all_stream_keys])

    # Fold-0 alpha sweep for PLM Ridge
    f0_va = np.flatnonzero(fold_arr == 0)
    f0_tr = np.flatnonzero(fold_arr != 0)
    best_plm_ridge_alpha = 100.0
    best_plm_ridge_f0 = -1.0
    for alp in (10.0, 30.0, 80.0, 200.0, 500.0):
        rm = FastRidgeMultilabel(alpha=alp, device=device).fit(X_tr_plm_all[f0_tr], Y_train_cafa[f0_tr])
        pr = propagate_predictions(rm.predict_proba(X_tr_plm_all[f0_va]), selected_terms, obo_graph, desc_1500)
        sc = _eval_summary_row("r", "f0", Y_train_cafa[f0_va], pr, selected_terms, term_to_aspect, ia_map, device)["MEAN_IA_Fmax"]
        if sc > best_plm_ridge_f0:
            best_plm_ridge_f0 = sc
            best_plm_ridge_alpha = alp
    print(f"  Fold-0 selected PLM Ridge alpha={best_plm_ridge_alpha:g} (Fold-0 IA-Fmax={best_plm_ridge_f0:.6f})")

    oof_plm_ridge_raw = np.zeros((n_train, n_terms), dtype=np.float32)
    val_plm_ridge_sum = np.zeros((n_val, n_terms), dtype=np.float32)
    for f in range(n_folds):
        va_i = np.flatnonzero(fold_arr == f)
        tr_i = np.flatnonzero(fold_arr != f)
        rm = FastRidgeMultilabel(alpha=best_plm_ridge_alpha, device=device).fit(
            X_tr_plm_all[tr_i], Y_train_cafa[tr_i]
        )
        oof_plm_ridge_raw[va_i] = rm.predict_proba(X_tr_plm_all[va_i])
        val_plm_ridge_sum += rm.predict_proba(X_va_plm_all) / float(n_folds)

    oof_plm_ridge = propagate_predictions(oof_plm_ridge_raw, selected_terms, obo_graph, desc_1500)
    val_plm_ridge = propagate_predictions(val_plm_ridge_sum, selected_terms, obo_graph, desc_1500)
    assert count_true_path_violations(oof_plm_ridge, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_plm_ridge, selected_terms, obo_graph, anc_1500) == 0
    np.save(out_models / "oof_prob_plm_ridge.npy", oof_plm_ridge.astype(np.float32))
    np.save(out_models / "val_prob_plm_ridge.npy", val_plm_ridge.astype(np.float32))
    timings["plm_ridge"] = round(time.perf_counter() - t0, 2)
    r_pridge = _eval_summary_row("PLM Ridge (5-Fold)", "5-Fold OOF", Y_train_cafa, oof_plm_ridge, selected_terms, term_to_aspect, ia_map, device)
    print(
        f"PLM Ridge finished in {timings['plm_ridge']:.2f}s | "
        f"OOF IA-Fmax={r_pridge['MEAN_IA_Fmax']:.6f} (P={r_pridge['P_IA']:.4f}, C={r_pridge['C_IA']:.4f}, F={r_pridge['F_IA']:.4f})"
    )

    # ------------------------------------------------------------------
    # 3. PLMResidualMLP (5-Fold Pre-Norm SwiGLU Residual MLP, Multi-Seed)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print(f"\n[3/7] Fold-0 stream ablation & 5-Fold PLMResidualMLP ({n_seeds_mlp} seed(s)/fold)...")

    # Quick Fold-0 ablation comparing mean-only vs mean+max (and single vs dual PLM if present)
    stream_combos: Dict[str, List[str]] = {}
    if "esm2_650m_mean" in plm_streams:
        stream_combos["esm2_mean_only"] = ["esm2_650m_mean"]
    if "prott5_xl_mean" in plm_streams:
        stream_combos["prott5_mean_only"] = ["prott5_xl_mean"]
    if len(mean_stream_keys) > 1:
        stream_combos["multi_plm_mean"] = list(mean_stream_keys)
    if len(all_stream_keys) > len(mean_stream_keys):
        stream_combos["all_plm_mean_max"] = list(all_stream_keys)
    if not stream_combos:
        stream_combos["default_streams"] = list(all_stream_keys)

    stream_ablation_records: List[Dict[str, Any]] = []
    best_combo_name = list(stream_combos.keys())[-1]
    best_combo_f0 = -1.0

    for cname, skeys in stream_combos.items():
        x_f0_tr = concat_normalized_streams([plm_streams[k][0][f0_tr] for k in skeys])
        x_f0_va = concat_normalized_streams([plm_streams[k][0][f0_va] for k in skeys])
        probe = PLMResidualMLP(
            hidden_dim=1024,
            num_blocks=2,
            dropout=0.32,
            input_dropout=0.15,
            head_dim=512,
            head_dropout=0.25,
            lr=1.0e-3,
            weight_decay=1.5e-2,
            batch_size=256,
            epochs=min(20, epochs_mlp),
            warmup_epochs=1,
            patience=5,
            noise_std=0.04,
            mixup_alpha=0.25,
            mixup_prob=0.30,
            ema_decay=0.985,
            loss_type="bce",
            seed=42,
            device=device,
        )
        probe.fit(
            x_f0_tr, Y_train_cafa[f0_tr],
            X_val=x_f0_va, Y_val=Y_train_cafa[f0_va],
            aspect_indices=aspect_to_cols, ia_weights=ia_vec, verbose=False,
        )
        p_f0 = propagate_predictions(probe.predict_proba(x_f0_va), selected_terms, obo_graph, desc_1500)
        row = _eval_summary_row(cname, "Fold-0 OOF", Y_train_cafa[f0_va], p_f0, selected_terms, term_to_aspect, ia_map, device)
        stream_ablation_records.append({"combo": cname, "streams": skeys, "dim": int(x_f0_tr.shape[1]), **row})
        print(
            f"  [Stream Ablation] {cname:20s} (dim={x_f0_tr.shape[1]:4d}) -> "
            f"Fold-0 IA-Fmax={row['MEAN_IA_Fmax']:.6f} (P={row['P_IA']:.4f}, C={row['C_IA']:.4f}, F={row['F_IA']:.4f})"
        )
        if row["MEAN_IA_Fmax"] > best_combo_f0:
            best_combo_f0 = row["MEAN_IA_Fmax"]
            best_combo_name = cname
        del probe, x_f0_tr, x_f0_va
        torch.cuda.empty_cache()

    chosen_mlp_streams = stream_combos[best_combo_name]
    print(f"  -> Selected PLM stream combo for neural models: {best_combo_name} ({chosen_mlp_streams})")

    X_tr_mlp = concat_normalized_streams([plm_streams[k][0] for k in chosen_mlp_streams])
    X_va_mlp = concat_normalized_streams([plm_streams[k][1] for k in chosen_mlp_streams])

    oof_plm_mlp_raw = np.zeros((n_train, n_terms), dtype=np.float32)
    val_plm_mlp_sum = np.zeros((n_val, n_terms), dtype=np.float32)
    mlp_fold_logs: List[Dict[str, Any]] = []

    for f in range(n_folds):
        t_f = time.perf_counter()
        va_i = np.flatnonzero(fold_arr == f)
        tr_i = np.flatnonzero(fold_arr != f)
        va_seed_sum = np.zeros((len(va_i), n_terms), dtype=np.float32)
        val_seed_sum = np.zeros((n_val, n_terms), dtype=np.float32)
        best_eps_list = []

        for s_idx in range(n_seeds_mlp):
            model = PLMResidualMLP(
                hidden_dim=1024,
                num_blocks=2,
                expansion=1.5,
                dropout=0.32,
                input_dropout=0.15,
                head_dim=512,
                head_dropout=0.25,
                lr=1.0e-3,
                weight_decay=1.5e-2,
                batch_size=256,
                epochs=epochs_mlp,
                warmup_epochs=1,
                patience=6,
                noise_std=0.04,
                mixup_alpha=0.25,
                mixup_prob=0.30,
                ema_decay=0.985,
                loss_type="bce",
                seed=42 + f * 17 + s_idx * 101,
                device=device,
            )
            model.fit(
                X_tr_mlp[tr_i], Y_train_cafa[tr_i],
                X_val=X_tr_mlp[va_i], Y_val=Y_train_cafa[va_i],
                aspect_indices=aspect_to_cols, ia_weights=ia_vec,
                verbose=(s_idx == 0),
            )
            va_seed_sum += model.predict_proba(X_tr_mlp[va_i]) / float(n_seeds_mlp)
            val_seed_sum += model.predict_proba(X_va_mlp) / float(n_seeds_mlp)
            best_eps_list.append(dict(model.best_aspect_epochs_))
            del model
            torch.cuda.empty_cache()

        oof_plm_mlp_raw[va_i] = va_seed_sum
        val_plm_mlp_sum += val_seed_sum / float(n_folds)
        p_prop_f = propagate_predictions(va_seed_sum, selected_terms, obo_graph, desc_1500)
        f_row = _eval_summary_row(f"PLMResMLP_f{f}", f"Fold-{f}", Y_train_cafa[va_i], p_prop_f, selected_terms, term_to_aspect, ia_map, device)
        f_sec = time.perf_counter() - t_f
        mlp_fold_logs.append({"fold": f, "best_epochs": best_eps_list, "seconds": round(f_sec, 1), **f_row})
        print(
            f"  [PLMResidualMLP] Fold {f} ({f_sec:.1f}s) -> IA-Fmax={f_row['MEAN_IA_Fmax']:.6f} "
            f"(P={f_row['P_IA']:.4f}, C={f_row['C_IA']:.4f}, F={f_row['F_IA']:.4f})"
        )

    oof_plm_mlp = propagate_predictions(oof_plm_mlp_raw, selected_terms, obo_graph, desc_1500)
    val_plm_mlp = propagate_predictions(val_plm_mlp_sum, selected_terms, obo_graph, desc_1500)
    assert count_true_path_violations(oof_plm_mlp, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_plm_mlp, selected_terms, obo_graph, anc_1500) == 0
    np.save(out_models / "oof_prob_plm_mlp.npy", oof_plm_mlp.astype(np.float32))
    np.save(out_models / "val_prob_plm_mlp.npy", val_plm_mlp.astype(np.float32))
    timings["plm_residual_mlp"] = round(time.perf_counter() - t0, 2)
    r_pmlp = _eval_summary_row("PLM Residual MLP (5-Fold)", "5-Fold OOF", Y_train_cafa, oof_plm_mlp, selected_terms, term_to_aspect, ia_map, device)
    print(
        f"PLMResidualMLP finished in {timings['plm_residual_mlp']:.2f}s | "
        f"OOF IA-Fmax={r_pmlp['MEAN_IA_Fmax']:.6f} (P={r_pmlp['P_IA']:.4f}, C={r_pmlp['C_IA']:.4f}, F={r_pmlp['F_IA']:.4f})"
    )

    # ------------------------------------------------------------------
    # 4. PLMLabelGraphMLP (5-Fold GO-DAG Hierarchy-Aware MLP + IA-BCE)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[4/7] Training 5-Fold PLMLabelGraphMLP (GO-DAG message passing + IA-weighted BCE)...")
    go_adj = build_normalized_go_adjacency(selected_terms, obo_graph)

    oof_plm_dag_raw = np.zeros((n_train, n_terms), dtype=np.float32)
    val_plm_dag_sum = np.zeros((n_val, n_terms), dtype=np.float32)
    dag_fold_logs: List[Dict[str, Any]] = []

    for f in range(n_folds):
        t_f = time.perf_counter()
        va_i = np.flatnonzero(fold_arr == f)
        tr_i = np.flatnonzero(fold_arr != f)

        dag_model = PLMLabelGraphMLP(
            go_adj=go_adj,
            hidden_dim=1024,
            num_blocks=2,
            dropout=0.32,
            input_dropout=0.15,
            cooc_rank=128,
            lr=1.0e-3,
            weight_decay=1.5e-2,
            batch_size=256,
            epochs=epochs_dagmlp,
            warmup_epochs=1,
            patience=6,
            noise_std=0.04,
            mixup_alpha=0.25,
            mixup_prob=0.30,
            ema_decay=0.985,
            loss_type="ia_bce",
            ia_beta=1.0,
            seed=2025 + f * 31,
            device=device,
        )
        dag_model.fit(
            X_tr_mlp[tr_i], Y_train_cafa[tr_i],
            X_val=X_tr_mlp[va_i], Y_val=Y_train_cafa[va_i],
            aspect_indices=aspect_to_cols, ia_weights=ia_vec,
            verbose=False,
        )
        p_va = dag_model.predict_proba(X_tr_mlp[va_i])
        p_val = dag_model.predict_proba(X_va_mlp)
        oof_plm_dag_raw[va_i] = p_va
        val_plm_dag_sum += p_val / float(n_folds)

        p_prop_f = propagate_predictions(p_va, selected_terms, obo_graph, desc_1500)
        f_row = _eval_summary_row(f"PLMLabelGraph_f{f}", f"Fold-{f}", Y_train_cafa[va_i], p_prop_f, selected_terms, term_to_aspect, ia_map, device)
        f_sec = time.perf_counter() - t_f
        dag_fold_logs.append({"fold": f, "best_epochs": dict(dag_model.best_aspect_epochs_), "seconds": round(f_sec, 1), **f_row})
        print(
            f"  [PLMLabelGraphMLP] Fold {f} ({f_sec:.1f}s) -> IA-Fmax={f_row['MEAN_IA_Fmax']:.6f} "
            f"(P={f_row['P_IA']:.4f}, C={f_row['C_IA']:.4f}, F={f_row['F_IA']:.4f})"
        )
        del dag_model
        torch.cuda.empty_cache()

    oof_plm_dag = propagate_predictions(oof_plm_dag_raw, selected_terms, obo_graph, desc_1500)
    val_plm_dag = propagate_predictions(val_plm_dag_sum, selected_terms, obo_graph, desc_1500)
    assert count_true_path_violations(oof_plm_dag, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_plm_dag, selected_terms, obo_graph, anc_1500) == 0
    np.save(out_models / "oof_prob_plm_dagmlp.npy", oof_plm_dag.astype(np.float32))
    np.save(out_models / "val_prob_plm_dagmlp.npy", val_plm_dag.astype(np.float32))
    timings["plm_label_graph_mlp"] = round(time.perf_counter() - t0, 2)
    r_pdag = _eval_summary_row("PLM Label-Graph MLP (5-Fold)", "5-Fold OOF", Y_train_cafa, oof_plm_dag, selected_terms, term_to_aspect, ia_map, device)
    print(
        f"PLMLabelGraphMLP finished in {timings['plm_label_graph_mlp']:.2f}s | "
        f"OOF IA-Fmax={r_pdag['MEAN_IA_Fmax']:.6f} (P={r_pdag['P_IA']:.4f}, C={r_pdag['C_IA']:.4f}, F={r_pdag['F_IA']:.4f})"
    )

    del X_tr_mlp, X_va_mlp, X_tr_plm_all, X_va_plm_all
    gc.collect()

    # ------------------------------------------------------------------
    # 5. PLMMultiModalFusionNet (5-Fold Gated Multi-Modal Fusion)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[5/7] Training 5-Fold PLMMultiModalFusionNet (PLM towers + Bio/Tax tower + Homology tower)...")
    train_seq_feats = extract_sequence_physicochemical_features(train_seqs)
    val_seq_feats = extract_sequence_physicochemical_features(val_seqs)
    train_hom_raw = _extract_homology_confidence_matrix(oof_hom_df)
    val_hom_raw = _extract_homology_confidence_matrix(val_hom_df)

    # Pre-normalize each chosen PLM stream independently
    norm_tr_streams, _ = normalize_embedding_streams([plm_streams[k][0] for k in chosen_mlp_streams])
    norm_va_streams, _ = normalize_embedding_streams([plm_streams[k][1] for k in chosen_mlp_streams])

    oof_plm_fusion_raw = np.zeros((n_train, n_terms), dtype=np.float32)
    val_plm_fusion_sum = np.zeros((n_val, n_terms), dtype=np.float32)
    fusion_fold_logs: List[Dict[str, Any]] = []

    for f in range(n_folds):
        t_f = time.perf_counter()
        va_i = np.flatnonzero(fold_arr == f)
        tr_i = np.flatnonzero(fold_arr != f)

        # Strictly leak-free enriched bio + kmer SVD + taxonomy features fitted ONLY on tr_i
        fe = EnrichedProteinFeatureExtractor(
            ngram_range=(2, 3),
            max_kmer_features=3000,
            svd_components=256,
            top_taxa=200,
            random_state=42 + f,
        )
        X_bio_tr = fe.fit_transform(
            [train_seqs[i] for i in tr_i],
            [train_taxa[i] for i in tr_i],
            precomputed_seq_feats=train_seq_feats[tr_i],
        )
        X_bio_va = fe.transform(
            [train_seqs[i] for i in va_i],
            [train_taxa[i] for i in va_i],
            precomputed_seq_feats=train_seq_feats[va_i],
        )
        X_bio_val = fe.transform(val_seqs, val_taxa, precomputed_seq_feats=val_seq_feats)

        # Strictly leak-free homology confidence scaler fitted ONLY on tr_i
        hom_scaler = StandardScaler()
        X_hom_tr = np.clip(hom_scaler.fit_transform(train_hom_raw[tr_i]), -6.0, 6.0).astype(np.float32)
        X_hom_va = np.clip(hom_scaler.transform(train_hom_raw[va_i]), -6.0, 6.0).astype(np.float32)
        X_hom_val = np.clip(hom_scaler.transform(val_hom_raw), -6.0, 6.0).astype(np.float32)

        # Pack modalities: [each PLM stream..., bio+tax block, homology summary block]
        X_tr_pack, mod_dims = PLMMultiModalFusionNet.pack_modalities(
            [s[tr_i] for s in norm_tr_streams] + [X_bio_tr, X_hom_tr]
        )
        X_va_pack, _ = PLMMultiModalFusionNet.pack_modalities(
            [s[va_i] for s in norm_tr_streams] + [X_bio_va, X_hom_va]
        )
        X_val_pack, _ = PLMMultiModalFusionNet.pack_modalities(
            list(norm_va_streams) + [X_bio_val, X_hom_val]
        )

        fusion_model = PLMMultiModalFusionNet(
            modality_dims=mod_dims,
            tower_dim=384,
            fusion_dim=1024,
            num_blocks=2,
            dropout=0.32,
            modality_dropout=0.15,
            head_dim=512,
            head_dropout=0.25,
            lr=1.0e-3,
            weight_decay=1.5e-2,
            batch_size=256,
            epochs=epochs_fusion,
            warmup_epochs=1,
            patience=6,
            noise_std=0.04,
            mixup_alpha=0.20,
            mixup_prob=0.25,
            ema_decay=0.985,
            loss_type="bce",
            seed=777 + f * 23,
            device=device,
        )
        fusion_model.fit(
            X_tr_pack, Y_train_cafa[tr_i],
            X_val=X_va_pack, Y_val=Y_train_cafa[va_i],
            aspect_indices=aspect_to_cols, ia_weights=ia_vec,
            verbose=False,
        )
        p_va = fusion_model.predict_proba(X_va_pack)
        p_val = fusion_model.predict_proba(X_val_pack)
        oof_plm_fusion_raw[va_i] = p_va
        val_plm_fusion_sum += p_val / float(n_folds)

        p_prop_f = propagate_predictions(p_va, selected_terms, obo_graph, desc_1500)
        f_row = _eval_summary_row(f"PLMFusion_f{f}", f"Fold-{f}", Y_train_cafa[va_i], p_prop_f, selected_terms, term_to_aspect, ia_map, device)
        f_sec = time.perf_counter() - t_f
        fusion_fold_logs.append({"fold": f, "modality_dims": mod_dims, "best_epochs": dict(fusion_model.best_aspect_epochs_), "seconds": round(f_sec, 1), **f_row})
        print(
            f"  [PLMMultiModalFusion] Fold {f} (dims={mod_dims}, {f_sec:.1f}s) -> "
            f"IA-Fmax={f_row['MEAN_IA_Fmax']:.6f} (P={f_row['P_IA']:.4f}, C={f_row['C_IA']:.4f}, F={f_row['F_IA']:.4f})"
        )

        del X_tr_pack, X_va_pack, X_val_pack, X_bio_tr, X_bio_va, X_bio_val, fusion_model
        torch.cuda.empty_cache()
        gc.collect()

    oof_plm_fusion = propagate_predictions(oof_plm_fusion_raw, selected_terms, obo_graph, desc_1500)
    val_plm_fusion = propagate_predictions(val_plm_fusion_sum, selected_terms, obo_graph, desc_1500)
    assert count_true_path_violations(oof_plm_fusion, selected_terms, obo_graph, anc_1500) == 0
    assert count_true_path_violations(val_plm_fusion, selected_terms, obo_graph, anc_1500) == 0
    np.save(out_models / "oof_prob_plm_fusion.npy", oof_plm_fusion.astype(np.float32))
    np.save(out_models / "val_prob_plm_fusion.npy", val_plm_fusion.astype(np.float32))
    timings["plm_multimodal_fusion"] = round(time.perf_counter() - t0, 2)
    r_pfus = _eval_summary_row("PLM MultiModal Fusion (5-Fold)", "5-Fold OOF", Y_train_cafa, oof_plm_fusion, selected_terms, term_to_aspect, ia_map, device)
    print(
        f"PLMMultiModalFusionNet finished in {timings['plm_multimodal_fusion']:.2f}s | "
        f"OOF IA-Fmax={r_pfus['MEAN_IA_Fmax']:.6f} (P={r_pfus['P_IA']:.4f}, C={r_pfus['C_IA']:.4f}, F={r_pfus['F_IA']:.4f})"
    )

    # Free raw PLM streams before heavy ensemble sweeps
    del norm_tr_streams, norm_va_streams, plm_streams
    gc.collect()

    # ------------------------------------------------------------------
    # 6. Full Plug-and-Play Ensembling (Strictly Fitted on 5-Fold OOF)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[6/7] Fitting PLM-only & Full (DIAMOND + ResMLP + PLM) ensembles strictly on 5-fold OOF...")

    plm_only_preds: Dict[str, Dict[str, np.ndarray]] = {
        "plm_mlp": {"oof": oof_plm_mlp, "val": val_plm_mlp},
        "plm_fusion": {"oof": oof_plm_fusion, "val": val_plm_fusion},
        "plm_dagmlp": {"oof": oof_plm_dag, "val": val_plm_dag},
        "plm_knn": {"oof": oof_plm_knn, "val": val_plm_knn},
    }
    plm_only_ens = PerAspectWeightedEnsemble(space="linear", apply_dag_prop=True, device=device)
    plm_only_ens.fit(plm_only_preds, Y_train_cafa, selected_terms, term_to_aspect, ia_map, obo_graph)
    oof_ens_plm_only = plm_only_ens.predict(plm_only_preds, split="oof")
    val_ens_plm_only = plm_only_ens.predict(plm_only_preds, split="val")
    plm_only_nested = _nested_static_meta_cv_check(
        plm_only_preds, Y_train_cafa, fold_arr, selected_terms, term_to_aspect, ia_map, obo_graph, "linear", device
    )
    print(
        f"  PLM-Only Ensemble (linear) -> OOF IA-Fmax={plm_only_ens.get_config_summary()['oof_ia_fmax_mean']:.6f} "
        f"| Nested Meta-CV={plm_only_nested:.6f}"
    )

    full_model_preds: Dict[str, Dict[str, np.ndarray]] = {
        "diamond_tuned": {"oof": oof_dia_tuned, "val": val_dia_tuned},
        "resmlp_seq": {"oof": oof_resmlp_seq, "val": val_resmlp_seq},
        "tax_prior": {"oof": oof_taxprior, "val": val_taxprior},
        "plm_mlp": {"oof": oof_plm_mlp, "val": val_plm_mlp},
        "plm_fusion": {"oof": oof_plm_fusion, "val": val_plm_fusion},
        "plm_dagmlp": {"oof": oof_plm_dag, "val": val_plm_dag},
        "plm_knn": {"oof": oof_plm_knn, "val": val_plm_knn},
    }

    # 6A. Static Per-Aspect Ensembles (linear / power / logit)
    static_models: Dict[str, PerAspectWeightedEnsemble] = {}
    static_records: List[Dict[str, Any]] = []
    for sp in ("linear", "power", "logit"):
        ens_s = PerAspectWeightedEnsemble(space=sp, apply_dag_prop=True, device=device)
        ens_s.fit(full_model_preds, Y_train_cafa, selected_terms, term_to_aspect, ia_map, obo_graph)
        nested_s = _nested_static_meta_cv_check(
            full_model_preds, Y_train_cafa, fold_arr, selected_terms, term_to_aspect, ia_map, obo_graph, sp, device
        )
        cfg_s = ens_s.get_config_summary()
        static_models[sp] = ens_s
        static_records.append(
            {
                "space": sp,
                "oof_ia_fmax_mean": cfg_s["oof_ia_fmax_mean"],
                "nested_meta_cv_ia_fmax": round(nested_s, 6),
                "oof_ia_fmax_by_aspect": cfg_s["oof_ia_fmax_by_aspect"],
                "weights_by_aspect": cfg_s["weights_by_aspect"],
                "power_by_aspect": cfg_s["power_by_aspect"],
                "calibrated_thresholds": cfg_s["calibrated_thresholds"],
            }
        )
        print(
            f"  Full Static ({sp:6s}) -> OOF IA-Fmax={cfg_s['oof_ia_fmax_mean']:.6f} "
            f"| Nested Meta-CV={nested_s:.6f}"
        )

    best_static_rec = max(static_records, key=lambda x: x["nested_meta_cv_ia_fmax"])
    best_static_space = str(best_static_rec["space"])
    best_static_ens = static_models[best_static_space]
    oof_ens_static = best_static_ens.predict(full_model_preds, split="oof")
    val_ens_static = best_static_ens.predict(full_model_preds, split="val")

    # 6B. Similarity-Gated Adaptive Ensembles (selected strictly via 5-fold Nested Meta-CV!)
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
            model_preds=full_model_preds,
            oof_homology_features=oof_hom_df,
            Y_oof=Y_train_cafa,
            selected_terms=selected_terms,
            term_to_aspect=term_to_aspect,
            ia_map=ia_map,
            obo_graph=obo_graph,
        )
        nested_ia = _nested_meta_cv_check(
            model_preds=full_model_preds,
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
            f"  Full Adaptive ({vname:20s}) -> OOF IA-Fmax={cfg_a['oof_ia_fmax_mean']:.6f} "
            f"| 5-fold Nested Meta-CV={nested_ia:.6f}"
        )

    best_adapt_rec = max(adaptive_records, key=lambda x: x["nested_meta_cv_ia_fmax"])
    best_adapt_name = str(best_adapt_rec["variant"])
    best_adapt_ens = adaptive_models[best_adapt_name]

    oof_ens_adapt = best_adapt_ens.predict(full_model_preds, oof_hom_df, split="oof")
    val_ens_adapt = best_adapt_ens.predict(full_model_preds, val_hom_df, split="val")

    for name_chk, arr_chk in [
        ("plm_only_oof", oof_ens_plm_only),
        ("plm_only_val", val_ens_plm_only),
        ("static_oof", oof_ens_static),
        ("static_val", val_ens_static),
        ("adapt_oof", oof_ens_adapt),
        ("adapt_val", val_ens_adapt),
    ]:
        v = count_true_path_violations(arr_chk, selected_terms, obo_graph, anc_1500)
        assert v == 0, f"True-Path violation in {name_chk}: {v}"

    np.save(out_ensemble / "oof_prob_ensemble_plm_top1500.npy", oof_ens_adapt.astype(np.float32))
    np.save(out_ensemble / "val_prob_ensemble_plm_top1500.npy", val_ens_adapt.astype(np.float32))
    timings["ensembling_and_meta_cv"] = round(time.perf_counter() - t0, 2)

    # ------------------------------------------------------------------
    # 7. Final Evaluation Tables, Fixed OOF t* Check & Homology Buckets
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[7/7] Computing final Phase-4 evaluation tables & 5-bucket homology breakdown...")

    eval_models = [
        ("Residual MLP (Phase-3, No PLM)", oof_resmlp_seq, val_resmlp_seq),
        ("DIAMOND (Aspect-Tuned + TaxPrior)", oof_dia_tuned, val_dia_tuned),
        ("Phase-3 Adaptive Ensemble (Baseline)", oof_ens_p3, val_ens_p3),
        ("PLM Ridge (5-Fold)", oof_plm_ridge, val_plm_ridge),
        ("PLM Cosine k-NN (Aspect-Tuned)", oof_plm_knn, val_plm_knn),
        ("PLM Residual MLP (5-Fold)", oof_plm_mlp, val_plm_mlp),
        ("PLM Label-Graph MLP (5-Fold, IA-BCE)", oof_plm_dag, val_plm_dag),
        ("PLM MultiModal FusionNet (5-Fold)", oof_plm_fusion, val_plm_fusion),
        ("PLM-Only Ensemble (4 PLM Models)", oof_ens_plm_only, val_ens_plm_only),
        (f"Full Static Ensemble ({best_static_space})", oof_ens_static, val_ens_static),
        (f"Full Adaptive Ensemble ({best_adapt_name})", oof_ens_adapt, val_ens_adapt),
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

    # Fixed OOF-calibrated threshold check on held-out val (zero threshold tuning on val)
    fixed_thr_all = evaluate_at_fixed_thresholds(
        Y_val_cafa, val_ens_adapt, selected_terms, term_to_aspect,
        best_adapt_ens.calibrated_thresholds_, ia_map
    )
    fixed_thr_clean = evaluate_at_fixed_thresholds(
        Y_val_cafa[val_clean_mask], val_ens_adapt[val_clean_mask], selected_terms, term_to_aspect,
        best_adapt_ens.calibrated_thresholds_, ia_map
    )
    fixed_thr_static_all = evaluate_at_fixed_thresholds(
        Y_val_cafa, val_ens_static, selected_terms, term_to_aspect,
        best_static_ens.calibrated_thresholds_, ia_map
    )
    fixed_thr_static_clean = evaluate_at_fixed_thresholds(
        Y_val_cafa[val_clean_mask], val_ens_static[val_clean_mask], selected_terms, term_to_aspect,
        best_static_ens.calibrated_thresholds_, ia_map
    )

    # 5-Homology-Bucket breakdown on All Val (16,481) and 5-Fold OOF (65,923)
    bucket_models_val = {
        "DIAMOND (Aspect-Tuned)": val_dia_tuned,
        "Phase-3 Adaptive Ensemble": val_ens_p3,
        "PLM Cosine k-NN": val_plm_knn,
        "PLM Residual MLP": val_plm_mlp,
        "PLM MultiModal Fusion": val_plm_fusion,
        "PLM-Only Ensemble": val_ens_plm_only,
        "Full Static Ensemble": val_ens_static,
        "Full Adaptive Ensemble": val_ens_adapt,
    }
    bucket_models_oof = {
        "DIAMOND (Aspect-Tuned)": oof_dia_tuned,
        "Phase-3 Adaptive Ensemble": oof_ens_p3,
        "PLM Cosine k-NN": oof_plm_knn,
        "PLM Residual MLP": oof_plm_mlp,
        "PLM MultiModal Fusion": oof_plm_fusion,
        "PLM-Only Ensemble": oof_ens_plm_only,
        "Full Static Ensemble": oof_ens_static,
        "Full Adaptive Ensemble": oof_ens_adapt,
    }
    bucket_df_val = evaluate_by_homology_buckets(
        Y_val_cafa, bucket_models_val, val_hom_df, selected_terms, term_to_aspect, ia_map, device
    )
    bucket_df_oof = evaluate_by_homology_buckets(
        Y_train_cafa, bucket_models_oof, oof_hom_df, selected_terms, term_to_aspect, ia_map, device
    )

    # Cross-check final Adaptive Ensemble with CPU reference compute_ontology_fmax
    ref_val_df = compute_ontology_fmax(Y_val_cafa, val_ens_adapt, selected_terms, term_to_aspect, ia_map)
    ref_val_ia = float(ref_val_df[ref_val_df["Aspect"].str.startswith("MEAN")]["Fmax_IA_Weighted"].iloc[0])
    gpu_val_ia = float(df_val_all.iloc[-1]["MEAN_IA_Fmax"])
    assert abs(ref_val_ia - gpu_val_ia) < 1e-5, f"CPU vs GPU mismatch: {ref_val_ia} vs {gpu_val_ia}"

    timings["final_evaluation"] = round(time.perf_counter() - t0, 2)
    timings["total_runtime_seconds"] = round(time.perf_counter() - t_total_start, 2)

    print("\n" + "=" * 88)
    print("RESULTS — 5-FOLD OOF (65,923 proteins | Top-1500 CAFA True-Path)")
    print("=" * 88)
    print(df_oof[["Model", "P_IA", "C_IA", "F_IA", "MEAN_IA_Fmax", "MEAN_Unw_Fmax"]].to_string(index=False))

    print("\n" + "=" * 88)
    print("RESULTS — ALL VAL (16,481 proteins | Top-1500 CAFA True-Path)")
    print("=" * 88)
    print(df_val_all[["Model", "P_IA", "C_IA", "F_IA", "MEAN_IA_Fmax", "MEAN_Unw_Fmax"]].to_string(index=False))

    print("\n" + "=" * 88)
    print("RESULTS — CLEAN VAL (16,115 proteins, excl. exact-seq | Top-1500 CAFA True-Path)")
    print("=" * 88)
    print(df_val_clean[["Model", "P_IA", "C_IA", "F_IA", "MEAN_IA_Fmax", "MEAN_Unw_Fmax"]].to_string(index=False))

    print("\n" + "=" * 88)
    print("FIXED OOF-CALIBRATED THRESHOLD EVALUATION ON ALL VAL (FULL ADAPTIVE ENSEMBLE)")
    print("=" * 88)
    print(fixed_thr_all.to_string(index=False))

    print("\n" + "=" * 88)
    print("HOMOLOGY BUCKET BREAKDOWN — ALL VAL (16,481 proteins)")
    print("=" * 88)
    print(bucket_df_val.to_string(index=False))

    print(f"\nTotal Phase-4 runtime: {timings['total_runtime_seconds']:.2f}s (0 True-Path violations verified).")

    summary: Dict[str, Any] = {
        "device": device,
        "gpu_name": gpu_name,
        "timings_seconds": timings,
        "plm_embeddings": plm_metas,
        "plm_models": {
            "chosen_neural_stream_combo": best_combo_name,
            "chosen_neural_streams": chosen_mlp_streams,
            "stream_ablation_fold0": stream_ablation_records,
            "plm_knn_stream_weights": best_knn_w,
            "plm_knn_stream_ablation": knn_stream_ablation,
            "plm_knn_best_configs_by_aspect": knn_best_cfgs,
            "plm_ridge_alpha": best_plm_ridge_alpha,
            "plm_mlp_n_seeds": n_seeds_mlp,
            "plm_mlp_5fold_logs": mlp_fold_logs,
            "plm_dagmlp_5fold_logs": dag_fold_logs,
            "plm_fusion_5fold_logs": fusion_fold_logs,
        },
        "ensemble": {
            "plm_only_config": plm_only_ens.get_config_summary(),
            "plm_only_nested_meta_cv": round(plm_only_nested, 6),
            "full_model_names": list(full_model_preds.keys()),
            "static_space_comparison_oof": static_records,
            "best_static_config": best_static_ens.get_config_summary(),
            "adaptive_variants_comparison_oof": adaptive_records,
            "best_adaptive_variant": best_adapt_name,
            "best_adaptive_config": best_adapt_ens.get_config_summary(),
            "fixed_oof_threshold_adaptive_all_val": fixed_thr_all.to_dict(orient="records"),
            "fixed_oof_threshold_adaptive_clean_val": fixed_thr_clean.to_dict(orient="records"),
            "fixed_oof_threshold_static_all_val": fixed_thr_static_all.to_dict(orient="records"),
            "fixed_oof_threshold_static_clean_val": fixed_thr_static_clean.to_dict(orient="records"),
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
            "outputs/models/oof_prob_plm_knn.npy",
            "outputs/models/val_prob_plm_knn.npy",
            "outputs/models/oof_prob_plm_ridge.npy",
            "outputs/models/val_prob_plm_ridge.npy",
            "outputs/models/oof_prob_plm_mlp.npy",
            "outputs/models/val_prob_plm_mlp.npy",
            "outputs/models/oof_prob_plm_dagmlp.npy",
            "outputs/models/val_prob_plm_dagmlp.npy",
            "outputs/models/oof_prob_plm_fusion.npy",
            "outputs/models/val_prob_plm_fusion.npy",
            "outputs/ensemble/oof_prob_ensemble_plm_top1500.npy",
            "outputs/ensemble/val_prob_ensemble_plm_top1500.npy",
            "outputs/ensemble/plm_phase4_summary.json",
        ],
    }

    summary_path = out_ensemble / "plm_phase4_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Phase-4 PLM summary report to: {summary_path}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CAFA 6 Phase-4 PLM modeling & ensemble evaluation.")
    parser.add_argument("--seeds-mlp", type=int, default=2)
    parser.add_argument("--epochs-mlp", type=int, default=26)
    parser.add_argument("--epochs-fusion", type=int, default=26)
    parser.add_argument("--epochs-dagmlp", type=int, default=26)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_plm_phase4(
        n_seeds_mlp=args.seeds_mlp,
        epochs_mlp=args.epochs_mlp,
        epochs_fusion=args.epochs_fusion,
        epochs_dagmlp=args.epochs_dagmlp,
    )
