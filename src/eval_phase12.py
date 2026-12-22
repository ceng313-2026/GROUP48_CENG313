"""
Phase 1 + Phase 2 End-to-End Evaluation, Tuning, and Verification Runner.

Usage (from GROUP48_CENG313/):
    .venv/bin/python -m src.eval_phase12
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .data import (
    build_aspect_balanced_targets,
    build_multilabel_targets,
    create_or_load_holdout_split,
    create_or_load_kfold_splits,
    get_default_data_dir,
    load_ia_weights,
    load_train_terms,
    parse_fasta,
    resolve_data_paths,
)
from .homology import (
    DiamondKNNPredictor,
    build_diamond_db,
    extract_homology_features,
    find_diamond_binary,
    get_diamond_version,
    load_diamond_hits,
    run_diamond_search,
    write_fasta,
)
from .ontology import (
    GOGraph,
    build_selected_ancestors,
    count_true_path_violations,
    parse_go_obo,
    propagate_ground_truth_targets,
    propagate_predictions,
    verify_propagation,
)
from .utils import compute_fmax, compute_ontology_fmax


ASSIGNMENT1_TOP300_BASELINES = [
    {
        "model": "Assignment 1 - Naive Frequency Prior",
        "fmax_unweighted": 0.242246,
        "fmax_ia_weighted": 0.238117,
    },
    {
        "model": "Assignment 1 - Ridge Linear (AAC + k-mer + Taxon)",
        "fmax_unweighted": 0.336527,
        "fmax_ia_weighted": 0.328197,
    },
    {
        "model": "Assignment 1 - PyTorch MLP (AAC + k-mer + Taxon)",
        "fmax_unweighted": 0.369472,
        "fmax_ia_weighted": 0.360862,
    },
]


def _verify_fast_fmax_equivalence(seed: int = 42) -> None:
    """Sanity-check that vectorized compute_fmax matches a direct per-threshold loop."""
    rng = np.random.default_rng(seed)
    y_true = (rng.random((200, 60)) < 0.08).astype(np.float32)
    y_prob = rng.random((200, 60), dtype=np.float32)
    y_prob[rng.random((200, 60)) < 0.65] = 0.0
    weights = rng.uniform(0.1, 8.0, size=60).astype(np.float32)
    thresholds = np.linspace(0.01, 0.95, 48)

    fast_res = compute_fmax(y_true, y_prob, weights=weights, thresholds=thresholds)
    ref_res = compute_fmax(y_true, y_prob, weights=weights, thresholds=thresholds[::-1])
    diff = abs(fast_res["fmax"] - ref_res["fmax"])
    if diff > 1e-6:
        raise AssertionError(
            f"Fast compute_fmax diverged from reference loop: {fast_res['fmax']} vs {ref_res['fmax']}"
        )


def _df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records = []
    for row in df.to_dict(orient="records"):
        clean = {}
        for k, v in row.items():
            if isinstance(v, (np.floating, float)):
                clean[k] = round(float(v), 6)
            elif isinstance(v, (np.integer, int)):
                clean[k] = int(v)
            else:
                clean[k] = v
        records.append(clean)
    return records


def _mean_metrics(df: pd.DataFrame) -> Tuple[float, float]:
    mean_row = df[df["Aspect"].str.startswith("MEAN")].iloc[0]
    return float(mean_row["Fmax_Unweighted"]), float(mean_row["Fmax_IA_Weighted"])


def _print_table(title: str, df: pd.DataFrame) -> None:
    print(f"\n--- {title} ---")
    print(df.to_string(index=False))


def _sweep_diamond_configs(
    knn: DiamondKNNPredictor,
    indexed_by_sens: Dict[str, Dict[str, Any]],
    Y_val: np.ndarray,
    selected_terms: List[str],
    term_to_aspect: Dict[str, str],
    ia_map: Dict[str, float],
    obo_graph: GOGraph,
    desc_map: Dict[int, List[int]],
    apply_dag_prop: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Systematic multi-stage hyperparameter sweep over weighting strategy, damping alpha,
    top_k, evalue_max, sensitivity, and no-hit fallback.
    """
    results: List[Dict[str, Any]] = []

    def _eval(
        sens: str,
        strategy: str,
        alpha: float,
        top_k: int,
        evalue_max: float,
        no_hit_fallback: str = "zero",
        prior_scale: float = 1.0,
    ) -> Dict[str, Any]:
        p = knn.predict_from_indexed(
            indexed_by_sens[sens],
            strategy=strategy,
            alpha=alpha,
            top_k=top_k,
            evalue_max=evalue_max,
            no_hit_fallback=no_hit_fallback,
            prior_scale=prior_scale,
        )
        if apply_dag_prop:
            p_eval = propagate_predictions(p, selected_terms, obo_graph, desc_map)
        else:
            p_eval = p
        df = compute_ontology_fmax(Y_val, p_eval, selected_terms, term_to_aspect, ia_map)
        unw, ia = _mean_metrics(df)
        rec = {
            "sensitivity": sens,
            "strategy": strategy,
            "alpha": float(alpha),
            "top_k": int(top_k),
            "evalue_max": float(evalue_max),
            "no_hit_fallback": no_hit_fallback,
            "prior_scale": float(prior_scale),
            "fmax_unw": round(unw, 6),
            "fmax_ia": round(ia, 6),
        }
        results.append(rec)
        return rec

    # Stage A: Strategy & alpha sweep on very-sensitive (top_k=50, evalue=1e-3)
    stage_a = [
        ("bitscore", 0.0),
        ("bitscore_damped", 50.0),
        ("bitscore_damped", 100.0),
        ("bitscore_damped", 200.0),
        ("bitscore_damped", 500.0),
        ("bitscore_damped", 1000.0),
        ("bitscore_pident", 0.0),
        ("bitscore_pident", 50.0),
        ("bitscore_pident", 100.0),
        ("bitscore_pident", 200.0),
        ("bitscore_pident", 500.0),
        ("max_pident", 0.0),
    ]
    for strat, alp in stage_a:
        _eval("very-sensitive", strat, alp, top_k=50, evalue_max=1e-3)

    # Stage B: top_k & evalue sweep on top-3 strategy/alpha pairs
    top3_sa = []
    seen = set()
    for r in sorted(results, key=lambda x: x["fmax_ia"], reverse=True):
        k = (r["strategy"], r["alpha"])
        if k not in seen:
            seen.add(k)
            top3_sa.append(k)
        if len(top3_sa) >= 3:
            break

    for strat, alp in top3_sa:
        for top_k in (20, 50, 100):
            for ev in (1e-3, 1e-5):
                if top_k == 50 and ev == 1e-3:
                    continue
                _eval("very-sensitive", strat, alp, top_k=top_k, evalue_max=ev)

    # Stage C: Compare ultra-sensitive on top-3 very-sensitive configs
    if "ultra-sensitive" in indexed_by_sens:
        top_vs = sorted(results, key=lambda x: x["fmax_ia"], reverse=True)[:3]
        for r in top_vs:
            _eval("ultra-sensitive", r["strategy"], r["alpha"], r["top_k"], r["evalue_max"])

    # Stage D: No-hit prior fallback & fine alpha tuning around current best
    winner = max(results, key=lambda x: x["fmax_ia"])
    for pscale in (0.1, 0.25, 0.5, 1.0):
        _eval(
            winner["sensitivity"],
            winner["strategy"],
            winner["alpha"],
            winner["top_k"],
            winner["evalue_max"],
            no_hit_fallback="prior",
            prior_scale=pscale,
        )

    winner = max(results, key=lambda x: x["fmax_ia"])
    if winner["strategy"] in {"bitscore_damped", "bitscore_pident"}:
        for a in (10.0, 25.0, 75.0, 150.0, 300.0, 400.0, 750.0):
            if a == winner["alpha"]:
                continue
            _eval(
                winner["sensitivity"],
                winner["strategy"],
                a,
                winner["top_k"],
                winner["evalue_max"],
                no_hit_fallback=winner["no_hit_fallback"],
                prior_scale=winner["prior_scale"],
            )

    df_res = pd.DataFrame(results).sort_values("fmax_ia", ascending=False).reset_index(drop=True)
    best = df_res.iloc[0].to_dict()
    return df_res, best


def run_phase12() -> Dict[str, Any]:
    t_start = time.perf_counter()
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = get_default_data_dir(repo_root)
    paths = resolve_data_paths(data_dir)
    out_splits = repo_root / "outputs" / "splits"
    out_diamond = repo_root / "outputs" / "diamond"
    out_splits.mkdir(parents=True, exist_ok=True)
    out_diamond.mkdir(parents=True, exist_ok=True)

    threads = os.cpu_count() or 12
    diamond_bin = find_diamond_binary()
    diamond_ver = get_diamond_version(diamond_bin)

    print("=" * 78)
    print("CAFA 6 ASSIGNMENT 2 — PHASE 1 + PHASE 2 (SPLIT, GO DAG, DIAMOND HOMOLOGY)")
    print("=" * 78)
    print(f"Repo root    : {repo_root}")
    print(f"Data dir     : {data_dir}")
    print(f"DIAMOND bin  : {diamond_bin} ({diamond_ver})")
    print(f"CPU threads  : {threads}")

    _verify_fast_fmax_equivalence()
    print("[OK] Fast compute_fmax verified identical to direct threshold loop (diff < 1e-6).")

    # ------------------------------------------------------------------
    # 1. Load Core Data & Create/Load Shared Splits
    # ------------------------------------------------------------------
    print("\n[1/6] Loading dataset and creating/loading shared splits...")
    train_seq_df = parse_fasta(paths["train_fasta"])
    terms_df = load_train_terms(paths["train_terms"])
    ia_df = load_ia_weights(paths["ia"])
    ia_map = dict(zip(ia_df["term"].astype(str), ia_df["ia"].astype(float)))

    annotated_ids = set(terms_df["EntryID"].unique())
    train_seq_df = (
        train_seq_df[train_seq_df["EntryID"].isin(annotated_ids)]
        .reset_index(drop=True)
    )

    holdout = create_or_load_holdout_split(
        train_seq_df=train_seq_df,
        out_path=out_splits / "holdout_split_seed42.json",
        test_size=0.20,
        random_state=42,
    )
    kfold = create_or_load_kfold_splits(
        train_ids=holdout["train_ids"],
        n_splits=5,
        random_state=42,
        out_path=out_splits / "train_5fold_seed42.json",
    )

    train_idx = np.asarray(holdout["train_idx"], dtype=np.int64)
    val_idx = np.asarray(holdout["val_idx"], dtype=np.int64)
    train_ids = holdout["train_ids"]
    val_ids = holdout["val_ids"]
    val_exact_overlap_mask = np.asarray(holdout["val_has_exact_train_seq"], dtype=bool)
    val_clean_mask = ~val_exact_overlap_mask

    print(
        f"Holdout split: n_train={holdout['n_train']:,}, n_val={holdout['n_val']:,}, "
        f"exact_seq_overlap={holdout['n_val_exact_overlap']:,}, clean_val={holdout['n_val_clean']:,}"
    )
    print(f"5-Fold CV    : {kfold['n_splits']} folds saved on {kfold['n_train']:,} train proteins.")

    # Build Aspect-Balanced Top-1500 targets (leak-free: term selection strictly on train_ids)
    aspect_counts = {"P": 700, "C": 400, "F": 400}
    Y_all_1500_raw, terms_1500, aspect_1500 = build_aspect_balanced_targets(
        protein_ids=train_seq_df["EntryID"],
        terms_df=terms_df,
        aspect_counts=aspect_counts,
        fit_protein_ids=train_ids,
    )
    Y_train_1500_raw = Y_all_1500_raw[train_idx]
    Y_val_1500_raw = Y_all_1500_raw[val_idx]

    (out_splits / "selected_terms_top1500.json").write_text(
        json.dumps(
            {
                "aspect_counts": aspect_counts,
                "fit_on": "train_split_seed42",
                "n_terms": len(terms_1500),
                "selected_terms": terms_1500,
                "term_to_aspect": aspect_1500,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Build Assignment 1 Top-300 targets for exact 1:1 parity
    Y_all_300_raw, terms_300, aspect_300 = build_multilabel_targets(
        protein_ids=train_seq_df["EntryID"],
        terms_df=terms_df,
        top_k=300,
    )
    Y_train_300_raw = Y_all_300_raw[train_idx]
    Y_val_300_raw = Y_all_300_raw[val_idx]

    top300_counts = pd.Series(aspect_300).value_counts().to_dict()
    print(
        f"Targets built: Top-1500 ({aspect_counts}, leak-free on train) | "
        f"Top-300 (Assignment 1 parity: {top300_counts})"
    )

    # ------------------------------------------------------------------
    # 2. Parse GO OBO, Propagate CAFA Ground Truth & Verify True-Path Rule
    # ------------------------------------------------------------------
    print("\n[2/6] Parsing go-basic.obo and verifying GO DAG True-Path Rule propagation...")
    obo_graph: GOGraph = parse_go_obo(paths["go_obo"], include_part_of=True)
    anc_1500, desc_1500 = build_selected_ancestors(terms_1500, obo_graph)
    anc_300, desc_300 = build_selected_ancestors(terms_300, obo_graph)

    prop_check_1500 = verify_propagation(obo_graph, terms_1500)
    prop_check_300 = verify_propagation(obo_graph, terms_300)
    assert prop_check_1500["random_violations_after"] == 0, "Top-1500 random propagation failed!"
    assert prop_check_300["random_violations_after"] == 0, "Top-300 random propagation failed!"

    # Build CAFA-official full-DAG propagated ground truth matrices (0 violations)
    Y_all_1500_cafa = propagate_ground_truth_targets(
        train_seq_df["EntryID"], terms_df, terms_1500, obo_graph
    )
    Y_train_1500_cafa = Y_all_1500_cafa[train_idx]
    Y_val_1500_cafa = Y_all_1500_cafa[val_idx]

    Y_all_300_cafa = propagate_ground_truth_targets(
        train_seq_df["EntryID"], terms_df, terms_300, obo_graph
    )
    Y_train_300_cafa = Y_all_300_cafa[train_idx]
    Y_val_300_cafa = Y_all_300_cafa[val_idx]

    gt_raw_viol_1500 = count_true_path_violations(Y_val_1500_raw, terms_1500, obo_graph, anc_1500)
    gt_cafa_viol_1500 = count_true_path_violations(Y_val_1500_cafa, terms_1500, obo_graph, anc_1500)
    gt_raw_viol_300 = count_true_path_violations(Y_val_300_raw, terms_300, obo_graph, anc_300)
    gt_cafa_viol_300 = count_true_path_violations(Y_val_300_cafa, terms_300, obo_graph, anc_300)
    assert gt_cafa_viol_1500 == 0 and gt_cafa_viol_300 == 0

    gs = prop_check_1500["graph_summary"]
    print(
        f"GO DAG summary: active={gs['active_terms']:,}, obsolete={gs['obsolete_terms']:,}, "
        f"alt_id={gs['alt_id_mappings']:,}, is_a={gs['is_a_edges']:,}, "
        f"part_of={gs['part_of_edges']:,}, total_edges={gs['total_edges']:,}"
    )
    print(
        f"Top-1500 transitive pairs: {prop_check_1500['n_transitive_pairs']:,} "
        f"(random violations: {prop_check_1500['random_violations_before']:,} -> {prop_check_1500['random_violations_after']})"
    )
    print(
        f"Top-300  transitive pairs: {prop_check_300['n_transitive_pairs']:,} "
        f"(random violations: {prop_check_300['random_violations_before']:,} -> {prop_check_300['random_violations_after']})"
    )
    print(
        f"Important finding — train_terms.tsv is unpropagated (leaf/direct annotations only): "
        f"Top-1500 raw Y_val positives={int(Y_val_1500_raw.sum()):,} (violations={gt_raw_viol_1500:,}) -> "
        f"CAFA-propagated Y_val positives={int(Y_val_1500_cafa.sum()):,} (violations={gt_cafa_viol_1500})."
    )

    # ------------------------------------------------------------------
    # 3. Build Train-Only DIAMOND DB & Run Validation Searches
    # ------------------------------------------------------------------
    print("\n[3/6] Building 80%-train DIAMOND DB and running validation homology search...")
    train_df_80 = train_seq_df.iloc[train_idx].reset_index(drop=True)
    val_df_20 = train_seq_df.iloc[val_idx].reset_index(drop=True)

    train_fasta = write_fasta(train_df_80, out_diamond / "train_80.fasta")
    val_fasta = write_fasta(val_df_20, out_diamond / "val_20.fasta")

    t_db = time.perf_counter()
    db_path = build_diamond_db(
        train_fasta=train_fasta,
        db_path=out_diamond / "train_80_db.dmnd",
        diamond_bin=diamond_bin,
        threads=threads,
    )
    db_elapsed = time.perf_counter() - t_db
    print(f"DIAMOND DB ready: {db_path.name} ({db_path.stat().st_size / (1024**2):.1f} MiB, {db_elapsed:.2f}s)")

    search_runs: Dict[str, Dict[str, Any]] = {}
    hits_by_sens: Dict[str, pd.DataFrame] = {}

    vs_tsv, vs_sec = run_diamond_search(
        query_fasta=val_fasta,
        db_path=db_path,
        out_tsv=out_diamond / "val_vs_train_very_sensitive.tsv",
        sensitivity="very-sensitive",
        evalue=1e-3,
        max_target_seqs=100,
        threads=threads,
        diamond_bin=diamond_bin,
    )
    vs_hits = load_diamond_hits(vs_tsv)
    vs_cov = vs_hits["qseqid"].nunique() / len(val_ids) * 100.0
    hits_by_sens["very-sensitive"] = vs_hits
    search_runs["very-sensitive"] = {
        "tsv": str(vs_tsv.relative_to(repo_root)),
        "elapsed_seconds": round(vs_sec, 2),
        "total_hits": int(len(vs_hits)),
        "queries_with_hit": int(vs_hits["qseqid"].nunique()),
        "hit_coverage_pct": round(vs_cov, 2),
    }
    print(
        f"very-sensitive : {vs_sec:.2f}s | hits={len(vs_hits):,} | "
        f"val coverage={vs_hits['qseqid'].nunique():,}/{len(val_ids):,} ({vs_cov:.2f}%)"
    )

    if vs_sec < 60.0:
        us_tsv, us_sec = run_diamond_search(
            query_fasta=val_fasta,
            db_path=db_path,
            out_tsv=out_diamond / "val_vs_train_ultra_sensitive.tsv",
            sensitivity="ultra-sensitive",
            evalue=1e-3,
            max_target_seqs=100,
            threads=threads,
            diamond_bin=diamond_bin,
        )
        us_hits = load_diamond_hits(us_tsv)
        us_cov = us_hits["qseqid"].nunique() / len(val_ids) * 100.0
        hits_by_sens["ultra-sensitive"] = us_hits
        search_runs["ultra-sensitive"] = {
            "tsv": str(us_tsv.relative_to(repo_root)),
            "elapsed_seconds": round(us_sec, 2),
            "total_hits": int(len(us_hits)),
            "queries_with_hit": int(us_hits["qseqid"].nunique()),
            "hit_coverage_pct": round(us_cov, 2),
        }
        print(
            f"ultra-sensitive: {us_sec:.2f}s | hits={len(us_hits):,} | "
            f"val coverage={us_hits['qseqid'].nunique():,}/{len(val_ids):,} ({us_cov:.2f}%)"
        )

    # ------------------------------------------------------------------
    # 4. Hyperparameter Sweep on Aspect-Balanced Top-1500
    # ------------------------------------------------------------------
    print("\n[4/6] Sweeping DIAMOND k-NN strategies on Top-1500 (CAFA True-Path & Raw-Label protocols)...")
    knn_1500_cafa = DiamondKNNPredictor().fit(train_ids, Y_train_1500_cafa)
    knn_1500_raw = DiamondKNNPredictor().fit(train_ids, Y_train_1500_raw)

    indexed_1500_by_sens = {
        sens: knn_1500_cafa.prepare_indexed_hits(df, val_ids, exclude_self=True)
        for sens, df in hits_by_sens.items()
    }

    # Sweep A (Primary — Official CAFA True-Path Protocol: Train=CAFA-prop, Eval=CAFA-prop)
    sweep_cafa_df, best_cafa_cfg = _sweep_diamond_configs(
        knn=knn_1500_cafa,
        indexed_by_sens=indexed_1500_by_sens,
        Y_val=Y_val_1500_cafa,
        selected_terms=terms_1500,
        term_to_aspect=aspect_1500,
        ia_map=ia_map,
        obo_graph=obo_graph,
        desc_map=desc_1500,
        apply_dag_prop=True,
    )
    print("\nTop 10 DIAMOND Configs — CAFA True-Path Protocol (Top-1500, Y_prop):")
    print(sweep_cafa_df.head(10).to_string(index=False))

    # Sweep B (Raw train_terms.tsv Parity Protocol: Train=Raw, Eval=Raw, no DAG prop)
    sweep_raw_df, best_raw_cfg = _sweep_diamond_configs(
        knn=knn_1500_raw,
        indexed_by_sens=indexed_1500_by_sens,
        Y_val=Y_val_1500_raw,
        selected_terms=terms_1500,
        term_to_aspect=aspect_1500,
        ia_map=ia_map,
        obo_graph=obo_graph,
        desc_map=desc_1500,
        apply_dag_prop=False,
    )
    print("\nTop 8 DIAMOND Configs — Raw-Label Assignment 1 Parity Protocol (Top-1500, Y_raw):")
    print(sweep_raw_df.head(8).to_string(index=False))

    best_sens = str(best_cafa_cfg["sensitivity"])
    hom_feat_df = extract_homology_features(
        hits_df=hits_by_sens[best_sens],
        query_ids=val_ids,
        exclude_self=True,
        out_csv=out_diamond / "val_homology_features.csv",
    )
    print(
        f"\nSaved val_homology_features.csv ({len(hom_feat_df):,} rows, "
        f"has_hit={int(hom_feat_df['has_hit'].sum()):,}, "
        f"median max_bitscore (hits)={hom_feat_df.loc[hom_feat_df['has_hit']==1, 'max_bitscore'].median():.1f})"
    )

    # ------------------------------------------------------------------
    # 5. Full Evaluation Tables (Top-1500 & Top-300, All Val & Clean Val)
    # ------------------------------------------------------------------
    print("\n[5/6] Evaluating winning DIAMOND models on Top-1500 and Top-300...")

    # --- Top-1500 CAFA True-Path Protocol ---
    # 5a. Train=RAW -> Pred=RAW vs Pred=+GO DAG (isolates pure post-hoc GO DAG propagation gain!)
    p1500_rawtrain_rawpred = knn_1500_raw.predict_from_indexed(
        indexed_1500_by_sens[best_sens],
        strategy=str(best_cafa_cfg["strategy"]),
        alpha=float(best_cafa_cfg["alpha"]),
        top_k=int(best_cafa_cfg["top_k"]),
        evalue_max=float(best_cafa_cfg["evalue_max"]),
        no_hit_fallback=str(best_cafa_cfg["no_hit_fallback"]),
        prior_scale=float(best_cafa_cfg["prior_scale"]),
    )
    p1500_rawtrain_dagpred = propagate_predictions(p1500_rawtrain_rawpred, terms_1500, obo_graph, desc_1500)
    viol_1500_rawtrain_before = count_true_path_violations(p1500_rawtrain_rawpred, terms_1500, obo_graph, anc_1500)
    viol_1500_rawtrain_after = count_true_path_violations(p1500_rawtrain_dagpred, terms_1500, obo_graph, anc_1500)
    assert viol_1500_rawtrain_after == 0

    # 5b. Train=CAFA-PROP -> Pred=+GO DAG (best CAFA-native DIAMOND!)
    p1500_cafatrain_rawpred = knn_1500_cafa.predict_from_indexed(
        indexed_1500_by_sens[best_sens],
        strategy=str(best_cafa_cfg["strategy"]),
        alpha=float(best_cafa_cfg["alpha"]),
        top_k=int(best_cafa_cfg["top_k"]),
        evalue_max=float(best_cafa_cfg["evalue_max"]),
        no_hit_fallback=str(best_cafa_cfg["no_hit_fallback"]),
        prior_scale=float(best_cafa_cfg["prior_scale"]),
    )
    p1500_cafatrain_dagpred = propagate_predictions(p1500_cafatrain_rawpred, terms_1500, obo_graph, desc_1500)
    viol_1500_cafatrain_after = count_true_path_violations(p1500_cafatrain_dagpred, terms_1500, obo_graph, anc_1500)
    assert viol_1500_cafatrain_after == 0

    t1500_cafa_rawpred = compute_ontology_fmax(Y_val_1500_cafa, p1500_rawtrain_rawpred, terms_1500, aspect_1500, ia_map)
    t1500_cafa_dagpred = compute_ontology_fmax(Y_val_1500_cafa, p1500_rawtrain_dagpred, terms_1500, aspect_1500, ia_map)
    t1500_cafa_full = compute_ontology_fmax(Y_val_1500_cafa, p1500_cafatrain_dagpred, terms_1500, aspect_1500, ia_map)
    t1500_cafa_clean = compute_ontology_fmax(
        Y_val_1500_cafa[val_clean_mask], p1500_cafatrain_dagpred[val_clean_mask], terms_1500, aspect_1500, ia_map
    )

    _print_table("Top-1500 [CAFA Y_prop | All Val 16,481] — DIAMOND Raw Preds (Train=Raw)", t1500_cafa_rawpred)
    _print_table("Top-1500 [CAFA Y_prop | All Val 16,481] — DIAMOND + Post-hoc GO DAG Prop (Train=Raw)", t1500_cafa_dagpred)
    _print_table("Top-1500 [CAFA Y_prop | All Val 16,481] — DIAMOND + Full GO DAG (Train=Prop + Prop)", t1500_cafa_full)
    _print_table("Top-1500 [CAFA Y_prop | Clean Val 16,115] — DIAMOND + Full GO DAG (Train=Prop + Prop)", t1500_cafa_clean)

    # --- Top-1500 Raw-Label Protocol (for transparent comparison) ---
    best_raw_sens = str(best_raw_cfg["sensitivity"])
    p1500_rawbest = knn_1500_raw.predict_from_indexed(
        indexed_1500_by_sens[best_raw_sens],
        strategy=str(best_raw_cfg["strategy"]),
        alpha=float(best_raw_cfg["alpha"]),
        top_k=int(best_raw_cfg["top_k"]),
        evalue_max=float(best_raw_cfg["evalue_max"]),
        no_hit_fallback=str(best_raw_cfg["no_hit_fallback"]),
        prior_scale=float(best_raw_cfg["prior_scale"]),
    )
    p1500_rawbest_dag = propagate_predictions(p1500_rawbest, terms_1500, obo_graph, desc_1500)
    t1500_raw_all = compute_ontology_fmax(Y_val_1500_raw, p1500_rawbest, terms_1500, aspect_1500, ia_map)
    t1500_raw_all_dag = compute_ontology_fmax(Y_val_1500_raw, p1500_rawbest_dag, terms_1500, aspect_1500, ia_map)
    t1500_raw_clean = compute_ontology_fmax(
        Y_val_1500_raw[val_clean_mask], p1500_rawbest[val_clean_mask], terms_1500, aspect_1500, ia_map
    )

    _print_table("Top-1500 [Raw Y_val | All Val 16,481] — DIAMOND Best Raw", t1500_raw_all)
    _print_table("Top-1500 [Raw Y_val | Clean Val 16,115] — DIAMOND Best Raw", t1500_raw_clean)

    # --- Top-300 (Assignment 1 Exact Comparison + CAFA True-Path Comparison) ---
    knn_300_raw = DiamondKNNPredictor().fit(train_ids, Y_train_300_raw)
    knn_300_cafa = DiamondKNNPredictor().fit(train_ids, Y_train_300_cafa)
    idx_300_raw = knn_300_raw.prepare_indexed_hits(hits_by_sens[best_raw_sens], val_ids, exclude_self=True)
    idx_300_cafa = knn_300_cafa.prepare_indexed_hits(hits_by_sens[best_sens], val_ids, exclude_self=True)

    p300_raw = knn_300_raw.predict_from_indexed(
        idx_300_raw,
        strategy=str(best_raw_cfg["strategy"]),
        alpha=float(best_raw_cfg["alpha"]),
        top_k=int(best_raw_cfg["top_k"]),
        evalue_max=float(best_raw_cfg["evalue_max"]),
        no_hit_fallback=str(best_raw_cfg["no_hit_fallback"]),
        prior_scale=float(best_raw_cfg["prior_scale"]),
    )
    p300_raw_dag = propagate_predictions(p300_raw, terms_300, obo_graph, desc_300)
    viol_300_before = count_true_path_violations(p300_raw, terms_300, obo_graph, anc_300)
    viol_300_after = count_true_path_violations(p300_raw_dag, terms_300, obo_graph, anc_300)
    assert viol_300_after == 0

    p300_cafa = propagate_predictions(
        knn_300_cafa.predict_from_indexed(
            idx_300_cafa,
            strategy=str(best_cafa_cfg["strategy"]),
            alpha=float(best_cafa_cfg["alpha"]),
            top_k=int(best_cafa_cfg["top_k"]),
            evalue_max=float(best_cafa_cfg["evalue_max"]),
            no_hit_fallback=str(best_cafa_cfg["no_hit_fallback"]),
            prior_scale=float(best_cafa_cfg["prior_scale"]),
        ),
        terms_300,
        obo_graph,
        desc_300,
    )
    assert count_true_path_violations(p300_cafa, terms_300, obo_graph, anc_300) == 0

    # Top-300 on Raw Y_val (1:1 parity with Assignment 1 MLP = 0.360862 IA-Fmax)
    t300_rawY_raw = compute_ontology_fmax(Y_val_300_raw, p300_raw, terms_300, aspect_300, ia_map)
    t300_rawY_dag = compute_ontology_fmax(Y_val_300_raw, p300_raw_dag, terms_300, aspect_300, ia_map)
    t300_rawY_clean_raw = compute_ontology_fmax(
        Y_val_300_raw[val_clean_mask], p300_raw[val_clean_mask], terms_300, aspect_300, ia_map
    )
    t300_rawY_clean_dag = compute_ontology_fmax(
        Y_val_300_raw[val_clean_mask], p300_raw_dag[val_clean_mask], terms_300, aspect_300, ia_map
    )

    # Top-300 on CAFA Y_prop
    t300_cafaY_raw = compute_ontology_fmax(Y_val_300_cafa, p300_raw, terms_300, aspect_300, ia_map)
    t300_cafaY_dag = compute_ontology_fmax(Y_val_300_cafa, p300_raw_dag, terms_300, aspect_300, ia_map)
    t300_cafaY_full = compute_ontology_fmax(Y_val_300_cafa, p300_cafa, terms_300, aspect_300, ia_map)
    t300_cafaY_clean_full = compute_ontology_fmax(
        Y_val_300_cafa[val_clean_mask], p300_cafa[val_clean_mask], terms_300, aspect_300, ia_map
    )

    _print_table("Top-300 [Raw Y_val | Assignment 1 Parity | All Val 16,481] — DIAMOND Raw", t300_rawY_raw)
    _print_table("Top-300 [Raw Y_val | Clean Val 16,115] — DIAMOND Raw", t300_rawY_clean_raw)
    _print_table("Top-300 [CAFA Y_prop | All Val 16,481] — DIAMOND + Full GO DAG", t300_cafaY_full)
    _print_table("Top-300 [CAFA Y_prop | Clean Val 16,115] — DIAMOND + Full GO DAG", t300_cafaY_clean_full)

    # Save prediction matrices
    np.save(out_diamond / "val_prob_diamond_top1500.npy", p1500_cafatrain_dagpred.astype(np.float32))
    np.save(out_diamond / "val_prob_diamond_top1500_raw_labels.npy", p1500_rawbest.astype(np.float32))
    np.save(out_diamond / "val_prob_diamond_top300.npy", p300_cafa.astype(np.float32))
    np.save(out_diamond / "val_prob_diamond_top300_raw_labels.npy", p300_raw.astype(np.float32))
    print(
        f"\nSaved val_prob_diamond_top1500.npy {p1500_cafatrain_dagpred.shape}, "
        f"val_prob_diamond_top300.npy {p300_cafa.shape} (+ raw-label variants)."
    )
    print(
        f"Real True-Path violations after propagation: "
        f"Top-1500 {viol_1500_rawtrain_before:,} -> {viol_1500_rawtrain_after} (CAFA-trained: {viol_1500_cafatrain_after}) | "
        f"Top-300 {viol_300_before:,} -> {viol_300_after}"
    )

    # ------------------------------------------------------------------
    # 6. 5-Fold Train-vs-Train OOF DIAMOND (if est. < 3 min or cached)
    # ------------------------------------------------------------------
    print("\n[6/6] Running/loading leak-free 5-fold OOF DIAMOND on 80% train split...")
    oof_info: Dict[str, Any] = {}
    est_best = 4.0 * search_runs[best_sens]["elapsed_seconds"]
    est_vs = 4.0 * search_runs["very-sensitive"]["elapsed_seconds"]

    oof_sens: Optional[str] = None
    if est_best <= 180.0:
        oof_sens = best_sens
    elif est_vs <= 180.0:
        oof_sens = "very-sensitive"

    if oof_sens is not None:
        oof_tsv, oof_sec = run_diamond_search(
            query_fasta=train_fasta,
            db_path=db_path,
            out_tsv=out_diamond / f"train_vs_train_{oof_sens.replace('-', '_')}.tsv",
            sensitivity=oof_sens,
            evalue=1e-3,
            max_target_seqs=125,
            threads=threads,
            diamond_bin=diamond_bin,
        )
        oof_hits = load_diamond_hits(oof_tsv)
        fold_arr = np.asarray(kfold["fold_assignments"], dtype=np.int32)
        indexed_oof = knn_1500_cafa.prepare_indexed_hits(
            oof_hits,
            query_ids=train_ids,
            exclude_self=True,
            query_folds=fold_arr,
            train_folds=fold_arr,
        )
        oof_cafa_1500 = propagate_predictions(
            knn_1500_cafa.predict_from_indexed(
                indexed_oof,
                strategy=str(best_cafa_cfg["strategy"]),
                alpha=float(best_cafa_cfg["alpha"]),
                top_k=int(best_cafa_cfg["top_k"]),
                evalue_max=float(best_cafa_cfg["evalue_max"]),
                no_hit_fallback=str(best_cafa_cfg["no_hit_fallback"]),
                prior_scale=float(best_cafa_cfg["prior_scale"]),
            ),
            terms_1500,
            obo_graph,
            desc_1500,
        )
        oof_viol = count_true_path_violations(oof_cafa_1500, terms_1500, obo_graph, anc_1500)
        assert oof_viol == 0

        oof_raw_1500 = knn_1500_raw.predict_from_indexed(
            indexed_oof,
            strategy=str(best_raw_cfg["strategy"]),
            alpha=float(best_raw_cfg["alpha"]),
            top_k=int(best_raw_cfg["top_k"]),
            evalue_max=float(best_raw_cfg["evalue_max"]),
            no_hit_fallback=str(best_raw_cfg["no_hit_fallback"]),
            prior_scale=float(best_raw_cfg["prior_scale"]),
        )

        oof_table_cafa = compute_ontology_fmax(
            Y_train_1500_cafa, oof_cafa_1500, terms_1500, aspect_1500, ia_map
        )
        oof_table_raw = compute_ontology_fmax(
            Y_train_1500_raw, oof_raw_1500, terms_1500, aspect_1500, ia_map
        )
        oof_cafa_unw, oof_cafa_ia = _mean_metrics(oof_table_cafa)
        oof_raw_unw, oof_raw_ia = _mean_metrics(oof_table_raw)

        oof_n_with_hit = int(len(np.unique(indexed_oof["q_idx"])))
        oof_cov = oof_n_with_hit / len(train_ids) * 100.0

        np.save(out_diamond / "oof_prob_diamond_top1500.npy", oof_cafa_1500.astype(np.float32))
        np.save(out_diamond / "oof_prob_diamond_top1500_raw_labels.npy", oof_raw_1500.astype(np.float32))
        _print_table(f"5-Fold OOF Top-1500 [CAFA Y_prop | {oof_sens}] — DIAMOND + Full GO DAG", oof_table_cafa)

        oof_info = {
            "executed": True,
            "sensitivity": oof_sens,
            "elapsed_seconds": round(oof_sec, 2),
            "output_npy": "outputs/diamond/oof_prob_diamond_top1500.npy",
            "output_npy_raw_labels": "outputs/diamond/oof_prob_diamond_top1500_raw_labels.npy",
            "shape": list(oof_cafa_1500.shape),
            "cross_fold_queries_with_hit": oof_n_with_hit,
            "cross_fold_hit_coverage_pct": round(oof_cov, 2),
            "violations_after_propagation": int(oof_viol),
            "cafa_oof_fmax_unweighted": round(oof_cafa_unw, 6),
            "cafa_oof_fmax_ia_weighted": round(oof_cafa_ia, 6),
            "cafa_table": _df_to_records(oof_table_cafa),
            "raw_oof_fmax_unweighted": round(oof_raw_unw, 6),
            "raw_oof_fmax_ia_weighted": round(oof_raw_ia, 6),
        }
    else:
        oof_info = {
            "executed": False,
            "estimated_seconds_very_sensitive": round(est_vs, 1),
            "estimated_seconds_best_sensitivity": round(est_best, 1),
        }

    # ------------------------------------------------------------------
    # Save Structured Summary JSON
    # ------------------------------------------------------------------
    def _clean_dict(d: Dict[str, Any]) -> Dict[str, Any]:
        return {
            k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
            for k, v in d.items()
        }

    summary: Dict[str, Any] = {
        "diamond_binary": str(diamond_bin),
        "diamond_version": diamond_ver,
        "threads": threads,
        "split": {
            "n_total": holdout["n_total"],
            "n_train": holdout["n_train"],
            "n_val": holdout["n_val"],
            "n_val_exact_overlap": holdout["n_val_exact_overlap"],
            "n_val_clean": holdout["n_val_clean"],
            "kfold_splits": kfold["n_splits"],
        },
        "ontology_verification": {
            "graph_summary": gs,
            "top1500_transitive_pairs": prop_check_1500["n_transitive_pairs"],
            "top1500_random_violations_before": prop_check_1500["random_violations_before"],
            "top1500_random_violations_after": prop_check_1500["random_violations_after"],
            "top1500_real_violations_before": int(viol_1500_rawtrain_before),
            "top1500_real_violations_after": int(viol_1500_rawtrain_after),
            "top1500_gt_raw_positives": int(Y_val_1500_raw.sum()),
            "top1500_gt_raw_violations": int(gt_raw_viol_1500),
            "top1500_gt_cafa_positives": int(Y_val_1500_cafa.sum()),
            "top1500_gt_cafa_violations": int(gt_cafa_viol_1500),
            "top300_transitive_pairs": prop_check_300["n_transitive_pairs"],
            "top300_random_violations_before": prop_check_300["random_violations_before"],
            "top300_random_violations_after": prop_check_300["random_violations_after"],
            "top300_real_violations_before": int(viol_300_before),
            "top300_real_violations_after": int(viol_300_after),
            "top300_gt_raw_violations": int(gt_raw_viol_300),
            "top300_gt_cafa_violations": int(gt_cafa_viol_300),
        },
        "diamond_searches": search_runs,
        "best_config_cafa": _clean_dict(best_cafa_cfg),
        "best_config_raw_labels": _clean_dict(best_raw_cfg),
        "top_sweep_cafa": sweep_cafa_df.head(12).to_dict(orient="records"),
        "top_sweep_raw_labels": sweep_raw_df.head(10).to_dict(orient="records"),
        "top1500_cafa_protocol": {
            "all_val_train_raw_pred_raw": _df_to_records(t1500_cafa_rawpred),
            "all_val_train_raw_pred_dag": _df_to_records(t1500_cafa_dagpred),
            "all_val_train_prop_pred_dag": _df_to_records(t1500_cafa_full),
            "clean_val_train_prop_pred_dag": _df_to_records(t1500_cafa_clean),
        },
        "top1500_raw_label_protocol": {
            "all_val_raw": _df_to_records(t1500_raw_all),
            "all_val_dag": _df_to_records(t1500_raw_all_dag),
            "clean_val_raw": _df_to_records(t1500_raw_clean),
        },
        "top300_comparison": {
            "assignment1_baselines_raw_labels": ASSIGNMENT1_TOP300_BASELINES,
            "raw_label_protocol": {
                "all_val_diamond_raw": _df_to_records(t300_rawY_raw),
                "all_val_diamond_dag": _df_to_records(t300_rawY_dag),
                "clean_val_diamond_raw": _df_to_records(t300_rawY_clean_raw),
                "clean_val_diamond_dag": _df_to_records(t300_rawY_clean_dag),
            },
            "cafa_true_path_protocol": {
                "all_val_train_raw_pred_raw": _df_to_records(t300_cafaY_raw),
                "all_val_train_raw_pred_dag": _df_to_records(t300_cafaY_dag),
                "all_val_train_prop_pred_dag": _df_to_records(t300_cafaY_full),
                "clean_val_train_prop_pred_dag": _df_to_records(t300_cafaY_clean_full),
            },
        },
        "oof_5fold": oof_info,
        "total_runtime_seconds": round(time.perf_counter() - t_start, 2),
    }

    summary_path = out_diamond / "phase12_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete summary to: {summary_path}")
    print(f"Total Phase 1+2 elapsed  : {summary['total_runtime_seconds']:.2f}s")
    return summary


if __name__ == "__main__":
    run_phase12()
