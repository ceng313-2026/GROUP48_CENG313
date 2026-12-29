"""
Plug-and-play multi-model ensembling with:
  1. PerAspectWeightedEnsemble (probability / power / logit space per aspect P, C, F)
  2. SimilarityGatedEnsemble (homology-aware adaptive gating: bucket-wise & smooth sigmoid)
  3. Post-ensemble GO DAG True-Path Propagation (0 violations) + OOF threshold calibration
  4. Homology-bucket error analysis (`evaluate_by_homology_buckets`)

Standard model contract:
    model_preds = {
        "diamond_tuned": {"oof": (N_tr, K), "val": (N_val, K)},
        "resmlp_seq":    {"oof": (N_tr, K), "val": (N_val, K)},
        "esm2_mlp":      {"oof": (N_tr, K), "val": (N_val, K)},  # plug-and-play
    }
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .ontology import (
    GOGraph,
    build_selected_ancestors,
    count_true_path_violations,
    propagate_predictions,
)
from .utils import compute_fmax, compute_ontology_fmax

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


HOMOLOGY_BUCKET_ORDER = ["no-hit", "<35%", "35-60%", "60-85%", ">=85%"]


def assign_homology_buckets(homology_df: pd.DataFrame) -> np.ndarray:
    """
    Assign each protein to one of the 5 standard homology regimes:
    `'no-hit'`, `'<35%'`, `'35-60%'`, `'60-85%'`, `'>=85%'`.
    """
    has_hit = homology_df["has_hit"].to_numpy(dtype=np.int8)
    max_pident = homology_df["max_pident"].to_numpy(dtype=np.float32)

    buckets = np.full(len(homology_df), "no-hit", dtype=object)
    hit = has_hit > 0
    buckets[hit & (max_pident < 35.0)] = "<35%"
    buckets[hit & (max_pident >= 35.0) & (max_pident < 60.0)] = "35-60%"
    buckets[hit & (max_pident >= 60.0) & (max_pident < 85.0)] = "60-85%"
    buckets[hit & (max_pident >= 85.0)] = ">=85%"
    return buckets


def compute_fmax_fast(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    weights: Optional[np.ndarray] = None,
    thresholds: Optional[np.ndarray] = None,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """
    Exact CAFA F_max evaluation accelerated on GPU via PyTorch when available
    (vectorized bucketize + scatter_add + reverse cumsum with zero inner syncs),
    falling back to `src.utils.compute_fmax` on CPU.
    """
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.95, 48)
    thresholds_arr = np.asarray(thresholds, dtype=np.float64)

    use_gpu = (
        TORCH_AVAILABLE
        and torch.cuda.is_available()
        and (device is None or str(device).startswith("cuda"))
        and y_true.shape[0] >= 256
        and len(thresholds_arr) > 0
        and bool(np.all(thresholds_arr[:-1] <= thresholds_arr[1:]))
    )
    if not use_gpu:
        res = compute_fmax(y_true, y_prob, weights=weights, thresholds=thresholds_arr)
        return {
            "fmax": float(res["fmax"]),
            "best_threshold": float(res["best_threshold"]),
            "precision": float(res["precision"]),
            "recall": float(res["recall"]),
        }

    n_terms = y_true.shape[1]
    if weights is not None:
        w_np = np.maximum(np.asarray(weights, dtype=np.float32).ravel(), 1e-6)
    else:
        w_np = np.ones(n_terms, dtype=np.float32)

    ev = _GPUAspectEvaluator(y_true, w_np, thresholds=thresholds_arr, device=device)
    fmax, thr, pr, rc = ev.score_full(y_prob)
    return {
        "fmax": float(fmax),
        "best_threshold": float(thr),
        "precision": float(pr),
        "recall": float(rc),
    }


class _GPUAspectEvaluator:
    """
    Caches ground truth `Y_true` and IA weights on GPU for a single ontology aspect
    and evaluates all thresholds in a single vectorized GPU pass (zero inner syncs)
    so hundreds of ensemble candidate blends can be scored in milliseconds.
    """

    def __init__(
        self,
        y_true: np.ndarray,
        weights: np.ndarray,
        thresholds: Optional[np.ndarray] = None,
        device: Optional[str] = None,
    ) -> None:
        self.thresholds = (
            np.asarray(thresholds, dtype=np.float64)
            if thresholds is not None
            else np.linspace(0.01, 0.95, 48)
        )
        self.y_true_np = np.ascontiguousarray(y_true, dtype=np.float32)
        self.w_np = np.maximum(np.asarray(weights, dtype=np.float32).ravel(), 1e-6)
        self.use_gpu = (
            TORCH_AVAILABLE
            and torch.cuda.is_available()
            and (device is None or str(device).startswith("cuda"))
            and y_true.shape[0] >= 256
            and len(self.thresholds) > 0
            and bool(np.all(self.thresholds[:-1] <= self.thresholds[1:]))
        )
        if self.use_gpu:
            self.dev = torch.device(device if device is not None else "cuda")
            self.n_prot, self.n_terms = self.y_true_np.shape
            self.n_t = len(self.thresholds)
            self.thr_t = torch.from_numpy(self.thresholds.astype(np.float32)).to(self.dev)
            self.yt = torch.from_numpy(self.y_true_np).to(self.dev)
            self.w = torch.from_numpy(self.w_np).to(self.dev)
            self.wt = self.yt * self.w[None, :]
            self.w_row = self.w.unsqueeze(0).expand(self.n_prot, self.n_terms)
            true_per_prot = self.wt.sum(dim=1, dtype=torch.float64)
            valid_rc = true_per_prot > 0
            self.n_valid_rc = int(valid_rc.sum().item())
            inv_true = torch.zeros_like(true_per_prot)
            if self.n_valid_rc > 0:
                inv_true[valid_rc] = 1.0 / true_per_prot[valid_rc]
            self.inv_true_col = inv_true.unsqueeze(1)  # (N, 1) float64
        else:
            self.dev = None

    def score_full(self, y_prob: Any) -> Tuple[float, float, float, float]:
        if not self.use_gpu:
            yp_np = (
                y_prob.cpu().numpy()
                if (TORCH_AVAILABLE and isinstance(y_prob, torch.Tensor))
                else np.asarray(y_prob, dtype=np.float32)
            )
            res = compute_fmax(self.y_true_np, yp_np, weights=self.w_np, thresholds=self.thresholds)
            return (
                float(res["fmax"]),
                float(res["best_threshold"]),
                float(res["precision"]),
                float(res["recall"]),
            )

        with torch.no_grad():
            if isinstance(y_prob, torch.Tensor):
                yp = y_prob.to(self.dev, dtype=torch.float32)
            else:
                yp = torch.from_numpy(np.ascontiguousarray(y_prob, dtype=np.float32)).to(self.dev)

            # Vectorized exact threshold sweep via bucketize + scatter_add_ + reverse cumsum:
            # bin k = max index where thresholds[k] <= yp (or -1 if yp < thresholds[0]).
            # Shift by +1 so bin 0 absorbs values below t_min and bins 1..n_t map to thresholds 0..n_t-1.
            bins_plus1 = torch.bucketize(yp, self.thr_t, right=True)  # in [0, n_t]
            n_bins = self.n_t + 1

            pred_bins = torch.zeros((self.n_prot, n_bins), dtype=torch.float32, device=self.dev)
            tp_bins = torch.zeros((self.n_prot, n_bins), dtype=torch.float32, device=self.dev)
            pred_bins.scatter_add_(1, bins_plus1, self.w_row)
            tp_bins.scatter_add_(1, bins_plus1, self.wt)

            # Drop bin 0 (below t_min) and reverse cumsum in float64 for exact precision
            pred_cum = torch.flip(
                torch.cumsum(torch.flip(pred_bins[:, 1:].to(torch.float64), dims=[1]), dim=1),
                dims=[1],
            )
            tp_cum = torch.flip(
                torch.cumsum(torch.flip(tp_bins[:, 1:].to(torch.float64), dims=[1]), dim=1),
                dims=[1],
            )

            valid_pr = pred_cum > 0.0
            cnt_pr = valid_pr.sum(dim=0)  # (n_t,)
            pr_mat = torch.where(valid_pr, tp_cum / torch.clamp(pred_cum, min=1e-12), torch.zeros_like(tp_cum))
            pr_vec = torch.where(cnt_pr > 0, pr_mat.sum(dim=0) / torch.clamp(cnt_pr, min=1), torch.zeros_like(cnt_pr, dtype=torch.float64))

            if self.n_valid_rc > 0:
                rc_vec = (tp_cum * self.inv_true_col).sum(dim=0) / float(self.n_valid_rc)
            else:
                rc_vec = torch.zeros(self.n_t, dtype=torch.float64, device=self.dev)

            denom = pr_vec + rc_vec
            f_vec = torch.where(denom > 0.0, 2.0 * pr_vec * rc_vec / torch.clamp(denom, min=1e-12), torch.zeros_like(denom))

            best_idx = int(torch.argmax(f_vec).item())
            return (
                float(f_vec[best_idx].item()),
                float(self.thresholds[best_idx]),
                float(pr_vec[best_idx].item()),
                float(rc_vec[best_idx].item()),
            )

    def score_tensor_or_array(self, y_prob: Any) -> Tuple[float, float]:
        f, t, _, _ = self.score_full(y_prob)
        return f, t


def _blend_arrays_np(
    arrays: List[np.ndarray],
    weights: np.ndarray,
    space: str = "linear",
    power: float = 1.0,
    eps: float = 1e-4,
) -> np.ndarray:
    """Combine a list of `(N, K)` probability arrays with simplex weights in linear/power/logit space."""
    w = np.asarray(weights, dtype=np.float32)
    w_sum = float(w.sum())
    if w_sum > 0:
        w = w / w_sum
    out = np.zeros_like(arrays[0], dtype=np.float32)

    if space == "linear":
        for wi, arr in zip(w, arrays):
            if wi > 0.0:
                out += wi * arr
        return np.clip(out, 0.0, 1.0)

    if space == "power":
        g = float(power)
        for wi, arr in zip(w, arrays):
            if wi > 0.0:
                out += wi * np.power(np.clip(arr, 0.0, 1.0), g, dtype=np.float32)
        return np.clip(np.power(np.clip(out, 0.0, 1.0), 1.0 / g, dtype=np.float32), 0.0, 1.0)

    if space == "logit":
        for wi, arr in zip(w, arrays):
            if wi > 0.0:
                p = np.clip(arr, eps, 1.0 - eps)
                out += wi * np.log(p / (1.0 - p))
        return (1.0 / (1.0 + np.exp(-np.clip(out, -20.0, 20.0)))).astype(np.float32)

    raise ValueError(f"Unsupported blend space '{space}'. Choose 'linear', 'power', or 'logit'.")


def _blend_tensors_torch(
    tensors: List[Any],
    weights: np.ndarray,
    space: str = "linear",
    power: float = 1.0,
) -> Any:
    """Fast GPU tensor blending (expects pre-transformed tensors for power/logit spaces)."""
    w = np.asarray(weights, dtype=np.float32)
    w_sum = float(w.sum())
    if w_sum > 0:
        w = w / w_sum
    out = None
    for wi, t in zip(w, tensors):
        if wi > 0.0:
            if out is None:
                out = t * float(wi)
            else:
                out = out + t * float(wi)
    if out is None:
        out = torch.zeros_like(tensors[0])

    if space == "linear":
        return torch.clamp(out, 0.0, 1.0)
    if space == "power":
        return torch.clamp(torch.pow(torch.clamp(out, 0.0, 1.0), 1.0 / float(power)), 0.0, 1.0)
    if space == "logit":
        return torch.sigmoid(torch.clamp(out, -20.0, 20.0))
    raise ValueError(f"Unsupported blend space '{space}'.")


def _optimize_simplex_weights(
    arrays: List[np.ndarray],
    evaluator: _GPUAspectEvaluator,
    space: str = "linear",
    power: float = 1.0,
    eps: float = 1e-4,
    allowed_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float]:
    """
    Find optimal non-negative simplex weights (`sum(w) == 1`) maximizing IA-F_max on OOF
    via single-model & pairwise initialization followed by multi-scale coordinate ascent.
    """
    m = len(arrays)
    if allowed_mask is None:
        allowed = np.ones(m, dtype=bool)
    else:
        allowed = np.asarray(allowed_mask, dtype=bool)
        if not np.any(allowed):
            allowed = np.ones(m, dtype=bool)
    active_idx = np.flatnonzero(allowed)

    if len(active_idx) == 1:
        w = np.zeros(m, dtype=np.float32)
        w[active_idx[0]] = 1.0
        blend = _blend_arrays_np(arrays, w, space=space, power=power, eps=eps)
        sc, thr = evaluator.score_tensor_or_array(blend)
        return w, sc, thr

    # Pre-transform arrays onto GPU (if enabled) once for fast scoring
    if evaluator.use_gpu:
        dev = evaluator.dev
        pre_tensors = []
        for arr in arrays:
            t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)
            if space == "power":
                t = torch.pow(torch.clamp(t, 0.0, 1.0), float(power))
            elif space == "logit":
                tc = torch.clamp(t, eps, 1.0 - eps)
                t = torch.log(tc / (1.0 - tc))
            pre_tensors.append(t)

        def _eval_w(w_cand: np.ndarray) -> Tuple[float, float]:
            pred_t = _blend_tensors_torch(pre_tensors, w_cand, space=space, power=power)
            return evaluator.score_tensor_or_array(pred_t)
    else:
        def _eval_w(w_cand: np.ndarray) -> Tuple[float, float]:
            pred = _blend_arrays_np(arrays, w_cand, space=space, power=power, eps=eps)
            return evaluator.score_tensor_or_array(pred)

    best_w = np.zeros(m, dtype=np.float32)
    best_sc = -1.0
    best_thr = 0.3

    # 1. Single models & uniform over active models
    candidates: List[np.ndarray] = []
    for idx in active_idx:
        w = np.zeros(m, dtype=np.float32)
        w[idx] = 1.0
        candidates.append(w)

    w_unif = np.zeros(m, dtype=np.float32)
    w_unif[active_idx] = 1.0 / len(active_idx)
    candidates.append(w_unif)

    # 2. Pairwise grid over all active pairs (captures dominant 2-model combos immediately)
    for i_pos in range(len(active_idx)):
        for j_pos in range(i_pos + 1, len(active_idx)):
            i, j = active_idx[i_pos], active_idx[j_pos]
            for alpha in (0.15, 0.30, 0.50, 0.70, 0.85):
                w = np.zeros(m, dtype=np.float32)
                w[i] = alpha
                w[j] = 1.0 - alpha
                candidates.append(w)

    for w_cand in candidates:
        sc, thr = _eval_w(w_cand)
        if sc > best_sc + 1e-7:
            best_sc = sc
            best_thr = thr
            best_w = w_cand.copy()

    # 3. Multi-scale coordinate ascent on simplex
    for step in (0.16, 0.08, 0.04, 0.02):
        improved = True
        passes = 0
        while improved and passes < 5:
            improved = False
            passes += 1
            for idx in active_idx:
                for delta in (step, -step):
                    w_try = best_w.copy()
                    w_try[idx] = max(0.0, float(w_try[idx]) + delta)
                    total = float(w_try.sum())
                    if total <= 1e-8:
                        continue
                    w_try /= total
                    if np.allclose(w_try, best_w, atol=1e-5):
                        continue
                    sc, thr = _eval_w(w_try)
                    if sc > best_sc + 1e-6:
                        best_sc = sc
                        best_thr = thr
                        best_w = w_try
                        improved = True

    if evaluator.use_gpu:
        del pre_tensors
        torch.cuda.empty_cache()

    return best_w, best_sc, best_thr


def evaluate_at_fixed_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    selected_terms: List[str],
    term_to_aspect: Dict[str, str],
    thresholds_by_aspect: Dict[str, float],
    ia_map: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Evaluate predictions on a held-out split using fixed OOF-calibrated aspect thresholds
    (zero threshold-tuning leakage).
    """
    rows = []
    for asp in sorted(set(term_to_aspect.values())):
        idx = [i for i, t in enumerate(selected_terms) if term_to_aspect.get(t) == asp]
        if not idx:
            continue
        thr = np.array([float(thresholds_by_aspect[asp])], dtype=np.float64)
        sub_true = y_true[:, idx]
        sub_prob = y_prob[:, idx]
        res_unw = compute_fmax(sub_true, sub_prob, weights=None, thresholds=thr)
        if ia_map is not None:
            w = np.array([ia_map.get(selected_terms[i], 1.0) for i in idx], dtype=np.float32)
            res_ia = compute_fmax(sub_true, sub_prob, weights=w, thresholds=thr)
            ia_f = res_ia["fmax"]
        else:
            ia_f = res_unw["fmax"]
        rows.append(
            {
                "Aspect": asp,
                "Calibrated_Threshold": float(thr[0]),
                "F1_Unweighted": float(res_unw["fmax"]),
                "F1_IA_Weighted": float(ia_f),
                "Precision": float(res_unw["precision"]),
                "Recall": float(res_unw["recall"]),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        mean_row = {
            "Aspect": "MEAN (Fixed OOF t*)",
            "Calibrated_Threshold": float(df["Calibrated_Threshold"].mean()),
            "F1_Unweighted": float(df["F1_Unweighted"].mean()),
            "F1_IA_Weighted": float(df["F1_IA_Weighted"].mean()),
            "Precision": float(df["Precision"].mean()),
            "Recall": float(df["Recall"].mean()),
        }
        df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)
    return df


class PerAspectWeightedEnsemble:
    """
    Aspect-specific weighted ensemble (`P`, `C`, `F`) learned strictly on 5-fold OOF.
    Supports blending in `'linear'` (probability), `'power'`, or `'logit'` space,
    followed by post-ensemble GO DAG True-Path Propagation and OOF threshold calibration.
    """

    def __init__(
        self,
        space: str = "linear",
        power: float = 1.0,
        power_grid: Optional[Sequence[float]] = None,
        apply_dag_prop: bool = True,
        device: Optional[str] = None,
    ) -> None:
        if space not in {"linear", "power", "logit"}:
            raise ValueError("space must be 'linear', 'power', or 'logit'.")
        self.space = space
        self.power = float(power)
        self.power_grid = list(power_grid) if power_grid is not None else [0.75, 1.0, 1.25, 1.5]
        self.apply_dag_prop = bool(apply_dag_prop)
        self.device = device

        self.model_names_: List[str] = []
        self.selected_terms_: List[str] = []
        self.term_to_aspect_: Dict[str, str] = {}
        self.aspect_to_cols_: Dict[str, List[int]] = {}
        self.weights_by_aspect_: Dict[str, Dict[str, float]] = {}
        self.power_by_aspect_: Dict[str, float] = {}
        self.calibrated_thresholds_: Dict[str, float] = {}
        self.oof_ia_fmax_by_aspect_: Dict[str, float] = {}
        self.desc_map_: Optional[Dict[int, List[int]]] = None
        self.anc_map_: Optional[Dict[int, List[int]]] = None
        self.obo_graph_: Optional[GOGraph] = None

    def fit(
        self,
        model_preds: Dict[str, Dict[str, np.ndarray]],
        Y_oof: np.ndarray,
        selected_terms: List[str],
        term_to_aspect: Dict[str, str],
        ia_map: Dict[str, float],
        obo_graph: Optional[GOGraph] = None,
    ) -> "PerAspectWeightedEnsemble":
        self.model_names_ = list(model_preds.keys())
        self.selected_terms_ = list(selected_terms)
        self.term_to_aspect_ = dict(term_to_aspect)
        self.obo_graph_ = obo_graph
        if obo_graph is not None:
            self.anc_map_, self.desc_map_ = build_selected_ancestors(selected_terms, obo_graph)

        self.aspect_to_cols_ = {}
        for asp in sorted(set(term_to_aspect.values())):
            self.aspect_to_cols_[asp] = [
                i for i, t in enumerate(selected_terms) if term_to_aspect.get(t) == asp
            ]

        self.weights_by_aspect_ = {}
        self.power_by_aspect_ = {}
        self.calibrated_thresholds_ = {}
        self.oof_ia_fmax_by_aspect_ = {}

        for asp, cols in self.aspect_to_cols_.items():
            y_asp = Y_oof[:, cols]
            w_ia = np.array([ia_map.get(selected_terms[i], 1.0) for i in cols], dtype=np.float32)
            evaluator = _GPUAspectEvaluator(y_asp, w_ia, device=self.device)
            arrays_asp = [
                np.asarray(model_preds[m]["oof"][:, cols], dtype=np.float32)
                for m in self.model_names_
            ]

            powers_to_try = self.power_grid if self.space == "power" else [self.power]
            best_sc = -1.0
            best_w = None
            best_p = self.power
            best_thr = 0.3

            for g in powers_to_try:
                w_opt, sc, thr = _optimize_simplex_weights(
                    arrays_asp, evaluator, space=self.space, power=g
                )
                if sc > best_sc + 1e-7:
                    best_sc = sc
                    best_w = w_opt
                    best_p = float(g)
                    best_thr = thr

            assert best_w is not None
            self.weights_by_aspect_[asp] = {
                m: round(float(wi), 6) for m, wi in zip(self.model_names_, best_w)
            }
            self.power_by_aspect_[asp] = best_p
            self.calibrated_thresholds_[asp] = round(float(best_thr), 4)
            self.oof_ia_fmax_by_aspect_[asp] = float(best_sc)

        # Re-calibrate aspect thresholds strictly on post-DAG-propagated OOF predictions
        if self.apply_dag_prop and self.obo_graph_ is not None:
            oof_prop = self.predict(model_preds, split="oof")
            for asp, cols in self.aspect_to_cols_.items():
                w_ia = np.array([ia_map.get(selected_terms[i], 1.0) for i in cols], dtype=np.float32)
                res = compute_fmax_fast(Y_oof[:, cols], oof_prop[:, cols], weights=w_ia, device=self.device)
                self.calibrated_thresholds_[asp] = round(float(res["best_threshold"]), 4)
                self.oof_ia_fmax_by_aspect_[asp] = float(res["fmax"])

        return self

    def predict(
        self,
        model_preds: Dict[str, Dict[str, np.ndarray]],
        split: str = "val",
    ) -> np.ndarray:
        first_arr = model_preds[self.model_names_[0]][split]
        n_samples, n_terms = first_arr.shape
        out = np.zeros((n_samples, n_terms), dtype=np.float32)

        for asp, cols in self.aspect_to_cols_.items():
            w = np.array(
                [self.weights_by_aspect_[asp][m] for m in self.model_names_],
                dtype=np.float32,
            )
            arrays_asp = [
                np.asarray(model_preds[m][split][:, cols], dtype=np.float32)
                for m in self.model_names_
            ]
            out[:, cols] = _blend_arrays_np(
                arrays_asp,
                w,
                space=self.space,
                power=self.power_by_aspect_[asp],
            )

        if self.apply_dag_prop and self.obo_graph_ is not None:
            out = propagate_predictions(out, self.selected_terms_, self.obo_graph_, self.desc_map_)
            viol = count_true_path_violations(out, self.selected_terms_, self.obo_graph_, self.anc_map_)
            if viol != 0:
                raise AssertionError(f"Expected 0 True-Path violations after ensemble DAG prop, got {viol}.")

        return out

    def get_config_summary(self) -> Dict[str, Any]:
        return {
            "strategy": "PerAspectWeightedEnsemble",
            "space": self.space,
            "model_names": self.model_names_,
            "weights_by_aspect": self.weights_by_aspect_,
            "power_by_aspect": self.power_by_aspect_,
            "calibrated_thresholds": self.calibrated_thresholds_,
            "oof_ia_fmax_by_aspect": {k: round(v, 6) for k, v in self.oof_ia_fmax_by_aspect_.items()},
            "oof_ia_fmax_mean": round(float(np.mean(list(self.oof_ia_fmax_by_aspect_.values()))), 6),
        }


class SimilarityGatedEnsemble:
    """
    Homology-aware adaptive ensemble that adjusts model weights per protein according to
    DIAMOND alignment confidence (`has_hit` and `max_pident` / `max_bitscore`).

    Supported gating modes (both learned strictly on 5-fold OOF):
      - `mode="bucket"`: Learns per-aspect optimal simplex weights for each homology regime
        (`no-hit`, `<35%`, `35-60%`, `60-85%`, `>=85%`), plus cross-bucket probability scale
        calibration so the global aspect decision threshold `t*` aligns across all buckets.
      - `mode="sigmoid"`: Uses dedicated `no-hit` weights (`has_hit == 0`) and a smooth
        sigmoid gate `g(x) = sigmoid(k * (x - x0))` over `max_pident / 100` for `has_hit == 1`
        interpolating smoothly between low-similarity and high-similarity weight vectors.

    Applies post-ensemble GO DAG True-Path Propagation (verified 0 violations) and
    OOF aspect-specific threshold calibration.
    """

    def __init__(
        self,
        mode: str = "bucket",
        space: str = "linear",
        power: float = 1.0,
        calibrate_bucket_scales: bool = True,
        diamond_model_keys: Optional[Sequence[str]] = None,
        apply_dag_prop: bool = True,
        device: Optional[str] = None,
    ) -> None:
        if mode not in {"bucket", "sigmoid"}:
            raise ValueError("mode must be 'bucket' or 'sigmoid'.")
        if space not in {"linear", "power", "logit"}:
            raise ValueError("space must be 'linear', 'power', or 'logit'.")

        self.mode = mode
        self.space = space
        self.power = float(power)
        self.calibrate_bucket_scales = bool(calibrate_bucket_scales)
        self.diamond_model_keys = (
            set(diamond_model_keys) if diamond_model_keys is not None else None
        )
        self.apply_dag_prop = bool(apply_dag_prop)
        self.device = device

        self.model_names_: List[str] = []
        self.selected_terms_: List[str] = []
        self.term_to_aspect_: Dict[str, str] = {}
        self.aspect_to_cols_: Dict[str, List[int]] = {}
        self.bucket_weights_: Dict[str, Dict[str, Dict[str, float]]] = {}
        self.bucket_scales_: Dict[str, Dict[str, float]] = {}
        self.sigmoid_params_: Dict[str, Dict[str, Any]] = {}
        self.calibrated_thresholds_: Dict[str, float] = {}
        self.oof_ia_fmax_by_aspect_: Dict[str, float] = {}
        self.desc_map_: Optional[Dict[int, List[int]]] = None
        self.anc_map_: Optional[Dict[int, List[int]]] = None
        self.obo_graph_: Optional[GOGraph] = None

    def _is_diamond_model(self, name: str) -> bool:
        if self.diamond_model_keys is not None:
            return name in self.diamond_model_keys
        return "diamond" in name.lower()

    def _fit_bucket_aspect(
        self,
        asp: str,
        arrays_asp: List[np.ndarray],
        y_asp: np.ndarray,
        w_ia: np.ndarray,
        buckets_oof: np.ndarray,
    ) -> None:
        m = len(self.model_names_)
        non_diamond_mask = np.array(
            [not self._is_diamond_model(name) for name in self.model_names_], dtype=bool
        )

        self.bucket_weights_[asp] = {}
        self.bucket_scales_[asp] = {b: 1.0 for b in HOMOLOGY_BUCKET_ORDER}

        # Step 1: Optimize simplex weights independently inside each homology bucket
        unscaled_oof = np.zeros_like(arrays_asp[0], dtype=np.float32)
        for b in HOMOLOGY_BUCKET_ORDER:
            b_mask = buckets_oof == b
            if not np.any(b_mask):
                w_b = np.full(m, 1.0 / m, dtype=np.float32)
            else:
                b_eval = _GPUAspectEvaluator(y_asp[b_mask], w_ia, device=self.device)
                b_arrays = [arr[b_mask] for arr in arrays_asp]
                # On no-hit proteins, non-DIAMOND models (ML / PLM / TaxPrior) take over
                allow = non_diamond_mask if (b == "no-hit" and np.any(non_diamond_mask)) else None
                w_b, _, _ = _optimize_simplex_weights(
                    b_arrays,
                    b_eval,
                    space=self.space,
                    power=self.power,
                    allowed_mask=allow,
                )
                unscaled_oof[b_mask] = _blend_arrays_np(
                    b_arrays, w_b, space=self.space, power=self.power
                )

            self.bucket_weights_[asp][b] = {
                name: round(float(wi), 6) for name, wi in zip(self.model_names_, w_b)
            }

        # Step 2: Cross-bucket probability scale calibration for global threshold alignment
        full_eval = _GPUAspectEvaluator(y_asp, w_ia, device=self.device)
        best_sc, best_thr = full_eval.score_tensor_or_array(unscaled_oof)

        if self.calibrate_bucket_scales:
            scales = {b: 1.0 for b in HOMOLOGY_BUCKET_ORDER}
            # Anchor at '60-85%' = 1.0; align other buckets to share the same global threshold t*
            tunable_buckets = ["no-hit", "<35%", "35-60%", ">=85%"]
            scale_grid = [0.65, 0.75, 0.85, 0.92, 1.0, 1.08, 1.15, 1.25, 1.35, 1.50]

            if full_eval.use_gpu:
                dev = full_eval.dev
                base_t = torch.from_numpy(unscaled_oof).to(dev)
                b_idx_t = {
                    b: torch.from_numpy(np.flatnonzero(buckets_oof == b)).to(dev)
                    for b in HOMOLOGY_BUCKET_ORDER
                }
                cur_t = base_t.clone()
                for _pass in range(2):
                    for b in tunable_buckets:
                        idx_b = b_idx_t[b]
                        if idx_b.numel() == 0:
                            continue
                        orig_s = scales[b]
                        best_s = orig_s
                        for s in scale_grid:
                            if abs(s - best_s) < 1e-6:
                                continue
                            cur_t[idx_b] = torch.clamp(base_t[idx_b] * float(s), 0.0, 1.0)
                            sc, thr = full_eval.score_tensor_or_array(cur_t)
                            if sc > best_sc + 1e-6:
                                best_sc = sc
                                best_thr = thr
                                best_s = s
                        scales[b] = best_s
                        cur_t[idx_b] = torch.clamp(base_t[idx_b] * float(best_s), 0.0, 1.0)
                del base_t, cur_t, b_idx_t
                torch.cuda.empty_cache()
            else:
                cur = unscaled_oof.copy()
                for _pass in range(2):
                    for b in tunable_buckets:
                        b_mask = buckets_oof == b
                        if not np.any(b_mask):
                            continue
                        best_s = scales[b]
                        for s in scale_grid:
                            if abs(s - best_s) < 1e-6:
                                continue
                            cur[b_mask] = np.clip(unscaled_oof[b_mask] * float(s), 0.0, 1.0)
                            sc, thr = full_eval.score_tensor_or_array(cur)
                            if sc > best_sc + 1e-6:
                                best_sc = sc
                                best_thr = thr
                                best_s = s
                        scales[b] = best_s
                        cur[b_mask] = np.clip(unscaled_oof[b_mask] * float(best_s), 0.0, 1.0)

            self.bucket_scales_[asp] = {b: round(float(v), 4) for b, v in scales.items()}

        self.calibrated_thresholds_[asp] = round(float(best_thr), 4)
        self.oof_ia_fmax_by_aspect_[asp] = float(best_sc)

    def _fit_sigmoid_aspect(
        self,
        asp: str,
        arrays_asp: List[np.ndarray],
        y_asp: np.ndarray,
        w_ia: np.ndarray,
        homology_df: pd.DataFrame,
    ) -> None:
        has_hit = homology_df["has_hit"].to_numpy(dtype=np.int8) > 0
        no_hit = ~has_hit
        pident_norm = (homology_df["max_pident"].to_numpy(dtype=np.float32) / 100.0).clip(0.0, 1.0)

        non_diamond_mask = np.array(
            [not self._is_diamond_model(name) for name in self.model_names_], dtype=bool
        )

        # 1. Learn dedicated no-hit weights (non-DIAMOND models take over)
        if np.any(no_hit):
            nh_eval = _GPUAspectEvaluator(y_asp[no_hit], w_ia, device=self.device)
            w_nohit, _, _ = _optimize_simplex_weights(
                [a[no_hit] for a in arrays_asp],
                nh_eval,
                space=self.space,
                power=self.power,
                allowed_mask=non_diamond_mask if np.any(non_diamond_mask) else None,
            )
        else:
            w_nohit = np.full(len(self.model_names_), 1.0 / len(self.model_names_), dtype=np.float32)

        # 2. Learn low-homology (<45%) and high-homology (>=60%) anchor weight vectors
        low_mask = has_hit & (pident_norm < 0.45)
        high_mask = has_hit & (pident_norm >= 0.60)
        if np.any(low_mask):
            low_eval = _GPUAspectEvaluator(y_asp[low_mask], w_ia, device=self.device)
            w_low, _, _ = _optimize_simplex_weights(
                [a[low_mask] for a in arrays_asp], low_eval, space=self.space, power=self.power
            )
        else:
            w_low = w_nohit.copy()

        if np.any(high_mask):
            high_eval = _GPUAspectEvaluator(y_asp[high_mask], w_ia, device=self.device)
            w_high, _, _ = _optimize_simplex_weights(
                [a[high_mask] for a in arrays_asp], high_eval, space=self.space, power=self.power
            )
        else:
            w_high = w_low.copy()

        p_nohit = _blend_arrays_np(arrays_asp, w_nohit, space=self.space, power=self.power)
        p_low = _blend_arrays_np(arrays_asp, w_low, space=self.space, power=self.power)
        p_high = _blend_arrays_np(arrays_asp, w_high, space=self.space, power=self.power)

        # 3. Grid-search sigmoid gate (x0, k) and no-hit scale s_nohit on full OOF
        full_eval = _GPUAspectEvaluator(y_asp, w_ia, device=self.device)
        best_sc = -1.0
        best_thr = 0.3
        best_x0 = 0.45
        best_k = 10.0
        best_s_nh = 1.0

        x0_grid = [0.30, 0.40, 0.48, 0.55, 0.65]
        k_grid = [4.0, 8.0, 14.0, 22.0]
        s_nh_grid = [0.75, 0.90, 1.0, 1.15, 1.30] if self.calibrate_bucket_scales else [1.0]

        if full_eval.use_gpu:
            dev = full_eval.dev
            p_nh_t = torch.from_numpy(p_nohit).to(dev)
            p_lo_t = torch.from_numpy(p_low).to(dev)
            p_hi_t = torch.from_numpy(p_high).to(dev)
            nh_t = torch.from_numpy(no_hit).to(dev)
            x_t = torch.from_numpy(pident_norm).to(dev)

            for x0 in x0_grid:
                for k_val in k_grid:
                    g = torch.sigmoid(float(k_val) * (x_t - float(x0))).unsqueeze(1)
                    hit_blend = g * p_hi_t + (1.0 - g) * p_lo_t
                    for s_nh in s_nh_grid:
                        comb = torch.where(
                            nh_t.unsqueeze(1),
                            torch.clamp(p_nh_t * float(s_nh), 0.0, 1.0),
                            hit_blend,
                        )
                        sc, thr = full_eval.score_tensor_or_array(comb)
                        if sc > best_sc + 1e-6:
                            best_sc = sc
                            best_thr = thr
                            best_x0 = x0
                            best_k = k_val
                            best_s_nh = s_nh
            del p_nh_t, p_lo_t, p_hi_t, nh_t, x_t
            torch.cuda.empty_cache()
        else:
            for x0 in x0_grid:
                for k_val in k_grid:
                    g = (1.0 / (1.0 + np.exp(-k_val * (pident_norm - x0)))).astype(np.float32)[:, None]
                    hit_blend = g * p_high + (1.0 - g) * p_low
                    for s_nh in s_nh_grid:
                        comb = hit_blend.copy()
                        if np.any(no_hit):
                            comb[no_hit] = np.clip(p_nohit[no_hit] * float(s_nh), 0.0, 1.0)
                        sc, thr = full_eval.score_tensor_or_array(comb)
                        if sc > best_sc + 1e-6:
                            best_sc = sc
                            best_thr = thr
                            best_x0 = x0
                            best_k = k_val
                            best_s_nh = s_nh

        self.sigmoid_params_[asp] = {
            "w_nohit": {m: round(float(v), 6) for m, v in zip(self.model_names_, w_nohit)},
            "w_low": {m: round(float(v), 6) for m, v in zip(self.model_names_, w_low)},
            "w_high": {m: round(float(v), 6) for m, v in zip(self.model_names_, w_high)},
            "x0": float(best_x0),
            "k": float(best_k),
            "s_nohit": float(best_s_nh),
        }
        self.calibrated_thresholds_[asp] = round(float(best_thr), 4)
        self.oof_ia_fmax_by_aspect_[asp] = float(best_sc)

    def fit(
        self,
        model_preds: Dict[str, Dict[str, np.ndarray]],
        oof_homology_features: pd.DataFrame,
        Y_oof: np.ndarray,
        selected_terms: List[str],
        term_to_aspect: Dict[str, str],
        ia_map: Dict[str, float],
        obo_graph: Optional[GOGraph] = None,
    ) -> "SimilarityGatedEnsemble":
        self.model_names_ = list(model_preds.keys())
        self.selected_terms_ = list(selected_terms)
        self.term_to_aspect_ = dict(term_to_aspect)
        self.obo_graph_ = obo_graph
        if obo_graph is not None:
            self.anc_map_, self.desc_map_ = build_selected_ancestors(selected_terms, obo_graph)

        self.aspect_to_cols_ = {}
        for asp in sorted(set(term_to_aspect.values())):
            self.aspect_to_cols_[asp] = [
                i for i, t in enumerate(selected_terms) if term_to_aspect.get(t) == asp
            ]

        buckets_oof = assign_homology_buckets(oof_homology_features)

        for asp, cols in self.aspect_to_cols_.items():
            y_asp = Y_oof[:, cols]
            w_ia = np.array([ia_map.get(selected_terms[i], 1.0) for i in cols], dtype=np.float32)
            arrays_asp = [
                np.asarray(model_preds[m]["oof"][:, cols], dtype=np.float32)
                for m in self.model_names_
            ]
            if self.mode == "bucket":
                self._fit_bucket_aspect(asp, arrays_asp, y_asp, w_ia, buckets_oof)
            else:
                self._fit_sigmoid_aspect(asp, arrays_asp, y_asp, w_ia, oof_homology_features)

        # Re-calibrate thresholds after post-ensemble GO DAG True-Path Propagation
        if self.apply_dag_prop and self.obo_graph_ is not None:
            oof_prop = self.predict(model_preds, oof_homology_features, split="oof")
            for asp, cols in self.aspect_to_cols_.items():
                w_ia = np.array([ia_map.get(selected_terms[i], 1.0) for i in cols], dtype=np.float32)
                res = compute_fmax_fast(Y_oof[:, cols], oof_prop[:, cols], weights=w_ia, device=self.device)
                self.calibrated_thresholds_[asp] = round(float(res["best_threshold"]), 4)
                self.oof_ia_fmax_by_aspect_[asp] = float(res["fmax"])

        return self

    def predict(
        self,
        model_preds: Dict[str, Dict[str, np.ndarray]],
        homology_features: pd.DataFrame,
        split: str = "val",
    ) -> np.ndarray:
        first_arr = model_preds[self.model_names_[0]][split]
        n_samples, n_terms = first_arr.shape
        if len(homology_features) != n_samples:
            raise ValueError(
                f"homology_features rows ({len(homology_features)}) != split rows ({n_samples})."
            )

        out = np.zeros((n_samples, n_terms), dtype=np.float32)

        if self.mode == "bucket":
            buckets = assign_homology_buckets(homology_features)
            for asp, cols in self.aspect_to_cols_.items():
                arrays_asp = [
                    np.asarray(model_preds[m][split][:, cols], dtype=np.float32)
                    for m in self.model_names_
                ]
                asp_out = np.zeros((n_samples, len(cols)), dtype=np.float32)
                for b in HOMOLOGY_BUCKET_ORDER:
                    b_mask = buckets == b
                    if not np.any(b_mask):
                        continue
                    w_b = np.array(
                        [self.bucket_weights_[asp][b][m] for m in self.model_names_],
                        dtype=np.float32,
                    )
                    s_b = float(self.bucket_scales_[asp][b])
                    blended = _blend_arrays_np(
                        [a[b_mask] for a in arrays_asp],
                        w_b,
                        space=self.space,
                        power=self.power,
                    )
                    asp_out[b_mask] = np.clip(blended * s_b, 0.0, 1.0)
                out[:, cols] = asp_out
        else:
            has_hit = homology_features["has_hit"].to_numpy(dtype=np.int8) > 0
            no_hit = ~has_hit
            pident_norm = (
                homology_features["max_pident"].to_numpy(dtype=np.float32) / 100.0
            ).clip(0.0, 1.0)

            for asp, cols in self.aspect_to_cols_.items():
                cfg = self.sigmoid_params_[asp]
                arrays_asp = [
                    np.asarray(model_preds[m][split][:, cols], dtype=np.float32)
                    for m in self.model_names_
                ]
                w_nh = np.array([cfg["w_nohit"][m] for m in self.model_names_], dtype=np.float32)
                w_lo = np.array([cfg["w_low"][m] for m in self.model_names_], dtype=np.float32)
                w_hi = np.array([cfg["w_high"][m] for m in self.model_names_], dtype=np.float32)
                x0 = float(cfg["x0"])
                k_val = float(cfg["k"])
                s_nh = float(cfg["s_nohit"])

                p_nh = _blend_arrays_np(arrays_asp, w_nh, space=self.space, power=self.power)
                p_lo = _blend_arrays_np(arrays_asp, w_lo, space=self.space, power=self.power)
                p_hi = _blend_arrays_np(arrays_asp, w_hi, space=self.space, power=self.power)

                g = (1.0 / (1.0 + np.exp(-k_val * (pident_norm - x0)))).astype(np.float32)[:, None]
                asp_out = g * p_hi + (1.0 - g) * p_lo
                if np.any(no_hit):
                    asp_out[no_hit] = np.clip(p_nh[no_hit] * s_nh, 0.0, 1.0)
                out[:, cols] = np.clip(asp_out, 0.0, 1.0)

        if self.apply_dag_prop and self.obo_graph_ is not None:
            out = propagate_predictions(out, self.selected_terms_, self.obo_graph_, self.desc_map_)
            viol = count_true_path_violations(out, self.selected_terms_, self.obo_graph_, self.anc_map_)
            if viol != 0:
                raise AssertionError(
                    f"Expected 0 True-Path violations after SimilarityGatedEnsemble DAG prop, got {viol}."
                )

        return out

    def get_config_summary(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "strategy": "SimilarityGatedEnsemble",
            "mode": self.mode,
            "space": self.space,
            "power": self.power,
            "calibrate_bucket_scales": self.calibrate_bucket_scales,
            "model_names": self.model_names_,
            "calibrated_thresholds": self.calibrated_thresholds_,
            "oof_ia_fmax_by_aspect": {k: round(v, 6) for k, v in self.oof_ia_fmax_by_aspect_.items()},
            "oof_ia_fmax_mean": round(float(np.mean(list(self.oof_ia_fmax_by_aspect_.values()))), 6),
        }
        if self.mode == "bucket":
            payload["bucket_weights"] = self.bucket_weights_
            payload["bucket_scales"] = self.bucket_scales_
        else:
            payload["sigmoid_params"] = self.sigmoid_params_
        return payload


def evaluate_by_homology_buckets(
    y_true: np.ndarray,
    model_prob_map: Dict[str, np.ndarray],
    homology_features: pd.DataFrame,
    selected_terms: List[str],
    term_to_aspect: Dict[str, str],
    ia_map: Dict[str, float],
    device: Optional[str] = None,
) -> pd.DataFrame:
    """
    Homology-stratified error analysis across the 5 sequence-similarity regimes:
    `no-hit`, `<35%`, `35-60%`, `60-85%`, `>=85%`.

    Returns a tidy DataFrame comparing every model in `model_prob_map` per bucket on
    `P`, `C`, `F` IA-F_max, `MEAN_IA_Fmax`, and `MEAN_Unw_Fmax`.
    """
    buckets = assign_homology_buckets(homology_features)
    n_total = len(buckets)
    aspect_cols = {
        asp: [i for i, t in enumerate(selected_terms) if term_to_aspect.get(t) == asp]
        for asp in ("P", "C", "F")
    }
    ia_weights = {
        asp: np.array([ia_map.get(selected_terms[i], 1.0) for i in cols], dtype=np.float32)
        for asp, cols in aspect_cols.items()
    }

    rows: List[Dict[str, Any]] = []
    for b in HOMOLOGY_BUCKET_ORDER:
        mask = buckets == b
        n_b = int(np.sum(mask))
        if n_b == 0:
            continue
        share = round(n_b / max(n_total, 1) * 100.0, 2)

        for model_name, probs in model_prob_map.items():
            ia_scores: Dict[str, float] = {}
            unw_scores: Dict[str, float] = {}
            for asp in ("P", "C", "F"):
                cols = aspect_cols[asp]
                yt_sub = y_true[mask][:, cols]
                yp_sub = probs[mask][:, cols]
                res_ia = compute_fmax_fast(yt_sub, yp_sub, weights=ia_weights[asp], device=device)
                res_unw = compute_fmax_fast(yt_sub, yp_sub, weights=None, device=device)
                ia_scores[asp] = float(res_ia["fmax"])
                unw_scores[asp] = float(res_unw["fmax"])

            rows.append(
                {
                    "Bucket": b,
                    "Num_Proteins": n_b,
                    "Share_Pct": share,
                    "Model": model_name,
                    "P_IA_Fmax": round(ia_scores["P"], 6),
                    "C_IA_Fmax": round(ia_scores["C"], 6),
                    "F_IA_Fmax": round(ia_scores["F"], 6),
                    "MEAN_IA_Fmax": round(float(np.mean(list(ia_scores.values()))), 6),
                    "MEAN_Unw_Fmax": round(float(np.mean(list(unw_scores.values()))), 6),
                }
            )

    return pd.DataFrame(rows)
