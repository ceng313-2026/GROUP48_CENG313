"""
Deep GPU and non-parametric Protein Language Model (PLM) classifiers for CAFA 6.

Provides four architecturally diverse, strictly leak-free multi-label GO predictors
aligned with the shared 5-fold CV and Top-1500 CAFA True-Path target contract:
  1. `PLMResidualMLP`: Pre-norm residual MLP with SwiGLU/SiLU blocks, embedding
     Gaussian noise, multi-label Mixup, EMA weights, and per-aspect (P/C/F) heads
     with aspect-wise early stopping on OOF IA-F_max.
  2. `PLMMultiModalFusionNet`: Gated multi-modal fusion architecture combining
     separate projection towers for PLM streams, biological sequence/taxonomy
     features, and optional leak-free homology summary scalars with modality dropout.
  3. `PLMCosineKNN`: GPU-accelerated exact Cosine k-NN retrieval in single- or
     multi-PLM embedding space with per-aspect OOF tuning (`softmax` / `power_damped`
     kernels + Bayesian shrinkage toward Taxonomy Prior), targeting remote homologs
     (`no-hit` and `<35%` identity regimes).
  4. `PLMLabelGraphMLP`: GO-DAG hierarchy-aware residual label-refinement MLP that
     applies gated message passing across the active GO parent-child graph in logit
     space, trained with IA-weighted or standard BCE.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .ensemble import _GPUAspectEvaluator
from .ontology import (
    GOGraph,
    build_selected_ancestors,
    propagate_predictions,
)


def normalize_embedding_streams(
    embeddings: Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]],
) -> Tuple[List[np.ndarray], List[str]]:
    """
    Accept a single `(N, D)` array, list of arrays, or dict of named embedding arrays,
    sanitize non-finite values, and row-wise L2-normalize each stream independently.
    """
    if isinstance(embeddings, dict):
        names = sorted(embeddings.keys())
        raw_list = [embeddings[k] for k in names]
    elif isinstance(embeddings, (list, tuple)):
        names = [f"stream_{i}" for i in range(len(embeddings))]
        raw_list = list(embeddings)
    else:
        names = ["plm_0"]
        raw_list = [embeddings]

    out_list: List[np.ndarray] = []
    n_expected = None
    for name, emb in zip(names, raw_list):
        arr = np.asarray(emb, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Stream '{name}' must be 2D, got shape {arr.shape}.")
        if n_expected is None:
            n_expected = arr.shape[0]
        elif arr.shape[0] != n_expected:
            raise ValueError(
                f"Stream '{name}' row count {arr.shape[0]} != expected {n_expected}."
            )
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        out_list.append((arr / np.maximum(norms, 1e-8)).astype(np.float32))
    return out_list, names


def concat_normalized_streams(
    embeddings: Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]],
) -> np.ndarray:
    """L2-normalize each PLM stream independently and concatenate horizontally."""
    streams, _ = normalize_embedding_streams(embeddings)
    if len(streams) == 1:
        return streams[0]
    return np.hstack(streams).astype(np.float32)


# ==============================================================================
# 4. PLMCosineKNN (GPU-Accelerated Exact Multi-PLM Cosine k-NN with OOF Tuning)
# ==============================================================================


class PLMCosineKNN:
    """
    GPU-accelerated exact Cosine k-NN predictor in single- or multi-PLM embedding space.

    Captures remote evolutionary and structural homologs invisible to DIAMOND (`no-hit`
    and `<35%` identity regimes). Supports:
      - Multi-PLM weighted cosine similarity (each stream L2-normalized independently)
      - Leak-free 5-fold cross-validation masking (`ref_folds != query_fold`)
      - Aspect-specific hyperparameter tuning strictly on 5-fold OOF (`top_k`,
        `kernel` in {'power_damped', 'softmax_damped'}, `power`/`temperature`,
        `sim_floor`, `alpha` shrinkage toward Taxonomy Prior)
    """

    def __init__(
        self,
        stream_weights: Optional[Sequence[float]] = None,
        device: Optional[str] = None,
    ) -> None:
        self.stream_weights = list(stream_weights) if stream_weights is not None else None
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.ref_streams_: List[np.ndarray] = []
        self.Y_ref_: Optional[np.ndarray] = None
        self.ref_folds_: Optional[np.ndarray] = None
        self.best_aspect_configs_: Dict[str, Dict[str, Any]] = {}

    def _prepare_weighted_concat(
        self,
        embeddings: Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]],
    ) -> np.ndarray:
        """
        Row-normalize each stream, scale by sqrt(w_m), and concatenate so a single
        dot product `Q @ R.T` yields exact weighted average cosine similarity:
            sim(q, r) = sum_m w_m * cos(q_m, r_m)   with sum_m w_m = 1.
        """
        streams, _ = normalize_embedding_streams(embeddings)
        m = len(streams)
        if self.stream_weights is None:
            w = np.full(m, 1.0 / m, dtype=np.float32)
        else:
            w = np.asarray(self.stream_weights, dtype=np.float32)
            if len(w) != m:
                raise ValueError(f"stream_weights len ({len(w)}) != num streams ({m}).")
            w = w / max(float(w.sum()), 1e-8)

        scaled = [s * float(np.sqrt(wi)) for s, wi in zip(streams, w)]
        return scaled[0] if m == 1 else np.hstack(scaled).astype(np.float32)

    def fit(
        self,
        ref_embeddings: Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]],
        Y_ref: np.ndarray,
        ref_folds: Optional[np.ndarray] = None,
    ) -> "PLMCosineKNN":
        self.ref_mat_ = self._prepare_weighted_concat(ref_embeddings)
        self.Y_ref_ = np.asarray(Y_ref, dtype=np.float32)
        self.ref_folds_ = np.asarray(ref_folds, dtype=np.int32) if ref_folds is not None else None
        return self

    @torch.inference_mode()
    def precompute_topk_neighbors(
        self,
        query_embeddings: Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]],
        query_folds: Optional[np.ndarray] = None,
        max_k: int = 100,
        chunk_size: int = 1024,
        exclude_self_diag: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute exact top-`max_k` cosine neighbors on GPU in chunks.
        When `query_folds` and `self.ref_folds_` are provided, masks out all reference
        proteins belonging to the same fold (`ref_fold == query_fold`) for zero leakage.
        """
        q_mat = self._prepare_weighted_concat(query_embeddings)
        n_q = q_mat.shape[0]
        n_r = self.ref_mat_.shape[0]
        k = min(int(max_k), n_r - 1)

        dev = torch.device(self.device)
        ref_t = torch.from_numpy(self.ref_mat_).to(dev)
        ref_folds_t = (
            torch.from_numpy(self.ref_folds_).to(dev)
            if (self.ref_folds_ is not None and query_folds is not None)
            else None
        )
        q_folds_arr = np.asarray(query_folds, dtype=np.int32) if query_folds is not None else None

        topk_idx = np.empty((n_q, k), dtype=np.int32)
        topk_sim = np.empty((n_q, k), dtype=np.float32)

        for start in range(0, n_q, chunk_size):
            end = min(start + chunk_size, n_q)
            qb = torch.from_numpy(q_mat[start:end]).to(dev)
            sims = qb @ ref_t.T  # (B, N_ref)

            if ref_folds_t is not None and q_folds_arr is not None:
                qf = torch.from_numpy(q_folds_arr[start:end]).to(dev)
                same_fold = qf.unsqueeze(1) == ref_folds_t.unsqueeze(0)
                sims.masked_fill_(same_fold, -1e9)
            elif exclude_self_diag:
                rows = torch.arange(end - start, device=dev)
                cols = torch.arange(start, end, device=dev)
                sims[rows, cols] = -1e9

            vals, idxs = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)
            topk_sim[start:end] = vals.cpu().numpy().astype(np.float32)
            topk_idx[start:end] = idxs.cpu().numpy().astype(np.int32)

        del ref_t
        if ref_folds_t is not None:
            del ref_folds_t
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

        return topk_idx, topk_sim

    @torch.inference_mode()
    def predict_from_neighbors(
        self,
        topk_idx: np.ndarray,
        topk_sim: np.ndarray,
        top_k: int = 40,
        kernel: str = "power_damped",
        power: float = 4.0,
        temperature: float = 20.0,
        sim_floor: float = 0.30,
        alpha: float = 0.5,
        prior_probs: Optional[np.ndarray] = None,
        prior_damping: bool = True,
        col_indices: Optional[Sequence[int]] = None,
        chunk_size: int = 1024,
    ) -> np.ndarray:
        """
        Aggregate neighbor annotations into calibrated GO probabilities using GPU gather.
        Supports:
          - `kernel='power_damped'`: w_i = max(sim_i - sim_floor, 0)^power
          - `kernel='softmax_damped'`: w_i = exp(temperature * (sim_i - max_sim)) * mask(sim_i > sim_floor)
        With Bayesian shrinkage:
            p = (sum_i w_i * Y_i + alpha * prior) / (sum_i w_i + alpha)   if prior_damping
            p = (sum_i w_i * Y_i) / (sum_i w_i + alpha)                   otherwise
        """
        assert self.Y_ref_ is not None
        Y_use = self.Y_ref_[:, col_indices] if col_indices is not None else self.Y_ref_
        n_q = topk_idx.shape[0]
        n_terms = Y_use.shape[1]
        k = min(int(top_k), topk_idx.shape[1])

        dev = torch.device(self.device)
        Y_t = torch.from_numpy(np.ascontiguousarray(Y_use, dtype=np.float32)).to(dev)
        out = np.empty((n_q, n_terms), dtype=np.float32)

        for start in range(0, n_q, chunk_size):
            end = min(start + chunk_size, n_q)
            idx_b = torch.from_numpy(topk_idx[start:end, :k].astype(np.int64)).to(dev)
            sim_b = torch.from_numpy(topk_sim[start:end, :k]).to(dev)

            if kernel == "power_damped":
                w = torch.clamp(sim_b - float(sim_floor), min=0.0).pow(float(power))
            elif kernel == "softmax_damped":
                valid = (sim_b > float(sim_floor)).float()
                max_s = sim_b.max(dim=1, keepdim=True).values
                w = torch.exp(torch.clamp(float(temperature) * (sim_b - max_s), min=-30.0, max=0.0)) * valid
            else:
                raise ValueError(f"Unsupported kernel '{kernel}'.")

            # Gather neighbor targets: (B, k, T)
            # Chunked bmm: (B, 1, k) @ (B, k, T) -> (B, 1, T)
            Y_nb = Y_t[idx_b]  # (B, k, T)
            num = torch.bmm(w.unsqueeze(1), Y_nb).squeeze(1)  # (B, T)
            denom = w.sum(dim=1, keepdim=True)  # (B, 1)

            if prior_probs is not None:
                pr_b = torch.from_numpy(
                    np.ascontiguousarray(prior_probs[start:end], dtype=np.float32)
                ).to(dev)
                if prior_damping and alpha > 0.0:
                    p_b = (num + float(alpha) * pr_b) / (denom + float(alpha)).clamp(min=1e-8)
                else:
                    no_w = denom <= 1e-8
                    p_b = num / (denom + float(alpha)).clamp(min=1e-8)
                    p_b = torch.where(no_w, pr_b, p_b)
            else:
                p_b = num / (denom + float(alpha)).clamp(min=1e-8)

            out[start:end] = torch.clamp(p_b, 0.0, 1.0).cpu().numpy().astype(np.float32)

        del Y_t
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        return out

    def tune_and_predict_per_aspect(
        self,
        oof_idx: np.ndarray,
        oof_sim: np.ndarray,
        val_idx: np.ndarray,
        val_sim: np.ndarray,
        Y_oof: np.ndarray,
        selected_terms: List[str],
        aspect_to_cols: Dict[str, List[int]],
        ia_map: Dict[str, float],
        obo_graph: GOGraph,
        oof_prior: Optional[np.ndarray] = None,
        val_prior: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict[str, Any]]]:
        """
        Tune `PLMCosineKNN` hyperparameters independently per aspect (`P`, `C`, `F`)
        strictly on 5-fold OOF with GO DAG propagation, then generate OOF and Val predictions.
        """
        n_oof, n_terms = Y_oof.shape
        n_val = val_idx.shape[0]
        oof_pred = np.zeros((n_oof, n_terms), dtype=np.float32)
        val_pred = np.zeros((n_val, n_terms), dtype=np.float32)
        best_cfgs: Dict[str, Dict[str, Any]] = {}

        # Compact, high-signal hyperparameter grid
        grid: List[Dict[str, Any]] = []
        for tk in (15, 25, 45, 75):
            for pwr in (4.0, 8.0, 14.0):
                for sf in (0.30, 0.50):
                    for alp in (0.05, 0.20, 0.60):
                        grid.append(
                            {
                                "kernel": "power_damped",
                                "top_k": tk,
                                "power": pwr,
                                "temperature": 20.0,
                                "sim_floor": sf,
                                "alpha": alp,
                                "prior_damping": True,
                            }
                        )
            for temp in (15.0, 25.0, 40.0):
                for alp in (0.1, 0.5, 1.5):
                    grid.append(
                        {
                            "kernel": "softmax_damped",
                            "top_k": tk,
                            "power": 4.0,
                            "temperature": temp,
                            "sim_floor": 0.30,
                            "alpha": alp,
                            "prior_damping": True,
                        }
                    )

        for asp in ("P", "C", "F"):
            cols = aspect_to_cols[asp]
            asp_terms = [selected_terms[i] for i in cols]
            _, asp_desc = build_selected_ancestors(asp_terms, obo_graph)
            w_ia = np.array([ia_map.get(selected_terms[i], 1.0) for i in cols], dtype=np.float32)
            evaluator = _GPUAspectEvaluator(Y_oof[:, cols], w_ia, device=self.device)
            pr_oof = oof_prior[:, cols] if oof_prior is not None else None
            pr_val = val_prior[:, cols] if val_prior is not None else None

            best_sc = -1.0
            best_cfg: Dict[str, Any] = {}
            best_oof_asp: Optional[np.ndarray] = None

            for cfg in grid:
                p_raw = self.predict_from_neighbors(
                    oof_idx,
                    oof_sim,
                    top_k=cfg["top_k"],
                    kernel=cfg["kernel"],
                    power=cfg["power"],
                    temperature=cfg["temperature"],
                    sim_floor=cfg["sim_floor"],
                    alpha=cfg["alpha"],
                    prior_probs=pr_oof,
                    prior_damping=cfg["prior_damping"],
                    col_indices=cols,
                )
                p_prop = propagate_predictions(p_raw, asp_terms, obo_graph, asp_desc)
                sc, thr = evaluator.score_tensor_or_array(p_prop)
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_cfg = {**cfg, "oof_ia_fmax": round(sc, 6), "best_threshold": round(thr, 4)}
                    best_oof_asp = p_prop

            assert best_oof_asp is not None
            oof_pred[:, cols] = best_oof_asp
            val_raw_asp = self.predict_from_neighbors(
                val_idx,
                val_sim,
                top_k=best_cfg["top_k"],
                kernel=best_cfg["kernel"],
                power=best_cfg["power"],
                temperature=best_cfg["temperature"],
                sim_floor=best_cfg["sim_floor"],
                alpha=best_cfg["alpha"],
                prior_probs=pr_val,
                prior_damping=best_cfg["prior_damping"],
                col_indices=cols,
            )
            val_pred[:, cols] = propagate_predictions(val_raw_asp, asp_terms, obo_graph, asp_desc)
            best_cfgs[asp] = best_cfg
            if verbose:
                print(
                    f"  PLMCosineKNN Aspect {asp}: kernel={best_cfg['kernel']}, k={best_cfg['top_k']}, "
                    f"pwr={best_cfg['power']}, temp={best_cfg['temperature']}, floor={best_cfg['sim_floor']}, "
                    f"alpha={best_cfg['alpha']} -> OOF IA-Fmax={best_cfg['oof_ia_fmax']:.6f}"
                )

        # Full cross-aspect GO DAG propagation pass (guarantees 0 violations globally)
        _, full_desc = build_selected_ancestors(selected_terms, obo_graph)
        oof_pred = propagate_predictions(oof_pred, selected_terms, obo_graph, full_desc)
        val_pred = propagate_predictions(val_pred, selected_terms, obo_graph, full_desc)
        self.best_aspect_configs_ = best_cfgs
        return oof_pred, val_pred, best_cfgs
