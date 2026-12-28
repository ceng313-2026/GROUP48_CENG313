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


def _build_term_loss_weights(
    output_dim: int,
    loss_type: str,
    ia_weights: Optional[np.ndarray],
    aspect_indices: Optional[Dict[str, List[int]]],
    ia_beta: float = 1.0,
) -> Optional[np.ndarray]:
    if loss_type == "bce" or ia_weights is None:
        return None
    ia = np.maximum(np.asarray(ia_weights, dtype=np.float32).ravel(), 0.0)
    w = np.ones(output_dim, dtype=np.float32)
    if loss_type == "ia_bce":
        if aspect_indices:
            for cols in aspect_indices.values():
                sub = ia[cols]
                max_ia = max(float(sub.max()), 1e-6)
                raw = 1.0 + ia_beta * (sub / max_ia)
                w[cols] = raw / max(float(raw.mean()), 1e-6)
        else:
            max_ia = max(float(ia.max()), 1e-6)
            raw = 1.0 + ia_beta * (ia / max_ia)
            w = raw / max(float(raw.mean()), 1e-6)
    elif loss_type == "ia_norm":
        if aspect_indices:
            for cols in aspect_indices.values():
                sub = ia[cols] + 0.1
                w[cols] = sub / max(float(sub.mean()), 1e-6)
        else:
            sub = ia + 0.1
            w = sub / max(float(sub.mean()), 1e-6)
    else:
        raise ValueError(f"Unsupported loss_type '{loss_type}'.")
    return w.astype(np.float32)


class _EMAHelper:
    """Lightweight Exponential Moving Average tracker for PyTorch model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        d = self.decay
        for k, v in msd.items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def cpu_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


# ==============================================================================
# 1. PLMResidualMLP (Pre-Norm Residual Bottleneck MLP with Aspect Heads + Mixup)
# ==============================================================================


class _PreNormResBlock(nn.Module):
    """Pre-Norm Residual FFN with gated SiLU expansion and residual scaling."""

    def __init__(self, dim: int, expansion: float = 1.5, dropout: float = 0.35) -> None:
        super().__init__()
        inner = int(round(dim * expansion))
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, inner * 2)  # SwiGLU split
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(inner, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = F.silu(u) * v
        h = self.drop2(self.fc2(self.drop1(h)))
        return x + h


class _AspectMultiHead(nn.Module):
    """Dedicated aspect-specific prediction heads (`P`, `C`, `F`) reassembled into target order."""

    def __init__(
        self,
        hidden_dim: int,
        output_dim: int,
        head_dim: int = 512,
        head_dropout: float = 0.25,
        aspect_indices: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        self.aspect_names_: List[str] = []
        self.aspect_cols_: Dict[str, List[int]] = {}
        if aspect_indices is not None and len(aspect_indices) > 0:
            self.multi_head = True
            self.aspect_names_ = sorted(aspect_indices.keys())
            self.heads = nn.ModuleDict()
            concat_order: List[int] = []
            for asp in self.aspect_names_:
                cols = [int(c) for c in aspect_indices[asp]]
                self.aspect_cols_[asp] = cols
                concat_order.extend(cols)
                self.heads[asp] = nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, head_dim),
                    nn.LayerNorm(head_dim),
                    nn.SiLU(),
                    nn.Dropout(head_dropout),
                    nn.Linear(head_dim, len(cols)),
                )
            if len(concat_order) != output_dim:
                raise ValueError(
                    f"aspect_indices count ({len(concat_order)}) != output_dim ({output_dim})."
                )
            inv_perm = np.empty(output_dim, dtype=np.int64)
            for pos, orig_col in enumerate(concat_order):
                inv_perm[orig_col] = pos
            self.register_buffer("inv_perm", torch.from_numpy(inv_perm))
            self.single_head = None
        else:
            self.multi_head = False
            self.heads = None
            self.single_head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, output_dim),
            )

    @torch.no_grad()
    def init_prior_bias(self, y_prior: np.ndarray) -> None:
        """Initialize output biases to log-odds of training label priors for instant convergence."""
        p = np.clip(np.asarray(y_prior, dtype=np.float32).ravel(), 1e-4, 1.0 - 1e-4)
        logits = np.log(p / (1.0 - p)).astype(np.float32)
        if self.multi_head and self.heads is not None:
            for asp in self.aspect_names_:
                cols = self.aspect_cols_[asp]
                last_lin = self.heads[asp][-1]
                assert isinstance(last_lin, nn.Linear)
                last_lin.bias.copy_(torch.from_numpy(logits[cols]).to(last_lin.bias.device))
        elif self.single_head is not None:
            last_lin = self.single_head[-1]
            assert isinstance(last_lin, nn.Linear)
            last_lin.bias.copy_(torch.from_numpy(logits).to(last_lin.bias.device))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.multi_head:
            assert self.heads is not None
            parts = [self.heads[asp](h) for asp in self.aspect_names_]
            return torch.cat(parts, dim=1).index_select(1, self.inv_perm)
        assert self.single_head is not None
        return self.single_head(h)


class _PLMResidualNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 1024,
        num_blocks: int = 3,
        expansion: float = 1.5,
        dropout: float = 0.30,
        input_dropout: float = 0.15,
        noise_std: float = 0.04,
        head_dim: int = 512,
        head_dropout: float = 0.25,
        aspect_indices: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        super().__init__()
        self.noise_std = float(noise_std)
        self.in_norm = nn.LayerNorm(input_dim)
        self.in_drop = nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()
        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [_PreNormResBlock(hidden_dim, expansion=expansion, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = _AspectMultiHead(
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            head_dim=head_dim,
            head_dropout=head_dropout,
            aspect_indices=aspect_indices,
        )

    def init_prior_bias(self, y_prior: np.ndarray) -> None:
        self.head.init_prior_bias(y_prior)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply LayerNorm FIRST so features are unit-variance before adding Gaussian noise
        h = self.in_norm(x)
        if self.training and self.noise_std > 0.0:
            h = h + torch.randn_like(h) * self.noise_std
        h = self.in_proj(self.in_drop(h))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class PLMResidualMLP:
    """
    Deep Pre-Norm SwiGLU Residual MLP on PLM embeddings with:
      - Per-stream L2 normalization
      - Embedding Gaussian noise + multi-label Mixup augmentation
      - Cosine LR with linear warmup + Exponential Moving Average (EMA)
      - Per-aspect (`P`, `C`, `F`) early stopping & checkpointing on exact OOF IA-F_max
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_blocks: int = 3,
        expansion: float = 1.5,
        dropout: float = 0.30,
        input_dropout: float = 0.15,
        head_dim: int = 512,
        head_dropout: float = 0.25,
        lr: float = 1.0e-3,
        weight_decay: float = 1.0e-2,
        batch_size: int = 256,
        epochs: int = 26,
        warmup_epochs: int = 1,
        patience: int = 6,
        noise_std: float = 0.04,
        mixup_alpha: float = 0.2,
        mixup_prob: float = 0.25,
        ema_decay: float = 0.98,
        loss_type: str = "bce",
        ia_beta: float = 1.0,
        grad_clip: float = 1.0,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.expansion = float(expansion)
        self.dropout = float(dropout)
        self.input_dropout = float(input_dropout)
        self.head_dim = int(head_dim)
        self.head_dropout = float(head_dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.patience = int(patience)
        self.noise_std = float(noise_std)
        self.mixup_alpha = float(mixup_alpha)
        self.mixup_prob = float(mixup_prob)
        self.ema_decay = float(ema_decay)
        self.loss_type = loss_type
        self.ia_beta = float(ia_beta)
        self.grad_clip = float(grad_clip)
        self.seed = int(seed)
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

        self.model_: Optional[_PLMResidualNet] = None
        self.aspect_indices_: Optional[Dict[str, List[int]]] = None
        self.best_aspect_states_: Dict[str, Dict[str, torch.Tensor]] = {}
        self.best_aspect_epochs_: Dict[str, int] = {}
        self.best_aspect_scores_: Dict[str, float] = {}
        self.history_: Dict[str, Any] = {}

    def _build_network(
        self,
        input_dim: int,
        output_dim: int,
        aspect_indices: Optional[Dict[str, List[int]]],
    ) -> nn.Module:
        return _PLMResidualNet(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            expansion=self.expansion,
            dropout=self.dropout,
            input_dropout=self.input_dropout,
            noise_std=self.noise_std,
            head_dim=self.head_dim,
            head_dropout=self.head_dropout,
            aspect_indices=aspect_indices,
        )

    def fit(
        self,
        X_train: Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]],
        Y_train: np.ndarray,
        X_val: Optional[Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]]] = None,
        Y_val: Optional[np.ndarray] = None,
        aspect_indices: Optional[Dict[str, List[int]]] = None,
        ia_weights: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> "PLMResidualMLP":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        X_tr = concat_normalized_streams(X_train)
        Y_tr = np.asarray(Y_train, dtype=np.float32)
        input_dim = X_tr.shape[1]
        output_dim = Y_tr.shape[1]
        self.aspect_indices_ = (
            {k: [int(c) for c in v] for k, v in aspect_indices.items()}
            if aspect_indices is not None
            else None
        )

        self.model_ = self._build_network(input_dim, output_dim, self.aspect_indices_).to(self.device)
        if hasattr(self.model_, "init_prior_bias"):
            self.model_.init_prior_bias(Y_tr.mean(axis=0))
        ema: Optional[_EMAHelper] = None

        term_w_np = _build_term_loss_weights(
            output_dim, self.loss_type, ia_weights, self.aspect_indices_, self.ia_beta
        )
        term_w_t = (
            torch.from_numpy(term_w_np).to(self.device).unsqueeze(0)
            if term_w_np is not None
            else None
        )

        use_pin = self.device.startswith("cuda")
        tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
        tr_loader = DataLoader(
            tr_ds,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=use_pin,
            drop_last=False,
        )

        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        def _lr_lambda(ep_idx: int) -> float:
            if ep_idx < self.warmup_epochs:
                return float(ep_idx + 1) / float(max(self.warmup_epochs, 1))
            prog = float(ep_idx - self.warmup_epochs) / float(
                max(self.epochs - self.warmup_epochs, 1)
            )
            return 0.02 + 0.98 * 0.5 * (1.0 + float(np.cos(np.pi * min(prog, 1.0))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        has_val = X_val is not None and Y_val is not None
        evaluators: Dict[str, _GPUAspectEvaluator] = {}
        eval_groups: Dict[str, List[int]] = {}
        stale_counts: Dict[str, int] = {}

        if has_val:
            X_v = concat_normalized_streams(X_val)
            Y_v = np.asarray(Y_val, dtype=np.float32)
            va_ds = TensorDataset(torch.from_numpy(X_v))
            va_loader = DataLoader(
                va_ds, batch_size=self.batch_size * 2, shuffle=False, pin_memory=use_pin
            )
            Y_v_t = torch.from_numpy(Y_v).to(self.device)
            eval_ia_np = (
                np.maximum(np.asarray(ia_weights, dtype=np.float32).ravel(), 1e-6)
                if ia_weights is not None
                else np.ones(output_dim, dtype=np.float32)
            )
            eval_groups = (
                self.aspect_indices_
                if self.aspect_indices_ is not None
                else {"ALL": list(range(output_dim))}
            )
            for g, cols in eval_groups.items():
                evaluators[g] = _GPUAspectEvaluator(
                    Y_v[:, cols], eval_ia_np[cols], device=self.device
                )
            self.best_aspect_states_ = {}
            self.best_aspect_epochs_ = {g: 0 for g in eval_groups}
            self.best_aspect_scores_ = {g: -1.0 for g in eval_groups}
            stale_counts = {g: 0 for g in eval_groups}

        self.history_ = {
            "train_loss": [],
            "val_loss": [],
            "val_ia_fmax_mean": [],
            "val_ia_fmax_by_aspect": {g: [] for g in eval_groups},
        }
        rng = np.random.default_rng(self.seed + 1000)

        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            running_loss = 0.0
            for xb, yb in tr_loader:
                xb = xb.to(self.device, non_blocking=use_pin)
                yb = yb.to(self.device, non_blocking=use_pin)

                # Multi-label embedding Mixup (Gaussian noise is applied post-LayerNorm inside model)
                if self.mixup_alpha > 0.0 and self.mixup_prob > 0.0 and rng.random() < self.mixup_prob:
                    lam = float(rng.beta(self.mixup_alpha, self.mixup_alpha))
                    perm = torch.randperm(xb.size(0), device=xb.device)
                    xb = lam * xb + (1.0 - lam) * xb[perm]
                    yb = lam * yb + (1.0 - lam) * yb[perm]

                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(xb)
                if term_w_t is not None:
                    loss = (
                        F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * term_w_t
                    ).mean()
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, yb)

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
                loss.backward()
                if self.grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.model_.parameters(), self.grad_clip)
                optimizer.step()
                if ema is not None:
                    ema.update(self.model_)
                running_loss += float(loss.item()) * xb.size(0)

            scheduler.step()
            # Initialize EMA cleanly after epoch 1 so random epoch-0 weights never pollute shadow
            if self.ema_decay > 0.0 and ema is None and epoch >= 1:
                ema = _EMAHelper(self.model_, decay=self.ema_decay)
            ep_tr_loss = running_loss / len(tr_ds)
            self.history_["train_loss"].append(ep_tr_loss)

            if has_val:
                # Evaluate EMA weights (starting epoch 3) or live weights
                use_ema_eval = ema is not None and epoch >= 3
                backup_sd = None
                if use_ema_eval:
                    backup_sd = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
                    self.model_.load_state_dict(ema.shadow)

                self.model_.eval()
                val_logits_list: List[torch.Tensor] = []
                with torch.no_grad():
                    for (xb,) in va_loader:
                        xb = xb.to(self.device, non_blocking=use_pin)
                        val_logits_list.append(self.model_(xb))
                val_logits = torch.cat(val_logits_list, dim=0)

                if term_w_t is not None:
                    v_loss = float(
                        (
                            F.binary_cross_entropy_with_logits(val_logits, Y_v_t, reduction="none")
                            * term_w_t
                        )
                        .mean()
                        .item()
                    )
                else:
                    v_loss = float(F.binary_cross_entropy_with_logits(val_logits, Y_v_t).item())
                self.history_["val_loss"].append(v_loss)

                val_probs = torch.sigmoid(val_logits)
                asp_scores: Dict[str, float] = {}
                cached_cpu_state: Optional[Dict[str, torch.Tensor]] = None

                for g, cols in eval_groups.items():
                    fmax_g, _ = evaluators[g].score_tensor_or_array(val_probs[:, cols])
                    asp_scores[g] = fmax_g
                    self.history_["val_ia_fmax_by_aspect"][g].append(fmax_g)
                    if fmax_g > self.best_aspect_scores_[g] + 1e-5:
                        self.best_aspect_scores_[g] = fmax_g
                        self.best_aspect_epochs_[g] = epoch
                        if cached_cpu_state is None:
                            cached_cpu_state = (
                                ema.cpu_state_dict()
                                if use_ema_eval and ema is not None
                                else {
                                    k: v.detach().cpu().clone()
                                    for k, v in self.model_.state_dict().items()
                                }
                            )
                        self.best_aspect_states_[g] = cached_cpu_state
                        stale_counts[g] = 0
                    else:
                        stale_counts[g] += 1

                if backup_sd is not None:
                    self.model_.load_state_dict(backup_sd)
                    del backup_sd

                mean_ia = float(np.mean(list(asp_scores.values())))
                self.history_["val_ia_fmax_mean"].append(mean_ia)

                should_stop = all(v >= self.patience for v in stale_counts.values())
                if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == self.epochs or should_stop):
                    asp_str = " ".join(f"{g}={asp_scores[g]:.4f}" for g in sorted(asp_scores))
                    print(
                        f"  [Ep {epoch:02d}/{self.epochs:02d}] tr={ep_tr_loss:.4f} va={v_loss:.4f} "
                        f"| val_IA-Fmax={mean_ia:.4f} ({asp_str})"
                    )
                del val_logits, val_probs
                if should_stop:
                    break

        if has_val:
            del Y_v_t, evaluators
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        return self

    def _predict_single_state(self, X_dense: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        self.model_.eval()
        use_pin = self.device.startswith("cuda")
        ds = TensorDataset(torch.from_numpy(X_dense))
        loader = DataLoader(ds, batch_size=self.batch_size * 2, shuffle=False, pin_memory=use_pin)
        preds: List[np.ndarray] = []
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(self.device, non_blocking=use_pin)
                preds.append(torch.sigmoid(self.model_(xb)).cpu().numpy())
        out = np.vstack(preds).astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise RuntimeError("Non-finite predictions in PLMResidualMLP.")
        return out

    def predict_proba(
        self,
        X: Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]],
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("PLMResidualMLP must be fitted before predict_proba.")
        X_dense = concat_normalized_streams(X)
        if not self.best_aspect_states_:
            return self._predict_single_state(X_dense)

        epoch_to_groups: Dict[int, List[str]] = {}
        for g, ep in self.best_aspect_epochs_.items():
            epoch_to_groups.setdefault(ep, []).append(g)

        out: Optional[np.ndarray] = None
        for ep, groups in epoch_to_groups.items():
            state = self.best_aspect_states_[groups[0]]
            self.model_.load_state_dict({k: v.to(self.device) for k, v in state.items()})
            p_ep = self._predict_single_state(X_dense)
            if out is None:
                out = p_ep.copy()
            if self.aspect_indices_ is not None:
                for g in groups:
                    cols = self.aspect_indices_[g]
                    out[:, cols] = p_ep[:, cols]
            else:
                out = p_ep
        assert out is not None
        return out


# ==============================================================================
# 2. PLMMultiModalFusionNet (Gated Multi-Modal Fusion with Modality Dropout)
# ==============================================================================


class _GatedMultiModalNet(nn.Module):
    """
    Separate projection tower per modality (e.g. ESM-2 mean, ESM-2 max, ProtT5 mean,
    Enriched sequence+taxonomy features, Homology confidence summary) fused via
    learned sample-adaptive sigmoid gates and residual fusion blocks.
    """

    def __init__(
        self,
        modality_dims: List[int],
        output_dim: int,
        tower_dim: int = 384,
        fusion_dim: int = 1024,
        num_blocks: int = 2,
        dropout: float = 0.30,
        modality_dropout: float = 0.15,
        noise_std: float = 0.04,
        head_dim: int = 512,
        head_dropout: float = 0.25,
        aspect_indices: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        super().__init__()
        self.modality_dims = [int(d) for d in modality_dims]
        self.n_modalities = len(self.modality_dims)
        self.tower_dim = int(tower_dim)
        self.modality_dropout = float(modality_dropout)
        self.noise_std = float(noise_std)

        self.in_norms = nn.ModuleList([nn.LayerNorm(d) for d in self.modality_dims])
        self.towers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(0.10),
                    nn.Linear(d, tower_dim),
                    nn.LayerNorm(tower_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout * 0.7),
                )
                for d in self.modality_dims
            ]
        )

        cat_dim = tower_dim * self.n_modalities
        # Per-sample, per-modality adaptive gating vector
        self.gate_net = nn.Sequential(
            nn.LayerNorm(cat_dim),
            nn.Linear(cat_dim, self.n_modalities * tower_dim),
            nn.Sigmoid(),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(cat_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [_PreNormResBlock(fusion_dim, expansion=1.5, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = _AspectMultiHead(
            hidden_dim=fusion_dim,
            output_dim=output_dim,
            head_dim=head_dim,
            head_dropout=head_dropout,
            aspect_indices=aspect_indices,
        )

    def init_prior_bias(self, y_prior: np.ndarray) -> None:
        self.head.init_prior_bias(y_prior)

    def forward(self, x_concat: torch.Tensor) -> torch.Tensor:
        chunks = torch.split(x_concat, self.modality_dims, dim=1)
        h_list = []
        for norm, tower, c in zip(self.in_norms, self.towers, chunks):
            cn = norm(c)
            if self.training and self.noise_std > 0.0:
                cn = cn + torch.randn_like(cn) * self.noise_std
            h_list.append(tower(cn))

        # Modality dropout on auxiliary (non-primary) modalities during training so
        # the fusion model remains robust when sequence/homology cues are weak
        if self.training and self.modality_dropout > 0.0 and self.n_modalities > 1:
            bsz = x_concat.size(0)
            for m_idx in range(1, self.n_modalities):
                keep = (
                    torch.rand((bsz, 1), device=x_concat.device) >= self.modality_dropout
                ).float()
                h_list[m_idx] = h_list[m_idx] * (keep / max(1.0 - self.modality_dropout, 0.2))

        h_cat = torch.cat(h_list, dim=1)
        gates = self.gate_net(h_cat)
        h_gated = h_cat * (2.0 * gates)  # centered around 1.0 at init
        h = self.fusion_proj(h_gated)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class PLMMultiModalFusionNet(PLMResidualMLP):
    """
    Gated Multi-Modal Fusion Network combining multiple PLM streams + enriched
    biological sequence/taxonomy features (+ optional leak-free homology summary).
    """

    def __init__(
        self,
        modality_dims: Sequence[int],
        tower_dim: int = 384,
        fusion_dim: int = 1024,
        num_blocks: int = 2,
        dropout: float = 0.30,
        modality_dropout: float = 0.15,
        head_dim: int = 512,
        head_dropout: float = 0.25,
        lr: float = 1.0e-3,
        weight_decay: float = 1.0e-2,
        batch_size: int = 256,
        epochs: int = 26,
        warmup_epochs: int = 1,
        patience: int = 6,
        noise_std: float = 0.04,
        mixup_alpha: float = 0.2,
        mixup_prob: float = 0.25,
        ema_decay: float = 0.98,
        loss_type: str = "bce",
        ia_beta: float = 1.0,
        grad_clip: float = 1.0,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(
            hidden_dim=fusion_dim,
            num_blocks=num_blocks,
            dropout=dropout,
            input_dropout=0.0,
            head_dim=head_dim,
            head_dropout=head_dropout,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            warmup_epochs=warmup_epochs,
            patience=patience,
            noise_std=noise_std,
            mixup_alpha=mixup_alpha,
            mixup_prob=mixup_prob,
            ema_decay=ema_decay,
            loss_type=loss_type,
            ia_beta=ia_beta,
            grad_clip=grad_clip,
            seed=seed,
            device=device,
        )
        self.modality_dims = [int(d) for d in modality_dims]
        self.tower_dim = int(tower_dim)
        self.modality_dropout = float(modality_dropout)

    def _build_network(
        self,
        input_dim: int,
        output_dim: int,
        aspect_indices: Optional[Dict[str, List[int]]],
    ) -> nn.Module:
        if sum(self.modality_dims) != input_dim:
            raise ValueError(
                f"sum(modality_dims)={sum(self.modality_dims)} != input_dim={input_dim}."
            )
        return _GatedMultiModalNet(
            modality_dims=self.modality_dims,
            output_dim=output_dim,
            tower_dim=self.tower_dim,
            fusion_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
            modality_dropout=self.modality_dropout,
            noise_std=self.noise_std,
            head_dim=self.head_dim,
            head_dropout=self.head_dropout,
            aspect_indices=aspect_indices,
        )

    @staticmethod
    def pack_modalities(modalities: Sequence[np.ndarray]) -> Tuple[np.ndarray, List[int]]:
        """
        Pack already-prepared modality feature blocks (PLM streams should be L2-normalized,
        tabular/sequence blocks already standardized inside the CV fold) into one matrix.
        """
        blocks = [np.asarray(m, dtype=np.float32) for m in modalities]
        dims = [int(b.shape[1]) for b in blocks]
        packed = np.hstack(blocks).astype(np.float32)
        if not np.all(np.isfinite(packed)):
            packed = np.nan_to_num(packed, nan=0.0, posinf=0.0, neginf=0.0)
        return packed, dims

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        Y_val: Optional[np.ndarray] = None,
        aspect_indices: Optional[Dict[str, List[int]]] = None,
        ia_weights: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> "PLMMultiModalFusionNet":
        # Preserve pre-scaled modality blocks without re-L2-normalizing the whole concat
        X_tr = np.asarray(X_train, dtype=np.float32)
        X_v = np.asarray(X_val, dtype=np.float32) if X_val is not None else None
        return self._fit_prepacked(X_tr, Y_train, X_v, Y_val, aspect_indices, ia_weights, verbose)

    def _fit_prepacked(
        self,
        X_tr: np.ndarray,
        Y_train: np.ndarray,
        X_v: Optional[np.ndarray],
        Y_val: Optional[np.ndarray],
        aspect_indices: Optional[Dict[str, List[int]]],
        ia_weights: Optional[np.ndarray],
        verbose: bool,
    ) -> "PLMMultiModalFusionNet":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        Y_tr = np.asarray(Y_train, dtype=np.float32)
        input_dim = X_tr.shape[1]
        output_dim = Y_tr.shape[1]
        self.aspect_indices_ = (
            {k: [int(c) for c in v] for k, v in aspect_indices.items()}
            if aspect_indices is not None
            else None
        )

        self.model_ = self._build_network(input_dim, output_dim, self.aspect_indices_).to(self.device)
        if hasattr(self.model_, "init_prior_bias"):
            self.model_.init_prior_bias(Y_tr.mean(axis=0))
        ema: Optional[_EMAHelper] = None

        term_w_np = _build_term_loss_weights(
            output_dim, self.loss_type, ia_weights, self.aspect_indices_, self.ia_beta
        )
        term_w_t = (
            torch.from_numpy(term_w_np).to(self.device).unsqueeze(0)
            if term_w_np is not None
            else None
        )

        use_pin = self.device.startswith("cuda")
        tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
        tr_loader = DataLoader(
            tr_ds, batch_size=self.batch_size, shuffle=True, pin_memory=use_pin, drop_last=False
        )
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        def _lr_lambda(ep_idx: int) -> float:
            if ep_idx < self.warmup_epochs:
                return float(ep_idx + 1) / float(max(self.warmup_epochs, 1))
            prog = float(ep_idx - self.warmup_epochs) / float(
                max(self.epochs - self.warmup_epochs, 1)
            )
            return 0.02 + 0.98 * 0.5 * (1.0 + float(np.cos(np.pi * min(prog, 1.0))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        has_val = X_v is not None and Y_val is not None
        evaluators: Dict[str, _GPUAspectEvaluator] = {}
        eval_groups: Dict[str, List[int]] = {}
        stale_counts: Dict[str, int] = {}

        if has_val:
            assert X_v is not None and Y_val is not None
            Y_v = np.asarray(Y_val, dtype=np.float32)
            va_ds = TensorDataset(torch.from_numpy(X_v))
            va_loader = DataLoader(
                va_ds, batch_size=self.batch_size * 2, shuffle=False, pin_memory=use_pin
            )
            Y_v_t = torch.from_numpy(Y_v).to(self.device)
            eval_ia_np = (
                np.maximum(np.asarray(ia_weights, dtype=np.float32).ravel(), 1e-6)
                if ia_weights is not None
                else np.ones(output_dim, dtype=np.float32)
            )
            eval_groups = (
                self.aspect_indices_
                if self.aspect_indices_ is not None
                else {"ALL": list(range(output_dim))}
            )
            for g, cols in eval_groups.items():
                evaluators[g] = _GPUAspectEvaluator(
                    Y_v[:, cols], eval_ia_np[cols], device=self.device
                )
            self.best_aspect_states_ = {}
            self.best_aspect_epochs_ = {g: 0 for g in eval_groups}
            self.best_aspect_scores_ = {g: -1.0 for g in eval_groups}
            stale_counts = {g: 0 for g in eval_groups}

        self.history_ = {
            "train_loss": [],
            "val_loss": [],
            "val_ia_fmax_mean": [],
            "val_ia_fmax_by_aspect": {g: [] for g in eval_groups},
        }
        rng = np.random.default_rng(self.seed + 2000)

        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            running_loss = 0.0
            for xb, yb in tr_loader:
                xb = xb.to(self.device, non_blocking=use_pin)
                yb = yb.to(self.device, non_blocking=use_pin)
                if self.mixup_alpha > 0.0 and self.mixup_prob > 0.0 and rng.random() < self.mixup_prob:
                    lam = float(rng.beta(self.mixup_alpha, self.mixup_alpha))
                    perm = torch.randperm(xb.size(0), device=xb.device)
                    xb = lam * xb + (1.0 - lam) * xb[perm]
                    yb = lam * yb + (1.0 - lam) * yb[perm]

                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(xb)
                if term_w_t is not None:
                    loss = (
                        F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * term_w_t
                    ).mean()
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, yb)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
                loss.backward()
                if self.grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.model_.parameters(), self.grad_clip)
                optimizer.step()
                if ema is not None:
                    ema.update(self.model_)
                running_loss += float(loss.item()) * xb.size(0)

            scheduler.step()
            if self.ema_decay > 0.0 and ema is None and epoch >= 1:
                ema = _EMAHelper(self.model_, decay=self.ema_decay)
            ep_tr_loss = running_loss / len(tr_ds)
            self.history_["train_loss"].append(ep_tr_loss)

            if has_val:
                use_ema_eval = ema is not None and epoch >= 3
                backup_sd = None
                if use_ema_eval:
                    backup_sd = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
                    self.model_.load_state_dict(ema.shadow)

                self.model_.eval()
                val_logits_list: List[torch.Tensor] = []
                with torch.no_grad():
                    for (xb,) in va_loader:
                        xb = xb.to(self.device, non_blocking=use_pin)
                        val_logits_list.append(self.model_(xb))
                val_logits = torch.cat(val_logits_list, dim=0)
                if term_w_t is not None:
                    v_loss = float(
                        (
                            F.binary_cross_entropy_with_logits(val_logits, Y_v_t, reduction="none")
                            * term_w_t
                        )
                        .mean()
                        .item()
                    )
                else:
                    v_loss = float(F.binary_cross_entropy_with_logits(val_logits, Y_v_t).item())
                self.history_["val_loss"].append(v_loss)
                val_probs = torch.sigmoid(val_logits)

                asp_scores: Dict[str, float] = {}
                cached_cpu_state: Optional[Dict[str, torch.Tensor]] = None
                for g, cols in eval_groups.items():
                    fmax_g, _ = evaluators[g].score_tensor_or_array(val_probs[:, cols])
                    asp_scores[g] = fmax_g
                    self.history_["val_ia_fmax_by_aspect"][g].append(fmax_g)
                    if fmax_g > self.best_aspect_scores_[g] + 1e-5:
                        self.best_aspect_scores_[g] = fmax_g
                        self.best_aspect_epochs_[g] = epoch
                        if cached_cpu_state is None:
                            cached_cpu_state = (
                                ema.cpu_state_dict()
                                if use_ema_eval and ema is not None
                                else {
                                    k: v.detach().cpu().clone()
                                    for k, v in self.model_.state_dict().items()
                                }
                            )
                        self.best_aspect_states_[g] = cached_cpu_state
                        stale_counts[g] = 0
                    else:
                        stale_counts[g] += 1

                if backup_sd is not None:
                    self.model_.load_state_dict(backup_sd)
                    del backup_sd

                mean_ia = float(np.mean(list(asp_scores.values())))
                self.history_["val_ia_fmax_mean"].append(mean_ia)
                should_stop = all(v >= self.patience for v in stale_counts.values())
                if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == self.epochs or should_stop):
                    asp_str = " ".join(f"{g}={asp_scores[g]:.4f}" for g in sorted(asp_scores))
                    print(
                        f"  [Ep {epoch:02d}/{self.epochs:02d}] tr={ep_tr_loss:.4f} va={v_loss:.4f} "
                        f"| val_IA-Fmax={mean_ia:.4f} ({asp_str})"
                    )
                del val_logits, val_probs
                if should_stop:
                    break

        if has_val:
            del Y_v_t, evaluators
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("PLMMultiModalFusionNet must be fitted before predict_proba.")
        X_dense = np.asarray(X, dtype=np.float32)
        if not self.best_aspect_states_:
            return self._predict_single_state(X_dense)

        epoch_to_groups: Dict[int, List[str]] = {}
        for g, ep in self.best_aspect_epochs_.items():
            epoch_to_groups.setdefault(ep, []).append(g)

        out: Optional[np.ndarray] = None
        for ep, groups in epoch_to_groups.items():
            state = self.best_aspect_states_[groups[0]]
            self.model_.load_state_dict({k: v.to(self.device) for k, v in state.items()})
            p_ep = self._predict_single_state(X_dense)
            if out is None:
                out = p_ep.copy()
            if self.aspect_indices_ is not None:
                for g in groups:
                    cols = self.aspect_indices_[g]
                    out[:, cols] = p_ep[:, cols]
            else:
                out = p_ep
        assert out is not None
        return out


# ==============================================================================
# 3. PLMLabelGraphMLP (GO-DAG Hierarchy-Aware Label-Refinement MLP)
# ==============================================================================


def build_normalized_go_adjacency(
    selected_terms: List[str],
    obo_graph: GOGraph,
) -> np.ndarray:
    """
    Build a row-normalized bidirectional adjacency matrix `(K, K)` over `selected_terms`
    encoding direct + transitive parent-child GO DAG relationships (without self-loops)
    for differentiable logit-space label graph refinement.
    """
    anc_map, _ = build_selected_ancestors(selected_terms, obo_graph)
    k = len(selected_terms)
    adj = np.zeros((k, k), dtype=np.float32)
    for child_idx, anc_indices in anc_map.items():
        for anc_idx in anc_indices:
            adj[child_idx, anc_idx] = 1.0
            adj[anc_idx, child_idx] = 1.0
    deg = adj.sum(axis=1, keepdims=True)
    deg = np.maximum(deg, 1.0)
    return (adj / deg).astype(np.float32)


class _LabelGraphMLPNet(nn.Module):
    """
    Backbone MLP + GO-DAG gated residual message passing in logit space:
        z_refined = z_0 + sigmoid(gate) * (z_0 @ A_go^T) + low_rank_cooc(z_0)
    Allows child/parent GO predictions to mutually calibrate before True-Path propagation.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        go_adj: np.ndarray,
        hidden_dim: int = 1024,
        num_blocks: int = 2,
        dropout: float = 0.30,
        input_dropout: float = 0.15,
        noise_std: float = 0.04,
        cooc_rank: int = 128,
        aspect_indices: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        super().__init__()
        self.noise_std = float(noise_std)
        self.in_norm = nn.LayerNorm(input_dim)
        self.in_drop = nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()
        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.Dropout(dropout),
                )
                for _ in range(num_blocks)
            ]
        )
        self.base_head = _AspectMultiHead(
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            head_dim=512,
            head_dropout=0.25,
            aspect_indices=aspect_indices,
        )
        self.register_buffer("go_adj_t", torch.from_numpy(go_adj.T.copy()))
        # Per-term learnable gate initialized very small so prior-initialized logits start clean
        self.dag_gate = nn.Parameter(torch.full((1, output_dim), -3.5))
        self.cooc_down = nn.Linear(output_dim, cooc_rank, bias=False)
        self.cooc_up = nn.Linear(cooc_rank, output_dim, bias=False)
        self.cooc_scale = nn.Parameter(torch.tensor(0.05))

    def init_prior_bias(self, y_prior: np.ndarray) -> None:
        self.base_head.init_prior_bias(y_prior)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(x)
        if self.training and self.noise_std > 0.0:
            h = h + torch.randn_like(h) * self.noise_std
        h = self.in_proj(self.in_drop(h))
        for blk in self.blocks:
            h = h + blk(h)
        z0 = self.base_head(h)
        dag_msg = z0 @ self.go_adj_t
        cooc_msg = self.cooc_up(F.gelu(self.cooc_down(z0)))
        return z0 + torch.sigmoid(self.dag_gate) * dag_msg + self.cooc_scale * cooc_msg


class PLMLabelGraphMLP(PLMResidualMLP):
    """
    GO-DAG Hierarchy-Aware Label-Refinement MLP on PLM embeddings.
    Combines GELU residual backbone, GO-DAG adjacency message passing, low-rank
    label co-occurrence refinement, and optional IA-weighted BCE loss.
    """

    def __init__(
        self,
        go_adj: np.ndarray,
        hidden_dim: int = 1024,
        num_blocks: int = 2,
        dropout: float = 0.30,
        input_dropout: float = 0.15,
        cooc_rank: int = 128,
        lr: float = 1.0e-3,
        weight_decay: float = 1.0e-2,
        batch_size: int = 256,
        epochs: int = 26,
        warmup_epochs: int = 1,
        patience: int = 6,
        noise_std: float = 0.04,
        mixup_alpha: float = 0.2,
        mixup_prob: float = 0.25,
        ema_decay: float = 0.98,
        loss_type: str = "ia_bce",
        ia_beta: float = 1.0,
        grad_clip: float = 1.0,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            dropout=dropout,
            input_dropout=input_dropout,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            warmup_epochs=warmup_epochs,
            patience=patience,
            noise_std=noise_std,
            mixup_alpha=mixup_alpha,
            mixup_prob=mixup_prob,
            ema_decay=ema_decay,
            loss_type=loss_type,
            ia_beta=ia_beta,
            grad_clip=grad_clip,
            seed=seed,
            device=device,
        )
        self.go_adj = np.asarray(go_adj, dtype=np.float32)
        self.cooc_rank = int(cooc_rank)

    def _build_network(
        self,
        input_dim: int,
        output_dim: int,
        aspect_indices: Optional[Dict[str, List[int]]],
    ) -> nn.Module:
        return _LabelGraphMLPNet(
            input_dim=input_dim,
            output_dim=output_dim,
            go_adj=self.go_adj,
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
            input_dropout=self.input_dropout,
            noise_std=self.noise_std,
            cooc_rank=self.cooc_rank,
            aspect_indices=aspect_indices,
        )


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
