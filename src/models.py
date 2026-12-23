"""
Baseline and Phase 3 neural / linear multi-label GO models.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class NaiveFrequencyBaseline:
    """
    Model 0 Naive Prior Probability Baseline.
    Assigns the empirical frequency of each GO term in the training set to every protein.
    Serves as the lower bound benchmark required to validate whether sequence features add signal.
    """

    def __init__(self) -> None:
        self.priors_: Optional[np.ndarray] = None

    def fit(self, X: Optional[np.ndarray | sparse.spmatrix], Y: np.ndarray) -> "NaiveFrequencyBaseline":
        self.priors_ = np.mean(Y, axis=0).astype(np.float32)
        return self

    def predict_proba(self, X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        if self.priors_ is None:
            raise RuntimeError("NaiveFrequencyBaseline must be fitted before calling predict_proba.")
        n_samples = X.shape[0]
        return np.tile(self.priors_, (n_samples, 1))


class RidgeMultilabelBaseline:
    """
    Model 1 L2-regularized Ridge Regression
    solved across all top K GO terms, followed by
    min-max/sigmoid probability calibration.
    """

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self.model = Ridge(alpha=alpha, solver="cholesky", random_state=42)
        self.priors_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray | sparse.spmatrix, Y: np.ndarray) -> "RidgeMultilabelBaseline":
        self.priors_ = np.mean(Y, axis=0).astype(np.float32)
        X_dense = X.toarray().astype(np.float32) if sparse.issparse(X) else np.asarray(X, dtype=np.float32)
        self.model.fit(X_dense, Y)
        return self

    def predict_proba(self, X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        X_dense = X.toarray().astype(np.float32) if sparse.issparse(X) else np.asarray(X, dtype=np.float32)
        raw_scores = self.model.predict(X_dense).astype(np.float32)
        return np.clip(raw_scores, 0.0, 1.0)


if TORCH_AVAILABLE:

    class _MLPNet(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 512, dropout: float = 0.3) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.BatchNorm1d(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, output_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


class TorchMLPBaseline:
    """
    Model 2: PyTorch Multi-Layer Perceptron (MLP) Baseline.
    Automatically utilizes cuda device when available,
    or falls back to CPU.
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 12,
        device: Optional[str] = None,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for TorchMLPBaseline.")
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.model_: Optional[_MLPNet] = None
        self.history_: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    @staticmethod
    def _to_dense_float32(X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        if sparse.issparse(X):
            return X.toarray().astype(np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(
        self,
        X_train: np.ndarray | sparse.spmatrix,
        Y_train: np.ndarray,
        X_val: Optional[np.ndarray | sparse.spmatrix] = None,
        Y_val: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> "TorchMLPBaseline":
        torch.manual_seed(42)
        X_tr = self._to_dense_float32(X_train)
        Y_tr = np.asarray(Y_train, dtype=np.float32)

        input_dim = X_tr.shape[1]
        output_dim = Y_tr.shape[1]

        self.model_ = _MLPNet(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self.device)

        dataset = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        self.history_ = {"train_loss": [], "val_loss": []}

        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            running_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * xb.size(0)

            epoch_train_loss = running_loss / len(dataset)
            self.history_["train_loss"].append(epoch_train_loss)

            if X_val is not None and Y_val is not None:
                val_loss = self._eval_loss(X_val, Y_val, criterion)
                self.history_["val_loss"].append(val_loss)
                if verbose and (epoch == 1 or epoch % 3 == 0 or epoch == self.epochs):
                    print(
                        f"[Epoch {epoch:02d}/{self.epochs:02d}] "
                        f"train_loss={epoch_train_loss:.4f} | val_loss={val_loss:.4f} "
                        f"(device={self.device})"
                    )
            elif verbose and (epoch == 1 or epoch % 3 == 0 or epoch == self.epochs):
                print(
                    f"[Epoch {epoch:02d}/{self.epochs:02d}] "
                    f"train_loss={epoch_train_loss:.4f} (device={self.device})"
                )

        return self

    def _eval_loss(
        self,
        X_val: np.ndarray | sparse.spmatrix,
        Y_val: np.ndarray,
        criterion: nn.Module,
    ) -> float:
        assert self.model_ is not None
        self.model_.eval()
        X_v = self._to_dense_float32(X_val)
        Y_v = np.asarray(Y_val, dtype=np.float32)
        ds = TensorDataset(torch.from_numpy(X_v), torch.from_numpy(Y_v))
        loader = DataLoader(ds, batch_size=self.batch_size * 2, shuffle=False)
        total_loss = 0.0
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                logits = self.model_(xb)
                total_loss += criterion(logits, yb).item() * xb.size(0)
        return total_loss / len(ds)

    def predict_proba(self, X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("TorchMLPBaseline must be fitted before calling predict_proba.")
        self.model_.eval()
        X_dense = self._to_dense_float32(X)
        ds = TensorDataset(torch.from_numpy(X_dense))
        loader = DataLoader(ds, batch_size=self.batch_size * 2, shuffle=False)

        preds: List[np.ndarray] = []
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(self.device)
                probs = torch.sigmoid(self.model_(xb)).cpu().numpy()
                preds.append(probs)

        return np.vstack(preds).astype(np.float32)


class FastRidgeMultilabel:
    """
    Fast closed-form L2-regularized multi-output Ridge regression with intercept:
        min_W ||(X - mu_X) W + b - Y||_F^2 + alpha ||W||_F^2

    Solves the (D x D) normal equations via Cholesky factorization (automatically
    using GPU via PyTorch when available, falling back to NumPy/SciPy on CPU).
    """

    def __init__(
        self,
        alpha: float = 100.0,
        device: Optional[str] = None,
    ) -> None:
        self.alpha = float(alpha)
        if device is None:
            self.device = "cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
        else:
            self.device = device
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None
        self.x_mean_: Optional[np.ndarray] = None

    @staticmethod
    def _to_dense_f32(X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        if sparse.issparse(X):
            return X.toarray().astype(np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(
        self,
        X: np.ndarray | sparse.spmatrix,
        Y: np.ndarray,
    ) -> "FastRidgeMultilabel":
        X_arr = self._to_dense_f32(X)
        Y_arr = np.asarray(Y, dtype=np.float32)
        n, d = X_arr.shape

        x_mean = X_arr.mean(axis=0, dtype=np.float64).astype(np.float32)
        y_mean = Y_arr.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.x_mean_ = x_mean

        if TORCH_AVAILABLE and self.device.startswith("cuda"):
            dev = torch.device(self.device)
            # Accumulate Xc^T Xc and Xc^T Yc in chunks on GPU to keep VRAM modest
            XtX = torch.zeros((d, d), dtype=torch.float64, device=dev)
            XtY = torch.zeros((d, Y_arr.shape[1]), dtype=torch.float64, device=dev)
            xm_t = torch.from_numpy(x_mean).to(dev)
            ym_t = torch.from_numpy(y_mean).to(dev)
            chunk = 8192
            with torch.no_grad():
                for start in range(0, n, chunk):
                    end = min(start + chunk, n)
                    xb = torch.from_numpy(X_arr[start:end]).to(dev) - xm_t
                    yb = torch.from_numpy(Y_arr[start:end]).to(dev) - ym_t
                    xb64 = xb.to(torch.float64)
                    yb64 = yb.to(torch.float64)
                    XtX.addmm_(xb64.T, xb64)
                    XtY.addmm_(xb64.T, yb64)
                XtX.diagonal().add_(float(self.alpha))
                L = torch.linalg.cholesky(XtX)
                W = torch.cholesky_solve(XtY, L)
                self.coef_ = W.to(torch.float32).cpu().numpy()
                del XtX, XtY, L, W
            torch.cuda.empty_cache()
        else:
            Xc = X_arr.astype(np.float64) - x_mean.astype(np.float64)
            Yc = Y_arr.astype(np.float64) - y_mean.astype(np.float64)
            XtX = Xc.T @ Xc
            XtX.flat[:: d + 1] += float(self.alpha)
            XtY = Xc.T @ Yc
            W = np.linalg.solve(XtX, XtY)
            self.coef_ = W.astype(np.float32)

        self.intercept_ = y_mean.astype(np.float32)
        return self

    def predict_proba(self, X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None or self.x_mean_ is None:
            raise RuntimeError("FastRidgeMultilabel must be fitted before predict_proba.")
        X_arr = self._to_dense_f32(X)
        preds = (X_arr - self.x_mean_[None, :]) @ self.coef_ + self.intercept_[None, :]
        np.clip(preds, 0.0, 1.0, out=preds)
        return preds.astype(np.float32)


if TORCH_AVAILABLE:

    class _ResidualBlock(nn.Module):
        """Residual block: Linear -> LayerNorm -> GELU -> Dropout -> Linear -> LayerNorm + skip."""

        def __init__(self, dim: int, dropout: float = 0.35) -> None:
            super().__init__()
            self.fc1 = nn.Linear(dim, dim)
            self.ln1 = nn.LayerNorm(dim)
            self.act = nn.GELU()
            self.drop1 = nn.Dropout(dropout)
            self.fc2 = nn.Linear(dim, dim)
            self.ln2 = nn.LayerNorm(dim)
            self.drop2 = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.drop1(self.act(self.ln1(self.fc1(x))))
            h = self.drop2(self.ln2(self.fc2(h)))
            return x + h


    class _ResidualMLPNet(nn.Module):
        """
        Input LayerNorm + Projection -> Residual Blocks -> Separate Aspect Heads (P/C/F)
        or single unified head when `aspect_indices` is None.
        """

        def __init__(
            self,
            input_dim: int,
            output_dim: int,
            hidden_dim: int = 768,
            num_blocks: int = 2,
            dropout: float = 0.35,
            input_dropout: float = 0.15,
            head_dim: int = 384,
            head_dropout: float = 0.25,
            aspect_indices: Optional[Dict[str, List[int]]] = None,
        ) -> None:
            super().__init__()
            self.input_dim = int(input_dim)
            self.output_dim = int(output_dim)

            self.in_norm = nn.LayerNorm(input_dim)
            self.in_drop = nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()
            self.in_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.blocks = nn.ModuleList(
                [_ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
            )

            self.aspect_names_: List[str] = []
            if aspect_indices is not None and len(aspect_indices) > 0:
                self.multi_head = True
                self.aspect_names_ = sorted(aspect_indices.keys())
                self.heads = nn.ModuleDict()
                concat_order: List[int] = []
                for asp in self.aspect_names_:
                    cols = [int(c) for c in aspect_indices[asp]]
                    concat_order.extend(cols)
                    self.heads[asp] = nn.Sequential(
                        nn.Linear(hidden_dim, head_dim),
                        nn.LayerNorm(head_dim),
                        nn.GELU(),
                        nn.Dropout(head_dropout),
                        nn.Linear(head_dim, len(cols)),
                    )
                if len(concat_order) != output_dim:
                    raise ValueError(
                        f"aspect_indices total cols ({len(concat_order)}) != output_dim ({output_dim})."
                    )
                inv_perm = np.empty(output_dim, dtype=np.int64)
                for pos, orig_col in enumerate(concat_order):
                    inv_perm[orig_col] = pos
                self.register_buffer("inv_perm", torch.from_numpy(inv_perm))
                self.single_head = None
            else:
                self.multi_head = False
                self.heads = None
                self.single_head = nn.Linear(hidden_dim, output_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(self.in_drop(self.in_norm(x)))
            for blk in self.blocks:
                h = blk(h)
            if self.multi_head:
                assert self.heads is not None
                out_parts = [self.heads[asp](h) for asp in self.aspect_names_]
                cat = torch.cat(out_parts, dim=1)
                return cat.index_select(1, self.inv_perm)
            assert self.single_head is not None
            return self.single_head(h)


    @torch.no_grad()
    def _torch_eval_fmax_1aspect(
        y_true: torch.Tensor,
        y_prob: torch.Tensor,
        weights: torch.Tensor,
        thresholds: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """Fast exact GPU/CPU F_max sweep for a single ontology aspect."""
        if thresholds is None:
            thresholds = np.linspace(0.01, 0.95, 48)
        w = torch.clamp(weights.to(dtype=torch.float32), min=1e-6)
        wt = y_true.to(dtype=torch.float32) * w[None, :]
        true_per_prot = wt.sum(dim=1, dtype=torch.float64)
        valid_rc = true_per_prot > 0
        has_rc = bool(valid_rc.any().item())
        inv_true = torch.zeros_like(true_per_prot)
        if has_rc:
            inv_true[valid_rc] = 1.0 / true_per_prot[valid_rc]

        best_f = -1.0
        best_t = 0.5
        for t in thresholds:
            pred = (y_prob >= float(t)).to(dtype=torch.float32)
            pred_sum = torch.mv(pred, w).to(dtype=torch.float64)
            tp_sum = (pred * wt).sum(dim=1, dtype=torch.float64)

            valid_pr = pred_sum > 0
            if bool(valid_pr.any().item()):
                pr = float((tp_sum[valid_pr] / pred_sum[valid_pr]).mean().item())
            else:
                pr = 0.0
            if has_rc:
                rc = float((tp_sum[valid_rc] * inv_true[valid_rc]).mean().item())
            else:
                rc = 0.0
            f = (2.0 * pr * rc) / (pr + rc) if (pr + rc) > 0 else 0.0
            if f > best_f:
                best_f = f
                best_t = float(t)
        return best_f, best_t


class ResidualMLPClassifier:
    """
    Deep Residual MLP with:
      - Input LayerNorm + Projection + Residual Blocks (GELU + LayerNorm + Dropout)
      - 3 separate GO aspect heads (P, C, F) with per-aspect early stopping & checkpointing
      - Choice of standard BCE (`loss_type='bce'`) or IA-Weighted BCE (`loss_type='ia_bce'`)
      - ROCm-safe float32 training with explicit NaN/Inf guards and cosine LR schedule.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        num_blocks: int = 2,
        dropout: float = 0.35,
        input_dropout: float = 0.15,
        head_dim: int = 384,
        head_dropout: float = 0.25,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 512,
        epochs: int = 25,
        patience: int = 6,
        loss_type: str = "bce",
        ia_beta: float = 1.0,
        grad_clip: float = 1.0,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for ResidualMLPClassifier.")
        if loss_type not in {"bce", "ia_bce", "ia_norm"}:
            raise ValueError("loss_type must be 'bce', 'ia_bce', or 'ia_norm'.")

        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.dropout = float(dropout)
        self.input_dropout = float(input_dropout)
        self.head_dim = int(head_dim)
        self.head_dropout = float(head_dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.loss_type = loss_type
        self.ia_beta = float(ia_beta)
        self.grad_clip = float(grad_clip)
        self.seed = int(seed)
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_: Optional[_ResidualMLPNet] = None
        self.aspect_indices_: Optional[Dict[str, List[int]]] = None
        self.best_aspect_states_: Dict[str, Dict[str, torch.Tensor]] = {}
        self.best_aspect_epochs_: Dict[str, int] = {}
        self.best_aspect_scores_: Dict[str, float] = {}
        self.history_: Dict[str, Any] = {}

    @staticmethod
    def _to_dense_f32(X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        if sparse.issparse(X):
            return X.toarray().astype(np.float32)
        return np.asarray(X, dtype=np.float32)

    def _build_term_loss_weights(
        self,
        output_dim: int,
        ia_weights: Optional[np.ndarray],
        aspect_indices: Optional[Dict[str, List[int]]],
    ) -> Optional[np.ndarray]:
        if self.loss_type == "bce" or ia_weights is None:
            return None

        ia = np.maximum(np.asarray(ia_weights, dtype=np.float32).ravel(), 0.0)
        if len(ia) != output_dim:
            raise ValueError(f"ia_weights len ({len(ia)}) != output_dim ({output_dim}).")

        w = np.ones(output_dim, dtype=np.float32)
        if self.loss_type == "ia_bce":
            if aspect_indices:
                for cols in aspect_indices.values():
                    sub = ia[cols]
                    max_ia = max(float(sub.max()), 1e-6)
                    raw_w = 1.0 + self.ia_beta * (sub / max_ia)
                    w[cols] = raw_w / max(float(raw_w.mean()), 1e-6)
            else:
                max_ia = max(float(ia.max()), 1e-6)
                raw_w = 1.0 + self.ia_beta * (ia / max_ia)
                w = raw_w / max(float(raw_w.mean()), 1e-6)
        elif self.loss_type == "ia_norm":
            if aspect_indices:
                for cols in aspect_indices.values():
                    sub = ia[cols] + 0.1
                    w[cols] = sub / max(float(sub.mean()), 1e-6)
            else:
                sub = ia + 0.1
                w = sub / max(float(sub.mean()), 1e-6)
        return w.astype(np.float32)

    def _clone_state_cpu(self) -> Dict[str, torch.Tensor]:
        assert self.model_ is not None
        return {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}

    def fit(
        self,
        X_train: np.ndarray | sparse.spmatrix,
        Y_train: np.ndarray,
        X_val: Optional[np.ndarray | sparse.spmatrix] = None,
        Y_val: Optional[np.ndarray] = None,
        aspect_indices: Optional[Dict[str, List[int]]] = None,
        ia_weights: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> "ResidualMLPClassifier":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        X_tr = self._to_dense_f32(X_train)
        Y_tr = np.asarray(Y_train, dtype=np.float32)
        input_dim = X_tr.shape[1]
        output_dim = Y_tr.shape[1]
        self.aspect_indices_ = (
            {k: [int(c) for c in v] for k, v in aspect_indices.items()}
            if aspect_indices is not None
            else None
        )

        self.model_ = _ResidualMLPNet(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
            input_dropout=self.input_dropout,
            head_dim=self.head_dim,
            head_dropout=self.head_dropout,
            aspect_indices=self.aspect_indices_,
        ).to(self.device)

        term_w_np = self._build_term_loss_weights(output_dim, ia_weights, self.aspect_indices_)
        term_w_t = (
            torch.from_numpy(term_w_np).to(self.device).unsqueeze(0)
            if term_w_np is not None
            else None
        )

        # Keep dataset on CPU and pin if CUDA for fast H2D transfer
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
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.epochs,
            eta_min=self.lr * 0.02,
        )

        # Prepare validation tensors if provided
        has_val = X_val is not None and Y_val is not None
        if has_val:
            X_v = self._to_dense_f32(X_val)
            Y_v = np.asarray(Y_val, dtype=np.float32)
            va_ds = TensorDataset(torch.from_numpy(X_v))
            va_loader = DataLoader(
                va_ds,
                batch_size=self.batch_size * 2,
                shuffle=False,
                pin_memory=use_pin,
            )
            Y_v_t = torch.from_numpy(Y_v).to(self.device)
            eval_ia_np = (
                np.maximum(np.asarray(ia_weights, dtype=np.float32).ravel(), 1e-6)
                if ia_weights is not None
                else np.ones(output_dim, dtype=np.float32)
            )
            eval_ia_t = torch.from_numpy(eval_ia_np).to(self.device)

            eval_groups: Dict[str, List[int]] = (
                self.aspect_indices_
                if self.aspect_indices_ is not None
                else {"ALL": list(range(output_dim))}
            )
            self.best_aspect_states_ = {}
            self.best_aspect_epochs_ = {g: 0 for g in eval_groups}
            self.best_aspect_scores_ = {g: -1.0 for g in eval_groups}
            stale_counts = {g: 0 for g in eval_groups}
        else:
            eval_groups = {}
            stale_counts = {}

        self.history_ = {
            "train_loss": [],
            "val_loss": [],
            "val_ia_fmax_mean": [],
            "val_ia_fmax_by_aspect": {g: [] for g in eval_groups},
        }

        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            running_loss = 0.0
            for xb, yb in tr_loader:
                xb = xb.to(self.device, non_blocking=use_pin)
                yb = yb.to(self.device, non_blocking=use_pin)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(xb)
                if term_w_t is not None:
                    loss_mat = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                    loss = (loss_mat * term_w_t).mean()
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, yb)

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite training loss ({loss.item()}) detected at epoch {epoch}."
                    )
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model_.parameters(), self.grad_clip)
                optimizer.step()
                running_loss += float(loss.item()) * xb.size(0)

            scheduler.step()
            ep_tr_loss = running_loss / len(tr_ds)
            self.history_["train_loss"].append(ep_tr_loss)

            if has_val:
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
                if not bool(torch.isfinite(val_probs).all().item()):
                    raise RuntimeError(f"Non-finite validation probabilities at epoch {epoch}.")

                asp_scores: Dict[str, float] = {}
                state_cached: Optional[Dict[str, torch.Tensor]] = None
                for g, cols in eval_groups.items():
                    fmax_g, _ = _torch_eval_fmax_1aspect(
                        Y_v_t[:, cols], val_probs[:, cols], eval_ia_t[cols]
                    )
                    asp_scores[g] = fmax_g
                    self.history_["val_ia_fmax_by_aspect"][g].append(fmax_g)
                    if fmax_g > self.best_aspect_scores_[g] + 1e-5:
                        self.best_aspect_scores_[g] = fmax_g
                        self.best_aspect_epochs_[g] = epoch
                        if state_cached is None:
                            state_cached = self._clone_state_cpu()
                        self.best_aspect_states_[g] = state_cached
                        stale_counts[g] = 0
                    else:
                        stale_counts[g] += 1

                mean_ia = float(np.mean(list(asp_scores.values())))
                self.history_["val_ia_fmax_mean"].append(mean_ia)

                if verbose and (epoch == 1 or epoch % 3 == 0 or epoch == self.epochs or all(v >= self.patience for v in stale_counts.values())):
                    asp_str = " ".join(f"{g}={asp_scores[g]:.4f}" for g in sorted(asp_scores))
                    print(
                        f"  [Ep {epoch:02d}/{self.epochs:02d}] tr_loss={ep_tr_loss:.4f} "
                        f"va_loss={v_loss:.4f} | val_IA-Fmax={mean_ia:.4f} ({asp_str})"
                    )

                if all(v >= self.patience for v in stale_counts.values()):
                    if verbose:
                        best_ep_str = ", ".join(
                            f"{g}@ep{self.best_aspect_epochs_[g]}({self.best_aspect_scores_[g]:.4f})"
                            for g in sorted(eval_groups)
                        )
                        print(f"  Early stopping at epoch {epoch}: best {best_ep_str}")
                    break

                del val_logits, val_probs

        if has_val:
            del Y_v_t, eval_ia_t
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

        return self

    def _predict_single_state(self, X_dense: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        self.model_.eval()
        use_pin = self.device.startswith("cuda")
        ds = TensorDataset(torch.from_numpy(X_dense))
        loader = DataLoader(
            ds,
            batch_size=self.batch_size * 2,
            shuffle=False,
            pin_memory=use_pin,
        )
        preds: List[np.ndarray] = []
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(self.device, non_blocking=use_pin)
                probs = torch.sigmoid(self.model_(xb)).cpu().numpy()
                preds.append(probs)
        out = np.vstack(preds).astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise RuntimeError("Non-finite predictions generated by ResidualMLPClassifier.")
        return out

    def predict_proba(self, X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("ResidualMLPClassifier must be fitted before predict_proba.")

        X_dense = self._to_dense_f32(X)
        if not self.best_aspect_states_:
            return self._predict_single_state(X_dense)

        # Group aspects sharing the same best epoch to avoid redundant forward passes
        epoch_to_aspects: Dict[int, List[str]] = {}
        for g, ep in self.best_aspect_epochs_.items():
            epoch_to_aspects.setdefault(ep, []).append(g)

        eval_groups: Dict[str, List[int]] = (
            self.aspect_indices_
            if self.aspect_indices_ is not None
            else {"ALL": list(range(self.model_.output_dim))}
        )
        out = np.zeros((X_dense.shape[0], self.model_.output_dim), dtype=np.float32)
        for ep, aspects in epoch_to_aspects.items():
            rep_state = self.best_aspect_states_[aspects[0]]
            self.model_.load_state_dict(rep_state)
            full_probs = self._predict_single_state(X_dense)
            for g in aspects:
                cols = eval_groups[g]
                out[:, cols] = full_probs[:, cols]

        return out
