"""
Modular Protein Language Model (PLM) embedding extraction pipeline for CAFA 6.

Supports HuggingFace ESM-2, ProtT5-XL (encoder-only), and Ankh models with:
  - Length-sorted dynamic token-budget batching (maximizes throughput on 16 GB GPUs)
  - Mixed-precision (`bf16` / `fp16`) ROCm/CUDA inference with automatic OOM fallback
  - Sliding-window chunking for long proteins (>1022 aa) preserving N/C-terminal domains
  - Configurable pooling (`mean`, `mean_max`, `last4_mean`)
  - Strict EntryID ordering verification via SHA-256 metadata JSON sidecars

Usage (from GROUP48_CENG313_plm/):
    ../GROUP48_CENG313/.venv/bin/python -m src.embeddings --model esm2_t33_650m --benchmark 1000
    ../GROUP48_CENG313/.venv/bin/python -m src.embeddings --model esm2_t33_650m
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .data import load_train_terms, parse_fasta, resolve_data_paths


PLM_REGISTRY: Dict[str, Dict[str, Any]] = {
    "esm2_t33_650m": {
        "hf_name": "facebook/esm2_t33_650M_UR50D",
        "family": "esm",
        "hidden_size": 1280,
        "default_window_size": 1022,
        "default_stride": 512,
        "default_token_budget": 16384,
        "space_separate": False,
        "replace_rare_aa": False,
    },
    "esm2_t30_150m": {
        "hf_name": "facebook/esm2_t30_150M_UR50D",
        "family": "esm",
        "hidden_size": 640,
        "default_window_size": 1022,
        "default_stride": 512,
        "default_token_budget": 24576,
        "space_separate": False,
        "replace_rare_aa": False,
    },
    "esm2_t12_35m": {
        "hf_name": "facebook/esm2_t12_35M_UR50D",
        "family": "esm",
        "hidden_size": 480,
        "default_window_size": 1022,
        "default_stride": 512,
        "default_token_budget": 32768,
        "space_separate": False,
        "replace_rare_aa": False,
    },
    "prott5_xl": {
        "hf_name": "Rostlab/prot_t5_xl_half_uniref50-enc",
        "family": "t5",
        "hidden_size": 1024,
        "default_window_size": 1022,
        "default_stride": 512,
        "default_token_budget": 12288,
        "space_separate": True,
        "replace_rare_aa": True,
    },
    "ankh_base": {
        "hf_name": "ElnaggarLab/ankh-base",
        "family": "t5",
        "hidden_size": 768,
        "default_window_size": 1022,
        "default_stride": 512,
        "default_token_budget": 16384,
        "space_separate": False,
        "replace_rare_aa": False,
    },
    "ankh_large": {
        "hf_name": "ElnaggarLab/ankh-large",
        "family": "t5",
        "hidden_size": 1536,
        "default_window_size": 1022,
        "default_stride": 512,
        "default_token_budget": 12288,
        "space_separate": False,
        "replace_rare_aa": False,
    },
}

_RARE_AA_RE = re.compile(r"[UZOB]")


def compute_id_list_sha256(protein_ids: Sequence[str]) -> str:
    """Compute a deterministic SHA-256 digest over an ordered sequence of EntryIDs."""
    h = hashlib.sha256()
    for pid in protein_ids:
        h.update(str(pid).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def resolve_default_data_and_ref_dirs(
    repo_root: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """
    Locate CAFA 6 `data/` and reference `outputs/` directories in read-only mode.
    Checks local `repo_root` first, then sibling `../GROUP48_CENG313/` when running
    inside a separate git worktree (e.g. `GROUP48_CENG313_plm`).
    """
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    sibling = root.parent / "GROUP48_CENG313"

    data_candidates = [
        root / "data",
        root / "data" / "cafa-6-protein-function-prediction",
        sibling / "data",
        sibling / "data" / "cafa-6-protein-function-prediction",
    ]
    data_dir = data_candidates[0]
    for cand in data_candidates:
        if (cand / "Train" / "train_sequences.fasta").exists() or (cand / "train_sequences.fasta").exists():
            data_dir = cand
            break

    ref_candidates = [
        root / "outputs",
        sibling / "outputs",
    ]
    ref_outputs_dir = ref_candidates[0]
    for cand in ref_candidates:
        if (cand / "splits" / "holdout_split_seed42.json").exists():
            ref_outputs_dir = cand
            break

    return data_dir, ref_outputs_dir


def slice_sequence_windows(
    seq: str,
    window_size: int = 1022,
    stride: int = 512,
    max_windows: int = 12,
) -> List[str]:
    """
    Split a protein sequence into overlapping windows when `len(seq) > window_size`.

    For ultra-long proteins (e.g. >6,000 aa such as Titin), caps the number of windows
    at `max_windows` while always covering the N-terminal window, C-terminal window,
    and evenly spaced interior windows so terminal sorting signals are never lost.
    """
    L = len(seq)
    if L <= window_size:
        return [seq]

    starts = list(range(0, max(1, L - window_size + 1), stride))
    last_start = L - window_size
    if starts[-1] != last_start:
        starts.append(last_start)

    if max_windows > 0 and len(starts) > max_windows:
        # Always retain start=0 (N-terminus) and start=last_start (C-terminus)
        lin_idx = np.linspace(0, len(starts) - 1, max_windows)
        picked = sorted({int(round(i)) for i in lin_idx})
        starts = [starts[i] for i in picked]

    return [seq[s : s + window_size] for s in starts]


def _resolve_torch_dtype(dtype_name: str, device: str) -> torch.dtype:
    low = dtype_name.lower()
    if not device.startswith("cuda"):
        return torch.float32
    if low == "bf16":
        return torch.bfloat16
    if low == "fp16":
        return torch.float16
    if low == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype '{dtype_name}'. Use 'bf16', 'fp16', or 'fp32'.")


def _preprocess_sequence(seq: str, space_separate: bool, replace_rare_aa: bool) -> str:
    s = seq.strip().upper()
    if replace_rare_aa:
        s = _RARE_AA_RE.sub("X", s)
    if space_separate:
        return " ".join(list(s))
    return s


class PLMEmbeddingExtractor:
    """
    High-throughput, memory-safe PLM embedding extractor for HuggingFace ESM-2,
    ProtT5-XL (encoder), and Ankh models.
    """

    def __init__(
        self,
        model_key: str = "esm2_t33_650m",
        pooling: str = "mean",
        window_size: Optional[int] = None,
        stride: Optional[int] = None,
        max_windows: int = 12,
        max_tokens_per_batch: Optional[int] = None,
        max_batch_size: int = 64,
        dtype: str = "bf16",
        device: Optional[str] = None,
        local_files_only: bool = False,
        cache_dir: Optional[str | Path] = None,
    ) -> None:
        if model_key not in PLM_REGISTRY:
            raise ValueError(
                f"Unknown model_key '{model_key}'. Available: {sorted(PLM_REGISTRY.keys())}"
            )
        if pooling not in {"mean", "mean_max", "last4_mean"}:
            raise ValueError("pooling must be 'mean', 'mean_max', or 'last4_mean'.")

        spec = PLM_REGISTRY[model_key]
        self.model_key = model_key
        self.hf_name: str = spec["hf_name"]
        self.family: str = spec["family"]
        self.hidden_size: int = int(spec["hidden_size"])
        self.space_separate: bool = bool(spec["space_separate"])
        self.replace_rare_aa: bool = bool(spec["replace_rare_aa"])

        self.pooling = pooling
        self.window_size = int(window_size if window_size is not None else spec["default_window_size"])
        self.stride = int(stride if stride is not None else spec["default_stride"])
        self.max_windows = int(max_windows)
        self.max_tokens_per_batch = int(
            max_tokens_per_batch if max_tokens_per_batch is not None else spec["default_token_budget"]
        )
        self.max_batch_size = int(max_batch_size)
        self.dtype_name = dtype
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = _resolve_torch_dtype(dtype, self.device)
        self.local_files_only = bool(local_files_only)
        self.cache_dir = str(cache_dir) if cache_dir is not None else None

        self.tokenizer: Any = None
        self.model: Any = None

    @property
    def output_dim(self) -> int:
        return self.hidden_size * 2 if self.pooling == "mean_max" else self.hidden_size

    def load_model(self) -> "PLMEmbeddingExtractor":
        """Load HuggingFace tokenizer and encoder weights onto the target device."""
        from transformers import AutoModel, AutoTokenizer, T5EncoderModel, T5Tokenizer

        load_kwargs: Dict[str, Any] = {"local_files_only": self.local_files_only}
        if self.cache_dir is not None:
            load_kwargs["cache_dir"] = self.cache_dir

        if self.family == "t5" and "prot_t5" in self.hf_name.lower():
            self.tokenizer = T5Tokenizer.from_pretrained(
                self.hf_name, do_lower_case=False, legacy=False, **load_kwargs
            )
            self.model = T5EncoderModel.from_pretrained(
                self.hf_name, dtype=self.torch_dtype, **load_kwargs
            )
        elif self.family == "t5":
            self.tokenizer = AutoTokenizer.from_pretrained(self.hf_name, **load_kwargs)
            self.model = T5EncoderModel.from_pretrained(
                self.hf_name, dtype=self.torch_dtype, **load_kwargs
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.hf_name, **load_kwargs)
            self.model = AutoModel.from_pretrained(
                self.hf_name,
                dtype=self.torch_dtype,
                add_pooling_layer=False,
                **load_kwargs,
            )

        self.model.eval()
        self.model.to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        return self

    def _build_residue_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return boolean mask of shape `(B, L)` selecting ONLY real amino-acid tokens
        (excluding PAD, CLS/BOS, EOS/SEP tokens).
        """
        mask = attention_mask.to(dtype=torch.bool)
        for tok_id in (
            self.tokenizer.pad_token_id,
            self.tokenizer.cls_token_id,
            self.tokenizer.eos_token_id,
            self.tokenizer.bos_token_id,
            self.tokenizer.sep_token_id,
        ):
            if tok_id is not None:
                mask = mask & (input_ids != int(tok_id))
        return mask

    @torch.inference_mode()
    def _forward_chunk_batch(
        self,
        chunk_texts: List[str],
        compute_max: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Run a single batch of chunk strings through the encoder and return
        `(mean_emb, max_emb)` as float32 NumPy arrays (`max_emb` is None unless
        `pooling == 'mean_max'` or `compute_max=True`).
        """
        assert self.tokenizer is not None and self.model is not None

        enc = self.tokenizer(
            chunk_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.window_size + 2,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(self.device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(self.device, non_blocking=True)

        want_hidden_states = self.pooling == "last4_mean"
        need_max = (self.pooling == "mean_max") if compute_max is None else bool(compute_max)
        use_autocast = self.device.startswith("cuda") and self.torch_dtype in (
            torch.bfloat16,
            torch.float16,
        )

        if use_autocast:
            with torch.amp.autocast(device_type="cuda", dtype=self.torch_dtype):
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=want_hidden_states,
                )
        else:
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=want_hidden_states,
            )

        if want_hidden_states:
            # Average last 4 transformer layers
            hidden = torch.stack(out.hidden_states[-4:], dim=0).float().mean(dim=0)
        else:
            hidden = out.last_hidden_state.float()

        res_mask = self._build_residue_mask(input_ids, attention_mask)
        # Safety fallback if a degenerate sequence has 0 valid residue tokens
        empty_rows = res_mask.sum(dim=1) == 0
        if bool(empty_rows.any().item()):
            res_mask = res_mask | (empty_rows.unsqueeze(1) & attention_mask.bool())

        mask_f = res_mask.unsqueeze(-1).float()
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean_emb = (hidden * mask_f).sum(dim=1) / denom

        max_emb_np: Optional[np.ndarray] = None
        if need_max:
            masked_hidden = hidden.masked_fill(~res_mask.unsqueeze(-1), -1e9)
            max_emb = masked_hidden.max(dim=1).values
            max_emb_np = max_emb.cpu().numpy().astype(np.float32)

        mean_emb_np = mean_emb.cpu().numpy().astype(np.float32)
        return mean_emb_np, max_emb_np

    def _forward_with_oom_fallback(
        self,
        chunk_texts: List[str],
        compute_max: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        try:
            return self._forward_chunk_batch(chunk_texts, compute_max=compute_max)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(chunk_texts) > 1:
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                mid = len(chunk_texts) // 2
                m1, x1 = self._forward_with_oom_fallback(chunk_texts[:mid], compute_max=compute_max)
                m2, x2 = self._forward_with_oom_fallback(chunk_texts[mid:], compute_max=compute_max)
                mean_cat = np.vstack([m1, m2])
                max_cat = np.vstack([x1, x2]) if (x1 is not None and x2 is not None) else None
                return mean_cat, max_cat
            raise

    def extract(
        self,
        sequences: Sequence[str],
        save_dtype: str = "float16",
        show_progress: bool = True,
        return_separate_max: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Extract embeddings for all sequences with length-sorted dynamic token-budget
        batching and overlapping-window aggregation for long proteins.

        Returns:
            embeddings: np.ndarray of shape `(len(sequences), output_dim)` in `save_dtype`
            stats: dict of throughput, chunk counts, and timing metrics
        """
        if self.model is None or self.tokenizer is None:
            self.load_model()

        t_start = time.perf_counter()
        n_proteins = len(sequences)

        # 1. Expand all proteins into sliding windows: (prot_idx, chunk_len, formatted_text)
        chunks: List[Tuple[int, int, str]] = []
        n_long = 0
        for p_idx, seq in enumerate(sequences):
            wins = slice_sequence_windows(
                seq,
                window_size=self.window_size,
                stride=self.stride,
                max_windows=self.max_windows,
            )
            if len(wins) > 1:
                n_long += 1
            for w in wins:
                chunks.append(
                    (
                        p_idx,
                        len(w),
                        _preprocess_sequence(w, self.space_separate, self.replace_rare_aa),
                    )
                )

        # 2. Sort chunks by length descending so padding waste is minimized and
        #    peak VRAM occurs early (fail-fast OOM protection)
        chunks.sort(key=lambda item: item[1], reverse=True)

        # 3. Group chunks into dynamic token-budget batches
        batches: List[List[Tuple[int, int, str]]] = []
        cur_batch: List[Tuple[int, int, str]] = []
        cur_max_len = 0
        for item in chunks:
            tok_len = item[1] + 2
            new_max = max(cur_max_len, tok_len)
            est_tokens = new_max * (len(cur_batch) + 1)
            if cur_batch and (
                est_tokens > self.max_tokens_per_batch or len(cur_batch) >= self.max_batch_size
            ):
                batches.append(cur_batch)
                cur_batch = [item]
                cur_max_len = tok_len
            else:
                cur_batch.append(item)
                cur_max_len = new_max
        if cur_batch:
            batches.append(cur_batch)

        # 4. Accumulate length-weighted mean (and optional element-wise max) per protein
        need_max = (self.pooling == "mean_max") or bool(return_separate_max)
        mean_accum = np.zeros((n_proteins, self.hidden_size), dtype=np.float64)
        len_accum = np.zeros(n_proteins, dtype=np.float64)
        max_accum = (
            np.full((n_proteins, self.hidden_size), -1e9, dtype=np.float32)
            if need_max
            else None
        )

        iterator = tqdm(
            batches,
            desc=f"{self.model_key} ({self.pooling})",
            unit="batch",
            disable=not show_progress,
        )
        total_residues_processed = 0

        for batch in iterator:
            texts = [x[2] for x in batch]
            mean_b, max_b = self._forward_with_oom_fallback(texts, compute_max=need_max)

            if not np.all(np.isfinite(mean_b)):
                mean_b = np.nan_to_num(mean_b, nan=0.0, posinf=0.0, neginf=0.0)
            if max_b is not None and not np.all(np.isfinite(max_b)):
                max_b = np.nan_to_num(max_b, nan=0.0, posinf=0.0, neginf=0.0)

            for i, (p_idx, c_len, _) in enumerate(batch):
                w = float(max(c_len, 1))
                mean_accum[p_idx] += mean_b[i].astype(np.float64) * w
                len_accum[p_idx] += w
                total_residues_processed += c_len
                if max_accum is not None and max_b is not None:
                    np.maximum(max_accum[p_idx], max_b[i], out=max_accum[p_idx])

        mean_final = (mean_accum / np.maximum(len_accum[:, None], 1.0)).astype(np.float32)
        if self.pooling == "mean_max" and max_accum is not None:
            out_f32 = np.hstack([mean_final, max_accum]).astype(np.float32)
        else:
            out_f32 = mean_final

        if not np.all(np.isfinite(out_f32)):
            raise RuntimeError(f"Non-finite values found in extracted {self.model_key} embeddings.")

        out_dtype = np.float16 if save_dtype == "float16" else np.float32
        out_arr = out_f32.astype(out_dtype)
        self.last_max_embeddings_: Optional[np.ndarray] = (
            max_accum.astype(out_dtype) if (return_separate_max and max_accum is not None) else None
        )

        elapsed = time.perf_counter() - t_start
        stats: Dict[str, Any] = {
            "model_key": self.model_key,
            "hf_name": self.hf_name,
            "family": self.family,
            "pooling": self.pooling,
            "n_proteins": int(n_proteins),
            "n_long_proteins_windowed": int(n_long),
            "n_total_chunks": int(len(chunks)),
            "n_batches": int(len(batches)),
            "total_residues_processed": int(total_residues_processed),
            "embedding_dim": int(out_arr.shape[1]),
            "save_dtype": save_dtype,
            "compute_dtype": self.dtype_name,
            "window_size": self.window_size,
            "stride": self.stride,
            "max_windows": self.max_windows,
            "max_tokens_per_batch": self.max_tokens_per_batch,
            "elapsed_seconds": round(elapsed, 2),
            "proteins_per_second": round(n_proteins / max(elapsed, 1e-6), 2),
            "residues_per_second": round(total_residues_processed / max(elapsed, 1e-6), 1),
        }
        return out_arr, stats

    def unload(self) -> None:
        """Release model weights and clear GPU memory."""
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def save_embeddings_with_metadata(
    embeddings: np.ndarray,
    protein_ids: Sequence[str],
    out_path: str | Path,
    stats: Dict[str, Any],
) -> Tuple[Path, Path]:
    """
    Save `(N, D)` embeddings `.npy` alongside a `.meta.json` sidecar containing
    the exact EntryID order SHA-256 digest and extraction hyperparameters.
    """
    npy_path = Path(out_path)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = npy_path.with_suffix(".meta.json")

    id_list = [str(pid) for pid in protein_ids]
    if embeddings.shape[0] != len(id_list):
        raise ValueError(
            f"embeddings rows ({embeddings.shape[0]}) != len(protein_ids) ({len(id_list)})."
        )

    np.save(npy_path, embeddings)
    meta: Dict[str, Any] = {
        **stats,
        "npy_path": str(npy_path),
        "shape": [int(embeddings.shape[0]), int(embeddings.shape[1])],
        "dtype": str(embeddings.dtype),
        "n_ids": len(id_list),
        "id_list_sha256": compute_id_list_sha256(id_list),
        "first_5_ids": id_list[:5],
        "last_5_ids": id_list[-5:],
        "protein_ids": id_list,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npy_path, meta_path


def load_and_verify_embeddings(
    npy_path: str | Path,
    expected_ids: Optional[Sequence[str]] = None,
    as_float32: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load cached `.npy` embeddings and strictly verify SHA-256 ID alignment and finiteness.
    """
    npy_file = Path(npy_path)
    meta_file = npy_file.with_suffix(".meta.json")
    if not npy_file.exists():
        raise FileNotFoundError(f"Embedding file not found: {npy_file}")
    if not meta_file.exists():
        raise FileNotFoundError(f"Embedding metadata sidecar not found: {meta_file}")

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    arr = np.load(npy_file)
    if as_float32 and arr.dtype != np.float32:
        arr = arr.astype(np.float32)

    if arr.ndim != 2 or arr.shape[0] != int(meta["n_ids"]):
        raise ValueError(
            f"Embedding shape {arr.shape} does not match metadata n_ids={meta['n_ids']}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in cached embeddings: {npy_file}")

    if expected_ids is not None:
        exp_list = [str(pid) for pid in expected_ids]
        exp_sha = compute_id_list_sha256(exp_list)
        if exp_sha != meta.get("id_list_sha256"):
            # Re-index if same set in different order, otherwise fail loudly
            saved_ids = meta.get("protein_ids")
            if saved_ids is not None and len(saved_ids) == len(exp_list) and set(saved_ids) == set(exp_list):
                id_to_row = {pid: idx for idx, pid in enumerate(saved_ids)}
                perm = np.array([id_to_row[pid] for pid in exp_list], dtype=np.int64)
                arr = arr[perm]
            else:
                raise ValueError(
                    f"EntryID alignment SHA-256 mismatch for {npy_file}: "
                    f"expected {exp_sha[:12]}..., got {str(meta.get('id_list_sha256'))[:12]}..."
                )

    return arr, meta


def split_embeddings_by_holdout(
    all_embeddings: np.ndarray,
    all_ids: Sequence[str],
    holdout_split: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slice full annotated-dataset embeddings into `(X_train_emb, X_val_emb)` matching
    `holdout_split_seed42.json` with exact EntryID order assertions.
    """
    id_list = [str(pid) for pid in all_ids]
    train_idx = np.asarray(holdout_split["train_idx"], dtype=np.int64)
    val_idx = np.asarray(holdout_split["val_idx"], dtype=np.int64)
    train_ids = [str(pid) for pid in holdout_split["train_ids"]]
    val_ids = [str(pid) for pid in holdout_split["val_ids"]]

    if [id_list[i] for i in train_idx] == train_ids and [id_list[i] for i in val_idx] == val_ids:
        return all_embeddings[train_idx], all_embeddings[val_idx]

    # Fallback: map explicitly by EntryID string
    id_to_row = {pid: idx for idx, pid in enumerate(id_list)}
    tr_rows = np.array([id_to_row[pid] for pid in train_ids], dtype=np.int64)
    va_rows = np.array([id_to_row[pid] for pid in val_ids], dtype=np.int64)
    return all_embeddings[tr_rows], all_embeddings[va_rows]


def load_annotated_train_sequences(
    data_dir: Optional[str | Path] = None,
) -> Tuple[List[str], List[str]]:
    """
    Load the exact 82,404 annotated training proteins in the canonical order used by
    `holdout_split_seed42.json`.
    """
    if data_dir is None:
        data_dir, _ = resolve_default_data_and_ref_dirs()
    paths = resolve_data_paths(data_dir)
    seq_df = parse_fasta(paths["train_fasta"])
    terms_df = load_train_terms(paths["train_terms"])
    annotated_ids = set(terms_df["EntryID"].unique())
    seq_df = seq_df[seq_df["EntryID"].isin(annotated_ids)].reset_index(drop=True)
    return seq_df["EntryID"].astype(str).tolist(), seq_df["sequence"].astype(str).tolist()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract CAFA 6 PLM protein embeddings.")
    parser.add_argument(
        "--model",
        type=str,
        default="esm2_t33_650m",
        choices=sorted(PLM_REGISTRY.keys()),
        help="PLM registry key.",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default="mean",
        choices=["mean", "mean_max", "last4_mean"],
        help="Token pooling strategy.",
    )
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--save-dtype", type=str, default="float16", choices=["float16", "float32"])
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--max-windows", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-batch-size", type=int, default=64)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--hf-cache-dir", type=str, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        help="If >0, benchmark throughput on a length-representative subset of N proteins (no save).",
    )
    parser.add_argument("--also-save-max", action="store_true", help="Also save separate max-pooled .npy in the same GPU pass.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    data_dir, ref_out_dir = resolve_default_data_and_ref_dirs(repo_root)
    if args.data_dir is not None:
        data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir is not None else (repo_root / "outputs" / "embeddings")
    hf_cache = args.hf_cache_dir or os.environ.get("HF_HOME") or str(repo_root / "outputs" / "hf_cache")

    out_name = f"train_all_{args.model}_{args.pooling}.npy"
    out_path = out_dir / out_name

    if args.benchmark <= 0 and out_path.exists() and not args.overwrite:
        print(f"[SKIP] Cached embeddings already exist at {out_path} (pass --overwrite to recompute).")
        return

    ids, seqs = load_annotated_train_sequences(data_dir)
    holdout_path = ref_out_dir / "splits" / "holdout_split_seed42.json"
    if holdout_path.exists():
        holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
        assert len(ids) == int(holdout["n_total"]), (
            f"Expected {holdout['n_total']} annotated proteins, got {len(ids)}."
        )

    if args.benchmark > 0:
        rng = np.random.default_rng(42)
        n_sub = min(args.benchmark, len(seqs))
        sub_idx = rng.choice(len(seqs), size=n_sub, replace=False)
        sub_seqs = [seqs[i] for i in sub_idx]
        extractor = PLMEmbeddingExtractor(
            model_key=args.model,
            pooling=args.pooling,
            window_size=args.window_size,
            stride=args.stride,
            max_windows=args.max_windows,
            max_tokens_per_batch=args.max_tokens,
            max_batch_size=args.max_batch_size,
            dtype=args.dtype,
            local_files_only=args.local_files_only,
            cache_dir=hf_cache,
        )
        t_load = time.perf_counter()
        extractor.load_model()
        load_sec = time.perf_counter() - t_load
        # Warmup 1 short sequence so ROCm/MIOpen kernel compilation is excluded from steady-state rate
        warmup_seq = _preprocess_sequence(
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG",
            extractor.space_separate,
            extractor.replace_rare_aa,
        )
        _ = extractor._forward_chunk_batch([warmup_seq])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        emb, stats = extractor.extract(sub_seqs, save_dtype=args.save_dtype, show_progress=True)
        est_full_min = (len(seqs) / max(stats["proteins_per_second"], 1e-6)) / 60.0
        print(f"\n[BENCHMARK] {args.model} ({args.pooling}, {args.dtype}) | load={load_sec:.1f}s")
        print(json.dumps({**stats, "estimated_full_82k_minutes": round(est_full_min, 2)}, indent=2))
        print(f"Sample emb shape={emb.shape}, dtype={emb.dtype}, norm_mean={float(np.linalg.norm(emb.astype(np.float32), axis=1).mean()):.4f}")
        extractor.unload()
        return

    extractor = PLMEmbeddingExtractor(
        model_key=args.model,
        pooling=args.pooling,
        window_size=args.window_size,
        stride=args.stride,
        max_windows=args.max_windows,
        max_tokens_per_batch=args.max_tokens,
        max_batch_size=args.max_batch_size,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
        cache_dir=hf_cache,
    )
    extractor.load_model()
    emb, stats = extractor.extract(
        seqs,
        save_dtype=args.save_dtype,
        show_progress=True,
        return_separate_max=bool(args.also_save_max and args.pooling != "mean_max"),
    )
    npy_p, meta_p = save_embeddings_with_metadata(emb, ids, out_path, stats)
    if args.also_save_max and extractor.last_max_embeddings_ is not None:
        max_path = out_dir / f"train_all_{args.model}_max.npy"
        max_stats = {**stats, "pooling": "max"}
        max_npy_p, max_meta_p = save_embeddings_with_metadata(
            extractor.last_max_embeddings_, ids, max_path, max_stats
        )
        print(f"Saved {args.model} max embeddings -> {max_npy_p} ({extractor.last_max_embeddings_.shape})")
    extractor.unload()
    print(f"\nSaved {args.model} embeddings -> {npy_p} ({emb.shape}, {emb.dtype})")
    print(f"Saved metadata sidecar        -> {meta_p}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
