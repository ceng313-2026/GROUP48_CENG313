"""
DIAMOND sequence homology search, sparse k-NN GO scoring, and homology feature extraction.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse


DIAMOND_OUT_COLS = [
    "qseqid",
    "sseqid",
    "pident",
    "length",
    "evalue",
    "bitscore",
    "qcovhsp",
    "scovhsp",
]

VALID_SENSITIVITIES = {
    "default",
    "fast",
    "mid-sensitive",
    "sensitive",
    "more-sensitive",
    "very-sensitive",
    "ultra-sensitive",
}


def find_diamond_binary(explicit_path: Optional[str | Path] = None) -> Path:
    """
    Locate an executable `diamond` binary in deterministic priority order:
    1. `explicit_path` (if provided)
    2. `shutil.which("diamond")`
    3. `../diamond/diamond` (relative to cwd and repo root)
    4. `./diamond/diamond` (relative to cwd and repo root)
    5. `~/.local/bin/diamond`
    """
    candidates: List[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path).expanduser())

    which_hit = shutil.which("diamond")
    if which_hit:
        candidates.append(Path(which_hit))

    repo_root = Path(__file__).resolve().parent.parent
    workspace_root = repo_root.parent
    cwd = Path.cwd()

    for cand in (
        cwd.parent / "diamond" / "diamond",
        workspace_root / "diamond" / "diamond",
        cwd / "diamond" / "diamond",
        repo_root / "diamond" / "diamond",
        Path.home() / ".local" / "bin" / "diamond",
    ):
        candidates.append(cand)

    seen = set()
    for cand in candidates:
        resolved = cand.resolve() if cand.exists() else cand
        if str(resolved) in seen:
            continue
        seen.add(str(resolved))
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return resolved

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Executable `diamond` binary not found. Checked: {searched}"
    )


def get_diamond_version(diamond_bin: Optional[str | Path] = None) -> str:
    """Return the version string reported by `diamond version`."""
    exe = find_diamond_binary(diamond_bin)
    proc = subprocess.run(
        [str(exe), "version"],
        check=True,
        capture_output=True,
        text=True,
    )
    return (proc.stdout or proc.stderr).strip()


def write_fasta(
    seq_df: pd.DataFrame,
    out_path: str | Path,
    id_col: str = "EntryID",
    seq_col: str = "sequence",
    overwrite: bool = False,
) -> Path:
    """
    Write protein sequences to a clean FASTA file using `>{EntryID}` headers
    so DIAMOND `qseqid`/`sseqid` directly match `EntryID` values.
    """
    out_file = Path(out_path)
    if out_file.exists() and out_file.stat().st_size > 0 and not overwrite:
        return out_file

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        for pid, seq in zip(seq_df[id_col].astype(str), seq_df[seq_col].astype(str)):
            f.write(f">{pid}\n{seq}\n")
    return out_file


def build_diamond_db(
    train_fasta: str | Path,
    db_path: str | Path,
    diamond_bin: Optional[str | Path] = None,
    threads: Optional[int] = None,
    overwrite: bool = False,
) -> Path:
    """
    Build a DIAMOND protein database (`.dmnd`) strictly from the provided training FASTA.
    Skips rebuilding if the cached `.dmnd` file already exists unless `overwrite=True`.
    """
    fasta_file = Path(train_fasta)
    if not fasta_file.exists():
        raise FileNotFoundError(f"Training FASTA not found: {fasta_file}")

    db_file = Path(db_path)
    if db_file.suffix != ".dmnd":
        dmnd_file = db_file.with_suffix(db_file.suffix + ".dmnd")
    else:
        dmnd_file = db_file

    if dmnd_file.exists() and dmnd_file.stat().st_size > 0 and not overwrite:
        return dmnd_file

    dmnd_file.parent.mkdir(parents=True, exist_ok=True)
    exe = find_diamond_binary(diamond_bin)
    n_threads = int(threads) if threads is not None else (os.cpu_count() or 4)

    cmd = [
        str(exe),
        "makedb",
        "--in",
        str(fasta_file),
        "-d",
        str(dmnd_file),
        "--threads",
        str(n_threads),
        "--quiet",
    ]
    subprocess.run(cmd, check=True)
    return dmnd_file


def run_diamond_search(
    query_fasta: str | Path,
    db_path: str | Path,
    out_tsv: str | Path,
    sensitivity: str = "very-sensitive",
    evalue: float = 1e-3,
    max_target_seqs: int = 100,
    threads: Optional[int] = None,
    diamond_bin: Optional[str | Path] = None,
    max_hsps: int = 1,
    overwrite: bool = False,
) -> Tuple[Path, float]:
    """
    Run `diamond blastp` against a pre-built `.dmnd` database and cache the TSV result.

    Output columns: `qseqid sseqid pident length evalue bitscore qcovhsp scovhsp`.
    Returns `(out_tsv_path, elapsed_seconds)`.
    """
    if sensitivity not in VALID_SENSITIVITIES:
        raise ValueError(
            f"Unsupported sensitivity '{sensitivity}'. Choose from {sorted(VALID_SENSITIVITIES)}."
        )

    out_file = Path(out_tsv)
    meta_file = out_file.with_suffix(out_file.suffix + ".meta.json")
    if out_file.exists() and not overwrite:
        cached_sec = 0.0
        if meta_file.exists():
            try:
                cached_sec = float(json.loads(meta_file.read_text(encoding="utf-8")).get("elapsed_seconds", 0.0))
            except Exception:
                cached_sec = 0.0
        return out_file, cached_sec

    out_file.parent.mkdir(parents=True, exist_ok=True)
    exe = find_diamond_binary(diamond_bin)
    n_threads = int(threads) if threads is not None else (os.cpu_count() or 4)

    cmd = [
        str(exe),
        "blastp",
        "-q",
        str(query_fasta),
        "-d",
        str(db_path),
        "-o",
        str(out_file),
        "--outfmt",
        "6",
        *DIAMOND_OUT_COLS,
        "--evalue",
        str(evalue),
        "--max-target-seqs",
        str(max_target_seqs),
        "--max-hsps",
        str(max_hsps),
        "--threads",
        str(n_threads),
        "--quiet",
    ]
    if sensitivity != "default":
        cmd.append(f"--{sensitivity}")

    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    elapsed = time.perf_counter() - t0

    meta = {
        "query_fasta": str(query_fasta),
        "db_path": str(db_path),
        "sensitivity": sensitivity,
        "evalue": evalue,
        "max_target_seqs": max_target_seqs,
        "max_hsps": max_hsps,
        "threads": n_threads,
        "elapsed_seconds": round(elapsed, 4),
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_file, elapsed


def load_diamond_hits(tsv_path: str | Path) -> pd.DataFrame:
    """Load a DIAMOND tabular output file into a typed DataFrame."""
    path = Path(tsv_path)
    if not path.exists():
        raise FileNotFoundError(f"DIAMOND hits file not found: {path}")
    if path.stat().st_size == 0:
        return pd.DataFrame(columns=DIAMOND_OUT_COLS)

    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=DIAMOND_OUT_COLS,
        dtype={
            "qseqid": "string",
            "sseqid": "string",
            "pident": np.float32,
            "length": np.int32,
            "evalue": np.float64,
            "bitscore": np.float32,
            "qcovhsp": np.float32,
            "scovhsp": np.float32,
        },
    )


class DiamondKNNPredictor:
    """
    Sparse, vectorized homology-based GO label transfer from DIAMOND BLASTP hits.

    Supported weighting strategies:
    - `bitscore`: classic DIAMONDScore, sum(w_i * y_ij) / sum(w_i), w_i = bitscore_i
    - `bitscore_damped`: sum(w_i * y_ij) / (sum(w_i) + alpha) to damp overconfidence on weak/single hits
    - `bitscore_pident`: w_i = bitscore_i * (pident_i / 100.0), with optional damping `alpha >= 0`
    - `max_pident`: max_{i: y_ij = 1} (pident_i / 100.0)
    """

    VALID_STRATEGIES = {
        "bitscore",
        "bitscore_damped",
        "bitscore_pident",
        "max_pident",
    }

    def __init__(self) -> None:
        self.train_id_to_idx_: Dict[str, int] = {}
        self.Y_train_csr_: Optional[sparse.csr_matrix] = None
        self.priors_: Optional[np.ndarray] = None
        self.n_terms_: int = 0

    def fit(
        self,
        train_ids: Iterable[str],
        Y_train: np.ndarray | sparse.spmatrix,
    ) -> "DiamondKNNPredictor":
        train_id_list = [str(pid) for pid in train_ids]
        if Y_train.shape[0] != len(train_id_list):
            raise ValueError(
                f"Mismatch between train_ids ({len(train_id_list)}) and Y_train rows ({Y_train.shape[0]})."
            )
        self.train_id_to_idx_ = {pid: idx for idx, pid in enumerate(train_id_list)}
        if sparse.issparse(Y_train):
            self.Y_train_csr_ = Y_train.tocsr().astype(np.float32)
            self.priors_ = np.asarray(self.Y_train_csr_.mean(axis=0)).ravel().astype(np.float32)
        else:
            Y_arr = np.asarray(Y_train, dtype=np.float32)
            self.Y_train_csr_ = sparse.csr_matrix(Y_arr, dtype=np.float32)
            self.priors_ = Y_arr.mean(axis=0).astype(np.float32)
        self.n_terms_ = int(self.Y_train_csr_.shape[1])
        return self

    def prepare_indexed_hits(
        self,
        hits_df: pd.DataFrame,
        query_ids: Iterable[str],
        exclude_self: bool = True,
        query_folds: Optional[np.ndarray] = None,
        train_folds: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Pre-index and deduplicate DIAMOND hits onto `(q_idx, s_idx)` integer arrays
        sorted by `(q_idx, -bitscore)` so repeated hyperparameter sweeps run in milliseconds.
        """
        if self.Y_train_csr_ is None:
            raise RuntimeError("DiamondKNNPredictor must be fitted before scoring.")

        query_list = [str(pid) for pid in query_ids]
        q_to_idx = {pid: idx for idx, pid in enumerate(query_list)}

        if hits_df.empty:
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float32)
            return {
                "n_queries": len(query_list),
                "q_idx": empty_i,
                "s_idx": empty_i,
                "bitscore": empty_f,
                "pident": empty_f,
                "evalue": np.empty(0, dtype=np.float64),
            }

        df = hits_df[["qseqid", "sseqid", "pident", "evalue", "bitscore"]].copy()
        if exclude_self:
            df = df[df["qseqid"] != df["sseqid"]]

        q_mapped = df["qseqid"].map(q_to_idx)
        s_mapped = df["sseqid"].map(self.train_id_to_idx_)
        valid_mask = q_mapped.notna() & s_mapped.notna()
        df = df.loc[valid_mask].copy()
        q_arr = q_mapped.loc[valid_mask].to_numpy(dtype=np.int32)
        s_arr = s_mapped.loc[valid_mask].to_numpy(dtype=np.int32)

        if query_folds is not None and train_folds is not None:
            qf = np.asarray(query_folds)[q_arr]
            sf = np.asarray(train_folds)[s_arr]
            cross_mask = qf != sf
            df = df.iloc[cross_mask]
            q_arr = q_arr[cross_mask]
            s_arr = s_arr[cross_mask]

        if len(q_arr) == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float32)
            return {
                "n_queries": len(query_list),
                "q_idx": empty_i,
                "s_idx": empty_i,
                "bitscore": empty_f,
                "pident": empty_f,
                "evalue": np.empty(0, dtype=np.float64),
            }

        bitscore = df["bitscore"].to_numpy(dtype=np.float32)
        pident = df["pident"].to_numpy(dtype=np.float32)
        evalue = df["evalue"].to_numpy(dtype=np.float64)

        # Sort by (q_idx asc, bitscore desc) for fast deduplication and top-k slicing
        order = np.lexsort((-bitscore, q_arr))
        q_arr = q_arr[order]
        s_arr = s_arr[order]
        bitscore = bitscore[order]
        pident = pident[order]
        evalue = evalue[order]

        # Keep best HSP per (q_idx, s_idx) pair
        n_train = max(len(self.train_id_to_idx_), 1)
        pair_key = q_arr.astype(np.int64) * n_train + s_arr.astype(np.int64)
        _, first_idx = np.unique(pair_key, return_index=True)
        if len(first_idx) < len(pair_key):
            keep_order = np.sort(first_idx)
            q_arr = q_arr[keep_order]
            s_arr = s_arr[keep_order]
            bitscore = bitscore[keep_order]
            pident = pident[keep_order]
            evalue = evalue[keep_order]

        return {
            "n_queries": len(query_list),
            "q_idx": q_arr,
            "s_idx": s_arr,
            "bitscore": bitscore,
            "pident": pident,
            "evalue": evalue,
        }

    def predict_from_indexed(
        self,
        indexed_hits: Dict[str, Any],
        strategy: str = "bitscore_damped",
        alpha: float = 200.0,
        top_k: Optional[int] = 50,
        evalue_max: Optional[float] = 1e-3,
        min_pident: float = 0.0,
        no_hit_fallback: str = "zero",
        prior_scale: float = 1.0,
    ) -> np.ndarray:
        """
        Score queries from pre-indexed hits returned by `prepare_indexed_hits`.

        Args:
            no_hit_fallback: One of `'zero'` or `'prior'` (global training prior).
        """
        if self.Y_train_csr_ is None or self.priors_ is None:
            raise RuntimeError("DiamondKNNPredictor must be fitted before scoring.")
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Choose from {sorted(self.VALID_STRATEGIES)}."
            )
        if no_hit_fallback not in {"zero", "prior"}:
            raise ValueError("no_hit_fallback must be 'zero' or 'prior'.")

        n_queries = int(indexed_hits["n_queries"])
        Y_csr = self.Y_train_csr_
        n_out = self.n_terms_

        q_idx = indexed_hits["q_idx"]
        s_idx = indexed_hits["s_idx"]
        bitscore = indexed_hits["bitscore"]
        pident = indexed_hits["pident"]
        evalue = indexed_hits["evalue"]

        mask = np.ones(len(q_idx), dtype=bool)
        if evalue_max is not None:
            mask &= evalue <= evalue_max
        if min_pident > 0.0:
            mask &= pident >= min_pident

        if not np.all(mask):
            q_idx = q_idx[mask]
            s_idx = s_idx[mask]
            bitscore = bitscore[mask]
            pident = pident[mask]

        # Hits are already sorted by (q_idx asc, bitscore desc); slice top_k per query
        if top_k is not None and len(q_idx) > 0:
            is_new = np.empty(len(q_idx), dtype=bool)
            is_new[0] = True
            is_new[1:] = q_idx[1:] != q_idx[:-1]
            group_starts = np.flatnonzero(is_new)
            group_start_for_each = np.repeat(
                group_starts,
                np.diff(np.append(group_starts, len(q_idx))),
            )
            rank_in_group = np.arange(len(q_idx)) - group_start_for_each
            keep = rank_in_group < top_k
            q_idx = q_idx[keep]
            s_idx = s_idx[keep]
            bitscore = bitscore[keep]
            pident = pident[keep]

        probs = np.zeros((n_queries, n_out), dtype=np.float32)
        if len(q_idx) == 0:
            if no_hit_fallback == "prior":
                probs[:] = np.clip(self.priors_ * float(prior_scale), 0.0, 1.0)
            return probs

        n_train = Y_csr.shape[0]
        if strategy == "max_pident":
            scores = (pident / 100.0).astype(np.float32)
            indptr = Y_csr.indptr
            indices = Y_csr.indices
            counts = indptr[s_idx + 1] - indptr[s_idx]
            has_terms = counts > 0
            if np.any(has_terms):
                q_active = q_idx[has_terms]
                s_active = s_idx[has_terms]
                sc_active = scores[has_terms]
                c_active = counts[has_terms]

                flat_q = np.repeat(q_active, c_active)
                flat_sc = np.repeat(sc_active, c_active)
                flat_t = np.concatenate(
                    [indices[indptr[s] : indptr[s + 1]] for s in s_active]
                )
                np.maximum.at(probs, (flat_q, flat_t), flat_sc)

            has_hit = np.zeros(n_queries, dtype=bool)
            has_hit[q_idx] = True
        else:
            if strategy in {"bitscore", "bitscore_damped"}:
                weights = bitscore.astype(np.float32)
            else:  # bitscore_pident
                weights = (bitscore * (pident / 100.0)).astype(np.float32)

            eff_alpha = 0.0 if strategy == "bitscore" else float(max(alpha, 0.0))

            W = sparse.csr_matrix(
                (weights, (q_idx, s_idx)),
                shape=(n_queries, n_train),
                dtype=np.float32,
            )
            num = (W @ Y_csr).toarray().astype(np.float32)
            denom = np.asarray(W.sum(axis=1)).ravel().astype(np.float32)
            has_hit = denom > 0.0
            if np.any(has_hit):
                probs[has_hit] = num[has_hit] / (denom[has_hit, None] + eff_alpha)

        if no_hit_fallback == "prior":
            no_hit = ~has_hit
            if np.any(no_hit):
                probs[no_hit] = np.clip(self.priors_ * float(prior_scale), 0.0, 1.0)

        np.clip(probs, 0.0, 1.0, out=probs)
        return probs

    def predict_proba(
        self,
        hits_df: pd.DataFrame,
        query_ids: Iterable[str],
        strategy: str = "bitscore_damped",
        alpha: float = 200.0,
        top_k: Optional[int] = 50,
        evalue_max: Optional[float] = 1e-3,
        min_pident: float = 0.0,
        exclude_self: bool = True,
        no_hit_fallback: str = "zero",
        prior_scale: float = 1.0,
        query_folds: Optional[np.ndarray] = None,
        train_folds: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        End-to-end convenience wrapper combining `prepare_indexed_hits` and `predict_from_indexed`.
        """
        indexed = self.prepare_indexed_hits(
            hits_df=hits_df,
            query_ids=query_ids,
            exclude_self=exclude_self,
            query_folds=query_folds,
            train_folds=train_folds,
        )
        return self.predict_from_indexed(
            indexed_hits=indexed,
            strategy=strategy,
            alpha=alpha,
            top_k=top_k,
            evalue_max=evalue_max,
            min_pident=min_pident,
            no_hit_fallback=no_hit_fallback,
            prior_scale=prior_scale,
        )


def extract_homology_features(
    hits_df: pd.DataFrame,
    query_ids: Iterable[str],
    exclude_self: bool = True,
    out_csv: Optional[str | Path] = None,
) -> pd.DataFrame:
    """
    Summarize per-query DIAMOND homology strength for downstream analysis and ensembling.

    Columns: `['EntryID', 'max_pident', 'max_bitscore', 'num_hits', 'mean_top5_bitscore', 'has_hit']`.
    """
    query_list = [str(pid) for pid in query_ids]
    base = pd.DataFrame({"EntryID": query_list})

    if hits_df.empty:
        base["max_pident"] = np.float32(0.0)
        base["max_bitscore"] = np.float32(0.0)
        base["num_hits"] = np.int32(0)
        base["mean_top5_bitscore"] = np.float32(0.0)
        base["has_hit"] = np.int8(0)
    else:
        df = hits_df[["qseqid", "sseqid", "pident", "bitscore"]].copy()
        if exclude_self:
            df = df[df["qseqid"] != df["sseqid"]]

        q_to_idx = {pid: idx for idx, pid in enumerate(query_list)}
        q_mapped = df["qseqid"].map(q_to_idx)
        df = df.loc[q_mapped.notna()].copy()

        # Deduplicate per (query, subject) keeping strongest HSP
        df = df.sort_values(["qseqid", "bitscore"], ascending=[True, False])
        df = df.drop_duplicates(subset=["qseqid", "sseqid"], keep="first")

        agg = df.groupby("qseqid", sort=False).agg(
            max_pident=("pident", "max"),
            max_bitscore=("bitscore", "max"),
            num_hits=("sseqid", "count"),
        )
        top5_df = df.groupby("qseqid", sort=False).head(5)
        mean_top5 = (
            top5_df.groupby("qseqid", sort=False)["bitscore"]
            .mean()
            .rename("mean_top5_bitscore")
        )
        stats = agg.join(mean_top5).reset_index().rename(columns={"qseqid": "EntryID"})

        base = base.merge(stats, on="EntryID", how="left")
        base["max_pident"] = base["max_pident"].fillna(0.0).astype(np.float32)
        base["max_bitscore"] = base["max_bitscore"].fillna(0.0).astype(np.float32)
        base["num_hits"] = base["num_hits"].fillna(0).astype(np.int32)
        base["mean_top5_bitscore"] = base["mean_top5_bitscore"].fillna(0.0).astype(np.float32)
        base["has_hit"] = (base["num_hits"] > 0).astype(np.int8)

    if out_csv is not None:
        out_file = Path(out_csv)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        base.to_csv(out_file, index=False)

    return base
