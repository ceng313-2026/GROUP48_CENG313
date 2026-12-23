"""
Enriched protein sequence, physicochemical, terminal, k-mer TF-IDF, taxonomy,
and plug-and-play PLM embedding feature extraction.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from .data import AMINO_ACIDS


# Kyte-Doolittle hydropathy scale (1982)
KYTE_DOOLITTLE: Dict[str, float] = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Approximate net side-chain charge at pH 7.0
CHARGE_PH7: Dict[str, float] = {
    "K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0,
}

# Average residue molecular weights (Da, water-subtracted)
RESIDUE_MW: Dict[str, float] = {
    "A": 71.08, "C": 103.14, "D": 115.09, "E": 129.12, "F": 147.18,
    "G": 57.05, "H": 137.14, "I": 113.16, "K": 128.17, "L": 113.16,
    "M": 131.20, "N": 114.10, "P": 97.12, "Q": 128.13, "R": 156.19,
    "S": 87.08, "T": 101.11, "V": 99.13, "W": 186.21, "Y": 163.18,
}

# Build fast ASCII (0..127) lookup tables for vectorized per-sequence extraction
_AA_IDX_LUT = np.full(128, 20, dtype=np.int32)  # 0..19 canonical, 20 non-canonical
for _i, _aa in enumerate(AMINO_ACIDS):
    _AA_IDX_LUT[ord(_aa)] = _i

_KD_LUT = np.zeros(128, dtype=np.float32)
for _aa, _val in KYTE_DOOLITTLE.items():
    _KD_LUT[ord(_aa)] = _val

_CHG_LUT = np.zeros(128, dtype=np.float32)
for _aa, _val in CHARGE_PH7.items():
    _CHG_LUT[ord(_aa)] = _val

_MW_LUT = np.full(128, 110.0, dtype=np.float32)
for _aa, _val in RESIDUE_MW.items():
    _MW_LUT[ord(_aa)] = _val

# Index groups in canonical 0..19 order (ACDEFGHIKLMNPQRSTVWY)
_IDX_AROMATIC = [AMINO_ACIDS.index(a) for a in "FWY"]
_IDX_POLAR = [AMINO_ACIDS.index(a) for a in "STNQYC"]
_IDX_ALIPHATIC = [AMINO_ACIDS.index(a) for a in "AVIL"]
_IDX_HYDROPHOBIC = [AMINO_ACIDS.index(a) for a in "AVILMFWP"]
_IDX_POS = [AMINO_ACIDS.index(a) for a in "KRH"]
_IDX_BASIC = [AMINO_ACIDS.index(a) for a in "KR"]
_IDX_NEG = [AMINO_ACIDS.index(a) for a in "DE"]
_IDX_CHARGED = [AMINO_ACIDS.index(a) for a in "DEKRH"]
_IDX_TINY = [AMINO_ACIDS.index(a) for a in "AGSC"]
_IDX_SMALL = [AMINO_ACIDS.index(a) for a in "AGSCDNPTV"]
_IDX_PRO = AMINO_ACIDS.index("P")
_IDX_CYS = AMINO_ACIDS.index("C")

_INV_LOG2_20 = 1.0 / np.log2(20.0)


def _sliding_window_stats(
    vals: np.ndarray,
    window: int,
    tm_threshold: float = 1.6,
) -> Tuple[float, float, float, float]:
    """
    Compute (max_win_mean, min_win_mean, frac_above_thr, log1p_count_above_thr)
    for a 1D float32 array in O(L) via cumulative sums.
    """
    L = len(vals)
    if L == 0:
        return 0.0, 0.0, 0.0, 0.0
    if L <= window:
        m = float(vals.mean())
        above = 1.0 if m > tm_threshold else 0.0
        return m, m, above, float(np.log1p(above))

    cs = np.empty(L + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(vals, out=cs[1:])
    win_means = (cs[window:] - cs[:-window]) / float(window)
    above_count = int(np.sum(win_means > tm_threshold))
    return (
        float(win_means.max()),
        float(win_means.min()),
        float(above_count) / float(len(win_means)),
        float(np.log1p(above_count)),
    )


def _terminal_block(codes: np.ndarray, win_size: int = 11) -> np.ndarray:
    """
    Extract 25 features from an N-terminal or C-terminal slice (e.g. 30 aa):
    - 20 canonical AAC
    - mean KD hydrophobicity
    - max sliding-window (11 aa) KD hydrophobicity (signal peptide / anchor core)
    - mean net charge at pH 7
    - basic (K+R) fraction
    - acidic (D+E) fraction
    """
    out = np.zeros(25, dtype=np.float32)
    L = len(codes)
    if L == 0:
        return out

    aa_idx = _AA_IDX_LUT[codes]
    counts = np.bincount(aa_idx, minlength=21).astype(np.float32)
    freqs = counts[:20] / float(L)
    out[:20] = freqs

    kd = _KD_LUT[codes]
    out[20] = float(kd.mean())
    max_w, _, _, _ = _sliding_window_stats(kd, window=win_size)
    out[21] = max_w

    chg = _CHG_LUT[codes]
    out[22] = float(chg.mean())
    out[23] = float(freqs[_IDX_BASIC].sum())
    out[24] = float(freqs[_IDX_NEG].sum())
    return out


def extract_sequence_physicochemical_features(
    sequences: Iterable[str],
    term_len: int = 30,
    kd_window: int = 19,
) -> np.ndarray:
    """
    Extract 101 sequence-intrinsic dense biological features per protein using pure NumPy:
      - [0..20]   20 canonical AAC + 1 non-canonical AA ratio (21)
      - [21..27]  length distribution features: log1p(L), sqrt(L)/50, min(L,3000)/1000,
                  4 length-bin indicators (<100, 100-300, 300-700, >=700) (7)
      - [28..33]  Kyte-Doolittle hydrophobicity: mean, std, max/min 19-aa window,
                  fraction & log1p(count) of 19-aa windows > 1.6 (TM/CCO signal) (6)
      - [34..39]  pH 7 net charge: mean charge, asinh(total charge), pos/neg/charged
                  fractions, charge asymmetry (6)
      - [40..50]  aromaticity (FWY), mean MW/100, log1p(total MW), polar, aliphatic,
                  hydrophobic, tiny, small, proline, cysteine, normalized Shannon entropy (11)
      - [51..75]  N-terminal (first 30 aa): 20 AAC + KD mean + max 11-aa KD + net charge
                  + basic (KR) + acidic (DE) (25)
      - [76..100] C-terminal (last 30 aa): 20 AAC + KD mean + max 11-aa KD + net charge
                  + basic (KR) + acidic (DE) (25)

    Because these 101 features are strictly per-sequence (no corpus statistics), they can be
    precomputed once for the dataset and standardized inside each CV fold without leakage.
    """
    seq_list = list(sequences)
    n = len(seq_list)
    feats = np.zeros((n, 101), dtype=np.float32)

    for i, seq in enumerate(seq_list):
        L = len(seq)
        if L == 0:
            continue
        raw = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
        codes = np.minimum(raw, 127)

        # 1. AAC + non-canonical ratio
        aa_idx = _AA_IDX_LUT[codes]
        counts = np.bincount(aa_idx, minlength=21).astype(np.float32)
        inv_L = 1.0 / float(L)
        freqs = counts[:20] * inv_L
        feats[i, :20] = freqs
        feats[i, 20] = counts[20] * inv_L

        # 2. Length distribution features
        feats[i, 21] = np.log1p(L)
        feats[i, 22] = np.sqrt(L) / 50.0
        feats[i, 23] = min(L, 3000) / 1000.0
        if L < 100:
            feats[i, 24] = 1.0
        elif L < 300:
            feats[i, 25] = 1.0
        elif L < 700:
            feats[i, 26] = 1.0
        else:
            feats[i, 27] = 1.0

        # 3. Kyte-Doolittle hydrophobicity & 19-aa sliding window
        kd = _KD_LUT[codes]
        feats[i, 28] = float(kd.mean())
        feats[i, 29] = float(kd.std())
        max_w, min_w, frac_tm, log_tm = _sliding_window_stats(kd, window=kd_window)
        feats[i, 30] = max_w
        feats[i, 31] = min_w
        feats[i, 32] = frac_tm
        feats[i, 33] = log_tm

        # 4. Charge at pH 7
        chg = _CHG_LUT[codes]
        total_chg = float(chg.sum())
        pos_f = float(freqs[_IDX_POS].sum())
        neg_f = float(freqs[_IDX_NEG].sum())
        feats[i, 34] = total_chg * inv_L
        feats[i, 35] = float(np.arcsinh(total_chg))
        feats[i, 36] = pos_f
        feats[i, 37] = neg_f
        feats[i, 38] = float(freqs[_IDX_CHARGED].sum())
        feats[i, 39] = (pos_f - neg_f) / (pos_f + neg_f + 1e-6)

        # 5. Aromaticity, MW, chemical groups, sequence Shannon entropy
        mw = _MW_LUT[codes]
        total_mw = float(mw.sum()) + 18.015
        feats[i, 40] = float(freqs[_IDX_AROMATIC].sum())
        feats[i, 41] = (total_mw * inv_L) / 100.0
        feats[i, 42] = float(np.log1p(total_mw))
        feats[i, 43] = float(freqs[_IDX_POLAR].sum())
        feats[i, 44] = float(freqs[_IDX_ALIPHATIC].sum())
        feats[i, 45] = float(freqs[_IDX_HYDROPHOBIC].sum())
        feats[i, 46] = float(freqs[_IDX_TINY].sum())
        feats[i, 47] = float(freqs[_IDX_SMALL].sum())
        feats[i, 48] = float(freqs[_IDX_PRO])
        feats[i, 49] = float(freqs[_IDX_CYS])

        nz = freqs[freqs > 0.0]
        entropy = float(-np.sum(nz * np.log2(nz))) * _INV_LOG2_20 if len(nz) > 0 else 0.0
        feats[i, 50] = entropy

        # 6. N-terminal (first 30 aa) and C-terminal (last 30 aa)
        n_slice = codes[:term_len]
        c_slice = codes[-term_len:]
        feats[i, 51:76] = _terminal_block(n_slice, win_size=11)
        feats[i, 76:101] = _terminal_block(c_slice, win_size=11)

    return feats


def _normalize_external_embeddings(
    external_embeddings: Optional[
        Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]]
    ],
    n_expected: int,
) -> Optional[np.ndarray]:
    """
    Accept a single `(N, D)` embedding array, a list of arrays, or a dict of named arrays
    (e.g., `{'esm2': arr1, 'prott5': arr2}`), row-wise L2-normalize each block independently,
    and concatenate horizontally into a float32 matrix.
    """
    if external_embeddings is None:
        return None

    if isinstance(external_embeddings, dict):
        blocks = [external_embeddings[k] for k in sorted(external_embeddings.keys())]
    elif isinstance(external_embeddings, (list, tuple)):
        blocks = list(external_embeddings)
    else:
        blocks = [external_embeddings]

    normed_blocks: List[np.ndarray] = []
    for emb in blocks:
        arr = np.asarray(emb, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != n_expected:
            raise ValueError(
                f"External embedding shape {arr.shape} incompatible with n_samples={n_expected}."
            )
        # Guard against NaN/Inf in external embeddings
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        normed_blocks.append(arr / np.maximum(norms, 1e-8))

    return np.hstack(normed_blocks).astype(np.float32)


class EnrichedProteinFeatureExtractor:
    """
    Leak-free enriched feature extractor combining:
      1. 101 sequence-intrinsic dense features (canonical AAC, length distribution,
         Kyte-Doolittle hydrophobicity + 19-aa sliding window, pH 7 charge, aromaticity,
         molecular weight, chemical groups, Shannon entropy, N-term 30 aa, C-term 30 aa)
      2. Dipeptide + tripeptide TF-IDF (`ngram_range=(2,3)`, `max_features=3000`,
         `sublinear_tf=True`) with optional `TruncatedSVD` compression
      3. Extended taxonomy: Top-200 one-hot `taxon_id` + `log1p(taxon_freq)`
      4. Plug-and-play PLM embeddings hook (`external_embeddings`): L2-normalized and
         concatenated cleanly with zero code changes when ESM-2 / ProtT5 `.npy` arrives.

    All corpus-dependent components (`StandardScaler`, `TfidfVectorizer`, `TruncatedSVD`,
    taxonomy vocabulary & frequencies) are fitted strictly on the training split/fold.
    """

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (2, 3),
        max_kmer_features: int = 3000,
        svd_components: Optional[int] = None,
        top_taxa: int = 200,
        kmer_scale: float = 1.0,
        taxon_scale: float = 1.0,
        plm_scale: float = 1.0,
        clip_scaled: float = 10.0,
        random_state: int = 42,
    ) -> None:
        self.ngram_range = ngram_range
        self.max_kmer_features = int(max_kmer_features)
        self.svd_components = int(svd_components) if svd_components is not None else None
        self.top_taxa = int(top_taxa)
        self.kmer_scale = float(kmer_scale)
        self.taxon_scale = float(taxon_scale)
        self.plm_scale = float(plm_scale)
        self.clip_scaled = float(clip_scaled)
        self.random_state = int(random_state)

        self.tfidf = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            max_features=self.max_kmer_features,
            sublinear_tf=True,
            lowercase=False,
            dtype=np.float32,
        )
        self.svd: Optional[TruncatedSVD] = (
            TruncatedSVD(n_components=self.svd_components, random_state=self.random_state)
            if self.svd_components is not None
            else None
        )
        self.dense_scaler = StandardScaler()
        self.svd_scaler: Optional[StandardScaler] = (
            StandardScaler() if self.svd_components is not None else None
        )
        self.top_taxon_ids_: List[str] = []
        self.taxon_to_col_: Dict[str, int] = {}
        self.taxon_freq_: Dict[str, int] = {}
        self.is_fitted_: bool = False

    def fit(
        self,
        sequences: Iterable[str],
        taxon_ids: Optional[Iterable[str | int]] = None,
        precomputed_seq_feats: Optional[np.ndarray] = None,
        external_embeddings: Optional[
            Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]]
        ] = None,
    ) -> "EnrichedProteinFeatureExtractor":
        seq_list = list(sequences)
        n = len(seq_list)

        seq_feats = (
            np.asarray(precomputed_seq_feats, dtype=np.float32)
            if precomputed_seq_feats is not None
            else extract_sequence_physicochemical_features(seq_list)
        )
        if seq_feats.shape[0] != n:
            raise ValueError(
                f"precomputed_seq_feats rows ({seq_feats.shape[0]}) != len(sequences) ({n})."
            )

        # Taxonomy counts & top-N vocabulary (strictly on training fold)
        if taxon_ids is not None:
            tax_list = [str(t) for t in taxon_ids]
            counts = Counter(tax_list)
            self.taxon_freq_ = dict(counts)
            self.top_taxon_ids_ = [t for t, _ in counts.most_common(self.top_taxa)]
            self.taxon_to_col_ = {t: idx for idx, t in enumerate(self.top_taxon_ids_)}
            log_tax_freq = np.array(
                [np.log1p(self.taxon_freq_.get(t, 0)) for t in tax_list],
                dtype=np.float32,
            )[:, None]
            dense_cont = np.hstack([seq_feats, log_tax_freq])
        else:
            self.taxon_freq_ = {}
            self.top_taxon_ids_ = []
            self.taxon_to_col_ = {}
            dense_cont = seq_feats

        self.dense_scaler.fit(dense_cont)

        # K-mer TF-IDF (+ optional TruncatedSVD)
        kmer_mat = self.tfidf.fit_transform(seq_list)
        if self.svd is not None:
            svd_mat = self.svd.fit_transform(kmer_mat).astype(np.float32)
            assert self.svd_scaler is not None
            self.svd_scaler.fit(svd_mat)

        # Validate external_embeddings shape if supplied at fit time
        if external_embeddings is not None:
            _normalize_external_embeddings(external_embeddings, n_expected=n)

        self.is_fitted_ = True
        return self

    def transform(
        self,
        sequences: Iterable[str],
        taxon_ids: Optional[Iterable[str | int]] = None,
        precomputed_seq_feats: Optional[np.ndarray] = None,
        external_embeddings: Optional[
            Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]]
        ] = None,
        return_sparse: bool = False,
    ) -> Union[np.ndarray, sparse.csr_matrix]:
        if not self.is_fitted_:
            raise RuntimeError("EnrichedProteinFeatureExtractor must be fitted before transform.")

        seq_list = list(sequences)
        n = len(seq_list)

        seq_feats = (
            np.asarray(precomputed_seq_feats, dtype=np.float32)
            if precomputed_seq_feats is not None
            else extract_sequence_physicochemical_features(seq_list)
        )

        # 1. Standardized continuous features (+ log1p(taxon_freq))
        if self.taxon_freq_:
            if taxon_ids is None:
                log_tax_freq = np.zeros((n, 1), dtype=np.float32)
            else:
                tax_list = [str(t) for t in taxon_ids]
                log_tax_freq = np.array(
                    [np.log1p(self.taxon_freq_.get(t, 0)) for t in tax_list],
                    dtype=np.float32,
                )[:, None]
            dense_cont = np.hstack([seq_feats, log_tax_freq])
        else:
            dense_cont = seq_feats

        dense_scaled = self.dense_scaler.transform(dense_cont).astype(np.float32)
        np.clip(dense_scaled, -self.clip_scaled, self.clip_scaled, out=dense_scaled)

        # 2. K-mer TF-IDF (either SVD-compressed or direct dense/sparse)
        kmer_sparse = self.tfidf.transform(seq_list)
        if self.svd is not None:
            assert self.svd_scaler is not None
            kmer_dense = self.svd.transform(kmer_sparse).astype(np.float32)
            kmer_dense = self.svd_scaler.transform(kmer_dense).astype(np.float32)
            np.clip(kmer_dense, -self.clip_scaled, self.clip_scaled, out=kmer_dense)
            if self.kmer_scale != 1.0:
                kmer_dense *= self.kmer_scale
            kmer_block: Union[np.ndarray, sparse.csr_matrix] = kmer_dense
        else:
            if return_sparse:
                kmer_block = (
                    kmer_sparse * self.kmer_scale if self.kmer_scale != 1.0 else kmer_sparse
                )
            else:
                kmer_dense = kmer_sparse.toarray().astype(np.float32)
                if self.kmer_scale != 1.0:
                    kmer_dense *= self.kmer_scale
                kmer_block = kmer_dense

        # 3. Top-N Taxonomy one-hot block
        tax_block: Optional[np.ndarray] = None
        if self.top_taxon_ids_:
            tax_block = np.zeros((n, len(self.top_taxon_ids_)), dtype=np.float32)
            if taxon_ids is not None:
                for r, t in enumerate(taxon_ids):
                    c = self.taxon_to_col_.get(str(t))
                    if c is not None:
                        tax_block[r, c] = self.taxon_scale

        # 4. Optional external PLM embeddings (L2-normalized per block)
        plm_block = _normalize_external_embeddings(external_embeddings, n_expected=n)
        if plm_block is not None and self.plm_scale != 1.0:
            plm_block = plm_block * self.plm_scale

        if return_sparse:
            sp_blocks: List[sparse.spmatrix] = [sparse.csr_matrix(dense_scaled)]
            sp_blocks.append(
                kmer_block if sparse.issparse(kmer_block) else sparse.csr_matrix(kmer_block)
            )
            if tax_block is not None:
                sp_blocks.append(sparse.csr_matrix(tax_block))
            if plm_block is not None:
                sp_blocks.append(sparse.csr_matrix(plm_block))
            return sparse.hstack(sp_blocks, format="csr", dtype=np.float32)

        dense_blocks: List[np.ndarray] = [dense_scaled]
        dense_blocks.append(
            kmer_block.toarray().astype(np.float32)
            if sparse.issparse(kmer_block)
            else kmer_block
        )
        if tax_block is not None:
            dense_blocks.append(tax_block)
        if plm_block is not None:
            dense_blocks.append(plm_block)
        return np.hstack(dense_blocks).astype(np.float32)

    def fit_transform(
        self,
        sequences: Iterable[str],
        taxon_ids: Optional[Iterable[str | int]] = None,
        precomputed_seq_feats: Optional[np.ndarray] = None,
        external_embeddings: Optional[
            Union[np.ndarray, Sequence[np.ndarray], Dict[str, np.ndarray]]
        ] = None,
        return_sparse: bool = False,
    ) -> Union[np.ndarray, sparse.csr_matrix]:
        seq_list = list(sequences)
        self.fit(
            sequences=seq_list,
            taxon_ids=taxon_ids,
            precomputed_seq_feats=precomputed_seq_feats,
            external_embeddings=external_embeddings,
        )
        return self.transform(
            sequences=seq_list,
            taxon_ids=taxon_ids,
            precomputed_seq_feats=precomputed_seq_feats,
            external_embeddings=external_embeddings,
            return_sparse=return_sparse,
        )

    def feature_dimensions(self, external_dim: int = 0) -> Dict[str, int]:
        """Return breakdown of feature block dimensions after fitting."""
        kmer_dim = (
            self.svd_components
            if self.svd_components is not None
            else len(self.tfidf.vocabulary_) if hasattr(self.tfidf, "vocabulary_") else self.max_kmer_features
        )
        seq_dim = 101 + (1 if self.taxon_freq_ else 0)
        tax_dim = len(self.top_taxon_ids_)
        return {
            "sequence_physicochemical_plus_taxfreq": seq_dim,
            "kmer_tfidf_or_svd": int(kmer_dim),
            "taxonomy_onehot": tax_dim,
            "external_plm": int(external_dim),
            "total": int(seq_dim + kmer_dim + tax_dim + external_dim),
        }
