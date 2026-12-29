"""
Data loading, parsing, and feature extraction utilities
"""

from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold, train_test_split


# Standard 20 canonical amino acids
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}

CANONICAL_AA_SET = set(AMINO_ACIDS)
# IUPAC-IUBMB extended / ambiguous amino acid codes
NON_CANONICAL_IUPAC = {
    "U": "Selenocysteine (Rare 21st AA)",
    "O": "Pyrrolysine (Rare 22nd AA)",
    "B": "Ambiguous Asx (Asp D or Asn N)",
    "Z": "Ambiguous Glx (Glu E or Gln Q)",
    "J": "Ambiguous Xle (Leu L or Ile I)",
    "X": "Unknown / Unspecified AA",
}


def get_default_data_dir(base_dir: Optional[str | Path] = None) -> Path:
    """
    Detect the CAFA 6 data directory automatically.
    Prefers `data/` if present with dataset files, otherwise falls back to
    `data/cafa-6-protein-function-prediction/`.
    """
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    candidates = [
        root / "data",
        root / "data" / "cafa-6-protein-function-prediction",
    ]
    markers = ("Train/train_sequences.fasta", "train_sequences.fasta")
    for cand in candidates:
        if any((cand / m).exists() for m in markers):
            return cand
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def resolve_data_paths(data_dir: Optional[str | Path] = None) -> Dict[str, Path]:
    """
    Resolve file paths whether files are inside
    Train/ and Test/ subdirectories or directly inside `data_dir`.
    If `data_dir` is None, automatically resolves via `get_default_data_dir()`.
    """
    base = Path(data_dir) if data_dir is not None else get_default_data_dir()

    def _find(candidates: List[str]) -> Path:
        for rel in candidates:
            p = base / rel
            if p.exists():
                return p
        return base / candidates[0]

    return {
        "train_fasta": _find(["Train/train_sequences.fasta", "train_sequences.fasta"]),
        "train_terms": _find(["Train/train_terms.tsv", "train_terms.tsv"]),
        "train_taxonomy": _find(["Train/train_taxonomy.tsv", "train_taxonomy.tsv"]),
        "go_obo": _find(["Train/go-basic.obo", "go-basic.obo"]),
        "test_fasta": _find(["Test/testsuperset.fasta", "testsuperset.fasta"]),
        "test_taxonomy": _find(["Test/testsuperset-taxon-list.tsv", "testsuperset-taxon-list.tsv"]),
        "ia": _find(["IA.tsv", "IA.txt"]),
        "sample_submission": _find(["sample_submission.tsv"]),
    }


def normalize_protein_id(header: str) -> str:
    """
    Extract clean UniProt Accession ID from FASTA header.
    Examples:
        '>sp|P20536|UNG_VACCC ...' -> 'P20536'
        '>tr|A0A0A0MRZ9|A0A0A0MRZ9_SPECI ...' -> 'A0A0A0MRZ9'
        '>P20536 description' -> 'P20536'
    """
    token = header.lstrip(">").strip().split()[0]
    if "|" in token:
        parts = token.split("|")
        if len(parts) >= 2:
            return parts[1]
        return parts[-1]
    return token


def parse_fasta(
    fasta_path: str | Path,
    max_records: Optional[int] = None,
) -> pd.DataFrame:
    """
    FASTA parser returning a DataFrame 
    with columns: ['EntryID', 'sequence', 'length'].
    """
    fasta_path = Path(fasta_path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found at: {fasta_path}")

    ids: List[str] = []
    sequences: List[str] = []
    current_id: Optional[str] = None
    current_seq: List[str] = []

    with open(fasta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    ids.append(current_id)
                    sequences.append("".join(current_seq))
                    if max_records is not None and len(ids) >= max_records:
                        current_id = None
                        break
                current_id = normalize_protein_id(line)
                current_seq = []
            else:
                current_seq.append(line)

        if current_id is not None and (max_records is None or len(ids) < max_records):
            ids.append(current_id)
            sequences.append("".join(current_seq))

    df = pd.DataFrame({"EntryID": ids, "sequence": sequences})
    df["length"] = df["sequence"].str.len()
    return df


def load_train_terms(terms_path: str | Path) -> pd.DataFrame:
    """
    Load ground-truth GO term annotations ('train_terms.tsv').
    Normalizes column names to ['EntryID', 'term', 'aspect'].
    """
    terms_path = Path(terms_path)
    if not terms_path.exists():
        raise FileNotFoundError(f"Terms file not found at: {terms_path}")

    df = pd.read_csv(terms_path, sep="\t")
    col_map = {}
    for col in df.columns:
        low = col.lower()
        if "entry" in low or "protein" in low or low == "id":
            col_map[col] = "EntryID"
        elif "term" in low or "go" in low:
            col_map[col] = "term"
        elif "aspect" in low or "ontology" in low or "namespace" in low:
            col_map[col] = "aspect"
    df = df.rename(columns=col_map)
    if list(df.columns[:3]) != ["EntryID", "term", "aspect"] and len(df.columns) >= 3:
        df.columns = ["EntryID", "term", "aspect"] + list(df.columns[3:])
    return df


def load_taxonomy(taxonomy_path: str | Path) -> pd.DataFrame:
    """
    Load protein taxonomy mapping ('train_taxonomy.tsv' or 'testsuperset-taxon-list.tsv').
    Returns columns: ['EntryID', 'taxon_id'].
    """
    taxonomy_path = Path(taxonomy_path)
    if not taxonomy_path.exists():
        raise FileNotFoundError(f"Taxonomy file not found at: {taxonomy_path}")

    with open(taxonomy_path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip().split("\t")

    has_header = any(
         any(k in token.lower() for k in ("entry", "protein", "taxon", "id"))
        for token in first_line
    )
    if has_header:
        df = pd.read_csv(taxonomy_path, sep="\t")
        df = df.iloc[:, :2].copy()
        df.columns = ["EntryID", "taxon_id"]
    else:
        df = pd.read_csv(
            taxonomy_path,
            sep="\t",
            header=None,
            usecols=[0, 1],
            names=["EntryID", "taxon_id"],
        )
    df["EntryID"] = df["EntryID"].astype(str)
    return df


def load_ia_weights(ia_path: str | Path) -> pd.DataFrame:
    """
    Load Information Accretion (IA) weights ('IA.tsv' or 'IA.txt').
    Returns columns: ['term', 'ia'].
    """
    ia_path = Path(ia_path)
    if not ia_path.exists():
        raise FileNotFoundError(f"IA file not found at: {ia_path}")

    df = pd.read_csv(
        ia_path,
        sep="\t",
        header=None,
        names=["term", "ia"],
    )
    return df


def parse_go_obo_summary(obo_path: str | Path) -> Dict[str, int]:
    """
    Parse 'go-basic.obo' to count total GO terms, obsolete terms, and 'is_a' relations.
    """
    obo_path = Path(obo_path)
    if not obo_path.exists():
        return {"total_terms": 0, "active_terms": 0, "is_a_edges": 0}

    total_terms = 0
    obsolete_terms = 0
    is_a_edges = 0
    in_term = False

    with open(obo_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "[Term]":
                in_term = True
                total_terms += 1
            elif line.startswith("[") and line.endswith("]"):
                in_term = False
            elif in_term:
                if line.startswith("is_obsolete: true"):
                    obsolete_terms += 1
                elif line.startswith("is_a:"):
                    is_a_edges += 1

    return {
        "total_terms": total_terms,
        "active_terms": total_terms - obsolete_terms,
        "obsolete_terms": obsolete_terms,
        "is_a_edges": is_a_edges,
    }

def inspect_non_canonical_amino_acids(
    datasets: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Scan protein sequences across one or more splits to check for
    noncanonical or invalid/corrupted amino acid characters.

    Returns:
        overview_df: High-level summary per dataset split (total sequences, affected sequences, invalid symbols).
        residue_df : Detailed breakdown of each non-canonical character found, its IUPAC meaning,
                     total occurrences, and number of affected proteins per split.
    """
    overview_rows = []
    residue_rows = []

    for split_name, df in datasets.items():
        total_seqs = len(df)
        total_residues = int(df["length"].sum()) if "length" in df.columns else 0
        affected_seqs = 0
        invalid_seqs = 0
        char_occurrence: Counter = Counter()
        char_seq_count: Counter = Counter()

        for seq in df["sequence"]:
            counts = Counter(seq)
            non_can = [ch for ch in counts if ch not in CANONICAL_AA_SET]
            if non_can:
                affected_seqs += 1
                if any(ch not in NON_CANONICAL_IUPAC for ch in non_can):
                    invalid_seqs += 1
                for ch in non_can:
                    char_occurrence[ch] += counts[ch]
                    char_seq_count[ch] += 1

        overview_rows.append(
            {
                "Split": split_name,
                "Total_Sequences": total_seqs,
                "Sequences_with_NonCanonical_AA": affected_seqs,
                "Affected_Sequence_Pct (%)": round(affected_seqs / max(total_seqs, 1) * 100.0, 4),
                "Corrupted_or_Invalid_Char_Sequences": invalid_seqs,
                "Total_NonCanonical_Residues": sum(char_occurrence.values()),
                "Total_Residues": total_residues,
            }
        )

        for ch in sorted(char_occurrence.keys()):
            residue_rows.append(
                {
                    "Split": split_name,
                    "Residue_Code": ch,
                    "Category": "Valid IUPAC Extended/Ambiguous"
                    if ch in NON_CANONICAL_IUPAC
                    else "Invalid / Corrupted Character",
                    "Biological_Meaning": NON_CANONICAL_IUPAC.get(ch, "Unrecognized Symbol"),
                    "Total_Occurrences": char_occurrence[ch],
                    "Affected_Proteins": char_seq_count[ch],
                    "Affected_Proteins_Pct (%)": round(
                        char_seq_count[ch] / max(total_seqs, 1) * 100.0, 4
                    ),
                }
            )

    overview_df = pd.DataFrame(overview_rows)
    residue_df = pd.DataFrame(residue_rows)
    return overview_df, residue_df


def summarize_tables_overview(
    tables: Dict[str, Optional[pd.DataFrame]],
) -> pd.DataFrame:
    """
    Summarize shape, column data types, missing values, and exact row duplicates
    for each loaded dataset DataFrame.
    """
    rows = []
    for name, df in tables.items():
        if df is None:
            continue
        dtype_str = ", ".join(f"{col}: {dtype}" for col, dtype in df.dtypes.items())
        rows.append(
            {
                "Table": name,
                "Rows": int(df.shape[0]),
                "Columns": int(df.shape[1]),
                "Dtypes": dtype_str,
                "Missing_Values": int(df.isna().sum().sum()),
                "Exact_Row_Duplicates": int(df.duplicated().sum()),
            }
        )
    return pd.DataFrame(rows)


def inspect_dataset_duplicates(
    train_seq_df: pd.DataFrame,
    test_seq_df: pd.DataFrame,
    terms_df: pd.DataFrame,
    tax_df: Optional[pd.DataFrame] = None,
    ia_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Check key-level duplicates (IDs, sequences, annotation pairs) and train/test overlaps.
    """
    records = [
        {
            "Check": "train_seq_df duplicate EntryID",
            "Count": int(train_seq_df["EntryID"].duplicated().sum()),
            "Total_Rows": int(len(train_seq_df)),
        },
        {
            "Check": "train_seq_df duplicate sequence",
            "Count": int(train_seq_df["sequence"].duplicated().sum()),
            "Total_Rows": int(len(train_seq_df)),
        },
        {
            "Check": "test_seq_df duplicate EntryID",
            "Count": int(test_seq_df["EntryID"].duplicated().sum()),
            "Total_Rows": int(len(test_seq_df)),
        },
        {
            "Check": "test_seq_df duplicate sequence",
            "Count": int(test_seq_df["sequence"].duplicated().sum()),
            "Total_Rows": int(len(test_seq_df)),
        },
        {
            "Check": "terms_df duplicate (EntryID, term) pairs",
            "Count": int(terms_df.duplicated(subset=["EntryID", "term"]).sum()),
            "Total_Rows": int(len(terms_df)),
        },
        {
            "Check": "Train vs Test shared EntryIDs",
            "Count": int(len(set(train_seq_df["EntryID"]) & set(test_seq_df["EntryID"]))),
            "Total_Rows": int(len(train_seq_df)),
        },
        {
            "Check": "Train vs Test shared exact sequences",
            "Count": int(len(set(train_seq_df["sequence"]) & set(test_seq_df["sequence"]))),
            "Total_Rows": int(len(train_seq_df)),
        },
    ]

    if tax_df is not None:
        records.append(
            {
                "Check": "tax_df duplicate EntryID",
                "Count": int(tax_df["EntryID"].duplicated().sum()),
                "Total_Rows": int(len(tax_df)),
            }
        )
    if ia_df is not None:
        records.append(
            {
                "Check": "ia_df duplicate term",
                "Count": int(ia_df["term"].duplicated().sum()),
                "Total_Rows": int(len(ia_df)),
            }
        )

    out_df = pd.DataFrame(records)
    out_df["Share_Pct (%)"] = (out_df["Count"] / out_df["Total_Rows"].clip(lower=1) * 100.0).round(2)
    return out_df


def extract_aac_features(sequences: Iterable[str]) -> np.ndarray:
    """
    extract 22 dimensional amino acid composition + sequence length features
    """
    seq_list = list(sequences)
    n = len(seq_list)
    feats = np.zeros((n, 22), dtype=np.float32)

    for i, seq in enumerate(seq_list):
        length = max(len(seq), 1)
        counts = Counter(seq)
        canonical_total = 0
        for aa, idx in AA_TO_IDX.items():
            c = counts.get(aa, 0)
            feats[i, idx] = c / length
            canonical_total += c
        feats[i, 20] = (length - canonical_total) / length
        feats[i, 21] = np.log1p(length)

    return feats


class ProteinFeatureExtractor:
    """
    modular feature pipeline combining:
    1. amino acid composition  + length features (22 dense dims)
    2. character n-gram (k-mer) TF-IDF features (default: dipeptides/tripeptides)
    3. optional top N organism taxon id one hot encoding
    """

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (2, 3),
        max_kmer_features: int = 1500,
        top_taxa: int = 50,
    ) -> None:
        self.ngram_range = ngram_range
        self.max_kmer_features = max_kmer_features
        self.top_taxa = top_taxa
        self.tfidf = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            max_features=max_kmer_features,
            lowercase=False,
            dtype=np.float32,
        )
        self.top_taxon_ids_: List[str] = []

    def fit(
        self,
        sequences: Iterable[str],
        taxon_ids: Optional[Iterable[str | int]] = None,
    ) -> "ProteinFeatureExtractor":
        seq_list = list(sequences)
        self.tfidf.fit(seq_list)
        if taxon_ids is not None and self.top_taxa > 0:
            counts = Counter(str(t) for t in taxon_ids)
            self.top_taxon_ids_ = [t for t, _ in counts.most_common(self.top_taxa)]
        return self

    def transform(
        self,
        sequences: Iterable[str],
        taxon_ids: Optional[Iterable[str | int]] = None,
    ) -> sparse.csr_matrix:
        seq_list = list(sequences)
        aac_dense = sparse.csr_matrix(extract_aac_features(seq_list))
        kmer_sparse = self.tfidf.transform(seq_list)

        blocks = [aac_dense, kmer_sparse]

        if self.top_taxon_ids_ and taxon_ids is not None:
            tax_list = [str(t) for t in taxon_ids]
            tax_to_col = {t: idx for idx, t in enumerate(self.top_taxon_ids_)}
            rows, cols = [], []
            for r, t in enumerate(tax_list):
                if t in tax_to_col:
                    rows.append(r)
                    cols.append(tax_to_col[t])
            data = np.ones(len(rows), dtype=np.float32)
            tax_sparse = sparse.csr_matrix(
                (data, (rows, cols)),
                shape=(len(seq_list), len(self.top_taxon_ids_)),
            )
            blocks.append(tax_sparse)

        return sparse.hstack(blocks, format="csr", dtype=np.float32)

    def fit_transform(
        self,
        sequences: Iterable[str],
        taxon_ids: Optional[Iterable[str | int]] = None,
    ) -> sparse.csr_matrix:
        return self.fit(sequences, taxon_ids).transform(sequences, taxon_ids)


def build_multilabel_targets(
    protein_ids: Iterable[str],
    terms_df: pd.DataFrame,
    top_k: int = 250,
) -> Tuple[np.ndarray, List[str], Dict[str, str]]:
    """
    build binary multi label target matrix Y of shape (n_proteins, top_k) for the
    most frequent `top_k` GO terms in `terms_df`.

    Returns:
        Y: np.ndarray of shape (n_proteins, top_k) with {0, 1}
        selected_terms: list of GO term strings ordered by frequency
        term_to_aspect: dict mapping each selected GO term to its aspect (BPO/CCO/MFO)
    """
    protein_list = list(protein_ids)
    prot_to_row = {pid: idx for idx, pid in enumerate(protein_list)}

    term_counts = terms_df["term"].value_counts()
    selected_terms = term_counts.head(top_k).index.tolist()
    term_to_col = {term: idx for idx, term in enumerate(selected_terms)}

    subset = terms_df[
        terms_df["term"].isin(term_to_col) & terms_df["EntryID"].isin(prot_to_row)
    ]

    Y = np.zeros((len(protein_list), len(selected_terms)), dtype=np.float32)
    rows = subset["EntryID"].map(prot_to_row).to_numpy()
    cols = subset["term"].map(term_to_col).to_numpy()
    Y[rows, cols] = 1.0

    aspect_map = (
        subset[["term", "aspect"]]
        .drop_duplicates(subset=["term"])
        .set_index("term")["aspect"]
        .to_dict()
    )
    return Y, selected_terms, aspect_map


def create_or_load_holdout_split(
    train_seq_df: pd.DataFrame,
    out_path: str | Path = "outputs/splits/holdout_split_seed42.json",
    test_size: float = 0.20,
    random_state: int = 42,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Create or load the shared deterministic 80/20 holdout split aligned with Assignment 1
    (`train_test_split(np.arange(len(train_seq_df)), test_size=0.20, random_state=42)`).

    Also records `val_has_exact_train_seq`: a boolean mask over the validation proteins
    marking proteins whose exact amino acid sequence also appears in the training split.
    """
    out_file = Path(out_path)
    if out_file.exists() and not overwrite:
        with open(out_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if (
            payload.get("n_total") == len(train_seq_df)
            and payload.get("test_size") == test_size
            and payload.get("random_state") == random_state
        ):
            return payload

    n_total = len(train_seq_df)
    all_idx = np.arange(n_total)
    train_idx, val_idx = train_test_split(
        all_idx,
        test_size=test_size,
        random_state=random_state,
    )

    train_sub = train_seq_df.iloc[train_idx]
    val_sub = train_seq_df.iloc[val_idx]

    train_ids = train_sub["EntryID"].astype(str).tolist()
    val_ids = val_sub["EntryID"].astype(str).tolist()

    train_seq_set = set(train_sub["sequence"].astype(str))
    val_has_exact_train_seq = [
        seq in train_seq_set for seq in val_sub["sequence"].astype(str)
    ]
    n_overlap = int(sum(val_has_exact_train_seq))

    payload: Dict[str, Any] = {
        "n_total": int(n_total),
        "test_size": float(test_size),
        "random_state": int(random_state),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_val_exact_overlap": n_overlap,
        "n_val_clean": int(len(val_idx) - n_overlap),
        "train_idx": [int(i) for i in train_idx],
        "val_idx": [int(i) for i in val_idx],
        "train_ids": train_ids,
        "val_ids": val_ids,
        "val_has_exact_train_seq": val_has_exact_train_seq,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload


def create_or_load_kfold_splits(
    train_ids: Iterable[str],
    n_splits: int = 5,
    random_state: int = 42,
    out_path: str | Path = "outputs/splits/train_5fold_seed42.json",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Create or load deterministic K-fold cross-validation splits on the 80% training split
    so all Phase 2/3/4 OOF models share identical fold assignments.
    """
    train_id_list = [str(pid) for pid in train_ids]
    out_file = Path(out_path)
    if out_file.exists() and not overwrite:
        with open(out_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if (
            payload.get("n_train") == len(train_id_list)
            and payload.get("n_splits") == n_splits
            and payload.get("random_state") == random_state
            and payload.get("train_ids") == train_id_list
        ):
            return payload

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    indices = np.arange(len(train_id_list))
    fold_assignments = np.full(len(train_id_list), -1, dtype=np.int32)
    folds = []

    for fold_num, (tr_idx, va_idx) in enumerate(kf.split(indices)):
        fold_assignments[va_idx] = fold_num
        folds.append(
            {
                "fold": int(fold_num),
                "train_idx": [int(i) for i in tr_idx],
                "val_idx": [int(i) for i in va_idx],
            }
        )

    payload: Dict[str, Any] = {
        "n_train": int(len(train_id_list)),
        "n_splits": int(n_splits),
        "random_state": int(random_state),
        "train_ids": train_id_list,
        "fold_assignments": [int(x) for x in fold_assignments],
        "folds": folds,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload


def build_aspect_balanced_targets(
    protein_ids: Iterable[str],
    terms_df: pd.DataFrame,
    aspect_counts: Optional[Dict[str, int]] = None,
    fit_protein_ids: Optional[Iterable[str]] = None,
) -> Tuple[np.ndarray, List[str], Dict[str, str]]:
    """
    Build a binary multi-label target matrix Y with aspect-balanced GO term selection
    (default: P=700, C=400, F=400 -> 1,500 terms).

    When `fit_protein_ids` is supplied (e.g., training split EntryIDs), term frequency
    ranking is computed strictly on those proteins to prevent validation label leakage.

    Returns:
        Y: np.ndarray of shape (n_proteins, n_selected_terms) with float32 {0, 1}
        selected_terms: list of selected GO term IDs
        term_to_aspect: dict mapping each selected GO term to its aspect ('P', 'C', 'F')
    """
    if aspect_counts is None:
        aspect_counts = {"P": 700, "C": 400, "F": 400}

    protein_list = [str(pid) for pid in protein_ids]
    prot_to_row = {pid: idx for idx, pid in enumerate(protein_list)}

    if fit_protein_ids is not None:
        fit_set = {str(pid) for pid in fit_protein_ids}
        freq_df = terms_df[terms_df["EntryID"].isin(fit_set)]
    else:
        freq_df = terms_df

    selected_terms: List[str] = []
    term_to_aspect: Dict[str, str] = {}
    seen_terms = set()

    for aspect, k in aspect_counts.items():
        if k <= 0:
            continue
        sub = freq_df[freq_df["aspect"] == aspect]
        vc = sub["term"].value_counts()
        # Deterministic ordering: frequency descending, then GO term ID ascending
        ordered = sorted(vc.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
        picked = 0
        for term, _ in ordered:
            term_str = str(term)
            if term_str in seen_terms:
                continue
            seen_terms.add(term_str)
            selected_terms.append(term_str)
            term_to_aspect[term_str] = str(aspect)
            picked += 1
            if picked >= k:
                break

    term_to_col = {term: idx for idx, term in enumerate(selected_terms)}
    subset = terms_df[
        terms_df["term"].isin(term_to_col) & terms_df["EntryID"].isin(prot_to_row)
    ]

    Y = np.zeros((len(protein_list), len(selected_terms)), dtype=np.float32)
    rows = subset["EntryID"].map(prot_to_row).to_numpy()
    cols = subset["term"].map(term_to_col).to_numpy()
    Y[rows, cols] = 1.0

    return Y, selected_terms, term_to_aspect
