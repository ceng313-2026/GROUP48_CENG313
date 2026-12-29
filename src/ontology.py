"""
Gene Ontology (GO) DAG parsing and True-Path Rule prediction propagation.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np


NAMESPACE_TO_ASPECT = {
    "biological_process": "P",
    "cellular_component": "C",
    "molecular_function": "F",
}


@dataclass
class GOGraph:
    """
    In-memory representation of the active Gene Ontology DAG parsed from `go-basic.obo`.
    Tracks `is_a` and `part_of` parent edges, excludes obsolete terms, and resolves `alt_id`.
    """

    active_terms: Set[str] = field(default_factory=set)
    obsolete_terms: Set[str] = field(default_factory=set)
    alt_id_map: Dict[str, str] = field(default_factory=dict)
    term_to_aspect: Dict[str, str] = field(default_factory=dict)
    parents: Dict[str, Set[str]] = field(default_factory=dict)
    children: Dict[str, Set[str]] = field(default_factory=dict)
    is_a_edge_count: int = 0
    part_of_edge_count: int = 0
    _ancestor_cache: Dict[str, Set[str]] = field(default_factory=dict, repr=False)

    def normalize_term(self, term: str) -> str:
        """Resolve an `alt_id` to its canonical active GO term ID if present."""
        return self.alt_id_map.get(term, term)

    def get_ancestors(self, term: str) -> Set[str]:
        """
        Return the set of all transitive ancestors (via `is_a` and `part_of`)
        of `term` in the active GO DAG, excluding `term` itself.
        """
        canon = self.normalize_term(term)
        cached = self._ancestor_cache.get(canon)
        if cached is not None:
            return cached

        ancestors: Set[str] = set()
        queue = deque(self.parents.get(canon, ()))
        while queue:
            parent = queue.popleft()
            if parent == canon or parent in ancestors:
                continue
            ancestors.add(parent)
            for gp in self.parents.get(parent, ()):
                if gp not in ancestors and gp != canon:
                    queue.append(gp)

        self._ancestor_cache[canon] = ancestors
        return ancestors

    def summary(self) -> Dict[str, int]:
        """Return compact graph statistics."""
        return {
            "active_terms": len(self.active_terms),
            "obsolete_terms": len(self.obsolete_terms),
            "alt_id_mappings": len(self.alt_id_map),
            "is_a_edges": self.is_a_edge_count,
            "part_of_edges": self.part_of_edge_count,
            "total_edges": self.is_a_edge_count + self.part_of_edge_count,
        }


def parse_go_obo(
    obo_path: str | Path,
    include_part_of: bool = True,
) -> GOGraph:
    """
    Parse `go-basic.obo` into a `GOGraph`.

    - Extracts `[Term]` stanzas only.
    - Excludes terms with `is_obsolete: true`.
    - Records `alt_id:` -> canonical `id:` mappings for active terms.
    - Records `is_a:` edges and (when `include_part_of=True`) `relationship: part_of` edges.
    """
    obo_file = Path(obo_path)
    if not obo_file.exists():
        raise FileNotFoundError(f"GO OBO file not found at: {obo_file}")

    raw_terms: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    def _flush() -> None:
        nonlocal current
        if current is not None and current.get("id"):
            raw_terms.append(current)
        current = None

    with open(obo_file, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line == "[Term]":
                _flush()
                current = {
                    "id": None,
                    "namespace": None,
                    "alt_ids": [],
                    "is_a": [],
                    "part_of": [],
                    "obsolete": False,
                }
            elif line.startswith("[") and line.endswith("]"):
                _flush()
            elif current is not None:
                if line.startswith("id: "):
                    current["id"] = line[4:].split("!", 1)[0].strip()
                elif line.startswith("namespace: "):
                    current["namespace"] = line[11:].split("!", 1)[0].strip()
                elif line.startswith("alt_id: "):
                    alt = line[8:].split("!", 1)[0].strip()
                    if alt:
                        current["alt_ids"].append(alt)
                elif line.startswith("is_obsolete: true"):
                    current["obsolete"] = True
                elif line.startswith("is_a: "):
                    target = line[6:].split("!", 1)[0].strip().split()[0]
                    if target:
                        current["is_a"].append(target)
                elif include_part_of and line.startswith("relationship: part_of "):
                    rest = line[len("relationship: part_of ") :].split("!", 1)[0].strip()
                    if rest:
                        target = rest.split()[0]
                        if target:
                            current["part_of"].append(target)

    _flush()

    graph = GOGraph()
    for entry in raw_terms:
        tid = entry["id"]
        if entry["obsolete"]:
            graph.obsolete_terms.add(tid)
            continue
        graph.active_terms.add(tid)
        graph.parents[tid] = set()
        graph.children[tid] = set()
        ns = entry["namespace"]
        if ns in NAMESPACE_TO_ASPECT:
            graph.term_to_aspect[tid] = NAMESPACE_TO_ASPECT[ns]
        for alt in entry["alt_ids"]:
            graph.alt_id_map[alt] = tid

    # Wire edges after active_terms and alt_id_map are complete
    for entry in raw_terms:
        if entry["obsolete"]:
            continue
        child = entry["id"]
        for parent_raw in entry["is_a"]:
            parent = graph.normalize_term(parent_raw)
            if parent in graph.active_terms and parent != child:
                if parent not in graph.parents[child]:
                    graph.parents[child].add(parent)
                    graph.children[parent].add(child)
                    graph.is_a_edge_count += 1
        for parent_raw in entry["part_of"]:
            parent = graph.normalize_term(parent_raw)
            if parent in graph.active_terms and parent != child:
                if parent not in graph.parents[child]:
                    graph.parents[child].add(parent)
                    graph.children[parent].add(child)
                    graph.part_of_edge_count += 1

    return graph


def build_selected_ancestors(
    selected_terms: List[str],
    obo_graph: GOGraph,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """
    Build transitive ancestor and descendant index maps restricted to `selected_terms`.

    Because full DAG transitive closure is computed before intersecting with
    `selected_terms`, child -> grandparent relations are preserved even when
    intermediate GO terms are outside `selected_terms`.

    Returns:
        ancestors_in_selected: {child_idx: [ancestor_idx, ...]}
        descendants_in_selected: {ancestor_idx: [descendant_idx, ...]}
    """
    canon_to_indices: Dict[str, List[int]] = {}
    canon_terms: List[str] = []
    for idx, term in enumerate(selected_terms):
        canon = obo_graph.normalize_term(term)
        canon_terms.append(canon)
        canon_to_indices.setdefault(canon, []).append(idx)

    ancestors_in_selected: Dict[int, List[int]] = {}
    descendants_in_selected: Dict[int, List[int]] = {}

    for child_idx, canon in enumerate(canon_terms):
        anc_set = obo_graph.get_ancestors(canon)
        matched_ancs: List[int] = []
        for anc_term in anc_set:
            anc_indices = canon_to_indices.get(anc_term)
            if anc_indices:
                for anc_idx in anc_indices:
                    if anc_idx != child_idx:
                        matched_ancs.append(anc_idx)
                        descendants_in_selected.setdefault(anc_idx, []).append(child_idx)
        if matched_ancs:
            ancestors_in_selected[child_idx] = sorted(matched_ancs)

    for anc_idx in list(descendants_in_selected.keys()):
        descendants_in_selected[anc_idx] = sorted(descendants_in_selected[anc_idx])

    return ancestors_in_selected, descendants_in_selected


def propagate_predictions(
    probs: np.ndarray,
    selected_terms: List[str],
    obo_graph: GOGraph,
    descendants_in_selected: Optional[Dict[int, List[int]]] = None,
    copy: bool = True,
) -> np.ndarray:
    """
    Enforce the Gene Ontology True-Path Rule across a prediction matrix `probs`
    of shape `(n_proteins, n_selected_terms)`:

        P_prop(ancestor) = max(P(ancestor), max_{d in Desc_selected(ancestor)} P(d))

    Using the precomputed transitive descendant map guarantees exact global consistency
    (zero `P(ancestor) < P(child)` violations) in a single vectorized pass, even when
    intermediate ontology terms are omitted from `selected_terms`.
    """
    if probs.ndim != 2 or probs.shape[1] != len(selected_terms):
        raise ValueError(
            f"Expected probs shape (N, {len(selected_terms)}), got {probs.shape}"
        )

    if descendants_in_selected is None:
        _, descendants_in_selected = build_selected_ancestors(selected_terms, obo_graph)

    src = np.asarray(probs, dtype=np.float32)
    out = src.copy() if copy else src

    # Compute each ancestor's propagated max directly from immutable `src` (or `out` copy)
    # Using `src` with transitive descendants is exact and order-independent.
    ref = src if copy else src.copy()
    for anc_idx, desc_indices in descendants_in_selected.items():
        if len(desc_indices) == 1:
            desc_max = ref[:, desc_indices[0]]
        else:
            desc_max = ref[:, desc_indices].max(axis=1)
        np.maximum(out[:, anc_idx], desc_max, out=out[:, anc_idx])

    return out


def count_true_path_violations(
    probs: np.ndarray,
    selected_terms: List[str],
    obo_graph: GOGraph,
    ancestors_in_selected: Optional[Dict[int, List[int]]] = None,
    tol: float = 1e-7,
) -> int:
    """
    Count total `(protein, child, ancestor)` pairs violating `P(ancestor) >= P(child) - tol`
    across all transitive `(child, ancestor)` pairs in `selected_terms`.
    """
    if ancestors_in_selected is None:
        ancestors_in_selected, _ = build_selected_ancestors(selected_terms, obo_graph)

    arr = np.asarray(probs, dtype=np.float32)
    violations = 0
    for child_idx, anc_indices in ancestors_in_selected.items():
        child_col = arr[:, child_idx : child_idx + 1]
        anc_cols = arr[:, anc_indices]
        violations += int(np.sum(anc_cols + tol < child_col))
    return violations


def verify_propagation(
    obo_graph: GOGraph,
    selected_terms: List[str],
    real_probs: Optional[np.ndarray] = None,
    n_random_rows: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run True-Path Rule propagation verification on synthetic random probabilities
    and (optionally) a real model probability matrix.
    """
    anc_map, desc_map = build_selected_ancestors(selected_terms, obo_graph)
    n_transitive_pairs = sum(len(v) for v in anc_map.values())

    rng = np.random.default_rng(seed)
    rand_raw = rng.random((n_random_rows, len(selected_terms)), dtype=np.float32)
    rand_before = count_true_path_violations(rand_raw, selected_terms, obo_graph, anc_map)
    rand_prop = propagate_predictions(rand_raw, selected_terms, obo_graph, desc_map)
    rand_after = count_true_path_violations(rand_prop, selected_terms, obo_graph, anc_map)

    result: Dict[str, Any] = {
        "graph_summary": obo_graph.summary(),
        "n_selected_terms": len(selected_terms),
        "n_terms_with_ancestors": len(anc_map),
        "n_terms_with_descendants": len(desc_map),
        "n_transitive_pairs": int(n_transitive_pairs),
        "random_violations_before": int(rand_before),
        "random_violations_after": int(rand_after),
    }

    if real_probs is not None:
        real_before = count_true_path_violations(real_probs, selected_terms, obo_graph, anc_map)
        real_prop = propagate_predictions(real_probs, selected_terms, obo_graph, desc_map)
        real_after = count_true_path_violations(real_prop, selected_terms, obo_graph, anc_map)
        result["real_violations_before"] = int(real_before)
        result["real_violations_after"] = int(real_after)

    return result


def propagate_ground_truth_targets(
    protein_ids: Iterable[str],
    terms_df: Any,
    selected_terms: List[str],
    obo_graph: GOGraph,
) -> np.ndarray:
    """
    Build a True-Path-consistent binary target matrix Y of shape `(n_proteins, len(selected_terms))`
    by propagating ALL direct annotations in `terms_df` upward through the full GO DAG
    before projecting onto `selected_terms` (matching official CAFA `cafaeval` semantics).

    This recovers valid ancestor annotations in `selected_terms` whose direct leaf annotations
    lie in the long tail outside `selected_terms`, and guarantees zero True-Path violations.
    """
    protein_list = [str(pid) for pid in protein_ids]
    prot_to_row = {pid: idx for idx, pid in enumerate(protein_list)}

    canon_to_cols: Dict[str, List[int]] = {}
    for col_idx, term in enumerate(selected_terms):
        canon = obo_graph.normalize_term(term)
        canon_to_cols.setdefault(canon, []).append(col_idx)

    subset = terms_df[terms_df["EntryID"].isin(prot_to_row)]
    term_activates: Dict[str, List[int]] = {}
    for raw_term in subset["term"].unique():
        canon = obo_graph.normalize_term(str(raw_term))
        cols: List[int] = []
        if canon in canon_to_cols:
            cols.extend(canon_to_cols[canon])
        for anc in obo_graph.get_ancestors(canon):
            if anc in canon_to_cols:
                cols.extend(canon_to_cols[anc])
        if cols:
            term_activates[str(raw_term)] = sorted(set(cols))

    Y = np.zeros((len(protein_list), len(selected_terms)), dtype=np.float32)
    for pid, raw_term in zip(subset["EntryID"].astype(str), subset["term"].astype(str)):
        cols = term_activates.get(raw_term)
        if cols:
            Y[prot_to_row[pid], cols] = 1.0

    return Y

