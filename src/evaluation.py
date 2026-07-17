"""
src/evaluation.py
-----------------
Evaluation metrics for the retrieval pilot study.

Metrics implemented:
  - Recall@K    : fraction of evaluation queries where GT movie is in top-K
  - NDCG@K      : normalized discounted cumulative gain at rank K
  - MRR         : mean reciprocal rank

All functions operate on ranked lists of movie_ids vs. a ground-truth set.

Note on ground truth:
  Each recommender turn may mention MULTIPLE movies. We treat the full set
  as the ground truth for that turn. A retrieval is a "hit" if ANY GT movie
  appears in the top-K candidates.

Note on candidate pool:
  The candidate pool is all movies in the pilot subset's vocabulary. This is
  intentionally small (~500-2000 movies) — large enough to be non-trivial,
  small enough that a pilot study with N=100 conversations has interpretable
  results. At production scale, the pool would be ~50K movies.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import numpy as np


# ---------------------------------------------------------------------------
# Per-query result record
# ---------------------------------------------------------------------------
@dataclass
class QueryResult:
    conv_id        : int
    query_turn     : int
    gt_movie_ids   : List[str]
    ranked_baseline: List[str]   # top-K from baseline
    ranked_temporal: List[str]   # top-K from temporal retriever

    # Computed metrics (filled by evaluate_query)
    recall_k_base  : Dict[int, float] = field(default_factory=dict)
    ndcg_k_base    : Dict[int, float] = field(default_factory=dict)
    recall_k_temp  : Dict[int, float] = field(default_factory=dict)
    ndcg_k_temp    : Dict[int, float] = field(default_factory=dict)
    mrr_base       : float = 0.0
    mrr_temp       : float = 0.0


# ---------------------------------------------------------------------------
# Core metric functions
# ---------------------------------------------------------------------------
def recall_at_k(ranked: List[str], gt: Set[str], k: int) -> float:
    """
    Recall@K = 1 if any GT movie appears in the first K positions, else 0.
    (Binary relevance; consistent with standard CRS evaluation.)
    """
    top_k = set(ranked[:k])
    return float(bool(top_k & gt))


def dcg_at_k(ranked: List[str], gt: Set[str], k: int) -> float:
    """Discounted Cumulative Gain @ K with binary relevance."""
    dcg = 0.0
    for i, mid in enumerate(ranked[:k]):
        if mid in gt:
            dcg += 1.0 / np.log2(i + 2)   # position is 1-indexed: log2(rank+1)
    return dcg


def idcg_at_k(n_relevant: int, k: int) -> float:
    """Ideal DCG: best possible ordering given n_relevant relevant items."""
    n = min(n_relevant, k)
    return sum(1.0 / np.log2(i + 2) for i in range(n))


def ndcg_at_k(ranked: List[str], gt: Set[str], k: int) -> float:
    """Normalised DCG @ K."""
    ideal = idcg_at_k(len(gt), k)
    if ideal < 1e-12:
        return 0.0
    return dcg_at_k(ranked, gt, k) / ideal


def reciprocal_rank(ranked: List[str], gt: Set[str]) -> float:
    """1 / rank of first relevant result (0 if not found)."""
    for i, mid in enumerate(ranked):
        if mid in gt:
            return 1.0 / (i + 1)
    return 0.0


# ---------------------------------------------------------------------------
# Per-query evaluation
# ---------------------------------------------------------------------------
def evaluate_query(result: QueryResult, k_values: List[int] = (1, 5, 10)) -> QueryResult:
    """Fill in metric fields for one QueryResult."""
    gt_set = set(result.gt_movie_ids)

    for k in k_values:
        result.recall_k_base[k] = recall_at_k(result.ranked_baseline, gt_set, k)
        result.ndcg_k_base[k]   = ndcg_at_k(result.ranked_baseline, gt_set, k)
        result.recall_k_temp[k] = recall_at_k(result.ranked_temporal, gt_set, k)
        result.ndcg_k_temp[k]   = ndcg_at_k(result.ranked_temporal, gt_set, k)

    result.mrr_base = reciprocal_rank(result.ranked_baseline, gt_set)
    result.mrr_temp = reciprocal_rank(result.ranked_temporal, gt_set)
    return result


# ---------------------------------------------------------------------------
# Aggregate metrics over a collection of results
# ---------------------------------------------------------------------------
@dataclass
class AggregateMetrics:
    name          : str
    n_queries     : int
    recall_at_k   : Dict[int, float]   # k -> mean recall
    ndcg_at_k     : Dict[int, float]
    mrr           : float

    def to_dict(self) -> dict:
        out = {"name": self.name, "n_queries": self.n_queries, "mrr": round(self.mrr, 4)}
        for k, v in self.recall_at_k.items():
            out[f"recall@{k}"] = round(v, 4)
        for k, v in self.ndcg_at_k.items():
            out[f"ndcg@{k}"] = round(v, 4)
        return out

    def __str__(self) -> str:
        parts = [f"  {self.name} (n={self.n_queries})"]
        for k in sorted(self.recall_at_k.keys()):
            parts.append(
                f"    Recall@{k}={self.recall_at_k[k]:.4f}  "
                f"NDCG@{k}={self.ndcg_at_k[k]:.4f}"
            )
        parts.append(f"    MRR={self.mrr:.4f}")
        return "\n".join(parts)


def aggregate_results(
    results    : List[QueryResult],
    retriever  : str,           # "baseline" or "temporal"
    label      : str,
    k_values   : List[int] = (1, 5, 10),
) -> AggregateMetrics:
    """Aggregate per-query metrics into a mean-metric summary."""
    if not results:
        return AggregateMetrics(
            name=label, n_queries=0,
            recall_at_k={k: 0.0 for k in k_values},
            ndcg_at_k={k: 0.0 for k in k_values},
            mrr=0.0,
        )

    recall_by_k: Dict[int, List[float]] = {k: [] for k in k_values}
    ndcg_by_k  : Dict[int, List[float]] = {k: [] for k in k_values}
    mrrs: List[float] = []

    for r in results:
        for k in k_values:
            if retriever == "baseline":
                recall_by_k[k].append(r.recall_k_base.get(k, 0.0))
                ndcg_by_k[k].append(r.ndcg_k_base.get(k, 0.0))
            else:
                recall_by_k[k].append(r.recall_k_temp.get(k, 0.0))
                ndcg_by_k[k].append(r.ndcg_k_temp.get(k, 0.0))

        mrrs.append(r.mrr_base if retriever == "baseline" else r.mrr_temp)

    return AggregateMetrics(
        name=label,
        n_queries=len(results),
        recall_at_k={k: float(np.mean(v)) for k, v in recall_by_k.items()},
        ndcg_at_k  ={k: float(np.mean(v)) for k, v in ndcg_by_k.items()},
        mrr=float(np.mean(mrrs)),
    )


def per_conversation_scores(
    results   : List[QueryResult],
    retriever : str,
    k         : int = 5,
) -> Dict[int, float]:
    """
    Return a dict of {conv_id -> mean_recall@k} for statistical testing.
    Groups multiple queries from the same conversation and averages.
    """
    from collections import defaultdict
    conv_scores = defaultdict(list)
    for r in results:
        val = r.recall_k_base[k] if retriever == "baseline" else r.recall_k_temp[k]
        conv_scores[r.conv_id].append(val)
    return {cid: float(np.mean(v)) for cid, v in conv_scores.items()}
