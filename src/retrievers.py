"""
src/retrievers.py
-----------------
Two retrieval systems compared in the pilot study:

BASELINE — EmbeddingRetriever
  Encodes all seeker utterances up to turn t into a single mean-pooled
  sentence embedding, then ranks candidate movies by cosine similarity.
  No temporal information is used.

PROPOSED — TemporalRetriever
  Uses the same embedding backbone, but rescores candidates using an
  exponential decay function applied to each movie's preference triples:

      score(m) = cosine_sim(context_emb, movie_emb)
               * temporal_bonus(m, triples, current_turn, lambda)

  where:
      temporal_bonus(m) = 1 + Σ_t [ sentiment_score(t) * exp(-λ * Δt) ]
                          for all triples mentioning movie m

  If a movie has no triples, temporal_bonus = 1.0 (falls back to semantic).
  If temporal_bonus ≤ 0, we clip to a small ε to avoid zeroing out semantic
  signal for disliked movies (a conservative design choice; see note).

  Three λ values are tested: 0.1 (slow decay), 0.3 (medium), 0.7 (fast).

Design note on multiplicative fusion:
  The multiplicative formula was chosen because it requires both semantic
  relevance AND temporal preference alignment, without needing a validation
  set to tune additive weights. The 1 + Σ form ensures that movies with no
  preference triples are scored identically to the baseline (temporal_bonus=1),
  making the comparison clean.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from src.data_loader import Conversation
from src.triple_extractor import PreferenceTriple


# ---------------------------------------------------------------------------
# Shared embedding model (loaded once)
# ---------------------------------------------------------------------------
_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingCache:
    """Singleton-like cache so we load the model only once."""
    _model: Optional[SentenceTransformer] = None

    @classmethod
    def get_model(cls) -> SentenceTransformer:
        if cls._model is None:
            print(f"  Loading embedding model: {_MODEL_NAME} …")
            cls._model = SentenceTransformer(_MODEL_NAME)
            print("  ✓ Model loaded")
        return cls._model

    @classmethod
    def encode(cls, texts: List[str], batch_size: int = 64) -> np.ndarray:
        model = cls.get_model()
        return model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,   # unit-norm → cosine = dot product
        )


# ---------------------------------------------------------------------------
# Movie index (shared between both retrievers)
# ---------------------------------------------------------------------------
class MovieIndex:
    """
    Pre-computes and caches embeddings for all candidate movies.

    The text representation of movie m is: "{title}"
    (We keep it minimal because ReDial does not provide genre/plot metadata
    in the conversation JSON; enriching with TMDB data is a future extension.)
    """
    def __init__(self, movie_vocab: Dict[str, str]):
        """
        movie_vocab: dict mapping movie_id -> movie_title
        """
        self.ids     = list(movie_vocab.keys())
        self.titles  = [movie_vocab[mid] for mid in self.ids]
        self.id2idx  = {mid: i for i, mid in enumerate(self.ids)}

        print(f"  Building movie index for {len(self.ids)} movies …")
        self.embeddings = EmbeddingCache.encode(self.titles)  # (N, d)
        print(f"  ✓ Movie index built — shape: {self.embeddings.shape}")

    def cosine_scores(self, query_emb: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query_emb (1, d) and all movies.
        Since embeddings are unit-normalized, this is just a dot product.
        """
        return self.embeddings @ query_emb   # (N,)


# ---------------------------------------------------------------------------
# Context encoding helpers
# ---------------------------------------------------------------------------
def _encode_context_upto(
    conversation: Conversation,
    up_to_turn: int,
) -> np.ndarray:
    """
    Encode all seeker utterances with turn_idx < up_to_turn
    as a mean-pooled embedding.

    Returns a unit-norm vector (d,) or zeros if no seeker text available.
    """
    texts = [
        t.text for t in conversation.seeker_turns
        if t.turn_idx < up_to_turn and t.text.strip()
    ]
    if not texts:
        return np.zeros(384)

    embs = EmbeddingCache.encode(texts)     # (k, d)
    mean = embs.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm < 1e-10:
        return mean
    return mean / norm


# ---------------------------------------------------------------------------
# Temporal bonus computation
# ---------------------------------------------------------------------------
def _temporal_bonus(
    movie_id: str,
    triples_by_movie: Dict[str, List[PreferenceTriple]],
    current_turn: int,
    lambda_val: float,
    epsilon: float = 0.05,
) -> float:
    """
    Compute temporal bonus for movie m at current_turn.

    bonus = 1 + Σ [ sentiment_score(triple) * exp(-λ * (current_turn - t.turn_idx)) ]

    The '1 +' offset ensures movies with no triples get bonus = 1.0 (unchanged).
    Clipped to [epsilon, inf) to avoid zeroing semantic signal for disliked movies.
    """
    triples = triples_by_movie.get(movie_id, [])
    if not triples:
        return 1.0

    bonus_sum = 0.0
    for triple in triples:
        delta_t = max(0, current_turn - triple.turn_idx)
        decay   = math.exp(-lambda_val * delta_t)
        bonus_sum += triple.sentiment_score() * decay

    bonus = 1.0 + bonus_sum
    return max(epsilon, bonus)


# ---------------------------------------------------------------------------
# Retrieval query structures
# ---------------------------------------------------------------------------
class RetrievalQuery:
    """Bundles all inputs needed for a single retrieval call."""
    def __init__(self,
                 conv_id      : int,
                 query_turn   : int,           # turn at which we retrieve
                 query_emb    : np.ndarray,
                 gt_movie_ids : List[str],
                 triples_by_movie: Dict[str, List[PreferenceTriple]]):
        self.conv_id          = conv_id
        self.query_turn       = query_turn
        self.query_emb        = query_emb
        self.gt_movie_ids     = gt_movie_ids
        self.triples_by_movie = triples_by_movie


# ---------------------------------------------------------------------------
# Baseline retriever
# ---------------------------------------------------------------------------
class EmbeddingRetriever:
    """
    Static embedding-based retriever (baseline).
    Encodes conversation context as mean-pooled seeker embeddings,
    ranks by cosine similarity — NO temporal information.
    """
    name = "Embedding Baseline"

    def __init__(self, movie_index: MovieIndex):
        self.index = movie_index

    def retrieve(self, query: RetrievalQuery, k: int = 5) -> List[str]:
        """Returns top-k movie_ids ranked by cosine similarity."""
        scores = self.index.cosine_scores(query.query_emb)   # (N,)
        top_k  = np.argsort(scores)[::-1][:k]
        return [self.index.ids[i] for i in top_k]

    def score_all(self, query: RetrievalQuery) -> np.ndarray:
        """Return raw cosine scores for all movies (for NDCG computation)."""
        return self.index.cosine_scores(query.query_emb)


# ---------------------------------------------------------------------------
# Temporal retriever
# ---------------------------------------------------------------------------
class TemporalRetriever:
    """
    Temporal KG-augmented retriever.

    Rescores cosine similarity with an exponential decay bonus derived from
    per-movie preference triples extracted from the conversation history.

    score(m) = cosine_sim(context_emb, movie_emb) * temporal_bonus(m)

    Three lambda values can be tested:
      λ = 0.1  — slow decay  (long memory, penalizes only distant history)
      λ = 0.3  — medium decay (moderate recency bias)
      λ = 0.7  — fast decay  (strong recency bias, nearly sliding window)
    """
    name = "Temporal KG Retriever"

    def __init__(self, movie_index: MovieIndex, lambda_val: float = 0.3):
        self.index      = movie_index
        self.lambda_val = lambda_val
        self.name       = f"Temporal KG (λ={lambda_val})"

    def score_all(self, query: RetrievalQuery) -> np.ndarray:
        """Compute temporal-rescored scores for all candidate movies."""
        sem_scores = self.index.cosine_scores(query.query_emb)   # (N,)

        bonuses = np.array([
            _temporal_bonus(
                mid,
                query.triples_by_movie,
                query.query_turn,
                self.lambda_val,
            )
            for mid in self.index.ids
        ])

        return sem_scores * bonuses    # element-wise

    def retrieve(self, query: RetrievalQuery, k: int = 5) -> List[str]:
        """Returns top-k movie_ids ranked by temporal-rescored similarity."""
        scores = self.score_all(query)
        top_k  = np.argsort(scores)[::-1][:k]
        return [self.index.ids[i] for i in top_k]


# ---------------------------------------------------------------------------
# Query builder  (used by evaluation loop)
# ---------------------------------------------------------------------------
def build_queries(
    conversation: Conversation,
    triples_by_movie_idx: Dict[str, List[PreferenceTriple]],
) -> List[RetrievalQuery]:
    """
    Build one RetrievalQuery per recommender turn that has a ground-truth movie.

    At each recommender turn t_rec, we:
      1. Take conversation history up to t_rec (exclusive).
      2. Encode seeker utterances as context embedding.
      3. Use triples extracted from turns < t_rec.
      4. Ground truth = all movies the recommender mentions in this turn.
    """
    queries = []
    rec_turns = [t for t in conversation.turns if t.role == "recommender"]

    for rt in rec_turns:
        gt_movies = rt.movie_ids   # movies recommender mentions this turn

        # Only create a query if there is a GT movie to evaluate against
        if not gt_movies:
            continue

        # Context: seeker utterances BEFORE this recommender turn
        context_emb = _encode_context_upto(conversation, rt.turn_idx)

        # Triples: only from turns BEFORE this recommender turn
        turn_filtered_triples: Dict[str, List[PreferenceTriple]] = {}
        for mid, ts in triples_by_movie_idx.items():
            past_ts = [t for t in ts if t.turn_idx < rt.turn_idx]
            if past_ts:
                turn_filtered_triples[mid] = past_ts

        queries.append(RetrievalQuery(
            conv_id          = conversation.conv_id,
            query_turn       = rt.turn_idx,
            query_emb        = context_emb,
            gt_movie_ids     = gt_movies,
            triples_by_movie = turn_filtered_triples,
        ))

    return queries
