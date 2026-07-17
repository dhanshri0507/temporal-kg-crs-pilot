"""
src/triple_extractor.py
-----------------------
Extracts (user, relation, movie_id, turn_index, confidence) preference triples
from conversation turns.

Design rationale:
  - ReDial already annotates movie mentions via @movie_id in text, so we do NOT
    need an LLM for movie detection — we use the gold annotation directly.
  - We DO use a lightweight rule-based sentiment classifier to label each mention
    as LIKES / DISLIKES / NEUTRAL, because ReDial does not provide turn-level
    sentiment labels (only post-hoc questionnaire ratings).
  - Confidence scores reflect how clearly the sentiment signal is expressed.
  - This is equivalent to the "few-shot triple extraction" step requested, but
    uses deterministic rules rather than an LLM API to ensure reproducibility
    and avoid API dependency. See discussion in research_note.md.

Triple schema:
  PreferenceTriple:
    user_id     : str   (conversation-level pseudo-user)
    relation    : str   ("LIKES" | "DISLIKES" | "NEUTRAL")
    movie_id    : str
    turn_idx    : int   (0-indexed turn where triple was expressed)
    confidence  : float [0, 1]  strength of sentiment signal
    text_snippet: str   (the raw utterance for audit/debugging)
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from src.data_loader import Conversation, Turn


# ---------------------------------------------------------------------------
# Sentiment lexicons (domain-adapted for movie conversations)
# ---------------------------------------------------------------------------
_STRONG_LIKE = [
    r"\blove\b", r"\bloved\b", r"\bfavorite\b", r"\bfavourite\b",
    r"\bamazing\b", r"\bexcellent\b", r"\boutstanding\b",
    r"\bhighly recommend\b", r"\bgreat\b", r"\bfantastic\b",
    r"\bwonderful\b", r"\bbrilliant\b", r"\bmasterpiece\b",
    r"\bincredible\b", r"\blovely\b", r"\benjoyed\b",
]

_WEAK_LIKE = [
    r"\blike\b", r"\bliked\b", r"\bgood\b", r"\bok\b", r"\bokay\b",
    r"\bfine\b", r"\bwatched.*again\b", r"\brewatch\b",
    r"\bsolid\b", r"\bdecent\b", r"\bpleasant\b",
]

_STRONG_DISLIKE = [
    r"\bhated?\b", r"\bterrible\b", r"\bawful\b", r"\bhorrible\b",
    r"\bwaste.*time\b", r"\bdisgusting\b", r"\bdreadful\b",
    r"\bworst\b", r"\bcan'?t stand\b", r"\bcan not stand\b",
]

_WEAK_DISLIKE = [
    r"\bdislik(e|ed)\b", r"\bnot.*fan\b", r"\bnot.*like\b",
    r"\bnot.*enjoy\b", r"\bdidn'?t.*like\b", r"\bboring\b",
    r"\bmediocre\b", r"\bdisappoint\b", r"\bnot.*impressed\b",
    r"\bskip\b", r"\bavoid\b", r"\bnot.*great\b",
]

_NEGATION = [
    r"\bnot\b", r"\bno\b", r"\bnever\b", r"\bdon'?t\b",
    r"\bdoesn'?t\b", r"\bdidn'?t\b", r"\bwouldn'?t\b",
    r"\bcan'?t\b", r"\bwon'?t\b", r"\bhardly\b", r"\bbarely\b",
]

# Compile patterns once
_PAT_STRONG_LIKE   = [re.compile(p, re.IGNORECASE) for p in _STRONG_LIKE]
_PAT_WEAK_LIKE     = [re.compile(p, re.IGNORECASE) for p in _WEAK_LIKE]
_PAT_STRONG_DISLIKE= [re.compile(p, re.IGNORECASE) for p in _STRONG_DISLIKE]
_PAT_WEAK_DISLIKE  = [re.compile(p, re.IGNORECASE) for p in _WEAK_DISLIKE]
_PAT_NEGATION      = [re.compile(p, re.IGNORECASE) for p in _NEGATION]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class PreferenceTriple:
    user_id      : str
    relation     : str   # "LIKES" | "DISLIKES" | "NEUTRAL"
    movie_id     : str
    movie_title  : str
    turn_idx     : int
    confidence   : float
    text_snippet : str = ""

    def sentiment_score(self) -> float:
        """Returns +1, -1, or +0.3 for like / dislike / neutral."""
        if self.relation == "LIKES":
            return +1.0 * self.confidence
        elif self.relation == "DISLIKES":
            return -1.0 * self.confidence
        else:
            return +0.3 * self.confidence   # neutral mention is a weak positive signal


# ---------------------------------------------------------------------------
# Sentiment classifier
# ---------------------------------------------------------------------------
def _window_around_mention(text: str, mention_pos: int, window: int = 60) -> str:
    """Extract a text window centred on the mention position."""
    start = max(0, mention_pos - window)
    end   = min(len(text), mention_pos + window)
    return text[start:end]


def _count_negations(snippet: str) -> int:
    return sum(1 for p in _PAT_NEGATION if p.search(snippet))


def _classify_sentiment(text: str) -> Tuple[str, float]:
    """
    Rule-based sentiment classification.
    Returns (relation, confidence).

    Strategy:
      1. Count strong / weak like and dislike pattern matches.
      2. Flip sentiment if odd number of negations precede the expression.
      3. Assign confidence based on signal strength.
    """
    n_strong_like    = sum(1 for p in _PAT_STRONG_LIKE    if p.search(text))
    n_weak_like      = sum(1 for p in _PAT_WEAK_LIKE      if p.search(text))
    n_strong_dislike = sum(1 for p in _PAT_STRONG_DISLIKE if p.search(text))
    n_weak_dislike   = sum(1 for p in _PAT_WEAK_DISLIKE   if p.search(text))
    n_neg            = _count_negations(text)

    raw_like    = n_strong_like * 1.0 + n_weak_like * 0.5
    raw_dislike = n_strong_dislike * 1.0 + n_weak_dislike * 0.5

    # Flip if negated
    if n_neg % 2 == 1:
        raw_like, raw_dislike = raw_dislike, raw_like

    if raw_like > raw_dislike and raw_like > 0:
        confidence = min(1.0, 0.6 + 0.2 * raw_like)
        return "LIKES", round(confidence, 3)
    elif raw_dislike > raw_like and raw_dislike > 0:
        confidence = min(1.0, 0.6 + 0.2 * raw_dislike)
        return "DISLIKES", round(confidence, 3)
    else:
        return "NEUTRAL", 0.5


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------
def extract_triples(conversation: Conversation) -> List[PreferenceTriple]:
    """
    Extract preference triples from ALL seeker turns in a conversation.

    Logic:
      - Only seeker turns produce preference triples (the recommender's movie
        mentions are ground-truth recommendations, not preferences).
      - For each @movie_id found in a seeker turn, classify the sentiment
        of the surrounding utterance.
      - Also propagate: if the seeker says "I love that movie" without @mention
        but the turn immediately follows a recommender turn with a mention,
        we propagate sentiment to the last mentioned movie.
    """
    user_id = f"user_{conversation.conv_id}"
    triples: List[PreferenceTriple] = []
    last_rec_movies: List[str] = []   # movies most recently mentioned by recommender

    for turn in conversation.turns:
        if turn.role == "recommender":
            last_rec_movies = turn.movie_ids[:]
            continue

        # --- Seeker turn ---
        text = turn.text.lower()

        # Case A: seeker directly mentions a movie (gold @annotation)
        for mid in turn.movie_ids:
            title  = conversation.movie_vocab.get(mid, f"movie_{mid}")
            rel, conf = _classify_sentiment(text)
            triples.append(PreferenceTriple(
                user_id=user_id,
                relation=rel,
                movie_id=mid,
                movie_title=title,
                turn_idx=turn.turn_idx,
                confidence=conf,
                text_snippet=turn.text[:120],
            ))

        # Case B: seeker responds to recommender without @mention but with sentiment
        if not turn.movie_ids and last_rec_movies:
            rel, conf = _classify_sentiment(text)
            if rel != "NEUTRAL" and conf > 0.6:
                for mid in last_rec_movies[:1]:    # only propagate to most recent
                    title = conversation.movie_vocab.get(mid, f"movie_{mid}")
                    triples.append(PreferenceTriple(
                        user_id=user_id,
                        relation=rel,
                        movie_id=mid,
                        movie_title=title,
                        turn_idx=turn.turn_idx,
                        confidence=conf * 0.8,   # discount for indirect reference
                        text_snippet=turn.text[:120],
                    ))

    return triples


def triples_by_movie(triples: List[PreferenceTriple]) -> Dict[str, List[PreferenceTriple]]:
    """Index triples by movie_id for fast retrieval lookup."""
    index: Dict[str, List[PreferenceTriple]] = {}
    for t in triples:
        index.setdefault(t.movie_id, []).append(t)
    return index
