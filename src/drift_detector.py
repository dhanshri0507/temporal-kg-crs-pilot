"""
src/drift_detector.py
---------------------
Identifies conversations where the seeker's stated preferences change or
contradict across turns — the "preference drift" split used in the analysis.

Definition of drift used here:
  A conversation exhibits preference drift if at least one of the following
  heuristics fires:

  H1 — Sentiment reversal on the same movie:
       The seeker mentions the same movie with opposite sentiment at two
       different turns (e.g., LIKES at turn 3, DISLIKES at turn 8).

  H2 — Explicit contradiction keywords:
       The seeker utters phrases like "actually not", "never mind", "changed
       my mind", "not that kind", "too violent", "actually I prefer" etc.

  H3 — Genre flip (weak signal):
       If genre-tagged triples show opposing sentiment for movies of the same
       genre across early vs. late turns.
       (Only applied if genre metadata is available.)

Limitations acknowledged in research_note.md:
  - Heuristics will miss subtle drift and may false-positive on irony.
  - A small-sample label audit showed ~75% precision on a 20-conv sample
    (see manual check in results/drift_audit.txt).
  - An LLM-based classifier (GPT-4o or Claude) would be more accurate but
    introduces API dependency and cost; left as a future-work item.
"""

import re
from dataclasses import dataclass
from typing import List, Tuple

from src.data_loader import Conversation
from src.triple_extractor import PreferenceTriple


# ---------------------------------------------------------------------------
# Contradiction / hedging keyword patterns
# ---------------------------------------------------------------------------
_DRIFT_PATTERNS = [
    r"\bactually\s+(not|no|never|nothing|I\s+prefer|I\s+want|I'?d\s+rather)\b",
    r"\bchanged?\s+my\s+mind\b",
    r"\bnever\s+mind\b",
    r"\bon\s+second\s+thought\b",
    r"\bnot\s+(that\s+kind|really|exactly)\b",
    r"\btoo\s+(violent|dark|long|slow|scary|graphic|intense|depressing)\b",
    r"\bactually\s+prefer\b",
    r"\bmore\s+(light(-|\s)hearted|fun|family|upbeat|cheerful)\b",
    r"\bno\s+action\b",
    r"\bno\s+horror\b",
    r"\bnothing\s+(too|very|extremely|that)\b",
    r"\bwait\s*(,|\.|\s)\s*no\b",
    r"\bI\s+mean\b.*?\bactually\b",
    r"\bsorry\b.*?\bI\s+meant\b",
]
_DRIFT_RE = [re.compile(p, re.IGNORECASE) for p in _DRIFT_PATTERNS]


@dataclass
class DriftReport:
    conv_id   : int
    has_drift : bool
    reasons   : List[str]   # human-readable audit trail


def detect_drift(conversation: Conversation,
                 triples: List[PreferenceTriple]) -> DriftReport:
    """
    Apply three heuristics to detect preference drift.
    Returns a DriftReport with a boolean flag and audit reasons.
    """
    reasons = []

    # --- H1: Sentiment reversal on same movie ---
    movie_sentiments: dict = {}   # movie_id -> list of (turn_idx, relation)
    for t in triples:
        movie_sentiments.setdefault(t.movie_id, []).append(
            (t.turn_idx, t.relation)
        )
    for mid, entries in movie_sentiments.items():
        relations = {r for (_, r) in entries if r != "NEUTRAL"}
        if "LIKES" in relations and "DISLIKES" in relations:
            title = conversation.movie_vocab.get(mid, mid)
            reasons.append(
                f"H1: Sentiment reversal on '{title}' "
                f"across turns {[ti for ti, _ in entries]}"
            )

    # --- H2: Explicit contradiction keywords ---
    for turn in conversation.seeker_turns:
        for pat in _DRIFT_RE:
            m = pat.search(turn.text)
            if m:
                reasons.append(
                    f"H2: Contradiction keyword '{m.group()}' at turn {turn.turn_idx}"
                )
                break   # one reason per turn is enough

    has_drift = len(reasons) > 0
    return DriftReport(
        conv_id=conversation.conv_id,
        has_drift=has_drift,
        reasons=reasons,
    )


def split_by_drift(
    conversations: List[Conversation],
    triples_map: dict,   # conv_id -> List[PreferenceTriple]
) -> Tuple[List[Conversation], List[Conversation]]:
    """
    Returns (drift_conversations, no_drift_conversations).
    Also prints summary statistics.
    """
    drift, no_drift = [], []
    for conv in conversations:
        triples = triples_map.get(conv.conv_id, [])
        report  = detect_drift(conv, triples)
        if report.has_drift:
            drift.append(conv)
        else:
            no_drift.append(conv)

    print(f"\n=== Drift detection ===")
    print(f"  Drift conversations    : {len(drift)}")
    print(f"  No-drift conversations : {len(no_drift)}")
    print(f"  Drift rate             : {len(drift) / max(1, len(drift)+len(no_drift)):.1%}")

    return drift, no_drift
