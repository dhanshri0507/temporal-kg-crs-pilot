"""
src/data_loader.py
------------------
Downloads and parses the ReDial conversational movie recommendation dataset.

Primary source: HuggingFace Hub — recwizard/redial
  (mirrors the original Li et al. NeurIPS 2018 dataset)

License and Terms of Use:
  The ReDial dataset is released by the Montreal Institute for Learning Algorithms (MILA).
  Usage terms and license details are available on the official project site:
  https://redialdata.github.io/website/

Fallback: raw GitHub URLs (ReDialData/website, data branch)

ReDial conversation schema (as served by HuggingFace):
  Each example has fields from the original JSON:
    - conversationId
    - messages        : list of {senderWorkerId, text, timeOffset}
    - movieMentions   : dict {movie_id_str -> movie_title}
    - initiatorWorkerId   (seeker)
    - respondentWorkerId  (recommender)
    - initiatorQuestions / respondentQuestions :
        {movie_id -> {liked: int, seen: int, suggested: int}}

Ground-truth recommendation = movies where respondentQuestions[mid]["suggested"] == 1
OR (fallback) movies mentioned in recommender turns if respondentQuestions is empty.
"""

import json
import os
import re
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from tqdm import tqdm

RAW_DIR       = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Fallback GitHub URLs (tried if HF fails)
_FALLBACK_URLS = [
    "https://raw.githubusercontent.com/ReDialData/website/data/train_data.jsonl",
    "https://raw.githubusercontent.com/ReDialData/website/data/train_data.json",
    "https://raw.githubusercontent.com/JasonForJoy/MIC/master/data/redial/train_data.jsonl",
]

_MOVIE_REF_RE = re.compile(r"@(\d+)")


# ---------------------------------------------------------------------------
# Conversation data structures
# ---------------------------------------------------------------------------
class Turn:
    def __init__(self, turn_idx: int, speaker: str, role: str,
                 text: str, movie_ids: List[str]):
        self.turn_idx  = turn_idx
        self.speaker   = speaker
        self.role      = role        # "seeker" | "recommender"
        self.text      = text
        self.movie_ids = movie_ids   # movie IDs @-mentioned in this turn


class Conversation:
    def __init__(self, conv_id: int, turns: List[Turn],
                 movie_vocab: Dict[str, str],
                 gt_movie_ids: List[str],
                 seeker_id: str, rec_id: str):
        self.conv_id      = conv_id
        self.turns        = turns
        self.movie_vocab  = movie_vocab    # movie_id -> title
        self.gt_movie_ids = gt_movie_ids   # ground-truth recommended movies
        self.seeker_id    = seeker_id
        self.rec_id       = rec_id

    @property
    def n_turns(self):
        return len(self.turns)

    @property
    def seeker_turns(self):
        return [t for t in self.turns if t.role == "seeker"]

    @property
    def rec_turns(self):
        return [t for t in self.turns if t.role == "recommender"]


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _extract_movie_ids_from_text(text: str) -> List[str]:
    return _MOVIE_REF_RE.findall(text)


def _clean_text(text: str) -> str:
    return _MOVIE_REF_RE.sub("", text).strip()


def _parse_raw_dict(raw: dict) -> Optional[Conversation]:
    """Parse one raw ReDial dict into a Conversation. Returns None if unusable."""
    conv_id   = int(raw.get("conversationId", 0))
    messages  = raw.get("messages", [])
    seeker_id = str(raw.get("initiatorWorkerId", ""))
    rec_id    = str(raw.get("respondentWorkerId", ""))

    # movie_vocab: normalize keys to strings
    mv_raw = raw.get("movieMentions", {})
    if isinstance(mv_raw, dict):
        movie_vocab = {str(k): str(v) for k, v in mv_raw.items()}
    else:
        movie_vocab = {}

    # Ground truth: movies suggested by recommender
    gt_set = set()
    resp_q = raw.get("respondentQuestions", {}) or {}
    for mid, q in resp_q.items():
        if isinstance(q, dict) and q.get("suggested", 0) == 1:
            gt_set.add(str(mid))

    turns: List[Turn] = []
    for idx, msg in enumerate(messages):
        sender   = str(msg.get("senderWorkerId", ""))
        text_raw = msg.get("text", "") or ""
        mentioned = _extract_movie_ids_from_text(text_raw)
        clean_txt = _clean_text(text_raw)
        role      = "seeker" if sender == seeker_id else "recommender"

        # Fallback gt: all movies mentioned by recommender
        if role == "recommender" and not gt_set:
            gt_set.update(mentioned)

        turns.append(Turn(
            turn_idx  = idx,
            speaker   = sender,
            role      = role,
            text      = clean_txt,
            movie_ids = mentioned,
        ))

    if not turns or not gt_set:
        return None

    return Conversation(
        conv_id      = conv_id,
        turns        = turns,
        movie_vocab  = movie_vocab,
        gt_movie_ids = list(gt_set),
        seeker_id    = seeker_id,
        rec_id       = rec_id,
    )


# ---------------------------------------------------------------------------
# HuggingFace direct download (primary)
# ---------------------------------------------------------------------------
def _download_from_huggingface_direct(dest: Path) -> List[Conversation]:
    """Download ReDial train.jsonl from HF resolve URL directly."""
    import requests
    url = "https://huggingface.co/datasets/recwizard/redial/resolve/main/train.jsonl"
    print(f"  Downloading ReDial raw JSONL directly from HuggingFace Hub:\n    {url}")
    try:
        resp = requests.get(url, stream=True, timeout=60)
        if resp.status_code != 200:
            print(f"  ✗ HF Direct download failed: HTTP {resp.status_code}")
            return []
        
        # Stream to destination
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True,
            desc="Downloading ReDial", leave=False
        ) as bar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
        
        print(f"  ✓ Downloaded raw data to {dest}")
        return _load_from_jsonl(dest)
    except Exception as e:
        print(f"  ✗ HF Direct download failed: {e}")
        return []


# ---------------------------------------------------------------------------
# Fallback: JSONL file loader
# ---------------------------------------------------------------------------
def _load_from_jsonl(filepath: Path) -> List[Conversation]:
    conversations = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw  = json.loads(line)
                conv = _parse_raw_dict(raw)
                if conv is not None:
                    conversations.append(conv)
            except json.JSONDecodeError:
                continue
    return conversations


def _try_download_fallback() -> List[Conversation]:
    """Try downloading from known fallback URLs."""
    import requests
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / "train_data.jsonl"

    for url in _FALLBACK_URLS:
        print(f"  Trying URL: {url}")
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200 and len(resp.content) > 1000:
                with open(dest, "wb") as f:
                    f.write(resp.content)
                convs = _load_from_jsonl(dest)
                if convs:
                    print(f"  Downloaded and parsed {len(convs)} conversations")
                    return convs
        except Exception as e:
            print(f"  Failed: {e}")

    return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def download_redial(data_dir: str = "data/raw") -> List[Conversation]:
    """
    Load ReDial conversations. Tries in order:
      1. Local JSONL file in data_dir (if already downloaded)
      2. HuggingFace Hub direct download
      3. Fallback GitHub URLs
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    local_file = RAW_DIR / "train_data.jsonl"

    print("\n=== Loading ReDial dataset ===")

    # 1) Try local file first (fastest, reproducible)
    if local_file.exists() and local_file.stat().st_size > 10_000:
        print(f"  Found local file: {local_file} ({local_file.stat().st_size // 1024} KB)")
        convs = _load_from_jsonl(local_file)
        if convs:
            print(f"  Loaded {len(convs)} conversations from local file")
            return convs

    # 2) HuggingFace Hub direct download
    convs = _download_from_huggingface_direct(local_file)
    if convs:
        return convs

    # 3) URL fallback
    convs = _try_download_fallback()
    if convs:
        return convs

    raise RuntimeError(
        "Could not load ReDial dataset from any source.\n"
        "Manual fix: download train_data.jsonl from\n"
        "  https://huggingface.co/datasets/recwizard/redial\n"
        "and place it in data/raw/train_data.jsonl"
    )


def create_pilot_subset(
    conversations: List[Conversation],
    n: int = 100,
    min_turns: int = 5,
    seed: int = 42,
) -> List[Conversation]:
    """Stratified subset by conversation length."""
    rng = random.Random(seed)

    valid = [
        c for c in conversations
        if c.n_turns >= min_turns
        and any(t.movie_ids for t in c.seeker_turns)
        and c.gt_movie_ids
    ]

    short  = [c for c in valid if 5  <= c.n_turns <= 8]
    medium = [c for c in valid if 9  <= c.n_turns <= 14]
    long_  = [c for c in valid if c.n_turns >= 15]

    n_short  = min(int(n * 0.30), len(short))
    n_long   = min(int(n * 0.30), len(long_))
    n_medium = min(n - n_short - n_long, len(medium))

    sample = (
        rng.sample(short,  n_short)  +
        rng.sample(medium, n_medium) +
        rng.sample(long_,  n_long)
    )
    rng.shuffle(sample)

    print(f"\n=== Pilot subset ===")
    print(f"  Valid conversations : {len(valid)}")
    print(f"  Short  (5-8 turns) : {n_short}")
    print(f"  Medium (9-14 turns): {n_medium}")
    print(f"  Long   (15+ turns) : {n_long}")
    print(f"  Total selected     : {len(sample)}")
    return sample


def build_global_movie_vocab(conversations: List[Conversation]) -> Dict[str, str]:
    """Collect all (movie_id -> title) pairs seen in the subset."""
    vocab: Dict[str, str] = {}
    for c in conversations:
        vocab.update(c.movie_vocab)
    return vocab
