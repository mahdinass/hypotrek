"""Small shared helpers: ids, time, canonical JSON, hashing, text similarity."""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_ID_PREFIXES = {
    "dataset": "ds",
    "study": "st",
    "hypothesis": "hy",
    "run": "run",
    "holdout": "he",
    "finding": "fi",
    "note": "no",
    "model": "md",
    "agent": "ag",
    "review": "rv",
    "freeze": "fz",
    "task": "tk",
}


def new_id(kind: str) -> str:
    """Return a short random id such as ``run_3f9a1c2b``."""
    return f"{_ID_PREFIXES[kind]}_{secrets.token_hex(4)}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def clean_floats(obj: Any) -> Any:
    """Recursively replace NaN/inf with None so the result is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, dict):
        return {k: clean_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_floats(v) for v in obj]
    return obj


def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for hashing and signatures."""
    return json.dumps(clean_floats(obj), sort_keys=True, separators=(",", ":"), default=_default)


def dumps(obj: Any) -> str:
    return json.dumps(clean_floats(obj), default=_default)


def loads(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "with",
        "by",
        "is",
        "are",
        "be",
        "will",
        "that",
        "this",
        "it",
        "as",
        "at",
        "from",
        "than",
        "then",
        "we",
        "our",
        "model",
        "models",
        "feature",
        "features",
        "improve",
        "improves",
        "improvement",
        "using",
        "use",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in _STOPWORDS and len(t) > 1]


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def round_floats(obj: Any, ndigits: int = 5) -> Any:
    """Round floats for compact, readable tool output."""
    if isinstance(obj, float):
        return round(obj, ndigits) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, ndigits) for v in obj]
    return obj
