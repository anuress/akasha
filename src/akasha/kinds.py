"""Document kind vocabulary."""
from __future__ import annotations

KINDS = ("reference", "plan", "spec", "finding", "review", "progress",
         "decision", "convention", "gotcha", "log")
ALIASES = {"findings": "finding"}


def canonical_kind(kind: str) -> str:
    """Resolve aliases and reject kinds outside the vocabulary."""
    kind = ALIASES.get(kind, kind)
    if kind not in KINDS:
        raise ValueError(f"unknown kind: {kind!r}. Allowed kinds: {', '.join(KINDS)}.")
    return kind
