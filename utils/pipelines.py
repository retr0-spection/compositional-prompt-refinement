"""
utils/pipelines.py

Single source of truth for the four conditioning pipelines in the four-pipeline
rerun: their canonical keys, display labels, plotting order and colours, and
the aliases older experiments used for the same thing.

Every comparison, table and figure in the rerun shows all four, in this order,
with raw (the unmodified user prompt) as the control:

    raw  ->  llama  ->  llada  ->  llada_poe

Older scripts used three different naming schemes for the same conditions
(``raw_clip/ar_clip/llada_clip``, ``raw/ar/llada_single/llada_poe`` and
``raw/single/poe``). ``canonical()`` maps any of them onto the keys here so
cached results from earlier runs can be read without renaming files.
"""

from __future__ import annotations

from typing import Iterable

# Canonical order. Raw is always first: it is the control/baseline.
PIPELINES: tuple[str, ...] = ("raw", "llama", "llada", "llada_poe")
BASELINE: str = "raw"
REWRITERS: tuple[str, ...] = tuple(p for p in PIPELINES if p != BASELINE)

LABELS: dict[str, str] = {
    "raw": "Raw (control)",
    "llama": "Llama 3.1",
    "llada": "LLaDA",
    "llada_poe": "LLaDA PoE",
}

SHORT_LABELS: dict[str, str] = {
    "raw": "Raw",
    "llama": "Llama",
    "llada": "LLaDA",
    "llada_poe": "LLaDA PoE",
}

# Raw is grey so the eye reads it as the reference; the three rewriters get
# distinct, colour-blind-safe hues (Okabe-Ito).
COLOURS: dict[str, str] = {
    "raw": "#8C8C8C",
    "llama": "#009E73",
    "llada": "#0072B2",
    "llada_poe": "#D55E00",
}

# Every name an older script or cache used for each condition.
_ALIASES: dict[str, str] = {
    # raw
    "raw": "raw", "raw_clip": "raw", "raw_longclip": "raw", "control": "raw",
    # autoregressive (Llama 3.1 via Ollama)
    "llama": "llama", "ar": "llama", "ar_clip": "llama", "ar_longclip": "llama",
    "ar_llama3.1": "llama",
    # single-pass LLaDA
    "llada": "llada", "llada_single": "llada", "single": "llada",
    "llada_clip": "llada", "llada_longclip": "llada",
    # LLaDA product of experts
    "llada_poe": "llada_poe", "poe": "llada_poe", "llada_poe_clip": "llada_poe",
}

# Directory names the RQ5 capstone (experiments/rq5_poe.py) wrote images to.
RQ5_DIR_NAMES: dict[str, str] = {
    "raw": "raw",
    "llama": "ar",
    "llada": "llada_single",
    "llada_poe": "llada_poe",
}

# Pairwise comparisons tested in every metric family (see experiments/fp_stats.py):
# each rewriter against the raw control, plus PoE against the other two rewriters.
PLANNED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("llama", "raw"),
    ("llada", "raw"),
    ("llada_poe", "raw"),
    ("llada_poe", "llada"),
    ("llada_poe", "llama"),
)


def canonical(name: str) -> str:
    """Map any historical pipeline/condition name onto its canonical key.

    Raises KeyError for names that are not one of the four pipelines, so a
    typo fails loudly instead of silently dropping a condition from a plot.
    """
    key = str(name).strip().lower()
    if key not in _ALIASES:
        raise KeyError(
            f"Unknown pipeline name {name!r}. Known: {sorted(set(_ALIASES))}"
        )
    return _ALIASES[key]


def ordered(names: Iterable[str]) -> list[str]:
    """Return the canonical keys present in ``names``, in canonical order."""
    present = {canonical(n) for n in names}
    return [p for p in PIPELINES if p in present]


def require_all(names: Iterable[str], context: str = "") -> None:
    """Raise if any of the four pipelines is missing.

    The rerun's rule is that every comparison contains all four. Plot and
    stats code calls this so a partial result can never be presented as the
    full comparison.
    """
    missing = [p for p in PIPELINES if p not in {canonical(n) for n in names}]
    if missing:
        where = f" in {context}" if context else ""
        raise ValueError(f"Missing pipelines{where}: {missing}. All four are required.")
