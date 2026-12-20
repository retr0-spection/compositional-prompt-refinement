"""
pipeline/llada_poe.py

LLaDAPoEPipeline: c_poe = f_enc( LLaDA.compose( D(t) ) )

The fourth conditioning pipeline, made first-class so every experiment that
builds pipelines through ``run_experiment.build_pipelines`` (RQ1, RQ3, the
trajectory and CFG-stability diagnostics) gets all four without bespoke code.

Until now PoE text existed only inside the RQ5 capstone, recomputed per run
and cached only in ``outputs/sdxl/rq5_text/text_pairs.jsonl``. This module adds
a proper cache (``outputs/rewrite_cache/llada_poe.json``) keyed by the raw
prompt, storing the composed text AND the constraint decomposition D(t), so:

  * the expensive compose() (N+1 LLaDA forward passes per step) runs once per
    prompt across all experiments, and
  * the Ollama scene-graph extractor is only needed for prompts not yet cached.

``PoECache.import_text_pairs`` seeds the cache from the existing RQ5 text stage,
so the 100 compositional prompts are not recomposed.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

from encoders.base import TextEncoder
from pipeline.base import ConditioningPipeline, EncodingResult

logger = logging.getLogger(__name__)


class PoECache:
    """Disk cache: raw prompt -> {"text", "constraints", "constraint_types"}."""

    def __init__(self, path: Optional[str | Path]) -> None:
        self.path = Path(path) if path else None
        self._data: dict[str, dict] = {}
        if self.path and self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                self._data = json.load(f)
            logger.info("Loaded %d cached PoE compositions from %s", len(self._data), self.path)

    def __contains__(self, prompt: str) -> bool:
        return prompt in self._data

    def __len__(self) -> int:
        return len(self._data)

    def get(self, prompt: str) -> Optional[dict]:
        return self._data.get(prompt)

    def put(self, prompt: str, text: str, constraints: list[str],
            constraint_types: Optional[list[str]] = None,
            typed: Optional[list[dict]] = None, save: bool = True) -> None:
        self._data[prompt] = {"text": text, "constraints": list(constraints),
                              "constraint_types": list(constraint_types or []),
                              "typed": list(typed or [])}
        if save:
            self.save()

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    def import_text_pairs(self, text_pairs_path: str | Path) -> int:
        """Seed from rq5_text/text_pairs.jsonl. Existing entries are kept.
        Returns the number of prompts added."""
        p = Path(text_pairs_path)
        if not p.exists():
            logger.warning("No RQ5 text pairs at %s; nothing imported.", p)
            return 0
        added = 0
        for line in p.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt, text = r.get("prompt"), r.get("poe_text")
            if prompt and text and prompt not in self._data:
                self._data[prompt] = {"text": text,
                                      "constraints": r.get("constraints", []),
                                      "constraint_types": r.get("constraint_types", [])}
                added += 1
        if added:
            self.save()
        logger.info("Imported %d PoE compositions from %s", added, p)
        return added


def decompose(prompt: str, extractor) -> tuple[list[str], list[dict]]:
    """Constraint decomposition D(t), identical to the RQ5 text stage.

    Returns (constraint strings for compose(), typed constraint dicts for the
    coverage metrics)."""
    from experiments.rq5_text_compare import _typed_constraints
    return _typed_constraints(prompt, extractor)


def compose_cached(prompt: str, llada_rewriter, cache: PoECache,
                   extractor=None, extractor_factory=None) -> dict:
    """Return the cached PoE record for ``prompt``, computing it on a miss."""
    hit = cache.get(prompt)
    if hit is not None:
        return hit
    if extractor is None:
        if extractor_factory is None:
            raise RuntimeError(
                f"PoE cache miss for {prompt[:60]!r} and no scene-graph extractor "
                "available. Run the text stage (experiments/fp_text.py) with Ollama live."
            )
        extractor = extractor_factory()
    constraints, typed = decompose(prompt, extractor)
    text = llada_rewriter.compose(constraints, full_prompt=prompt)
    cache.put(prompt, text, constraints, [t["type"] for t in typed], typed)
    return cache.get(prompt)  # type: ignore[return-value]


class LLaDAPoEPipeline(ConditioningPipeline):
    """LLaDA product-of-experts conditioning pipeline (cached).

    Parameters
    ----------
    encoder : TextEncoder
    rewriter : LLaDARewriter
        Supplies compose(); its single-pass cache is not used here.
    cache_path : str | None
        PoE cache file (default outputs/rewrite_cache/llada_poe.json).
    extractor_factory : callable | None
        Builds the Ollama SemanticExtractor on the first cache miss, so cached
        runs never need Ollama.
    """

    def __init__(self, encoder: TextEncoder, rewriter, cache_path: Optional[str] = None,
                 extractor_factory=None) -> None:
        self._encoder = encoder
        self._rewriter = rewriter
        self._cache = PoECache(cache_path)
        self._extractor = None
        self._extractor_factory = extractor_factory

    @property
    def name(self) -> str:
        return f"llada_poe_{self._encoder.name}"

    def _get_extractor(self):
        if self._extractor is None and self._extractor_factory is not None:
            self._extractor = self._extractor_factory()
        return self._extractor

    def rewrite(self, prompt: str) -> str:
        rec = compose_cached(prompt, self._rewriter, self._cache,
                             extractor=self._extractor,
                             extractor_factory=self._get_extractor if self._extractor_factory else None)
        return rec["text"]

    def encode(self, prompt: str) -> EncodingResult:
        rewritten = self.rewrite(prompt)
        token_count_raw = self._encoder.token_count(prompt)
        token_count_rewritten = self._encoder.token_count(rewritten)
        return EncodingResult(
            embedding=self._encoder.encode(rewritten),
            raw_prompt=prompt,
            rewritten_prompt=rewritten,
            token_count_raw=token_count_raw,
            token_count_rewritten=token_count_rewritten,
            was_truncated=token_count_rewritten > self._encoder.context_length,
        )

    def unload_rewriter(self) -> None:
        self._rewriter.unload()
        logger.info("[%s] LLaDA rewriter unloaded.", self.name)
