"""
experiments/fp_text.py

Wave 1: build the conditioning text for all four pipelines on every prompt.

    raw        the prompt itself (the control)
    llama      Llama 3.1 rewrite via Ollama, temperature 0   cache: ar_llama3.1.json
    llada      single-pass LLaDA rewrite, temperature 0      cache: llada.json
    llada_poe  LLaDA product of experts over D(prompt)        cache: llada_poe.json

All three rewriters decode deterministically, so the text stage runs once per
prompt; the five seeds only apply to image generation. Existing caches are
reused: the Llama and LLaDA rewrite caches from earlier warmups, and the RQ5
text stage's PoE compositions (outputs/sdxl/rq5_text/text_pairs.jsonl), which
are imported into the PoE cache on first run. On the 600-prompt set that leaves
the 500 COCO captions as the only new text work.

Output: <root>/texts.jsonl, one row per prompt:
    {pid, prompt, texts: {raw, llama, llada, llada_poe}, constraints, constraint_types}

Sharding: under ``srun`` with several tasks (or a job array) each task works on
a disjoint slice and writes its own shard files and cache copies, so no two
processes ever rewrite the same JSON cache. Run once more with ``--merge`` (no
GPU needed) to fold the shards back into texts.jsonl and the shared caches.

LLaDA-axis variants (RQ6 tunability for the two LLaDA pipelines): pass
``--llada-steps`` / ``--llada-gen-length`` and a ``--tag``. Only llada and
llada_poe are recomputed, into tag-specific caches; raw and llama are copied
from the main texts.jsonl. Output: texts_<tag>.jsonl.

Needs: GPU (LLaDA-8B) and Ollama serving llama3.1 (rewrites + decomposition).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


def _cache_paths(cache_dir: Path, ollama_model: str, tag: str) -> dict[str, Path]:
    suffix = f"_{tag}" if tag else ""
    return {
        "llama": cache_dir / f"ar_{ollama_model}.json",
        "llada": cache_dir / f"llada{suffix}.json",
        "llada_poe": cache_dir / f"llada_poe{suffix}.json",
    }


def _shard_copy(base: Path, rank: int) -> Path:
    """Per-shard working copy of a JSON cache, initialised from the base."""
    p = base.with_name(f"{base.stem}.shard{rank}{base.suffix}")
    if base.exists() and not p.exists():
        shutil.copyfile(base, p)
    return p


def _merge_json_caches(base: Path) -> int:
    """Fold <stem>.shard*.json into <stem>.json. Returns entries added."""
    merged: dict = {}
    if base.exists():
        merged = json.loads(base.read_text(encoding="utf-8"))
    before = len(merged)
    shards = sorted(base.parent.glob(f"{base.stem}.shard*{base.suffix}"))
    for s in shards:
        for k, v in json.loads(s.read_text(encoding="utf-8")).items():
            merged.setdefault(k, v)
    if shards:
        tmp = base.with_suffix(base.suffix + ".tmp")
        tmp.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, base)
        for s in shards:
            s.unlink()
    return len(merged) - before


def merge(root: Path, cache_paths: dict[str, Path], out_name: str) -> None:
    from utils.fp_data import read_jsonl, write_jsonl, load_manifest
    for name, base in cache_paths.items():
        n = _merge_json_caches(base)
        logger.info("Merged %d new %s cache entries into %s", n, name, base)
    rows: dict[str, dict] = {r["pid"]: r for r in read_jsonl(root / out_name)}
    stem = Path(out_name).stem
    shard_files = sorted(root.glob(f"{stem}.shard*.jsonl"))
    for sf in shard_files:
        for r in read_jsonl(sf):
            rows[r["pid"]] = r
    order = [r["pid"] for r in load_manifest(root)]
    write_jsonl(root / out_name, [rows[p] for p in order if p in rows])
    for sf in shard_files:
        sf.unlink()
    missing = [p for p in order if p not in rows]
    logger.info("texts: %d/%d prompts complete%s", len(order) - len(missing), len(order),
                f"; missing e.g. {missing[:5]}" if missing else "")


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/experiment.yaml")
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--subset", default="all")
    ap.add_argument("--rq5-text-pairs", default="outputs/sdxl/rq5_text/text_pairs.jsonl",
                    help="existing PoE texts to import into the PoE cache")
    ap.add_argument("--merge", action="store_true", help="merge shard outputs and exit")
    ap.add_argument("--limit", type=int, default=None, help="first N prompts only (smoke test)")
    ap.add_argument("--llada-steps", type=int, default=None)
    ap.add_argument("--llada-gen-length", type=int, default=None)
    ap.add_argument("--tag", default="", help="variant tag for LLaDA-axis runs, e.g. s64_g96")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from utils.fp_data import load_manifest, read_jsonl, append_jsonl, shard, load_texts
    from utils.pipelines import PIPELINES

    cfg = yaml.safe_load(open(args.config))
    root = Path(args.root)
    cache_dir = Path(cfg.get("rewrite_cache_dir", "outputs/rewrite_cache/"))
    ollama_model = cfg.get("ollama_model", "llama3.1")
    variant = bool(args.tag)
    if variant and args.llada_steps is None and args.llada_gen_length is None:
        raise SystemExit("--tag is for LLaDA-axis variants; also pass --llada-steps/--llada-gen-length.")
    out_name = f"texts_{args.tag}.jsonl" if variant else "texts.jsonl"
    cache_paths = _cache_paths(cache_dir, ollama_model, args.tag)

    if args.merge:
        merge(root, cache_paths, out_name)
        return

    world = int(os.environ.get("SLURM_NTASKS", os.environ.get("SLURM_ARRAY_TASK_COUNT", "1")))
    rank = int(os.environ.get("SLURM_PROCID", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    sharded = world > 1

    manifest = load_manifest(root, args.subset)
    if args.limit:
        manifest = manifest[: args.limit]
    mine = shard(manifest, rank, world)

    if sharded:
        cache_paths = {k: _shard_copy(v, rank) for k, v in cache_paths.items()}
        out_path = root / f"{Path(out_name).stem}.shard{rank}.jsonl"
    else:
        out_path = root / out_name

    done = {r["pid"] for r in read_jsonl(root / out_name)} | {r["pid"] for r in read_jsonl(out_path)}
    todo = [r for r in mine if r["pid"] not in done]
    logger.info("fp_text%s: shard %d/%d, %d prompts, %d already done, %d to do",
                f" [{args.tag}]" if variant else "", rank, world, len(mine), len(mine) - len(todo), len(todo))
    if not todo:
        return

    import torch
    from rewriters.llada_rewriter import LLaDARewriter, LLaDARewriterConfig
    from pipeline.llada_poe import PoECache, compose_cached
    from evaluation.embedding_analysis import SemanticExtractor

    base_texts = load_texts(root, "texts.jsonl", require_complete=True) if variant else {}

    ar_rw = None
    if not variant:
        from rewriters.ollama_rewriter import OllamaRewriter, OllamaRewriterConfig
        ar_rw = OllamaRewriter(OllamaRewriterConfig(
            model=ollama_model,
            base_url=cfg.get("ollama_base_url", "http://localhost:11434"),
            timeout=cfg.get("ollama_timeout", 600),
            cache_path=str(cache_paths["llama"]),
        ))

    lcfg = cfg.get("llada", {})
    llada_rw = LLaDARewriter(LLaDARewriterConfig(
        model_id=cfg.get("llada_model", "GSAI-ML/LLaDA-8B-Instruct"),
        device="cuda" if torch.cuda.is_available() else "cpu",
        gen_length=args.llada_gen_length or lcfg.get("gen_length", 128),
        steps=args.llada_steps or lcfg.get("steps", 128),
        block_length=lcfg.get("block_length", 32),
        temperature=lcfg.get("temperature", 0.0),
        cfg_scale=lcfg.get("cfg_scale", 0.0),
        cache_path=str(cache_paths["llada"]),
    ))

    poe_cache = PoECache(cache_paths["llada_poe"])
    if not variant and args.rq5_text_pairs:
        poe_cache.import_text_pairs(args.rq5_text_pairs)

    extractor = None

    def _extractor():
        nonlocal extractor
        if extractor is None:
            extractor = SemanticExtractor(
                use_llm=True, model=ollama_model,
                base_url=cfg.get("ollama_base_url", "http://localhost:11434"))
        return extractor

    # Variants reuse the main run's decomposition, so only the LLaDA settings
    # change between the main run and each LLaDA-axis cell.
    for k, r in enumerate(todo, 1):
        prompt = r["prompt"]
        texts = {"raw": prompt}
        if variant:
            b = base_texts[r["pid"]]
            texts["llama"] = b["texts"]["llama"]
            texts["llada"] = llada_rw.rewrite(prompt)
            hit = poe_cache.get(prompt)
            if hit is None:
                poe_text = llada_rw.compose(b["constraints"], full_prompt=prompt)
                poe_cache.put(prompt, poe_text, b["constraints"], b.get("constraint_types"),
                              b.get("typed"))
                hit = poe_cache.get(prompt)
            constraints, ctypes, typed = b["constraints"], b.get("constraint_types", []), b.get("typed", [])
        else:
            texts["llama"] = ar_rw.rewrite(prompt)
            texts["llada"] = llada_rw.rewrite(prompt)
            hit = compose_cached(prompt, llada_rw, poe_cache, extractor_factory=_extractor)
            constraints, ctypes, typed = hit["constraints"], hit.get("constraint_types", []), hit.get("typed", [])
        texts["llada_poe"] = hit["text"]

        assert all(texts.get(p) for p in PIPELINES), f"empty text for {r['pid']}"
        row = {"pid": r["pid"], "prompt": prompt, "texts": texts,
               "constraints": constraints, "constraint_types": ctypes,
               # typed dicts drive the coverage metrics; empty for prompts
               # imported from the RQ5 text stage, which did not persist them
               # (fp_text_metrics --coverage re-derives them with Ollama).
               "typed": typed}
        if variant:
            row["llada_steps"] = llada_rw.config.steps
            row["llada_gen_length"] = llada_rw.config.gen_length
        append_jsonl(out_path, row)
        logger.info("[%d/%d] %s: %d constraints", k, len(todo), r["pid"], len(constraints))

    for name, rw in (("llama", ar_rw), ("llada", llada_rw)):
        timing = getattr(rw, "timing", None)
        if timing is not None and timing.n > 0:
            logger.info("[timing] %s: %s", name, timing.summary())


if __name__ == "__main__":
    main()
