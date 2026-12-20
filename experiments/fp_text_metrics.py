"""
experiments/fp_text_metrics.py

Wave 2: text-side metrics for all four pipelines on every prompt
(see evaluation/text_metrics.py for definitions and reading notes).

Rewrites are deterministic, so there is one row per (prompt, pipeline), no seeds.

Output:
    <root>/text_metrics.jsonl          {pid, pipeline, subset flags, metric...}
    <root>/text_metrics_summary.json   corpus BLEU (+ sacreBLEU signature) and
                                       means per pipeline x subset

Flags:
    --coverage   also compute literal + graph constraint coverage. Needs Ollama
                 (scene-graph extractor on each rewrite, and to re-derive typed
                 constraints for prompts imported from the RQ5 text stage).
    --skip X     skip a model-backed metric group: bertscore, perplexity, clip

Needs a GPU for BERTScore/perplexity speed (CPU works, slowly).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from statistics import mean
from typing import Optional

logger = logging.getLogger(__name__)


def _nanmean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return mean(xs) if xs else float("nan")


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--texts", default="texts.jsonl")
    ap.add_argument("--out", default="text_metrics.jsonl")
    ap.add_argument("--perplexity-model", default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--bertscore-model", default="roberta-large")
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--ollama-model", default="llama3.1")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--skip", nargs="*", default=[], choices=["bertscore", "perplexity", "clip"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from utils.fp_data import load_manifest, load_texts, write_jsonl
    from utils.pipelines import PIPELINES
    from evaluation import text_metrics as tm

    root = Path(args.root)
    manifest = {r["pid"]: r for r in load_manifest(root)}
    texts = load_texts(root, args.texts, require_complete=True)
    pids = [p for p in manifest if p in texts]
    if len(pids) < len(manifest):
        logger.warning("%d manifest prompts have no texts yet; scoring %d.",
                       len(manifest) - len(pids), len(pids))

    rows: dict[tuple[str, str], dict] = {}
    for pid in pids:
        m, t = manifest[pid], texts[pid]
        for p in PIPELINES:
            r = t["texts"][p]
            rows[(pid, p)] = {
                "pid": pid, "pipeline": p, "subsets": m.get("subsets", []),
                "word_count": len(tm.words(r)),
                "jaccard_div": tm.jaccard_divergence(r, m["prompt"]),
                "rep3": tm.repetition_rate(r, 3),
                "distinct2": tm.distinct_n(r, 2),
                "bleu_prompt": tm.sentence_bleu(r, [m["prompt"]]),
                "bleu_refs": tm.sentence_bleu(r, m["references"]) if m.get("references") else float("nan"),
            }

    # --- CLIP token length / truncation -------------------------------------
    if "clip" not in args.skip:
        counter = tm.ClipTokenCounter()
        for (pid, p), row in rows.items():
            t = texts[pid]
            r = t["texts"][p]
            row["clip_tokens"] = counter.count(r)
            row["truncated"] = row["clip_tokens"] > tm.CLIP_CONTEXT
            row["constraint_kept77"] = counter.kept_fraction(
                r, tm.constraint_words(t.get("typed") or [], t.get("constraints") or []))
        logger.info("CLIP token counts done.")

    # --- Perplexity -----------------------------------------------------------
    if "perplexity" not in args.skip:
        ppl = tm.PerplexityScorer(args.perplexity_model)
        for k, ((pid, p), row) in enumerate(rows.items(), 1):
            row.update(ppl.score(texts[pid]["texts"][p]))
            if k % 200 == 0:
                logger.info("perplexity %d/%d", k, len(rows))
        ppl.unload()

    # --- BERTScore (batched) ---------------------------------------------------
    if "bertscore" not in args.skip:
        keys = list(rows)
        cands = [texts[pid]["texts"][p] for pid, p in keys]
        refs = [manifest[pid]["prompt"] for pid, _ in keys]
        for (pid, p), (bp, br, bf) in zip(keys, tm.bertscore(cands, refs, args.bertscore_model)):
            rows[(pid, p)].update(bertscore_p=bp, bertscore_r=br, bertscore_f1=bf)
        logger.info("BERTScore done.")

    # --- Constraint coverage (Ollama) -----------------------------------------
    if args.coverage:
        from evaluation.embedding_analysis import SemanticExtractor
        from experiments.rq5_text_compare import _typed_constraints, _coverage
        ex = SemanticExtractor(use_llm=True, model=args.ollama_model, base_url=args.ollama_url)
        for pid in pids:
            typed = texts[pid].get("typed") or _typed_constraints(manifest[pid]["prompt"], ex)[1]
            for p in PIPELINES:
                cov = _coverage(typed, texts[pid]["texts"][p], ex)
                rows[(pid, p)].update({
                    "literal_cov_all": cov["literal_coverage_all"],
                    "literal_cov_attr": cov["literal_coverage_attr"],
                    "literal_cov_rel": cov["literal_coverage_rel"],
                    "graph_cov_all": cov["graph_coverage_all"],
                    "graph_cov_attr": cov["graph_coverage_attr"],
                    "graph_cov_rel": cov["graph_coverage_rel"],
                    "scene_attr_count": cov["attr_count"],
                    "scene_rel_count": cov["rel_count"],
                })
        logger.info("Coverage done.")

    write_jsonl(root / args.out, rows.values())

    # --- Summary: corpus BLEU + means, per pipeline x subset ------------------
    summary: dict = {"perplexity_model": args.perplexity_model,
                     "bertscore_model": args.bertscore_model, "subsets": {}}
    for subset in ("all", "compositional", "coco"):
        sp = [pid for pid in pids if subset in manifest[pid].get("subsets", [])]
        if not sp:
            continue
        block = {}
        for p in PIPELINES:
            hyps = [texts[pid]["texts"][p] for pid in sp]
            b_prompt, sig = tm.corpus_bleu(hyps, [[manifest[pid]["prompt"]] for pid in sp])
            entry = {"n": len(sp), "corpus_bleu_prompt": b_prompt, "bleu_signature": sig}
            with_refs = [pid for pid in sp if manifest[pid].get("references")]
            if with_refs:
                entry["corpus_bleu_refs"], _ = tm.corpus_bleu(
                    [texts[pid]["texts"][p] for pid in with_refs],
                    [manifest[pid]["references"] for pid in with_refs])
                entry["n_refs"] = len(with_refs)
            metric_keys = {k for pid in sp for k in rows[(pid, p)]
                           if isinstance(rows[(pid, p)][k], (int, float)) and k != "truncated"}
            for k in sorted(metric_keys):
                entry[f"mean_{k}"] = _nanmean([rows[(pid, p)].get(k) for pid in sp])
            if "truncated" in rows[(sp[0], p)]:
                entry["truncation_rate"] = mean(float(rows[(pid, p)]["truncated"]) for pid in sp)
            block[p] = entry
        summary["subsets"][subset] = block
    (root / "text_metrics_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Wrote %d rows and the summary to %s", len(rows), root)


if __name__ == "__main__":
    main()
