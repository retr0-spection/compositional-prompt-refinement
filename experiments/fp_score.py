"""
experiments/fp_score.py

Wave 4: score every generated image for all four pipelines against the
ORIGINAL prompt. One metric group per call, so only one model sits in GPU
memory at a time (SDXL is never loaded here; generation is a separate wave).

    --metric clip        CLIPScore (raw cosine, openai/clip-vit-large-patch14), as in RQ5
    --metric vqascore    VQAScore (t2v CLIP-FlanT5-XXL by default, --vqa-backend blip2)
    --metric binding     object-gated attribute binding (+ the legacy ungated score)
    --metric relation    BLIP-2 relation accuracy (fixed parser, as re-scored in RQ5)
    --metric spatial     OWLv2 box-centre spatial accuracy
    --metric perceptual  DINOv2 + LPIPS distance from the raw image at the same
                         seed, and DINOv2 diversity across seeds

Output: <root>/scores/<metric>.jsonl, one row per image:
    {pid, pipeline, cfg, steps, seed, <metric fields>}
plus, for perceptual, <root>/scores/perceptual_diversity.jsonl, one row per
(pid, pipeline, cfg, steps). Resumable and shardable like fp_generate.
"""

from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

METRICS = ("clip", "vqascore", "binding", "relation", "spatial", "perceptual")


def _key(r: dict) -> tuple:
    return (r["pid"], r["pipeline"], float(r["cfg"]), int(r["steps"]), int(r["seed"]))


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", required=True, choices=METRICS)
    ap.add_argument("--config", default="config/experiment.yaml")
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--images", default="images")
    ap.add_argument("--subset", default="all")
    ap.add_argument("--cfgs", nargs="+", type=float, default=[7.5])
    ap.add_argument("--steps", nargs="+", type=int, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--vqa-backend", default="t2v", choices=["t2v", "blip2"])
    ap.add_argument("--vqa-model", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from utils.fp_data import load_manifest, read_metric, metric_path, append_jsonl, shard, iter_units
    from utils.pipelines import PIPELINES, BASELINE

    cfg = yaml.safe_load(open(args.config))
    t2i = cfg.get("t2i", {})
    root = Path(args.root)
    img_root = root / args.images
    steps_list = args.steps or [int(t2i.get("num_inference_steps", 100))]
    seeds = args.seeds or list(cfg["seeds"])
    manifest = load_manifest(root, args.subset)
    if args.limit:
        manifest = manifest[: args.limit]
    prompt_of = {r["pid"]: r["prompt"] for r in manifest}

    suffix = "" if args.images == "images" else f"_{args.images}"
    stem = f"{args.metric}{suffix}"
    out = metric_path(root, stem)
    done = {_key(r) for r in read_metric(root, stem)}

    def path_of(pid, p, c, s, seed):
        return img_root / p / f"cfg{c:g}_steps{s}" / f"{pid}_cfg{c:g}_seed{seed}.png"

    units = [u for u in iter_units(list(prompt_of), PIPELINES, args.cfgs, steps_list, seeds)]
    mine = shard(units)
    todo = [u for u in mine if (u[0], u[1], u[2], u[3], u[4]) not in done and path_of(*u).exists()]
    absent = sum(1 for u in mine if not path_of(*u).exists())
    logger.info("fp_score[%s]: %d units in shard, %d done, %d missing images, %d to score",
                args.metric, len(mine), len(mine) - len(todo) - absent, absent, len(todo))
    if absent:
        logger.warning("%d images are missing; their rows will be absent (check fp_generate).", absent)

    def row(u, **fields):
        pid, p, c, s, seed = u
        return {"pid": pid, "pipeline": p, "cfg": c, "steps": s, "seed": seed, **fields}

    if args.metric == "clip":
        from PIL import Image
        from evaluation.metrics import CLIPScorer
        sc = CLIPScorer(cfg.get("clip_score_model", "openai/clip-vit-large-patch14"))
        for u in todo:
            img = Image.open(path_of(*u)).convert("RGB")
            append_jsonl(out, row(u, clip=sc.score(img, prompt_of[u[0]])))

    elif args.metric == "vqascore":
        from evaluation.image_metrics import VQAScorer
        sc = VQAScorer(args.vqa_backend, args.vqa_model)
        for k, u in enumerate(todo, 1):
            append_jsonl(out, row(u, vqascore=sc.score(str(path_of(*u)), prompt_of[u[0]]), vqa_model=sc.tag))
            if k % 200 == 0:
                logger.info("vqascore %d/%d", k, len(todo))

    elif args.metric == "binding":
        from evaluation.image_metrics import ObjectGatedBinding
        sc = ObjectGatedBinding(cfg.get("vqa_model", "Salesforce/blip2-flan-t5-xl"))
        for u in todo:
            append_jsonl(out, row(u, **sc.score(str(path_of(*u)), prompt_of[u[0]])))

    elif args.metric == "relation":
        from PIL import Image
        from evaluation.metrics import RelationAccuracyScorer
        sc = RelationAccuracyScorer(model_name_or_path=cfg.get("vqa_model", "Salesforce/blip2-flan-t5-xl"))
        for u in todo:
            r = sc.score(Image.open(path_of(*u)).convert("RGB"), prompt_of[u[0]])
            n = r.get("n_relations", 0)
            append_jsonl(out, row(u, n_triples=n, relation_acc=r["accuracy"] if n else float("nan")))

    elif args.metric == "spatial":
        from evaluation.image_metrics import DetectorSpatial
        sc = DetectorSpatial()
        for u in todo:
            append_jsonl(out, row(u, **sc.score(str(path_of(*u)), prompt_of[u[0]])))

    elif args.metric == "perceptual":
        # Distance from the raw image needs the raw image of the same cell, so
        # this metric is computed per (pid, cfg, steps, seed) group, unsharded
        # inside a group: shard by group instead of by unit.
        import torch
        from evaluation.image_metrics import PerceptualEmbedder
        emb = PerceptualEmbedder()
        groups = sorted({(u[0], u[2], u[3]) for u in units})
        my_groups = shard(groups)
        div_stem = f"perceptual_diversity{suffix}"
        div_out = metric_path(root, div_stem)
        div_done = {(r["pid"], r["pipeline"], float(r["cfg"]), int(r["steps"]))
                    for r in read_metric(root, div_stem)}
        for pid, c, s in my_groups:
            vecs: dict[tuple[str, int], torch.Tensor] = {}
            for seed in seeds:
                raw_path = path_of(pid, BASELINE, c, s, seed)
                for p in PIPELINES:
                    pp = path_of(pid, p, c, s, seed)
                    if not pp.exists():
                        continue
                    vecs[(p, seed)] = emb.dino(str(pp))
                    if (pid, p, c, s, seed) in done or not raw_path.exists():
                        continue
                    fields = {"dino_from_raw": 0.0, "lpips_from_raw": 0.0} if p == BASELINE else {
                        "dino_from_raw": float(1 - (vecs[(p, seed)] @ emb.dino(str(raw_path)))),
                        "lpips_from_raw": emb.lpips(str(pp), str(raw_path)),
                    }
                    append_jsonl(out, row((pid, p, c, s, seed), **fields))
            for p in PIPELINES:
                if (pid, p, c, s) in div_done:
                    continue
                vs = [vecs[(p, sd)] for sd in seeds if (p, sd) in vecs]
                if len(vs) < 2:
                    continue
                d = [float(1 - (a @ b)) for a, b in itertools.combinations(vs, 2)]
                append_jsonl(div_out, {"pid": pid, "pipeline": p, "cfg": c, "steps": s,
                                       "n_seeds": len(vs), "dino_seed_diversity": sum(d) / len(d)})

    logger.info("fp_score[%s] finished -> %s", args.metric, out)


if __name__ == "__main__":
    main()
