"""
experiments/fp_trajectory.py

Image-space CLIP trajectory during denoising for all four pipelines (replaces
rq5_clip_trajectory.py, which covered raw / LLaDA / PoE only). At a fixed
cadence through the reverse-diffusion loop the current latent is decoded and
scored with CLIPScore against the ORIGINAL prompt, so it shows how alignment
emerges, and whether it emerges differently, below the level of the final image.

Uses T2IRunnerV2.generate_with_trajectory with score_text = original prompt.

Output: <root>/trajectory/clip_vs_step.jsonl
        {pid, pipeline, cfg, seed, step, frac, clip}
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/experiment.yaml")
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--subset", default="sweep")
    ap.add_argument("--n-prompts", type=int, default=40, help="seeded sample from the subset")
    ap.add_argument("--cfgs", nargs="+", type=float, default=[7.5, 15.0])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from utils.fp_data import load_manifest, load_texts, read_jsonl, append_jsonl, shard
    from utils.pipelines import PIPELINES
    from experiments.run_experiment import build_runner
    from evaluation.metrics import CLIPScorer

    cfg = yaml.safe_load(open(args.config))
    root = Path(args.root)
    manifest = load_manifest(root, args.subset)
    sample = sorted(random.Random(0).sample(manifest, min(args.n_prompts, len(manifest))),
                    key=lambda r: r["pid"])
    texts = load_texts(root)
    out = root / "trajectory" / "clip_vs_step.jsonl"
    done = {(r["pid"], r["pipeline"], float(r["cfg"]), int(r["seed"])) for r in read_jsonl(out)}

    units = [(r["pid"], r["prompt"], p, c, s) for c in args.cfgs for s in args.seeds
             for r in sample for p in PIPELINES]
    todo = [u for u in shard(units) if (u[0], u[2], u[3], u[4]) not in done]
    logger.info("fp_trajectory: %d runs to do", len(todo))
    if not todo:
        return
    runner = build_runner(cfg)
    clip = CLIPScorer(cfg.get("clip_score_model", "openai/clip-vit-large-patch14"))
    for pid, prompt, p, c, s in todo:
        _, traj = runner.generate_with_trajectory(
            texts[pid]["texts"][p], clip, cfg_scale=c, seed=s,
            num_inference_steps=args.steps, score_every=args.every, score_text=prompt)
        for t in traj:
            step = int(t.get("step", 0))
            append_jsonl(out, {"pid": pid, "pipeline": p, "cfg": c, "seed": s, "step": step,
                               "frac": round((step + 1) / args.steps, 3),
                               "clip": float(t.get("clip_score", t.get("clip", float("nan"))))})


if __name__ == "__main__":
    main()
