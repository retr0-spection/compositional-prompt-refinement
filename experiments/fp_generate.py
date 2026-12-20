"""
experiments/fp_generate.py

Waves 3 and 5: generate SDXL images for all four pipelines over a grid of
seeds, guidance scales and step counts. One script serves the main run and
every image-side sweep, so all of them share one file layout and one cache:

    main run       --subset all   --cfgs 7.5          --steps 100 --seeds 42 123 456 789 1024
    CFG sweep      --subset sweep --cfgs 1 3 5 7.5 10 12.5 15 20 25 30 40 50 --steps 50 --seeds 42 123
    RQ6 image axis --subset sweep --cfgs 2 5 7.5 12   --steps 10 25 50 100 --seeds 42
    LLaDA axis     --texts texts_<tag>.jsonl --images images_<tag> --pipelines llada llada_poe ...

Within a prompt every pipeline gets the same seed, backbone, scheduler, steps
and guidance; only the conditioning text differs (as in RQ5).

Reuse: the RQ5 capstone already rendered all four conditions for the 100
compositional prompts at seed 42, CFG 7.5, 100 steps. Those images are copied
into place instead of regenerated when the conditioning text recorded in the
RQ5 trace matches the text we would use (``--no-reuse-rq5`` turns this off).

Resumable: an image already on disk is skipped. Sharded: under ``srun`` with
several tasks, or a job array, each task takes a disjoint slice of the flat
work list (round-robin, so every shard gets a mix of pipelines).

Output: <root>/<images>/<pipeline>/cfg<c>_steps<s>/<pid>_cfg<c>_seed<seed>.png
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


def _rq5_reuse_table(rq5_dir: Path) -> dict[tuple[str, int], tuple[Path, str]]:
    """(canonical pipeline, rq5 idx) -> (seed-42 image path, conditioning text)."""
    from utils.naming import img_name
    from utils.pipelines import RQ5_DIR_NAMES
    table: dict[tuple[str, int], tuple[Path, str]] = {}
    for p, d in RQ5_DIR_NAMES.items():
        trace = rq5_dir / d / "trace.jsonl"
        if not trace.exists():
            continue
        for line in trace.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            idx = int(r["idx"])
            img = rq5_dir / d / img_name(idx, 7.5, 42)
            if img.exists():
                table[(p, idx)] = (img, r.get("conditioning_text", ""))
    return table


def _place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)          # hard link: no extra disk, same bytes
    except OSError:
        shutil.copy2(src, dst)


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/experiment.yaml")
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--subset", default="all")
    ap.add_argument("--texts", default="texts.jsonl")
    ap.add_argument("--images", default="images", help="image subfolder (use images_<tag> for variants)")
    ap.add_argument("--pipelines", nargs="+", default=None, help="default: all four")
    ap.add_argument("--cfgs", nargs="+", type=float, default=[7.5])
    ap.add_argument("--steps", nargs="+", type=int, default=None, help="default: config t2i steps")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: config seeds")
    ap.add_argument("--rq5-dir", default="outputs/sdxl/rq5")
    ap.add_argument("--no-reuse-rq5", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N prompts (smoke test)")
    ap.add_argument("--dry-run", action="store_true", help="count work units and exit")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from utils.fp_data import load_manifest, load_texts, shard, iter_units
    from utils.pipelines import PIPELINES, canonical, require_all
    from utils.naming import write_meta

    cfg = yaml.safe_load(open(args.config))
    t2i = cfg.get("t2i", {})
    root = Path(args.root)
    img_root = root / args.images
    steps_list = args.steps or [int(t2i.get("num_inference_steps", cfg.get("sampling_steps", 100)))]
    seeds = args.seeds or list(cfg["seeds"])
    pipelines = [canonical(p) for p in (args.pipelines or PIPELINES)]
    if args.pipelines is None:
        require_all(pipelines, "fp_generate")

    manifest = load_manifest(root, args.subset)
    if args.limit:
        manifest = manifest[: args.limit]
    texts = load_texts(root, args.texts, require_complete=True)
    missing_text = [r["pid"] for r in manifest if r["pid"] not in texts]
    if missing_text:
        raise SystemExit(f"{len(missing_text)} prompts have no texts in {args.texts}; finish the text stage first.")
    by_pid = {r["pid"]: r for r in manifest}

    units = list(iter_units([r["pid"] for r in manifest], pipelines, args.cfgs, steps_list, seeds))
    mine = shard(units)

    def path_of(u):
        pid, p, c, s, seed = u
        return img_root / p / f"cfg{c:g}_steps{s}" / f"{pid}_cfg{c:g}_seed{seed}.png"

    todo = [u for u in mine if not path_of(u).exists()]
    logger.info("fp_generate: %d units total, %d in this shard, %d already on disk, %d to make",
                len(units), len(mine), len(mine) - len(todo), len(todo))

    # --- reuse the RQ5 seed-42 images where the settings and text match -------
    reused = 0
    if not args.no_reuse_rq5 and args.images == "images":
        table = _rq5_reuse_table(Path(args.rq5_dir))
        still = []
        for u in todo:
            pid, p, c, s, seed = u
            idx = by_pid[pid].get("rq5_idx")
            hit = table.get((p, idx)) if idx is not None else None
            if hit and c == 7.5 and s == 100 and seed == 42 and hit[1] == texts[pid]["texts"][p]:
                _place(hit[0], path_of(u))
                reused += 1
            else:
                still.append(u)
        todo = still
        logger.info("Reused %d RQ5 images (seed 42, CFG 7.5, 100 steps, identical text).", reused)

    if args.dry_run or not todo:
        logger.info("Nothing to generate." if not todo else f"Dry run: {len(todo)} images to make.")
        return

    from experiments.run_experiment import build_runner
    runner = build_runner(cfg)
    for d in {path_of(u).parent for u in todo}:
        d.mkdir(parents=True, exist_ok=True)
        write_meta(d, {"model_id": t2i.get("model_id"), "backbone": t2i.get("backbone"),
                       "resolution": t2i.get("resolution"), "use_karras_sigmas": t2i.get("use_karras_sigmas"),
                       "texts": args.texts})

    t0 = time.perf_counter()
    for k, u in enumerate(todo, 1):
        pid, p, c, s, seed = u
        img = runner.generate(texts[pid]["texts"][p], cfg_scale=c, seed=seed, num_inference_steps=s)
        out = path_of(u)
        tmp = out.with_name(out.stem + ".tmp.png")
        img.save(tmp)
        os.replace(tmp, out)  # never leave a half-written PNG that resume would trust
        if k % 25 == 0 or k == len(todo):
            rate = (time.perf_counter() - t0) / k
            logger.info("%d/%d images | %.1fs/image | ~%.1fh left", k, len(todo), rate,
                        rate * (len(todo) - k) / 3600)


if __name__ == "__main__":
    main()
