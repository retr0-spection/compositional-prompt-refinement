"""
evaluation/fp_grid.py

Side-by-side image grids for the four-pipeline rerun: one row per prompt,
columns always raw -> Llama -> LLaDA -> LLaDA PoE, all at the SAME seed, so a
row reads as the progression from the raw control.

Rows are chosen by a fixed rule written down in the figure caption, never by
hand, so the grid cannot be cherry-picked:

    ranked by the per-prompt (seed-averaged) difference PoE - raw on --rank-metric
    best      the --k prompts where PoE gains most over raw
    median    the --k prompts around the median difference
    worst     the --k prompts where PoE loses most to raw
    random    --k prompts drawn with a fixed seed

Each cell is captioned with its --rank-metric score at the shown seed. Only
prompts with an image for all four pipelines are eligible.

Output: <root>/figures/fp_grid_<rule>_<subset>.pdf/.png + a .txt caption.
"""

from __future__ import annotations

import argparse
import logging
import random
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def select_rows(delta: dict[str, float], rule: str, k: int, seed: int = 0) -> list[str]:
    """Deterministic row selection from per-prompt PoE - raw differences."""
    ranked = sorted(delta, key=lambda pid: (delta[pid], pid))   # ascending; pid breaks ties
    if not ranked:
        return []
    k = min(k, len(ranked))
    if rule == "best":
        return ranked[::-1][:k]
    if rule == "worst":
        return ranked[:k]
    if rule == "median":
        mid = len(ranked) // 2
        start = max(0, min(len(ranked) - k, mid - k // 2))
        return ranked[start:start + k]
    if rule == "random":
        return sorted(random.Random(seed).sample(ranked, k))
    raise ValueError(f"unknown rule {rule!r}")


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--images", default="images")
    ap.add_argument("--subset", default="all")
    ap.add_argument("--rank-metric", default="vqascore")
    ap.add_argument("--rules", nargs="+", default=["best", "median", "worst", "random"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=7.5)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42, help="image seed shown in every row")
    ap.add_argument("--select-seed", type=int, default=0, help="seed for the random rule")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from utils.fp_data import load_manifest, read_jsonl
    from utils.pipelines import PIPELINES, LABELS, COLOURS

    root = Path(args.root)
    manifest = {r["pid"]: r for r in load_manifest(root, args.subset)}
    rows = [r for r in read_jsonl(root / "scores" / f"{args.rank_metric}.jsonl")
            if float(r["cfg"]) == args.cfg and int(r["steps"]) == args.steps and r["pid"] in manifest]

    acc: dict = defaultdict(list)
    shown: dict = {}
    for r in rows:
        v = r.get(args.rank_metric)
        if v is None or v != v:
            continue
        acc[(r["pid"], r["pipeline"])].append(float(v))
        if int(r["seed"]) == args.seed:
            shown[(r["pid"], r["pipeline"])] = float(v)

    def path(pid, p):
        return root / args.images / p / f"cfg{args.cfg:g}_steps{args.steps}" / f"{pid}_cfg{args.cfg:g}_seed{args.seed}.png"

    delta = {}
    for pid in manifest:
        if all((pid, p) in acc for p in PIPELINES) and all(path(pid, p).exists() for p in PIPELINES):
            m = {p: sum(acc[(pid, p)]) / len(acc[(pid, p)]) for p in PIPELINES}
            delta[pid] = m["llada_poe"] - m["raw"]
    logger.info("%d prompts eligible (all four images + scores).", len(delta))

    out_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for rule in args.rules:
        pids = select_rows(delta, rule, args.k, args.select_seed)
        if not pids:
            continue
        fig, axes = plt.subplots(len(pids), 4, figsize=(10, 2.75 * len(pids)), squeeze=False)
        for i, pid in enumerate(pids):
            for j, p in enumerate(PIPELINES):
                ax = axes[i][j]
                ax.imshow(Image.open(path(pid, p)).convert("RGB"))
                ax.set_xticks([]), ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_edgecolor(COLOURS[p]), s.set_linewidth(2)
                sc = shown.get((pid, p))
                ax.set_xlabel(f"{args.rank_metric} {sc:.3f}" if sc is not None else "", fontsize=8)
                if i == 0:
                    ax.set_title(LABELS[p] + ("  \u2192" if j < 3 else ""), fontsize=10)
            axes[i][0].set_ylabel("\n".join(textwrap.wrap(manifest[pid]["prompt"], 28)), fontsize=8)
        caption = (f"Rows: {rule} {len(pids)} prompts by seed-averaged {args.rank_metric} difference "
                   f"(LLaDA PoE minus raw), subset '{args.subset}', from {len(delta)} eligible prompts. "
                   f"Columns: raw (control), Llama, LLaDA, LLaDA PoE, all seed {args.seed}, "
                   f"CFG {args.cfg:g}, {args.steps} steps. Selection is by fixed rule, not by hand.")
        fig.suptitle(f"Progression from raw: {rule} rows ({args.subset})", fontsize=11)
        fig.tight_layout()
        stem = out_dir / f"fp_grid_{rule}_{args.subset}"
        for ext in ("pdf", "png"):
            fig.savefig(f"{stem}.{ext}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        Path(f"{stem}.txt").write_text(caption + "\n\nPrompts: " + ", ".join(pids) + "\n")
        logger.info("saved %s", stem)


if __name__ == "__main__":
    main()
