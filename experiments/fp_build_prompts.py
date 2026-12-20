"""
experiments/fp_build_prompts.py

Wave 0: build the 600-prompt manifest for the four-pipeline rerun.

    100 compositional prompts   config/prompts.yaml :: rq5_compositional (same
                                order, so pid comp_007 == RQ5 image prompt_007)
  + 500 COCO val2017 captions   one caption per image, images with >= 2 annotated
                                object categories, sampled with a fixed seed

For each COCO image the caption that is not chosen as the prompt is kept as a
reference (COCO has five per image), so BLEU can also be computed against
independent human captions, not only against the prompt itself.

A fixed ``sweep`` subset (all 100 compositional + 100 COCO, seeded) is tagged
for the parameter sweeps, which cost ~11x more images per prompt.

Inputs (from the COCO 2017 annotations archive, annotations_trainval2017.zip):
    captions_val2017.json   required
    instances_val2017.json  optional; needed for the >= 2 objects filter

Outputs:
    <root>/prompts.jsonl        the manifest every fp_* script reads
    config/prompts_fp.yaml      same prompts as flat lists (fp_all, fp_compositional,
                                fp_coco, fp_sweep) so the RQ1-RQ4 drivers can load them

Usage:
    python -m experiments.fp_build_prompts \
        --captions /datasets/onailana/coco/annotations/captions_val2017.json \
        --instances /datasets/onailana/coco/annotations/instances_val2017.json
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _clean(caption: str) -> str:
    """Normalise whitespace and drop a trailing full stop; keep wording intact."""
    c = re.sub(r"\s+", " ", caption).strip()
    return c[:-1].rstrip() if c.endswith(".") else c


def select_coco(captions: dict, instances: Optional[dict], n: int, seed: int,
                min_objects: int = 2, max_words: int = 40,
                exclude: Optional[set[str]] = None) -> list[dict]:
    """Pick ``n`` COCO images and one caption each, deterministically.

    Images are eligible when they have at least ``min_objects`` distinct
    annotated categories (skipped if ``instances`` is None) and at least two
    usable captions. The prompt caption is chosen at random per image; the rest
    become references. Captions already used (or in ``exclude``) are skipped so
    the prompt set has no duplicates.
    """
    rng = random.Random(seed)
    exclude = {e.lower() for e in (exclude or set())}

    caps_by_img: dict[int, list[str]] = defaultdict(list)
    for a in captions["annotations"]:
        c = _clean(a["caption"])
        if c and len(c.split()) <= max_words:
            caps_by_img[int(a["image_id"])].append(c)

    cats_by_img: dict[int, set[int]] = defaultdict(set)
    if instances is not None:
        for a in instances["annotations"]:
            cats_by_img[int(a["image_id"])].add(int(a["category_id"]))

    eligible = sorted(
        i for i, caps in caps_by_img.items()
        if len(caps) >= 2 and (instances is None or len(cats_by_img[i]) >= min_objects)
    )
    if len(eligible) < n:
        raise ValueError(f"Only {len(eligible)} eligible COCO images, need {n}.")
    rng.shuffle(eligible)

    cat_names = {}
    if instances is not None:
        cat_names = {int(c["id"]): c["name"] for c in instances["categories"]}

    chosen: list[dict] = []
    used = set(exclude)
    for img_id in eligible:
        caps = sorted(caps_by_img[img_id])
        order = list(range(len(caps)))
        rng.shuffle(order)
        pick = next((k for k in order if caps[k].lower() not in used), None)
        if pick is None:
            continue
        prompt = caps[pick]
        used.add(prompt.lower())
        chosen.append({
            "pid": f"coco_{img_id:012d}",
            "prompt": prompt,
            "source": "coco_val2017",
            "coco_image_id": img_id,
            "coco_file_name": f"{img_id:012d}.jpg",
            "references": [c for k, c in enumerate(caps) if k != pick],
            "coco_categories": sorted(cat_names.get(c, str(c)) for c in cats_by_img[img_id]),
        })
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise ValueError(f"Could only select {len(chosen)} unique captions, need {n}.")
    return chosen


def tag_parsable(rows: list[dict]) -> None:
    """Record how many attribute pairs / relation triples the rule-based
    parsers find, so the applicable-n of binding and relation metrics is known
    before any image is scored. Skipped if the scorer module can't import."""
    try:
        from evaluation.metrics import parse_attribute_pairs, parse_spatial_relations
    except Exception as exc:  # torch not installed on a login node, etc.
        logger.warning("Parser tagging skipped (%s).", exc)
        return
    for r in rows:
        r["n_attr_pairs"] = len(parse_attribute_pairs(r["prompt"]))
        r["n_rel_triples"] = len(parse_spatial_relations(r["prompt"]))


def build_manifest(compositional: list[str], coco_rows: list[dict],
                   sweep_coco: int, seed: int) -> list[dict]:
    rows: list[dict] = []
    for i, p in enumerate(compositional):
        rows.append({"pid": f"comp_{i:03d}", "prompt": p, "source": "rq5_compositional",
                     "rq5_idx": i, "subsets": ["all", "compositional", "sweep"]})
    rng = random.Random(seed + 1)
    sweep_ids = set(rng.sample([r["pid"] for r in coco_rows], min(sweep_coco, len(coco_rows))))
    for r in coco_rows:
        r = dict(r)
        r["subsets"] = ["all", "coco"] + (["sweep"] if r["pid"] in sweep_ids else [])
        rows.append(r)
    pids = [r["pid"] for r in rows]
    assert len(pids) == len(set(pids)), "duplicate pid"
    return rows


def write_yaml(rows: list[dict], path: Path) -> None:
    import yaml
    data = {
        "fp_all": [r["prompt"] for r in rows],
        "fp_compositional": [r["prompt"] for r in rows if "compositional" in r["subsets"]],
        "fp_coco": [r["prompt"] for r in rows if "coco" in r["subsets"]],
        "fp_sweep": [r["prompt"] for r in rows if "sweep" in r["subsets"]],
    }
    header = ("# config/prompts_fp.yaml -- GENERATED by experiments/fp_build_prompts.py.\n"
              "# Four-pipeline rerun prompt sets. Do not edit by hand; rebuild instead.\n"
              "# COCO captions: Chen et al. 2015 / Lin et al. 2014, CC BY 4.0.\n")
    path.write_text(header + yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=1000))


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captions", required=True, help="captions_val2017.json")
    ap.add_argument("--instances", default=None, help="instances_val2017.json (for the >=2 objects filter)")
    ap.add_argument("--n-coco", type=int, default=500)
    ap.add_argument("--sweep-coco", type=int, default=100, help="COCO prompts in the sweep subset")
    ap.add_argument("--min-objects", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--yaml-out", default="config/prompts_fp.yaml")
    ap.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from utils.fp_data import write_jsonl
    from utils.prompt_io import load_prompts

    out = Path(args.root) / "prompts.jsonl"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists. Pass --force to rebuild (this changes the prompt set).")

    compositional = load_prompts("rq5_compositional")
    captions = json.loads(Path(args.captions).read_text())
    instances = json.loads(Path(args.instances).read_text()) if args.instances else None
    if instances is None:
        logger.warning("No instances file: the >= %d objects filter is OFF.", args.min_objects)

    coco = select_coco(captions, instances, n=args.n_coco, seed=args.seed,
                       min_objects=args.min_objects, exclude=set(compositional))
    rows = build_manifest(compositional, coco, args.sweep_coco, args.seed)
    tag_parsable(rows)
    write_jsonl(out, rows)
    write_yaml(rows, Path(args.yaml_out))

    n_attr = sum(1 for r in rows if r.get("n_attr_pairs", 0) > 0)
    n_rel = sum(1 for r in rows if r.get("n_rel_triples", 0) > 0)
    logger.info("Wrote %d prompts to %s (%d compositional, %d COCO, %d in sweep subset). "
                "Parsable: %d with attribute pairs, %d with relation triples.",
                len(rows), out, len(compositional), len(coco),
                sum("sweep" in r["subsets"] for r in rows), n_attr, n_rel)


if __name__ == "__main__":
    main()
