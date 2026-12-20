"""
experiments/fp_fid.py

FID for all four pipelines, per (cfg, steps) cell, seeds pooled, against real
COCO val2017 images (torchmetrics, Inception 2048-d).

Two reference sets:
    --ref-dir     the general COCO val2017 reference (as the earlier FID sweep)
    matched       for the COCO subset only: the very val2017 images whose
                  captions were the prompts (from the manifest's coco_file_name),
                  read from --coco-image-dir. Same content distribution, so this
                  is the fairer realism comparison for the COCO prompts.

Every cell of a comparison uses the same number of generated images, so
cross-pipeline differences are comparable even though absolute FID at a few
thousand images is biased upward. A 95% interval is added by bootstrap over
generated images (``--bootstrap``, default 0 = off; it is slow).

Output: <root>/fid/fid_results.json  {"<pipeline>|cfg<c>|steps<s>|<ref>": {...}}
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _load_uint8(paths, size: int = 299):
    import numpy as np
    import torch
    from PIL import Image
    ims = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB").resize((size, size))
            ims.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
        except Exception as e:  # unreadable file: skip, but say so
            logger.warning("skip %s (%s)", p, e)
    return torch.stack(ims).to(torch.uint8) if ims else None


def _fid(ref, gen, dev) -> float:
    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(dev)
    for k in range(0, ref.shape[0], 64):
        fid.update(ref[k:k + 64].to(dev), real=True)
    for k in range(0, gen.shape[0], 64):
        fid.update(gen[k:k + 64].to(dev), real=False)
    v = float(fid.compute())
    del fid
    if dev == "cuda":
        torch.cuda.empty_cache()
    return v


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--images", default="images")
    ap.add_argument("--ref-dir", default="/datasets/onailana/coco/val2017")
    ap.add_argument("--ref-max", type=int, default=5000)
    ap.add_argument("--coco-image-dir", default="/datasets/onailana/coco/val2017")
    ap.add_argument("--subset", default="all")
    ap.add_argument("--bootstrap", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import random
    import torch
    from utils.fp_data import load_manifest
    from utils.pipelines import PIPELINES

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(args.root)
    manifest = load_manifest(root, args.subset)
    pids_all = {r["pid"] for r in manifest}
    coco_rows = [r for r in manifest if r.get("coco_file_name")]
    pids_coco = {r["pid"] for r in coco_rows}

    ref_paths = sorted(glob.glob(str(Path(args.ref_dir) / "*.jpg")))[: args.ref_max]
    refs = {"coco_val": _load_uint8(ref_paths)}
    matched = [str(Path(args.coco_image_dir) / r["coco_file_name"]) for r in coco_rows]
    matched = [p for p in matched if Path(p).exists()]
    if matched:
        refs["coco_matched"] = _load_uint8(matched)
    logger.info("references: %s", {k: (None if v is None else tuple(v.shape)) for k, v in refs.items()})

    cells = sorted({d.name for p in PIPELINES for d in (root / args.images / p).glob("cfg*_steps*")})
    results = {}
    for cell in cells:
        files = {p: sorted(glob.glob(str(root / args.images / p / cell / "*.png"))) for p in PIPELINES}
        for ref_name, ref in refs.items():
            if ref is None:
                continue
            keep = pids_coco if ref_name == "coco_matched" else pids_all
            sel = {p: [f for f in fs if Path(f).name.split("_cfg")[0] in keep] for p, fs in files.items()}
            n = min(len(v) for v in sel.values())
            if n == 0:
                logger.warning("%s/%s: a pipeline has no images; skipped (all four are required).", cell, ref_name)
                continue
            for p in PIPELINES:
                gen = _load_uint8(sel[p][:n])
                entry = {"fid": _fid(ref, gen, dev), "n_gen": int(gen.shape[0]), "n_ref": int(ref.shape[0])}
                if args.bootstrap:
                    rng = random.Random(0)
                    boots = sorted(_fid(ref, gen[[rng.randrange(n) for _ in range(n)]], dev)
                                   for _ in range(args.bootstrap))
                    entry["ci95"] = [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]]
                results[f"{p}|{cell}|{ref_name}"] = entry
                logger.info("%-10s %-16s %-13s FID=%.2f (n=%d)", p, cell, ref_name, entry["fid"], n)

    (root / "fid").mkdir(parents=True, exist_ok=True)
    (root / "fid" / "fid_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
