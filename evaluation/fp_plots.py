"""
evaluation/fp_plots.py

Figures for the four-pipeline rerun. Rules every figure follows:
  * all four pipelines, always in the order raw -> Llama -> LLaDA -> LLaDA PoE
    (utils.pipelines), raw in grey as the control; a figure refuses to draw if
    a pipeline is missing
  * values are prompt-level means (seeds averaged first) with 95% bootstrap CIs
  * difference-from-raw panels sit beside absolute panels
  * each figure is drawn per subset (all / compositional / coco)

Figures (PDF + PNG in <root>/plots/):
    fp_image_metrics_<cell>_<subset>   absolute means + delta-vs-raw forest, image side
    fp_text_metrics_<subset>           distributions of the text-side metrics
    fp_cfg_sweep_<metric>_<subset>     metric vs guidance scale, four lines
    fp_fid_vs_cfg                      FID vs guidance scale, four lines
    fp_steps_cfg_<metric>_<subset>     RQ6 image axis heatmaps, one per pipeline
    fp_below_eye_<cell>_<subset>       DINOv2/LPIPS distance from raw, seed diversity

Usage: python -m evaluation.fp_plots --root outputs/sdxl/fp
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

IMAGE_PANEL = [("vqascore", "VQAScore"), ("clip", "CLIPScore"), ("binding_strict", "Attribute binding"),
               ("relation_acc", "Relation acc. (BLIP-2)"), ("spatial_acc", "Spatial acc. (boxes)")]
TEXT_PANEL = [("bleu_prompt", "BLEU vs prompt"), ("bleu_refs", "BLEU vs COCO refs"),
              ("bertscore_r", "BERTScore recall"), ("perplexity", "Perplexity (Qwen3-8B)"),
              ("token_entropy", "Token entropy (nats)"), ("clip_tokens", "CLIP tokens")]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    return plt


def _save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    _plt().close(fig)
    logger.info("saved %s", out_dir / name)


def _stars(p: Optional[float]) -> str:
    if p is None or p != p:
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def _ci_mean(vals: list[float]) -> tuple[float, float, float]:
    from experiments.fp_stats import bootstrap_ci
    a = np.asarray([v for v in vals if v == v], dtype=float)
    if a.size == 0:
        return (float("nan"),) * 3
    lo, hi = bootstrap_ci(a, n_boot=2000)
    return float(a.mean()), lo, hi


# ---------------------------------------------------------------------------
# Image metrics: absolute + delta vs raw (reads the stats json)
# ---------------------------------------------------------------------------

def plot_image_metrics(stats: dict, subset: str, out_dir: Path, cell: str) -> None:
    from utils.pipelines import PIPELINES, REWRITERS, COLOURS, SHORT_LABELS
    plt = _plt()
    res = {r["metric"]: r for r in stats["subsets"].get(subset, {}).get("results", [])}
    panels = [(m, t) for m, t in IMAGE_PANEL if m in res and "descriptive" in res[m]]
    if not panels:
        return
    fig, axes = plt.subplots(2, len(panels), figsize=(2.6 * len(panels), 5.2), squeeze=False)
    for j, (m, title) in enumerate(panels):
        r = res[m]
        ax = axes[0][j]
        means = [r["descriptive"][p]["mean"] for p in PIPELINES]
        lo = [r["descriptive"][p]["mean"] - r["descriptive"][p]["ci95"][0] for p in PIPELINES]
        hi = [r["descriptive"][p]["ci95"][1] - r["descriptive"][p]["mean"] for p in PIPELINES]
        ax.bar(range(4), means, yerr=[lo, hi], color=[COLOURS[p] for p in PIPELINES], capsize=3)
        ax.set_xticks(range(4), [SHORT_LABELS[p] for p in PIPELINES], rotation=30, ha="right")
        ax.set_title(f"{title}\n(n={r['n_prompts']})")
        ax.axhline(means[0], color=COLOURS["raw"], ls="--", lw=0.8)
        ax2 = axes[1][j]
        comps = {(c["a"], c["b"]): c for c in r.get("comparisons", [])}
        for k, p in enumerate(REWRITERS):
            c = comps.get((p, "raw"))
            if not c:
                continue
            lo_, hi_ = c["ci95_mean_diff"]
            ax2.errorbar(c["mean_diff"], k, xerr=[[c["mean_diff"] - lo_], [hi_ - c["mean_diff"]]],
                         fmt="o", color=COLOURS[p], capsize=3)
            ax2.annotate(_stars(c.get("p_holm")), (hi_, k), xytext=(4, -3), textcoords="offset points")
        ax2.axvline(0, color=COLOURS["raw"], ls="--", lw=0.8)
        ax2.set_yticks(range(len(REWRITERS)), [SHORT_LABELS[p] for p in REWRITERS])
        ax2.set_ylim(-0.6, len(REWRITERS) - 0.4)
        ax2.invert_yaxis()
        ax2.set_xlabel("difference from raw")
    fig.suptitle(f"Image side, all four pipelines vs raw control ({cell}, {subset})")
    fig.tight_layout()
    _save(fig, out_dir, f"fp_image_metrics_{cell}_{subset}")


# ---------------------------------------------------------------------------
# Text metrics: distributions
# ---------------------------------------------------------------------------

def plot_text_metrics(text_rows: list[dict], subset: str, out_dir: Path) -> None:
    from utils.pipelines import PIPELINES, COLOURS, SHORT_LABELS, require_all
    plt = _plt()
    rows = [r for r in text_rows if subset in r.get("subsets", [])]
    if not rows:
        return
    require_all({r["pipeline"] for r in rows}, "text metrics plot")
    panels = [(m, t) for m, t in TEXT_PANEL
              if any(isinstance(r.get(m), (int, float)) and r.get(m) == r.get(m) for r in rows)]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.2), squeeze=False)
    for j, (m, title) in enumerate(panels):
        ax = axes[0][j]
        data = [[r[m] for r in rows if r["pipeline"] == p and r.get(m) == r.get(m) and r.get(m) is not None]
                for p in PIPELINES]
        if m == "perplexity":
            data = [[math.log10(v) for v in d if v > 0] for d in data]
            title += " (log10)"
        keep = [k for k, d in enumerate(data) if d]
        parts = ax.violinplot([data[k] for k in keep], positions=keep, showmedians=True, widths=0.8)
        for body, k in zip(parts["bodies"], keep):
            body.set_facecolor(COLOURS[PIPELINES[k]])
            body.set_alpha(0.7)
        ax.set_xticks(range(4), [SHORT_LABELS[p] for p in PIPELINES], rotation=30, ha="right")
        ax.set_title(title)
    fig.suptitle(f"Text side, all four pipelines ({subset}; raw is the reference)")
    fig.tight_layout()
    _save(fig, out_dir, f"fp_text_metrics_{subset}")


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------

def _prompt_means(rows: list[dict], field: str, key) -> dict:
    """{key(row): {pipeline: [prompt-level seed means]}}"""
    acc: dict = defaultdict(list)
    for r in rows:
        v = r.get(field)
        if v is not None and v == v:
            acc[(key(r), r["pipeline"], r["pid"])].append(float(v))
    out: dict = defaultdict(lambda: defaultdict(list))
    for (k, p, _pid), vs in acc.items():
        out[k][p].append(sum(vs) / len(vs))
    return out


def plot_cfg_sweep(rows: list[dict], field: str, title: str, subset: str, out_dir: Path,
                   steps: int, subsets_of: dict) -> None:
    from utils.pipelines import PIPELINES, COLOURS, LABELS
    plt = _plt()
    rows = [r for r in rows if int(r["steps"]) == steps and subset in subsets_of.get(r["pid"], ())]
    pm = _prompt_means(rows, field, key=lambda r: float(r["cfg"]))
    cfgs = sorted(pm)
    if len(cfgs) < 3:
        return
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for p in PIPELINES:
        stats = [_ci_mean(pm[c][p]) for c in cfgs]
        m = [s[0] for s in stats]
        ax.plot(cfgs, m, marker="o", ms=3, color=COLOURS[p], label=LABELS[p],
                ls="--" if p == "raw" else "-")
        ax.fill_between(cfgs, [s[1] for s in stats], [s[2] for s in stats], color=COLOURS[p], alpha=0.15)
    ax.set_xlabel("guidance scale (CFG)")
    ax.set_ylabel(title)
    ax.set_title(f"{title} vs guidance, all four pipelines ({subset}, {steps} steps)")
    ax.legend(frameon=False)
    _save(fig, out_dir, f"fp_cfg_sweep_{field}_{subset}")


def plot_fid_vs_cfg(fid: dict, out_dir: Path, ref: str = "coco_val") -> None:
    from utils.pipelines import PIPELINES, COLOURS, LABELS
    plt = _plt()
    series: dict = defaultdict(dict)
    for k, v in fid.items():
        p, cell, r = k.split("|")
        if r != ref:
            continue
        c = float(cell.split("_")[0][3:])
        s = int(cell.split("steps")[1])
        series[s].setdefault(p, {})[c] = v
    for s, by_p in series.items():
        if any(p not in by_p for p in PIPELINES):
            logger.warning("FID steps=%s lacks a pipeline; skipped.", s)
            continue
        cfgs = sorted(set.intersection(*[set(by_p[p]) for p in PIPELINES]))
        if len(cfgs) < 2:
            continue
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for p in PIPELINES:
            ys = [by_p[p][c]["fid"] for c in cfgs]
            ax.plot(cfgs, ys, marker="o", ms=3, color=COLOURS[p], label=LABELS[p],
                    ls="--" if p == "raw" else "-")
        ax.set_xlabel("guidance scale (CFG)")
        ax.set_ylabel(f"FID vs {ref} (lower is better)")
        ax.set_title(f"FID vs guidance, all four pipelines ({s} steps)")
        ax.legend(frameon=False)
        _save(fig, out_dir, f"fp_fid_vs_cfg_steps{s}_{ref}")


def plot_steps_cfg(rows: list[dict], field: str, title: str, subset: str, out_dir: Path,
                   subsets_of: dict) -> None:
    from utils.pipelines import PIPELINES, LABELS
    plt = _plt()
    rows = [r for r in rows if subset in subsets_of.get(r["pid"], ())]
    pm = _prompt_means(rows, field, key=lambda r: (int(r["steps"]), float(r["cfg"])))
    steps = sorted({k[0] for k in pm})
    cfgs = sorted({k[1] for k in pm})
    if len(steps) < 2 or len(cfgs) < 2:
        return
    grids = {p: np.array([[np.mean(pm[(s, c)][p]) if pm[(s, c)][p] else np.nan for c in cfgs]
                          for s in steps]) for p in PIPELINES}
    vmin = np.nanmin([g for g in grids.values()])
    vmax = np.nanmax([g for g in grids.values()])
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, p in zip(axes, PIPELINES):
        im = ax.imshow(grids[p], origin="lower", aspect="auto", vmin=vmin, vmax=vmax, cmap="viridis")
        ax.set_xticks(range(len(cfgs)), [f"{c:g}" for c in cfgs])
        ax.set_yticks(range(len(steps)), [str(s) for s in steps])
        ax.set_xlabel("CFG")
        ax.set_title(LABELS[p])
    axes[0].set_ylabel("denoising steps")
    fig.colorbar(im, ax=axes, shrink=0.8, label=title)
    fig.suptitle(f"{title}: steps x CFG, all four pipelines ({subset})")
    _save(fig, out_dir, f"fp_steps_cfg_{field}_{subset}")


def plot_below_eye(perc: list[dict], div: list[dict], subset: str, out_dir: Path, cell_cfg: float,
                   cell_steps: int, subsets_of: dict) -> None:
    from utils.pipelines import PIPELINES, COLOURS, SHORT_LABELS
    plt = _plt()
    sel = lambda rows: [r for r in rows if float(r["cfg"]) == cell_cfg and int(r["steps"]) == cell_steps
                        and subset in subsets_of.get(r["pid"], ())]
    perc, div = sel(perc), sel(div)
    if not perc:
        return
    panels = [("dino_from_raw", "DINOv2 distance from raw image", perc),
              ("lpips_from_raw", "LPIPS distance from raw image", perc),
              ("dino_seed_diversity", "DINOv2 diversity across seeds", div)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (f, title, rows) in zip(axes, panels):
        pm = _prompt_means(rows, f, key=lambda r: 0)[0]
        stats = [_ci_mean(pm[p]) for p in PIPELINES]
        ax.bar(range(4), [s[0] for s in stats],
               yerr=[[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]],
               color=[COLOURS[p] for p in PIPELINES], capsize=3)
        ax.set_xticks(range(4), [SHORT_LABELS[p] for p in PIPELINES], rotation=30, ha="right")
        ax.set_title(title)
    fig.suptitle(f"What the eye misses: how far each pipeline moves the image ({subset})")
    fig.tight_layout()
    _save(fig, out_dir, f"fp_below_eye_cfg{cell_cfg:g}_steps{cell_steps}_{subset}")


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--cfg", type=float, default=7.5)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--sweep-steps", type=int, default=50)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from utils.fp_data import load_manifest, read_jsonl
    root = Path(args.root)
    out_dir = root / "plots"
    subsets_of = {r["pid"]: set(r.get("subsets", [])) for r in load_manifest(root)}
    cell = f"cfg{args.cfg:g}_steps{args.steps}"
    stats_path = root / "stats" / f"stats_{cell}.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else None
    text_rows = read_jsonl(root / "text_metrics.jsonl")
    score = {m: read_jsonl(root / "scores" / f"{m}.jsonl") for m in ("vqascore", "clip")}
    perc = read_jsonl(root / "scores" / "perceptual.jsonl")
    div = read_jsonl(root / "scores" / "perceptual_diversity.jsonl")

    for subset in ("all", "compositional", "coco"):
        if stats:
            plot_image_metrics(stats, subset, out_dir, cell)
        if text_rows:
            plot_text_metrics(text_rows, subset, out_dir)
        for m, title in (("vqascore", "VQAScore"), ("clip", "CLIPScore")):
            if score[m]:
                plot_cfg_sweep(score[m], m, title, subset, out_dir, args.sweep_steps, subsets_of)
                plot_steps_cfg(score[m], m, title, subset, out_dir, subsets_of)
        plot_below_eye(perc, div, subset, out_dir, args.cfg, args.steps, subsets_of)
    fid_path = root / "fid" / "fid_results.json"
    if fid_path.exists():
        fid = json.loads(fid_path.read_text())
        plot_fid_vs_cfg(fid, out_dir, "coco_val")
        plot_fid_vs_cfg(fid, out_dir, "coco_matched")


if __name__ == "__main__":
    main()
