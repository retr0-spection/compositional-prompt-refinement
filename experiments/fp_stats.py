"""
experiments/fp_stats.py

Wave 6: statistics for the four-pipeline rerun. This is also the significance
script the earlier RQ5 results notes referred to but the repo never contained.

Unit of analysis: the prompt. Image metrics are first averaged over the five
seeds of each (prompt, pipeline), so sampler noise is averaged out before
testing and every prompt counts once. Only prompts with a value for ALL FOUR
pipelines enter a test (complete cases), so every comparison contains all four.

Per metric and per subset (all / compositional / coco):
  * descriptive: mean, median, 95% bootstrap CI for each pipeline
  * omnibus: Friedman test across the four pipelines, with Kendall's W
  * planned pairwise comparisons (utils.pipelines.PLANNED_COMPARISONS):
        Llama vs raw, LLaDA vs raw, PoE vs raw, PoE vs LLaDA, PoE vs Llama
    Wilcoxon signed-rank (two-sided), paired mean difference with a 95%
    bootstrap CI over prompts, matched-pairs rank-biserial r, Cohen's d_z,
    and Holm-adjusted p-values within the metric's family of 5 comparisons
  * a sign test as well for the near-binary relation/spatial accuracies
Extras:
  * mixed-effects check (statsmodels, if installed): metric ~ pipeline with a
    random intercept per prompt, on the per-seed rows
  * perplexity with length controlled: OLS log(ppl) ~ pipeline + log(tokens)
  * text-to-image transfer: Spearman correlation across prompts between the
    PoE-minus-LLaDA gain in constraint coverage and in each image metric

Output: <root>/stats/stats_<cell>.json and <root>/stats/summary_<cell>.md
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

IMAGE_METRICS = {
    # file stem: [fields]
    "vqascore": ["vqascore"],
    "clip": ["clip"],
    "binding": ["binding_strict", "binding_gated", "presence", "binding_legacy"],
    "relation": ["relation_acc"],
    "spatial": ["spatial_acc"],
    "perceptual": ["dino_from_raw", "lpips_from_raw"],
}
DIVERSITY_FIELDS = ["dino_seed_diversity"]
TEXT_METRICS = ["bleu_prompt", "bleu_refs", "bertscore_r", "bertscore_f1", "perplexity",
                "token_entropy", "ppl_tokens", "clip_tokens", "constraint_kept77", "word_count",
                "jaccard_div", "rep3", "literal_cov_all", "literal_cov_attr", "literal_cov_rel",
                "graph_cov_all"]
SIGN_TEST = {"relation_acc", "spatial_acc"}
# Metrics where raw is the ceiling or zero by construction: its row is shown
# but comparisons against raw are not meaningful and are skipped.
RAW_DEGENERATE = {"bleu_prompt", "bertscore_r", "bertscore_f1", "jaccard_div",
                  "dino_from_raw", "lpips_from_raw", "literal_cov_all", "literal_cov_attr",
                  "literal_cov_rel"}


# ---------------------------------------------------------------------------
# Pure-numpy helpers (unit-tested in tests/test_fp_stats.py)
# ---------------------------------------------------------------------------

def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaNs pass through, not counted)."""
    idx = [i for i, p in enumerate(pvals) if p == p]
    m = len(idx)
    adj = [float("nan")] * len(pvals)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda k: pvals[k])):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def bootstrap_ci(x: Sequence[float], n_boot: int = 10000, seed: int = 0,
                 stat=np.mean) -> tuple[float, float]:
    """Percentile 95% CI of ``stat`` over resampled observations."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = stat(a[rng.integers(0, a.size, size=(n_boot, a.size))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def rank_biserial(diff: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation (Kerby 2014): (W+ - W-) / (W+ + W-)."""
    d = np.asarray(diff, dtype=float)
    d = d[(d != 0) & ~np.isnan(d)]
    if d.size == 0:
        return 0.0
    ranks = _rankdata(np.abs(d))
    wp, wm = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def cohens_dz(diff: Sequence[float]) -> float:
    d = np.asarray(diff, dtype=float)
    d = d[~np.isnan(d)]
    if d.size < 2 or d.std(ddof=1) == 0:
        return float("nan")
    return float(d.mean() / d.std(ddof=1))


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=float)
    sa = a[order]
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def kendalls_w(chi2: float, n: int, k: int) -> float:
    return float(chi2 / (n * (k - 1))) if n and k > 1 else float("nan")


def complete_cases(per_prompt: dict[str, dict[str, float]], pipelines: Sequence[str]) -> list[str]:
    """Prompts with a finite value for every pipeline."""
    out = []
    for pid, vals in per_prompt.items():
        if all(p in vals and vals[p] is not None and math.isfinite(vals[p]) for p in pipelines):
            out.append(pid)
    return sorted(out)


def seed_mean(rows: list[dict], field: str) -> dict[str, dict[str, float]]:
    """{pid: {pipeline: mean over seeds}} for one field, ignoring NaNs."""
    acc: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        v = r.get(field)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        acc[(r["pid"], r["pipeline"])].append(float(v))
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for (pid, p), vs in acc.items():
        out[pid][p] = sum(vs) / len(vs)
    return out


# ---------------------------------------------------------------------------
# Tests that need scipy
# ---------------------------------------------------------------------------

def analyse_metric(per_prompt: dict[str, dict[str, float]], metric: str,
                   n_boot: int = 10000) -> dict:
    from scipy import stats
    from utils.pipelines import PIPELINES, PLANNED_COMPARISONS, BASELINE

    pids = complete_cases(per_prompt, PIPELINES)
    res: dict = {"metric": metric, "n_prompts": len(pids)}
    if len(pids) < 5:
        res["note"] = "fewer than 5 complete prompts; not tested"
        return res
    X = {p: np.array([per_prompt[pid][p] for pid in pids]) for p in PIPELINES}
    res["descriptive"] = {p: {"mean": float(X[p].mean()), "median": float(np.median(X[p])),
                              "sd": float(X[p].std(ddof=1)), "ci95": bootstrap_ci(X[p], n_boot)}
                          for p in PIPELINES}
    try:
        chi2, p_f = stats.friedmanchisquare(*[X[p] for p in PIPELINES])
        res["friedman"] = {"chi2": float(chi2), "p": float(p_f),
                           "kendalls_w": kendalls_w(chi2, len(pids), len(PIPELINES))}
    except ValueError as exc:  # e.g. all values identical
        res["friedman"] = {"note": str(exc)}

    comps = []
    for a, b in PLANNED_COMPARISONS:
        if b == BASELINE and metric in RAW_DEGENERATE:
            continue
        d = X[a] - X[b]
        entry = {"a": a, "b": b, "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
                 "ci95_mean_diff": bootstrap_ci(d, n_boot), "rank_biserial": rank_biserial(d),
                 "cohens_dz": cohens_dz(d), "n": int(d.size)}
        if np.all(d == 0):
            entry["p"] = 1.0
        else:
            entry["p"] = float(stats.wilcoxon(X[a], X[b], zero_method="wilcox",
                                              alternative="two-sided").pvalue)
        if metric in SIGN_TEST:
            pos, neg = int((d > 0).sum()), int((d < 0).sum())
            entry["sign_test_p"] = float(stats.binomtest(pos, pos + neg).pvalue) if pos + neg else 1.0
        comps.append(entry)
    for e, ph in zip(comps, holm([e["p"] for e in comps])):
        e["p_holm"] = ph
    res["comparisons"] = comps
    return res


def mixed_model(rows: list[dict], field: str) -> Optional[dict]:
    """metric ~ pipeline (raw reference) + random intercept per prompt."""
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except ImportError:
        return None
    df = pd.DataFrame([{"pid": r["pid"], "pipeline": r["pipeline"], "y": r.get(field)} for r in rows])
    df = df.dropna()
    if df["pipeline"].nunique() < 4 or len(df) < 20:
        return None
    try:
        fit = smf.mixedlm("y ~ C(pipeline, Treatment('raw'))", df, groups=df["pid"]).fit(method="lbfgs")
    except Exception as exc:
        return {"note": f"mixedlm failed: {exc}"}
    return {k: {"coef": float(fit.params[k]), "p": float(fit.pvalues[k])}
            for k in fit.params.index if k.startswith("C(pipeline")}


def perplexity_length_model(text_rows: list[dict]) -> Optional[dict]:
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except ImportError:
        return None
    df = pd.DataFrame([{"pipeline": r["pipeline"], "ppl": r.get("perplexity"), "n": r.get("ppl_tokens")}
                       for r in text_rows]).dropna()
    df = df[(df.ppl > 0) & (df.n > 0)]
    if df.empty:
        return None
    df["lppl"], df["ln"] = np.log(df.ppl), np.log(df.n)
    fit = smf.ols("lppl ~ C(pipeline, Treatment('raw')) + ln", df).fit()
    return {k: {"coef": float(fit.params[k]), "p": float(fit.pvalues[k])} for k in fit.params.index}


def transfer(text_pp: dict, img_pp: dict) -> dict:
    """Spearman across prompts: (PoE - LLaDA) coverage gain vs image gain."""
    from scipy import stats
    pids = sorted(set(text_pp) & set(img_pp))
    xs, ys = [], []
    for pid in pids:
        t, i = text_pp[pid], img_pp[pid]
        if all(k in t for k in ("llada_poe", "llada")) and all(k in i for k in ("llada_poe", "llada")):
            xs.append(t["llada_poe"] - t["llada"])
            ys.append(i["llada_poe"] - i["llada"])
    if len(xs) < 10:
        return {"n": len(xs)}
    rho, p = stats.spearmanr(xs, ys)
    return {"n": len(xs), "spearman_rho": float(rho), "p": float(p)}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _md_table(results: list[dict]) -> str:
    from utils.pipelines import PIPELINES, SHORT_LABELS
    lines = ["| Metric | n | " + " | ".join(SHORT_LABELS[p] for p in PIPELINES) + " | Friedman p |",
             "|---|---|" + "---|" * (len(PIPELINES) + 1)]
    for r in results:
        if "descriptive" not in r:
            continue
        cells = [f"{r['descriptive'][p]['mean']:.4g}" for p in PIPELINES]
        fp = r.get("friedman", {}).get("p")
        fp_txt = f"{fp:.2g}" if fp is not None else "-"
        lines.append(f"| {r['metric']} | {r['n_prompts']} | " + " | ".join(cells) + f" | {fp_txt} |")
    lines += ["", "| Metric | Comparison | Mean diff [95% CI] | r_rb | p (Holm) |", "|---|---|---|---|---|"]
    for r in results:
        for c in r.get("comparisons", []):
            lo, hi = c["ci95_mean_diff"]
            lines.append(f"| {r['metric']} | {SHORT_LABELS[c['a']]} - {SHORT_LABELS[c['b']]} | "
                         f"{c['mean_diff']:+.4g} [{lo:+.3g}, {hi:+.3g}] | {c['rank_biserial']:+.2f} | "
                         f"{c['p_holm']:.2g} |")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs/sdxl/fp")
    ap.add_argument("--cfg", type=float, default=7.5)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from utils.fp_data import load_manifest, read_jsonl
    root = Path(args.root)
    subsets_of = {r["pid"]: set(r.get("subsets", [])) for r in load_manifest(root)}
    cell = f"cfg{args.cfg:g}_steps{args.steps}"

    img_rows: dict[str, list[dict]] = {}
    for stem in IMAGE_METRICS:
        rows = [r for r in read_jsonl(root / "scores" / f"{stem}.jsonl")
                if float(r["cfg"]) == args.cfg and int(r["steps"]) == args.steps]
        if rows:
            img_rows[stem] = rows
    div_rows = [r for r in read_jsonl(root / "scores" / "perceptual_diversity.jsonl")
                if float(r["cfg"]) == args.cfg and int(r["steps"]) == args.steps]
    text_rows = read_jsonl(root / "text_metrics.jsonl")

    out: dict = {"cell": cell, "subsets": {}}
    for subset in ("all", "compositional", "coco"):
        keep = {pid for pid, s in subsets_of.items() if subset in s}
        results = []
        img_pp: dict[str, dict] = {}
        for stem, fields in IMAGE_METRICS.items():
            rows = [r for r in img_rows.get(stem, []) if r["pid"] in keep]
            for f in fields:
                pp = seed_mean(rows, f)
                img_pp[f] = pp
                if pp:
                    r = analyse_metric(pp, f, args.n_boot)
                    mm = mixed_model(rows, f)
                    if mm:
                        r["mixed_model"] = mm
                    results.append(r)
        for f in DIVERSITY_FIELDS:
            pp = seed_mean([r for r in div_rows if r["pid"] in keep], f)
            if pp:
                results.append(analyse_metric(pp, f, args.n_boot))
        trows = [r for r in text_rows if r["pid"] in keep]
        text_pp: dict[str, dict] = {}
        for f in TEXT_METRICS:
            pp = seed_mean(trows, f)
            text_pp[f] = pp
            if pp:
                results.append(analyse_metric(pp, f, args.n_boot))
        block: dict = {"results": results}
        plm = perplexity_length_model(trows)
        if plm:
            block["perplexity_length_ols"] = plm
        cov = text_pp.get("literal_cov_all") or {}
        if cov:
            block["transfer"] = {f: transfer(cov, img_pp[f]) for f in ("vqascore", "clip", "binding_strict",
                                                                       "relation_acc", "spatial_acc")
                                 if img_pp.get(f)}
        out["subsets"][subset] = block
        (root / "stats").mkdir(parents=True, exist_ok=True)
        (root / "stats" / f"summary_{cell}_{subset}.md").write_text(
            f"# Four-pipeline stats: {cell}, subset {subset}\n\n" + _md_table(results) + "\n")
    (root / "stats" / f"stats_{cell}.json").write_text(json.dumps(out, indent=2))
    logger.info("Stats written to %s", root / "stats")


if __name__ == "__main__":
    main()
