# Four-pipeline rerun

A full rerun of the experiments in which **every comparison, table and figure
contains all four pipelines**, with the raw prompt as the control:

| Key | Pipeline | What it does |
|---|---|---|
| `raw` | Raw (control) | the user prompt, unchanged |
| `llama` | Llama 3.1 | one autoregressive rewrite via Ollama, temperature 0 |
| `llada` | LLaDA | one masked-diffusion rewrite, temperature 0 |
| `llada_poe` | LLaDA PoE | LLaDA product of experts over the prompt's constraints |

Names, order and colours live in `utils/pipelines.py`; older names
(`ar_clip`, `llada_single`, `single`, `poe`, ...) map onto these keys, so earlier
caches are read without renaming anything.

## Prompts (600)

* **100 compositional**: `rq5_compositional`, same order (`comp_007` is RQ5's `prompt_007`).
* **500 COCO val2017 captions**: one caption per image, images with at least two
  annotated object categories, picked with a fixed seed. The other COCO captions
  for each image are kept as **references**, so BLEU is also reported against
  independent human captions, not only against the prompt.
* **Sweep subset (200)**: all 100 compositional + 100 COCO, fixed by seed. The
  parameter sweeps run on it because they cost ~11x more images per prompt.

Built by `experiments/fp_build_prompts.py` into `outputs/sdxl/fp/prompts.jsonl`
and `config/prompts_fp.yaml` (sets `fp_all`, `fp_compositional`, `fp_coco`,
`fp_sweep`). It needs `captions_val2017.json` and `instances_val2017.json` from
the COCO 2017 annotations archive; the val2017 images are already at
`/datasets/onailana/coco/val2017`.

Binding and relation accuracy only apply where the rule-based parsers find
attribute pairs / relation triples, which is rarer in COCO captions. The builder
records `n_attr_pairs` / `n_rel_triples` per prompt so the applicable n is known
up front; VQAScore, CLIPScore, BLEU, BERTScore and perplexity cover every prompt.
Every result is reported for `all`, `compositional` and `coco` separately.

## Metrics

**Text side** (`evaluation/text_metrics.py`; one value per prompt and pipeline,
since all rewriters decode deterministically):

* BLEU-4 (sacreBLEU) against the prompt, and against the COCO references;
  corpus BLEU with its sacreBLEU signature in `text_metrics_summary.json`
* BERTScore recall / precision / F1 against the prompt (roberta-large)
* Perplexity under **Qwen3-8B-Base** (bf16, ~16 GB GPU), a model none of the
  pipelines use, reported with **token entropy** and **scored-token count**,
  because length shifts perplexity and rewrites are far longer than raw prompts;
  `fp_stats` also fits log(perplexity) ~ pipeline + log(length)
* CLIP token count, truncation past 77, share of constraint words kept inside 77
* word count, Jaccard divergence, 3-gram repetition, distinct-2
* literal and graph constraint coverage (`--coverage`, needs Ollama)

Raw scores 1.0 on BLEU/BERTScore against the prompt by construction: it is the
ceiling there, and `fp_stats` skips those comparisons against raw.

**Image side** (`evaluation/image_metrics.py`, `evaluation/metrics.py`; every image
scored against the original prompt):

* VQAScore (CLIP-FlanT5-XXL via `t2v_metrics`; `--vqa-backend blip2` fallback)
* CLIPScore (raw cosine, as in RQ5)
* object-gated attribute binding: presence, gated, strict, and the legacy score
* BLIP-2 relation accuracy (fixed parser) and OWLv2 box-centre spatial accuracy
* FID per pipeline vs COCO val2017, and vs the matched val2017 images of the COCO prompts

**What the eye misses**: DINOv2 and LPIPS distance between each pipeline's image
and the raw image at the same seed, DINOv2 diversity across seeds, and the CLIP
trajectory through denoising (`fp_trajectory`).

## Statistics (`experiments/fp_stats.py`)

Prompt is the unit: seeds are averaged per prompt first, and only prompts with a
value for all four pipelines enter a test. Per metric and subset: Friedman
omnibus with Kendall's W; Wilcoxon signed-rank for Llama vs raw, LLaDA vs raw,
PoE vs raw, PoE vs LLaDA and PoE vs Llama, Holm-corrected within the metric;
paired mean difference with a 95% bootstrap CI, rank-biserial r and Cohen's d_z;
sign tests for relation/spatial accuracy; a mixed model with a per-prompt random
intercept when statsmodels is installed; and the text-to-image transfer
correlation (PoE minus LLaDA, coverage gain vs image gain).

## Waves (`scripts/submit_fp.sh`)

| Wave | What | Needs | Output |
|---|---|---|---|
| 0 | prompt manifest, then a 3-prompt smoke test of the chain | COCO annotations | `prompts.jsonl`, `images_smoke/` |
| 1 | conditioning text for all four (array shards, then merge) | GPU, Ollama | `texts.jsonl`, rewrite caches |
| 2 | text metrics | GPU, Ollama for coverage | `text_metrics.jsonl` |
| 3 | main images: 600 x 4 x 5 seeds, CFG 7.5, 100 steps | GPU | `images/` |
| 4 | image scores (CLIP, binding, relation, spatial, perceptual, VQAScore) | GPU | `scores/` |
| 5a | CFG sweep (12 values, 2 seeds), RQ6 steps x CFG, trajectory | GPU | `images/`, `trajectory/` |
| 5b | RQ6 LLaDA axis: 16 settings, LLaDA + PoE only | GPU | `texts_<tag>`, `images_<tag>` |
| 5c | score the sweeps, FID, RQ1 on `fp_all` | GPU | `scores/`, `fid/`, `outputs/fp_rq1/` |
| 6 | stats, then plots; image grids | CPU or small GPU | `stats/`, `plots/`, `figures/` |

Reuse: the RQ5 capstone's 400 seed-42 images (all four conditions, 100 prompts,
CFG 7.5, 100 steps) are hard-linked into place when the RQ5 trace shows the same
conditioning text; the Llama and LLaDA rewrite caches and the RQ5 PoE texts
(`rq5_text/text_pairs.jsonl`) are imported, so only the COCO captions need new
text. All sweeps share one image cache, so overlapping cells (for example CFG 7.5
at 50 steps) are rendered once.

Image counts: main run 12,000 minus 400 reused; CFG sweep 200 x 4 x 12 x 2 =
19,200; RQ6 image axis 200 x 4 x 16 = 12,800 (overlaps the sweep at 50 steps);
LLaDA axis 200 x 2 x 16 = 6,400. Run the wave 0 smoke test first and read the
seconds-per-image line in its log to size the later waves.

## Image grids (`evaluation/fp_grid.py`)

Rows are prompts, columns are raw -> Llama -> LLaDA -> LLaDA PoE at one seed.
Rows are picked by a fixed rule on the seed-averaged PoE-minus-raw VQAScore
(best, median, worst, random), never by hand, and the rule is written into a
caption file next to each figure.

## Legacy chain

`scripts/submit_hpc.sh` (RQ1-RQ6 on the T2I-CompBench sets) is unchanged and
still runs three pipelines. To add PoE to any `run_experiment.py` run, pass
`--config "pipelines=['raw','ar','llada','llada_poe']"`; the PoE pipeline reads
`outputs/rewrite_cache/llada_poe.json` and needs LLaDA + Ollama only on a cache miss.
