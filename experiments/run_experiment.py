"""
experiments/run_experiment.py

Main entry point for all experiments.

Usage
-----
    python experiments/run_experiment.py --rq 1
    python experiments/run_experiment.py --rq 2 --seed 42 --cfg 7.5
    python experiments/run_experiment.py --rq 3
    python experiments/run_experiment.py --rq 4
    python experiments/run_experiment.py --rq all   # run everything sequentially

    # Dry run (small subset, CPU-safe, no LLaDA):
    python experiments/run_experiment.py --rq 1 --dry-run

    # Override config fields:
    python experiments/run_experiment.py --rq 2 --config default_cfg_scale=5.0

Configuration is loaded from config/experiment.yaml. CLI --config overrides
take precedence over the file.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml

# Add project root to sys.path so modules resolve without installation
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(overrides: list[str] | None = None) -> dict:
    config_path = ROOT / "config" / "experiment.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        for override in overrides:
            key, _, val = override.partition("=")
            # Parse value as a Python literal; fall back to string.
            try:
                import ast
                parsed = ast.literal_eval(val)
            except (ValueError, SyntaxError):
                parsed = val
            # Support dotted keys for nested config, e.g. t2i.backbone=sdxl.
            if "." in key:
                head, _, tail = key.partition(".")
                cfg.setdefault(head, {})
                if not isinstance(cfg[head], dict):
                    cfg[head] = {}
                cfg[head][tail] = parsed
            else:
                cfg[key] = parsed
    return cfg


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------

def build_pipelines(cfg: dict, dry_run: bool = False) -> list:
    """
    Construct all ConditioningPipeline instances based on config.

    dry_run: skip LLaDA (requires GPU + 16 GB VRAM) and use CPU encoders.
    """
    from encoders.clip_encoder import CLIPEncoder, CLIPEncoderConfig
    from encoders.longclip_encoder import LongCLIPEncoder, LongCLIPEncoderConfig
    from pipeline.raw import RawPipeline
    from pipeline.ar_rewrite import ARPipeline
    from pipeline.llada_refine import LLaDAPipeline
    from rewriters.ollama_rewriter import OllamaRewriter, OllamaRewriterConfig
    from rewriters.llada_rewriter import LLaDARewriter, LLaDARewriterConfig

    device = "cpu" if dry_run else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.float16

    logger.info("Building pipelines | device=%s | dry_run=%s", device, dry_run)

    # Encoders
    clip_enc = CLIPEncoder(CLIPEncoderConfig(
        model_id=cfg.get("clip_model", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"),
        device=device, torch_dtype=dtype,
    ))
    longclip_enc = LongCLIPEncoder(LongCLIPEncoderConfig(
        checkpoint_path=cfg.get("longclip_checkpoint"),
        device=device, torch_dtype=dtype,
    ))

    encoders = []
    for enc_name in cfg.get("encoders", ["clip"]):
        if enc_name == "clip":
            encoders.append(clip_enc)
        elif enc_name == "longclip":
            encoders.append(longclip_enc)

    pipelines = []
    requested = cfg.get("pipelines", ["raw", "ar", "llada"])

    for enc in encoders:
        if "raw" in requested:
            pipelines.append(RawPipeline(encoder=enc))

        if "ar" in requested:
            cache_dir = cfg.get("rewrite_cache_dir")
            ar_cache = str(Path(cache_dir) / f"ar_{cfg.get('ollama_model', 'llama3.1')}.json") if cache_dir else None
            ollama_cfg = OllamaRewriterConfig(
                model=cfg.get("ollama_model", "llama3.1"),
                base_url=cfg.get("ollama_base_url", "http://localhost:11434"),
                timeout=cfg.get("ollama_timeout", 600),
                cache_path=ar_cache,
            )
            pipelines.append(ARPipeline(encoder=enc, rewriter=OllamaRewriter(ollama_cfg)))

        if "llada" in requested and not dry_run:
            cache_dir = cfg.get("rewrite_cache_dir")
            llada_cache = str(Path(cache_dir) / "llada.json") if cache_dir else None
            llada_cfg_raw = cfg.get("llada", {})
            llada_cfg = LLaDARewriterConfig(
                model_id=cfg.get("llada_model", "GSAI-ML/LLaDA-8B-Instruct"),
                device="cuda" if torch.cuda.is_available() else "cpu",
                gen_length=llada_cfg_raw.get("gen_length", 128),
                steps=llada_cfg_raw.get("steps", 128),
                block_length=llada_cfg_raw.get("block_length", 32),
                temperature=llada_cfg_raw.get("temperature", 0.0),
                cfg_scale=llada_cfg_raw.get("cfg_scale", 0.0),
                cache_path=llada_cache,
            )
            pipelines.append(LLaDAPipeline(encoder=enc, rewriter=LLaDARewriter(llada_cfg)))
        elif "llada" in requested and dry_run:
            logger.info("Skipping LLaDA pipeline in dry-run mode.")

        # Fourth pipeline: LLaDA product of experts. Reads the PoE cache
        # (outputs/rewrite_cache/llada_poe.json, seeded from the RQ5 text stage
        # by experiments/fp_text.py); only a cache miss needs LLaDA + Ollama.
        if "llada_poe" in requested and not dry_run:
            from pipeline.llada_poe import LLaDAPoEPipeline
            from evaluation.embedding_analysis import SemanticExtractor
            cache_dir = cfg.get("rewrite_cache_dir")
            llada_cfg_raw = cfg.get("llada", {})
            poe_rewriter = LLaDARewriter(LLaDARewriterConfig(
                model_id=cfg.get("llada_model", "GSAI-ML/LLaDA-8B-Instruct"),
                device="cuda" if torch.cuda.is_available() else "cpu",
                gen_length=llada_cfg_raw.get("gen_length", 128),
                steps=llada_cfg_raw.get("steps", 128),
                block_length=llada_cfg_raw.get("block_length", 32),
                temperature=llada_cfg_raw.get("temperature", 0.0),
                cfg_scale=llada_cfg_raw.get("cfg_scale", 0.0),
                cache_path=None,
            ))

            def _extractor_factory(_cfg=cfg):
                return SemanticExtractor(
                    use_llm=True,
                    model=_cfg.get("ollama_model", "llama3.1"),
                    base_url=_cfg.get("ollama_base_url", "http://localhost:11434"),
                )

            pipelines.append(LLaDAPoEPipeline(
                encoder=enc, rewriter=poe_rewriter,
                cache_path=str(Path(cache_dir) / "llada_poe.json") if cache_dir else None,
                extractor_factory=_extractor_factory,
            ))
        elif "llada_poe" in requested and dry_run:
            logger.info("Skipping LLaDA PoE pipeline in dry-run mode.")

    logger.info("Built %d pipelines: %s", len(pipelines), [p.name for p in pipelines])
    return pipelines


def build_runner(cfg: dict, dry_run: bool = False):
    """
    Build the T2I image generation runner.

    If the config has a `t2i:` block, use the backbone-agnostic T2IRunnerV2
    (text-in, supports sd21 and sdxl). Otherwise fall back to the legacy
    embedding-in T2IRunner (sd21 only) driven by the flat t2i_model/image_size
    keys. This lets the SDXL swap be a pure config change.
    """
    device = "cpu" if dry_run else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.float16

    if "t2i" in cfg:
        from generation.t2i_runner_v2 import T2IRunnerV2, T2IRunnerV2Config
        runner_cfg = T2IRunnerV2Config.from_dict(cfg)
        # Apply runtime overrides the block doesn't carry.
        runner_cfg.device = device
        runner_cfg.torch_dtype = dtype
        if dry_run:
            runner_cfg.num_inference_steps = 2
        logger.info("Using T2IRunnerV2 | backbone=%s | model=%s | res=%d",
                    runner_cfg.backbone, runner_cfg.model_id, runner_cfg.resolution)
        return T2IRunnerV2(config=runner_cfg)

    # Legacy path (no t2i: block).
    from generation.t2i_runner import T2IRunner, T2IRunnerConfig
    runner_cfg = T2IRunnerConfig(
        model_id=cfg.get("t2i_model", "stabilityai/stable-diffusion-2-1"),
        device=device,
        torch_dtype=dtype,
        num_inference_steps=cfg.get("sampling_steps", 100) if not dry_run else 2,
        default_cfg_scale=cfg.get("default_cfg_scale", 7.5),
        image_height=cfg.get("image_size", 768),
        image_width=cfg.get("image_size", 768),
    )
    logger.info("Using legacy T2IRunner (embedding-in, sd21).")
    return T2IRunner(config=runner_cfg)


def build_scorers(cfg: dict, dry_run: bool = False):
    """
    Build all evaluation scorers.

    In dry-run mode the VQA scorers (BLIP-2, ~15 GB float32 on CPU) and FID
    scorer (Inception-v3) are replaced with stubs that return 0.0 immediately.
    This prevents OOM crashes when testing the pipeline locally on a Mac or
    any machine without enough RAM to load the full scorer stack.
    CLIPScore (~1.5 GB) is still loaded so we get a real signal on prompt–image
    alignment even during a dry run.
    """
    from evaluation.metrics import CLIPScorer, FIDScorer, AttributeBindingScorer, RelationAccuracyScorer
    device = "cpu" if dry_run else ("cuda" if torch.cuda.is_available() else "cpu")
    clip_score_model = cfg.get("clip_score_model", "openai/clip-vit-large-patch14")
    clip_scorer = CLIPScorer(model_name_or_path=clip_score_model, device=device)

    if dry_run:
        logger.info(
            "dry-run: replacing BLIP-2 (VQA) and FID scorers with stubs to avoid OOM. "
            "attr_binding and relation_accuracy will report 0.0."
        )

        class _StubScorer:
            """Returns 0.0 for every call without loading any model."""
            def mean_accuracy(self, images, prompts): return 0.0
            def score(self, image, prompt): return {"accuracy": 0.0, "n_pairs": 0, "n_correct": 0, "details": []}

        class _StubFID:
            def update_real(self, images): pass
            def update_generated(self, images): pass
            def compute(self): return 0.0
            def reset(self): pass

        return clip_scorer, _StubFID(), _StubScorer(), _StubScorer()

    vqa_model = cfg.get("vqa_model", "Salesforce/blip2-flan-t5-xl")
    return (
        clip_scorer,
        FIDScorer(device=device, feature_dims=cfg.get("fid_dims", 2048)),
        AttributeBindingScorer(model_name_or_path=vqa_model, device=device),
        RelationAccuracyScorer(model_name_or_path=vqa_model, device=device),
    )


def load_fid_reference(cfg: dict) -> list | None:
    """
    Load real reference images for true FID from cfg['fid_reference_dir'].

    Returns None if the key is unset or the directory is missing/empty —
    in that case RQ2 falls back to using the first pipeline's generations
    as the reference (distribution-shift FID rather than realism FID).
    """
    from PIL import Image

    ref_dir = cfg.get("fid_reference_dir")
    if not ref_dir:
        logger.warning(
            "fid_reference_dir not set — FID will use the FIRST pipeline's images "
            "as reference (measures distribution shift vs. baseline, NOT realism; "
            "the first pipeline's own FID will be ~0 and should be reported as N/A)."
        )
        return None
    ref_dir = Path(ref_dir)
    if not ref_dir.is_dir():
        logger.warning("fid_reference_dir %s does not exist — falling back to "
                       "first-pipeline reference. Run scripts/prepare_prompts.sh "
                       "to download the COCO reference set.", ref_dir)
        return None

    max_n = int(cfg.get("fid_reference_max_images", 500))
    paths = sorted(
        p for p in ref_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )[:max_n]
    if not paths:
        logger.warning("fid_reference_dir %s is empty — falling back to "
                       "first-pipeline reference.", ref_dir)
        return None

    images = []
    for p in paths:
        try:
            images.append(Image.open(p).convert("RGB"))
        except Exception as exc:
            logger.warning("Skipping unreadable reference image %s (%s)", p, exc)
    logger.info("Loaded %d real reference images for true FID from %s",
                len(images), ref_dir)
    return images or None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run prompt pipeline experiments")
    parser.add_argument("--rq", required=True,
                        choices=["0", "1", "2", "3", "4", "5", "6", "all"],
                        help="Which RQ to run. 0 = warm rewrite cache; "
                             "5 = PoE (language-side product-of-experts); "
                             "6 = tunability sweep")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override seed (default: first seed in config)")
    parser.add_argument("--cfg", type=float, default=None,
                        help="Override CFG scale for RQ2/RQ4")
    parser.add_argument("--dry-run", action="store_true",
                        help="Quick test: small prompt subset, 2 steps, CPU-safe, no LLaDA")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Disable W&B logging")
    parser.add_argument("--pipeline", default=None, metavar="NAME",
                        help="Run only the named pipeline (e.g. ar_clip). Used by SLURM array jobs "
                             "to parallelise across pipeline×encoder combinations.")
    parser.add_argument("--config", nargs="*", metavar="KEY=VALUE",
                        help="Override config fields, e.g. --config default_cfg_scale=5.0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed or cfg["seeds"][0]
    cfg_scale = args.cfg or cfg["default_cfg_scale"]
    wandb_log = not args.no_wandb
    dry_run = args.dry_run
    pipeline_filter = args.pipeline  # e.g. "ar_clip" — None means run all

    from utils.seed import set_seed
    set_seed(seed)

    # W&B init — include pipeline name in run_name so array tasks are distinct
    if wandb_log:
        from utils.logging import init_wandb
        run_suffix = f"_{pipeline_filter}" if pipeline_filter else ""
        init_wandb(
            project=cfg.get("wandb_project", "prompt-pipeline"),
            run_name=f"rq{args.rq}_seed{seed}{run_suffix}{'_dryrun' if dry_run else ''}",
            config={
                **cfg,
                "seed": seed,
                "cfg_scale": cfg_scale,
                "dry_run": dry_run,
                "pipeline_filter": pipeline_filter,
            },
            offline=cfg.get("wandb_offline", False),
        )

    from utils.prompt_io import load_prompts

    # Backbone-scoped output root: outputs/<backbone>/... so SD 2.1 and SDXL
    # runs coexist and can be compared. Backbone comes from the t2i: block
    # (T2IRunnerV2); legacy flat config defaults to 'sd21'.
    backbone = cfg.get("t2i", {}).get("backbone", "sd21")
    output_dir = Path(cfg.get("output_dir", "outputs")) / backbone
    logger.info("Output root (backbone-scoped): %s", output_dir)

    def _filter_pipelines(pipelines: list) -> list:
        """Keep only the requested pipeline when --pipeline is specified."""
        if not pipeline_filter:
            return pipelines
        matched = [p for p in pipelines if p.name == pipeline_filter]
        if not matched:
            available = [p.name for p in pipelines]
            raise ValueError(
                f"--pipeline {pipeline_filter!r} not found. "
                f"Available: {available}"
            )
        logger.info("Pipeline filter active: running only '%s'", pipeline_filter)
        return matched

    # ------------------------------------------------------------------
    # RQ 0 — rewrite cache warm-up (run this before HPC array jobs)
    # Iterates over every prompt used across RQ1-4 and calls each
    # rewriting pipeline's encode_batch() so that all rewrites are saved
    # to disk before any RQ job starts.  Raw pipelines are skipped (no
    # rewriter to cache).  Respects --pipeline to allow parallel warmup
    # (e.g. SLURM array task 0 = ar_clip, task 1 = llada_clip).
    # ------------------------------------------------------------------
    if args.rq == "0":
        from pipeline.raw import RawPipeline

        # Union of every prompt set referenced by any RQ
        all_set_names: set[str] = set()
        for sets in cfg.get("eval_prompt_sets", {}).values():
            all_set_names.update(sets)
        seen: set[str] = set()
        all_prompts: list[str] = []
        for set_name in sorted(all_set_names):
            for p in load_prompts(set_name):
                if p not in seen:
                    seen.add(p)
                    all_prompts.append(p)

        logger.info(
            "Warm-cache mode: %d unique prompts across sets %s",
            len(all_prompts), sorted(all_set_names),
        )

        pipelines = _filter_pipelines(build_pipelines(cfg, dry_run=False))

        timing_summaries = {}
        for pipeline in pipelines:
            if isinstance(pipeline, RawPipeline):
                logger.info("Skipping %s — no rewriter to cache.", pipeline.name)
                continue
            logger.info(
                "Warming rewrite cache for %s (%d prompts)…",
                pipeline.name, len(all_prompts),
            )
            pipeline.encode_batch(all_prompts)
            logger.info("Cache warm for %s.", pipeline.name)

            # Collect language-layer inference timing (AR vs LLaDA wall-clock).
            # The rewriter accumulated per-rewrite seconds during encode_batch;
            # only REAL inference is counted (cache hits excluded). If every
            # prompt was already cached, n=0 and we skip.
            rewriter = getattr(pipeline, "_rewriter", None)
            timing = getattr(rewriter, "timing", None)
            if timing is not None and timing.n > 0:
                summ = timing.summary()
                timing_summaries[pipeline.name] = summ
                logger.info(
                    "[timing] %s: %d rewrites | mean %.3fs | median %.3fs | total %.1fs",
                    pipeline.name, summ["n"], summ["mean_seconds"],
                    summ["median_seconds"], summ["total_seconds"],
                )

        # Persist timing so it survives the warmup job and can be plotted /
        # compared across mechanisms. Merges with any existing file so AR and
        # LLaDA warmups (separate SLURM jobs) both land in one place.
        if timing_summaries:
            import json
            timing_path = output_dir / "rewrite_timing.json"
            timing_path.parent.mkdir(parents=True, exist_ok=True)
            existing = {}
            if timing_path.exists():
                try:
                    with open(timing_path, encoding="utf-8") as f:
                        existing = json.load(f)
                except (json.JSONDecodeError, OSError):
                    pass
            existing.update(timing_summaries)
            with open(timing_path, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2)
            logger.info("Rewrite timing written to %s", timing_path)

        logger.info("Rewrite cache complete. Exiting.")
        if wandb_log:
            from utils.logging import finish
            finish()
        return

    # ------------------------------------------------------------------

    rqs_to_run = ["1", "2", "3", "4", "5", "6"] if args.rq == "all" else [args.rq]

    for rq in rqs_to_run:
        logger.info("=" * 60)
        logger.info("Running RQ%s%s", rq, f" [{pipeline_filter}]" if pipeline_filter else "")
        logger.info("=" * 60)

        if rq == "1":
            from experiments.rq1_conditioning import run_rq1
            pipelines = _filter_pipelines(build_pipelines(cfg, dry_run))
            prompt_sets = cfg["eval_prompt_sets"]["rq1"]
            prompts = []
            for s in prompt_sets:
                prompts.extend(load_prompts(s))
            if dry_run:
                prompts = prompts[:3]
            run_rq1(pipelines, prompts, output_dir=output_dir / "rq1", wandb_log=wandb_log)

        elif rq == "2":
            from experiments.rq2_compositional import run_rq2
            pipelines = _filter_pipelines(build_pipelines(cfg, dry_run))
            runner = build_runner(cfg, dry_run)
            clip_scorer, fid_scorer, attr_scorer, rel_scorer = build_scorers(cfg, dry_run)
            prompt_sets = {
                s: (load_prompts(s)[:3] if dry_run else load_prompts(s))
                for s in cfg["eval_prompt_sets"]["rq2"]
            }

            print("prompt set", prompt_sets)
            print("pipeline", pipelines)
            fid_reference = None if dry_run else load_fid_reference(cfg)
            run_rq2(
                pipelines=pipelines, runner=runner,
                prompt_sets=prompt_sets,
                clip_scorer=clip_scorer, attr_scorer=attr_scorer, rel_scorer=rel_scorer,
                fid_scorer=fid_scorer,
                seed=seed, cfg_scale=cfg_scale,
                output_dir=output_dir / "rq2", wandb_log=wandb_log,
                reference_images=fid_reference,
            )

        elif rq == "3":
            from experiments.rq3_cfg_sensitivity import run_rq3
            pipelines = _filter_pipelines(build_pipelines(cfg, dry_run))
            runner = build_runner(cfg, dry_run)
            clip_scorer, _, attr_scorer, rel_scorer = build_scorers(cfg, dry_run)
            prompts = load_prompts("rq3_sweep")
            if dry_run:
                prompts = prompts[:3]
            cfg_scales = [1.0, 3.0] if dry_run else cfg["cfg_scales"]
            run_rq3(
                pipelines=pipelines, runner=runner, prompts=prompts,
                cfg_scales=cfg_scales,
                clip_scorer=clip_scorer, attr_scorer=attr_scorer, rel_scorer=rel_scorer,
                seed=seed, output_dir=output_dir / "rq3", wandb_log=wandb_log,
            )

        elif rq == "4":
            from experiments.rq4_mechanism import run_rq4
            all_pipelines = _filter_pipelines(build_pipelines(cfg, dry_run))
            runner = build_runner(cfg, dry_run)
            clip_scorer, _, attr_scorer, rel_scorer = build_scorers(cfg, dry_run)

            ar_pipelines = [p for p in all_pipelines if p.name.startswith("ar_")]
            llada_pipelines = [p for p in all_pipelines if p.name.startswith("llada_")]

            prompt_sets = {
                s: (load_prompts(s)[:3] if dry_run else load_prompts(s))
                for s in cfg["eval_prompt_sets"]["rq4"]
            }
            run_rq4(
                ar_pipelines=ar_pipelines, llada_pipelines=llada_pipelines,
                runner=runner, prompt_sets=prompt_sets,
                clip_scorer=clip_scorer, attr_scorer=attr_scorer, rel_scorer=rel_scorer,
                seed=seed, cfg_scale=cfg_scale,
                output_dir=output_dir / "rq4", wandb_log=wandb_log,
            )

        elif rq == "5":
            # RQ5: language-side PoE capstone. Needs the AR + LLaDA rewriters,
            # the scene-graph extractor (for constraint decomposition), and the
            # text-in runner. Small compositional subset.
            from experiments.rq5_poe import run_rq5
            from rewriters.ollama_rewriter import OllamaRewriter, OllamaRewriterConfig
            from rewriters.llada_rewriter import LLaDARewriter, LLaDARewriterConfig
            from evaluation.embedding_analysis import SemanticExtractor

            runner = build_runner(cfg, dry_run)
            clip_scorer, _, attr_scorer, rel_scorer = build_scorers(cfg, dry_run)

            cache_dir = cfg.get("rewrite_cache_dir")
            ar_cache = str(Path(cache_dir) / f"ar_{cfg.get('ollama_model', 'llama3.1')}.json") if cache_dir else None
            ar_rw = OllamaRewriter(OllamaRewriterConfig(
                model=cfg.get("ollama_model", "llama3.1"),
                base_url=cfg.get("ollama_base_url", "http://localhost:11434"),
                timeout=cfg.get("ollama_timeout", 600), cache_path=ar_cache,
            ))
            llada_raw = cfg.get("llada", {})
            llada_rw = LLaDARewriter(LLaDARewriterConfig(
                model_id=cfg.get("llada_model", "GSAI-ML/LLaDA-8B-Instruct"),
                device="cuda" if torch.cuda.is_available() else "cpu",
                gen_length=llada_raw.get("gen_length", 128),
                steps=llada_raw.get("steps", 128),
                block_length=llada_raw.get("block_length", 32),
                cache_path=str(Path(cache_dir) / "llada.json") if cache_dir else None,
            ))
            extractor = SemanticExtractor(
                use_llm=True,
                model=cfg.get("ollama_model", "llama3.1"),
                base_url=cfg.get("ollama_base_url", "http://localhost:11434"),
            )
            # Small compositional subset for the proof of concept.
            poe_set = cfg.get("eval_prompt_sets", {}).get("rq5", ["rq5_compositional"])
            prompts = []
            for s in poe_set:
                prompts.extend(load_prompts(s))
            if dry_run:
                prompts = prompts[:3]
            run_rq5(
                prompts=prompts, ar_rewriter=ar_rw, llada_rewriter=llada_rw,
                extractor=extractor, runner=runner,
                clip_scorer=clip_scorer, attr_scorer=attr_scorer, rel_scorer=rel_scorer,
                seed=seed, cfg_scale=cfg_scale,
                output_dir=output_dir / "rq5", wandb_log=wandb_log,
            )

        elif rq == "6":
            # RQ6: tunability sweep (256-cell grid). Needs LLaDA rewriter and
            # the text-in runner; CLIPScore only (256 cells x subset).
            from experiments.tunability import run_tunability
            from rewriters.llada_rewriter import LLaDARewriter, LLaDARewriterConfig

            runner = build_runner(cfg, dry_run)
            clip_scorer, _, _, _ = build_scorers(cfg, dry_run)
            cache_dir = cfg.get("rewrite_cache_dir")
            llada_raw = cfg.get("llada", {})
            llada_rw = LLaDARewriter(LLaDARewriterConfig(
                model_id=cfg.get("llada_model", "GSAI-ML/LLaDA-8B-Instruct"),
                device="cuda" if torch.cuda.is_available() else "cpu",
                block_length=llada_raw.get("block_length", 32),
                cache_path=None,  # RQ6 sweeps configs; disk cache would collide
            ))
            sweep_set = cfg.get("eval_prompt_sets", {}).get("rq6", ["rq6_tunability"])
            prompts = []
            for s in sweep_set:
                prompts.extend(load_prompts(s))
            prompts = prompts[:3] if dry_run else prompts[:15]
            run_tunability(
                prompts=prompts, llada_rewriter=llada_rw, runner=runner,
                clip_scorer=clip_scorer, seed=seed,
                output_dir=output_dir / "rq6", wandb_log=wandb_log,
                n_axis=2 if dry_run else 16,
            )

    if wandb_log:
        from utils.logging import finish
        finish()

    logger.info("Done.")


if __name__ == "__main__":
    main()
