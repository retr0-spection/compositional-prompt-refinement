"""
utils/fp_data.py

Data layer for the four-pipeline rerun: the prompt manifest, the per-prompt
conditioning-text table, and the on-disk layout every fp_* script shares.

Layout (all under ``outputs/<backbone>/fp/`` by default):

    prompts.jsonl            one row per prompt (built by fp_build_prompts.py)
    texts.jsonl              one row per prompt: the conditioning text for each
                             of the four pipelines + the constraint decomposition
    text_metrics.jsonl       one row per (prompt, pipeline): text-side metrics
    images/<pipeline>/cfg<c>_steps<s>/prompt_<idx>_cfg<c>_seed<seed>.png
    scores/<metric>.jsonl    one row per (prompt, pipeline, cfg, steps, seed)
    stats/, plots/, figures/

Rows are keyed by the prompt's stable ``pid`` (e.g. ``comp_007``, ``coco_000123``),
not by list position, so subsets and shards can never misalign.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterable, Iterator, Optional

from utils.pipelines import PIPELINES

logger = logging.getLogger(__name__)

DEFAULT_ROOT = Path("outputs/sdxl/fp")


# ---------------------------------------------------------------------------
# JSONL helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file, skipping blank or corrupt lines (e.g. a line cut by
    a wall-clock timeout)."""
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping unreadable line %d in %s", n, path)
    return rows


def append_jsonl(path: str | Path, row: dict) -> None:
    """Append one row and flush, so a timeout keeps every finished row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    """Atomically replace a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Prompt manifest
# ---------------------------------------------------------------------------

def load_manifest(root: str | Path = DEFAULT_ROOT, subset: Optional[str] = None) -> list[dict]:
    """Load the prompt manifest, optionally filtered to a named subset.

    Each row: {pid, prompt, source, subsets: [...], coco_image_id?, references?}.
    ``subset`` matches an entry in a row's ``subsets`` list
    (``all``, ``compositional``, ``coco``, ``sweep``).
    """
    rows = read_jsonl(Path(root) / "prompts.jsonl")
    if not rows:
        raise FileNotFoundError(
            f"No prompt manifest at {Path(root) / 'prompts.jsonl'}. "
            "Build it first: python -m experiments.fp_build_prompts --help"
        )
    if subset in (None, "all"):
        return rows
    out = [r for r in rows if subset in r.get("subsets", [])]
    if not out:
        raise ValueError(f"Subset {subset!r} is empty in the manifest.")
    return out


# ---------------------------------------------------------------------------
# Conditioning texts
# ---------------------------------------------------------------------------

def load_texts(root: str | Path = DEFAULT_ROOT, name: str = "texts.jsonl",
               require_complete: bool = True) -> dict[str, dict]:
    """Load the conditioning-text table keyed by pid.

    With ``require_complete`` every row must carry a non-empty text for all four
    pipelines; this is the guard that stops image generation starting on a
    half-finished text stage.
    """
    rows = read_jsonl(Path(root) / name)
    table = {r["pid"]: r for r in rows}
    if require_complete:
        incomplete = [pid for pid, r in table.items()
                      if any(not (r.get("texts") or {}).get(p) for p in PIPELINES)]
        if incomplete:
            raise ValueError(
                f"{len(incomplete)} prompts in {name} lack a text for some pipeline "
                f"(first: {incomplete[:5]}). Finish the text stage first."
            )
    return table


# ---------------------------------------------------------------------------
# Image paths
# ---------------------------------------------------------------------------

def img_dir(root: str | Path, pipeline: str, cfg: float, steps: int) -> Path:
    return Path(root) / "images" / pipeline / f"cfg{cfg:g}_steps{steps}"


def img_path(root: str | Path, pipeline: str, pid: str, cfg: float, steps: int, seed: int) -> Path:
    return img_dir(root, pipeline, cfg, steps) / f"{pid}_cfg{cfg:g}_seed{seed}.png"


# ---------------------------------------------------------------------------
# Sharding
# ---------------------------------------------------------------------------

def rank_world() -> tuple[int, int]:
    """This process's (rank, world) for sharding.

    srun with several tasks -> SLURM_PROCID / SLURM_NTASKS.
    A job array (one task per array element) -> array index / array size.
    Note SLURM sets SLURM_PROCID=0 inside every array element's batch step,
    so the array variables must win whenever there is only one task.
    """
    ntasks = int(os.environ.get("SLURM_NTASKS", "1"))
    if ntasks > 1:
        return int(os.environ.get("SLURM_PROCID", "0")), ntasks
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        tid = int(os.environ["SLURM_ARRAY_TASK_ID"])
        lo = int(os.environ.get("SLURM_ARRAY_TASK_MIN", "0"))
        count = os.environ.get("SLURM_ARRAY_TASK_COUNT")
        if count is None:
            count = int(os.environ.get("SLURM_ARRAY_TASK_MAX", str(tid))) - lo + 1
        return tid - lo, int(count)
    return 0, 1


def shard(items: list, rank: Optional[int] = None, world: Optional[int] = None) -> list:
    """Deterministic round-robin shard; defaults to ``rank_world()``."""
    if rank is None or world is None:
        r, w = rank_world()
        rank = r if rank is None else rank
        world = w if world is None else world
    if world < 1 or not (0 <= rank < world):
        raise ValueError(f"Bad shard rank/world: {rank}/{world}")
    return [x for k, x in enumerate(items) if k % world == rank]


def metric_path(root: str | Path, stem: str) -> Path:
    """Where this process appends rows for ``stem``: a per-shard file when the
    job is sharded, so parallel writers never share a file on the shared FS."""
    rank, world = rank_world()
    name = f"{stem}.jsonl" if world == 1 else f"{stem}.shard{rank}.jsonl"
    return Path(root) / "scores" / name


def read_metric(root: str | Path, stem: str) -> list[dict]:
    """All rows for ``stem``: the main file plus every shard file."""
    d = Path(root) / "scores"
    rows = read_jsonl(d / f"{stem}.jsonl")
    for f in sorted(d.glob(f"{stem}.shard*.jsonl")):
        rows.extend(read_jsonl(f))
    return rows


def iter_units(pids: list[str], pipelines: Iterable[str], cfgs: Iterable[float],
               steps: Iterable[int], seeds: Iterable[int]) -> Iterator[tuple]:
    """Flat, deterministic work list of (pid, pipeline, cfg, steps, seed)."""
    for c in cfgs:
        for s in steps:
            for seed in seeds:
                for p in pipelines:
                    for pid in pids:
                        yield (pid, p, float(c), int(s), int(seed))
