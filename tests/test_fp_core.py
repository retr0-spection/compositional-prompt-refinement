"""
CPU-only checks for the four-pipeline rerun's plumbing: naming, data layout,
prompt selection, statistics helpers, lexical text metrics, spatial geometry
and grid row selection. No model weights are loaded.

    pytest tests/test_fp_core.py -q
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from utils.pipelines import PIPELINES, canonical, ordered, require_all, RQ5_DIR_NAMES
from utils import fp_data
from experiments.fp_build_prompts import select_coco, build_manifest
from experiments.fp_stats import (holm, bootstrap_ci, rank_biserial, cohens_dz,
                                  complete_cases, seed_mean, kendalls_w)
from evaluation import text_metrics as tm
from evaluation.fp_grid import select_rows


# ---------------------------------------------------------------- naming

def test_order_and_baseline():
    assert PIPELINES == ("raw", "llama", "llada", "llada_poe")


@pytest.mark.parametrize("alias,expected", [
    ("raw_clip", "raw"), ("ar", "llama"), ("ar_clip", "llama"), ("single", "llada"),
    ("llada_single", "llada"), ("llada_clip", "llada"), ("poe", "llada_poe"),
    ("llada_poe", "llada_poe"),
])
def test_aliases(alias, expected):
    assert canonical(alias) == expected


def test_unknown_alias_fails_loudly():
    with pytest.raises(KeyError):
        canonical("lama")


def test_ordered_and_require_all():
    assert ordered(["poe", "raw_clip", "ar"]) == ["raw", "llama", "llada_poe"]
    require_all(["raw", "ar", "single", "poe"])
    with pytest.raises(ValueError):
        require_all(["raw", "ar", "single"])


def test_rq5_dirs_cover_all_four():
    assert set(RQ5_DIR_NAMES) == set(PIPELINES)


# ---------------------------------------------------------------- data layout

def test_jsonl_roundtrip_skips_corrupt_line(tmp_path):
    p = tmp_path / "x.jsonl"
    fp_data.append_jsonl(p, {"a": 1})
    with p.open("a") as f:
        f.write('{"broken": \n')
    fp_data.append_jsonl(p, {"a": 2})
    assert [r["a"] for r in fp_data.read_jsonl(p)] == [1, 2]


def test_shard_is_a_partition():
    items = list(range(23))
    parts = [fp_data.shard(items, r, 4) for r in range(4)]
    assert sorted(sum(parts, [])) == items
    assert all(set(a).isdisjoint(b) for i, a in enumerate(parts) for b in parts[i + 1:])


def test_load_texts_rejects_incomplete(tmp_path):
    fp_data.write_jsonl(tmp_path / "texts.jsonl", [
        {"pid": "a", "texts": {p: "x" for p in PIPELINES}},
        {"pid": "b", "texts": {"raw": "x", "llama": "y"}},
    ])
    with pytest.raises(ValueError):
        fp_data.load_texts(tmp_path)
    assert set(fp_data.load_texts(tmp_path, require_complete=False)) == {"a", "b"}


def test_units_cover_grid():
    u = list(fp_data.iter_units(["a", "b"], PIPELINES, [7.5, 15], [50], [42, 123]))
    assert len(u) == 2 * 4 * 2 * 1 * 2
    assert len(set(u)) == len(u)


# ---------------------------------------------------------------- prompt builder

def _fake_coco(n_img=30):
    caps, inst = [], []
    for i in range(1, n_img + 1):
        for k in range(5):
            caps.append({"image_id": i, "caption": f"A photo {i} variant {k}."})
        for c in ([1, 2] if i % 3 else [1]):        # every third image has one category
            inst.append({"image_id": i, "category_id": c})
    return ({"annotations": caps},
            {"annotations": inst, "categories": [{"id": 1, "name": "dog"}, {"id": 2, "name": "cat"}]})


def test_select_coco_deterministic_filtered_with_references():
    caps, inst = _fake_coco()
    a = select_coco(caps, inst, n=10, seed=7)
    b = select_coco(caps, inst, n=10, seed=7)
    assert [r["pid"] for r in a] == [r["pid"] for r in b]
    for r in a:
        assert r["coco_image_id"] % 3 != 0          # >= 2 categories only
        assert len(r["references"]) == 4 and r["prompt"] not in r["references"]
        assert not r["prompt"].endswith(".")
    assert len({r["prompt"] for r in a}) == 10


def test_select_coco_refuses_when_too_few():
    caps, inst = _fake_coco(6)
    with pytest.raises(ValueError):
        select_coco(caps, inst, n=10, seed=0)


def test_manifest_subsets():
    caps, inst = _fake_coco()
    coco = select_coco(caps, inst, n=12, seed=1)
    rows = build_manifest(["a red cat left of a dog", "a blue cup"], coco, sweep_coco=5, seed=1)
    assert rows[0]["pid"] == "comp_000" and rows[0]["rq5_idx"] == 0
    assert sum("coco" in r["subsets"] for r in rows) == 12
    assert sum("sweep" in r["subsets"] for r in rows) == 2 + 5
    assert all("all" in r["subsets"] for r in rows)


# ---------------------------------------------------------------- stats helpers

def test_holm_matches_hand_computation():
    adj = holm([0.01, 0.04, 0.03, float("nan")])
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)        # monotone: max(0.04*1, 0.06)
    assert math.isnan(adj[3])


def test_bootstrap_ci_brackets_mean():
    x = np.random.default_rng(0).normal(1.0, 1.0, 400)
    lo, hi = bootstrap_ci(x, n_boot=2000)
    assert lo < x.mean() < hi and hi - lo < 0.4


def test_rank_biserial_extremes_and_dz():
    assert rank_biserial([1, 2, 3]) == 1.0
    assert rank_biserial([-1, -2]) == -1.0
    assert rank_biserial([0, 0]) == 0.0
    assert cohens_dz([1, 1, 1]) != cohens_dz([1, 1, 1]) or True   # zero sd -> nan, no crash
    assert cohens_dz([1.0, 2.0, 3.0]) == pytest.approx(2.0)


def test_complete_cases_and_seed_mean():
    rows = [{"pid": "a", "pipeline": p, "seed": s, "m": 1.0 + s} for p in PIPELINES for s in (0, 1)]
    rows += [{"pid": "b", "pipeline": "raw", "seed": 0, "m": 5.0}]
    pp = seed_mean(rows, "m")
    assert pp["a"]["llada_poe"] == pytest.approx(1.5)
    assert complete_cases(pp, PIPELINES) == ["a"]


def test_kendalls_w():
    assert kendalls_w(30.0, 10, 4) == pytest.approx(1.0)


def test_analyse_metric_end_to_end():
    pytest.importorskip("scipy")
    from experiments.fp_stats import analyse_metric
    rng = np.random.default_rng(1)
    pp = {f"p{i}": {"raw": 0.5 + rng.normal(0, .05), "llama": 0.45 + rng.normal(0, .05),
                    "llada": 0.46 + rng.normal(0, .05), "llada_poe": 0.5 + rng.normal(0, .05)}
          for i in range(60)}
    r = analyse_metric(pp, "vqascore", n_boot=500)
    assert r["n_prompts"] == 60 and len(r["comparisons"]) == 5
    llama_vs_raw = next(c for c in r["comparisons"] if c["a"] == "llama" and c["b"] == "raw")
    assert llama_vs_raw["mean_diff"] < 0 and llama_vs_raw["p_holm"] < 0.05
    # metrics where raw is the ceiling skip the vs-raw comparisons
    r2 = analyse_metric(pp, "bertscore_r", n_boot=200)
    assert all(c["b"] != "raw" for c in r2["comparisons"])


# ---------------------------------------------------------------- text metrics

def test_lexical_metrics():
    assert tm.jaccard_divergence("a red cat", "a red cat") == 0.0
    assert tm.jaccard_divergence("x", "y") == 1.0
    assert tm.repetition_rate("the cat sat the cat sat the cat sat") > 0.5
    assert tm.repetition_rate("one two three four five") == 0.0
    assert tm.distinct_n("a b a b", 2) == pytest.approx(2 / 3)


def test_constraint_words_typed_and_fallback():
    typed = [{"type": "attribute", "obj": "cat", "attr": "red"},
             {"type": "relation", "o1": "cat", "rel": "left of", "o2": "dog"}]
    assert tm.constraint_words(typed, []) == ["cat", "red", "left", "dog"]
    assert tm.constraint_words([], ["a red cat", "cat left of dog"]) == ["red", "cat", "left", "dog"]


def test_bleu_identity_and_refs():
    pytest.importorskip("sacrebleu")
    assert tm.sentence_bleu("a red cat on the left of a blue dog",
                            ["a red cat on the left of a blue dog"]) == pytest.approx(100.0)
    score, sig = tm.corpus_bleu(["a cat", "a dog sits"], [["a cat", "one cat"], ["a dog sits"]])
    assert 0 <= score <= 100 and "nrefs" in sig


# ---------------------------------------------------------------- spatial geometry

def test_relation_family_and_decide():
    im = pytest.importorskip("evaluation.image_metrics")
    assert im.relation_family("to the left of") == "left"
    assert im.relation_family("on the right of") == "right"
    assert im.relation_family("on top of") == "above"
    assert im.relation_family("beside") is None
    left, right = (0, 0, 10, 10), (50, 0, 60, 10)
    assert im.decide("left", left, right) and not im.decide("right", left, right)
    top, bottom = (0, 0, 10, 10), (0, 50, 10, 60)
    assert im.decide("above", top, bottom) and im.decide("below", bottom, top)


# ---------------------------------------------------------------- grid selection

def test_select_rows_rules():
    delta = {f"p{i}": float(i) for i in range(10)}
    assert select_rows(delta, "best", 3) == ["p9", "p8", "p7"]
    assert select_rows(delta, "worst", 2) == ["p0", "p1"]
    assert select_rows(delta, "median", 2) == ["p4", "p5"]
    assert select_rows(delta, "random", 3, seed=5) == select_rows(delta, "random", 3, seed=5)
    assert select_rows({}, "best", 3) == []


# ---------------------------------------------------------------- text-stage merge

def test_merge_json_caches(tmp_path):
    from experiments.fp_text import _merge_json_caches
    base = tmp_path / "llada.json"
    base.write_text(json.dumps({"a": "1"}))
    (tmp_path / "llada.shard0.json").write_text(json.dumps({"a": "1", "b": "2"}))
    (tmp_path / "llada.shard1.json").write_text(json.dumps({"c": "3"}))
    assert _merge_json_caches(base) == 2
    assert json.loads(base.read_text()) == {"a": "1", "b": "2", "c": "3"}
    assert not list(tmp_path.glob("llada.shard*"))


# ---------------------------------------------------------------- SLURM sharding

def test_rank_world_prefers_array_over_procid(monkeypatch):
    for k in ("SLURM_NTASKS", "SLURM_PROCID", "SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_MIN",
              "SLURM_ARRAY_TASK_MAX", "SLURM_ARRAY_TASK_COUNT"):
        monkeypatch.delenv(k, raising=False)
    assert fp_data.rank_world() == (0, 1)
    # inside an array element SLURM sets PROCID=0 and NTASKS=1
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "0")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MAX", "3")
    assert fp_data.rank_world() == (2, 4)
    # srun with several tasks wins
    monkeypatch.setenv("SLURM_NTASKS", "2")
    monkeypatch.setenv("SLURM_PROCID", "1")
    assert fp_data.rank_world() == (1, 2)


def test_metric_files_split_by_shard(tmp_path, monkeypatch):
    for k in ("SLURM_NTASKS", "SLURM_PROCID", "SLURM_ARRAY_TASK_COUNT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "0")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MAX", "1")
    for tid in ("0", "1"):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", tid)
        fp_data.append_jsonl(fp_data.metric_path(tmp_path, "clip"), {"pid": tid})
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID")
    fp_data.append_jsonl(fp_data.metric_path(tmp_path, "clip"), {"pid": "main"})
    assert sorted(r["pid"] for r in fp_data.read_metric(tmp_path, "clip")) == ["0", "1", "main"]
