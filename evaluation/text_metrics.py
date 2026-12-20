"""
evaluation/text_metrics.py

Text-side metrics for the four-pipeline rerun. Every metric scores a pipeline's
conditioning text r against the ORIGINAL prompt P (user intent), the same rule
as the image metrics. For raw, r == P.

Overlap with the prompt
    bleu_prompt        sentence BLEU-4 (sacreBLEU, exp smoothing), r vs [P]
    bleu_refs          sentence BLEU-4, r vs the other COCO human captions
                       (COCO prompts only; an independent reference set)
    bertscore_r/p/f1   BERTScore recall/precision/F1 vs P (roberta-large, no
                       baseline rescaling). Recall is the intent-keeping measure:
                       added detail does not lower it.
    jaccard_div        1 - |T(r) & T(P)| / |T(r) | T(P)| over word tokens
Fluency / degeneracy
    perplexity         exp(mean token NLL) under Qwen3-8B-Base, an LM none of the
                       pipelines use (Llama would favour its own rewrites; LLaDA
                       has no left-to-right likelihood)
    token_entropy      mean next-token entropy under the same LM; read with
                       perplexity, since repetitive text can score low on both
    ppl_tokens         scored token count; length shifts perplexity, so it is
                       reported beside it and used as a covariate in fp_stats
    rep3               share of word 3-grams that repeat an earlier 3-gram
    distinct2          distinct word bigrams / total bigrams
Encoder fit (SDXL reads 77 CLIP tokens)
    clip_tokens        CLIP BPE token count, specials included
    truncated          clip_tokens > 77
    constraint_kept77  share of constraint words whose first occurrence falls
                       inside the first 77 tokens
Constraint coverage (needs typed constraints; see fp_text_metrics --coverage)
    literal_cov_*      surface check, as in rq5_text_compare
    graph_cov_*        scene-graph check (lenient upper bound), needs Ollama

Reading notes, so the numbers are not over-read:
  * BLEU and BERTScore against P are 1.0 for raw by construction. Raw is the
    ceiling there, not a competitor. BLEU against P also falls as a rewrite
    adds detail, so it measures how much of P's wording survives, not quality.
  * Perplexity of raw is over a fragment, not a sentence; compare the three
    rewriters with each other, and use it as a fluency/degeneracy check, not as
    evidence of correctness (a confident LM can give low perplexity to wrong
    text; Velickovic et al., 2026).
"""

from __future__ import annotations

import logging
import math
import re
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

CLIP_CONTEXT = 77
_WORD = re.compile(r"[A-Za-z0-9']+")


# ---------------------------------------------------------------------------
# Cheap lexical measures (no models)
# ---------------------------------------------------------------------------

def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def jaccard_divergence(text: str, prompt: str) -> float:
    a, b = set(words(text)), set(words(prompt))
    if not (a | b):
        return 0.0
    return 1.0 - len(a & b) / len(a | b)


def repetition_rate(text: str, n: int = 3) -> float:
    """Share of word n-grams that repeat an earlier n-gram (0 = no repeats)."""
    w = words(text)
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    if not grams:
        return 0.0
    seen: set = set()
    rep = 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / len(grams)


def distinct_n(text: str, n: int = 2) -> float:
    w = words(text)
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return len(set(grams)) / len(grams) if grams else float("nan")


# ---------------------------------------------------------------------------
# BLEU (sacreBLEU, so the signature is reproducible and citable)
# ---------------------------------------------------------------------------

def sentence_bleu(hyp: str, refs: Sequence[str]) -> float:
    """Sentence BLEU-4 in [0, 100] with sacreBLEU's default exp smoothing.

    Short single references make higher-order n-gram counts sparse; smoothing
    keeps the score defined. Report the corpus BLEU (``corpus_bleu``) as the
    headline and use sentence BLEU only for paired tests.
    """
    import sacrebleu
    if not refs:
        return float("nan")
    return float(sacrebleu.sentence_bleu(hyp, list(refs)).score)


def corpus_bleu(hyps: Sequence[str], refs: Sequence[Sequence[str]]) -> tuple[float, str]:
    """Corpus BLEU-4 and sacreBLEU signature. ``refs[i]`` is the reference list
    for ``hyps[i]``; lists may differ in length (padded as sacreBLEU expects)."""
    import sacrebleu
    k = max(len(r) for r in refs)
    streams = [[r[j] if j < len(r) else None for r in refs] for j in range(k)]
    # sacreBLEU accepts None for a missing reference in a stream.
    bleu = sacrebleu.metrics.BLEU()
    res = bleu.corpus_score(list(hyps), streams)
    return float(res.score), str(bleu.get_signature())


# ---------------------------------------------------------------------------
# BERTScore
# ---------------------------------------------------------------------------

def bertscore(cands: Sequence[str], refs: Sequence[str], model_type: str = "roberta-large",
              batch_size: int = 32, device: Optional[str] = None) -> list[tuple[float, float, float]]:
    """(precision, recall, F1) per pair, no baseline rescaling."""
    from bert_score import score
    P, R, F = score(list(cands), list(refs), model_type=model_type, lang="en",
                    batch_size=batch_size, device=device, rescale_with_baseline=False,
                    verbose=False)
    return [(float(p), float(r), float(f)) for p, r, f in zip(P, R, F)]


# ---------------------------------------------------------------------------
# Perplexity under a fixed external causal LM
# ---------------------------------------------------------------------------

class PerplexityScorer:
    """Perplexity, mean token entropy and scored-token count of each text
    under a fixed causal LM (default Qwen3-8B-Base, bf16, ~16 GB of GPU memory).

    perplexity     exp(mean token negative log-likelihood)
    token_entropy  mean Shannon entropy (nats) of the LM's next-token
                   distribution over the scored positions. Low perplexity with
                   low entropy can mean repetitive, degenerate text, so the two
                   are read together.
    ppl_tokens     number of scored tokens. Rewrites are far longer than raw
                   prompts and length shifts perplexity (Cheng et al., 2026), so
                   comparisons should report or control for it.

    The first token has no context, so it is excluded; a BOS (or EOS, for
    tokenizers without one) is prepended so a one-word text still gets one
    scored token. The scoring LM must be one no pipeline uses: Llama 3.1 would
    favour its own rewrites, and LLaDA has no left-to-right likelihood.
    """

    def __init__(self, model_id: str = "Qwen/Qwen3-8B-Base", device: Optional[str] = None,
                 dtype: str = "bfloat16") -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self._model = None
        self._tok = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = getattr(torch, self.dtype) if self.device != "cpu" else torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=dtype).to(self.device).eval()
        logger.info("Perplexity LM %s loaded on %s (%s)", self.model_id, self.device, dtype)

    def score(self, text: str) -> dict:
        import torch
        self._load()
        bos = self._tok.bos_token or self._tok.eos_token or ""
        ids = self._tok(bos + text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        cfg = self._model.config
        max_len = getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", 1024)
        ids = ids[:, :max_len]
        n = ids.shape[1] - 1
        if n < 1:
            return {"perplexity": float("nan"), "token_entropy": float("nan"), "ppl_tokens": 0}
        with torch.no_grad():
            logits = self._model(ids).logits[0, :-1].float()
        logp = torch.log_softmax(logits, dim=-1)
        nll = -logp.gather(1, ids[0, 1:, None]).squeeze(1)
        entropy = -(logp.exp() * logp).sum(dim=-1)
        return {"perplexity": float(torch.exp(nll.mean())),
                "token_entropy": float(entropy.mean()), "ppl_tokens": int(n)}

    def unload(self) -> None:
        self._model = None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# CLIP token length / truncation
# ---------------------------------------------------------------------------

class ClipTokenCounter:
    """Token counts under SDXL's CLIP tokenizer (CLIP-L and bigG share the BPE)."""

    def __init__(self, tokenizer_id: str = "openai/clip-vit-large-patch14") -> None:
        self.tokenizer_id = tokenizer_id
        self._tok = None

    def _load(self):
        if self._tok is None:
            from transformers import CLIPTokenizer
            self._tok = CLIPTokenizer.from_pretrained(self.tokenizer_id)
        return self._tok

    def count(self, text: str) -> int:
        return len(self._load()(text, add_special_tokens=True, truncation=False).input_ids)

    def kept_fraction(self, text: str, constraint_words: Sequence[str]) -> float:
        """Share of constraint words whose first occurrence lies inside the
        first 77 tokens (start/end specials included in the budget)."""
        cws = [w.lower() for w in constraint_words if w]
        if not cws:
            return float("nan")
        tok = self._load()
        kept_ids = tok(text, add_special_tokens=True, truncation=True,
                       max_length=CLIP_CONTEXT).input_ids
        kept_text = tok.decode(kept_ids, skip_special_tokens=True).lower()
        kept = set(words(kept_text))
        return sum(1 for w in cws if w in kept) / len(cws)


def constraint_words(typed: Sequence[dict], constraints: Sequence[str]) -> list[str]:
    """Content words of the constraint set: objects, attributes, relation heads.
    Falls back to the constraint strings' words when typed dicts are missing."""
    out: list[str] = []
    if typed:
        for c in typed:
            rel_head = words(str(c.get("rel", "")))[:1]   # "left of" -> ["left"]
            for part in (c.get("obj"), c.get("attr"), c.get("o1")):
                if part:
                    out.extend(words(str(part)))
            out.extend(rel_head)
            if c.get("o2"):
                out.extend(words(str(c["o2"])))
    else:
        stop = {"a", "an", "the", "of", "to", "is", "on", "in"}
        for s in constraints:
            out.extend(w for w in words(s) if w not in stop)
    seen: set = set()
    return [w for w in out if w and not (w in seen or seen.add(w))]
