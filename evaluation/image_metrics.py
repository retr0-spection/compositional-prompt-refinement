"""
evaluation/image_metrics.py

Image-side metrics added for the four-pipeline rerun. Every image is scored
against the ORIGINAL prompt P, never against the pipeline's own rewrite.

VQAScorer            P("yes" | image, 'Does this figure show "{P}"?')  (Lin et al., 2024)
                     backend "t2v": the authors' CLIP-FlanT5-XXL via t2v_metrics
                     backend "blip2": the same question to the BLIP-2 already used
                     for binding (no new model; weaker, but always available)
ObjectGatedBinding   ask whether each object is present first; ask its attribute
                     only when it is (Davidsonian Scene Graph dependency idea,
                     Cho et al., 2024). Reports presence, gated and strict binding.
DetectorSpatial      OWLv2 boxes for the two objects of each relation triple,
                     left/right/above/below decided from box centres (GenEval-style
                     geometric check, Ghosh et al., 2023). Reports how many triples
                     it could decide.
PerceptualEmbedder   DINOv2 CLS embeddings + LPIPS, for the measures the eye
                     misses: how far each rewrite moves the image away from the raw
                     image at the same seed, and how varied a pipeline is across seeds.

Models load lazily and expose unload(), so fp_score runs one model at a time.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from PIL import Image

logger = logging.getLogger(__name__)


def _device(device: Optional[str]) -> str:
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _free() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# VQAScore
# ---------------------------------------------------------------------------

VQA_QUESTION = 'Does this figure show "{prompt}"? Please answer yes or no.'


class VQAScorer:
    def __init__(self, backend: str = "t2v", model: Optional[str] = None,
                 device: Optional[str] = None) -> None:
        if backend not in ("t2v", "blip2"):
            raise ValueError("backend must be 't2v' or 'blip2'")
        self.backend = backend
        self.model_name = model or ("clip-flant5-xxl" if backend == "t2v" else "Salesforce/blip2-flan-t5-xl")
        self.device = _device(device)
        self._m = None
        self._proc = None
        self._yes_id = None

    @property
    def tag(self) -> str:
        return f"{self.backend}:{self.model_name}"

    def _load(self) -> None:
        if self._m is not None:
            return
        if self.backend == "t2v":
            try:
                import t2v_metrics
            except ImportError as exc:
                raise ImportError(
                    "VQAScore backend 't2v' needs the t2v_metrics package "
                    "(pip install t2v-metrics). Or pass --vqa-backend blip2."
                ) from exc
            self._m = t2v_metrics.VQAScore(model=self.model_name, device=self.device)
        else:
            from evaluation.metrics import _get_blip2
            self._proc, self._m = _get_blip2(self.model_name, self.device)
            tok = self._proc.tokenizer
            self._yes_id = tok("yes", add_special_tokens=False).input_ids[0]

    @torch.no_grad()
    def score(self, image_path: str, prompt: str) -> float:
        self._load()
        if self.backend == "t2v":
            out = self._m(images=[image_path], texts=[prompt])
            return float(out.reshape(-1)[0])
        image = Image.open(image_path).convert("RGB")
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        inputs = self._proc(images=image, text=VQA_QUESTION.format(prompt=prompt),
                            return_tensors="pt").to(self.device, dtype=dtype)
        start = self._m.config.text_config.decoder_start_token_id
        dec = torch.full((1, 1), start, dtype=torch.long, device=self.device)
        logits = self._m(**inputs, decoder_input_ids=dec).logits[0, -1].float()
        return float(torch.softmax(logits, dim=-1)[self._yes_id])

    def unload(self) -> None:
        if self.backend == "t2v":
            self._m = None
        _free()


# ---------------------------------------------------------------------------
# Object-gated attribute binding (BLIP-2)
# ---------------------------------------------------------------------------

class ObjectGatedBinding:
    def __init__(self, model: str = "Salesforce/blip2-flan-t5-xl", device: Optional[str] = None) -> None:
        from evaluation.metrics import AttributeBindingScorer
        self._vqa = AttributeBindingScorer(model_name_or_path=model, device=_device(device))

    def score(self, image_path: str, prompt: str) -> dict:
        """presence  = share of attribute-bearing objects BLIP-2 says are present
        gated     = share of PRESENT objects whose attribute is confirmed
        strict    = share of all pairs with object present AND attribute confirmed
        legacy    = the original ungated question, for continuity with RQ5"""
        from evaluation.metrics import parse_attribute_pairs
        pairs = parse_attribute_pairs(prompt)
        if not pairs:
            return {"n_pairs": 0}
        image = Image.open(image_path).convert("RGB")
        present = gated_ok = legacy_ok = 0
        for attr, obj in pairs:
            has_obj = self._vqa._vqa(image, f"Is there a {obj} in this image? Answer yes or no.").startswith("yes")
            has_attr = self._vqa._vqa(image, f"Is there a {attr} {obj} in this image? Answer yes or no.").startswith("yes")
            present += has_obj
            gated_ok += has_obj and has_attr
            legacy_ok += has_attr
        n = len(pairs)
        return {"n_pairs": n, "presence": present / n,
                "binding_gated": (gated_ok / present) if present else float("nan"),
                "binding_strict": gated_ok / n, "binding_legacy": legacy_ok / n}


# ---------------------------------------------------------------------------
# Detector-based spatial accuracy (OWLv2)
# ---------------------------------------------------------------------------

_REL_FAMILY = {
    "left": "left", "right": "right",
    "above": "above", "over": "above", "on top of": "above", "on": "above",
    "below": "below", "under": "below", "beneath": "below", "underneath": "below",
}


def relation_family(rel: str) -> Optional[str]:
    """Map a parsed relation phrase to a geometric family, or None if the
    relation has no reliable box-centre reading (beside, near, inside...)."""
    r = rel.lower()
    if "left" in r:
        return "left"
    if "right" in r:
        return "right"
    for k in ("on top of", "above", "over", "below", "underneath", "beneath", "under"):
        if k in r:
            return _REL_FAMILY[k]
    if r.strip() == "on":
        return "above"
    return None


def decide(family: str, box_s, box_o) -> bool:
    """Is subject box ``box_s`` in relation ``family`` to object box ``box_o``?
    Boxes are (x0, y0, x1, y1) in image pixels, y down."""
    cs = ((box_s[0] + box_s[2]) / 2, (box_s[1] + box_s[3]) / 2)
    co = ((box_o[0] + box_o[2]) / 2, (box_o[1] + box_o[3]) / 2)
    dx, dy = cs[0] - co[0], cs[1] - co[1]
    if family == "left":
        return dx < 0 and abs(dx) > abs(dy)
    if family == "right":
        return dx > 0 and abs(dx) > abs(dy)
    if family == "above":
        return dy < 0 and abs(dy) > abs(dx)
    if family == "below":
        return dy > 0 and abs(dy) > abs(dx)
    raise ValueError(family)


class DetectorSpatial:
    def __init__(self, model: str = "google/owlv2-base-patch16-ensemble", threshold: float = 0.1,
                 device: Optional[str] = None) -> None:
        self.model_name, self.threshold, self.device = model, threshold, _device(device)
        self._m = self._proc = None

    def _load(self) -> None:
        if self._m is None:
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
            self._proc = Owlv2Processor.from_pretrained(self.model_name)
            self._m = Owlv2ForObjectDetection.from_pretrained(self.model_name).to(self.device).eval()

    @torch.no_grad()
    def _best_boxes(self, image: Image.Image, labels: list[str]) -> dict[str, Optional[list[float]]]:
        self._load()
        inputs = self._proc(text=[labels], images=image, return_tensors="pt").to(self.device)
        out = self._m(**inputs)
        # OWLv2 pads to a square; boxes are relative to the padded square side.
        side = max(image.size)
        res = self._proc.post_process_object_detection(
            out, threshold=self.threshold, target_sizes=torch.tensor([[side, side]], device=self.device))[0]
        best: dict[str, tuple[float, list[float]]] = {}
        for s, l, b in zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
            name = labels[l]
            if name not in best or s > best[name][0]:
                best[name] = (s, b)
        return {n: (best[n][1] if n in best else None) for n in labels}

    def score(self, image_path: str, prompt: str) -> dict:
        from evaluation.metrics import parse_spatial_relations
        triples = parse_spatial_relations(prompt)
        if not triples:
            return {"n_triples": 0}
        image = Image.open(image_path).convert("RGB")
        decided = correct = geometric = 0
        for s, rel, o in triples:
            fam = relation_family(rel)
            if fam is None:
                continue
            geometric += 1
            boxes = self._best_boxes(image, [s, o]) if s != o else {s: None}
            if boxes.get(s) is None or boxes.get(o) is None:
                continue
            decided += 1
            correct += decide(fam, boxes[s], boxes[o])
        return {"n_triples": len(triples), "n_geometric": geometric, "n_decided": decided,
                "spatial_acc": (correct / decided) if decided else float("nan")}

    def unload(self) -> None:
        self._m = None
        _free()


# ---------------------------------------------------------------------------
# Below-the-eye measures: DINOv2 + LPIPS
# ---------------------------------------------------------------------------

class PerceptualEmbedder:
    def __init__(self, dino: str = "facebook/dinov2-base", device: Optional[str] = None) -> None:
        self.dino_name, self.device = dino, _device(device)
        self._dino = self._dproc = self._lpips = None

    def _load(self) -> None:
        if self._dino is None:
            from transformers import AutoImageProcessor, AutoModel
            self._dproc = AutoImageProcessor.from_pretrained(self.dino_name)
            self._dino = AutoModel.from_pretrained(self.dino_name).to(self.device).eval()
        if self._lpips is None:
            import lpips
            self._lpips = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()

    @torch.no_grad()
    def dino(self, image_path: str) -> torch.Tensor:
        self._load()
        img = Image.open(image_path).convert("RGB")
        x = self._dproc(images=img, return_tensors="pt").to(self.device)
        cls = self._dino(**x).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls.float(), dim=-1)[0].cpu()

    @torch.no_grad()
    def lpips(self, path_a: str, path_b: str, size: int = 512) -> float:
        self._load()
        import numpy as np

        def _t(p):
            a = np.asarray(Image.open(p).convert("RGB").resize((size, size)), dtype="float32") / 127.5 - 1.0
            return torch.from_numpy(a).permute(2, 0, 1)[None].to(self.device)
        return float(self._lpips(_t(path_a), _t(path_b)).item())

    def unload(self) -> None:
        self._dino = self._lpips = None
        _free()
