"""Inference engine: MTCNN face detection + ResNet-18 emotion classifier.

The engine holds only shared, read-only resources (preloaded classifiers and
the detector). Per-viewer state — the FaceTracker and the chosen model — is
owned by the caller (server.py keeps one of each per WebSocket) and passed in
on every call. All parameters come from backend/config.py.
"""
import os
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from PIL import Image
from torchvision import transforms

from backend.config import (
    CROP_MARGIN_PX, CROP_RULE_FACENET, CROP_RULE_LEGACY, EMO_CLASSES, IMG_SIZE,
    LOGIT_BIAS, MIN_CROP_PX, MIN_FACE_PX, MODEL_BACKEND, MODEL_REGISTRY,
    NORM_MEAN, NORM_STD, SOFTMAX_TEMPERATURE,
)
from backend.log import log
from backend.tracker import FaceTracker  # re-exported for server.py

EMO = EMO_CLASSES

__all__ = ["EngineFER", "FaceTracker", "load_model", "load_checkpoint", "crop_rect",
           "preprocess_face", "predict_batch", "pick_device", "EMO"]


# ── Model loading ───────────────────────────────────────────────
def load_checkpoint(ckpt_path, device, architecture="resnet18", state_key="model_state"):
    """Load a classifier plus the metadata the engine needs.

    Returns (model, meta) with meta = {"crop_rule", "calibration"}:
    crop_rule falls back to the legacy rule and calibration to the config
    values for checkpoints written before these keys existed.
    """
    # weights_only=True: only tensors / plain containers are unpickled, so a
    # crafted .pt file cannot execute code. Load to CPU first, then move.
    ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = _build(ckpt_data.get(state_key, ckpt_data), device, architecture)
    calib = ckpt_data.get("calibration") or {}
    meta = {
        "crop_rule": ckpt_data.get("crop_rule") or CROP_RULE_LEGACY,
        "calibration": {
            "temperature": float(calib.get("temperature", SOFTMAX_TEMPERATURE)),
            "bias": list(calib.get("bias", LOGIT_BIAS)),
        },
    }
    return model, meta


def load_model(ckpt_path, device, architecture="resnet18", state_key="model_state"):
    """Load a trained 7-class classifier (model only)."""
    return load_checkpoint(ckpt_path, device, architecture, state_key)[0]


def _build(sd, device, architecture):
    """architecture: "resnet18" (all current checkpoints) or "effnet_tv"
    (torchvision EfficientNet-B0, what training/model.py builds for
    --backbone efficientnet_b0)."""
    if architecture == "resnet18":
        m = tvm.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(EMO))
    elif architecture == "effnet_tv":
        m = tvm.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(EMO))
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    m.load_state_dict(sd)
    return m.to(device).eval()


def pick_device() -> str:
    """cuda > mps > cpu; override with env EMO_DEVICE (e.g. EMO_DEVICE=cpu).

    On Apple silicon the ResNet-18 forward pass is ~3-4x faster on MPS.
    MTCNN stays on CPU (see EngineFER.__init__).
    """
    forced = os.getenv("EMO_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ── Cropping ───────────────────────────────────────────────────
def crop_rect(box, width, height, rule=CROP_RULE_LEGACY):
    """MTCNN box (x1, y1, x2, y2) → crop (x1, y1, x2, y2) under a crop rule.

    facenet_margin20_224 must match training/face_crop.py::facenet_crop_box
    (tests/test_crop_consistency.py checks it against facenet itself).
    """
    x1, y1, x2, y2 = box
    if rule == CROP_RULE_FACENET:
        mx = CROP_MARGIN_PX * (x2 - x1) / (IMG_SIZE - CROP_MARGIN_PX)
        my = CROP_MARGIN_PX * (y2 - y1) / (IMG_SIZE - CROP_MARGIN_PX)
        return (int(max(x1 - mx / 2, 0)), int(max(y1 - my / 2, 0)),
                int(min(x2 + mx / 2, width)), int(min(y2 + my / 2, height)))
    if rule != CROP_RULE_LEGACY:
        raise ValueError(f"unknown crop rule {rule!r}")
    m = CROP_MARGIN_PX
    return (max(0, int(x1) - m), max(0, int(y1) - m),
            min(width, int(x2) + m), min(height, int(y2) + m))


# ── Preprocessing & prediction ─────────────────────────────────
@lru_cache(maxsize=4)
def _transform(img_size):
    # Same PIL pipeline as training/train.py eval_tf (keep them identical).
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])


def preprocess_face(face_bgr, img_size=IMG_SIZE):
    """BGR crop → normalised 1×3×S×S tensor."""
    face_pil = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
    return _transform(img_size)(face_pil).unsqueeze(0)


_BIAS_CACHE = {}


def _bias_on(bias, device):
    key = (str(device), tuple(bias))
    if key not in _BIAS_CACHE:
        _BIAS_CACHE[key] = torch.tensor(bias, dtype=torch.float32, device=device)
    return _BIAS_CACHE[key]


@torch.no_grad()
def predict_batch(model, faces_tensor, device, calibration=None):
    """Calibrated softmax probabilities, shape (N, 7), in EMO order.
    calibration: {"temperature", "bias"} from the checkpoint; None → config."""
    if faces_tensor is None:
        return np.array([])
    calibration = calibration or {"temperature": SOFTMAX_TEMPERATURE, "bias": LOGIT_BIAS}
    logits = model(faces_tensor.to(device)) + _bias_on(calibration["bias"], device)
    return torch.softmax(logits / calibration["temperature"], 1).cpu().numpy()


def _probs_dict(probs):
    return {EMO[i]: float(probs[i]) for i in range(len(EMO))}


# ── Engine ──────────────────────────────────────────────────────
class EngineFER:
    """Shared engine. Not thread-safe: callers must serialise calls
    (server.py runs all inference on a single worker thread)."""

    def __init__(self):
        self.device = pick_device()
        self.img_size = IMG_SIZE
        self._loaded: dict = {}
        self._labels: dict = {}
        self._meta: dict = {}      # key -> {"crop_rule", "calibration"}
        log.info("classifier device: %s", self.device)

        # Preload every registry model so switching is a dict lookup
        # (ResNet-18 ≈ 45 MB each → ≈ 315 MB for 7).
        for k, cfg in MODEL_REGISTRY.items():
            ckpt_path = os.path.abspath(cfg["path"])
            if not os.path.exists(ckpt_path):
                log.warning("model %s: skipped (missing %s)", k, ckpt_path)
                continue
            try:
                self._loaded[k], self._meta[k] = load_checkpoint(
                    ckpt_path, self.device, cfg["architecture"], cfg["state_key"])
                self._labels[k] = cfg["label"]
            except Exception as e:
                log.error("model %s: failed to load (%s)", k, e)
        if not self._loaded:
            raise RuntimeError("No emotion model could be loaded from MODEL_REGISTRY")
        log.info("preloaded %d models: %s", len(self._loaded),
                 {k: m["crop_rule"] for k, m in self._meta.items()})

        # Default model for new connections (env EMO_MODEL, else first loaded).
        self.default_key = MODEL_BACKEND if MODEL_BACKEND in self._loaded \
            else next(iter(self._loaded))

        # Face detector: MTCNN, same family as training/face_crop.py. Kept on
        # CPU when the classifier uses MPS (PyTorch issue #96056 crashes MTCNN
        # in adaptive_avg_pool2d on Metal).
        from facenet_pytorch import MTCNN
        mtcnn_device = "cpu" if self.device == "mps" else self.device
        self.detector = MTCNN(keep_all=True, device=mtcnn_device,
                              post_process=False, min_face_size=MIN_FACE_PX)

        # Warm up GPU kernels so the first real frame doesn't stall.
        if self.device in ("cuda", "mps"):
            try:
                dummy = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
                with torch.no_grad():
                    for m in self._loaded.values():
                        m(dummy)
                torch.cuda.synchronize() if self.device == "cuda" else torch.mps.synchronize()
            except Exception as e:
                log.warning("GPU warmup skipped: %s", e)
        log.info("engine ready (default model %s, MTCNN on %s)", self.default_key, mtcnn_device)

    # ── model keys ──
    def has_model(self, key) -> bool:
        return key in self._loaded

    def model_label(self, key) -> str:
        return self._labels.get(key, key)

    def check_model_key(self, key) -> str:
        """Validate a client-supplied model key; return its label.

        Only keys preloaded from MODEL_REGISTRY are accepted. Arbitrary paths
        are rejected on purpose: the key comes from the browser.
        """
        if not isinstance(key, str) or key not in self._loaded:
            raise ValueError(f"Unknown or unavailable model: {key!r}")
        return self._labels.get(key, key)

    # ── inference ──
    @torch.no_grad()
    def compare_face(self, frame_bgr, bbox, model_keys):
        """Run several preloaded models on the SAME face crop (m7 · Model Compare).

        bbox is (x, y, w, h) as returned by process_frame (cropped with the
        active model's rule; every compared model sees that same crop).
        Returns {model_key: {"dominant", "conf", "probs", "label"}}; unknown
        keys are skipped. No tracker is involved.
        """
        x, y, w, h = (int(v) for v in bbox[:4])
        H, W = frame_bgr.shape[:2]
        x = max(0, x); y = max(0, y)
        w = min(W - x, w); h = min(H - y, h)
        if w < MIN_CROP_PX or h < MIN_CROP_PX:
            return {}
        face_bgr = frame_bgr[y:y + h, x:x + w]
        if face_bgr.size == 0:
            return {}

        tensor = preprocess_face(face_bgr, self.img_size)
        results = {}
        for k in model_keys:
            if k not in self._loaded:
                continue
            probs = predict_batch(self._loaded[k], tensor, self.device,
                                  self._meta[k]["calibration"])[0]
            dom_idx = int(np.argmax(probs))
            results[k] = {
                "dominant": EMO[dom_idx],
                "conf": float(probs[dom_idx]),
                "probs": _probs_dict(probs),
                "label": self._labels.get(k, k),
            }
        return results

    def detect_and_classify(self, frame, model_key=None):
        """MTCNN boxes → crops (the model's crop rule) → batch classification.

        Returns (rects, probs_list): rects are the crop boxes as (x, y, w, h);
        faces whose crop is smaller than MIN_CROP_PX are dropped.
        """
        key = model_key or self.default_key
        model, meta = self._loaded[key], self._meta[key]
        H, W = frame.shape[:2]
        boxes, _ = self.detector.detect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

        rects, tensors = [], []
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = crop_rect(box.tolist(), W, H, meta["crop_rule"])
                if x2 - x1 < MIN_CROP_PX or y2 - y1 < MIN_CROP_PX:
                    continue
                tensors.append(preprocess_face(frame[y1:y2, x1:x2], self.img_size))
                rects.append((x1, y1, x2 - x1, y2 - y1))
        probs_list = list(predict_batch(model, torch.cat(tensors), self.device,
                                        meta["calibration"])) if tensors else []
        return rects, probs_list

    def process_frame(self, frame, tracker, model_key=None):
        """Detect + classify + track. `tracker` is the caller's FaceTracker.

        Returns one dict per confirmed track:
        {track_id, bbox (x, y, w, h), conf, dominant, probs}. Mirroring for
        display is done by the frontend (CSS transform).
        """
        rects, probs_list = self.detect_and_classify(frame, model_key)
        results = []
        for tid, bbox, probs in tracker.update(rects, probs_list):
            dom_idx = int(np.argmax(probs))
            results.append({
                "track_id": tid,
                "bbox": list(bbox),
                "conf": float(probs[dom_idx]),
                "dominant": EMO[dom_idx],
                "probs": _probs_dict(probs),
            })
        return results
