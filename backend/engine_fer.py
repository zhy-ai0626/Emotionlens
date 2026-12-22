"""Inference engine: YuNet / MTCNN face detection + emotion classifier.

The engine holds only shared, read-only resources (preloaded classifiers and
detectors). Per-viewer state — FaceTracker, NeutralCalibrator, chosen model —
is owned by the caller (server.py keeps one of each per WebSocket) and passed
in on every call.
"""
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.config import (  # noqa: E402
    CROP_MARGIN_PX, CROP_RULE_FACENET, CROP_RULE_LEGACY, CROP_RULE_YUNET_ALIGN,
    EMO_CLASSES, IMG_SIZE, LOGIT_BIAS, MIN_CROP_PX, MIN_FACE_PX, MODEL_BACKEND,
    MODEL_REGISTRY, NEUTRAL_CALIB_ALPHA, NEUTRAL_CALIB_SAMPLES, NORM_MEAN,
    NORM_STD, SOFTMAX_TEMPERATURE, UNCERTAIN_CONF_THRESH, USE_TTA,
    YUNET_MODEL_PATH,
)
from backend.log import log  # noqa: E402
from backend.tracker import FaceTracker  # noqa: E402  re-exported for server.py
from shared.face_align import YuNetDetector, align_face_5pt  # noqa: E402
from shared.models import build_classifier  # noqa: E402

EMO = EMO_CLASSES

__all__ = [
    "EngineFER", "FaceTracker", "NeutralCalibrator",
    "load_model", "load_checkpoint", "crop_rect",
    "preprocess_face", "predict_logits", "predict_batch", "pick_device", "EMO",
]


# ── Model loading ───────────────────────────────────────────────
def load_checkpoint(ckpt_path, device, architecture="resnet18", state_key="model_state"):
    """Load a classifier plus the metadata the engine needs.

    Returns (model, meta) with meta = {"crop_rule", "backbone", "img_size", "calibration"}.
    """
    ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    backbone = ckpt_data.get("backbone") or architecture
    img_size = int(ckpt_data.get("img_size", IMG_SIZE))
    model = _build(ckpt_data.get(state_key, ckpt_data), device, backbone, img_size=img_size)
    calib = ckpt_data.get("calibration") or {}
    meta = {
        "crop_rule": ckpt_data.get("crop_rule") or CROP_RULE_LEGACY,
        "backbone": backbone,
        "img_size": img_size,
        "calibration": {
            "temperature": float(calib.get("temperature", SOFTMAX_TEMPERATURE)),
            "bias": list(calib.get("bias", LOGIT_BIAS)),
        },
    }
    return model, meta


def load_model(ckpt_path, device, architecture="resnet18", state_key="model_state"):
    """Load a trained 7-class classifier (model only)."""
    return load_checkpoint(ckpt_path, device, architecture, state_key)[0]


def _build(sd, device, architecture, img_size=IMG_SIZE):
    m = build_classifier(backbone=architecture, num_classes=len(EMO), pretrained=False, img_size=img_size)
    m.load_state_dict(sd)
    return m.to(device).eval()


def pick_device() -> str:
    """cuda > mps > cpu; override with env EMO_DEVICE."""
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
    """MTCNN box (x1, y1, x2, y2) → crop (x1, y1, x2, y2) under a crop rule."""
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
def predict_logits(model, faces_tensor, device, calibration=None, use_tta=False):
    """Calibrated logits, shape (N, 7), in EMO order: (raw + bias) / temperature."""
    if faces_tensor is None:
        return np.array([])
    calibration = calibration or {"temperature": SOFTMAX_TEMPERATURE, "bias": LOGIT_BIAS}
    x = faces_tensor.to(device)
    if use_tta:
        n = x.size(0)
        x_in = torch.cat([x, torch.flip(x, dims=[-1])], dim=0)
        out = model(x_in)
        raw = 0.5 * (out[:n] + out[n:])
    else:
        raw = model(x)
    logits = (raw + _bias_on(calibration["bias"], device)) / float(calibration["temperature"])
    return logits.cpu().numpy()


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    if logits.size == 0:
        return logits
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


@torch.no_grad()
def predict_batch(model, faces_tensor, device, calibration=None, use_tta=False):
    """Calibrated softmax probabilities, shape (N, 7), in EMO order."""
    logits = predict_logits(model, faces_tensor, device, calibration, use_tta=use_tta)
    return _softmax_np(logits)


def _probs_dict(probs):
    return {EMO[i]: float(probs[i]) for i in range(len(EMO))}


# ── Per-connection Neutral Baseline Calibrator ──────────────────
class NeutralCalibrator:
    """Zero-shot 3s resting-face bias subtraction per WebSocket connection."""

    def __init__(
        self,
        alpha: float = NEUTRAL_CALIB_ALPHA,
        target_samples: int = NEUTRAL_CALIB_SAMPLES,
        max_seconds: float = 3.5,
    ):
        self.alpha = float(alpha)
        self.target_samples = int(target_samples)
        self.max_seconds = float(max_seconds)
        self.collecting = False
        self.start_ts = 0.0
        self.samples: list[np.ndarray] = []
        self.offset: np.ndarray | None = None

    def start(self, now: float | None = None) -> None:
        self.collecting = True
        self.start_ts = time.time() if now is None else float(now)
        self.samples = []
        self.offset = None

    def clear(self) -> None:
        self.collecting = False
        self.start_ts = 0.0
        self.samples = []
        self.offset = None

    def observe(self, logits_1d: np.ndarray, now: float | None = None) -> bool:
        """Record one resting-face logit vector. Returns True on completion."""
        if not self.collecting:
            return False
        t = time.time() if now is None else float(now)
        self.samples.append(np.asarray(logits_1d, dtype=np.float32).copy())
        elapsed = t - self.start_ts
        if len(self.samples) >= self.target_samples or (
            len(self.samples) >= 5 and elapsed >= self.max_seconds
        ):
            z_mean = np.mean(self.samples, axis=0)
            # Only suppress non-neutral classes that fire near/above neutral on
            # the resting face; never boost low-logit classes (diff < 0).
            excess = np.maximum(0.0, (z_mean - z_mean[0]) + 0.3)
            off = np.clip(self.alpha * excess, 0.0, 2.5)
            off[0] = 0.0
            self.offset = off.astype(np.float32)
            self.collecting = False
            return True
        return False

    def apply(self, logits_1d: np.ndarray) -> np.ndarray:
        z = np.asarray(logits_1d, dtype=np.float32)
        if self.offset is None:
            return z
        return z - self.offset

    def state_dict(self) -> dict:
        if self.collecting:
            status = "collecting"
            progress = min(1.0, len(self.samples) / max(self.target_samples, 1))
        elif self.offset is not None:
            status = "active"
            progress = 1.0
        else:
            status = "idle"
            progress = 0.0
        return {"status": status, "progress": round(progress, 2), "samples": len(self.samples)}


# ── Engine ──────────────────────────────────────────────────────
class EngineFER:
    """Shared engine. Not thread-safe: callers must serialise calls."""

    def __init__(self):
        self.device = pick_device()
        self.img_size = IMG_SIZE
        self._loaded: dict = {}
        self._labels: dict = {}
        self._meta: dict = {}
        log.info("classifier device: %s", self.device)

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

        self.default_key = MODEL_BACKEND if MODEL_BACKEND in self._loaded \
            else next(iter(self._loaded))

        self.yunet = None
        if os.path.exists(YUNET_MODEL_PATH):
            try:
                self.yunet = YuNetDetector(YUNET_MODEL_PATH)
                log.info("YuNet detector ready (%s)", os.path.basename(YUNET_MODEL_PATH))
            except Exception as e:
                log.warning("YuNet init failed: %s", e)

        self.detector = None
        needs_mtcnn = any(m["crop_rule"] != CROP_RULE_YUNET_ALIGN for m in self._meta.values())
        if needs_mtcnn:
            try:
                from facenet_pytorch import MTCNN
                mtcnn_device = "cpu" if self.device == "mps" else self.device
                self.detector = MTCNN(keep_all=True, device=mtcnn_device,
                                      post_process=False, min_face_size=MIN_FACE_PX)
            except ImportError:
                if self.yunet is None:
                    raise
                log.warning("facenet_pytorch missing; falling back to YuNet detector")

        if self.device in ("cuda", "mps"):
            try:
                dummies: dict[int, torch.Tensor] = {}
                with torch.no_grad():
                    for k, m in self._loaded.items():
                        sz = int(self._meta[k]["img_size"])
                        if sz not in dummies:
                            dummies[sz] = torch.zeros(1, 3, sz, sz, device=self.device)
                        m(dummies[sz])
                torch.cuda.synchronize() if self.device == "cuda" else torch.mps.synchronize()
            except Exception as e:
                log.warning("GPU warmup skipped: %s", e)
        log.info("engine ready (default model %s, TTA=%s)", self.default_key, USE_TTA)

    # ── model keys ──
    def has_model(self, key) -> bool:
        return key in self._loaded

    def model_label(self, key) -> str:
        return self._labels.get(key, key)

    def check_model_key(self, key) -> str:
        if not isinstance(key, str) or key not in self._loaded:
            raise ValueError(f"Unknown or unavailable model: {key!r}")
        return self._labels.get(key, key)

    # ── inference ──
    @torch.no_grad()
    def compare_face(self, frame_bgr, bbox, model_keys, use_tta=None):
        """Run several preloaded models on one face (m7 · Model Compare)."""
        x, y, w, h = (int(v) for v in bbox[:4])
        H, W = frame_bgr.shape[:2]
        x = max(0, x)
        y = max(0, y)
        w = min(W - x, w)
        h = min(H - y, h)
        if w < min(MIN_CROP_PX, 64) or h < min(MIN_CROP_PX, 64):
            return {}
        face_bgr = frame_bgr[y:y + h, x:x + w]
        if face_bgr.size == 0:
            return {}

        tta = USE_TTA if use_tta is None else bool(use_tta)
        aligned_cache: dict[int, torch.Tensor] = {}
        plain_cache: dict[int, torch.Tensor] = {}

        def _get_aligned_tensor(sz: int) -> torch.Tensor:
            if sz in aligned_cache:
                return aligned_cache[sz]
            pad_x = int(w * 0.35)
            pad_y = int(h * 0.35)
            rx1 = max(0, x - pad_x)
            ry1 = max(0, y - pad_y)
            rx2 = min(W, x + w + pad_x)
            ry2 = min(H, y + h + pad_y)
            roi = frame_bgr[ry1:ry2, rx1:rx2]
            dets = self.yunet.detect(roi) if self.yunet is not None else []
            if dets:
                best = max(dets, key=lambda d: d["bbox"][2] * d["bbox"][3])
                aligned = align_face_5pt(roi, best["landmarks"], best["bbox"], size=sz)
                t = preprocess_face(aligned, sz)
            else:
                t = _get_plain_tensor(sz)
            aligned_cache[sz] = t
            return t

        def _get_plain_tensor(sz: int) -> torch.Tensor:
            if sz not in plain_cache:
                plain_cache[sz] = preprocess_face(face_bgr, sz)
            return plain_cache[sz]

        results = {}
        for k in model_keys:
            if k not in self._loaded:
                continue
            meta = self._meta[k]
            sz = meta["img_size"]
            if meta["crop_rule"] == CROP_RULE_YUNET_ALIGN and self.yunet is not None:
                tensor = _get_aligned_tensor(sz)
            else:
                tensor = _get_plain_tensor(sz)
            probs = predict_batch(
                self._loaded[k], tensor, self.device, meta["calibration"], use_tta=tta
            )[0]
            dom_idx = int(np.argmax(probs))
            results[k] = {
                "dominant": EMO[dom_idx],
                "conf": float(probs[dom_idx]),
                "probs": _probs_dict(probs),
                "label": self._labels.get(k, k),
            }
        return results

    def detect_and_classify(self, frame, model_key=None, use_tta=None, return_logits=False):
        """Detect faces, apply model-specific crop/alignment, and batch classify."""
        key = model_key or self.default_key
        model, meta = self._loaded[key], self._meta[key]
        img_sz = meta["img_size"]
        tta = USE_TTA if use_tta is None else bool(use_tta)
        H, W = frame.shape[:2]

        rects, tensors = [], []
        use_yunet = (meta["crop_rule"] == CROP_RULE_YUNET_ALIGN or self.detector is None) and self.yunet is not None
        if use_yunet:
            min_side = min(MIN_CROP_PX, 64) if meta["crop_rule"] == CROP_RULE_YUNET_ALIGN else MIN_CROP_PX
            for det in self.yunet.detect(frame):
                bx, by, bw, bh = det["bbox"]
                if bw < min_side or bh < min_side:
                    continue
                if meta["crop_rule"] == CROP_RULE_YUNET_ALIGN:
                    crop_bgr = align_face_5pt(frame, det["landmarks"], det["bbox"], size=img_sz)
                    rects.append((bx, by, bw, bh))
                else:
                    x1, y1, x2, y2 = crop_rect([bx, by, bx + bw, by + bh], W, H, meta["crop_rule"])
                    if x2 - x1 < MIN_CROP_PX or y2 - y1 < MIN_CROP_PX:
                        continue
                    crop_bgr = frame[y1:y2, x1:x2]
                    rects.append((x1, y1, x2 - x1, y2 - y1))
                tensors.append(preprocess_face(crop_bgr, img_sz))
        elif self.detector is not None:
            boxes, _ = self.detector.detect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = crop_rect(box.tolist(), W, H, meta["crop_rule"])
                    if x2 - x1 < MIN_CROP_PX or y2 - y1 < MIN_CROP_PX:
                        continue
                    tensors.append(preprocess_face(frame[y1:y2, x1:x2], img_sz))
                    rects.append((x1, y1, x2 - x1, y2 - y1))

        if not tensors:
            return rects, []
        batch = torch.cat(tensors, dim=0)
        if return_logits:
            out = predict_logits(model, batch, self.device, meta["calibration"], use_tta=tta)
        else:
            out = predict_batch(model, batch, self.device, meta["calibration"], use_tta=tta)
        return rects, list(out)

    def process_frame(self, frame, tracker, model_key=None, neutral_calibrator=None, use_tta=None):
        """Detect + classify + optional neutral calibration + track."""
        rects, logits_list = self.detect_and_classify(
            frame, model_key, use_tta=use_tta, return_logits=True
        )
        if neutral_calibrator is not None and logits_list:
            if neutral_calibrator.collecting:
                largest_i = max(range(len(rects)), key=lambda i: rects[i][2] * rects[i][3])
                neutral_calibrator.observe(logits_list[largest_i])
            logits_list = [neutral_calibrator.apply(z) for z in logits_list]

        results = []
        for tid, bbox, probs in tracker.update_logits(rects, logits_list):
            dom_idx = int(np.argmax(probs))
            conf = float(probs[dom_idx])
            results.append({
                "track_id": tid,
                "bbox": list(bbox),
                "conf": conf,
                "dominant": EMO[dom_idx],
                "uncertain": conf < UNCERTAIN_CONF_THRESH,
                "probs": _probs_dict(probs),
            })
        return results
