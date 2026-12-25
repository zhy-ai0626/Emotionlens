"""Inference engine: YuNet / MTCNN face detection + emotion classifier.

The engine holds only shared, read-only resources (preloaded classifiers and
detectors). Per-viewer state — FaceTracker, NeutralCalibrator, chosen model —
is owned by the caller (server.py keeps one of each per WebSocket) and passed
in on every call.
"""
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.config import (  # noqa: E402
    CROP_MARGIN_PX, CROP_RULE_FACENET, CROP_RULE_LEGACY, CROP_RULE_YUNET_ALIGN,
    EMO_CLASSES, IMG_SIZE, LOGIT_BIAS, MIN_CROP_PX, MIN_FACE_PX, MODEL_BACKEND,
    MODEL_REGISTRY, NEUTRAL_CALIB_ALPHA, NEUTRAL_CALIB_MIN_SAMPLES,
    NEUTRAL_CALIB_REJOIN_S, NEUTRAL_CALIB_SECONDS, NEUTRAL_CALIB_TIMEOUT, NORM_MEAN,
    NORM_STD, SOFTMAX_TEMPERATURE, TRACK_IOU_THRESH, UNCERTAIN_CONF_THRESH,
    UNCERTAIN_CONF_THRESH_PLAIN, USE_TTA, YUNET_MODEL_PATH,
)
from backend.log import log  # noqa: E402
from backend.tracker import FaceTracker, iou  # noqa: E402  FaceTracker: re-exported for server.py
from shared.face_align import YuNetDetector, align_face_5pt, load_mtcnn  # noqa: E402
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
# Exact ImageNet normalization for each possible 8-bit RGB channel value.
# YuNet already aligned the input to the model size. Avoid a PIL round-trip,
# per-face float arithmetic and a second copy when assembling a batch.
_RGB_LUT = ((np.arange(256, dtype=np.float32) / 255 - np.array(NORM_MEAN, np.float32)[:, None])
            / np.array(NORM_STD, np.float32)[:, None])


def _preprocess_batch(crops, img_size):
    batch = np.empty((len(crops), 3, img_size, img_size), dtype=np.float32)
    for dest, bgr in zip(batch, crops):
        if bgr.shape[:2] != (img_size, img_size):
            # Keep the training pipeline's bilinear antialiasing for v1/v2.
            bgr = np.asarray(Image.fromarray(bgr).resize(
                (img_size, img_size), resample=Image.Resampling.BILINEAR))
        for plane, channel, lut in zip(dest, reversed(cv2.split(bgr)), _RGB_LUT):
            cv2.LUT(channel, lut, dst=plane)
    return torch.from_numpy(batch)


def preprocess_face(face_bgr, img_size=IMG_SIZE):
    """BGR crop → normalised 1×3×S×S tensor."""
    return _preprocess_batch([face_bgr], img_size)


_BIAS_CACHE = {}


def _bias_on(bias, device):
    key = (str(device), tuple(bias))
    if key not in _BIAS_CACHE:
        _BIAS_CACHE[key] = torch.tensor(bias, dtype=torch.float32, device=device)
    return _BIAS_CACHE[key]


@torch.inference_mode()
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


@torch.inference_mode()
def predict_batch(model, faces_tensor, device, calibration=None, use_tta=False):
    """Calibrated softmax probabilities, shape (N, 7), in EMO order."""
    logits = predict_logits(model, faces_tensor, device, calibration, use_tta=use_tta)
    return _softmax_np(logits)


def soften(logits, temperature: float) -> np.ndarray:
    """Probabilities of one face's calibrated logits after the extra webcam
    temperature (see WEBCAM_TEMPERATURE): same winner, more honest confidence."""
    return _softmax_np(np.asarray(logits)[None] / float(temperature))[0]


def _probs_dict(probs):
    return {EMO[i]: float(probs[i]) for i in range(len(EMO))}


# ── Per-connection neutral-baseline calibration ─────────────────
class NeutralCalibrator:
    """Resting-face correction for ONE person per WebSocket connection.

    While collecting, it averages the logits of one face track: the followed
    person if there is one, otherwise the largest face when collection starts.
    The resulting offset is subtracted from that track only — other people in
    the frame are never changed.

    All methods run on the inference worker thread (server.py), so start /
    cancel / clear cannot interleave with a frame being processed. `now` is the
    frame clock: server time when live, video time in scripts/replay_eval.py.
    """

    def __init__(self, seconds: float = NEUTRAL_CALIB_SECONDS, alpha: float = NEUTRAL_CALIB_ALPHA):
        self.seconds = float(seconds)
        self.timeout = max(NEUTRAL_CALIB_TIMEOUT, self.seconds + 3.0)
        self.alpha = float(alpha)
        self.clear()

    # ── control ──
    def clear(self) -> None:
        """Forget everything, including a finished baseline."""
        self.offset: np.ndarray | None = None
        self.n_applied = 0             # readings behind the active offset
        self._person = None            # who the offset belongs to, see _follow
        self.error = None
        self._stop_collecting()

    def start(self, track_id: int | None = None) -> None:
        """Begin collecting; the clock starts with the next frame. An existing
        baseline stays in use until the new one is complete."""
        self._stop_collecting()
        self.error = None
        self.collecting = True
        self._wanted = track_id

    def cancel(self, reason: str | None = None) -> None:
        self._fail(reason)

    def _fail(self, reason: str | None) -> None:
        # Losing the old baseline on the way matters more than why we stopped.
        self.error = "left" if self._dropped else reason
        self._stop_collecting()

    def _stop_collecting(self) -> None:
        self.collecting = False
        self._samples: list[np.ndarray] = []
        self._candidate = None         # who is being sampled, see _follow
        self._wanted = None            # track ID asked for, None = largest face
        self._dropped = False          # the old baseline expired meanwhile
        self._start_ts: float | None = None
        self._now = 0.0

    # ── per frame ──
    def step(self, tracks: dict, now: float) -> None:
        """tracks: {track_id: (bbox, newest logits or None)} of this frame.
        Call it for every frame, also when no face is visible."""
        if self._person is not None and not self._follow(self._person, tracks, now):
            self.offset, self._person, self.n_applied = None, None, 0
            if self.collecting:
                self._dropped = True
            else:
                self.error = "left"
        if not self.collecting:
            return
        if self._start_ts is None:
            self._start_ts = now
        self._now = now
        if self._candidate is None:
            # Only faces seen in this frame: the tracker keeps lost ones a while.
            visible = {t: box for t, (box, newest) in tracks.items() if newest is not None}
            if self._wanted is not None:
                self._candidate = {"id": self._wanted, "bbox": None, "seen": now}
            elif visible:
                self._candidate = {"id": max(visible, key=lambda t: visible[t][2] * visible[t][3]),
                                   "bbox": None, "seen": now}
        if self._candidate is not None and not self._follow(self._candidate, tracks, now):
            self._fail("no_face")
            return
        newest = None
        if self._candidate is not None:
            _, newest = tracks.get(self._candidate["id"], (None, None))
            if newest is not None:
                self._samples.append(np.array(newest, dtype=np.float32))
        elapsed = now - self._start_ts
        if (newest is not None and elapsed >= self.seconds   # still in view
                and len(self._samples) >= NEUTRAL_CALIB_MIN_SAMPLES):
            self._finish()
        elif elapsed >= self.timeout:
            self._fail("no_face")

    @staticmethod
    def _follow(person: dict, tracks: dict, now: float) -> bool:
        """Keep `person` pointing at its track; False = the person is gone.

        person: {"id", "bbox" and "seen" (last real sighting), "max_id"}.
        The tracker normally gives a returning face its old ID. Should the
        person still get a new one, a track that overlaps the last position within NEUTRAL_CALIB_REJOIN_S takes over —
        but only one created after the last sighting (id > max_id): a face that
        was visible next to the person is known to be someone else."""
        if person["id"] not in tracks and person["bbox"] is not None \
                and now - person["seen"] <= NEUTRAL_CALIB_REJOIN_S:
            overlap = {t: iou(person["bbox"], box) for t, (box, _) in tracks.items()
                       if t > person["max_id"]}
            best = max(overlap, key=overlap.get, default=None)
            if best is not None and overlap[best] > TRACK_IOU_THRESH:
                person["id"] = best
        box, newest = tracks.get(person["id"], (None, None))
        if newest is not None:         # really seen, not a track kept alive for a few frames
            person.update(bbox=box, seen=now, max_id=max(tracks))
        return now - person["seen"] <= NEUTRAL_CALIB_REJOIN_S

    def _finish(self) -> None:
        z_mean = np.mean(self._samples, axis=0)
        # Only suppress non-neutral classes that fire near/above neutral on
        # the resting face; never boost low-logit classes (diff < 0).
        excess = np.maximum(0.0, (z_mean - z_mean[0]) + 0.3)
        off = np.clip(self.alpha * excess, 0.0, 2.5)
        off[0] = 0.0
        self.offset = off.astype(np.float32)
        self.n_applied = len(self._samples)
        self._person = self._candidate
        self._stop_collecting()

    def applies_to(self, track_id: int) -> bool:
        return self.offset is not None and self._person["id"] == track_id

    def state_dict(self) -> dict:
        """status: idle | collecting | active. error: why the last attempt or
        baseline ended — "no_face", "left" (the calibrated person is gone) or a
        reason given to cancel() — else None."""
        if self.collecting:
            # 5 % steps: the UI needs no finer, and it is sent on change only
            done = (self._now - self._start_ts) / self.seconds if self._samples else 0.0
            progress = round(min(1.0, max(0.05, done)) * 20) / 20 if self._samples else 0.0
            return {"status": "collecting", "progress": progress, "samples": 0, "error": None}
        active = self.offset is not None
        return {"status": "active" if active else "idle", "progress": 1.0 if active else 0.0,
                "samples": self.n_applied, "error": self.error}


# ── Engine ──────────────────────────────────────────────────────
class EngineFER:
    """Shared engine. Not thread-safe: callers must serialise calls."""

    webcam_t: dict = {}        # model key → extra temperature, default 1.0

    def __init__(self):
        self.device = pick_device()
        self.img_size = IMG_SIZE
        self._loaded: dict = {}
        self._labels: dict = {}
        self._meta: dict = {}
        self.webcam_t = {k: float(cfg.get("webcam_temperature", 1.0))
                         for k, cfg in MODEL_REGISTRY.items()}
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
                mtcnn_device = "cpu" if self.device == "mps" else self.device
                self.detector = load_mtcnn(keep_all=True, device=mtcnn_device,
                                           post_process=False, min_face_size=MIN_FACE_PX)
            except Exception as e:      # only the old v1/v2 models need it: don't stop the app
                if self.yunet is None:
                    raise
                log.warning("MTCNN unavailable (%s: %s); v1/v2 models use the YuNet detector",
                            type(e).__name__, str(e).splitlines()[0] if str(e) else "")

        if self.device in ("cuda", "mps"):
            try:
                dummies: dict[int, torch.Tensor] = {}
                with torch.inference_mode():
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
    @torch.inference_mode()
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
                t = preprocess_face(aligned, sz).to(self.device)
            else:
                t = _get_plain_tensor(sz)
            aligned_cache[sz] = t
            return t

        def _get_plain_tensor(sz: int) -> torch.Tensor:
            if sz not in plain_cache:
                plain_cache[sz] = preprocess_face(face_bgr, sz).to(self.device)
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
            probs = soften(predict_logits(
                self._loaded[k], tensor, self.device, meta["calibration"], use_tta=tta
            )[0], self.webcam_t.get(k, 1.0))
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

        rects, crops = [], []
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
                crops.append(crop_bgr)
        elif self.detector is not None:
            boxes, _ = self.detector.detect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = crop_rect(box.tolist(), W, H, meta["crop_rule"])
                    if x2 - x1 < MIN_CROP_PX or y2 - y1 < MIN_CROP_PX:
                        continue
                    crops.append(frame[y1:y2, x1:x2])
                    rects.append((x1, y1, x2 - x1, y2 - y1))

        if not crops:
            return rects, []
        batch = _preprocess_batch(crops, img_sz)
        if return_logits:
            out = predict_logits(model, batch, self.device, meta["calibration"], use_tta=tta)
        else:
            out = predict_batch(model, batch, self.device, meta["calibration"], use_tta=tta)
        return rects, list(out)

    def process_frame(self, frame, tracker, model_key=None, neutral_calibrator=None,
                      use_tta=None, ts=None):
        """Detect + classify + track + optional neutral calibration.
        ts: the frame's time, needed by tracker and calibrator (default: now)."""
        now = time.time() if ts is None else ts
        rects, logits_list = self.detect_and_classify(
            frame, model_key, use_tta=use_tta, return_logits=True
        )
        tracks = tracker.update_logits(rects, logits_list, now=now)
        if neutral_calibrator is not None:
            neutral_calibrator.step(
                {tid: (bbox, tracker.reading(tid)[1]) for tid, bbox, _ in tracks}, now)

        temperature = self.webcam_t.get(model_key or self.default_key, 1.0)
        uncertain_below = UNCERTAIN_CONF_THRESH if temperature > 1 else UNCERTAIN_CONF_THRESH_PLAIN
        results = []
        for tid, bbox, _ in tracks:
            logits = tracker.reading(tid)[0]
            if neutral_calibrator is not None and neutral_calibrator.applies_to(tid):
                # Smoothing is linear, so correcting the smoothed logits equals
                # smoothing corrected ones — and takes effect at once.
                logits = logits - neutral_calibrator.offset
            probs = soften(logits, temperature)      # last step, so it never changes the winner
            dom_idx = int(np.argmax(probs))
            conf = float(probs[dom_idx])
            results.append({
                "track_id": tid,
                "bbox": list(bbox),
                "conf": conf,
                "dominant": EMO[dom_idx],
                "uncertain": conf < uncertain_below,
                "probs": _probs_dict(probs),
            })
        return results
