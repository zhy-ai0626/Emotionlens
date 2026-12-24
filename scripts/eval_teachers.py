"""Benchmark external pretrained FER teachers and their ensemble upper bound.

Evaluates heterogeneous external models (HuggingFace ViT / BEiT / ConvNeXtV2
and EmotiEffLib ONNX models) against `final_outputs/v4/best.pt` on:
  1. Self-captured webcam frames (training/prelabels.csv + training/raw/) using
     exact serving YuNet 5-pt alignment (user5 unseen, user1 val, u1+u5, all6).
  2. Official RAF-DB test split (`elipaluma/RAF-DB_Kaggle`, split="test", n=3068).

Teacher selection and scalar temperature/weights for ensembles are fitted ONLY
on `user1` (never `user5`) so `user5` remains an unbiased unseen estimate.

Usage:
  /opt/anaconda3/envs/novel311/bin/python scripts/eval_teachers.py \
      --cache-dir /path/to/teacher_cache
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "training"))

from backend.config import EMO_CLASSES, NORM_MEAN, NORM_STD, YUNET_MODEL_PATH  # noqa: E402
from backend.engine_fer import (  # noqa: E402
    _softmax_np,
    load_checkpoint,
    pick_device,
    predict_logits,
    preprocess_face,
)
from finetune import burst_ids  # noqa: E402
from scripts.eval_loso import largest_face, macro_f1, to_3class, webcam_frame  # noqa: E402
from shared.face_align import YuNetDetector, align_face_5pt, square_crop_face  # noqa: E402

RAF_INDEX = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happiness",
    5: "sadness",
    6: "anger",
    7: "neutral",
}

EMOTIEFF_CLASSES = [
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
]

LABEL_SYNONYMS = {
    "neutral": "neutral",
    "happy": "happiness",
    "happiness": "happiness",
    "surprise": "surprise",
    "surprised": "surprise",
    "sad": "sadness",
    "sadness": "sadness",
    "anger": "anger",
    "angry": "anger",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "scared": "fear",
}

TEACHER_SPECS = [
    {
        "name": "v4",
        "kind": "local_v4",
        "arch": "timm:tf_efficientnet_b0.ns_jft_in1k",
        "license": "project",
        "img_size": 224,
    },
    {
        "name": "hf_trpakov_vit",
        "kind": "hf",
        "repo": "trpakov/vit-face-expression",
        "arch": "vit-base",
        "license": "Apache-2.0",
        "img_size": 224,
    },
    {
        "name": "hf_dima806_vit",
        "kind": "hf",
        "repo": "dima806/facial_emotions_image_detection",
        "arch": "vit-base",
        "license": "Apache-2.0",
        "img_size": 224,
    },
    {
        "name": "hf_mo_vit",
        "kind": "hf",
        "repo": "mo-thecreator/vit-Facial-Expression-Recognition",
        "arch": "vit-base",
        "license": "Apache-2.0",
        "img_size": 224,
    },
    {
        "name": "hf_jihed_vit",
        "kind": "hf",
        "repo": "jihedjabnoun/vit-face-emotion-recognition",
        "arch": "vit-base",
        "license": "Apache-2.0",
        "img_size": 224,
    },
    {
        "name": "hf_mg_affectnet_vit",
        "kind": "hf",
        "repo": "michaelgathara/vit-face-affectnet",
        "arch": "vit-base",
        "license": "Apache-2.0",
        "img_size": 224,
    },
    {
        "name": "hf_drgm_convnextv2l",
        "kind": "hf",
        "repo": "DrGM/DrGM-ConvNeXt-V2L-Facial-Emotion-Recognition",
        "arch": "convnextv2-large",
        "license": "CC-BY-NC-4.0",
        "img_size": 224,
    },
    {
        "name": "hf_tanneru_beitl",
        "kind": "hf",
        "repo": "Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large",
        "arch": "beit-large",
        "license": "Apache-2.0",
        "img_size": 224,
        "id2label_override": {
            0: "anger",
            1: "disgust",
            2: "fear",
            3: "happiness",
            4: "neutral",
            5: "sadness",
            6: "surprise",
        },
    },
    {
        "name": "eff_b0_va_mtl",
        "kind": "emotieff_onnx",
        "url": "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx",
        "arch": "enet-b0-mtl",
        "license": "Apache-2.0",
        "img_size": 224,
    },
    {
        "name": "eff_b2_8",
        "kind": "emotieff_onnx",
        "url": "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/enet_b2_8.onnx",
        "arch": "enet-b2",
        "license": "Apache-2.0",
        "img_size": 260,
    },
]


def build_remap(id2label: dict[int | str, str]) -> list[int]:
    """Map model label indices to canonical EMO_CLASSES order."""
    canon_to_src: dict[str, int] = {}
    for k, raw_lbl in id2label.items():
        norm = LABEL_SYNONYMS.get(str(raw_lbl).strip().lower())
        if norm is not None:
            canon_to_src[norm] = int(k)
    missing = [c for c in EMO_CLASSES if c not in canon_to_src]
    if missing:
        raise ValueError(f"Missing classes in id2label {id2label}: {missing}")
    return [canon_to_src[c] for c in EMO_CLASSES]


def _align_self_crops(df: pd.DataFrame) -> tuple[list[Image.Image], list[Image.Image], list[np.ndarray]]:
    """Detect and align self-captured webcam frames with YuNet 5-pt alignment."""
    yunet = YuNetDetector(YUNET_MODEL_PATH)
    pil_224, pil_260, bgr_224 = [], [], []
    for _, r in df.iterrows():
        frame = webcam_frame(ROOT / "training" / str(r["filepath"]).replace("\\", "/"))
        dets = yunet.detect(frame)
        if dets:
            d = largest_face(dets)
            c224 = align_face_5pt(frame, d["landmarks"], d["bbox"], size=224)
            c260 = align_face_5pt(frame, d["landmarks"], d["bbox"], size=260)
        else:
            c224 = square_crop_face(frame, None, size=224)
            c260 = square_crop_face(frame, None, size=260)
        bgr_224.append(c224)
        pil_224.append(Image.fromarray(cv2.cvtColor(c224, cv2.COLOR_BGR2RGB)))
        pil_260.append(Image.fromarray(cv2.cvtColor(c260, cv2.COLOR_BGR2RGB)))
    return pil_224, pil_260, bgr_224


def _load_rafdb_test() -> tuple[list[Image.Image], list[np.ndarray], np.ndarray]:
    """Load official RAF-DB test split as RGB PIL, BGR arrays, and EMO_CLASSES indices."""
    from datasets import load_dataset

    ds = load_dataset("elipaluma/RAF-DB_Kaggle", split="test")
    pil_imgs, bgr_imgs, ys = [], [], []
    for ex in ds:
        img = ex["image"]
        if not isinstance(img, Image.Image):
            import io

            img = Image.open(io.BytesIO(img["bytes"]))
        rgb = img.convert("RGB")
        pil_imgs.append(rgb)
        bgr_imgs.append(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
        ys.append(EMO_CLASSES.index(RAF_INDEX[int(ex["label"])]))
    return pil_imgs, bgr_imgs, np.asarray(ys, dtype=np.int64)


def _eval_v4(bgr_imgs: list[np.ndarray], dev: str, batch_size: int = 32) -> tuple[np.ndarray, float]:
    ckpt = ROOT / "final_outputs" / "v4" / "best.pt"
    model, meta = load_checkpoint(str(ckpt), dev)
    sz = meta["img_size"]
    calib = meta["calibration"]
    tensors = torch.cat([preprocess_face(b, sz) for b in bgr_imgs], dim=0)
    out = []
    t0 = time.perf_counter()
    for i in range(0, len(tensors), batch_size):
        out.append(predict_logits(model, tensors[i : i + batch_size], dev, calib, use_tta=True))
    dt = (time.perf_counter() - t0) * 1000.0 / max(len(tensors), 1)
    del model
    _cleanup_torch(dev)
    return np.concatenate(out, axis=0).astype(np.float32), dt


def _cleanup_torch(dev: str) -> None:
    gc.collect()
    if dev == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif dev == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_hf_batches(
    model,
    processor,
    pil_imgs: list[Image.Image],
    remap: list[int],
    dev: str,
    batch_size: int,
    model_dtype: torch.dtype = torch.float32,
) -> tuple[np.ndarray, float]:
    out = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(pil_imgs), batch_size):
            batch = pil_imgs[i : i + batch_size]
            flips = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in batch]
            inp_o = processor(images=batch, return_tensors="pt")
            inp_f = processor(images=flips, return_tensors="pt")
            inp_o = {
                k: v.to(dev, dtype=model_dtype if v.is_floating_point() else None)
                for k, v in inp_o.items()
            }
            inp_f = {
                k: v.to(dev, dtype=model_dtype if v.is_floating_point() else None)
                for k, v in inp_f.items()
            }
            z = 0.5 * (model(**inp_o).logits.float() + model(**inp_f).logits.float())
            out.append(z[:, remap].detach().cpu().numpy())
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0 / max(len(pil_imgs), 1)
    return np.concatenate(out, axis=0).astype(np.float32), dt


def _eval_hf_teacher(
    spec: dict,
    self_pil: list[Image.Image],
    raf_pil: list[Image.Image] | None,
    pref_dev: str,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    repo = spec["repo"]
    processor = AutoImageProcessor.from_pretrained(repo)
    use_fp16 = (pref_dev in ("mps", "cuda")) and ("large" in spec["arch"])
    model_dtype = torch.float16 if use_fp16 else torch.float32
    model = AutoModelForImageClassification.from_pretrained(repo, dtype=model_dtype)
    model.eval()
    id2label = spec.get("id2label_override") or model.config.id2label
    remap = build_remap(id2label)

    # Larger models use smaller batches + fp16 on MPS/CUDA to prevent memory stalls
    bs = 16 if "large" in spec["arch"] else batch_size
    dev = pref_dev
    try:
        model.to(dev)
        z_self, dt = _run_hf_batches(model, processor, self_pil, remap, dev, bs, model_dtype)
        z_raf = _run_hf_batches(model, processor, raf_pil, remap, dev, bs, model_dtype)[0] if raf_pil is not None else None
    except Exception as e:
        if dev != "cpu":
            print(f"  [WARN] {spec['name']} failed on {dev} ({e}); falling back to cpu", flush=True)
            dev = "cpu"
            model = model.to("cpu", dtype=torch.float32)
            z_self, dt = _run_hf_batches(model, processor, self_pil, remap, "cpu", bs, torch.float32)
            z_raf = _run_hf_batches(model, processor, raf_pil, remap, "cpu", bs, torch.float32)[0] if raf_pil is not None else None
        else:
            raise
    finally:
        del model
        _cleanup_torch(pref_dev)
    return z_self, z_raf, dt


def _preprocess_emotieff_onnx(pil_imgs: list[Image.Image], size: int) -> np.ndarray:
    mean = np.asarray(NORM_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(NORM_STD, dtype=np.float32).reshape(1, 3, 1, 1)
    arr = np.stack([
        np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
        for im in pil_imgs
    ], axis=0)  # (N, H, W, 3)
    arr = np.transpose(arr, (0, 3, 1, 2))
    return (arr - mean) / std


def _run_onnx_tta(sess, pil_imgs: list[Image.Image], size: int, remap: list[int], batch_size: int = 32) -> tuple[np.ndarray, float]:
    inp_name = sess.get_inputs()[0].name
    in_shape = sess.get_inputs()[0].shape
    fixed_bs1 = isinstance(in_shape[0], int) and in_shape[0] == 1
    bs = 1 if fixed_bs1 else batch_size

    x_orig = _preprocess_emotieff_onnx(pil_imgs, size)
    x_flip = x_orig[:, :, :, ::-1].copy()
    out = []
    t0 = time.perf_counter()
    for i in range(0, len(x_orig), bs):
        zo = sess.run(None, {inp_name: x_orig[i : i + bs]})[0][:, :8]
        zf = sess.run(None, {inp_name: x_flip[i : i + bs]})[0][:, :8]
        out.append((0.5 * (zo + zf))[:, remap])
    dt = (time.perf_counter() - t0) * 1000.0 / max(len(pil_imgs), 1)
    return np.concatenate(out, axis=0).astype(np.float32), dt


def _eval_emotieff_onnx(
    spec: dict,
    self_pil: list[Image.Image],
    raf_pil: list[Image.Image] | None,
    onnx_cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    import onnxruntime as ort

    onnx_cache_dir.mkdir(parents=True, exist_ok=True)
    fname = Path(spec["url"]).name
    local_path = onnx_cache_dir / fname
    if not local_path.is_file() or local_path.stat().st_size == 0:
        print(f"  downloading {fname} …")
        urllib.request.urlretrieve(spec["url"], local_path)

    sess = ort.InferenceSession(str(local_path), providers=["CPUExecutionProvider"])
    remap = build_remap({i: c for i, c in enumerate(EMOTIEFF_CLASSES)})
    sz = int(spec["img_size"])
    z_self, dt = _run_onnx_tta(sess, self_pil, sz, remap)
    z_raf = _run_onnx_tta(sess, raf_pil, sz, remap)[0] if raf_pil is not None else None
    del sess
    gc.collect()
    return z_self, z_raf, dt


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit scalar temperature T on a calibration split (user1 only)."""
    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        p = np.clip(_softmax_np(logits / t), 1e-9, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(y)), y])))

    res = minimize_scalar(nll, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def zscore_logits(logits: np.ndarray) -> np.ndarray:
    """Zero-mean unit-std per-sample logit standardization (scale-invariant)."""
    mu = logits.mean(axis=1, keepdims=True)
    sd = np.maximum(logits.std(axis=1, keepdims=True), 1e-6)
    return (logits - mu) / sd


def _subset_metrics(probs: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    pred = probs.argmax(axis=1)
    acc = float(np.mean(pred == y))
    f1 = macro_f1(y, pred)
    y3 = np.array([to_3class(int(v)) for v in y])
    p3 = np.array([to_3class(int(v)) for v in pred])
    acc3 = float(np.mean(p3 == y3))
    return acc, f1, acc3


def _print_confusion(name: str, y: np.ndarray, pred: np.ndarray) -> None:
    print(f"\n  [Sanity] {name} 7x7 Confusion Matrix on all6 (rows=true, cols=pred):")
    header = "            " + " ".join(f"{c[:5]:>5s}" for c in EMO_CLASSES)
    print(header)
    for i, cname in enumerate(EMO_CLASSES):
        row = [int(np.sum((y == i) & (pred == j))) for j in range(len(EMO_CLASSES))]
        print(f"  {cname:>9s} " + " ".join(f"{v:5d}" for v in row))


def _print_per_class(title: str, y: np.ndarray, probs: np.ndarray) -> None:
    pred = probs.argmax(axis=1)
    print(f"\n  Per-class on {title} (n={len(y)}, acc={np.mean(pred==y):.3f}, macroF1={macro_f1(y, pred):.3f}):")
    for c, cname in enumerate(EMO_CLASSES):
        t_n = int((y == c).sum())
        p_n = int((pred == c).sum())
        rec = float(np.mean(pred[y == c] == c)) if t_n else 0.0
        ratio = p_n / max(t_n, 1)
        print(f"    {cname:>9s}: true={t_n:3d}  pred={p_n:3d} ({ratio:.2f}x)  rec={rec:.3f}")


def _bootstrap_delta(
    y: np.ndarray,
    p_base: np.ndarray,
    p_cand: np.ndarray,
    bursts: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    ub = np.unique(bursts)
    idx = {b: np.flatnonzero(bursts == b) for b in ub}
    deltas = []
    for _ in range(n_boot):
        take = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        deltas.append(macro_f1(y[take], p_cand[take]) - macro_f1(y[take], p_base[take]))
    deltas_arr = np.asarray(deltas, dtype=np.float64)
    lo, hi = np.percentile(deltas_arr, [2.5, 97.5])
    delta = macro_f1(y, p_cand) - macro_f1(y, p_base)
    return float(delta), float(lo), float(hi), float(np.mean(deltas_arr > 0))


def _load_or_run_model(
    spec: dict,
    cache_dir: Path,
    onnx_cache: Path,
    self_pil_224: list[Image.Image],
    self_pil_260: list[Image.Image],
    self_bgr_224: list[np.ndarray],
    raf_pil: list[Image.Image] | None,
    raf_bgr: list[np.ndarray] | None,
    dev: str,
    refresh: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    name = spec["name"]
    self_path = cache_dir / f"{name}_self.npy"
    raf_path = cache_dir / f"{name}_rafdb.npy"
    lat_path = cache_dir / f"{name}_lat.txt"

    need_self = refresh or not self_path.is_file()
    need_raf = (raf_pil is not None) and (refresh or not raf_path.is_file())

    if not need_self and not need_raf:
        z_self = np.load(self_path)
        z_raf = np.load(raf_path) if raf_path.is_file() and raf_pil is not None else None
        dt = float(lat_path.read_text()) if lat_path.is_file() else 0.0
        return z_self, z_raf, dt

    print(f"-> Evaluating {name} ({spec['arch']}) …")
    try:
        if spec["kind"] == "local_v4":
            z_self, dt = _eval_v4(self_bgr_224, dev)
            z_raf = _eval_v4(raf_bgr, dev)[0] if raf_bgr is not None else None
        elif spec["kind"] == "hf":
            z_self, z_raf, dt = _eval_hf_teacher(spec, self_pil_224, raf_pil, dev)
        elif spec["kind"] == "emotieff_onnx":
            s_pil = self_pil_260 if spec["img_size"] == 260 else self_pil_224
            z_self, z_raf, dt = _eval_emotieff_onnx(spec, s_pil, raf_pil, onnx_cache)
        else:
            raise ValueError(f"Unknown teacher kind: {spec['kind']}")
    except Exception as e:
        print(f"  [ERROR] Skipping {name}: {e}")
        return None, None, 0.0

    np.save(self_path, z_self)
    if z_raf is not None:
        np.save(raf_path, z_raf)
    lat_path.write_text(f"{dt:.3f}")
    return z_self, z_raf, dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "emotionlens_teachers" / "logits",
    )
    ap.add_argument(
        "--onnx-dir",
        type=Path,
        default=Path.home() / ".cache" / "emotionlens_teachers" / "onnx",
    )
    ap.add_argument("--skip-rafdb", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    dev = pick_device()
    print(f"Device: {dev} | Cache: {args.cache_dir}")

    df = pd.read_csv(ROOT / "training" / "prelabels.csv")
    df = df[
        (df["reviewed"].astype(str).str.lower() == "true")
        & (df["final_label"].isin(EMO_CLASSES))
    ].copy()
    df["burst"] = df["subject"] + "_" + burst_ids(df).astype(str)

    print("Preparing self-captured YuNet aligned crops …")
    self_pil_224, self_pil_260, self_bgr_224 = _align_self_crops(df)
    y_self = np.array([EMO_CLASSES.index(lbl) for lbl in df["final_label"]], dtype=np.int64)
    subjects = np.asarray(df["subject"].values)
    bursts = np.asarray(df["burst"].values)
    m_u5 = subjects == "user5"
    m_u1 = subjects == "user1"
    m_u15 = m_u1 | m_u5
    m_no_u5 = ~m_u5

    raf_pil, raf_bgr, y_raf = None, None, None
    if not args.skip_rafdb:
        print("Loading official RAF-DB test split …")
        raf_pil, raf_bgr, y_raf = _load_rafdb_test()
        print(f"RAF-DB test loaded: {len(y_raf)} images")

    results: dict[str, dict] = {}
    for spec in TEACHER_SPECS:
        z_self, z_raf, dt = _load_or_run_model(
            spec,
            args.cache_dir,
            args.onnx_dir,
            self_pil_224,
            self_pil_260,
            self_bgr_224,
            raf_pil,
            raf_bgr,
            dev,
            args.refresh,
        )
        if z_self is None:
            continue
        p_self = _softmax_np(z_self)
        p_raf = _softmax_np(z_raf) if z_raf is not None else None
        acc_all6 = float(np.mean(p_self.argmax(1) == y_self))
        acc_raf = float(np.mean(p_raf.argmax(1) == y_raf)) if p_raf is not None and y_raf is not None else None

        valid = acc_all6 >= 0.30 and (acc_raf is None or acc_raf >= 0.45)
        if not valid:
            print(f"  [WARN] {spec['name']} failed sanity threshold (all6={acc_all6:.3f}, raf={acc_raf})")
            _print_confusion(spec["name"], y_self, p_self.argmax(1))

        t_u1 = 1.0 if spec["name"] == "v4" else fit_temperature(z_self[m_u1], y_self[m_u1])
        results[spec["name"]] = {
            "spec": spec,
            "z_self": z_self,
            "z_raf": z_raf,
            "p_self": p_self,
            "p_raf": p_raf,
            "lat_ms": dt,
            "valid": valid,
            "T_u1": t_u1,
        }

    # ── 1. Individual Model Leaderboard ─────────────────────────────────────────
    print("\n" + "=" * 124)
    print(
        f"{'Model':21s} {'Arch':16s} {'u5 Acc/F1 (3c)':18s} {'u1 Acc/F1':13s} "
        f"{'u1+5 Acc/F1':13s} {'all6 Acc/F1':13s} {'RAF-DB Acc/F1':14s} {'T_u1':>5s} {'ms':>6s} {'Lic':11s}"
    )
    print("-" * 124)
    for name, d in results.items():
        p = d["p_self"]
        u5_a, u5_f, u5_3 = _subset_metrics(p[m_u5], y_self[m_u5])
        u1_a, u1_f, _ = _subset_metrics(p[m_u1], y_self[m_u1])
        u15_a, u15_f, _ = _subset_metrics(p[m_u15], y_self[m_u15])
        a6_a, a6_f, _ = _subset_metrics(p, y_self)
        if d["p_raf"] is not None and y_raf is not None:
            r_a, r_f, _ = _subset_metrics(d["p_raf"], y_raf)
            raf_str = f"{r_a:.3f}/{r_f:.3f}"
        else:
            raf_str = "N/A"
        tag = "" if d["valid"] else " *"
        print(
            f"{(name + tag):21s} {d['spec']['arch']:16s} "
            f"{u5_a:.3f}/{u5_f:.3f} ({u5_3:.3f}) "
            f"{u1_a:.3f}/{u1_f:.3f}   "
            f"{u15_a:.3f}/{u15_f:.3f}   "
            f"{a6_a:.3f}/{a6_f:.3f}   "
            f"{raf_str:14s} "
            f"{d['T_u1']:5.2f} {d['lat_ms']:6.2f} {d['spec']['license']:11s}"
        )

    # ── 2. Leak-free Teacher Selection (Strictly via user1 Macro-F1 / all6\u5) ──
    ext_valid = [
        name for name, d in results.items()
        if name != "v4" and d["valid"]
    ]
    # Rank external models strictly on user1 Macro-F1 (plus secondary all6\u5 check)
    ranked_u1 = sorted(
        ext_valid,
        key=lambda n: macro_f1(y_self[m_u1], results[n]["p_self"][m_u1].argmax(1)),
        reverse=True,
    )
    ranked_no_u5 = sorted(
        ext_valid,
        key=lambda n: macro_f1(y_self[m_no_u5], results[n]["p_self"][m_no_u5].argmax(1)),
        reverse=True,
    )
    print(f"\nLeak-free External Ranking on user1 (F1): {ranked_u1}")
    print(f"Leak-free External Ranking on all6\\u5 (F1): {ranked_no_u5}")

    # Pick diverse top external models ordered by user1 F1 (max 1 per coarse family)
    def _family(arch: str) -> str:
        if "vit" in arch:
            return "vit"
        if "convnext" in arch:
            return "convnext"
        if "beit" in arch:
            return "beit"
        return "enet"

    diverse_ext = []
    seen_fam = set()
    for n in ranked_u1:
        fam = _family(results[n]["spec"]["arch"])
        if fam not in seen_fam:
            diverse_ext.append(n)
            seen_fam.add(fam)

    # Helper to compute probability average, T_u1-calibrated logit avg, and z-scored logit avg
    def eval_ens(ens_name: str, members: list[str], weights: list[float] | None = None) -> list[tuple]:
        w = np.ones(len(members), dtype=np.float64) / len(members) if weights is None else np.asarray(weights, dtype=np.float64)
        w = w / w.sum()

        p_prob = sum(wi * results[m]["p_self"] for wi, m in zip(w, members))
        z_tcal = sum(wi * (results[m]["z_self"] / results[m]["T_u1"]) for wi, m in zip(w, members))
        p_tcal = _softmax_np(z_tcal)
        z_zsc = sum(wi * zscore_logits(results[m]["z_self"]) for wi, m in zip(w, members))
        p_zsc = _softmax_np(z_zsc)

        raf_ok = y_raf is not None and all(results[m]["p_raf"] is not None for m in members)
        if raf_ok:
            r_prob = sum(wi * results[m]["p_raf"] for wi, m in zip(w, members))
            r_tcal = _softmax_np(sum(wi * (results[m]["z_raf"] / results[m]["T_u1"]) for wi, m in zip(w, members)))
            r_zsc = _softmax_np(sum(wi * zscore_logits(results[m]["z_raf"]) for wi, m in zip(w, members)))
        else:
            r_prob = r_tcal = r_zsc = None

        rows = []
        for mode, ps, pr in [
            ("prob", p_prob, r_prob),
            ("Tcal_logit", p_tcal, r_tcal),
            ("zscore_logit", p_zsc, r_zsc),
        ]:
            rows.append((f"{ens_name} [{mode}]", members, ps, pr))
        return rows

    ensembles: list[tuple] = []
    if len(ranked_u1) >= 2:
        ensembles.extend(eval_ens("Ext-Top2(u1)", ranked_u1[:2]))
    if len(ranked_u1) >= 3:
        ensembles.extend(eval_ens("Ext-Top3(u1)", ranked_u1[:3]))
    if len(ranked_u1) >= 4:
        ensembles.extend(eval_ens("Ext-Top4(u1)", ranked_u1[:4]))
    if len(diverse_ext) >= 2:
        ensembles.extend(eval_ens("Ext-Diverse(u1)", diverse_ext[:3]))
    if len(ranked_no_u5) >= 3:
        ensembles.extend(eval_ens("Ext-Top3(all\\u5)", ranked_no_u5[:3]))

    if "v4" in results and ranked_u1:
        top1 = ranked_u1[0]
        ensembles.extend(eval_ens(f"v4 + {top1} (0.5/0.5)", ["v4", top1], [0.5, 0.5]))
        # Tune scalar weight w_v4 in [0.1..0.9] strictly on user1 F1
        best_w, best_u1_f1 = 0.5, -1.0
        for w_v4 in np.linspace(0.2, 0.8, 7):
            p_mix = w_v4 * results["v4"]["p_self"] + (1.0 - w_v4) * results[top1]["p_self"]
            f1_u1 = macro_f1(y_self[m_u1], p_mix[m_u1].argmax(1))
            if f1_u1 > best_u1_f1:
                best_u1_f1, best_w = f1_u1, float(w_v4)
        ensembles.extend(eval_ens(f"v4 + {top1} (u1w={best_w:.1f})", ["v4", top1], [best_w, 1.0 - best_w]))

    if "v4" in results and len(diverse_ext) >= 2:
        m_div = ["v4"] + diverse_ext[:3]
        ensembles.extend(eval_ens("v4 + DiverseExt", m_div))
    if "v4" in results and len(ranked_u1) >= 3:
        m_t3 = ["v4"] + ranked_u1[:3]
        ensembles.extend(eval_ens("v4 + Top3Ext(u1)", m_t3))

    # ── 3. Ensemble Upper-Bound Summary & Bootstrap ─────────────────────────────
    v4_p = results["v4"]["p_self"]
    print("\n" + "=" * 124)
    print(
        f"{'Ensemble':36s} {'u5 Acc/F1 (3c)':18s} {'u1 Acc/F1':13s} {'u1+5 Acc/F1':13s} "
        f"{'RAF-DB Acc/F1':14s} {'u5 ΔF1 [95% CI]':22s} {'P(>v4)':>6s}"
    )
    print("-" * 124)

    best_ext_row, best_mix_row = None, None
    best_ext_u1, best_mix_u1 = -1.0, -1.0
    for ename, members, ps, pr in ensembles:
        u5_a, u5_f, u5_3 = _subset_metrics(ps[m_u5], y_self[m_u5])
        u1_a, u1_f, _ = _subset_metrics(ps[m_u1], y_self[m_u1])
        u15_a, u15_f, _ = _subset_metrics(ps[m_u15], y_self[m_u15])
        if pr is not None and y_raf is not None:
            r_a, r_f, _ = _subset_metrics(pr, y_raf)
            raf_str = f"{r_a:.3f}/{r_f:.3f}"
        else:
            raf_str = "N/A"
        delta, lo, hi, p_gt = _bootstrap_delta(
            y_self[m_u5], v4_p[m_u5].argmax(1), ps[m_u5].argmax(1), bursts[m_u5], n_boot=args.n_boot
        )
        print(
            f"{ename:36s} {u5_a:.3f}/{u5_f:.3f} ({u5_3:.3f}) "
            f"{u1_a:.3f}/{u1_f:.3f}   {u15_a:.3f}/{u15_f:.3f}   {raf_str:14s} "
            f"{delta:+.3f} [{lo:+.3f},{hi:+.3f}] {p_gt:6.2f}"
        )
        if "v4" in members:
            if u1_f > best_mix_u1:
                best_mix_u1, best_mix_row = u1_f, (ename, members, ps, pr)
        else:
            if u1_f > best_ext_u1:
                best_ext_u1, best_ext_row = u1_f, (ename, members, ps, pr)

    print("\n" + "=" * 80)
    print("Detailed Per-Class Comparison on Unseen user5:")
    _print_per_class("v4 (baseline)", y_self[m_u5], v4_p[m_u5])
    if best_ext_row is not None:
        print(f"  [Selected on user1] Best External Ensemble: {best_ext_row[0]} -> members={best_ext_row[1]}")
        _print_per_class(best_ext_row[0], y_self[m_u5], best_ext_row[2][m_u5])
    if best_mix_row is not None:
        print(f"  [Selected on user1] Best v4+Ext Ensemble:   {best_mix_row[0]} -> members={best_mix_row[1]}")
        _print_per_class(best_mix_row[0], y_self[m_u5], best_mix_row[2][m_u5])
        d15, lo15, hi15, p15 = _bootstrap_delta(
            y_self[m_u15], v4_p[m_u15].argmax(1), best_mix_row[2][m_u15].argmax(1), bursts[m_u15], n_boot=args.n_boot
        )
        print(f"\n  [u1+u5 Burst Bootstrap] v4 -> {best_mix_row[0]}: ΔmacroF1={d15:+.3f} 95%CI=[{lo15:+.3f},{hi15:+.3f}] P(>v4)={p15:.2f}")


if __name__ == "__main__":
    main()
