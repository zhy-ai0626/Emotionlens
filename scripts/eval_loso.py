"""Evaluate checkpoints or LOSO models on all self-captured subjects.

Matches the exact serving preprocessing, crop/alignment rule, and calibration:
  * yunet_align5_224 -> YuNetDetector + align_face_5pt
  * facenet_margin20_224 / fixed_margin20 -> MTCNN + crop_rect (falls back to
    YuNet bbox if facenet-pytorch is not installed in the current environment)

Usage:
  python scripts/eval_loso.py --ckpts final_outputs/v2/best.pt
  python scripts/eval_loso.py --compare final_outputs/v2/best.pt final_outputs/v3/best.pt
  python scripts/eval_loso.py --loso-dir /path/to/loso --reference final_outputs/v4/best.pt \
      --json final_outputs/loso_v4/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "training"))

from backend.config import (  # noqa: E402
    CROP_RULE_YUNET_ALIGN,
    EMO_CLASSES,
    MIN_FACE_PX,
    UNCERTAIN_CONF_THRESH,
    WEBCAM_TEMPERATURE,
    YUNET_MODEL_PATH,
)
from backend.engine_fer import (  # noqa: E402
    crop_rect,
    load_checkpoint,
    pick_device,
    predict_batch,
    preprocess_face,
)
from finetune import burst_ids  # noqa: E402
from shared.face_align import YuNetDetector, align_face_5pt, load_mtcnn, square_crop_face  # noqa: E402

POS_SET = {"happiness", "surprise"}
NEU_SET = {"neutral"}


def to_3class(idx: int) -> int:
    name = EMO_CLASSES[idx]
    if name in POS_SET:
        return 0
    if name in NEU_SET:
        return 1
    return 2


def webcam_frame(path: Path) -> np.ndarray:
    """The photo as the app would receive it. capture.py saves full camera frames
    as frame_NNNN.jpg since 2026-12: those are only scaled like the browser does
    (short side at most 480, captureSize in frontend/js/camera.js). The older
    photos are face crops and are placed in an empty frame."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if is_full_frame(path):
        h, w = img.shape[:2]
        s = min(1.0, 480 / min(h, w))
        return cv2.resize(img, (round(w * s), round(h * s)))
    frame = np.full((480, 640, 3), 200, np.uint8)
    h, w = img.shape[:2]
    s = min(320 / h, 320 / w)
    f = cv2.resize(img, (int(w * s), int(h * s)))
    frame[80:80 + f.shape[0], 160:160 + f.shape[1]] = f
    return frame


def is_full_frame(path) -> bool:
    return Path(path).name.startswith("frame_")


def mtcnn_face(boxes, probs, path) -> list[float]:
    """The participant's box. In a full frame the largest face, as for YuNet: a
    sharper face in the background may score higher. The old face crops keep the
    most confident box, which the published v1 and v2 numbers were made with."""
    boxes = np.asarray(boxes)
    if is_full_frame(path):
        return boxes[int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))].tolist()
    return boxes[int(np.argmax(probs))].tolist()


def largest_face(dets: list[dict]) -> dict | None:
    """The participant, not somebody in the background (same rule as face_crop.py)."""
    return max(dets, key=lambda d: d["bbox"][2] * d["bbox"][3]) if dets else None


def macro_f1(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    f1 = []
    for c in range(len(EMO_CLASSES)):
        sup = int((y == c).sum())
        if sup == 0:
            continue
        tp = int(((y == c) & (p == c)).sum())
        pred_n = int((p == c).sum())
        prec = tp / pred_n if pred_n else 0.0
        rec = tp / sup
        f1.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1)) if f1 else 0.0


def ece_np(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if np.any(m):
            total += float(np.mean(m)) * abs(float(np.mean(conf[m])) - float(np.mean(acc[m])))
    return total


def _needs_mtcnn(ckpts: list[Path]) -> bool:
    return any(load_checkpoint(str(c), "cpu")[1]["crop_rule"] != CROP_RULE_YUNET_ALIGN for c in ckpts)


def _prepare_samples(df: pd.DataFrame, use_mtcnn: bool = True) -> list[dict]:
    yunet = YuNetDetector(YUNET_MODEL_PATH) if Path(YUNET_MODEL_PATH).is_file() else None
    mtcnn = None
    if use_mtcnn:
        try:
            mtcnn = load_mtcnn(keep_all=True, post_process=False, device="cpu", min_face_size=MIN_FACE_PX)
        except ImportError:
            print("facenet-pytorch missing: v1/v2-style models get YuNet boxes, a slight handicap")

    samples = []
    for _, r in df.iterrows():
        frame = webcam_frame(ROOT / "training" / str(r["filepath"]).replace("\\", "/"))
        y_det = yunet.detect(frame) if yunet is not None else []
        m_box = None
        if mtcnn is not None:
            boxes, probs = mtcnn.detect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if boxes is not None:
                m_box = mtcnn_face(boxes, probs, r["filepath"])
        samples.append({
            "subject": r["subject"],
            "burst": r["burst"],
            "y": EMO_CLASSES.index(r["final_label"]),
            "frame": frame,
            "yunet": largest_face(y_det),
            "mtcnn_box": m_box,
        })
    return samples


def _eval_ckpt_on_samples(ckpt_path: Path, samples: list[dict], dev: str, tta: bool) -> tuple[np.ndarray, dict]:
    model, meta = load_checkpoint(str(ckpt_path), dev)
    rule = meta["crop_rule"]
    sz = meta["img_size"]
    probs_out = []
    for s in samples:
        frame = s["frame"]
        H, W = frame.shape[:2]
        if rule == CROP_RULE_YUNET_ALIGN:
            if s["yunet"] is not None:
                crop = align_face_5pt(frame, s["yunet"]["landmarks"], s["yunet"]["bbox"], size=sz)
            else:
                crop = square_crop_face(frame, None, size=sz)
        else:
            box = s["mtcnn_box"]
            if box is None and s["yunet"] is not None:
                bx, by, bw, bh = s["yunet"]["bbox"]
                box = [bx, by, bx + bw, by + bh]
            if box is not None:
                x1, y1, x2, y2 = crop_rect(box, W, H, rule)
                crop = frame[y1:y2, x1:x2]
            else:
                crop = square_crop_face(frame, None, size=sz)
        p = predict_batch(model, preprocess_face(crop, sz), dev, meta["calibration"], use_tta=tta)[0]
        probs_out.append(p)
    return np.asarray(probs_out, dtype=np.float64), meta


def _print_summary(title: str, y: np.ndarray, probs: np.ndarray, subjects: np.ndarray):
    pred = probs.argmax(axis=1)
    y3 = np.array([to_3class(int(v)) for v in y])
    p3 = np.array([to_3class(int(v)) for v in pred])

    print(f"\n=== {title} ===")
    print(f"Pooled (n={len(y)}): acc={np.mean(pred == y):.3f}  macroF1={macro_f1(y, pred):.3f}  "
          f"3-class_acc={np.mean(p3 == y3):.3f}  ECE={ece_np(probs, y):.4f}")

    for s in sorted(np.unique(subjects)):
        m = subjects == s
        print(f"  {s:8s} (n={int(m.sum()):3d}): acc={np.mean(pred[m] == y[m]):.3f}  "
              f"macroF1={macro_f1(y[m], pred[m]):.3f}  "
              f"3cls={np.mean(p3[m] == y3[m]):.3f}")

    print("  Per-class recall & pred/true ratio:")
    for c, name in enumerate(EMO_CLASSES):
        t_n = int((y == c).sum())
        p_n = int((pred == c).sum())
        rec = float(np.mean(pred[y == c] == c)) if t_n else 0.0
        ratio = p_n / max(t_n, 1)
        flag = "  [!bias]" if (ratio > 1.5 or (t_n > 0 and rec < 0.25)) else ""
        print(f"    {name:>10s}: true={t_n:3d}  pred={p_n:3d} ({ratio:.2f}x)  rec={rec:.3f}{flag}")


def _bootstrap_compare(y: np.ndarray, p_old: np.ndarray, p_new: np.ndarray,
                       bursts: np.ndarray, subjects: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    print("\n=== Burst-level Bootstrap Comparison (old -> new) ===")
    print(f"{'subset':14s} {'n':>4s} {'bursts':>6s}  {'acc old->new':>14s}  {'F1 old->new':>14s}  {'ΔmacroF1 95% CI':>18s}  P(new>old)")
    subsets = [(s, subjects == s) for s in sorted(np.unique(subjects))] + [("ALL_SUBJECTS", np.ones(len(y), bool))]
    for name, mask in subsets:
        yy, po, pn, bb = y[mask], p_old[mask], p_new[mask], bursts[mask]
        ub = np.unique(bb)
        idx = {b: np.flatnonzero(bb == b) for b in ub}
        deltas = []
        for _ in range(n_boot):
            take = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
            deltas.append(macro_f1(yy[take], pn[take]) - macro_f1(yy[take], po[take]))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        print(f"{name:14s} {int(mask.sum()):4d} {len(ub):6d}  "
              f"{np.mean(po == yy):.3f}->{np.mean(pn == yy):.3f}   "
              f"{macro_f1(yy, po):.3f}->{macro_f1(yy, pn):.3f}   "
              f"[{lo:+.3f}, {hi:+.3f}]   {np.mean(np.array(deltas) > 0):.2f}")


def check_fold(ckpt_path: Path, subject: str) -> dict:
    """The fold model must not have seen `subject`, directly or via a teacher."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    split = ck.get("self_subjects")
    if not split:
        raise ValueError(f"{ckpt_path} does not record who it was trained on")
    if split["test"] != [subject] or subject in split["train"] + split["val"]:
        raise ValueError(f"{ckpt_path} is not a fold for {subject}: {split}")
    if ck.get("teachers"):
        raise ValueError(f"{ckpt_path} was distilled from {ck['teachers']}, which may know {subject}")
    if not ck.get("calibration"):
        raise ValueError(f"{ckpt_path} is unfinished (no calibration yet)")
    return split


def burst_ci(y: np.ndarray, pred: np.ndarray, bursts: np.ndarray, metric, n_boot=2000, seed=42) -> list[float]:
    """95% interval of one person's score, resampling bursts: the frames of a
    burst are near copies, so they are not independent observations."""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(bursts == b) for b in np.unique(bursts)]
    vals = []
    for _ in range(n_boot):
        take = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        vals.append(metric(y[take], pred[take]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def subject_metrics(y: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(1)
    y3, p3 = (np.array([to_3class(int(v)) for v in a]) for a in (y, pred))
    top = np.bincount(y, minlength=len(EMO_CLASSES)).argmax()
    return {
        "n": int(len(y)), "classes": int(len(np.unique(y))),
        "acc": float(np.mean(pred == y)), "macro_f1": macro_f1(y, pred),
        "acc_3class": float(np.mean(p3 == y3)),
        # > 0: too sure of itself. Unlike ECE this is not inflated by small samples.
        "overconfidence": float(probs.max(1).mean() - np.mean(pred == y)),
        "majority_acc": float(np.mean(y == top)),
        "recall": {EMO_CLASSES[c]: float(np.mean(pred[y == c] == c)) for c in np.unique(y)},
    }


def mean_sd_ci(values) -> dict:
    """Mean, sample SD and t-based 95% CI with people as the unit."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n < 2:
        return {"mean": float(v.mean()), "sd": None, "ci95": None, "n": n}
    t975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
            8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
            15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
            22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
            29: 2.045}.get(n - 1, 2.04)
    half = t975 * v.std(ddof=1) / np.sqrt(n)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "ci95": [float(v.mean() - half), float(v.mean() + half)], "n": n}


def paired(rows: dict, people: list[str], diff) -> dict:
    """Mean over people of a per-person difference, and how many went up."""
    d = {s: float(diff(rows[s])) for s in people}
    return {**mean_sd_ci(list(d.values())), "improved": sum(v > 0 for v in d.values()), "per_person": d}


def soften(probs: np.ndarray, t: float) -> np.ndarray:
    """The app's extra webcam temperature, applied to probabilities."""
    z = np.log(np.clip(probs, 1e-12, 1.0)) / t
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_webcam_t(y: np.ndarray, probs: np.ndarray, subjects: np.ndarray, people=None) -> float:
    """Extra temperature with the lowest log loss, every person counting once."""
    grid = np.arange(0.5, 5.01, 0.05)
    people = np.unique(subjects) if people is None else people

    def loss(t):
        q = np.clip(soften(probs, t)[np.arange(len(y)), y], 1e-12, 1.0)
        return np.mean([-np.log(q[subjects == s]).mean() for s in people])
    return round(float(min(grid, key=loss)), 2)


def confidence_report(y: np.ndarray, probs: np.ndarray, subjects: np.ndarray, t_app: float) -> dict:
    """How far the shown confidence is from the hit rate, per person, for the raw
    models, for the app's temperature, and for one fitted on the other people."""
    people = [str(s) for s in np.unique(subjects)]
    ok = probs.argmax(1) == y

    def gap(t_of):
        return {s: float((soften(probs[subjects == s], t_of(s)).max(1) - ok[subjects == s]).mean()) for s in people}
    out = {"best_t": fit_webcam_t(y, probs, subjects), "app_t": t_app,
           "gap_raw": gap(lambda s: 1.0), "gap_app": gap(lambda s: t_app)}
    if len(people) > 1:
        others = {s: fit_webcam_t(y, probs, subjects, [p for p in people if p != s]) for s in people}
        out["gap_fitted_on_the_others"] = gap(others.get)
    # Do readings the app calls "Uncertain" deserve it? People count equally.
    w = np.array([1.0 / np.sum(subjects == s) for s in subjects]) / len(people)
    low = soften(probs, t_app).max(1) < UNCERTAIN_CONF_THRESH
    out["uncertain"] = {"below": UNCERTAIN_CONF_THRESH, "share": float(w[low].sum()),
                        "acc_below": float(np.average(ok[low], weights=w[low])) if low.any() else None,
                        "acc_above": float(np.average(ok[~low], weights=w[~low])) if (~low).any() else None}
    return out


def reference_roles(ckpt: dict, people: list[str], locked: dict) -> dict[str, str]:
    """train, val or test: what each person was to the reference model. Newer
    checkpoints say so themselves, older ones had the locked split. Anybody in
    neither was recorded later: unseen."""
    split = ckpt.get("self_subjects")
    role = {s: name for name, who in split.items() for s in who} if split else locked
    return {s: role.get(s, "unseen") for s in people}


def _run_loso(loso_dir: Path, samples, y, subjects, bursts, dev, tta, reference: Path | None) -> dict:
    people = sorted(np.unique(subjects))
    found = [s for s in people if (loso_dir / f"fold_{s}" / "history.json").is_file()]
    missing = [s for s in people if s not in found]
    if not found:
        raise FileNotFoundError(f"no finished folds in {loso_dir}")
    probs = np.full((len(samples), len(EMO_CLASSES)), np.nan)
    ref = _eval_ckpt_on_samples(reference, samples, dev, tta)[0] if reference else None
    rows = {}
    for s in found:
        path = loso_dir / f"fold_{s}" / "best.pt"
        split = check_fold(path, s)
        m = subjects == s
        probs[m] = _eval_ckpt_on_samples(path, [samples[i] for i in np.flatnonzero(m)], dev, tta)[0]
        pred = probs[m].argmax(1)
        h = json.loads((path.parent / "history.json").read_text())
        r = rows[s] = {
            **subject_metrics(y[m], probs[m]),
            "n_bursts": int(len(np.unique(bursts[m]))),
            "acc_ci95_bursts": burst_ci(y[m], pred, bursts[m], lambda a, b: float(np.mean(a == b))),
            "macro_f1_ci95_bursts": burst_ci(y[m], pred, bursts[m], macro_f1),
            "val": split["val"], "train": split["train"],
            "n_self_train": int(np.isin(subjects, split["train"]).sum()), "best_epoch": h["best_epoch"],
        }
        # Before and after our training, both measured by train.py on the same crops.
        zero = (h.get("zero_shot_test") or {}).get("self")
        if zero:
            t = h["test"]["self"]
            r["training_pipeline"] = {k: {"public_weights": zero[k], "trained": t[k]} for k in ("acc", "macro_f1")}
        if ref is not None:
            q = subject_metrics(y[m], ref[m])
            r["reference"] = {k: q[k] for k in ("acc", "macro_f1", "acc_3class")}

    done = np.isin(subjects, found)
    _print_summary(f"LOSO {loso_dir.parent.name}: every person tested by a model that never saw them",
                   y[done], probs[done], subjects[done])
    print("\nPer person, 95% interval over bursts")
    for s, r in rows.items():
        a, f = r["acc_ci95_bursts"], r["macro_f1_ci95_bursts"]
        print(f"  {s}: {r['n']} frames in {r['n_bursts']} bursts, {r['classes']} emotions | "
              f"acc {r['acc']:.3f} [{a[0]:.2f}, {a[1]:.2f}] (always the commonest: {r['majority_acc']:.3f}) | "
              f"macroF1 {r['macro_f1']:.3f} [{f[0]:.2f}, {f[1]:.2f}] | overconfidence {r['overconfidence']:+.3f}")

    summary = {k: mean_sd_ci([r[k] for r in rows.values()])
               for k in ("acc", "macro_f1", "acc_3class", "majority_acc", "overconfidence")}
    full = [s for s in found if rows[s]["classes"] == len(EMO_CLASSES)]
    if 0 < len(full) < len(found):
        summary["macro_f1_people_with_all_emotions"] = mean_sd_ci([rows[s]["macro_f1"] for s in full])
    diffs = {}
    if all("training_pipeline" in r for r in rows.values()):
        for k in ("acc", "macro_f1"):
            diffs[f"{k}: our training minus public weights"] = paired(
                rows, found, lambda r: r["training_pipeline"][k]["trained"] - r["training_pipeline"][k]["public_weights"])
    if ref is not None:
        # Only its training people were memorised.
        locked = json.loads((ROOT / "training" / "self_subject_split.json").read_text())
        ckpt = torch.load(reference, map_location="cpu", weights_only=True)
        for s, role in reference_roles(ckpt, found, locked).items():
            rows[s]["reference"]["role"] = role
        for name in ("train", "val", "test", "unseen"):
            who = [s for s in found if rows[s]["reference"]["role"] == name]
            if who:
                for k in ("acc", "macro_f1"):
                    diffs[f"{k}: unseen minus reference, its {name} people"] = paired(
                        rows, who, lambda r: r[k] - r["reference"][k])

    def show(k, v, extra=""):
        spread = "" if v["sd"] is None else f" ± {v['sd']:.3f} SD, 95% CI [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
        print(f"  {k:48s} {v['mean']:+.3f}{spread}{extra}")
    print(f"\nMean over {len(rows)} people (each person counts once)")
    for k, v in summary.items():
        show(k, v)
    if diffs:
        print("Differences within the same person")
        for k, v in diffs.items():
            show(k, v, f"  ({v['improved']} of {v['n']} up)")
    conf = confidence_report(y[done], probs[done], subjects[done], WEBCAM_TEMPERATURE)
    print(f"Extra webcam temperature: best {conf['best_t']}, the app uses {conf['app_t']}. Confidence minus hit rate:")
    for k in ("gap_raw", "gap_app", "gap_fitted_on_the_others"):
        if k in conf:
            v = list(conf[k].values())
            print(f"  {k:26s} mean {np.mean(v):+.3f}, mean size {np.abs(v).mean():.3f} | "
                  + " ".join(f"{s} {g:+.2f}" for s, g in conf[k].items()))
    print(f"  'Uncertain' in the app: {conf['uncertain']}")
    few = [f"{s} ({r['classes']})" for s, r in rows.items() if r["classes"] < len(EMO_CLASSES)]
    if few:
        print(f"  note: macro-F1 covers fewer emotions for {', '.join(few)}")
    if missing:
        print(f"  !! INCOMPLETE: no finished fold for {', '.join(missing)}")
    return {"run": loso_dir.parent.name, "missing_folds": missing, "subjects": rows,
            "mean_over_people": summary, "paired_differences": diffs, "confidence": conf,
            "pooled": {**subject_metrics(y[done], probs[done]), "ece": ece_np(probs[done], y[done])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", type=Path, default=[])
    ap.add_argument("--compare", nargs=2, type=Path, default=None, metavar=("OLD", "NEW"))
    ap.add_argument("--loso-dir", type=Path, default=None)
    ap.add_argument("--reference", type=Path, default=None,
                    help="with --loso-dir: a checkpoint with the locked split, e.g. v4; the gap on the "
                         "four people it trained on shows how much their scores flatter it")
    ap.add_argument("--json", type=Path, default=None, help="with --loso-dir: write the summary here")
    ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "training" / "prelabels.csv")
    df = df[(df["reviewed"].astype(str).str.lower() == "true") & (df["final_label"].isin(EMO_CLASSES))].copy()
    df["burst"] = df["subject"] + "_" + burst_ids(df).astype(str)

    plain = [*args.ckpts, *(args.compare or []), *([args.reference] if args.reference else [])]
    samples = _prepare_samples(df, use_mtcnn=_needs_mtcnn(plain))
    y = np.array([s["y"] for s in samples])
    subjects = np.array([s["subject"] for s in samples])
    bursts = np.array([s["burst"] for s in samples])
    dev = pick_device()
    print(f"Prepared {len(samples)} frames across {len(np.unique(subjects))} subjects, {len(np.unique(bursts))} bursts (device={dev}, TTA={args.tta})")

    if args.loso_dir is not None:
        res = _run_loso(args.loso_dir, samples, y, subjects, bursts, dev, args.tta, args.reference)
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(res, indent=2))
            print(f"saved {args.json}")

    for ck in args.ckpts:
        probs, meta = _eval_ckpt_on_samples(ck, samples, dev, args.tta)
        _print_summary(f"{ck} [{meta['backbone']}, {meta['crop_rule']}, T={meta['calibration']['temperature']}]",
                       y, probs, subjects)

    if args.compare is not None:
        old_ck, new_ck = args.compare
        p_old, m_old = _eval_ckpt_on_samples(old_ck, samples, dev, args.tta)
        p_new, m_new = _eval_ckpt_on_samples(new_ck, samples, dev, args.tta)
        _print_summary(f"OLD: {old_ck} [{m_old['crop_rule']}]", y, p_old, subjects)
        _print_summary(f"NEW: {new_ck} [{m_new['crop_rule']}]", y, p_new, subjects)
        _bootstrap_compare(y, p_old.argmax(1), p_new.argmax(1), bursts, subjects, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
