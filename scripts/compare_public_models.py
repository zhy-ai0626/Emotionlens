"""Public face-emotion models against our own, on the self-captured photos.

    python scripts/compare_public_models.py                 # tables from the stored predictions
    python scripts/compare_public_models.py --write         # the same, and update summary.json
    python scripts/compare_public_models.py --collect DIR --loso-dir DIR   # rebuild the predictions

The first two need neither the photos nor any weights: every model's
probabilities are stored in final_outputs/public_models/predictions.npz, for the
photos, labels and capture bursts in photos.csv next to it. That list is a
snapshot: photos added to training/prelabels.csv later do not change a finished
comparison. --collect takes a new snapshot; it needs the photos, our weights, one
LOSO fold per person and the .npz files of scripts/bench_public_models.py.

How to read the numbers
  * user1 is the person of interest, the other five check that a model does not
    just happen to suit user1.
  * v3 to v7 were trained on user2, 3, 4 and 6 and selected with user1's help.
    Only LOSO is scored on people it never saw, so only LOSO is comparable with
    the public models over all six.
  * Whatever could be tuned (which crop, which models to combine, an emotion
    bias) is chosen on the five OTHER people, never on the person scored. One
    link remains where LOSO is combined or corrected: the five others' LOSO
    models had the scored person among their training people.
  * Intervals for one person resample capture bursts, because the photos of a
    burst are nearly identical. Over the six people a t interval is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "training" / "training")]

from backend.config import EMO_CLASSES, NEUTRAL_CALIB_MIN_SAMPLES  # noqa: E402
from backend.engine_fer import NeutralCalibrator, pick_device  # noqa: E402
from eval_loso import (  # noqa: E402
    _eval_ckpt_on_samples,
    _prepare_samples,
    check_fold,
    macro_f1,
    mean_sd_ci,
)
from finetune import burst_ids  # noqa: E402

OUT = ROOT / "final_outputs" / "public_models"
OWN = ("v1", "v2", "v3", "v4", "v5_b0", "v5_b2", "v6_dinov2", "v7_kd")
VIEWS = ("align", "box", "gray")
FOCUS, UNSEEN = "user1", ("user1", "user5")      # user5: never used by v3 to v7
# Its class order fits RAF-DB or our photos, never both (see bench_public_models.py).
NOT_RANKED = {"beitL_tanneru": "no class order fits both RAF-DB and our photos"}
RAF_ORDER = ["surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"]
ABC_ORDER = sorted(RAF_ORDER)
N_CLS = len(EMO_CLASSES)


# ── data ────────────────────────────────────────────────────────
SNAPSHOT_COLUMNS = ["filepath", "subject", "final_label", "burst", "held_out"]


def load_photos() -> pd.DataFrame:
    """The photos of the stored comparison. held_out: not used to fine-tune the
    personalized model of that person."""
    df = pd.read_csv(OUT / "photos.csv")
    df["y"] = df["final_label"].map(EMO_CLASSES.index)
    return df


def reviewed_photos() -> pd.DataFrame:
    """What training/prelabels.csv holds today."""
    df = pd.read_csv(ROOT / "training" / "prelabels.csv")
    df = df[(df["reviewed"].astype(str).str.lower() == "true") & df["final_label"].isin(EMO_CLASSES)]
    return df.reset_index(drop=True)


def new_snapshot() -> pd.DataFrame:
    """Today's photos. Unchanged photos keep the bursts of the stored comparison."""
    df = reviewed_photos()
    old = load_photos() if (OUT / "photos.csv").is_file() else pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    df["burst"] = old["burst"] if fingerprint(df) == fingerprint(old) else burst_ids(df)
    before, held = set(old.loc[old["held_out"].astype(bool), "filepath"]), set()
    for s in df["subject"].unique():
        # finetune.py records its split since 2026-12; older models used the one in the snapshot.
        path = ROOT / "final_outputs" / "v7_kd" / f"personalized_{s}.pt"
        files = torch.load(path, map_location="cpu", weights_only=True).get("ft_eval_files")
        if files is None and s not in set(old["subject"]):
            raise SystemExit(f"{path} does not record which photos it was tested on: run finetune.py again")
        held |= before & set(df.loc[df["subject"] == s, "filepath"]) if files is None else set(files)
    df["held_out"] = df["filepath"].isin(held)
    df["y"] = df["final_label"].map(EMO_CLASSES.index)
    return df


def fingerprint(df: pd.DataFrame) -> str:
    """Predictions are only valid for these photos, in this order, with these labels."""
    return hashlib.sha256("\n".join(df["filepath"] + "," + df["final_label"]).encode()).hexdigest()


def collect(public: Path, loso: Path, df: pd.DataFrame) -> dict:
    """Score our own models the way the app does and add the public models' results."""
    meta = pd.read_csv(public / "meta.csv")
    if fingerprint(meta) != fingerprint(df):
        raise SystemExit(f"{public}/meta.csv lists other photos or labels than training/prelabels.csv")
    people, subjects = sorted(df["subject"].unique()), df["subject"].to_numpy()
    samples, dev = _prepare_samples(df), pick_device()
    final = ROOT / "final_outputs"
    out, info = {}, {}

    def score(path, rows=None):
        chosen = samples if rows is None else [samples[i] for i in rows]
        return _eval_ckpt_on_samples(path, chosen, dev, True)[0]

    for v in OWN:
        out[f"own/{v}"] = score(final / "best.pt" if v == "v1" else final / v / "best.pt")
        print("scored", v, flush=True)
    for key, path in (("loso", lambda s: loso / f"fold_{s}" / "best.pt"),
                      ("personalized", lambda s: final / "v7_kd" / f"personalized_{s}.pt")):
        q = np.full((len(df), N_CLS), np.nan)
        for s in people:                          # everybody by their own fold / their own model
            rows = np.flatnonzero(subjects == s)
            if key == "loso":
                check_fold(path(s), s)            # refuses a model that has seen this person
            q[rows] = score(path(s), rows)
        out[f"own/{key}"] = q
        print("scored", key, flush=True)
    for f in sorted(public.glob("*.npz")):
        if f.name.startswith("tmp_"):
            continue
        with np.load(f) as z:                     # leaves out the image features of CLIP and SigLIP2
            for v in VIEWS:
                if v in z:
                    out[f"public/{f.stem}/{v}"] = z[v]
            info[f.stem] = json.loads(str(z["info"]))
            if "raf" in z:
                info[f.stem]["raf_db_acc"] = round(float(np.mean(z["raf"].argmax(1) == z["raf_y"])), 4)
                if f.stem in NOT_RANKED:
                    p = z["raf"][:, [EMO_CLASSES.index(RAF_ORDER[ABC_ORDER.index(e)]) for e in EMO_CLASSES]]
                    info[f.stem]["raf_db_acc_alphabetical"] = round(float(np.mean(p.argmax(1) == z["raf_y"])), 4)
    out = {k: v.astype(np.float32) for k, v in out.items()}
    assert all(v.shape == (len(df), N_CLS) and np.isfinite(v).all() for v in out.values())
    df[SNAPSHOT_COLUMNS].to_csv(OUT / "photos.csv", index=False, lineterminator="\n")
    np.savez_compressed(OUT / "predictions.npz", photos=fingerprint(df), info=json.dumps(info), **out)
    return out


# ── statistics ──────────────────────────────────────────────────
def confusion(y, pred, bursts) -> np.ndarray:
    """One confusion matrix per burst, (bursts, true, predicted)."""
    _, g = np.unique(bursts, return_inverse=True)
    c = np.zeros((g.max() + 1, N_CLS, N_CLS))
    np.add.at(c, (g, y, pred), 1)
    return c


def scores(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(accuracy, macro-F1 over the emotions that occur) of (..., true, predicted) counts."""
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    true, pred = c.sum(-1), c.sum(-2)
    f1 = 2 * tp / np.maximum(true + pred, 1)
    return tp.sum(-1) / c.sum((-2, -1)), (f1 * (true > 0)).sum(-1) / (true > 0).sum(-1)


def resample(c: np.ndarray, n_boot: int, seed: int = 42):
    """The same draws for every model, so that differences are paired."""
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(c), len(c)), minlength=len(c)) for _ in range(n_boot)])
    return scores(np.einsum("bg,gtp->btp", w, c))


def ci95(v) -> list[float]:
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def auc(pos, neg) -> float:
    d = np.asarray(pos)[:, None] - np.asarray(neg)[None]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def logp(p):
    # float64: the optimiser below differentiates numerically, float32 is too coarse for that
    return np.log(np.clip(np.asarray(p, np.float64), 1e-6, 1.0))


def balanced_weights(y, groups) -> np.ndarray:
    """Every person counts the same, and within a person every emotion."""
    w = np.zeros(len(y))
    for g in np.unique(groups):
        for c in np.unique(y[groups == g]):
            m = (groups == g) & (y == c)
            w[m] = 1.0 / m.sum()
    return w / w.sum()


def fit_offsets(z, y, w, l2, temperature=False):
    """Seven offsets on the log-probabilities (and optionally a temperature) with the
    lowest weighted log loss. Emotions without an example keep an offset of 0."""
    from scipy.optimize import minimize
    seen = np.isin(np.arange(N_CLS), y)

    def apply(t, q):
        return (np.exp(t[0]) * q if temperature else q) + t[1:] * seen

    def loss(t):
        q = apply(t, z)
        q = q - q.max(1, keepdims=True)
        q = q - np.log(np.exp(q).sum(1, keepdims=True))
        return -(w * q[np.arange(len(y)), y]).sum() + l2 * (t[1:] ** 2).sum() + (l2 * t[0] ** 2)

    t = minimize(loss, np.zeros(N_CLS + 1), method="L-BFGS-B",
                 options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 2000}).x
    return lambda q: apply(t, q)


def gain_over(gain: dict, people: list[str]) -> dict:
    v = [gain[s] for s in people]
    r = {**mean_sd_ci(v), "better": sum(x > 0 for x in v), "people": list(people)}
    if len(v) < 3:                                # an interval over two people says nothing
        r.update(sd=None, ci95=None)
    return r


# ── comparison ──────────────────────────────────────────────────
class Comparison:
    def __init__(self, df: pd.DataFrame, pred: dict, info: dict, n_boot: int = 2000):
        self.y, self.who, self.burst = (df[k].to_numpy() for k in ("y", "subject", "burst"))
        self.people = [str(s) for s in np.unique(self.who)]
        self.info, self.n_boot = info, n_boot
        self.own = {k[4:]: v for k, v in pred.items() if k.startswith("own/") and k != "own/personalized"}
        self.personalized = pred["own/personalized"]
        self.views: dict = {}
        for k, v in pred.items():
            if k.startswith("public/"):
                _, name, view = k.split("/")
                self.views.setdefault(name, {})[view] = v
        self.view_f1 = {n: {v: {s: self.f1(p, s) for s in self.people} for v, p in views.items()}
                        for n, views in self.views.items()}
        self.public, self.view_used = {}, {}
        for name, views in self.views.items():
            used = self.view_used[name] = {s: self.best_view(name, s) for s in self.people}
            self.public[name] = np.stack([views[used[s]][i] for i, s in enumerate(self.who)])
        self.ranked = [n for n in self.public if n not in NOT_RANKED]

    def f1(self, p, s) -> float:
        m = self.who == s
        return macro_f1(self.y[m], p[m].argmax(1))

    def acc(self, p, s) -> float:
        m = self.who == s
        return float(np.mean(p[m].argmax(1) == self.y[m]))

    def others(self, s) -> list[str]:
        return [t for t in self.people if t != s]

    def others_f1(self, name, view, s) -> float:
        return float(np.mean([self.view_f1[name][view][t] for t in self.others(s)]))

    def best_view(self, name, s) -> str:
        """The crop that works best for the five others."""
        return max(self.views[name], key=lambda v: self.others_f1(name, v, s))

    def boot(self, p, s=FOCUS):
        m = self.who == s
        return resample(confusion(self.y[m], p[m].argmax(1), self.burst[m]), self.n_boot)

    def row(self, p) -> dict:
        m = self.who == FOCUS
        pred, y = p[m].argmax(1), self.y[m]
        b = self.boot(p)
        return {"user1": {"acc": self.acc(p, FOCUS), "acc_ci95": ci95(b[0]),
                          "macro_f1": self.f1(p, FOCUS), "macro_f1_ci95": ci95(b[1]),
                          "says_neutral": float(np.mean(pred == 0)),
                          "acc_non_neutral": float(np.mean((pred == y)[y > 0])),
                          "recall": {EMO_CLASSES[c]: float(np.mean(pred[y == c] == c)) for c in np.unique(y)}},
                "acc_per_person": {s: self.acc(p, s) for s in self.people},
                "macro_f1_per_person": {s: self.f1(p, s) for s in self.people},
                "mean_acc": float(np.mean([self.acc(p, s) for s in self.people])),
                "mean_macro_f1": float(np.mean([self.f1(p, s) for s in self.people]))}

    def minus(self, p, ref, s=FOCUS) -> dict:
        (a1, f1), (a0, f0) = self.boot(p, s), self.boot(ref, s)
        return {"acc": self.acc(p, s) - self.acc(ref, s), "acc_ci95": ci95(a1 - a0),
                "macro_f1": self.f1(p, s) - self.f1(ref, s), "macro_f1_ci95": ci95(f1 - f0)}

    def over_people(self, p, ref) -> dict:
        out = {}
        for k, fn in (("acc", self.acc), ("macro_f1", self.f1)):
            d = [fn(p, s) - fn(ref, s) for s in self.people]
            out[k] = {**mean_sd_ci(d), "better": sum(x > 0 for x in d)}
        return out

    # ── ideas that need no training ──
    # `member(s)` gives log-probabilities for everybody with all choices made for
    # person s, so that the five others are treated exactly as s will be.
    def only(self, name):
        return lambda s: logp(self.views[name][self.best_view(name, s)])

    def with_best_public(self, k):
        """LOSO and the k public models that work best for the five others, equal say
        for LOSO and for the public models together."""
        def member(s):
            best = sorted(self.ranked, key=lambda n: -self.others_f1(n, self.best_view(n, s), s))[:k]
            z = sum(self.only(n)(s) for n in best) + k * logp(self.own["loso"])
            return z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True)
        return member

    def per_person(self, member, debias=False):
        """Everybody scored with their own choices; debias adds a temperature and
        emotion offsets fitted on the five others."""
        out = np.zeros((len(self.y), N_CLS))
        for s in self.people:
            z, me = member(s), self.who == s
            if debias:
                w = balanced_weights(self.y[~me], self.who[~me])
                z = fit_offsets(z[~me], self.y[~me], w, 0.02, temperature=True)(z)
            out[me] = z[me]
        return out

    def enrol(self, p, s, k, l2, trials=40, seed=0) -> dict:
        """The person first shows k bursts of each emotion; those set seven offsets,
        everything else they showed is the test. Averaged over random choices."""
        rng, z, me, rows = np.random.default_rng(seed), logp(p), self.who == s, []
        for _ in range(trials):
            shown, enrolled = np.zeros(len(self.y), bool), 0
            for c in np.unique(self.y[me]):
                g = np.unique(self.burst[me & (self.y == c)])
                if len(g) > k:                    # too few bursts: not enrolled, stays in the test
                    shown |= me & np.isin(self.burst, rng.choice(g, k, replace=False))
                    enrolled += 1
            test = me & ~shown
            fix = fit_offsets(z[shown], self.y[shown], balanced_weights(self.y[shown], self.who[shown]), l2)
            y, before, after = self.y[test], z[test].argmax(1), fix(z[test]).argmax(1)
            rows.append((macro_f1(y, before), macro_f1(y, after), np.mean(y == before), np.mean(y == after), shown.sum()))
        names = ("macro_f1_before", "macro_f1_after", "acc_before", "acc_after", "photos_shown")
        return {**dict(zip(names, map(float, np.mean(rows, 0)))),
                "emotions_enrolled": enrolled, "emotions": int(len(np.unique(self.y[me])))}

    def neutral_calibration(self, p, s) -> dict:
        """The app's resting-face calibration, with each neutral burst in turn that
        is long enough for the app."""
        z, me, rows = logp(p), self.who == s, []
        for g in np.unique(self.burst[me & (self.y == 0)]):
            cal = me & (self.burst == g)
            test = me & ~cal
            if cal.sum() < NEUTRAL_CALIB_MIN_SAMPLES or not (self.y[test] == 0).any():
                continue
            c = NeutralCalibrator()
            c._samples = list(z[cal])
            c._finish()
            y, before, after = self.y[test], z[test].argmax(1), (z[test] - c.offset).argmax(1)
            rows.append((macro_f1(y, after) - macro_f1(y, before), np.mean(y == after) - np.mean(y == before)))
        d = np.mean(rows, 0) if rows else (None, None)
        return {"macro_f1": d[0], "acc": d[1], "bursts": len(rows)}

    def personalization(self, df, s) -> dict:
        """v7 fine-tuned on the person, on the captures it did not train on."""
        held = (self.who == s) & df["held_out"].to_numpy(dtype=bool)
        y, v7 = self.y[held], self.own["v7_kd"]
        b = [resample(confusion(y, p[held].argmax(1), self.burst[held]), self.n_boot) for p in (self.personalized, v7)]
        return {"photos": int(held.sum()), "bursts": int(len(np.unique(self.burst[held]))),
                **{name: {"acc": float(np.mean(p[held].argmax(1) == y)), "macro_f1": macro_f1(y, p[held].argmax(1))}
                   for name, p in (("personalized", self.personalized), ("v7_kd", v7))},
                "macro_f1_gain_ci95": ci95(b[0][1] - b[1][1])}

    def summary(self, df: pd.DataFrame) -> dict:
        me, y, loso, v7 = self.who == FOCUS, self.y, self.own["loso"], self.own["v7_kd"]
        out = {
            "photos": {s: {"n": int((self.who == s).sum()), "bursts": int(len(np.unique(self.burst[self.who == s]))),
                           "always_neutral_acc": float(np.mean(y[self.who == s] == 0))} for s in self.people},
            "own": {n: self.row(p) for n, p in self.own.items()},
            "public": {n: {**self.info[n], "crop_for_user1": self.view_used[n][FOCUS], **self.row(self.public[n]),
                           "user1_macro_f1_per_crop": {v: self.f1(p, FOCUS) for v, p in self.views[n].items()},
                           "user1_minus_v7": self.minus(self.public[n], v7),
                           "user1_minus_loso": self.minus(self.public[n], loso),
                           "six_people_minus_loso": self.over_people(self.public[n], loso)} for n in self.ranked},
            "not_ranked": {n: {**self.info[n], "why": NOT_RANKED[n]} for n in self.public if n in NOT_RANKED},
        }
        mix = {n: sum(logp(self.own[v]) for v in n.split("+")) for n in ("v4+v6_dinov2", "v6_dinov2+v7_kd", "v2+v6_dinov2+v7_kd")}
        out["instead_of_v7"] = {n: {s: {"acc": self.acc(p, s), "macro_f1": self.f1(p, s), "minus_v7": self.minus(p, v7, s)}
                                    for s in UNSEEN} for n, p in {**self.own, **mix}.items() if n not in ("v7_kd", "loso")}
        members = {"loso": lambda s: logp(loso), **{f"loso+top{k}": self.with_best_public(k) for k in (1, 2, 3, 5)}}
        tries = {n: self.per_person(m) for n, m in members.items() if n != "loso"}
        members.update({n: self.only(n) for n in self.ranked})
        tries.update({f"{n}, bias corrected": self.per_person(m, debias=True) for n, m in members.items()})
        out["without_training"] = {
            n: {"mean_macro_f1": float(np.mean([self.f1(p, s) for s in self.people])),
                "six_people_minus_loso": self.over_people(p, loso)["macro_f1"],
                **{s: {"macro_f1": self.f1(p, s), "minus_v7": self.minus(p, v7, s)} for s in UNSEEN}} for n, p in tries.items()}
        out["emotion_vs_neutral_auc_user1"] = {
            n: {EMO_CLASSES[c]: auc(*[(logp(p)[:, c] - logp(p)[:, 0])[me & (y == k)] for k in (c, 0)]) for c in range(3, N_CLS)}
            for n, p in self.own.items() if n in ("v6_dinov2", "v7_kd", "loso")}
        enrol = {}
        for k, l2 in ((1, .05), (1, .2), (2, .05)):
            for name, p, people in (("loso", loso, self.people), ("v7_kd", v7, UNSEEN)):
                per = {s: self.enrol(p, s, k, l2) for s in people}
                gain = {s: r["macro_f1_after"] - r["macro_f1_before"] for s, r in per.items()}
                # Some people have too few bursts to show every emotion and still leave one to test.
                full = [s for s in people if per[s]["emotions_enrolled"] == per[s]["emotions"]]
                enrol[f"{name}, {k} burst(s) per emotion, l2 {l2}"] = {
                    "everybody": gain_over(gain, people), "all_emotions_enrolled": gain_over(gain, full), "per_person": per}
        out["enrolment"] = enrol
        out["neutral_calibration"] = {n: {s: self.neutral_calibration(p, s) for s in people}
                                      for n, p, people in (("loso", loso, self.people), ("v7_kd", v7, UNSEEN))}
        out["personalization"] = {s: self.personalization(df, s) for s in UNSEEN}
        return out


def pm(ci) -> str:
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""


def show(r: dict) -> None:
    def table(title, rows):
        print(f"\n{title}\n{'':21s} user1: acc  macro-F1 [95%]       neutral | six people: acc  macro-F1")
        for n, q in sorted(rows.items(), key=lambda t: -t[1]["user1"]["macro_f1"]):
            u = q["user1"]
            print(f"{n:21s}       {u['acc']:.3f}  {u['macro_f1']:.3f} [{u['macro_f1_ci95'][0]:.2f}, {u['macro_f1_ci95'][1]:.2f}]"
                  f"  says it {u['says_neutral']:.0%} |            {q['mean_acc']:.3f}  {q['mean_macro_f1']:.3f}")
    table("Our models (all but loso know user2, 3, 4 and 6)", r["own"])
    table("Public models (nobody here is known to them)", r["public"])
    print("not ranked:", {n: q["why"] for n, q in r["not_ranked"].items()})
    print("\nuser1 macro-F1 minus v7 [95%], and the six-person mean minus LOSO [95%]")
    for n, q in r["public"].items():
        a, b = q["user1_minus_v7"], q["six_people_minus_loso"]["macro_f1"]
        print(f"  {n:21s} {a['macro_f1']:+.3f} {pm(a['macro_f1_ci95'])} | "
              f"{b['mean']:+.3f} {pm(b['ci95'])}, {b['better']} of {b['n']} better")
    print("\nInstead of v7, on the two people v3 to v7 were not trained on (macro-F1 minus v7 [95%])")
    for n, q in r["instead_of_v7"].items():
        print(f"  {n:21s} " + " | ".join(
            f"{s} {d['macro_f1']:.3f} {d['minus_v7']['macro_f1']:+.3f} {pm(d['minus_v7']['macro_f1_ci95'])}" for s, d in q.items()))
    print("\nWithout training: six-person macro-F1 (LOSO alone {:.3f})".format(r["own"]["loso"]["mean_macro_f1"]))
    for n, q in sorted(r["without_training"].items(), key=lambda t: -t[1]["mean_macro_f1"]):
        d = q["six_people_minus_loso"]
        print(f"  {n:36s} {q['mean_macro_f1']:.3f}, minus LOSO {pm(d['ci95'])}, {d['better']} of {d['n']} better | minus v7: "
              + ", ".join(f"{s} {q[s]['minus_v7']['macro_f1']:+.3f} {pm(q[s]['minus_v7']['macro_f1_ci95'])}" for s in UNSEEN))
    print("\nThe person shows a few expressions first (macro-F1 gain on the rest)")
    for n, q in r["enrolment"].items():
        print(f"  {n:42s} " + " | ".join(f"{label}: {g['mean']:+.3f} {pm(g['ci95'])}, {g['better']} of {g['n']} better" for label, g in (
            ("everybody", q["everybody"]), ("with every emotion enrolled", q["all_emotions_enrolled"]))))
    print("\nNeutral calibration, macro-F1 change")
    for n, q in r["neutral_calibration"].items():
        print(f"  {n:10s} " + " | ".join(
            f"{s} {d['macro_f1']:+.3f}" if d["bursts"] else f"{s} -" for s, d in q.items()))
    print("\nTelling an emotion from neutral on user1 (AUC, 0.5 = chance)")
    for n, q in r["emotion_vs_neutral_auc_user1"].items():
        print(f"  {n:10s} " + " | ".join(f"{e} {v:.2f}" for e, v in q.items()))
    print()
    for s, q in r["personalization"].items():
        print(f"Personalized v7 on {s}'s {q['photos']} held-out photos: acc {q['v7_kd']['acc']:.3f} -> {q['personalized']['acc']:.3f}, "
              f"macro-F1 {q['v7_kd']['macro_f1']:.3f} -> {q['personalized']['macro_f1']:.3f}, gain {pm(q['macro_f1_gain_ci95'])}")


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return round(float(x), 6) if isinstance(x, (float, np.floating)) else x


def load_predictions(df: pd.DataFrame) -> tuple[dict, dict]:
    with np.load(OUT / "predictions.npz") as z:
        if str(z["photos"]) != fingerprint(df):
            raise SystemExit(f"{OUT}/photos.csv is not the list the predictions were made for: "
                             f"restore it from git or run --collect again")
        return {k: z[k] for k in z.files if "/" in k}, json.loads(str(z["info"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--collect", type=Path, metavar="DIR", help="results of bench_public_models.py")
    ap.add_argument("--loso-dir", type=Path, help="with --collect: folder with one fold_userN per person")
    ap.add_argument("--write", action="store_true", help="update final_outputs/public_models/summary.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    if args.collect:
        if not args.loso_dir:
            ap.error("--collect needs --loso-dir")
        OUT.mkdir(parents=True, exist_ok=True)
        collect(args.collect, args.loso_dir, new_snapshot())
    df = load_photos()
    today = reviewed_photos()
    if fingerprint(today) != fingerprint(df):
        print(f"note: this compares the {len(df)} photos of photos.csv; training/prelabels.csv now has {len(today)}")
    pred, info = load_predictions(df)
    r = rounded(Comparison(df, pred, info, args.n_boot).summary(df))
    show(r)
    if args.write or args.collect:
        (OUT / "summary.json").write_text(json.dumps(r, indent=1) + "\n")
        print("\nwrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
