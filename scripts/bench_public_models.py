"""Run public face-emotion models on the self-captured photos (GPU, e.g. Colab).

    python scripts/bench_public_models.py --out DIR [--root DIR] [--tier small|large] [--only NAME ...]

Writes one .npz per model to DIR: probabilities in EMO order, one row per photo
of DIR/meta.csv, for up to three crops (views):
    align  the app's own five-point aligned face, 224 px and up
    box    plain square crop around the face
    gray   the same crop in grayscale (FER2013 is grayscale)
Finished models are skipped, so an interrupted run can simply be repeated.
Nothing is tuned here: one fixed prompt, one fixed preprocessing per view.
"large" runs everything that is still missing, including the 27B and 31B models.

Needs the photos (training/raw, not in git), so it only runs for people who have
them. Extra packages: transformers accelerate onnxruntime pyarrow (bitsandbytes
is installed on demand for the 4-bit models). The Colab notebook is
training/training/colab_bench_public.ipynb; scripts/compare_public_models.py
turns the results into final_outputs/public_models/.

Weights come from Hugging Face as safetensors, without remote code, and from the
EmotiEffLib repository as ONNX.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                help="the repository, or the unpacked training bundle on Colab")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--tier", default="small", choices=("small", "large", "test"))
ap.add_argument("--only", nargs="*", help="run just these models, whatever their tier")
ap.add_argument("--limit", type=int, default=0, help="photos per person, for a quick try")
ap.add_argument("--raf", type=int, default=1, help="0 skips the RAF-DB reference")
a = ap.parse_args()
ROOT, OUT = a.root, a.out
OUT.mkdir(parents=True, exist_ok=True)
# The bundle keeps prelabels.csv and raw/ at its top level, the repository in training/.
DATA = ROOT if (ROOT / "prelabels.csv").is_file() else ROOT / "training"
sys.path.insert(0, str(ROOT))
from shared.face_align import YuNetDetector, align_face_5pt, square_crop_face  # noqa: E402

EMO = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear"]
SYN = {"happy": "happiness", "surprised": "surprise", "sad": "sadness", "angry": "anger",
       "disgusted": "disgust", "disguist": "disgust", "fearful": "fear"}
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
HALF = torch.float16 if DEV == "cuda" else torch.float32

# ---------------------------------------------------------------- photos


def frame_of(p):                      # same as scripts/eval_loso.py webcam_frame
    img = cv2.imread(str(p))
    assert img is not None, p
    if Path(p).name.startswith("frame_"):        # full camera frame, see webcam_frame
        s = min(1.0, 480 / min(img.shape[:2]))
        return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)))
    fr = np.full((480, 640, 3), 200, np.uint8)
    h, w = img.shape[:2]
    s = min(320 / h, 320 / w)
    f = cv2.resize(img, (int(w * s), int(h * s)))
    fr[80:80 + f.shape[0], 160:160 + f.shape[1]] = f
    return fr


def load_views(size):
    df = pd.read_csv(DATA / "prelabels.csv")
    df = df[(df["reviewed"].astype(str).str.lower() == "true") & df["final_label"].isin(EMO)].reset_index(drop=True)
    if a.limit:
        df = df.groupby("subject").head(a.limit).reset_index(drop=True)
    df[["filepath", "subject", "final_label"]].to_csv(OUT / "meta.csv", index=False)
    det = YuNetDetector(str(ROOT / "backend/assets/face_detection_yunet.onnx"))
    v = {"align": [], "box": []}
    miss = 0
    for fp in df["filepath"]:
        fr = frame_of(DATA / fp.replace("\\", "/"))
        d = det.detect(fr)
        if d:
            d = max(d, key=lambda f: f["bbox"][2] * f["bbox"][3])
            c = align_face_5pt(fr, d["landmarks"], d["bbox"], size=size)
            b = square_crop_face(fr, d["bbox"], size=size)
        else:
            miss += 1
            c = b = square_crop_face(fr, None, size=size)
        for k, x in (("align", c), ("box", b)):
            v[k].append(Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)))
    v["gray"] = [im.convert("L").convert("RGB") for im in v["box"]]   # FER2013 is grayscale
    print(f"{len(df)} photos at {size}px, {miss} without a detected face", flush=True)
    return v


_raf = None


def raf():                            # public reference: official RAF-DB test split
    global _raf
    if _raf is None:
        from huggingface_hub import HfApi, hf_hub_download
        R = "elipaluma/RAF-DB_Kaggle"
        fs = [f for f in HfApi().list_repo_files(R, repo_type="dataset") if f.endswith(".parquet") and "test" in f]
        assert fs
        d = pd.concat([pd.read_parquet(hf_hub_download(R, f, repo_type="dataset")) for f in fs], ignore_index=True)
        order = {1: "surprise", 2: "fear", 3: "disgust", 4: "happiness", 5: "sadness", 6: "anger", 7: "neutral"}
        if a.limit:
            d = d.sample(60, random_state=0)
        else:
            assert len(d) == 3068, len(d)
        _raf = [Image.open(io.BytesIO(x["bytes"])).convert("RGB") for x in d["image"]], np.array([EMO.index(order[int(l)]) for l in d["label"]])
    return _raf


def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def remap(labels):
    m = {}
    for i, l in enumerate(labels):
        l = l.strip().lower()
        m[SYN.get(l, l)] = i
    return [m[e] for e in EMO]        # contempt, if any, is dropped and the rest renormalised


def flip(ims): return [i.transpose(Image.FLIP_LEFT_RIGHT) for i in ims]


VIEWS = {}


def views(size):
    if size not in VIEWS:
        VIEWS[size] = load_views(size)
    return VIEWS[size]

# ---------------------------------------------------------------- runners: return {view: probs}


def run_hf(spec):
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    try:
        proc = AutoImageProcessor.from_pretrained(spec["id"], revision=spec["rev"])
    except ValueError:                # old "...FeatureExtractor" names, dropped in transformers 5
        from transformers import BeitImageProcessor, ViTImageProcessor
        proc = (BeitImageProcessor if "beit" in spec["name"] else ViTImageProcessor).from_pretrained(spec["id"], revision=spec["rev"])
    model = AutoModelForImageClassification.from_pretrained(spec["id"], revision=spec["rev"], use_safetensors=True, dtype=HALF).to(DEV).eval()
    idx = remap(spec.get("labels") or [model.config.id2label[i] for i in range(model.config.num_labels)])
    @torch.no_grad()
    def go(ims):
        z = []
        for i in range(0, len(ims), 32):
            b = ims[i:i + 32]
            z.append(sum(model(pixel_values=proc(images=x, return_tensors="pt")["pixel_values"].to(DEV, HALF)).logits.float() for x in (b, flip(b))).cpu().numpy() / 2)
        return softmax(np.concatenate(z)[:, idx])
    out = {k: go(x) for k, x in views(224).items()}
    if a.raf:
        out["raf"] = go(raf()[0])
    return out


def run_onnx(spec):
    import onnxruntime as ort
    f = Path("/tmp") / Path(spec["id"]).name if DEV == "cuda" else OUT / Path(spec["id"]).name
    if not f.exists():
        urllib.request.urlretrieve(spec["id"], f)
    s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
    n = s.get_inputs()[0].name
    idx, sz = remap(spec["labels"]), spec["size"]
    mean, sd = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
    def go(ims):
        z = []
        for im in ims:
            x = ((np.asarray(im.resize((sz, sz), Image.BILINEAR), np.float32) / 255 - mean) / sd).transpose(2, 0, 1)[None]
            z.append((s.run(None, {n: x})[0] + s.run(None, {n: x[..., ::-1].copy()})[0])[0] / 2)
        return softmax(np.stack(z)[:, idx])
    out = {k: go(x) for k, x in views(224 if sz == 224 else 260).items()}
    if a.raf:
        out["raf"] = go(raf()[0])
    return out


WORDS = {"neutral": ["neutral", "calm, expressionless"], "happiness": ["happy", "smiling, joyful"], "surprise": ["surprised", "astonished"],
         "sadness": ["sad", "sorrowful"], "anger": ["angry", "furious"], "disgust": ["disgusted", "repulsed"], "fear": ["fearful", "scared"]}
TPL = ["a photo of a {} face.", "a close-up photo of a person with a {} facial expression.", "a person who looks {}."]


def run_clip(spec):
    from transformers import AutoModel, AutoProcessor
    proc = AutoProcessor.from_pretrained(spec["id"], revision=spec["rev"])
    model = AutoModel.from_pretrained(spec["id"], revision=spec["rev"], use_safetensors=True, dtype=HALF).to(DEV).eval()
    def unit(x): return torch.nn.functional.normalize((x if torch.is_tensor(x) else x.pooler_output).float(), dim=-1)
    with torch.no_grad():
        T = []
        for e in EMO:
            tx = [t.format(w) for w in WORDS[e] for t in TPL]
            kw = dict(padding="max_length", max_length=64) if "siglip" in spec["id"] else dict(padding=True)
            T.append(unit(unit(model.get_text_features(**{k: v for k, v in proc(text=tx, return_tensors="pt", **kw).to(DEV).items() if k in ("input_ids", "attention_mask")})).mean(0)))
        T = torch.stack(T)
        scale = model.logit_scale.exp().float()
        def go(ims):
            F = []
            for i in range(0, len(ims), 32):
                b = ims[i:i + 32]
                F.append(unit(sum(unit(model.get_image_features(pixel_values=proc(images=x, return_tensors="pt")["pixel_values"].to(DEV, HALF))) for x in (b, flip(b)))))
            F = torch.cat(F)
            return softmax((scale * F @ T.T).cpu().numpy()), F.cpu().numpy().astype(np.float16)
        out = {}
        for k, x in views(spec["size"]).items():
            out[k], out["feat_" + k] = go(x)
        if a.raf:
            out["raf"], out["feat_raf"] = go(raf()[0])
    return out


ASK = "Look at the person's face in this photo. Which facial expression are they showing?\n{}\nAnswer with the letter only."


def run_vlm(spec):
    kw, small = {}, DEV == "cuda" and torch.cuda.get_device_properties(0).total_memory < 60e9
    if spec["tier"] == "large" and small:      # 27B/31B on a 24 GB card: 4-bit language model, full-precision vision part
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes"], check=True)
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["lm_head", "visual", "vision_tower", "embed_vision", "multi_modal_projector"])
        spec["bs"] = 8
        spec["quant"] = "nf4"
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(spec["id"], revision=spec["rev"])
    model = AutoModelForImageTextToText.from_pretrained(spec["id"], revision=spec["rev"], use_safetensors=True, dtype=torch.bfloat16 if DEV == "cuda" else torch.float32, device_map=DEV, **kw).eval()
    while True:
        try:
            return ask_all(spec, proc, model)
        except torch.OutOfMemoryError:
            if spec["bs"] == 1:
                raise
            spec["bs"] = max(1, spec["bs"] // 4)
            print("  out of memory, batch", spec["bs"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def ask_all(spec, proc, model):
    tok = proc.tokenizer
    tok.padding_side = "left"
    L = "ABCDEFG"
    ids = [tok.encode(c, add_special_tokens=False) for c in L]
    assert all(len(i) == 1 for i in ids), ids
    ids = torch.tensor([i[0] for i in ids])
    out = {}
    mass = []
    for k in ("align", "box"):
        ims = views(384)[k]
        P = np.zeros((len(ims), 7))
        t0 = time.time()
        for s in range(7):            # every emotion sits once behind every letter: no letter bias
            opt = [EMO[(j + s) % 7] for j in range(7)]
            q = ASK.format("\n".join(f"{c}. {o}" for c, o in zip(L, opt)))
            for i in range(0, len(ims), spec["bs"]):
                m = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": q}]}] for im in ims[i:i + spec["bs"]]]
                x = proc.apply_chat_template(m, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False).to(DEV)
                x = {n: v.to(model.dtype) if v.is_floating_point() else v for n, v in x.items()}
                with torch.no_grad():
                    p = model(**x, logits_to_keep=1).logits[:, -1].float().softmax(-1)[:, ids.to(DEV)].cpu().numpy()
                mass.append(p.sum(1))
                p = p / p.sum(1, keepdims=True)
                for j in range(7):
                    P[i:i + len(p), (j + s) % 7] += p[:, j] / 7
            if s == 0:
                print(f"  {k}: {time.time() - t0:.0f}s per option order, letter mass {np.concatenate(mass).mean():.3f}", flush=True)
        out[k] = P
    out["letter_mass"] = np.concatenate(mass)
    return out


A7 = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
A8 = ["anger", "contempt"] + A7[1:]
RAF7 = ["surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"]
EFF = "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/"


def hf(name, repo, **kw):
    return dict(name=name, id=repo, run=run_hf, tier="small", **kw)


def eff(name, file, size, labels):
    return dict(name=name, id=EFF + file, run=run_onnx, tier="small", size=size, labels=labels)


MODELS = [
    # trained on emotions
    eff("emotieff_b0_mtl", "enet_b0_8_va_mtl.onnx", 224, A8),
    eff("emotieff_b2_8", "enet_b2_8.onnx", 260, A8),
    eff("emotieff_b2_7", "enet_b2_7.onnx", 260, A7),
    eff("emotieff_mobilevit", "mobilevit_va_mtl.onnx", 224, A8),
    hf("vit_trpakov", "trpakov/vit-face-expression"),
    hf("vit_dima806", "dima806/facial_emotions_image_detection"),
    hf("vit_mo", "mo-thecreator/vit-Facial-Expression-Recognition"),
    hf("vit_jihed", "jihedjabnoun/vit-face-emotion-recognition"),
    hf("vit_mg_affectnet", "michaelgathara/vit-face-affectnet"),
    hf("vit_hardlyhumans", "HardlyHumans/Facial-expression-detection"),
    hf("vit_carlosleao_raf", "carlosleao/RAFDB-Facial-Expression-Recognition"),
    hf("vit_christopherli", "ChristopherLi/vit-fer2013-emotion"),
    hf("vit_abhilash", "abhilash88/face-emotion-detection", labels=["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]),
    hf("beit_3una_affectnet", "3una/finetuned-AffectNet"),
    # Not ranked: no class order fits this one. RAF-DB's order gives 87% on RAF-DB but
    # 21% on our photos (gray crop), the alphabetical one 38% and 50%.
    hf("beitL_tanneru", "Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large", labels=RAF7),
    hf("convnextB_tanganke", "tanganke/convnext-base-224_fer2013_sgd_batch-size-64_lr-0.01_steps-4000"),
    hf("convnextv2L_drgm", "DrGM/DrGM-ConvNeXt-V2L-Facial-Emotion-Recognition"),
    # never trained on emotions: compared with a text description of each one
    dict(name="clip_L14", id="openai/clip-vit-large-patch14", run=run_clip, tier="small", size=224),
    dict(name="siglip2_so400m", id="google/siglip2-so400m-patch14-384", run=run_clip, tier="small", size=384),
    # vision-language models: asked one multiple-choice question per photo
    dict(name="qwen3.5_4b", id="Qwen/Qwen3.5-4B", run=run_vlm, tier="small", bs=32),
    dict(name="qwen3.5_9b", id="Qwen/Qwen3.5-9B", run=run_vlm, tier="small", bs=16),
    dict(name="qwen3.8_27b", id="Qwen/Qwen3.8-27B", run=run_vlm, tier="large", bs=32),
    dict(name="gemma4_31b", id="google/gemma-4-31B-it", run=run_vlm, tier="large", bs=32),
    dict(name="test_vlm", id="Qwen/Qwen3.5-0.8B", run=run_vlm, tier="test", bs=8),
]

y = None
log = open(OUT / f"log_{a.tier}.txt", "a")
def say(*s): print(*s, flush=True); print(*s, file=log, flush=True)


say("device", torch.cuda.get_device_name() if DEV == "cuda" else DEV, "torch", torch.__version__)
failed = []
# "large" = everything still missing (one GPU session at a time on Colab Pro), classifiers first
want = {"large": ("small", "large")}.get(a.tier, (a.tier,))
for m in MODELS:
    if (m["name"] not in a.only) if a.only else m["tier"] not in want:
        continue
    f = OUT / (m["name"] + ".npz")
    if f.exists():
        say("skip", m["name"])
        continue
    t = time.time()
    try:
        m["rev"] = None
        if not m["id"].startswith("http"):
            from huggingface_hub import HfApi
            m["rev"] = HfApi().model_info(m["id"]).sha
        r = m["run"](m)
        y = np.array([EMO.index(l) for l in pd.read_csv(OUT / "meta.csv")["final_label"]])
        u = pd.read_csv(OUT / "meta.csv")["subject"].values
        for k, v in r.items():
            assert np.isfinite(v).all(), k
        if "raf" in r:
            r["raf_y"] = raf()[1]
        r["info"] = json.dumps(dict(id=m["id"], rev=m["rev"], sec=round(time.time() - t), device=torch.cuda.get_device_name() if DEV == "cuda" else DEV, quant=m.get("quant")))
        tmp = f.with_name("tmp_" + f.name)
        np.savez_compressed(tmp, **r)
        tmp.replace(f)
        s = " ".join(f"{k}: u1 {np.mean(r[k].argmax(1)[u == 'user1'] == y[u == 'user1']):.3f} all {np.mean(r[k].argmax(1) == y):.3f} |" for k in ("align", "box", "gray") if k in r)
        say(f"DONE {m['name']} {time.time() - t:.0f}s {s}", f"raf {np.mean(r['raf'].argmax(1) == r['raf_y']):.3f}" if "raf" in r else "", f"letters {r['letter_mass'].mean():.3f}" if "letter_mass" in r else "")
    except Exception as e:
        failed.append(m["name"])
        say("FAILED", m["name"], repr(e)[:500])
        traceback.print_exc()
    gc.collect()
    torch.cuda.empty_cache() if DEV == "cuda" else None
say("ALL FINISHED", a.tier, "failed:", failed)
