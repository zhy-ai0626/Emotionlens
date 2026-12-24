**English** · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md)

<div align="center">

# EmotionLens

**Real-time facial expression recognition in the browser: one emotion model, several applications**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-vanilla%20ES%20modules-F7DF1E?logo=javascript&logoColor=black)

</div>

AIT202 *Methods and Applications of Deep Learning* · Group 10 final project.

One EfficientNet-B0 emotion model, several applications ("lenses") on top of it. The browser streams webcam frames to a local FastAPI server; every face is detected, classified into 7 emotions, tracked across frames and shown live with per-person and group readouts.

Classes: neutral · happiness · surprise · sadness · anger · disgust · fear.

## What you can do

| Where | View | What it shows | Backend lens |
|---|---|---|---|
| Main navigation | **Live analysis** | Face reticles, reading for one person or the group average, 7 emotion channels, room timeline with dominant-emotion switches | m3 |
| Main navigation | **Session record** | Start / Stop a recording, then a verdict (positive / neutral / negative share, satisfaction). Switch between *One person* and *Everyone* | m1 / m6 |
| More tools menu | Speech coach | Timed practice (10 s – 3 min), then metrics and tips (AI tips if an LLM key is configured, otherwise rule-based) | m4 |
| More tools menu | Code Red | Alert when anger, disgust or fear spikes or stays high on any face | m2 |
| More tools menu | Mimic game | Copy the target expression before the time runs out | m5 |
| More tools menu | Model compare | Generic vs personalized model on the same face | m7 |
| Toolbar and settings | Model, neutral baseline, performance, sharing | Pick the model (locked while a session records), correct one person's resting face, see frames per second and round-trip time | — |

Click a face to follow that person; click empty space to go back to the group. A link such as `http://localhost:8000/#session` opens a view directly.

## Quick start

Requirements: a webcam; Python 3.10 or 3.11; Chrome, Edge or Safari. An NVIDIA GPU or Apple Silicon (MPS) is recommended. CPU speed varies by device.

```bash
conda create -n emotion-demo python=3.11 -y
conda activate emotion-demo
# PyTorch: pick the build for your machine. NVIDIA: CUDA 12.8 (RTX 50 cards need 12.8 or newer)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**Model weights** (`*.pt`): the repository contains only the old v1 weights (`final_outputs/*.pt`). The v7 weights the app uses by default (`final_outputs/v7_kd/*.pt`, ≈ 16 MB each) are not in git — copy that folder from the group's shared drive. Without it the app falls back to v2 (`final_outputs/v2/`, also not in git), then to v1.

```bash
python main.py
```

The browser opens <http://localhost:8000>. Select **Start camera** and allow camera access. Stop with Ctrl+C.

| Option | Effect |
|---|---|
| `--port 8000` | Port to serve on |
| `--no-browser` | Don't open the browser |
| `--share` | Also open a public `localtunnel` link (needs Node.js / `npx`). **The link has no login** — anyone who has it can use the app, so turn it on only while you need it |
| `EMO_DEVICE=cpu` | Force the classifier device (default order: cuda → mps → cpu) |
| `EMO_MODEL=user3` | Default model for new connections (default `best`) |
| `EMO_CPU_THREADS=1` | PyTorch CPU threads for the server. macOS defaults to one unless OMP_NUM_THREADS is set |
| `EMO_LOG_LEVEL=DEBUG` | More backend logging (stderr) |

Speech coach AI tips: set `EMO_LLM_API_KEY`, and put `base_url` and `model` (an OpenAI-compatible chat endpoint) in `config.local.json` in the project root. This file is git-ignored.

Privacy: frames are analysed in memory and never written to disk.

## Models and accuracy

| Model selector | File |
|---|---|
| General v7 — default (EfficientNet-B0, distilled from v4 and v6) | `final_outputs/v7_kd/best.pt` |
| Personalized user1 … user6 | `final_outputs/v7_kd/personalized_user*.pt` (fine-tuned from v7 for one person) |
| General v2 (ResNet-18), v4, v6 (DINOv2, slower) — optional, for comparison | `final_outputs/v2/`, `v4/`, `v6_dinov2/` |
| General v1 — old, for comparison | `final_outputs/best.pt` |

General v7, test sets (from `final_outputs/v7_kd/history.json`; v2 in brackets):

| Test set | Accuracy | Macro-F1 | Images |
|---|---|---|---|
| RAF-DB official test | 87.6% (83.1%) | 0.80 (0.76) | 3068 |
| FER+ official test | 82.7% (82.0%) | 0.70 (0.69) | 3536 |
| Own webcam data, held-out person (user5) | 51.8% (40.0%) | 0.49 (0.35) | 110 |
| … same, grouped as positive / neutral / negative | 53.6% (62.7%) | — | 110 |

How to read these numbers:

- On public photo datasets the model is solid; on a **new person in front of our webcam it is much weaker**. Sadness and disgust were never recognised there (0 of 15 each). With only 110 test images the 52% has a 95% interval of about 43–61%.
- **Somebody new: 49–64% in our small test, 56% on average.** Leave-one-subject-out over our 6 people (v4 recipe, each person tested by a model that never saw them): accuracy 56.4% ± 4.8 (SD; 95% CI of the mean 51–61%), macro-F1 0.47 ± 0.07 (95% CI 0.39 … 0.55), positive / neutral / negative 70.9% (58–95% per person). Over all 1112 photos together (40% are user1's), recall is high for happiness (94%) and surprise (90%) but low for fear (37%), anger (27%), disgust (18%) and sadness (13%). Posed photos, one random seed, and the recipe was tuned while looking at user1 and user5. v7 itself cannot be tested this way: it learned from models that knew these people. Numbers: `final_outputs/loso_v4/summary.json`.
- **Scores on people the model was trained on mean little**: v4 gets 89% on its four training people, 57% on the same people when they are left out.
- **v7 is not better for everyone.** Through the app's own pipeline (`scripts/eval_loso.py --compare`, bootstrap over capture bursts), macro-F1 rises on user5 (0.31 → 0.53, 95% CI of the gain +0.10 … +0.33) and falls on user1, the validation person (0.48 → 0.35, −0.20 … −0.05). user5 has been compared across all versions, so it is no longer a fully independent test.
- **No public model we tried is demonstrably better.** We scored 23 of them (EmotiEffLib, ViT, BEiT, ConvNeXt, CLIP, SigLIP2 and vision-language models up to 31B) on the same 1112 photos. Averaged over the six people the best reaches macro-F1 0.43, our leave-one-out models 0.47; that gap is within the error for six people, and ours had practised on photos from the same capture project. On user1 none beats v7 by more than the error as published; several are more accurate there mainly because they answer “neutral” more often. Two do beat v7 on user1 after an emotion-bias correction, and fall far behind it on user5. Rebuild the tables without photos or weights: `python scripts/compare_public_models.py` (needs `requirements-dev.txt`).
- Confidence values are calibrated on validation data that is mostly public photos (expected calibration error 0.010 on the mostly public test sets). In front of a webcam they were too high for new people: in the LOSO test the model showed on average 19 points more confidence than it was right. **The app now softens the general model's confidence** (`WEBCAM_TEMPERATURE` in `backend/config.py`), which brings the average gap to about 0, though for a single person it can still be off by about 10 points either way. This does not make the model more accurate. Personalized models are not softened; use them only for the person they were tuned to, on others they are overconfident. Readings below 35% (45% for models that are not softened) are shown as "Uncertain"; for the general model in the LOSO test those were right about 1 time in 5, the rest 6 in 10.
- Personalization is not a reliable gain: user1 62% → 75% and user5 59% → 68% on held-out captures of that person, no improvement for the other four (15–93 images each). Those are the fine-tuning script’s own figures; through the app’s pipeline they are 65% → 73% and 59% → 73%.
- The bottleneck is the self-captured data: 6 people, posed and subtle expressions. Details and next steps: [改进方案.md](改进方案.md).

## How it works

```
Browser webcam ── JPEG frame (binary WebSocket, backpressure: ≤ 2 in flight)
  → YuNet face detection → 5-point alignment, as in training → 224×224
  → EfficientNet-B0 (image + mirror image) → calibrated 7-class softmax
    (v1 / v2 comparison models: MTCNN, their own crop rule, ResNet-18)
  → per-connection tracker (IoU matching + exponential smoothing, stable IDs)
  → active lens (m1 … m7) builds its output; long timelines are sent as deltas
  → browser draws reticles, readouts and charts (once per animation frame)
```

Each browser tab has its own tracker, model choice, focus and lens state on the server, so several users don't interfere. Model inference runs on one worker thread, so the event loop stays responsive.

## Project layout

```
main.py                   launcher (--share / --port / --no-browser)
backend/
  config.py               single source of truth: classes, crop and calibration
                          constants, model registry, lens definitions
  engine_fer.py           detection, classification, neutral calibration
  tracker.py              per-connection face tracker
  server.py               FastAPI app: GET /config, GET /models, WebSocket /ws
  delta.py                incremental timeline encoding
  advice.py               speech coach tips (LLM or rules)
  lenses/                 one class per lens (m1 … m7)
frontend/                 plain ES modules, no build step
  index.html, styles.css  page shell and the whole theme
  main.js                 entry: state, server messages, render loop
  js/                     transport, camera, overlay, focus, sidebar, charts,
                          models, icons, config
  js/lenses/              one panel component per lens + index.js (views)
  DESIGN.md               design tokens, components, layout, module map
  app.js                  reload stub for browsers with an old cached page
training/                 data capture, dataset merge, training, Colab notebooks
                          (see training/README_training.md)
scripts/                  model comparison and self-data evaluation
tests/                    pytest suite + frontend unit tests (Node)
final_outputs/            weights (only v1 in git) and training histories
```

`training/raw/` and `training/raw_face*/` contain face photos of real people and are never committed.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
node --test tests/frontend/*.test.mjs   # frontend logic; pytest also runs it when Node 18+ is installed
```

The WebSocket tests need the model weights and the crop-consistency tests need `facenet-pytorch`; they skip themselves when those are missing.

## Further reading

- [frontend/DESIGN.md](frontend/DESIGN.md) — UI design system, information architecture, module dependencies
- [改进方案.md](改进方案.md) — project audit, what was fixed, measured results and next steps (Chinese)
- [training/README_training.md](training/README_training.md), [training/README_capture.md](training/README_capture.md) — training and data capture
- [README_DEMO.md](README_DEMO.md) — setting up the demo machine and a 2-minute demo script (Chinese)

## License

[MIT](LICENSE) © 2026 zhy-ai0626. The public datasets used for training (FER+, RAF-DB) have their own licenses; the self-captured face photos are not published.
