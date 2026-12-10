**English** · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md)

<div align="center">

# EmotionLens

**Real-time facial expression recognition in the browser: one emotion model, several applications**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-vanilla%20ES%20modules-F7DF1E?logo=javascript&logoColor=black)

</div>

AIT202 *Methods and Applications of Deep Learning* · Group 10 final project.

One ResNet-18 emotion model, several applications ("lenses") on top of it. The browser streams webcam frames to a local FastAPI server; every face is detected, classified into 7 emotions, tracked across frames and shown live with per-person and group readouts.

Classes: neutral · happiness · surprise · sadness · anger · disgust · fear.

## What you can do

| Where | View | What it shows | Backend lens |
|---|---|---|---|
| Main navigation | **Live analysis** | Face reticles, reading for one person or the group average, 7 emotion channels, room timeline with dominant-emotion switches | m3 |
| Main navigation | **Session record** | Start / Stop a recording, then a verdict (positive / neutral / negative share, satisfaction). Switch between *One person* and *Everyone* | m1 / m6 |
| More menu | Speech coach | Timed practice (10 s – 3 min), then metrics and tips (AI tips if an LLM key is configured, otherwise rule-based) | m4 |
| More menu | Code Red | Alert when anger or stress spikes or stays high in the room | m2 |
| More menu | Mimic game | Copy the target expression before the time runs out | m5 |
| More menu | Model compare | Generic vs personalized model on the same face | m7 |
| Settings (top right) | Model, performance, sharing | Pick the model (locked while a session records), see frames per second and round-trip time | — |

Click a face to follow that person; click empty space to go back to the group. A link such as `http://localhost:8000/#session` opens a view directly.

## Quick start

Requirements: a webcam; Python 3.10 or 3.11; Chrome, Edge or Safari. An NVIDIA GPU or Apple Silicon (MPS) is recommended — on CPU alone expect fewer than 5 results per second.

```bash
conda create -n emotion-demo python=3.11 -y
conda activate emotion-demo
# PyTorch: pick the build for your machine, e.g. NVIDIA CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**Model weights** (`*.pt`, ≈ 45 MB each): the repository contains only the old v1 weights (`final_outputs/*.pt`). The v2 weights the app uses by default (`final_outputs/v2/*.pt`) are not in git — copy that folder from the group's shared drive. Without it the app still starts, on the v1 model.

```bash
python main.py
```

The browser opens <http://localhost:8000>. Allow camera access. Stop with Ctrl+C.

| Option | Effect |
|---|---|
| `--port 8000` | Port to serve on |
| `--no-browser` | Don't open the browser |
| `--share` | Also open a public `localtunnel` link (needs Node.js / `npx`). **The link has no login** — anyone who has it can use the app, so turn it on only while you need it |
| `EMO_DEVICE=cpu` | Force the classifier device (default order: cuda → mps → cpu) |
| `EMO_MODEL=user3` | Default model for new connections (default `best`) |
| `EMO_LOG_LEVEL=DEBUG` | More backend logging (stderr) |

Speech coach AI tips: set `EMO_LLM_API_KEY`, and put `base_url` and `model` (an OpenAI-compatible chat endpoint) in `config.local.json` in the project root. This file is git-ignored.

Privacy: frames are analysed in memory and never written to disk.

## Models and accuracy

| Model (Settings → Emotion model) | File |
|---|---|
| General v2 — default | `final_outputs/v2/best.pt` |
| Personalized user1 … user6 | `final_outputs/v2/personalized_user*.pt` (fine-tuned from v2 for one person) |
| General v1 — old, for comparison | `final_outputs/best.pt` |

General v2, test sets (from `final_outputs/v2/history.json`):

| Test set | Accuracy | Macro-F1 | Images |
|---|---|---|---|
| RAF-DB official test | 83.1% | 0.76 | 3068 |
| FER+ official test | 82.0% | 0.69 | 3536 |
| Own webcam data, held-out person (user5) | 40.0% | 0.35 | 110 |
| … same, grouped as positive / neutral / negative | 62.7% | — | 110 |

How to read these numbers:

- On public photo datasets the model is solid; on a **new person in front of our webcam it is much weaker**. Sadness (0% recall) and anger (7%) are almost never recognised there. With only 110 test images the 40% has a 95% interval of about 31–49%.
- Measured through the app's own pipeline (`scripts/compare_models.py`), v2 is significantly better than v1 on the validation person, but the gain on the held-out person is **not statistically significant** (macro-F1 0.239 → 0.262, 95% CI −0.074 … +0.122).
- Confidence values are calibrated (expected calibration error 0.016): "60%" in the UI is right about 60% of the time.
- A personalized model helps the person it was tuned for (user1 57% → 69%, user5 41% → 68% on that person's held-out captures; small samples).
- The bottleneck is the self-captured data: 6 people, posed and subtle expressions. Details and next steps: [改进方案.md](改进方案.md).

## How it works

```
Browser webcam ── JPEG frame (binary WebSocket, backpressure: ≤ 2 in flight)
  → MTCNN face detection → crop with the model's own crop rule → 224×224
  → ResNet-18 → calibrated 7-class softmax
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
  engine_fer.py           MTCNN + ResNet-18 inference (shared, read-only)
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
final_outputs/            weights (not in git) and training histories
```

`training/raw/` and `training/raw_face/` contain face photos of real people and are never committed.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
node --test tests/frontend/*.test.mjs   # frontend logic; pytest also runs it when Node 18+ is installed
```

The WebSocket and crop-consistency tests need the model weights and `facenet-pytorch`; they skip themselves when those are missing.

## Further reading

- [frontend/DESIGN.md](frontend/DESIGN.md) — UI design system, information architecture, module dependencies
- [改进方案.md](改进方案.md) — project audit, what was fixed, measured results and next steps (Chinese)
- [training/README_training.md](training/README_training.md), [training/README_capture.md](training/README_capture.md) — training and data capture
- [README_DEMO.md](README_DEMO.md) — setting up the demo machine and a 2-minute demo script (Chinese)

## License

[MIT](LICENSE) © 2026 zhy-ai0626. The public datasets used for training (FER+, RAF-DB) have their own licenses; the self-captured face photos are not published.
