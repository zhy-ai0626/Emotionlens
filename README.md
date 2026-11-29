**English** · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md)

<div align="center">

# EmotionLens

**Real-time facial expression recognition web app: one emotion pipeline, six application "lenses"**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)

</div>

---

## Overview

EmotionLens opens your webcam in the browser. The backend detects faces frame by frame, classifies 7 expressions (neutral / happiness / surprise / sadness / anger / disgust / fear), and feeds the same emotion stream into different **lenses** — application scenarios that aggregate and visualize it, such as an audience-reaction chart, a speech coach, or an expression-mimicking game.

The project also covers model training and personalization: a general model trained on FER+, RAF-DB and self-collected data, plus one fine-tuned model per team member. You can switch between them live in the UI to compare.

## Features

| Lens | Name | What it does |
|---|---|---|
| m0 | Live | Shows the 7-class probabilities for every face in real time |
| m1 | Dining Single | Single-person mood timeline during a meal, with a verdict at the end |
| m2 | CODE RED | Multi-face risk score from negative emotion and arousal; alerts when it stays high |
| m3 | Audience Reactions | Pie chart + timeline of group emotion; click a face to focus on one person |
| m4 | Speech Coach | Timed speech session; an LLM writes feedback on facial expression (rule-based fallback without an API key) |
| m5 | Mimic Game | Shows a random target expression and scores how well you copy it |
| m6 | Dining Group | Group dining: one vote per person per time bucket, aggregated into a group mood |
| m7 | Model Compare | Side-by-side general vs. personalized model |

Also:

- **7 models preloaded**: the general model and 6 personalized models are loaded into GPU memory at startup, so switching from the dropdown is instant
- **Multi-face tracking**: IoU matching + EMA smoothing assigns each face a stable `track_id`; click a bounding box to lock focus
- **Client-side drawing**: the backend only sends boxes and probabilities as JSON (~1 KB per frame) and the frontend draws on a canvas
- **Inference calibration**: logit adjustment for the class that was oversampled during training, and temperature scaling so wrong predictions look uncertain instead of confidently wrong
- **LAN / public access**: prints local and LAN URLs at startup, and can optionally open a public link through localtunnel

## Results

| Model | Evaluation set | Accuracy |
|---|---|---|
| General `best.pt` (ResNet18, 30 epochs) | Test set, 6,729 images (FER+ / RAF-DB / self-collected) | **82.5%** |
| General | 22 photos of one team member | 9.1% |
| Personalized (fine-tuned 5 epochs on 88 photos of that member) | Same 22 photos | **59.1%** |

> The personalized evaluation set is very small (22 images). The numbers show that per-person fine-tuning helps a lot; they are not a general benchmark. Full logs: `final_outputs/train.log`, `final_outputs/finetune.log`.

## Tech Stack

- **Model**: PyTorch, torchvision ResNet18; trained with label smoothing, mixup and TTA; `distill_hsemotion.ipynb` experiments with knowledge distillation from HSEmotion
- **Face detection**: MTCNN (facenet-pytorch), cropped with a 20 px margin to match the training pipeline
- **Backend**: FastAPI + Uvicorn, bidirectional WebSocket
- **Frontend**: plain HTML / CSS / JavaScript, Canvas rendering

## Getting Started

### Requirements

- Python 3.11
- NVIDIA GPU + CUDA recommended (runs on CPU at a lower frame rate)
- A webcam and Chrome

### Install and run

```bash
git clone https://github.com/zhy-ai0626/Emotionlens.git
cd Emotionlens

conda create -n emotion python=3.11 -y
conda activate emotion

# With an NVIDIA GPU, install the CUDA build of PyTorch first (CUDA 12.4 shown)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python main.py
```

The browser opens <http://localhost:8000> automatically. If the startup log shows `MTCNN ready (device=cuda)`, the GPU is in use.

### Optional: LLM feedback for Speech Coach

Set the `EMO_LLM_API_KEY` environment variable and create `config.local.json` in the project root with `base_url` and `model` (the file is git-ignored). Without it, the app falls back to rule-based feedback.

The demo script, on-site troubleshooting and a pre-demo checklist are in [README_DEMO.md](README_DEMO.md) (Chinese).

## Project Structure

```text
Emotionlens/
├── main.py                  # Entry: prints URLs, optional public tunnel, starts Uvicorn
├── backend/
│   ├── server.py            # FastAPI app and /ws WebSocket
│   ├── engine_fer.py        # Inference engine: detect → crop → classify → track
│   ├── config.py            # Model registry, lens registry, per-lens parameters
│   ├── advice.py            # LLM / rule-based advice for Speech Coach
│   └── lenses/              # One file per lens, each subclassing BaseLens
├── frontend/                # index.html / app.js / styles.css
├── final_outputs/           # Trained weights (best.pt, personalized_user1–6.pt) and logs
├── distill_hsemotion.ipynb  # Distillation experiment
├── test_compare.py          # Model comparison script
└── tests/
```

### Adding a lens

1. Create a file in `backend/lenses/`, subclass `BaseLens` and implement `get_output()`
2. Register its id, title and icon in `LENS_DEFS` in `backend/config.py`
3. Add the rendering logic to `LENS_DEFS` in the frontend `app.js`

## Acknowledgements

- Datasets: [FER+](https://github.com/microsoft/FERPlus), [RAF-DB](http://www.whdeng.cn/raf/model1.html)
- Face detection: [facenet-pytorch](https://github.com/timesler/facenet-pytorch)
- Comparison model: [HSEmotion](https://github.com/av-savchenko/hsemotion)

## License

The code is released under the MIT License, see [LICENSE](LICENSE). The training datasets keep their own terms — RAF-DB, for example, is for non-commercial research only — so check them before reusing the model weights in `final_outputs/`.
