"""EmotionLens — shared configuration (single source of truth for the backend).

* Class order, preprocessing and calibration constants live here; the engine,
  the lenses and the /config endpoint all read them from this module.
* The frontend fetches EMO_CLASSES and LENS_DEFS from GET /config at start-up,
  so adding a lens or changing its title only needs an edit here (plus its
  panel in frontend/js/lenses/ and an entry in frontend/js/lenses/index.js).
* training/ is shipped to Colab on its own and keeps its own copy of the class
  list; tests/test_schema.py checks that the two stay identical.
"""
import os

# ═══════════════════════════════════════════════════════════════
# 0. Emotion classes (index order of the model's 7 logits)
# ═══════════════════════════════════════════════════════════════
EMO_CLASSES = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear"]

# Emotion ↔ Valence/Arousal mapping (used by lenses)
EMOTION_VA = {
    "happiness": {"valence": 1.0,  "arousal": 0.5},
    "surprise":  {"valence": 0.2,  "arousal": 0.8},
    "neutral":   {"valence": 0.0,  "arousal": 0.1},
    "sadness":   {"valence": -0.6, "arousal": 0.3},
    "fear":      {"valence": -0.7, "arousal": 0.85},
    "disgust":   {"valence": -0.7, "arousal": 0.6},
    "anger":     {"valence": -0.9, "arousal": 0.9},
}

# ═══════════════════════════════════════════════════════════════
# 1. Engine: detection, crop, preprocessing, calibration, tracking
# ═══════════════════════════════════════════════════════════════
MIN_FACE_PX    = 60      # MTCNN min_face_size
MIN_CROP_PX    = 100     # skip crops smaller than this (distant faces → noise)
IMG_SIZE       = 224     # classifier input side
NORM_MEAN      = [0.485, 0.456, 0.406]   # ImageNet stats, as in training
NORM_STD       = [0.229, 0.224, 0.225]

# Crop rules. Each checkpoint names the rule it was trained with ("crop_rule");
# the engine crops with that rule so training and serving see the same framing.
#   facenet_margin20_224 — training/face_crop.py (facenet extract_face: margin
#                          of 20 px in the 224-px output, scales with face size)
#   fixed_margin20       — legacy: MTCNN box + 20 raw pixels per side. Used for
#                          checkpoints without "crop_rule" (all models before
#                          2026-12; measured to suit them best, see 改进方案.md)
CROP_RULE_FACENET = "facenet_margin20_224"
CROP_RULE_LEGACY  = "fixed_margin20"
CROP_MARGIN_PX    = 20

# Calibration fallback for checkpoints without a fitted "calibration" entry
# (new checkpoints carry a temperature fitted on val by train.py)
# 1) Logit adjustment: the model over-predicts disgust (e.g. RAF test: 238
#    predicted vs 132 true). The bias comes from inverse-frequency class
#    weights in train.py, not from the self-data oversampling.
#    See Menon et al., "Long-tail learning via logit adjustment" (2020).
LOGIT_BIAS = [0.0, 0.0, 0.0, 0.0, 0.0, -1.5, 0.0]   # index order = EMO_CLASSES
# 2) Softmax temperature > 1 flattens the distribution; argmax unchanged.
SOFTMAX_TEMPERATURE = 1.5

# Per-connection face tracker
EMA_GAMMA        = 0.6   # weight of the newest frame in the EMA (box + probs)
TRACK_MIN_HITS   = 3     # consecutive matches before a track is shown
TRACK_MAX_MISS   = 8     # frames a track survives without a match
TRACK_IOU_THRESH = 0.25  # min IoU to match a detection to a track

# ═══════════════════════════════════════════════════════════════
# 1.5 Model registry (default via env var EMO_MODEL)
# ═══════════════════════════════════════════════════════════════
#   best         — v2/best.pt: generic ResNet-18 retrained on audited data
#                  (official FER+ / RAF-DB splits, crop rule stored in the
#                  checkpoint, fitted temperature calibration)
#   user1..user6 — v2/personalized_user*.pt, fine-tuned from v2/best.pt
#   best_v1      — the original best.pt, kept only for side-by-side checks
#                  (legacy fixed-margin crop, hand-set logit bias)
# The v1 personalized checkpoints stay on disk but are not loaded.
MODEL_BACKEND = os.getenv("EMO_MODEL", "best")

_FINAL_OUTPUTS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "final_outputs")
)

def _resnet18_entry(relpath, label):
    return {
        "architecture": "resnet18",
        "path": os.path.join(_FINAL_OUTPUTS, relpath),
        "state_key": "model_state",
        "label": label,
    }

MODEL_REGISTRY = {
    "best":    _resnet18_entry("v2/best.pt", "General v2 (retrained)"),
    "user1":   _resnet18_entry("v2/personalized_user1.pt", "Personalized · user1"),
    "user2":   _resnet18_entry("v2/personalized_user2.pt", "Personalized · user2"),
    "user3":   _resnet18_entry("v2/personalized_user3.pt", "Personalized · user3"),
    "user4":   _resnet18_entry("v2/personalized_user4.pt", "Personalized · user4"),
    "user5":   _resnet18_entry("v2/personalized_user5.pt", "Personalized · user5"),
    "user6":   _resnet18_entry("v2/personalized_user6.pt", "Personalized · user6"),
    "best_v1": _resnet18_entry("best.pt", "General v1 (old, for comparison)"),
}

# ═══════════════════════════════════════════════════════════════
# 2. Lens registry — served to the frontend by GET /config
#    timer: shows the session controls; durations: preset lengths
#    (empty = manual Start/Stop session)
# ═══════════════════════════════════════════════════════════════
LENS_DEFS = {
    "m0": {"title": "Live",               "icon": "📊", "timer": False, "durations": []},
    "m1": {"title": "Dining Single",      "icon": "🍽️", "timer": True,  "durations": []},
    "m2": {"title": "CODE RED",           "icon": "🚨", "timer": False, "durations": []},
    "m3": {"title": "Audience Reactions", "icon": "🎬", "timer": False, "durations": []},
    "m4": {"title": "Speech Coach",       "icon": "🎤", "timer": True,  "durations": [10, 30, 60, 180]},
    "m5": {"title": "Mimic Game",         "icon": "🎮", "timer": False, "durations": []},
    "m6": {"title": "Dining Group",       "icon": "👥", "timer": True,  "durations": []},
    "m7": {"title": "Model Compare",      "icon": "🔬", "timer": False, "durations": []},
}

# ═══════════════════════════════════════════════════════════════
# 3. L1 · Cafeteria Mood
# ═══════════════════════════════════════════════════════════════
L1_MIN_FACES = 1          # minimum faces to consider session valid

# Verdict thresholds (English)
L1_VERDICT_HI = 75        # >= 75  → "Very satisfied 👍"
L1_VERDICT_MD = 55        # >= 55  → "Satisfied"
L1_VERDICT_LO = 40        # >= 40  → "Mixed" ;  < 40 → "Unsatisfied"

# ═══════════════════════════════════════════════════════════════
# 4. L2 · CODE RED  (more sensitive than original M2)
# ═══════════════════════════════════════════════════════════════
L2_W1        = 0.6        # weight for negative-emotion probability
L2_W2        = 0.4        # weight for arousal
L2_R_SPIKE   = 0.12       # spike threshold  (lower = easier trigger)
L2_R_HI      = 0.30       # sustained-high threshold
L2_SUSTAIN_N = 3          # consecutive frames for sustained trigger
L2_COOLDOWN  = 2.5        # cooldown seconds between alarms

# Alarm banner texts (mild wording for academic / professional audiences)
L2_BANNER_POOL = [
    "Heads up — agitation spike",
    "Warning — elevated stress detected",
    "Alert — sudden mood change",
    "Attention — emotional surge",
]

# ═══════════════════════════════════════════════════════════════
# 5. L3 · Audience Reactions
# ═══════════════════════════════════════════════════════════════
L3_DEBOUNCE_K = 4         # consecutive frames to confirm dominant switch

# ═══════════════════════════════════════════════════════════════
# 6. L4 · Speech Coach
# ═══════════════════════════════════════════════════════════════
L4_POS_V_THRESHOLD = 0.2  # valence > this → "positive" frame

# ═══════════════════════════════════════════════════════════════
# 7. L5 · Mimic Game
# ═══════════════════════════════════════════════════════════════
L5_HIT_THRESHOLD = 0.6    # p_target > this → hit
L5_TIME_PER_TARGET = 5    # seconds per round
L5_TOTAL_ROUNDS    = 10   # game over after this many rounds
L5_TOTAL_TIME      = 60   # … or this many seconds total
L5_MAX_SCORE       = 100  # capped max score
L5_SCORE_MULTIPLIER = 2   # 2× score boost (hits: + (10+combo*2)*2)
