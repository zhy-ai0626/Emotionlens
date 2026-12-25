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
import re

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
CROP_RULE_YUNET_ALIGN = "yunet_align5_224"
CROP_MARGIN_PX    = 20

YUNET_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "assets", "face_detection_yunet.onnx")
)
USE_TTA = os.getenv("EMO_TTA", "1").lower() not in ("0", "false", "no")
# Extra softmax temperature for the general models in front of a webcam. Their own
# temperature was fitted on mostly public photos; on people they never saw they
# showed 19 points more confidence than they were right. Fitted on the
# leave-one-subject-out run (scripts/eval_loso.py --loso-dir): best 2.15 over the
# 6 people (1.6 … 2.6 for single people), and 1.8 for v7 on the two people it
# never trained on. At 2.0 the average gap is about 0, but for a single person it
# is still up to 11 points either way.
# It never changes which emotion wins for a face, only how sure the app looks.
# Personalized models stay at 1.0: on held-out photos of their own person they are
# about as right as they claim, and with 2.0 would be 24 … 31 points too modest.
# (finetune.py fits their temperature on those same photos, so this is optimistic;
# on anybody else they are overconfident.)
WEBCAM_TEMPERATURE = 2.0
# Below this a reading is shown as "Uncertain" and cannot raise an alarm. In the
# same run such readings were right about 1 time in 5, those above it 6 in 10.
UNCERTAIN_CONF_THRESH = 0.35
# The same limit for models that are not softened (personalized, v1, v2): their
# numbers run higher, and 0.35 would let v2 raise half again as many false alarms.
UNCERTAIN_CONF_THRESH_PLAIN = 0.45
# Neutral (resting-face) calibration of one person, see NeutralCalibrator
NEUTRAL_CALIB_ALPHA       = 1.0
NEUTRAL_CALIB_SECONDS     = 3.0   # how long the person holds a neutral face
NEUTRAL_CALIB_MIN_SAMPLES = 5     # fewer readings than this → keep waiting
NEUTRAL_CALIB_TIMEOUT     = 8.0   # … but give up (keep the old baseline) here
NEUTRAL_CALIB_REJOIN_S    = 3.0   # a new track in the same place within this
                                  # time is treated as the same person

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
TRACK_REJOIN_S   = 3.0   # … and seconds in which a face reappearing in the same
                         # place gets its old ID back (looked away, hand in front)
TRACK_IOU_THRESH = 0.25  # min IoU to match a detection to a track

# ═══════════════════════════════════════════════════════════════
# 1.5 Model registry (default via env var EMO_MODEL)
# ═══════════════════════════════════════════════════════════════
#   best         — v7_kd/best.pt when present: ENet-B0 distilled from
#                  (0.5*v4 + 0.5*v6_dinov2) with YuNet 5-pt alignment & fitted
#                  temperature calibration; falls back to v2/best.pt otherwise.
#   userN        — v7_kd/personalized_userN.pt (or v2 fallback per user); every
#                  such file is offered, a new person needs no edit here
#   v6_dinov2    — optional DINOv2-Base Reg4 high-accuracy model
#   v4           — optional ENet-B0 AffectNet teacher baseline
#   best_v2      — v2/best.pt (ResNet-18 comparison baseline when v7 is active)
#   best_v1      — legacy v1 best.pt (kept for side-by-side checks)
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


def _v7_entry(relpath, label, webcam_temperature=1.0):
    return {
        "architecture": "timm:tf_efficientnet_b0.ns_jft_in1k",
        "path": os.path.join(_FINAL_OUTPUTS, relpath),
        "state_key": "model_state",
        "label": label,
        "webcam_temperature": webcam_temperature,   # missing = 1.0 (v1, v2: not needed)
    }


def _personalized_entries(root, has_v7):
    """One entry per personalized_userN.pt under root; v7 wins over v2."""
    found = {}
    for sub, make in (("v2", _resnet18_entry), ("v7_kd", _v7_entry)) if has_v7 else (("v2", _resnet18_entry),):
        folder = os.path.join(root, sub)
        for name in os.listdir(folder) if os.path.isdir(folder) else ():
            m = re.fullmatch(r"personalized_user([1-9]\d*)\.pt", name)
            if m:
                found[int(m[1])] = make(f"{sub}/{name}", f"Personalized · user{m[1]}")
    return {f"user{i}": found[i] for i in sorted(found)}


_HAS_V7 = os.path.exists(os.path.join(_FINAL_OUTPUTS, "v7_kd", "best.pt"))

if _HAS_V7:
    MODEL_REGISTRY = {
        "best": _v7_entry("v7_kd/best.pt", "General v7 · ENet-B0 KD", WEBCAM_TEMPERATURE),
    }
    MODEL_REGISTRY.update(_personalized_entries(_FINAL_OUTPUTS, True))
    if os.path.exists(os.path.join(_FINAL_OUTPUTS, "v2", "best.pt")):
        MODEL_REGISTRY["best_v2"] = _resnet18_entry(
            "v2/best.pt", "General v2 (ResNet-18, comparison)"
        )
else:
    MODEL_REGISTRY = {
        "best": _resnet18_entry("v2/best.pt", "General v2 (retrained)"),
        **_personalized_entries(_FINAL_OUTPUTS, False),
    }

MODEL_REGISTRY["best_v1"] = _resnet18_entry("best.pt", "General v1 (old, for comparison)")

if os.path.exists(os.path.join(_FINAL_OUTPUTS, "v6_dinov2", "best.pt")):
    MODEL_REGISTRY["v6_dinov2"] = {
        "architecture": "timm:vit_base_patch14_reg4_dinov2.lvd142m",
        "path": os.path.join(_FINAL_OUTPUTS, "v6_dinov2", "best.pt"),
        "state_key": "model_state",
        "label": "General v6 · DINOv2-Base (high-acc)",
        "webcam_temperature": WEBCAM_TEMPERATURE,
    }
if os.path.exists(os.path.join(_FINAL_OUTPUTS, "v4", "best.pt")):
    MODEL_REGISTRY["v4"] = {
        "architecture": "timm:tf_efficientnet_b0.ns_jft_in1k",
        "path": os.path.join(_FINAL_OUTPUTS, "v4", "best.pt"),
        "state_key": "model_state",
        "label": "General v4 · ENet-B0 (AffectNet)",
        "webcam_temperature": WEBCAM_TEMPERATURE,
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
L1_LOST_TIMEOUT = 10.0    # seconds a paused recording waits for its person

# Verdict thresholds (English)
# The score is the average valence on a 0-100 scale: a sure neutral face is 50.
# Set for the softened confidence (WEBCAM_TEMPERATURE); 75 / 55 / 40 before that.
L1_VERDICT_HI = 65        # >= 65  → "Very satisfied 👍"
L1_VERDICT_MD = 52        # >= 52  → "Satisfied"
L1_VERDICT_LO = 38        # >= 38  → "Mixed" ;  < 38 → "Unsatisfied"

# ═══════════════════════════════════════════════════════════════
# 4. L2 · CODE RED
#    risk = W1 * p + W2 * p * arousal, summed over the threat emotions only, so
#    a laugh or a surprised face (high arousal, not a threat) stays near 0.
#    "Uncertain" readings never raise an alarm. Replayed calm → expression on
#    people the model never saw: alarms on neutral 7 %, happiness 0 %, surprise
#    6 %, and on anger 32 %, disgust 36 %, fear 42 %.
# ═══════════════════════════════════════════════════════════════
L2_THREAT    = ("anger", "disgust", "fear")
L2_W1        = 0.6        # weight for threat-emotion probability
L2_W2        = 0.4        # weight for the arousal of those emotions
L2_R_HI      = 0.40       # no alarm of any kind below this risk
L2_R_SPIKE   = 0.12       # rise within ~0.4 s that counts as a spike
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
# Sadness and disgust are left out: v7 recognised 0 of 15 of each on the
# held-out person, so those rounds could not be won. Add them back when a
# model gets them right.
L5_TARGETS = ("happiness", "surprise", "anger", "fear")
# A hit needs the target as the main emotion and p_target above this. 0.6 before
# WEBCAM_TEMPERATURE: as hard as that for the general models, easier for the others.
L5_HIT_THRESHOLD = 0.4
L5_TIME_PER_TARGET = 5    # seconds per round
L5_TOTAL_ROUNDS    = 10   # game over after this many rounds
L5_TOTAL_TIME      = 60   # … or this many seconds total
L5_MAX_SCORE       = 100  # capped max score
L5_SCORE_MULTIPLIER = 2   # 2× score boost (hits: + (10+combo*2)*2)
