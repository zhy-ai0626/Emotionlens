"""Tests for v3 pipeline: shared models, soft FER+, calibration, tracker, TTA."""
import csv
import importlib
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT, vec

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _import_training_mod(name: str):
    tdir = str(ROOT / "training" / "training")
    troot = str(ROOT / "training")
    sys.path.insert(0, tdir)
    sys.path.insert(0, troot)
    try:
        return importlib.import_module(name)
    finally:
        sys.path.pop(0)
        sys.path.pop(0)


@pytest.mark.parametrize("backbone", ["resnet18", "efficientnet_b0", "convnext_tiny"])
def test_build_classifier_and_freeze_top(backbone):
    pytest.importorskip("torchvision")
    from shared.models import build_classifier, freeze_backbone_keep_top

    m = build_classifier(backbone=backbone, num_classes=7, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = m(x)
    assert out.shape == (2, 7)

    trainable, total = freeze_backbone_keep_top(m, backbone, unfreeze_last_stage=True)
    assert 0 < trainable < total

    m2 = build_classifier(backbone=backbone, num_classes=7, pretrained=False)
    tr_head, tot_head = freeze_backbone_keep_top(m2, backbone, unfreeze_last_stage=False)
    assert 0 < tr_head < trainable <= tot_head


def test_existing_v2_checkpoint_loads_with_shared_builder():
    pytest.importorskip("torchvision")
    ckpt_path = ROOT / "final_outputs" / "v2" / "best.pt"
    if not ckpt_path.exists():
        pytest.skip("final_outputs/v2/best.pt not present")
    from shared.models import build_classifier

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = build_classifier("resnet18", num_classes=7, pretrained=False)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    with torch.no_grad():
        assert m(torch.zeros(1, 3, 224, 224)).shape == (1, 7)


def test_merge_ferplus_preserves_soft_labels(tmp_path):
    pytest.importorskip("pandas")
    merge = _import_training_mod("merge_ferplus")

    tr_dir = tmp_path / "FER2013Train"
    tr_dir.mkdir()
    # Row 1: 6 neutral, 4 sadness -> soft probs [0.6, 0, 0, 0.4, 0, 0, 0]
    # Row 2: 8 contempt (dropped)
    # Row 3: 5 happiness, 5 surprise -> soft probs [0, 0.5, 0.5, 0, 0, 0, 0]
    with open(tr_dir / "label.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a.png", 1, 6, 0, 0, 4, 0, 0, 0, 0, 0, 0])
        w.writerow(["b.png", 1, 1, 0, 0, 0, 0, 0, 0, 8, 1, 0])
        w.writerow(["c.png", 1, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0])

    df = merge.load_ferplus(tmp_path)
    assert len(df) == 2
    p = df[merge.PROB_COLS].to_numpy()
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[0], [0.6, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(p[1], [0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0], atol=1e-5)


def test_fit_calibration_temp_bias_reduces_nll():
    pytest.importorskip("pandas")
    pytest.importorskip("torchvision")
    train = _import_training_mod("train")
    torch.manual_seed(0)
    n = 140
    y = torch.arange(n) % 7
    logits = torch.randn(n, 7) * 0.4
    for i in range(n):
        logits[i, y[i]] += 2.2
    # Inject systematic bias toward class 5 (disgust)
    logits[:, 5] += 1.8

    nll_before = torch.nn.functional.cross_entropy(logits, y).item()
    cal = train.fit_calibration(logits, y, mode="temp_bias")
    T = cal["temperature"]
    b = torch.tensor(cal["bias"], dtype=torch.float32)
    nll_after = torch.nn.functional.cross_entropy((logits + b) / T, y).item()
    assert 0.5 <= T <= 5.0
    assert len(b) == 7
    assert b[5] < 0.0
    assert nll_after < nll_before


def test_tracker_update_logits_produces_normalized_probs():
    from backend.config import TRACK_MIN_HITS
    from backend.tracker import FaceTracker

    t = FaceTracker()
    z = np.array([0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for _ in range(TRACK_MIN_HITS):
        out = t.update_logits([(10, 10, 100, 100)], [z])
    assert len(out) == 1
    tid, _, probs = out[0]
    assert tid == 1
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    assert int(np.argmax(probs)) == 1


def test_tta_averages_the_mirrored_logits():
    pytest.importorskip("cv2")
    from backend.engine_fer import predict_logits

    m = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(3 * 16 * 16, 7),
    ).eval()
    x = torch.randn(2, 3, 16, 16)
    cal = {"temperature": 1.25, "bias": [0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0]}
    out_tta = predict_logits(m, x, "cpu", calibration=cal, use_tta=True)
    with torch.no_grad():
        raw = 0.5 * (m(x) + m(torch.flip(x, dims=[-1])))
        expected = ((raw + torch.tensor(cal["bias"])) / cal["temperature"]).numpy()
    assert np.allclose(out_tta, expected, atol=1e-5)


def test_base_lens_external_clock_mode():
    from backend.lenses.l1_cafeteria import CafeteriaMoodLens

    lens = CafeteriaMoodLens()
    lens.handle_control("start", ts=10.0)
    lens.add_frame(11.5, [{"track_id": 1, "dominant": "happiness", "conf": 0.9, "probs": dict(zip(
        ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear"], vec("happiness")
    ))}])
    out = lens.get_output(12.0)
    assert abs(out["elapsed"] - 2.0) < 1e-6


def test_emotieff_remap_and_selection_weight():
    pytest.importorskip("timm")
    pytest.importorskip("pandas")
    train = _import_training_mod("train")
    from shared.models import build_classifier, freeze_backbone_keep_top

    # Verify selection_score honors self_weight=0.2
    c_pub = torch.eye(7, dtype=torch.long) * 10
    c_self = torch.zeros(7, 7, dtype=torch.long)
    c_self[:, 0] = 10  # self macro_f1 = 1/7 * (2*1/7 / (1 + 1/7)) = 0.0357
    res = {
        "overall": {"acc": 0.5, "conf": c_pub + c_self},
        "rafdb": {"conf": c_pub},
        "self": {"conf": c_self},
    }
    s20 = train.selection_score(res, "macro_f1", self_weight=0.2)
    s50 = train.selection_score(res, "macro_f1", self_weight=0.5)
    assert s20 > s50

    # Verify timm:tf_efficientnet_b0 build, freeze, and 8->7 remap
    m = build_classifier("timm:tf_efficientnet_b0.ns_jft_in1k", num_classes=7, pretrained=False)
    assert m(torch.randn(2, 3, 224, 224)).shape == (2, 7)
    tr, tot = freeze_backbone_keep_top(m, "timm:tf_efficientnet_b0.ns_jft_in1k", unfreeze_last_stage=True)
    assert 0 < tr < tot

    raw_sd = {k: v.clone() for k, v in m.state_dict().items()}
    w8 = torch.arange(8 * 1280, dtype=torch.float32).reshape(8, 1280)
    b8 = torch.arange(8, dtype=torch.float32)
    raw_sd["classifier.0.weight"] = w8
    raw_sd["classifier.0.bias"] = b8
    raw_sd.pop("classifier.weight")
    raw_sd.pop("classifier.bias")

    mapped = train._remap_emotieff_state_dict(raw_sd, m.state_dict())
    m.load_state_dict(mapped, strict=True)
    assert torch.equal(m.classifier.weight, w8[train.EMOTIEFF_REMAP_IDX])
    assert torch.equal(m.classifier.bias, b8[train.EMOTIEFF_REMAP_IDX])


def test_enet_b2_build_freeze_and_remap():
    pytest.importorskip("timm")
    pytest.importorskip("pandas")
    train = _import_training_mod("train")
    from shared.models import build_classifier, freeze_backbone_keep_top

    m = build_classifier("timm:tf_efficientnet_b2.ns_jft_in1k", num_classes=7, pretrained=False)
    assert m(torch.randn(2, 3, 260, 260)).shape == (2, 7)
    tr, tot = freeze_backbone_keep_top(m, "timm:tf_efficientnet_b2.ns_jft_in1k", unfreeze_last_stage=True)
    assert 0 < tr < tot

    raw_sd = {k: v.clone() for k, v in m.state_dict().items()}
    w8 = torch.randn(8, 1408)
    b8 = torch.randn(8)
    raw_sd["classifier.weight"] = w8
    raw_sd["classifier.bias"] = b8
    mapped = train._remap_emotieff_state_dict(raw_sd, m.state_dict())
    m.load_state_dict(mapped, strict=True)
    assert torch.equal(m.classifier.weight, w8[train.EMOTIEFF_REMAP_IDX])
    assert torch.equal(m.classifier.bias, b8[train.EMOTIEFF_REMAP_IDX])


def test_dinov2_build_freeze_and_img_size_fallback():
    pytest.importorskip("timm")
    from shared.models import build_classifier, freeze_backbone_keep_top, get_head_parameters

    dino = build_classifier(
        "timm:vit_base_patch14_reg4_dinov2.lvd142m",
        num_classes=7,
        pretrained=False,
        img_size=224,
        drop_path_rate=0.1,
    )
    assert dino(torch.randn(2, 3, 224, 224)).shape == (2, 7)
    hp, bp = get_head_parameters(dino, "timm:vit_base_patch14_reg4_dinov2.lvd142m")
    assert len(hp) > 0 and len(bp) > 0
    tr, tot = freeze_backbone_keep_top(dino, "timm:vit_base_patch14_reg4_dinov2.lvd142m", unfreeze_last_stage=True)
    assert 0 < tr < tot

    # Ensure CNN timm models ignore img_size cleanly via TypeError fallback
    eff = build_classifier("timm:tf_efficientnet_b0.ns_jft_in1k", num_classes=7, pretrained=False, img_size=224)
    assert eff(torch.randn(2, 3, 224, 224)).shape == (2, 7)


def test_multi_teacher_kd_step(tmp_path):
    pytest.importorskip("timm")
    pytest.importorskip("pandas")
    train = _import_training_mod("train")
    from shared.models import build_classifier

    t1 = build_classifier("resnet18", num_classes=7, pretrained=False)
    t2 = build_classifier("timm:tf_efficientnet_b0.ns_jft_in1k", num_classes=7, pretrained=False)
    p1 = tmp_path / "t1.pt"
    p2 = tmp_path / "t2.pt"
    torch.save({
        "model_state": t1.state_dict(),
        "backbone": "resnet18",
        "img_size": 224,
        "calibration": {"temperature": 1.2, "bias": [0.0] * 7},
    }, p1)
    torch.save({
        "model_state": t2.state_dict(),
        "backbone": "timm:tf_efficientnet_b0.ns_jft_in1k",
        "img_size": 224,
        "calibration": {"temperature": 0.6, "bias": [0.0] * 7},
    }, p2)

    dev = torch.device("cpu")
    teachers = train._load_teachers([str(p1), str(p2)], [0.5, 0.5], dev, amp=False)
    assert len(teachers) == 2
    assert all(not p.requires_grad for t in teachers for p in t["model"].parameters())

    t1_before = next(teachers[0]["model"].parameters()).clone()
    student = build_classifier("timm:tf_efficientnet_b0.ns_jft_in1k", num_classes=7, pretrained=False)
    s_before = next(student.parameters()).clone()

    x = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    soft = torch.nn.functional.one_hot(y, num_classes=7).float()
    src = torch.zeros(4, dtype=torch.long)
    loader = [(x, y, soft, src)]
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)

    z_ens = train._teacher_ensemble_logits(teachers, x, amp=False)
    assert z_ens.shape == (4, 7) and torch.isfinite(z_ens).all()

    loss, _ = train.train_one_epoch(
        student, loader, opt, dev, "kd-test",
        eac_weight=0.5, grad_clip=1.0,
        teachers=teachers, kd_alpha=0.5, kd_temp=2.5, amp=False,
    )
    assert np.isfinite(loss)
    assert torch.equal(next(teachers[0]["model"].parameters()), t1_before)
    assert all(p.grad is None for t in teachers for p in t["model"].parameters())
    assert not torch.equal(next(student.parameters()), s_before)


@pytest.mark.parametrize("side", [112, 224, 260])
def test_batch_preprocessing_matches_training_transform_exactly(side):
    import cv2
    from PIL import Image
    from torchvision import transforms
    from backend.config import NORM_MEAN, NORM_STD
    from backend.engine_fer import _preprocess_batch, preprocess_face

    rng = np.random.default_rng(42)
    crops = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
             for h, w in [(side, side), (350, 199), (93, 124)]]
    reference = transforms.Compose([
        transforms.Resize((side, side)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])
    expected = torch.stack([reference(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                            for crop in crops])
    assert torch.equal(_preprocess_batch(crops, side), expected)
    assert torch.equal(preprocess_face(crops[0], side), expected[:1])
