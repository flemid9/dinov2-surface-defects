import json
import pickle

import numpy as np
from PIL import Image
import pytest

from sdd.corrections import load
from sdd.data import Sample, coverage, digest, run_audit
from sdd.evaluate import bootstrap, choose_threshold, metrics, spots
from sdd.features import invert, transform
from sdd.run import fit_cv


def sample(tmp_path, name, split="train", *, positive=False, mask_size=(28, 14)):
    folder = tmp_path / split
    folder.mkdir(exist_ok=True)
    original = folder / f"{name}.png"
    mask = folder / f"{name}_GT.png"
    Image.new("L", (28, 14), int(name) % 256).save(original)
    annotation = Image.new("L", mask_size)
    if positive:
        annotation.paste(255, (0, 0, 7, 7))
    annotation.save(mask)
    return Sample(split, original, mask, digest(original), (28, 14), positive)


def test_audit_flags_empty_mask_on_split_file_positive_and_duplicates(tmp_path):
    a = sample(tmp_path, "10001")
    b = sample(tmp_path, "10002", mask_size=(14, 14))
    c = sample(tmp_path, "20001", split="test")
    c.image.write_bytes(a.image.read_bytes())
    duplicate = a.image.with_stem("10001 (copy)")
    duplicate.write_bytes(a.image.read_bytes())
    # Release format: (id, has_pixel_labels); False in split_weakly_0 marks a defective image.
    split = [[(10001, False), (10002, True)], [(20001, True)]]
    (tmp_path / "split_weakly_0.pyb").write_bytes(pickle.dumps(split))
    report = run_audit(tmp_path)[1]
    assert any(b.key.removesuffix(".png") in issue and "!=" in issue for issue in report["problems"])
    assert report["reference_labels"]["empty_masks_on_reference_positives"] == [a.key]
    assert f"{a.key}: reference BAD but mask is empty" in report["problems"]
    assert report["duplicate_hashes"][0]["cross_split"]
    assert report["excluded_package_copies"][0]["copy"] == "train/10001 (copy).png"
    (tmp_path / "split_weakly_0.pyb").write_bytes(pickle.dumps(Sample))
    with pytest.raises(pickle.UnpicklingError):
        run_audit(tmp_path)


def test_corrections_are_audited_and_change_mask_without_modifying_source(tmp_path):
    s = sample(tmp_path, "10001")
    original_mask_hash = digest(s.mask)
    row = {"image": s.key, "sha256": s.sha256, "annotator": "test", "timestamp": "2026-01-01T10:01:00+00:00",
           "label": "BAD", "box": [0, 0, 7, 7]}
    path = tmp_path / "annotations.jsonl"
    note = {k: v for k, v in row.items() if k not in ("label", "box")} | {"note": "Second look"}
    path.write_text(f"{json.dumps(row)}\n{json.dumps(note)}\n", encoding="utf-8")
    actual = load(path, [s])
    assert np.allclose(coverage(s, 28, 14, actual[s.key]), [[0.25, 0.0]])
    assert digest(s.mask) == original_mask_hash
    path.write_text(json.dumps({**row, "sha256": "stale"}), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load(path, [s])
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="training-only"):
        load(path, [s, sample(tmp_path, "10001", split="test")])


def test_d4_inverse_preserves_non_square_token_alignment():
    grid = np.arange(15).reshape(3, 5, 1)
    views = [transform(grid, index) for index in range(8)]
    assert len({(view.shape, view.tobytes()) for view in views}) == 8
    for index, view in enumerate(views):
        np.testing.assert_array_equal(invert(view, index), grid)


def test_grouped_cv_keeps_all_patches_of_duplicate_images_in_the_same_fold():
    labels = np.tile([False, False, True, True], 12)
    groups = np.repeat(np.arange(24), 2)
    targets = np.tile(labels[:, None, None], (1, 2, 1))
    features = np.stack((np.where(targets, 1, -1), np.zeros_like(targets)), axis=-1).astype(np.float16)
    heat, folds, assignment = fit_cv([features], targets, labels, groups, {"folds": 3, "seed": 42})
    assert len(folds) == 3
    np.testing.assert_array_equal(assignment[::2], assignment[1::2])
    assert heat[labels].min() > heat[~labels].max()


def test_threshold_and_spot_geometry_use_the_same_decision_rule():
    y = np.array([False, False, True, True])
    scores = np.array([0.3, 0.5, 0.5, 0.9], dtype=np.float32)
    threshold = choose_threshold(y, scores)
    assert threshold == pytest.approx(0.9)
    assert metrics(y, scores, threshold)["confusion_matrix"] == [[2, 0], [1, 1]]
    heat = np.array([[0.90, 0, 0, 0], [0, 0.91, 0, 0.95]], dtype=np.float32)
    first, second = spots(heat, threshold, (80, 60))
    assert first["box_xywh"] == [60, 30, 20, 30]
    assert second["centroid_xy"] == [20, 30]
    assert second["area_patches"] == 2 and second["area_px2_approx"] == 1200
    assert not spots(heat, 0.99, (80, 60))
    assert choose_threshold(y, np.ones(4, dtype=np.float32)) > 1


def test_stratified_bootstrap_reproduces_intervals_with_rare_class():
    labels = np.array([False, False, False, True])
    scores = np.array([0.1, 0.2, 0.3, 0.9])
    intervals = bootstrap(labels, scores, 0.5, repeats=12, seed=5)
    assert all(ci == [1, 1] for ci in intervals.values())
