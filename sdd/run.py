import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import yaml

from . import corrections
from .data import audit, catalog, coverage, digest, save_json
from .evaluate import bootstrap, choose_threshold, metrics, spots, sweep
from .features import Extractor, MODEL, REVISION
from .figures import make_figures, write_review


def stratified_subset(samples, limit, seed):
    if limit is None or limit >= len(samples):
        return samples
    rng = np.random.default_rng(seed)
    grouped = [[s for s in samples if s.label == label] for label in (False, True)]
    positives = min(len(grouped[1]), max(10, round(limit * len(grouped[1]) / len(samples))))
    counts = [min(limit - positives, len(grouped[0])), positives]
    if min(counts) < 5:
        raise ValueError("Subset needs at least five images of each class; use a larger limit")
    return sorted([group[i] for group, n in zip(grouped, counts)
                   for i in rng.choice(len(group), n, replace=False)], key=lambda s: s.key)


def train(features, targets, seed):
    # Scaling C by sample count keeps regularization consistent across refits.
    x = features.reshape(-1, features.shape[-1]).astype(np.float64)
    return LogisticRegression(
        class_weight="balanced", solver="lbfgs", C=5000 / len(x),
        max_iter=200, tol=1e-7, random_state=seed,
    ).fit(x, targets.ravel())


def predict(model, features):
    x = features.reshape(-1, features.shape[-1]).astype(np.float32)
    return expit((x @ model.coef_[0] + model.intercept_[0]).reshape(features.shape[:-1]))


def fit_cv(sets, targets, labels, groups, config):
    cv = StratifiedGroupKFold(config["folds"], shuffle=True, random_state=config["seed"])
    heat = np.full(targets.shape, np.nan, dtype=np.float32)
    sizes, assignment = [], np.full(len(labels), -1)
    for index, (fit, valid) in enumerate(cv.split(labels, labels, groups), 1):
        if len(np.unique(labels[valid])) != 2 or set(groups[fit]) & set(groups[valid]):
            raise ValueError(f"Fold {index} is missing a class or has overlapping image groups.")
        model = train(sets[0][fit], targets[fit], config["seed"] + index)
        heat[valid] = np.mean([predict(model, view[valid]) for view in sets], axis=0)
        assignment[valid] = index
        sizes.append({"fold": index, "fit": len(fit), "validation": len(valid),
                      "validation_positive": int(labels[valid].sum())})
        print(f"Finished CV fold {index}/{config['folds']}", flush=True)
    if not np.isfinite(heat).all():
        raise RuntimeError("Not all training images received out-of-fold predictions")
    return heat, sizes, assignment


def prediction_rows(samples, labels, maps, threshold, folds=None):
    result = []
    for index, (s, label, heat) in enumerate(zip(samples, labels, maps)):
        components = spots(heat, threshold, s.size)
        row = {"image": s.key, "sha256": s.sha256, "width": s.size[0], "height": s.size[1],
               "expected": "BAD" if label else "GOOD", "predicted": "BAD" if components else "GOOD",
               "score": float(heat.max()), "spots": components}
        if folds is not None:
            row["fold"] = int(folds[index])
        result.append(row)
    return result


def run(config, *, limit_train=None, limit_test=None, correction_path=None):
    start = time.perf_counter()
    for name in ("width", "height"):
        if config[name] < 14 or config[name] % 14:
            raise ValueError(f"{name} must be a positive multiple of 14")
    if not 0 < config["mask_fraction"] <= 1 or config["bootstrap"] < 1:
        raise ValueError("Invalid mask fraction or bootstrap count")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    output = Path(config["output"])
    samples, problems, copies = catalog(Path(config["data"]))
    quality = audit(samples, problems, copies)
    save_json(output / "data-quality.json", quality)
    if quality["problems"]:
        raise ValueError(f"Fix dataset audit failures in {output / 'data-quality.json'}")
    if any(item["cross_split"] for item in quality["duplicate_hashes"]):
        raise ValueError("Exact duplicate images cross the official split; see audit report")
    edits = corrections.load(correction_path, samples) if correction_path else {}
    if correction_path and not edits:
        raise ValueError("No actionable training label corrections were supplied")
    training = stratified_subset([s for s in samples if s.split == "train"], limit_train, seed)
    test = [] if correction_path else stratified_subset([s for s in samples if s.split == "test"], limit_test, seed)
    if set(edits) - {s.key for s in training}:
        raise ValueError("A corrected image is outside the requested training subset")
    train_labels = np.array([edits[s.key]["label"] == "BAD" if s.key in edits else s.label for s in training])
    groups = np.array([s.sha256 for s in training])
    targets = np.array([coverage(s, config["width"], config["height"], edits.get(s.key)) for s in training])
    targets = targets >= config["mask_fraction"]
    extractor = Extractor(config)
    views = range(8 if config["tta"] else 1)
    print(f"Extracting {len(training)} training images; {int(targets.sum())} positive patches", flush=True)
    train_sets = [extractor.gather(training, view) for view in views]
    with threadpool_limits(limits=config["threads"]):
        oof, folds, assignment = fit_cv(train_sets, targets, train_labels, groups, config)
        train_scores = oof.max(axis=(1, 2))
        threshold = choose_threshold(train_labels, train_scores)
        final = train(train_sets[0], targets, seed)
    del train_sets
    train_rows = prediction_rows(training, train_labels, oof, threshold, assignment)
    save_json(output / "train-oof-predictions.json", train_rows)
    write_review(output / "review", training, oof, train_rows)
    np.savez(output / "head.npz", coef=final.coef_, intercept=final.intercept_, threshold=threshold)
    results = {
        "config": config, "backbone": MODEL, "backbone_revision": REVISION, "threshold": threshold,
        "training_images": len(training), "test_images": len(test), "folds": folds,
        "positive_training_patches": int(targets.sum()),
        "positive_images_with_no_positive_patch": int((train_labels & ~targets.any(axis=(1, 2))).sum()),
        "train_oof_at_selected_threshold": metrics(train_labels, train_scores, threshold),
        "train_threshold_sweep": sweep(train_labels, train_scores, threshold),
        "corrected_training_images": len(edits),
    }
    if correction_path:
        results["corrections_sha256"] = digest(correction_path)
    if test:
        print(f"Scoring {len(test)} held-out images with threshold {threshold:.6f}", flush=True)
        with threadpool_limits(limits=config["threads"]):
            test_maps = np.mean([predict(final, extractor.gather(test, view)) for view in views], axis=0)
        test_labels = np.array([s.label for s in test])
        scores = test_maps.max(axis=(1, 2))
        results["test"] = metrics(test_labels, scores, threshold)
        results["test"]["ci95"] = bootstrap(test_labels, scores, threshold, config["bootstrap"], seed)
        rows = prediction_rows(test, test_labels, test_maps, threshold)
        save_json(output / "test-predictions.json", rows)
        make_figures(output / "figures", results, test_labels, scores, test, test_maps, rows)
    results["elapsed_seconds"] = round(time.perf_counter() - start, 1)
    save_json(output / "metrics.json", results)
    print(json.dumps(results.get("test", results["train_oof_at_selected_threshold"]), indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate frozen DINOv2 patch features.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-test", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--corrections", type=Path)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.corrections and (not args.output or args.limit_test is not None):
        parser.error("--corrections requires a separate --output and does not evaluate the official test split")
    if args.corrections and args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new empty --output for a corrected run")
    if args.output:
        config["output"] = str(args.output)
    if args.tta:
        config["tta"] = True
    run(config, limit_train=args.limit_train, limit_test=args.limit_test, correction_path=args.corrections)


if __name__ == "__main__":
    main()
