import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve


def choose_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    balanced = (tpr + 1 - fpr) / 2
    best = np.flatnonzero(np.isclose(balanced, balanced.max(), rtol=0, atol=1e-12))[0]
    return (float(thresholds[best]) if np.isfinite(thresholds[best])
            else float(np.nextafter(np.float32(1), np.float32(2))))


def metrics(labels, scores, threshold):
    matrix = confusion_matrix(labels, scores >= threshold, labels=[False, True])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc_ap": float(average_precision_score(labels, scores)),
        "confusion_matrix": matrix.tolist(),
    }


def bootstrap(labels, scores, threshold, repeats, seed):
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(labels == label) for label in (False, True)]
    draws = []
    for _ in range(repeats):
        indexes = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        m = metrics(labels[indexes], scores[indexes], threshold)
        draws.append([m[k] for k in ("sensitivity", "specificity", "roc_auc", "pr_auc_ap")])
    intervals = np.percentile(draws, (2.5, 97.5), axis=0).T.tolist()
    return dict(zip(("sensitivity", "specificity", "roc_auc", "pr_auc_ap"), intervals))


def sweep(labels, scores, operating_point):
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    rows = [{"threshold": float(t), "sensitivity": float(p), "specificity": float(1 - f)}
            for f, p, t in zip(fpr, tpr, thresholds) if np.isfinite(t)]
    if not any(row["threshold"] == operating_point for row in rows):
        m = metrics(labels, scores, operating_point)
        rows.append({"threshold": operating_point, "sensitivity": m["sensitivity"],
                     "specificity": m["specificity"]})
    return sorted(rows, key=lambda row: row["threshold"])


def spots(heat, threshold, size):
    components, _ = ndimage.label(heat >= threshold, structure=np.ones((3, 3)))
    rows, cols = heat.shape
    w, h = size
    result = []
    for index, (ys, xs) in enumerate(ndimage.find_objects(components), 1):
        region = components[ys, xs] == index
        ry, rx = np.nonzero(region)
        cells = int(region.sum())
        result.append({
            "box_xywh": [xs.start * w / cols, ys.start * h / rows,
                         (xs.stop - xs.start) * w / cols, (ys.stop - ys.start) * h / rows],
            "centroid_xy": [float((xs.start + rx.mean() + 0.5) * w / cols),
                            float((ys.start + ry.mean() + 0.5) * h / rows)],
            "area_patches": cells,
            "area_px2_approx": cells * w * h / (rows * cols),
            "peak_score": float(heat[ys, xs][region].max()),
        })
    return sorted(result, key=lambda spot: -spot["peak_score"])
