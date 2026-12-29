from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from sklearn.metrics import roc_curve

from .data import read_rgb, save_json

ATTRIBUTION = "Adapted from KolektorSDD2 (Bozic, Tabernik & Skocaj / Kolektor Group), CC BY-NC-SA 4.0"


def overlay(sample, heat, row, reference=True):
    original = np.asarray(read_rgb(sample.image), dtype=np.float32) / 255
    score = np.asarray(Image.fromarray(heat).resize(sample.size, Image.Resampling.NEAREST))
    palette = matplotlib.colormaps["magma"](score)[..., :3]
    opacity = (score * 0.62)[..., None]
    combined = np.rint(255 * (original * (1 - opacity) + palette * opacity)).astype(np.uint8)
    if reference:
        with Image.open(sample.mask) as mask:
            target = np.asarray(mask.convert("L")) > 0
        edge = target ^ ndimage.binary_erosion(target)
        combined[edge] = (65, 244, 216)
    image = Image.fromarray(combined)
    draw = ImageDraw.Draw(image)
    for spot in row["spots"]:
        x, y, w, h = spot["box_xywh"]
        draw.rectangle((x, y, min(image.width - 1, x + w - 1), min(image.height - 1, y + h - 1)),
                       outline="#ffcc5e", width=2)
    return image


def write_review(folder, samples, maps, rows):
    folder.mkdir(parents=True, exist_ok=True)
    queue = []
    for sample, heat, row in zip(samples, maps, rows):
        if row["expected"] == row["predicted"]:
            continue
        filename = f"{sample.image.stem}-{sample.sha256[:12]}.png"
        overlay(sample, heat, row, reference=False).save(folder / filename)
        queue.append({**row, "overlay": filename, "error": "FP" if row["predicted"] == "BAD" else "FN"})
    save_json(folder / "queue.json", queue)


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_figures(folder, results, labels, scores, samples, maps, rows):
    folder.mkdir(parents=True, exist_ok=True)
    threshold = results["threshold"]
    m = results["test"]
    fig, (roc, cm, ts) = plt.subplots(1, 3, figsize=(13.2, 3.8), layout="constrained")
    fpr, tpr, _ = roc_curve(labels, scores)
    roc.plot(fpr, tpr, color="#146d75", label=f"ROC AUC {m['roc_auc']:.3f}")
    roc.plot([0, 1], [0, 1], "--", color="#a6adb7", lw=1)
    roc.scatter(1 - m["specificity"], m["sensitivity"], color="#c54921", zorder=3,
                label="Chosen threshold")
    roc.set(title="Official test ROC", xlabel="False-positive rate", ylabel="Sensitivity")
    roc.legend(loc="lower right", fontsize=8)
    matrix = np.array(m["confusion_matrix"])
    cm.imshow(np.log1p(matrix), cmap="Blues", vmin=0)
    for y, x in np.ndindex(matrix.shape):
        cm.text(x, y, str(matrix[y, x]), ha="center", va="center", fontsize=17,
                color="white" if matrix[y, x] >= 100 else "#172234")
    cm.set(title="Official test confusion", xlabel="Prediction", ylabel="Reference",
           xticks=[0, 1], yticks=[0, 1], xticklabels=["GOOD", "BAD"], yticklabels=["GOOD", "BAD"])
    sweep = results["train_threshold_sweep"]
    t = [r["threshold"] for r in sweep]
    ts.plot(t, [r["sensitivity"] for r in sweep], label="Sensitivity", color="#146d75")
    ts.plot(t, [r["specificity"] for r in sweep], label="Specificity", color="#6e53aa")
    ts.axvline(threshold, ls="--", color="#c54921", label=f"Selected: {threshold:.3f}")
    ts.set(title="Training-fold threshold sweep", xlabel="Image score threshold", ylabel="Rate",
           xlim=(0, 1), ylim=(0, 1.03))
    ts.legend(loc="lower center", fontsize=8)
    save(fig, folder / "evaluation.png")

    examples = []
    for expected, predicted in (("BAD", "BAD"), ("GOOD", "BAD"), ("BAD", "GOOD"), ("GOOD", "GOOD")):
        index = next((i for i, r in enumerate(rows)
                      if (r["expected"], r["predicted"]) == (expected, predicted)), None)
        if index is not None:
            examples.append(index)
    fig, axes = plt.subplots(1, len(examples), figsize=(2.65 * len(examples), 5.5), squeeze=False)
    fig.subplots_adjust(top=0.84, bottom=0.12)
    for ax, i in zip(axes[0], examples):
        row = rows[i]
        ax.imshow(overlay(samples[i], maps[i], row))
        ax.axis("off")
        ax.set_title(f"{samples[i].image.stem} | {row['score']:.3f}\n{row['expected']} to {row['predicted']}")
    fig.suptitle("First official test example per outcome (filename order)", y=0.98)
    fig.text(0.5, 0.085, "Warmer = higher score   |   Cyan = reference boundary   |   Gold = predicted box",
             ha="center", fontsize=9)
    fig.text(0.5, 0.04, ATTRIBUTION, ha="center", fontsize=8)
    save(fig, folder / "overlays.png")
