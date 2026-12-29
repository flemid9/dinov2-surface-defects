# Surface defect detection with DINOv2

A CPU-only inspection demo: turn a surface image into a defect heat map, locate suspicious spots, and make a **GOOD / BAD** decision. A small logistic regression head learns from pixel masks; the DINOv2 backbone stays frozen.

![Four-stage pipeline from image through frozen patch features and a patch-score map to a decision and defect spots](docs/figures/pipeline.svg)

## Measured results

The default run used all **2,331 official training images** and **1,004 official test images** (110 BAD, 894 GOOD), with no test-time augmentation. Five stratified folds grouped by exact image SHA-256 produced one out-of-fold score per training image. The **0.9161** operating threshold maximized training-fold balanced accuracy (ties favor the higher threshold); the final head was refit on all training images before scoring the test set.

| Official test metric | Estimate | 95% CI |
|---|---:|---:|
| Sensitivity | 86.36% | 79.09–92.73% |
| Specificity | 96.20% | 94.85–97.43% |
| ROC AUC | 0.9612 | 0.9344–0.9825 |
| PR AUC (average precision) | 0.9064 | 0.8597–0.9474 |

**Confusion:** 860 true negatives, 34 false positives, 15 false negatives, 95 true positives. CIs are percentile intervals from 2,000 class-stratified test-image bootstrap samples at the fixed threshold; they do not capture training or threshold-selection uncertainty.

![Official test ROC and confusion matrix, and threshold sweep computed only from training-fold predictions](docs/figures/evaluation.png)

![First official test example by filename for each of the four confusion-matrix outcomes](docs/figures/overlays.png)

Overlay images adapted from [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) (Jakob Bozic, Domen Tabernik, Danijel Skocaj; images and annotations from Kolektor Group d.o.o.), licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Adaptations add patch colors, reference-mask boundaries, predicted boxes, and labels. See [LICENSE-DATA](LICENSE-DATA) for the dataset citation and terms.

## Run locally

Python 3.13 on Windows PowerShell, from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m sdd.data download
.\.venv\Scripts\python -m sdd.run --config configs\default.yaml
.\.venv\Scripts\python -m pytest -q
```

The download command fetches and checks the official 853 MB archive. The first run downloads the pinned DINOv2 source and weights through Torch Hub and caches normalized patch tokens to disk. The default run resizes images to 112 × 280 pixels (an 8 × 20 grid of 14-pixel patches); a patch is positive when its resized mask coverage is at least 5%. An image is BAD when any patch reaches the threshold. Eight-connected components of those patches give spot boxes, centroids, areas, and peak scores. Geometry is reported in original image pixels and is approximate.

`runs\baseline\` contains the data-quality report, fold assignments, threshold sweep, predictions and spots, fitted head, and figures. For a CPU smoke run, add `--limit-train 200 --limit-test 100 --output runs\smoke`; subset results are not directly comparable to the full benchmark. Add `--tta --output runs\tta` to average aligned patch probabilities across the eight rotations/reflections and refit the threshold from training folds for that mode. TTA requires more time, memory, and cache space.

## Review → correct → retrain

```powershell
.\.venv\Scripts\python -m sdd.data audit
.\.venv\Scripts\python -m sdd.review --run runs\baseline
# Open http://127.0.0.1:8765 and review the training error queue.
.\.venv\Scripts\python -m sdd.run --config configs\default.yaml --corrections runs\annotations.jsonl --output runs\corrected
```

The audit checks paired filenames, dimensions, binary masks, exact content duplicates, and class balance. It excluded two byte-for-byte copies shipped alongside the canonical files (one image and its mask), leaving no duplicate image hashes.

**Empty masks on positives.** Benchmark labels come from the masks, so a defective image with a missing mask would silently become GOOD. The audit cross-checks each training image against an independent reference in the release: in `split_weakly_0.pyb`, which lists every image as `(id, has_pixel_labels)`, exactly the defective training images have no pixel labels. All 2,331 training images were checked: 246 reference positives, **0 with empty masks**, and 0 reference negatives with non-empty masks. The split file is loaded with a restricted unpickler that refuses arbitrary objects. Its test list contains no class information, so for test images the check is limited to the official per-split positive count (110 of 110 matched). Use `sdd.data audit --labels file.json` to add other references, such as `{"test/20001.png": "BAD"}`.

The local review queue shows **training out-of-fold** false positives and false negatives. Notes and corrections are appended to JSONL with a reviewer name, UTC timestamp, and image SHA-256. A GOOD correction clears the mask for training; a GOOD-to-BAD correction requires a weak bounding box drawn in original pixel coordinates (entered as `x, y, width, height`). The latest label correction per image wins; later notes do not override it. Retraining overlays corrections without changing dataset files, regenerates the training-fold threshold and queue, and **does not score the official test set**.

## Layout

| Path | Purpose |
|---|---|
| `sdd/` | Dataset download/audit, features, training, evaluation, and local review |
| `configs/default.yaml` | Baseline settings and seed |
| `tests/` | Synthetic tests; no data or model download |
| `docs/figures/` | Pipeline diagram and measured baseline visuals |
| `data/`, `cache/`, `runs/` | Ignored inputs, weights, feature cache, and run outputs |

**Limitations.** One dataset and acquisition setup; exact-byte grouping does not detect near-duplicates or shared physical items. Small defects can be lost when resizing or thresholding; one positive training image yielded no positive patches. Spot geometry is patch-level, not a pixel segmentation or a measured localization benchmark. Class-balanced scores are not calibrated defect probabilities, and the reported operating point is not a deployment recommendation.

**Skills demonstrated:** data-centric AI, annotation QA, human-in-the-loop iteration, foundation-model transfer, and leakage-aware evaluation. Built by Drew Fleming with AI coding assistance from GitHub Copilot under Drew's direction. Code: [MIT](LICENSE).
