import os
from pathlib import Path

import numpy as np

from .data import read_rgb

REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
MODEL = "dinov2_vits14"


def transform(array, view):
    spun = np.rot90(array, view % 4, axes=(0, 1))
    return np.flip(spun, axis=1) if view >= 4 else spun


def invert(array, view):
    mirrored = np.flip(array, axis=1) if view >= 4 else array
    return np.rot90(mirrored, -(view % 4), axes=(0, 1))


class Extractor:
    def __init__(self, config):
        self.config = config
        self._model = None

    def _infer(self, images):
        import torch
        import torch.nn.functional as functional

        if self._model is None:
            torch.set_num_threads(self.config["threads"])
            torch.manual_seed(self.config["seed"])
            torch.hub.set_dir(str(Path(self.config["cache"]) / "torch" / "hub"))
            self._model = torch.hub.load(
                f"facebookresearch/dinov2:{REVISION}", MODEL,
                trust_repo=True, skip_validation=True,
            ).eval().requires_grad_(False)
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().float() / 255
        mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        with torch.inference_mode():
            tokens = self._model.forward_features((x - mean) / std)["x_norm_patchtokens"]
            return functional.normalize(tokens, dim=-1).numpy().reshape(
                len(images), x.shape[2] // 14, x.shape[3] // 14, -1,
            )

    def gather(self, samples, view=0):
        w, h = self.config["width"], self.config["height"]
        folder = Path(self.config["cache"]) / f"{MODEL}-{REVISION}-rgb1-{w}x{h}-v{view}"
        folder.mkdir(parents=True, exist_ok=True)
        paths = [folder / f"{sample.sha256}.npy" for sample in samples]
        missing = {path: sample for path, sample in zip(paths, samples) if not path.exists()}
        items = list(missing.items())
        batch = self.config["batch_size"]
        for start in range(0, len(items), batch):
            rows = items[start:start + batch]
            images = [transform(np.asarray(read_rgb(sample.image, (w, h))), view) for _, sample in rows]
            for (path, _), tokens in zip(rows, self._infer(images)):
                temp = path.with_suffix(f".{os.getpid()}.tmp")
                with temp.open("wb") as handle:
                    np.save(handle, invert(tokens, view).astype(np.float16), allow_pickle=False)
                temp.replace(path)
            if start % (batch * 10) == 0:
                print(f"View {view}: cached {start + len(rows)}/{len(items)} new images", flush=True)
        return np.stack([np.load(path, allow_pickle=False) for path in paths])
