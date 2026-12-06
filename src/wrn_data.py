"""CIFAR-10 input processing matched to the project's ResNet-20/56 runs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

from src.data import MEAN_FILENAME
from src.wrn_utils import sha256

PREPROCESSING = {
    "method": "subtract_training_pixel_mean", "input_units": "RGB 0..255",
    "mean_fit_split": "train", "mean_shape": [32, 32, 3],
    "mean_dtype": "float32", "padding": "zero", "padding_pixels": 4,
    "horizontal_flip_probability": 0.5, "crop_size": 32,
    "test_augmentation": False,
}


def augment_batch(images, generator):
    """Already centered inputs: zero pad, flip, crop, as in the existing baseline."""
    count = len(images)
    flip = (torch.rand(count, generator=generator) < 0.5).to(images.device)
    top = torch.randint(0, 9, (count,), generator=generator).to(images.device)
    left = torch.randint(0, 9, (count,), generator=generator).to(images.device)
    padded = F.pad(images, (4, 4, 4, 4), mode="constant", value=0)
    padded = torch.where(flip[:, None, None, None], padded.flip(-1), padded)
    padded = padded.permute(0, 2, 3, 1)
    axis = torch.arange(32, device=images.device)
    cropped = padded[torch.arange(count, device=images.device)[:, None, None],
                     top[:, None, None] + axis[None, :, None],
                     left[:, None, None] + axis[None, None, :], :]
    return cropped.permute(0, 3, 1, 2).contiguous()


class PixelMeanCIFAR10:
    def __init__(self, directory, expected_preprocessing):
        directory = Path(directory)
        if expected_preprocessing != PREPROCESSING:
            raise ValueError("Unsupported preprocessing; expected the ResNet pixel-mean recipe")
        mean_path = directory / MEAN_FILENAME
        if not mean_path.exists():
            raise FileNotFoundError(f"Missing {mean_path}; run python -m scripts.prepare_wrn_data")
        mean = np.load(mean_path, allow_pickle=False)
        if mean.shape != (32, 32, 3) or mean.dtype != np.float32 or not np.isfinite(mean).all():
            raise ValueError("Invalid training pixel mean")
        self.mean = torch.from_numpy(mean).permute(2, 0, 1).contiguous()
        self.splits = {}
        for split, train, count in (("train", True, 50000), ("test", False, 10000)):
            dataset = CIFAR10(directory, train=train, download=False)
            images = dataset.data
            labels = np.asarray(dataset.targets, dtype=np.int64)
            if images.shape != (count, 32, 32, 3) or images.dtype != np.uint8 or labels.shape != (count,):
                raise ValueError(f"Invalid {split} split")
            if train:
                actual_mean = images.mean(axis=0, dtype=np.float64).astype(np.float32)
                if not np.array_equal(mean, actual_mean):
                    raise ValueError("Mean file does not match the 50,000 original training images")
            self.splits[split] = images, labels
        raw_files = [directory / CIFAR10.base_folder / entry[0]
                     for entry in CIFAR10.train_list + CIFAR10.test_list]
        self.manifest = {
            "preprocessing": PREPROCESSING, "mean_sha256": sha256(mean_path),
            "raw_files": {path.name: sha256(path) for path in raw_files},
        }
        self.manifest_hash = hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()

    def batch(self, split, indices, device):
        images, labels = self.splits[split]
        x = torch.from_numpy(np.array(images[indices], copy=True)).permute(0, 3, 1, 2).to(device).float()
        x = x - self.mean.to(device)
        y = torch.from_numpy(np.array(labels[indices], copy=True)).to(device)
        return x, y
