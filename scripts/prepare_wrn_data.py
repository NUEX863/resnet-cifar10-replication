"""Verify ResNet-style CIFAR-10 inputs; create the pixel mean only if missing."""
import argparse
import os
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

from src.data import MEAN_FILENAME
from src.wrn_data import PREPROCESSING, PixelMeanCIFAR10
from src.wrn_utils import CONFIG_PATH, ROOT, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--download", action="store_true", help="Explicitly allow downloading missing CIFAR-10")
    args = parser.parse_args()
    if read_json(CONFIG_PATH)["preprocessing"] != PREPROCESSING:
        raise ValueError("Unexpected preprocessing configuration")
    if args.download:
        CIFAR10(args.data_dir, train=True, download=True)
        CIFAR10(args.data_dir, train=False, download=True)
    path = args.data_dir / MEAN_FILENAME
    if not path.exists():
        train = CIFAR10(args.data_dir, train=True, download=False)
        if len(train) != 50000:
            raise ValueError("Expected all 50,000 training images")
        mean = train.data.mean(axis=0, dtype=np.float64).astype(np.float32)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, mean)
        os.replace(temporary, path)
        print(f"Created training pixel mean: {path}")
    data = PixelMeanCIFAR10(args.data_dir, PREPROCESSING)
    print("Verified 50,000 training / 10,000 test images and the training pixel mean.")
    print("Preprocessing: RGB 0..255 minus pixel mean; zero pad 4, flip, crop 32 for training only.")
    print("No GCN/ZCA cache is needed. Data fingerprint:", data.manifest_hash)


if __name__ == "__main__":
    main()
