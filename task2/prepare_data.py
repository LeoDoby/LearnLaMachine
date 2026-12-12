"""
Fetch MNIST once and store it as raw uint8 numpy arrays in data/.

This step is NOT part of the timed pipeline: it plays the role of the dataset
already being on disk. The timed "data loading" step (see common.load_mnist)
starts from these .npy files, exactly like the course script
ML_tek5/code/day_2/neural_networks/mnist/main_learn_net.py.

Usage:
    uv run prepare_data.py                    # download from the PyTorch mirror
    uv run prepare_data.py --from-npy DIR     # copy the course .npy files instead
"""

import argparse
import gzip
import shutil
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}


def parse_idx(raw: bytes) -> np.ndarray:
    """Parse the IDX binary format used by the original MNIST files."""
    n_dims = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(n_dims))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * n_dims).reshape(shape)


def download() -> None:
    for name, fname in FILES.items():
        print(f"downloading {fname}")
        with urllib.request.urlopen(MIRROR + fname) as response:
            array = parse_idx(gzip.decompress(response.read()))
        np.save(DATA_DIR / f"{name}.npy", array)


def copy_from(directory: Path) -> None:
    for name in FILES:
        shutil.copy(directory / f"{name}.npy", DATA_DIR / f"{name}.npy")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-npy", type=Path, help="directory containing x_train.npy, ...")
    args = parser.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    if args.from_npy:
        copy_from(args.from_npy)
    else:
        download()
    for name in FILES:
        array = np.load(DATA_DIR / f"{name}.npy")
        print(f"{name}: shape={array.shape} dtype={array.dtype}")


if __name__ == "__main__":
    main()
