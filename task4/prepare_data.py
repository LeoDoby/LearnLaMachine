"""
Decode the Food-101 parquet files (downloaded from huggingface.co/datasets/ethz/food101)
once into uint8 arrays of shape (N, 224, 224, 3), saved as .npy (read later as memmaps).

Preprocessing = the one used by both reference models (ViTFeatureExtractor):
convert to RGB, resize to 224x224 (aspect ratio not preserved). Normalisation is
done later, on the fly, because each model uses its own mean/std.

Decoding the JPEGs every epoch would dominate CPU training time, hence this cache.
HF split "validation" (25 250 images) is the official Food-101 test split.

usage: uv run prepare_data.py
"""

import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from common import DATA_DIR, HF_CACHE, IMG_SIZE


def decode(jpeg_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def build(split_hf: str, split_out: str) -> None:
    files = sorted(HF_CACHE.glob(f"datasets--ethz--food101/snapshots/*/data/{split_hf}-*.parquet"))
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    print(f"{split_out}: {n} images from {len(files)} parquet files")
    x = np.lib.format.open_memmap(DATA_DIR / f"{split_out}_224.npy", "w+", np.uint8, (n, IMG_SIZE, IMG_SIZE, 3))
    labels = np.empty(n, dtype=np.int64)
    pos = 0
    with ProcessPoolExecutor() as pool:
        for f in files:
            table = pq.read_table(f)
            imgs = [d["bytes"] for d in table.column("image").to_pylist()]
            labels[pos : pos + len(imgs)] = table.column("label").to_numpy()
            for i, arr in enumerate(pool.map(decode, imgs, chunksize=64)):
                x[pos + i] = arr
            pos += len(imgs)
            print(f"  {pos}/{n}", flush=True)
    x.flush()
    np.save(DATA_DIR / f"{split_out}_labels.npy", labels)
    print("  images per class:", np.bincount(labels).min(), "-", np.bincount(labels).max())


def save_label_names() -> None:
    f = next(HF_CACHE.glob("datasets--ethz--food101/snapshots/*/data/train-00000-*.parquet"))
    meta = json.loads(pq.ParquetFile(f).schema_arrow.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    (DATA_DIR / "label_names.json").write_text(json.dumps(names))
    print(len(names), "classes, e.g.", names[:3])


if __name__ == "__main__":
    save_label_names()
    build("validation", "test")
    build("train", "train")
