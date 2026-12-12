"""Score a separation method on the test clips of a dataset (plain SDR and BSSEval SDR).

An estimator is any function: mixture [2, n_samples] -> {"Vocals": [2, n],
"Instrumental": [2, n]}, the output of src/uvr_inference.make_separator for
an MDX-Net model. The references of a clip are vocals.wav and
accompaniment.wav (accompaniment = instrumental).
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf

from src.data_preparation import DATA_DIR
from src.metrics import bss_sdr, plain_sdr

# UVR stem name -> reference file of the clip
STEMS = {"Vocals": "vocals", "Instrumental": "accompaniment"}
COLUMNS = ["model", "dataset", "clip", "stem", "sdr", "bss_sdr"]
# Processes of the BSSEval pool. Each one re-imports the main script, torch
# and onnxruntime included: with one per core (22 here), the pool crashed
# (BrokenProcessPool) during the HQ_3 run on Windows. 4 is enough.
N_WORKERS = 4


def test_clips(dataset: str):
    """Dataset name (folder in data/, e.g. musdb7 or musdb7_phone) -> its test clip folders."""
    return sorted((DATA_DIR / dataset / "test").iterdir())


def mixture_estimator(mix: np.ndarray):
    """Baseline "do nothing": the mixture is the estimate of every stem."""
    return {stem: mix for stem in STEMS}


def score_clip(clip: str, references: dict, estimates: dict):
    """references, estimates: {stem: [n_samples, 2]} -> one row per stem."""
    stems = list(STEMS)
    bss = bss_sdr([references[s] for s in stems], [estimates[s] for s in stems])
    return [
        {"clip": clip, "stem": stem, "sdr": plain_sdr(references[stem], estimates[stem]),
         "bss_sdr": bss_value}
        for stem, bss_value in zip(stems, bss)
    ]


def _score_job(job):
    return score_clip(*job)


def evaluate(estimator, dataset: str, n_workers: int = N_WORKERS):
    """Run the estimator on every test clip of the dataset and score it.

    The separations run in this process (the ONNX session is not copied), the
    BSSEval scores (slow, pure numpy) in a pool of processes.
    Returns a DataFrame with one row per (clip, stem).
    """
    jobs = []
    for clip in test_clips(dataset):
        def read(name):
            return sf.read(str(clip / f"{name}.wav"), dtype="float32")[0]  # [n, 2]

        references = {stem: read(file_name) for stem, file_name in STEMS.items()}
        estimates = estimator(np.ascontiguousarray(read("mixture").T))
        # same length as the references, [n, 2] like them
        n_samples = len(references["Vocals"])
        estimates = {stem: estimates[stem].T[:n_samples] for stem in STEMS}
        jobs.append((clip.name, references, estimates))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        rows = [row for clip_rows in pool.map(_score_job, jobs) for row in clip_rows]
    return pd.DataFrame(rows)


def save_scores(scores: pd.DataFrame, model: str, dataset: str, csv_path):
    """Add (or replace) the rows of (model, dataset) in the scores CSV."""
    scores = scores.assign(model=model, dataset=dataset)
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        old = old[~((old["model"] == model) & (old["dataset"] == dataset))]
        scores = pd.concat([old, scores], ignore_index=True)
    csv_path.parent.mkdir(exist_ok=True)
    scores[COLUMNS].to_csv(csv_path, index=False, float_format="%.3f")


def summarize(scores: pd.DataFrame):
    """Median over clips (SiSEC convention, robust to the clips with almost no
    singing) and mean, per dataset / model / stem. NaN scores are skipped."""
    return (
        scores.groupby(["dataset", "model", "stem"], sort=False)[["sdr", "bss_sdr"]]
        .agg(["median", "mean"])
        .round(2)
    )
