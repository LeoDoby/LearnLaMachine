"""Step 2b: check that 2_run_onnx_inference.py gives the same audio as UVR.

Usage (from task_3_uvr/uvr_my_models):
    uv run 2b_check_inference.py                    # checks 1 and 2
    uv run 2b_check_inference.py --gui-vocals "<UVR output folder>/1_mixture_(Vocals).wav" \
        --input data/musdb7/test/<song>/mixture.wav # check 3, after a GUI run
Needs: 1_create_benchmark_model.py, the UVR clone (task_3_uvr/ultimatevocalremovergui)
with UVR-MDX-NET-Inst_HQ_3.onnx.

The UVR GUI is the installed v5.6 application: a script cannot call it (its
pinned packages do not install in this Python 3.12 environment), so the check
is done in three ways, the last one with files written by the GUI:

1. Against UVR's own code: the functions SeperateMDX.demix and run_model are
   read from the clone's separate.py and run as they are, with the STFT class
   of lib_v5/tfc_tdf_v3.py, on the test clips and on a 56 s song made of 8 of
   them (10 chunks, to exercise the cross-fades and the last, shorter chunk).
2. Benchmark only: its vocals output should be (L+R)/2, except below ~21 Hz
   (UVR zeroes the 3 lowest bins) and in the top bin (dropped by dim_f).
3. Against a file written by the GUI, when one is given.

Maximum differences are also given in 16-bit steps (1 LSB = 1/32768), the
resolution of the WAV files the GUI writes.
"""

import argparse
import ast
import importlib.util
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf
import torch

from src.data_preparation import TEST_DIR
from src.model_saving import MDX_DIR, UVR_DIR
from src.spectrograms import HOP
from src.uvr_inference import MdxSettings, load_mix, separate

TASK_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = TASK_DIR / "results"
MODELS = ("Benchmark_CentreChannel", "UVR-MDX-NET-Inst_HQ_3")
LSB = 1 / 32768  # one step of a 16-bit WAV file
# Allowed difference with the GUI's 16-bit files: 3 LSB (rounding of both
# files plus float32 noise from another onnxruntime version)
GUI_TOLERANCE = 3 * LSB
N_CLIPS_LONG_SONG = 8


def uvr_functions():
    """Load SeperateMDX.demix and SeperateMDX.run_model from UVR's separate.py
    without importing it (it needs the GUI's packages): parse the file, keep
    the two methods, and execute them with the names they use."""
    source = (UVR_DIR / "separate.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    mdx_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SeperateMDX")
    methods = [n for n in mdx_class.body if isinstance(n, ast.FunctionDef) and n.name in ("demix", "run_model")]
    namespace = {"np": np, "torch": torch, "DEFAULT": "Default"}
    exec(compile(ast.Module(body=methods, type_ignores=[]), "separate.py", "exec"), namespace)

    spec = importlib.util.spec_from_file_location("tfc_tdf_v3", UVR_DIR / "lib_v5" / "tfc_tdf_v3.py")
    tfc_tdf_v3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tfc_tdf_v3)
    return namespace["demix"], namespace["run_model"], tfc_tdf_v3.STFT


def uvr_separate(mix: np.ndarray, onnx_path: Path):
    """Separate with UVR's own demix/run_model, on an object holding the
    attributes they read, set as the GUI sets them by default."""
    demix, run_model, STFT = uvr_functions()
    settings = MdxSettings.of(onnx_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    uvr = SimpleNamespace(
        n_fft=settings.n_fft,
        trim=settings.n_fft // 2,
        chunk_size=HOP * (settings.dim_t - 1),
        overlap_mdx="Default",
        mdx_batch_size=1,
        device=torch.device("cpu"),
        adjust=1,
        compensate=settings.compensate,
        is_pitch_change=False,
        is_denoise=False,
        is_denoise_model=False,
        stft=STFT(settings.n_fft, HOP, settings.dim_f),
        model_run=lambda spek: session.run(None, {"input": spek.cpu().numpy()})[0],
        running_inference_progress_bar=lambda *args, **kwargs: None,
    )
    uvr.run_model = partial(run_model, uvr)
    # UVR's demix divides by 0 in the padding it then removes: silence the warning
    with np.errstate(divide="ignore", invalid="ignore"):
        source = demix(uvr, mix)
    return {settings.primary_stem: source, settings.secondary_stem: mix - source}


def max_difference(a: np.ndarray, b: np.ndarray):
    n = min(a.shape[-1], b.shape[-1])
    return float(np.abs(a[:, :n] - b[:, :n]).max())


def snr_db(reference: np.ndarray, estimate: np.ndarray):
    n = min(reference.shape[-1], estimate.shape[-1])
    noise = ((reference[:, :n] - estimate[:, :n]).astype(np.float64) ** 2).sum()
    return float(10 * np.log10((reference[:, :n].astype(np.float64) ** 2).sum() / max(noise, 1e-30)))


def check_against_uvr_code(clip_dirs: list[Path]):
    songs = {clip.name: load_mix(clip / "mixture.wav") for clip in clip_dirs}
    long_song = np.concatenate(list(songs.values())[:N_CLIPS_LONG_SONG], axis=1)
    songs[f"{N_CLIPS_LONG_SONG} clips joined ({long_song.shape[1] / 44100:.0f} s)"] = long_song

    rows = []
    for model in MODELS:
        onnx_path = MDX_DIR / f"{model}.onnx"
        for name, mix in songs.items():
            ours = separate(mix, onnx_path)
            reference = uvr_separate(mix, onnx_path)
            for stem in ours:
                rows.append({
                    "model": model,
                    "song": name,
                    "stem": stem,
                    "same_length": ours[stem].shape == reference[stem].shape,
                    "max_difference": max_difference(ours[stem], reference[stem]),
                })
    return pd.DataFrame(rows)


def check_benchmark_is_centre(clip_dirs: list[Path]):
    onnx_path = MDX_DIR / f"{MODELS[0]}.onnx"
    rows = []
    for clip in clip_dirs:
        mix = load_mix(clip / "mixture.wav")
        mid = (mix[0] + mix[1]) / 2
        expected = np.stack([mid, mid])
        vocals = separate(mix, onnx_path)["Vocals"]
        # same run without the zeroing of the 3 lowest bins (0 to 21.5 Hz):
        # shows where the difference with (L+R)/2 comes from
        vocals_full_band = separate(mix, onnx_path, zero_low_bins=False)["Vocals"]
        rows.append({
            "song": clip.name,
            "max_difference": max_difference(vocals, expected),
            "snr_db": snr_db(expected, vocals),
            "max_difference_no_low_bin_zeroing": max_difference(vocals_full_band, expected),
            "snr_db_no_low_bin_zeroing": snr_db(expected, vocals_full_band),
        })
    return pd.DataFrame(rows)


def check_against_gui(gui_vocals: Path, input_path: Path, model: str):
    gui_instrumental = Path(str(gui_vocals).replace("(Vocals)", "(Instrumental)"))
    onnx_path = MDX_DIR / f"{model}.onnx"
    ours = separate(load_mix(input_path), onnx_path)
    passed = True
    for stem, gui_path in (("Vocals", gui_vocals), ("Instrumental", gui_instrumental)):
        gui = sf.read(str(gui_path), dtype="float32")[0].T
        difference = max_difference(ours[stem], gui)
        ok = gui.shape == ours[stem].shape and difference <= GUI_TOLERANCE
        passed &= ok
        print(f"{stem:13} GUI {gui.shape} vs ours {ours[stem].shape}: max difference "
              f"{difference:.2e} ({difference / LSB:.1f} LSB), SNR {snr_db(gui, ours[stem]):.1f} dB "
              f"-> {'OK' if ok else 'DIFFERENT'}")
    print(f"\nWithin {GUI_TOLERANCE / LSB:.0f} LSB of the GUI: {'yes' if passed else 'no'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gui-vocals", type=Path, help="a <name>_(Vocals).wav written by the UVR GUI with the benchmark")
    parser.add_argument("--input", type=Path, help="the audio file given to the GUI")
    parser.add_argument("--model", default=MODELS[0], help="model used in the GUI (default: the benchmark)")
    args = parser.parse_args()

    if args.gui_vocals:
        print("3. Benchmark: our output vs the UVR GUI\n")
        check_against_gui(args.gui_vocals, args.input, args.model)
        return

    clip_dirs = sorted(TEST_DIR.iterdir())
    RESULTS_DIR.mkdir(exist_ok=True)

    print("1. Our pipeline vs UVR's own demix/run_model code\n")
    uvr = check_against_uvr_code(clip_dirs)
    uvr.to_csv(RESULTS_DIR / "inference_vs_uvr_code.csv", index=False)
    summary = uvr.groupby(["model", "stem"]).agg(
        songs=("song", "count"),
        all_same_length=("same_length", "all"),
        worst_max_difference=("max_difference", "max"),
    )
    summary["worst_in_lsb"] = summary["worst_max_difference"] / LSB
    print("\n" + summary.to_string(float_format="{:.2e}".format))

    print("\n2. Benchmark vocals output vs (L+R)/2\n")
    centre = check_benchmark_is_centre(clip_dirs)
    centre.to_csv(RESULTS_DIR / "benchmark_vs_centre.csv", index=False)
    print(centre.drop(columns="song").describe().loc[["min", "50%", "max"]].to_string())


if __name__ == "__main__":
    main()
