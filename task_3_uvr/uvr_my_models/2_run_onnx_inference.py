"""Step 2: separate songs with an MDX-Net ONNX model, as the UVR GUI does, from a script.

Usage (from task_3_uvr/uvr_my_models):
    uv run 2_run_onnx_inference.py                                   # benchmark, 50 test clips
    uv run 2_run_onnx_inference.py --model UVR-MDX-NET-Inst_HQ_3     # another model
    uv run 2_run_onnx_inference.py song.wav other_song.wav           # your own files
Needs: the ONNX file and its settings in UVR's MDX-Net folder
(1_create_benchmark_model.py for the benchmark).

The model settings are read the way UVR reads them (MD5 of the file -> JSON),
and the separation follows separate.py step by step: see src/uvr_inference.py.
For each input it writes, like the GUI (16-bit WAV):
    uvr_my_models/outputs/<model>/<name>_(Vocals).wav
    uvr_my_models/outputs/<model>/<name>_(Instrumental).wav
where <name> is the clip folder for MUSDB files (all called mixture.wav),
the file name otherwise.
"""

import argparse
import time
from pathlib import Path

from src.data_preparation import TEST_DIR
from src.model_saving import MDX_DIR
from src.uvr_inference import MdxSettings, load_mix, save_stem, separate

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"  # git-ignored


def output_name(audio_path: Path):
    return audio_path.parent.name if audio_path.stem == "mixture" else audio_path.stem


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("inputs", nargs="*", type=Path,
                        help="audio files (44.1 kHz WAV); default: the 50 MUSDB test mixtures")
    parser.add_argument("--model", default="Benchmark_CentreChannel",
                        help="ONNX file name in UVR's MDX-Net folder, without .onnx")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: uvr_my_models/outputs/<model>")
    return parser.parse_args()


def main():
    args = parse_args()
    onnx_path = MDX_DIR / f"{args.model}.onnx"
    inputs = args.inputs or sorted(TEST_DIR.glob("*/mixture.wav"))
    output_dir = args.output_dir or OUTPUTS_DIR / args.model

    settings = MdxSettings.of(onnx_path)
    print(f"Model: {onnx_path}")
    print(f"Settings read from UVR's model_data: {settings}")
    print(f"{len(inputs)} file(s) -> {output_dir}\n")

    start = time.perf_counter()
    for audio_path in inputs:
        stems = separate(load_mix(audio_path), onnx_path)
        for stem_name, stem in stems.items():
            save_stem(output_dir / f"{output_name(audio_path)}_({stem_name}).wav", stem)
        print("separated", output_name(audio_path))
    print(f"\nDone in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
