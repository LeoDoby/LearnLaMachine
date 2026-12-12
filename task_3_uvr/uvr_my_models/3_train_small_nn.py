"""Step 3: train a small vocal-separation network from scratch and add it to UVR (2.3.2).

Usage (from task_3_uvr/uvr_my_models):
    uv run 3_train_small_nn.py                                  # U-Net mask, defaults below
    uv run 3_train_small_nn.py --name SmallNN_ConvMask --architecture conv_mask
    uv run 3_train_small_nn.py --dataset musdb7_phone --steps 2000 --gain --channel-swap
    uv run 3_train_small_nn.py --export-only SmallNN_UnetMask   # re-export a trained run
Needs: 0_download_data.py (and 5_degrade_data.py for --dataset musdb7_phone / both).

Trains on 80 of the 94 MUSDB18-7 training songs, validates on the other 14
(clean and phone versions) with UVR's own inference pipeline, keeps the
checkpoint with the best validation SDR (src/training.py). Writes:
    results/runs/<name>/config.json, history.csv, curves.png, summary.json
    uvr_my_models/checkpoints/<name>/best.pt                    (git-ignored)
    <UVR>/models/MDX_Net_Models/<name>.onnx + model_data/<hash>.json
The model then appears in the GUI under MDX-Net (keep Segment Size = 256),
and can be scored on the test set with `uv run 6_evaluate.py <name>`.
"""

import argparse
import json

from src.models import ARCHITECTURES
from src.training import DATASETS, Config, export_run, load_run, train


def parse_args():
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", default=defaults.name, help="run name = ONNX file name in UVR")
    parser.add_argument("--architecture", default=defaults.architecture, choices=ARCHITECTURES)
    parser.add_argument("--width", type=int, default=defaults.width, help="channels of the first layer")
    parser.add_argument("--depth", type=int, default=defaults.depth, help="conv_mask: number of layers")
    parser.add_argument("--levels", type=int, default=defaults.levels, help="unet_*: number of levels")
    parser.add_argument("--dataset", default=defaults.dataset, choices=list(DATASETS))
    parser.add_argument("--n-train-clips", type=int, default=None, help="default: the 80 training songs")
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--crop-frames", type=int, default=defaults.crop_frames)
    parser.add_argument("--no-remix", action="store_true", help="keep each song's own accompaniment")
    parser.add_argument("--gain", action="store_true", help="random gain of +-6 dB per stem")
    parser.add_argument("--channel-swap", action="store_true", help="random L/R swap per stem")
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--log-every", type=int, default=defaults.log_every,
                        help="a progress line every N steps")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: all)")
    parser.add_argument("--no-export", action="store_true", help="do not export the model to UVR")
    parser.add_argument("--export-only", metavar="RUN", help="export a trained run and exit")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.export_only:
        config, _ = load_run(args.export_only)
        export_run(config)
        return
    config = Config(
        name=args.name, architecture=args.architecture, width=args.width, depth=args.depth,
        levels=args.levels, dataset=args.dataset, n_train_clips=args.n_train_clips,
        steps=args.steps, batch_size=args.batch_size, lr=args.lr, crop_frames=args.crop_frames,
        remix=not args.no_remix, gain=args.gain, channel_swap=args.channel_swap,
        eval_every=args.eval_every, log_every=args.log_every, seed=args.seed, threads=args.threads,
        export=not args.no_export,
    )
    print(json.dumps(train(config), indent=2))


if __name__ == "__main__":
    main()
