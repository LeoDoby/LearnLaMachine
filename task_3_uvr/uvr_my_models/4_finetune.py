"""Step 4: fine-tune a pre-trained UVR MDX-Net model on degraded audio (2.3.3).

Usage (from task_3_uvr/uvr_my_models):
    uv run 4_finetune.py                                    # HQ_3 on phone recordings, defaults below
    uv run 4_finetune.py --name HQ3_FT_Both --dataset both --lr 1e-5
    uv run 4_finetune.py --freeze encoder --steps 600
    uv run 4_finetune.py --export-only HQ3_FT_Phone         # re-export a trained run
Needs: 0_download_data.py, 5_degrade_data.py, and the base model's ONNX file
in UVR's MDX-Net folder (UVR-MDX-NET-Inst_HQ_3.onnx by default).

Converts the base model to PyTorch, trains it on 80 of the 94 MUSDB18-7
training songs (phone versions by default), validates it every --eval-every
steps on the other 14 songs (clean and phone) with UVR's own pipeline, keeps
the checkpoint with the best instrumental SDR on the training data's version
of the validation songs (step 0 = the base model), see src/finetuning.py.
Writes:
    results/runs/<name>/config.json, steps.csv, history.csv, curves.png, summary.json
    uvr_my_models/checkpoints/<name>/best.pt                    (git-ignored, 67 MB)
    <UVR>/models/MDX_Net_Models/<name>.onnx + model_data/<hash>.json
The model then appears in the GUI under MDX-Net (keep Segment Size = 256), and
`uv run 6_evaluate.py <name>` scores it on the test set.
Follow it live with `uv run 3c_watch_training.py <name>`.
"""

import argparse
import json

from src.finetuning import Config, export_run, finetune, load_run
from src.training import DATASETS


def parse_args():
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", default=defaults.name, help="run name = ONNX file name in UVR")
    parser.add_argument("--base-model", default=defaults.base_model,
                        help="an ONNX file of UVR's MDX-Net folder, without .onnx")
    parser.add_argument("--dataset", default=defaults.dataset, choices=list(DATASETS))
    parser.add_argument("--n-train-clips", type=int, default=None, help="default: the 80 training songs")
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--crop-frames", type=int, default=defaults.crop_frames,
                        help="frames per training crop, a multiple of 32")
    parser.add_argument("--no-remix", action="store_true", help="keep each song's own accompaniment")
    parser.add_argument("--gain", action="store_true", help="random gain of +-6 dB per stem")
    parser.add_argument("--channel-swap", action="store_true", help="random L/R swap per stem")
    parser.add_argument("--freeze", default=defaults.freeze, choices=["none", "encoder"],
                        help="encoder: train only the decoder (from the first upsampling on)")
    parser.add_argument("--loss", default=defaults.loss, choices=["mse", "l1"],
                        help="mse: aligned with the SDR (default); l1: the first runs ft_*")
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--log-every", type=int, default=defaults.log_every)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: all)")
    parser.add_argument("--no-export", action="store_true", help="do not export the model to UVR")
    parser.add_argument("--export-only", metavar="RUN", help="export a trained run and exit")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.export_only:
        config, _, _ = load_run(args.export_only)
        export_run(config)
        return
    if args.crop_frames % 32:
        raise SystemExit("--crop-frames must be a multiple of 32")
    config = Config(
        name=args.name, base_model=args.base_model, dataset=args.dataset,
        n_train_clips=args.n_train_clips, steps=args.steps, batch_size=args.batch_size,
        lr=args.lr, crop_frames=args.crop_frames, remix=not args.no_remix, gain=args.gain,
        channel_swap=args.channel_swap, freeze=args.freeze, loss=args.loss,
        eval_every=args.eval_every,
        log_every=args.log_every, seed=args.seed, threads=args.threads,
        export=not args.no_export,
    )
    print(json.dumps(finetune(config), indent=2))


if __name__ == "__main__":
    main()
