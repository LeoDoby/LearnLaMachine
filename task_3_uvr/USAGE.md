# Task 3 - Vocal Removal with UVR (MDX-Net)

## Objective

Build, train and evaluate models that separate the vocals from the
accompaniment of a song, and load them in
[Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui)
(UVR) as MDX-Net models.

## Requirements

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and the
  dependencies of `pyproject.toml`, CPU PyTorch included)
- A clone of UVR next to the scripts, in `task_3_uvr/ultimatevocalremovergui`
  (not versioned), with `UVR-MDX-NET-Inst_HQ_3.onnx` in
  `models/MDX_Net_Models/`. Set the `UVR_DIR` environment variable to use
  another UVR install.

ffmpeg is not needed on the system: it comes from the `imageio-ffmpeg`
package.

## Running the Scripts

Run these commands **from `task_3_uvr/uvr_my_models`**, in this order.

### 0. Download the data

```powershell
uv run 0_download_data.py
```

Downloads MUSDB18-7 (147 MB) and writes
`data/musdb7/{train,test}/<song>/{mixture,vocals,accompaniment}.wav`
(94 training clips, 50 test clips).

### 1. CentreChannel benchmark (#18)

```powershell
uv run 1_create_benchmark_model.py
```

Exports the benchmark (vocals = `(L+R)/2`, no parameters) to
`ultimatevocalremovergui/models/MDX_Net_Models/Benchmark_CentreChannel.onnx`
and writes its settings JSON in `model_data/`.

```powershell
uv run 1b_analyse_centre_channel.py
```

Checks the ONNX file against `(L+R)/2`, measures on the 50 test clips how
much of the vocals and of the accompaniment lies in the centre, and saves:

- `results/centre_channel_stats.csv`
- `figures/centre_channel_analysis.png`

### 2. Model input format (#19)

```powershell
uv run 1c_plot_input_format.py
```

Prints the input format of our models and of `UVR-MDX-NET-Inst_HQ_3` (read
from UVR's settings files), and saves:

- `figures/input_spectrograms.png`: mixture / vocals / accompaniment of one
  chunk, as the model sees it
- `figures/input_format.png`: STFT resolution of our models vs HQ_3, and how
  UVR cuts a song into chunks

### 3. Inference from a script, like the GUI (#20)

```powershell
uv run 2_run_onnx_inference.py
```

Separates the 50 test mixtures with the benchmark exactly as the GUI would
(same settings lookup, chunking, STFT, cross-fade and 16-bit WAV output) and
writes `uvr_my_models/outputs/<model>/<song>_(Vocals).wav` and
`_(Instrumental).wav` (git-ignored). Options:

- `--model UVR-MDX-NET-Inst_HQ_3`: any model of UVR's MDX-Net folder
- `song.wav other.wav`: your own files (44.1 kHz WAV) instead of the test set

```powershell
uv run 2b_check_inference.py
```

Runs UVR's own `demix` / `run_model` code (read from the clone's
`separate.py`) next to ours, for the benchmark and HQ_3, and checks that the
benchmark's vocals output is `(L+R)/2`. Saves
`results/inference_vs_uvr_code.csv` and `results/benchmark_vs_centre.csv`.

After a GUI run (see below), compare the GUI's files with ours:

```powershell
uv run 2b_check_inference.py --gui-vocals "<UVR output folder>\1_mixture_(Vocals).wav" --input "data\musdb7\test\<song>\mixture.wav"
```

### 4. Degraded test set and SDR baselines (#21)

```powershell
uv run 5_degrade_data.py
```

Writes a "phone recording" copy of every clip (random room reverb, then a
100-300 Hz / 3-5 kHz band-pass, one draw per clip, reproducible) in
`data/musdb7_phone/{train,test}/<song>/`, with the settings used in
`degradation.json`. About 20 s.

```powershell
uv run 6_evaluate.py
```

Separates the 50 test clips, clean and degraded, with the three baselines
(mixture as the estimate, the benchmark, `UVR-MDX-NET-Inst_HQ_3`), scores
each stem with plain SDR and BSSEval v4 SDR (museval), and saves:

- `results/sdr_scores.csv`: one row per model, test set, clip and stem
- `results/sdr_summary.md`: median and mean over the clips
- `figures/sdr_baselines.png`: per-clip BSS SDR of each baseline

About 15 minutes on CPU, mostly HQ_3 and BSSEval. To score another model
of UVR's MDX-Net folder and add it to the same files:
`uv run 6_evaluate.py <model name>` (`--datasets musdb7_phone` for one test
set only, `--summary` to rebuild the table and figure only).

### 5. Audio examples

```powershell
uv run 7_audio_examples.py
```

Picks three test clips from the results of steps 1 and 4 (where the
benchmark works best, where it works worst, and a clip typical of HQ_3) and
writes, for the clean and the phone test sets, the mixture, the reference
stems and both stems of the benchmark and of HQ_3 as MP3 files in
`audio_examples/<clean|phone>/<rank>_<clip>/` (about 7 MB, versioned), with
an index `audio_examples/README.md` giving the BSS SDR of each file. About
1 minute. `--models ... my_model` adds a model of UVR's MDX-Net folder.

### 6. Small network trained from scratch (2.3.2)

Training runs on the CPU. Each training step processes 8 crops of 1.5 s;
every 100 steps the model separates the 14 validation songs (clean and
phone) with UVR's pipeline. Watch `s_per_step` and `eval_s` in the log
to estimate the duration of a run on your machine.

One run, exported to UVR:

```powershell
uv run 3_train_small_nn.py
```

Trains the reference model (U-Net mask, 623k parameters, 600 steps) and
writes `results/runs/SmallNN_UnetMask/` (config, history, curves, summary),
the best checkpoint in `uvr_my_models/checkpoints/` (git-ignored) and
`SmallNN_UnetMask.onnx` + its settings JSON in UVR's MDX-Net folder.
`uv run 3_train_small_nn.py --help` lists the options (architecture,
dataset, number of songs, augmentation, steps, threads).

The comparison (10 runs of 600 steps, 2 at a time, resumable):

```powershell
uv run 3b_experiments.py
```

Change `--jobs` (runs in parallel) and `--threads` (torch threads per
run), or run one group at a time: `--groups arch`, `aug` or `data`.
Writes `results/small_nn_experiments.{csv,md}`,
`figures/small_nn_experiments.png` and `figures/small_nn_curves.png`.

**Follow the training live.** `3_train_small_nn.py` prints a line every
10 steps (`--log-every`): step, loss and its moving average, s/step,
elapsed time, ETA and the best validation SDR so far, plus the scores of each
validation. With `3b_experiments.py` these lines go to
`results/runs/<name>/train.log`; follow one in another terminal:

```powershell
Get-Content -Wait -Tail 20 "..\results\runs\ref\train.log"
```

For a live graph (train loss and validation SDR of the 4 most recent runs,
redrawn every 10 s, with a status table in the terminal), open a second
terminal in `uvr_my_models`:

```powershell
uv run 3c_watch_training.py
```

Options: run names to choose them (`uv run 3c_watch_training.py ref
arch_conv_mask`), `--all`, `--interval 30`, `--once` (saves
`results/runs/live.png` and exits, without a window). Closing the window
does not stop the training. While a run trains, `results/runs/<name>/`
also holds `steps.csv` (loss of every step), `history.csv` and `curves.png`,
updated at each validation.

Then retrain the best configuration longer, export it to UVR, score it on
the test set and add it to the audio examples:

```powershell
uv run 3b_experiments.py --final --final-steps 2000
```

```powershell
uv run 6_evaluate.py SmallNN_UnetMask
```

```powershell
uv run 7_audio_examples.py --models Benchmark_CentreChannel UVR-MDX-NET-Inst_HQ_3 SmallNN_UnetMask
```

(Replace `SmallNN_UnetMask` with the name `--final` prints, e.g.
`SmallNN_ConvMask` if the small CNN wins.)

### 7. Fine-tuning HQ_3 on degraded audio (2.3.3)

Converts `UVR-MDX-NET-Inst_HQ_3.onnx` to PyTorch (16.7 M weights, all
trainable), fine-tunes it on the phone recordings and validates it every
50 steps on the 14 validation songs (clean and phone, both stems) with UVR's
pipeline. On a 22-core CPU: about 6 s per step (4 crops of 1.5 s) and
2.5 minutes per validation, so about 45 minutes for 300 steps.

One run, exported to UVR as `HQ3_FT_Phone`:

```powershell
uv run 4_finetune.py
```

`uv run 4_finetune.py --help` lists the options (learning rate, frozen
encoder, dataset, augmentation, steps, base model).

The comparison (6 runs of 300 steps, 2 at a time, about 4 hours, resumable):

```powershell
uv run 4b_finetune_experiments.py --jobs 2
```

Writes `results/finetune_experiments.{csv,md}` (validation SDR of each run
and its gain over HQ_3) and `figures/finetune_experiments.png`. Follow it
live with `uv run 3c_watch_training.py` (instrumental SDR for these runs) or
`Get-Content -Wait -Tail 20 "..\results\runs\ft_ref\train.log"`.

These first 6 runs used an L1 loss and none beat HQ_3 (best step 0 for all).
The L1 on the spectrogram is not aligned with the SDR (see
`experiment_results.md`, section 7), so the loss is now MSE by default
(`--loss mse`, `--loss l1` for the old runs). The 3 MSE runs (`ft_mse`,
`ft_mse_lr_1e-6`, `ft_mse_clean_phone`, about 1h30-2h; the L1 runs already
done are skipped):

```powershell
uv run 4b_finetune_experiments.py --groups mse --jobs 2
```

The MSE runs lose less than the L1 runs but none beats HQ_3 either (best
step 0 for all 9 runs; analysis in `experiment_results.md`, section 7), so
the steps below were not run: they only make sense once a run beats HQ_3.

Then retrain the best setting for 600 steps, export it and score it:

```powershell
uv run 4b_finetune_experiments.py --final
```

```powershell
uv run 6_evaluate.py HQ3_FT_Phone
```

```powershell
uv run 7_audio_examples.py --models Benchmark_CentreChannel UVR-MDX-NET-Inst_HQ_3 SmallNN_UnetMask HQ3_FT_Phone
```

A checkpoint of HQ_3 weighs 67 MB (`uvr_my_models/checkpoints/`,
git-ignored).

## Test the benchmark in the UVR GUI

The GUI used for the project is the UVR v5.6 application from the official
Windows installer. It is installed apart from this project's uv environment:
UVR's source pins old packages (e.g. `torch==1.9.0+cu111`) that do not
install on Python 3.12, so the clone is used for its code and model folder,
and the installed application for the GUI. Install the benchmark in it:

```powershell
$env:UVR_DIR = "$env:LOCALAPPDATA\Programs\Ultimate Vocal Remover"; uv run 1_create_benchmark_model.py
```

(Adapt the path if UVR is installed elsewhere: it is the folder that
contains `models\MDX_Net_Models`.)

In UVR:
1. Process Method = **MDX-Net**, model = **Benchmark_CentreChannel**.
2. Keep **Segment Size = 256**: with another value UVR converts the ONNX
   file to PyTorch instead of running it directly. Keep the other MDX-Net
   options at their defaults (Overlap = Default, Spectral Inversion off,
   output WAV 16-bit): `2_run_onnx_inference.py` reproduces these.
3. Select a song (e.g. a `mixture.wav` of `data/musdb7/test`) and an output
   folder, then **Start Processing**.
4. Expected outputs: `1_mixture_(Vocals).wav` (a mono version of the song)
   and `1_mixture_(Instrumental).wav` (the song without its centre). The GUI
   prefixes the file number.
5. Compare them with our script (`2b_check_inference.py --gui-vocals ...`,
   see section 3 above), in the same terminal so that `UVR_DIR` still points
   to the installed UVR.

## Results Summary

| CentreChannel benchmark (50 test clips, median) | Result |
|---|---:|
| Vocals energy in the centre | 92.1 % |
| Accompaniment energy in the centre | 90.7 % |
| Gain of the vocals output vs mixture | -0.01 dB |
| Gain of the instrumental output vs mixture | +0.10 dB |

**Interpretation:** vocals are centred, but so are the bass and drums: on
average the benchmark separates nothing. It works only when the vocals are
dry mono (one clip loses 113 dB of vocals in the instrumental) and fails when
they are stereo.

| Input format | Our models | Inst_HQ_3 |
|---|---:|---:|
| `n_fft` | 4096 | 6144 |
| `dim_f` | 2048 | 3072 |
| `dim_t` | 256 | 256 |
| Bin spacing | 10.8 Hz | 7.2 Hz |
| Primary stem | Vocals | Instrumental |

| Median BSS SDR, 50 test clips (dB) | Clean vocals | Clean instr. | Phone vocals | Phone instr. |
|---|---:|---:|---:|---:|
| Mixture as the estimate | -4.61 | 4.61 | 0.62 | -0.62 |
| Benchmark CentreChannel | -4.09 | 0.31 | 0.57 | 0.18 |
| SmallNN_UnetMask (from scratch, 0.62 M params) | 4.36 | 9.10 | 4.75 | 4.66 |
| UVR-MDX-NET-Inst_HQ_3 | **10.39** | **15.06** | **9.42** | **9.44** |

**Interpretation:** the benchmark is at the level of doing nothing; HQ_3 is
about 15 dB above it on clean clips. Our small network trained from scratch
(2.3.2) is about 8.5 dB above the benchmark and 6 dB below HQ_3 on clean
clips. On phone recordings HQ_3 loses most on the instrumental (-5.6 dB per
clip, median): the gap that fine-tuning (#27) must close.

## Further Details

See [experiment_results.md](experiment_results.md) for the full method,
results, observations and research notes.
