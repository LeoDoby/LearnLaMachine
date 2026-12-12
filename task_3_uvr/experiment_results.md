# Task 3 - UVR Experiment Results

Dataset: MUSDB18-7 (free 7-second preview of MUSDB18), 94 training clips and
50 test clips, 44.1 kHz stereo. Each clip is split into `mixture`, `vocals`
and `accompaniment = mixture - vocals` (`0_download_data.py`).

## 1. CentreChannel Benchmark Model (#18)

**Objective:** Build a model with zero parameters, load it in UVR, and explain
why `(L+R)/2` is a (poor) estimate of the vocals.

### What the model does

`1_create_benchmark_model.py` exports `CentreChannel` to ONNX and writes its
settings in UVR (`model_data/<md5 of the file>.json`):

| Setting | Value | Meaning |
|---|---:|---|
| `mdx_n_fft_scale_set` | 4096 | STFT window (samples) |
| `mdx_dim_f_set` | 2048 | frequency bins given to the model |
| `mdx_dim_t_set` | 8 | 2^8 = 256 frames per chunk |
| `primary_stem` | Vocals | the model outputs the vocals |
| `compensate` | 1.0 | no rescaling of the output |

The network receives the spectrogram `[batch, 4, 2048, 256]` (L-real, L-imag,
R-real, R-imag) and returns `M = (L+R)/2` in both channels. UVR then computes
the second stem itself: `instrumental = mixture - vocals = (S, -S)` with
`S = (L-R)/2`.

The STFT is linear, so averaging the spectrograms of L and R is exactly the
same as averaging the waveforms. `1b_analyse_centre_channel.py` checks it:
running the ONNX file with onnxruntime on one chunk and inverting the STFT
gives `(L+R)/2` with a maximum error of **5.9e-6**, which comes from the
highest frequency bin (22 050 Hz), dropped by `dim_f` and put back as zeros.

### Why (L+R)/2 approximates the vocals

Any stereo signal can be rewritten as a centre part and a side part:

```
M = (L + R) / 2      S = (L - R) / 2      L = M + S,  R = M - S
```

In most pop mixes the lead vocal is recorded with one microphone (a mono
source) and panned to the centre: the same signal goes to L and R, so it is
entirely in `M` and cancels in `S`. Guitars, keyboards and stereo reverbs are
often panned left or right, so they partly live in `S`.

Since `mixture = vocals + accompaniment` and M/S are linear:

```
vocals output       = M_vocals + M_accompaniment
instrumental output = S_vocals + S_accompaniment
```

The benchmark therefore works only as far as the vocals are in `M` **and**
the accompaniment is in `S`. This is the old "karaoke" trick of hi-fi
systems: the useful output is actually the instrumental `S`, which removes
anything perfectly centred.

### Measurement on the 50 test clips

**Configuration:** `uv run 1b_analyse_centre_channel.py`. For each clip and
stem, share of the energy in the centre `|M|² / (|M|² + |S|²)`, and the
vocals-to-accompaniment ratio (dB) in the mixture and in both outputs. The
"gain" is that ratio minus the mixture's, on the same clip.

| Metric (median over 50 clips) | Result |
|---|---:|
| Vocals energy in the centre | 92.1 % |
| Accompaniment energy in the centre | 90.7 % |
| Vocals-to-accompaniment ratio, mixture | -4.5 dB |
| Gain of the vocals output (L+R)/2 | -0.01 dB |
| Gain of the instrumental output (L-R)/2 | +0.10 dB (more vocals) |
| Clips where the vocals output improves on the mixture | 24 / 50 |
| Clips where the instrumental output has less vocals than the mixture | 24 / 50 |
| Clips where vocals are more centred than the accompaniment | 24 / 50 |

| Band | Vocals in the centre | Accompaniment in the centre |
|---|---:|---:|
| 20 - 250 Hz | 91.9 % | 91.7 % |
| 250 - 4000 Hz | 86.4 % | 74.3 % |
| 4000 - 22050 Hz | 84.3 % | 77.4 % |

(Band values are the mean of the per-bin shares of the curve in the figure.)

**Visualization:** `figures/centre_channel_analysis.png`

#### Observations

- Vocals are indeed centred (92 %), which is why `(L+R)/2` "contains" the
  vocals. But the accompaniment is almost as centred (91 %): bass, kick and
  snare are mixed in the centre too, and dominate the energy below 250 Hz.
- With centre shares `c_v` and `c_a`, the gains are `10·log10(c_v / c_a)` for
  the vocals output and `10·log10((1-c_v) / (1-c_a))` for the instrumental
  output. Both shares are close to 1, so the vocals output barely changes
  (between -4.7 and +1.7 dB): **`(L+R)/2` is a mono downmix, not a vocal
  isolator.** The instrumental output, on the other hand, depends on the
  small side parts and can vary a lot.
- When the vocals are perfectly mono and centred, the instrumental output is
  excellent: `Hollow Ground - Ill Fate` has 100.0 % centred vocals and the
  vocals drop by **113 dB** in `S` (complete cancellation).
  `Louis Cressy Band - Good Time` loses 27.5 dB of vocals.
- When the vocals have a stereo reverb, double-tracking or backing vocals, it
  fails: `BKS - Bulldozer` has only 30 % of its vocals in the centre, and the
  instrumental output has 7.4 dB *more* vocals than the mixture.
- Between 250 Hz and 4 kHz, where the voice has most of its harmonics, vocals
  are clearly more centred than the accompaniment (86 % vs 74 %): this is the
  only region where the benchmark has an edge.
- `S` also removes everything centred in the accompaniment: the instrumental
  output loses most of the bass and kick (92 % of the accompaniment below
  250 Hz is in the centre).
- Above about 16 kHz both curves are flat: MUSDB18-7 is AAC-encoded, and the
  encoder cuts the highest frequencies, so there is almost no signal there.

#### Conclusion

The benchmark relies on one mixing convention (lead vocal panned centre) and
nothing else. It separates almost nothing on average (median gain ≈ 0 dB),
works perfectly on dry mono vocals, and fails on stereo vocals. It is a
useful lower bound for the trained models: a model must beat it to show it
has learnt something beyond panning.

#### Test in the UVR GUI

To be done by hand (see `USAGE.md`, "Test the benchmark in the UVR GUI"):
the model must appear under MDX-Net as `Benchmark_CentreChannel`, and
processing a song must write `<song>_(Vocals).wav` and
`<song>_(Instrumental).wav`. Expected result: the vocals file sounds like a
mono version of the song, the instrumental file like the song without the
centre (no lead vocal, little bass).

---

## 2. Model Input Format (#19)

**Objective:** Understand and show what an MDX-Net model receives from UVR:
chunks, STFT, `dim_f`, `dim_t`, and the settings of `UVR-MDX-NET-Inst_HQ_3`.

**Configuration:** `uv run 1c_plot_input_format.py`. The HQ_3 values are not
copied from the issue: the script reads them from UVR's
`model_data/model_data.json` through the model's hash
(`55657dd70583b0fedfba5f67df11d711`), and the ONNX file confirms the input
shape `[batch_size, 4, 3072, 256]`.

### From audio to the model input

1. **Chunks.** UVR cuts the song into chunks of `hop × (dim_t - 1)` samples:
   `1024 × 255 = 261 120` samples, **5.92 s**. A model never sees more than
   one chunk at a time, so it has at most 5.92 s of context.
2. **Padding and overlap.** Before cutting, UVR adds `trim = n_fft / 2`
   zeros at the start and enough zeros at the end. A new chunk starts every
   `chunk - n_fft` samples, so consecutive chunks overlap by `n_fft` samples
   and the overlaps are cross-faded with a Hann window. The padding is
   removed at the end (`separate.py`, `SeperateMDX.demix`).
3. **STFT.** Each chunk goes through a Short-Time Fourier Transform: a
   window of `n_fft` samples slides by `hop = 1024` samples (23.2 ms, fixed
   by UVR for MDX-Net). Each window position gives one column (frame), so a
   chunk gives `dim_t = 256` frames. Each frame has `n_fft / 2 + 1`
   frequency bins from 0 Hz to 22 050 Hz.
4. **dim_f.** UVR keeps the first `dim_f` bins, i.e. it drops only the top
   one (22 050 Hz), and puts it back as zeros when inverting the STFT. It
   also sets the 3 lowest bins (0 to 21.5 Hz with our settings, 0 to
   14.4 Hz for HQ_3) to zero before the model
   (`separate.py`, `run_model`).
5. **4 channels.** The complex values of the left and right channels are
   split into real and imaginary parts: `[batch, 4, dim_f, dim_t]`
   (L-real, L-imag, R-real, R-imag). The model returns the same shape: the
   spectrogram of its primary stem.

### Our settings vs UVR-MDX-NET-Inst_HQ_3

| | Our models | Inst_HQ_3 |
|---|---:|---:|
| `n_fft` (window) | 4096 samples (92.9 ms) | 6144 samples (139.3 ms) |
| `hop` | 1024 samples (23.2 ms) | 1024 samples (23.2 ms) |
| Bins `n_fft/2 + 1` | 2049 | 3073 |
| `dim_f` (bins kept) | 2048 | 3072 |
| Bin spacing | 10.77 Hz | 7.18 Hz |
| Highest bin kept | 22 039 Hz | 22 043 Hz |
| `dim_t` (frames) | 256 | 256 |
| Chunk | 261 120 samples (5.92 s) | 261 120 samples (5.92 s) |
| Trim / overlap | 2048 / 4096 samples | 3072 / 6144 samples |
| Input tensor | `[batch, 4, 2048, 256]` | `[batch, 4, 3072, 256]` |
| Primary stem | Vocals | **Instrumental** |
| `compensate` | 1.0 | 1.022 |

**Visualizations:**
- `figures/input_spectrograms.png`: mixture, vocals and accompaniment of one
  chunk of `Triviul feat. The Fiend - Widow` (the test clip with the loudest
  vocals), left channel, magnitude in dB, frequency on a log scale. The
  right and top axes give the same plot in the model's units (bin index,
  frame index).
- `figures/input_format.png`: the same mixture with our STFT and with
  HQ_3's, zoomed on 0-1000 Hz; and the chunk layout of a 20 s song.

#### Observations

- The vocals appear as stacks of curved harmonics (the melody) between
  about 200 Hz and 5 kHz; the accompaniment shows straight horizontal lines
  (held notes) and vertical lines (drum hits) from the lowest frequencies.
  This is the visual pattern the network has to learn to separate.
- Both settings cover the same 0-22 kHz range: a larger `dim_f` does **not**
  mean higher frequencies, it means **finer** frequency bins (7.2 Hz instead
  of 10.8 Hz). The price is a longer window (139 ms instead of 93 ms), so
  drum hits are slightly more blurred in time. The `hop` is the same, so both
  models get one frame every 23.2 ms.
- HQ_3's primary stem is **Instrumental**: the model outputs the
  accompaniment and UVR computes `vocals = mixture - instrumental`. Our
  models do the opposite. To compare them, the same stem must be read from
  both outputs.
- `compensate = 1.022`: UVR multiplies HQ_3's output by 1.022, a gain tuned
  by its author; ours is 1.0.
- The top of the spectrograms (above about 16 kHz) is almost empty: this is
  the AAC encoding of MUSDB18-7, not a property of the STFT.
- The last chunk of a song can be almost entirely padding (chunk 4 in the
  20 s example): UVR's loop starts a chunk as long as its start is inside the
  padded song.

#### Conclusion

An MDX-Net model is an image-to-image network on spectrograms: input and
output are `[batch, 4, dim_f, dim_t]`. Three numbers define the contract with
UVR: `n_fft` (frequency resolution), `dim_f` (number of bins kept) and
`dim_t` (frames per chunk, i.e. the GUI Segment Size). Any network that
respects this contract, with its settings JSON, can be loaded by UVR. A model
trained with one `n_fft` cannot be run with another: the bins would not mean
the same frequencies.

---

## 3. ONNX Inference from a Script, Like the GUI (#20)

**Objective:** Separate songs with an MDX-Net ONNX model in Python, with the
same chunking, onnxruntime inference and inverse STFT as UVR. The GUI stays
the reference: the script gives the same files, so the evaluation of issue
#21 can score every model on all test clips in one command.

**Configuration:**
- `src/uvr_inference.py`: the pipeline (`MdxSettings`, `run_chunk`,
  `demix`, `separate`), written from `separate.py` (`SeperateMDX`, UVR v5.6,
  commit `4e2f28e`) with the GUI's default options: Segment Size = `dim_t`,
  Overlap = Default, Spectral Inversion off, no denoise, no pitch shift,
  16-bit WAV output without normalisation.
- `uv run 2_run_onnx_inference.py [--model NAME] [files]`: writes
  `<song>_(Vocals).wav` and `<song>_(Instrumental).wav` like the GUI.
- `uv run 2b_check_inference.py`: the checks below.

### How UVR separates a song (what the script reproduces)

1. **Settings:** MD5 of the last 10 MB of the ONNX file -> `model_data`
   JSON -> `n_fft`, `dim_f`, `dim_t`, primary stem, `compensate`.
2. **Padding:** `n_fft / 2` zeros before the song, and enough zeros after it
   for the last chunk.
3. **Chunks:** 261 120 samples each, one every `chunk - n_fft` samples.
   The last chunk is completed with zeros.
4. **Per chunk:** STFT -> the 3 lowest bins set to 0 -> ONNX model ->
   inverse STFT (top bin put back as 0).
5. **Cross-fade:** each chunk's output is multiplied by a Hann window over
   the whole chunk; the sum is divided by the sum of the windows.
6. **Stems:** the padding is removed; primary stem = output × `compensate`;
   secondary stem = mixture − primary stem, in the time domain.

### Verification

The pipeline is checked in three ways: against UVR's own code, against the
expected output of the benchmark, and against files written by the UVR GUI
(the installed v5.6 application).

| Check | Songs | Result |
|---|---:|---|
| 1. Ours vs UVR's own `demix` / `run_model` code, Benchmark, both stems | 51 | max difference **0** (bit-identical), same lengths |
| 1. Same, `UVR-MDX-NET-Inst_HQ_3`, both stems | 51 | max difference **0** (bit-identical), same lengths |
| 2. Benchmark vocals output vs `(L+R)/2` | 50 | SNR median 28.7 dB (min 9.2, max 49.6) |
| 2. Same, without zeroing the 3 lowest bins | 50 | SNR median 104.6 dB (min 92.7, max 123.6), max difference ≤ 6.7e-5 |
| 3. Ours vs files written by the GUI | – | to do: run the benchmark in the UVR GUI, then `2b_check_inference.py --gui-vocals` |

The 51 songs are the 50 test clips plus one 56 s song made of 8 of them
joined (10 chunks), to exercise the cross-fades and a shorter last chunk.

#### Observations

- **Check 1:** UVR's two functions are read from the clone's `separate.py`
  and executed unchanged (`ast` extracts them, a stand-in object gives them
  the attributes the GUI would set). Both pipelines run the same operations
  in the same order, so the outputs are equal to the last bit, for our
  model and for UVR's own HQ_3 (other `n_fft`, primary stem Instrumental,
  `compensate` 1.022).
- **Check 2:** the benchmark's vocals output is not exactly `(L+R)/2`:
  UVR sets the 3 lowest bins to 0 before the model. With a 4096-sample Hann
  window these bins cover 0 to 21.5 Hz, and their main lobes reach about
  43 Hz, so part of the kick and bass is removed too. On
  `Tom McKenzie - Directions`, 35 % of the centre's energy is below 40 Hz,
  hence an SNR of only 9.2 dB. Without the zeroing, the difference drops to
  float32 rounding (SNR median 104.6 dB, at most 6.7e-5, about 2 LSB): the
  chunking and cross-fade themselves lose nothing.
- **A trap found while reading the code:** UVR also computes a
  "Match Freq Cut-off" version of the mixture (`raw_mix`), but uses it only
  when Spectral Inversion is on. With the defaults the instrumental is
  simply `mixture - vocals`. A first version of the script used `raw_mix`
  and would not have matched the GUI.
- The zeroed low bins also explain why the benchmark's instrumental output
  keeps the sub-bass: `mixture - vocals` gives back everything the vocals
  output lost below ~40 Hz.

#### Conclusion

`src/uvr_inference.py` reproduces UVR's MDX-Net separation bit for bit
against UVR's own code, for our model and for HQ_3. Issue #21 can use it to
evaluate any MDX-Net model on the whole test set. The last criterion of the
issue, comparing with files written by the GUI, is done with the installed
UVR application (`2b_check_inference.py --gui-vocals ...`, see USAGE.md);
the expected difference is at most a few 16-bit steps.

---

## 4. SDR Computation and Baselines (#21)

**Objective:** Implement plain SDR and BSSEval v4 SDR, and score three
baselines on the 50 test clips, clean and degraded: the mixture as the
estimate, the benchmark, and `UVR-MDX-NET-Inst_HQ_3`.

**Configuration:**
- `uv run 5_degrade_data.py`: degraded copy of every clip
  (`src/degradation.py`).
- `uv run 6_evaluate.py`: separation with `src/uvr_inference.py` (the
  pipeline of #20, identical to UVR's code), scores with `src/metrics.py`.
- Per-clip scores: `results/sdr_scores.csv` (600 rows: 3 models × 2 test
  sets × 50 clips × 2 stems). Table: `results/sdr_summary.md`.

### The two scores

For a reference stem `s` and its estimate `ŝ` (stereo, in dB, higher is
better):

- **Plain SDR** (the "new SDR" of the Music Demixing Challenge 2021), on the
  whole clip: `10·log10( Σ s² / Σ (s - ŝ)² )`. Only the energy of the error
  counts.
- **BSSEval v4 SDR** (`museval.evaluate`, the SiSEC 2018 / MUSDB18
  standard): the error is split with 512-tap filters into spatial distortion
  (a gain or EQ of the reference), interference (the other stem) and
  artefacts. The SDR counts all three. It is computed on 1 s windows and
  the clip score is the median over the windows.

A check on synthetic signals confirms that a pure gain of 0.5 gives 6.02 dB
with both scores: BSSEval v4 in "images" mode does **not** forgive a gain,
it only tells it apart (in ISR). So the two scores differ mostly through
the 1 s windows: a quiet, badly separated second weighs as much as a loud
one in the median.

Clip scores are aggregated by the **median over the 50 clips** (SiSEC
convention). Two clips have almost no singing (`PR - Happy Daze`,
`PR - Oh No`: the vocals are 30 to 40 dB below the accompaniment) and give
meaningless vocal scores down to -40 dB; the median is not affected by them.

### The degraded test set

`5_degrade_data.py` simulates a song recorded with a phone in a room. For
each clip, one random draw (seeded with the clip name, so a new run gives
the same files):

| Setting | Range | Effect |
|---|---|---|
| `rt60` | 0.3 - 1.0 s | reverb decay time (small to large room) |
| `wet` | 0.2 - 0.5 | share of reverberated sound |
| `low_cut` | 100 - 300 Hz | the microphone loses the bass |
| `high_cut` | 3 - 5 kHz | and the high frequencies |

The reverb is a synthetic impulse response (exponentially decaying noise),
the band-pass a 4th-order Butterworth filter. Both are linear, so the same
chain is applied to the vocals and to the accompaniment, and the degraded
mixture is their sum (checked: max difference 3e-8). The **degraded stems
are the references**: the task is to separate a phone recording, not to
restore the studio sound. The 94 training clips are degraded too, for the
fine-tuning (#27).

### Results

**Median over the 50 test clips, plain SDR / BSS SDR (dB):**

| Method | Clean vocals | Clean instrumental | Phone vocals | Phone instrumental |
|---|---:|---:|---:|---:|
| Mixture as the estimate | -4.49 / -4.61 | 4.49 / 4.61 | 0.35 / 0.62 | -0.35 / -0.62 |
| Benchmark CentreChannel | -4.10 / -4.09 | 0.30 / 0.31 | 0.60 / 0.57 | 0.04 / 0.18 |
| UVR-MDX-NET-Inst_HQ_3 | **10.15 / 10.39** | **14.64 / 15.06** | **9.06 / 9.42** | **8.25 / 9.44** |

**Gain of HQ_3 over the mixture**, same clip, BSS SDR, median: vocals
+14.8 dB clean and +9.6 dB phone; instrumental +10.6 dB clean and
+9.7 dB phone.

**Visualization:** `figures/sdr_baselines.png` (per-clip BSS SDR, one box
per method and test set, one panel per stem).

#### Observations

- **Mixture as the estimate is the "do nothing" floor.** Its vocal SDR is
  the opposite of its instrumental SDR, because the error of each stem is
  the other stem: it only measures how loud the vocals are in the mix
  (-4.5 dB on clean clips). On phone clips it rises to +0.4 dB: the
  band-pass removes the bass and the cymbals, which belong to the
  accompaniment, so the voice dominates the degraded mix. This is why
  absolute scores of the two test sets must not be compared directly, and
  why the gain over the mixture is given as well.
- **The benchmark is at the level of the floor**, as #18 predicted: +0.4 dB
  on the vocals (better than the mixture on 44 clips out of 50, but by very
  little), and an instrumental at 0.3 dB against 4.5 dB for the mixture,
  because the side signal `(L-R)/2` throws away the centred bass and drums.
- **HQ_3 is far above both**: 10.4 dB on clean vocals and 15.1 dB on the
  instrumental, its primary stem. Its worst clean clip is `PR - Happy Daze`
  (-14.2 dB on vocals), one of the two clips without singing.
- **The degradation costs HQ_3 most on the instrumental**: -5.6 dB per clip
  (median, worse on 49 clips out of 50), against -0.9 dB on the vocals.
  Measured as a gain over the mixture, the picture changes: the vocal gain
  drops from 14.8 to 9.6 dB, the instrumental gain only from 10.6 to
  9.7 dB. Part of the vocal "stability" comes from the easier floor of the
  phone clips (the voice is already louder in the mix).
- On the phone instrumental, BSS SDR is 1.2 dB above plain SDR (median
  difference per clip 0.8 dB): HQ_3's errors there are uneven in time,
  with a few bad seconds that the median over windows discounts.

#### Conclusion

The baselines set the scale for the trained models: a model that does not
beat about -4.5 dB on clean vocals has learnt nothing (mixture), one at
-4.1 dB has learnt panning (benchmark), and HQ_3 (10.4 dB clean, 9.4 dB
phone) is the target. On phone recordings, HQ_3 keeps a useful separation,
but its vocal gain over the mixture drops by 5.2 dB and its instrumental
score by 5.6 dB: this is the gap that fine-tuning on the degraded training set
(#27) has to reduce.

Caveat: UVR's training data is not public, so HQ_3 may have seen some
MUSDB18 test songs, and its clean score may be optimistic. The degraded clips
are new to it in any case.

---

## 5. Audio Examples (2.3.4)

**Objective:** Give audio examples that compare the benchmark with the
original UVR model (HQ_3) and with the references, on clips chosen from
the measurements rather than by hand.

**Configuration:** `uv run 7_audio_examples.py`. Separation with
`src/uvr_inference.py` (identical to the GUI, #20); MP3 192 kbit/s in
`audio_examples/`, index with the BSS SDR of each file in
`audio_examples/README.md`. Only clips with singing are candidates
(mixture vocal SDR above -20 dB, which excludes `PR - Happy Daze` and
`PR - Oh No`).

| Rank | Clip | Why it was picked |
|---|---|---|
| `1_best` | Hollow Ground - Ill Fate | the benchmark's instrumental loses the most vocals (-113 dB, #18) |
| `2_worst` | Juliet's Rescue - Heartbeats | it *gains* the most vocals (+8.4 dB, 62 % of the vocals in the centre) |
| `3_typical` | Little Chicago's Finest - My Own | HQ_3's clean vocal SDR closest to its median (10.4 dB) |

The best and worst clips are chosen on the vocals-to-accompaniment change of
#18, not on the instrumental SDR: that SDR is dominated by the bass and drums
that `(L-R)/2` always throws away, so it is about the same on the clip where
the panning trick works perfectly (0.3 dB) and on the one where it fails
(-0.1 dB).

**BSS SDR of the files (dB, test clips):**

| Clip | Stem | Clean: mixture / benchmark / HQ_3 | Phone: mixture / benchmark / HQ_3 |
|---|---|---:|---:|
| Hollow Ground | Vocals | -6.0 / -5.8 / 8.0 | 1.1 / 1.2 / 7.0 |
| Hollow Ground | Instrumental | 6.0 / 0.3 / 14.5 | -1.1 / 0.1 / 5.9 |
| Juliet's Rescue | Vocals | -6.4 / -6.6 / 12.5 | 1.1 / 0.3 / 9.9 |
| Juliet's Rescue | Instrumental | 6.4 / -0.1 / 19.6 | -1.1 / -0.8 / 8.3 |
| Little Chicago's Finest | Vocals | -5.0 / -4.5 / 10.4 | -2.7 / -1.7 / 8.5 |
| Little Chicago's Finest | Instrumental | 5.0 / 0.5 / 16.4 | 2.7 / 1.0 / 11.2 |

#### Observations

- On `Hollow Ground`, the benchmark's instrumental contains no lead vocal at
  all (#18), yet its SDR is only 0.3 dB, 5.7 dB *below* the untouched
  mixture: removing the centre also removes the bass and kick, an error the
  SDR counts in full. A single number hides that the benchmark solves
  "no vocals" on this clip and fails "keep the accompaniment".
- On `Juliet's Rescue`, the vocals are stereo (38 % of their energy in the
  side signal): the benchmark's instrumental keeps them and loses the
  centred accompaniment, so it has more vocals than the mixture. Same
  SDR (-0.1 dB), opposite failure.
- On every example the benchmark's vocals output stays within 1 dB of the
  mixture: it is a mono downmix, as measured on the 50 clips (#18, #21).
- HQ_3 is 8 to 20 dB above both on clean clips. On phone clips it loses most
  on the instrumental (-8.6 dB on `Hollow Ground`, -11.3 dB on
  `Juliet's Rescue`), consistent with the -5.6 dB median of #21: this is
  what the fine-tuning (2.3.3) must improve.

#### Conclusion

The examples make the numbers of #18 and #21 audible: the benchmark only
works on dry, centred vocals, and even then gives an unusable instrumental
(no bass); HQ_3 separates every clip, with a clear drop on phone
recordings. The models trained in 2.3.2 can be added to the same folders
(`7_audio_examples.py --models ... <model>`) to compare them by ear on the
same clips.

---

## 6. Small Network Trained from Scratch (2.3.2)

**Objective:** Supervised regression: from the spectrogram of a mixture
chunk, predict the spectrogram of its vocals, with a small network trained
from random weights; load it in UVR and compare it with the benchmark
(and with HQ_3).

**Inputs and outputs:** UVR's MDX-Net contract with our STFT
(`n_fft` 4096, section 2): input `[batch, 4, 2048, 256]` (L/R real and
imaginary parts of the mixture), output the same shape for the vocals. The
instrumental is `mixture - vocals`, computed by UVR.

**Data:** the 94 MUSDB18-7 training songs, split by song into **80 for
training and 14 for validation** (fixed split, `src/training.py`). The 50 test
songs are used only once, by `6_evaluate.py`, on the selected model.

### Method

- **Networks** (`src/models.py`), all exportable to ONNX:

  | Name | What it predicts | Parameters | Receptive field |
  |---|---|---:|---|
  | `conv_mask` | a mask, 4 conv layers of 16 channels | 7 442 | 9 bins x 9 frames (97 Hz, 0.2 s) |
  | `unet_mask` | a mask, U-Net, 3 levels, width 16 | 623 458 | 96 x 96 (1 kHz, 2.2 s) |
  | `unet_mask` width 8 | same, 4x fewer parameters | 156 594 | 96 x 96 |
  | `unet_direct` | the vocals' spectrogram directly | 623 780 | 96 x 96 |

  Mask models see `log(1 + |X|)` of each channel plus the bin's frequency,
  and output a mask in [0, 1] per channel and bin; vocals = mask x mixture
  (the mixture's phase is kept).
- **Training:** Adam, lr 1e-3, batch of 8 random crops of 64 frames (1.5 s),
  L1 loss on the spectrogram (3 lowest bins zeroed, as UVR does), 600 steps,
  seed 0. Crops shorter than a chunk make a step cheaper on CPU; the networks
  are fully convolutional and run on 256-frame chunks in UVR.
- **Validation:** every 100 steps the model separates the full validation
  songs with UVR's pipeline (`src/uvr_inference.demix`, a PyTorch stand-in
  for the ONNX session) and the vocals are scored with plain SDR, median over
  the 14 songs, on the clean and the phone versions. The best checkpoint
  (on the training data's validation set) is kept.
- **Experiments** (`3b_experiments.py`): one change at a time from the
  reference `ref` (U-Net mask, width 16, clean data, remix):
  - architecture: `conv_mask`, U-Net width 8, `unet_direct`;
  - data augmentation: none (each song with its own accompaniment), remix
    (vocals of one song + accompaniment of another, the reference), remix +
    random gain (±6 dB per stem) + random L/R swap;
  - datasets: 10 and 30 training songs instead of 80; phone recordings
    (`musdb7_phone`); clean + phone together.
- **Final model:** the configuration with the best clean validation SDR,
  retrained for 2000 steps (`--final`), exported to UVR, scored on the test
  set with `6_evaluate.py` and added to the audio examples.

### Results

10 runs of 600 steps, 2 at a time on a 22-core CPU: about 35 to 50
minutes per run, 3 hours in all (`results/small_nn_experiments.md`,
`figures/small_nn_experiments.png`, `figures/small_nn_curves.png`).

The validation SDR is noisy: from one validation to the next it moves by
0.2 to 1.9 dB (standard deviation from step 200 on), and the best of 7
validations favours a lucky one. So the table gives two scores: the best
checkpoint (the model that is kept) and the **mean of the validations at
steps 400, 500 and 600**, which is fairer for comparing runs. Plain SDR,
median over the 14 validation songs, in dB:

| Run | Change | Params | Best step | Best clean | Best phone | Mean 400-600 clean | Mean 400-600 phone |
|---|---|---:|---:|---:|---:|---:|---:|
| ref | reference (U-Net mask, remix) | 623 458 | 500 | 4.25 | 3.13 | 4.14 | 3.18 |
| arch_conv_mask | small CNN mask | 7 442 | 0 | 1.04 | 3.50 | 0.48 | 0.26 |
| arch_unet_w8 | U-Net width 8 | 156 594 | 100 | 3.93 | 3.89 | 3.47 | 2.72 |
| arch_unet_direct | U-Net, direct spectrogram | 623 780 | 500 | 4.64 | 2.47 | 3.14 | 1.57 |
| aug_none | no remix | 623 458 | 600 | 4.69 | 4.07 | 4.26 | 3.60 |
| aug_gain_swap | remix + gain + L/R swap | 623 458 | 300 | 5.24 | 4.36 | 3.43 | 3.11 |
| data_10_songs | 10 training songs | 623 458 | 600 | 4.31 | 4.11 | 4.06 | 3.76 |
| data_30_songs | 30 training songs | 623 458 | 200 | 4.25 | 4.24 | 4.20 | 3.83 |
| data_phone | phone recordings only | 623 458 | 600 | 1.90 | 4.63 | 2.85 | 4.13 |
| data_clean_phone | clean + phone | 623 458 | 500 | **5.31** | 4.44 | **4.63** | **4.36** |

Reference points: the U-Net at step 0 (random weights, a mask near 0.5,
i.e. half the mixture) scores 1.23 dB clean and 3.43 dB phone; an estimate
of silence scores 0 dB.

![Training](image.png)

**Observations:**

- **The U-Net learns, the small CNN does not.** `conv_mask` falls from
  1.04 dB to 0.07 dB in 100 steps and is still at 0.72 dB at step 600: it
  outputs almost silence. With a 9 x 9 receptive field (97 Hz, 0.2 s) it
  cannot tell a voice from an instrument, and the L1 loss is then smallest
  for a mask near 0 (vocals are absent from most bins). Its best checkpoint
  is the untrained one: it is not a usable model. The U-Net (96 x 96
  receptive field, 1 kHz, 2.2 s, enough to see harmonics and syllables)
  reaches 4 to 5 dB.
- **Predicting a mask is better than predicting the spectrogram.**
  `unet_direct` starts at 0 dB (its output is near 0), stays under 1 dB for
  400 steps, then jumps to 4.6 dB and falls back to 3.8 dB: slower and less
  stable than the mask, which starts from a scaled copy of the mixture and
  only has to learn where to cut. It is also much worse on phone recordings
  (1.6 dB vs 3.2 dB).
- **4 times fewer parameters cost about 0.7 dB** (U-Net width 8:
  3.47 vs 4.14 dB): capacity matters a little at this training budget.
- **Data augmentation shows no clear effect in 600 steps.** Without remix
  the score is the same (4.26 vs 4.14 dB, within the noise); gain + swap
  gives the best single checkpoint (5.24 dB at step 300) but a lower mean
  (3.43 dB) because its validations swing from 3.2 to 5.2 dB. With 4 800
  crops seen in all, the network has not yet learned the training songs by
  heart, so augmentation, which fights overfitting, has nothing to fight.
- **The number of songs does not matter at this budget either:** 10, 30
  and 80 songs give 4.06, 4.20 and 4.14 dB. The data do not limit the
  network at this budget. (We expected more steps to help; the final run
  below shows they do not either.)
- **The training data must match the test data.** Trained on phone
  recordings only, the network is the best on phone validation songs at
  step 600 (4.63 dB) but the worst U-Net on clean ones (1.90 dB). Trained
  on both, it is the best on clean songs (5.31 dB best, 4.63 dB mean) and
  close to the best on phone songs (4.44 dB): mixing both datasets costs
  nothing and covers both cases. Its training loss is lower because a
  phone clip has less energy (band-pass), not because the task is easier.
- **Retained configuration: `data_clean_phone`** (U-Net mask, width 16,
  remix, clean + phone songs), the best on both scores; `--final`
  retrains it for 2000 steps as `SmallNN_UnetMask`.

#### Final model: `SmallNN_UnetMask` (2000 steps)

Same configuration as `data_clean_phone`, 2000 steps on 22 threads
(1 h 21 min, `results/runs/SmallNN_UnetMask/`). Best checkpoint at step
1900: validation SDR 4.80 dB clean, 4.62 dB phone. Exported to UVR and
checked with onnxruntime.

**Longer training did not help.** The training loss still falls (0.198 at
step 600, 0.178 at step 2000, -10 %), but the validation SDR stays on a
plateau: mean of the validations from step 1000 to 2000, 4.32 dB clean and
4.27 dB phone, against 4.63 and 4.36 dB for steps 400-600 of the 600-step
run. The validation also drops suddenly at some steps (2.2 dB at steps
300 and 700) and recovers 100 steps later: with a constant learning rate
of 1e-3 the weights keep jumping around the minimum. So the limit is not
the number of steps but the optimisation (no learning-rate decay) and the
capacity of the network; the next things to try would be a decaying
learning rate and a wider or deeper U-Net, not more steps.

**Test scores** (`6_evaluate.py SmallNN_UnetMask`, the only time the
test set is used for this model), median BSS SDR over the 50 test clips, dB:

| Median BSS SDR, 50 test clips (dB) | Clean vocals | Clean instr. | Phone vocals | Phone instr. |
|---|---:|---:|---:|---:|
| Mixture as the estimate | -4.61 | 4.61 | 0.62 | -0.62 |
| Benchmark CentreChannel | -4.09 | 0.31 | 0.57 | 0.18 |
| **Small network `SmallNN_UnetMask`** | **4.36** | **9.10** | **4.75** | **4.66** |
| UVR-MDX-NET-Inst_HQ_3 | 10.39 | 15.06 | 9.42 | 9.44 |

(Plain SDR gives the same picture: 4.03 / 8.78 / 4.51 / 4.16 dB.) The test
scores are close to the validation scores (4.36 vs 4.80 dB clean vocals,
plain SDR 4.03): the validation songs were a fair estimate, slightly
optimistic because the best checkpoint was picked on them.

- **Against the benchmark:** +8.5 dB on the clean vocals, +8.8 dB on the
  clean instrumental, about +4.2 dB on the phone stems. The small network
  really separates, where the benchmark does nothing.
- **Against doing nothing** (the mixture as the estimate): +9.0 dB on the
  clean vocals but only +4.5 dB on the clean instrumental; the
  instrumental of the mixture is already a good estimate (4.6 dB), so the
  network must remove the vocals precisely to gain on it.
- **Against HQ_3:** about 6 dB below on clean songs, about 4.7 dB below on
  phone recordings. HQ_3 has 27 times more parameters (16.7 M, counted in
  its ONNX file, against 0.62 M), a finer STFT
  (n_fft 6144) and was trained on GPUs on far more music; the gap is
  smaller on phone recordings because our network saw such recordings in
  training and HQ_3 did not.
- **Per clip** (`audio_examples/README.md`): from 1.7 dB (`3_typical`,
  clean vocals) to 7.9 dB (`2_worst`, the clip where the benchmark is
  worst). The spread between clips (6 dB) is larger than between the
  clean and phone versions of a clip; the audio examples let one hear
  what is left of the accompaniment in the vocals and of the voice in the
  instrumental.

### Conclusion (2.3.2)

A U-Net mask of 620k parameters trained from scratch on 80 seven-second
songs, on a CPU, in about an hour, separates the vocals: 4.4 dB median BSS
SDR on the clean test vocals (benchmark -4.1 dB, HQ_3 10.4 dB), and
4.8 dB on phone recordings. It is usable as a demonstration in UVR, not as
a replacement for HQ_3, which stays 5 to 6 dB above it. What
mattered was the architecture (a receptive field large enough to see a
voice, a mask rather than a direct prediction) and training data that
match the target audio; neither more songs, nor augmentation, nor more
steps improved it at this scale. This is the difficulty the subject
announced, and the reason why the next step (2.3.3) starts from a
pre-trained model instead.

---

## 7. Fine-Tuning a Pre-Trained Model on Degraded Audio (2.3.3)

**Objective:** Supervised regression, starting from a trained model instead
of random weights: retrain `UVR-MDX-NET-Inst_HQ_3` on degraded recordings so
that it separates them better, without losing too much on clean audio.

**Inputs and outputs:** HQ_3's own contract with UVR (section 2): input the
spectrogram of a mixture chunk `[batch, 4, 3072, 256]` (`n_fft` 6144, L/R
real and imaginary parts), output the spectrogram of the **instrumental**
(HQ_3's primary stem), same shape; UVR multiplies it by `compensate` = 1.022
and computes the vocals as `mixture - instrumental`. The fine-tuned model
keeps these settings, so UVR runs it exactly like HQ_3.

**Data:** the same split as 2.3.2: 80 MUSDB18-7 training songs, 14
validation songs, the 50 test songs kept for `6_evaluate.py`. Degraded
version: `musdb7_phone` (room reverb + 100-300 Hz / 3-5 kHz band-pass,
section 4), on which HQ_3 loses 5.6 dB of instrumental SDR.

### Method

- **From ONNX to PyTorch** (`src/finetuning.py`): UVR distributes HQ_3 as an
  ONNX file only. `onnx2torch` converts it to a PyTorch graph whose output
  matches onnxruntime (relative difference 2e-5 on a random chunk). It keeps
  the 22 MatMul matrices of the frequency-mixing (TDF) layers, 6.3 M of the
  16.7 M weights, as constants: they are turned back into trainable
  parameters. After training the model is exported back to ONNX with HQ_3's
  settings JSON, so it appears in the GUI next to HQ_3.
- **Training:** Adam, loss on the instrumental spectrogram (L1 for the
  first runs, then MSE, see Results), batches of
  4 random crops of 64 frames (1.5 s; the network accepts any multiple of 32
  frames), remix augmentation, 300 steps. BatchNorm layers stay in eval mode:
  their statistics come from HQ_3's large training set and 4 crops are too
  few to re-estimate them.
- **Validation:** every 50 steps, the 14 validation songs (clean and phone)
  are separated with UVR's pipeline and both stems are scored (plain SDR,
  median). Step 0 is HQ_3 itself. The kept checkpoint is the one with the
  best instrumental SDR on the version of the songs trained on, so it is
  never worse than HQ_3 there.
- **Experiments** (`4b_finetune_experiments.py`), one change at a time from
  `ft_ref` (phone data, lr 1e-5, whole network trained):
  - learning rate 1e-4 and 1e-6: how far may the weights move from HQ_3?
  - only the decoder trained (`--freeze encoder`, weights before the first
    upsampling frozen): is adapting the output layers enough?
  - clean + phone data: does it forget less on clean audio?
  - remix + gain + L/R swap augmentation.
- **Final model:** the setting with the best phone instrumental validation
  SDR, retrained for 600 steps as `HQ3_FT_Phone`, exported to UVR and scored
  on the test set.

### Results

**First round, L1 loss: no run beats HQ_3.** In the 6 runs the best
checkpoint is step 0, i.e. HQ_3 itself (`results/finetune_experiments.md`).
The instrumental SDR on the phone validation songs drops from 8.71 dB to
about 8.2 dB with lr 1e-5 and 7.7 dB with lr 1e-4, and still drops with
lr 1e-6, a frozen encoder, clean + phone data or more augmentation, while
the training loss is divided by 3.

**Diagnosis (untouched HQ_3, training crops, no training).** Settings that
different all failing the same way pointed to the training set-up, not to
a hyper-parameter:

| Audio | Estimate | L1 | MSE |
|---|---|---:|---:|
| Clean | HQ_3 | 0.571 | **2.04** |
| | the mixture itself | **0.484** | 8.84 |
| | silence | 0.777 | 17.85 |
| Phone | HQ_3 | 0.468 | **1.08** |
| | the mixture itself | **0.268** | 4.21 |
| | silence | 0.330 | 3.14 |

- Under the L1, HQ_3 is worse than returning the mixture, and on phone
  audio worse than silence, although it scores 15 and 8.7 dB of SDR. Every
  bin weighs the same in the L1, about two thirds of the 3072 bins are above
  8 kHz where there is little energy, and they hold 40-47 % of HQ_3's L1.
  Fine-tuning removed these small, inaudible errors and damaged the loud
  parts that make the SDR.
- The MSE ranks the estimates like the SDR: the spectrogram holds the real
  and imaginary parts, so by Parseval the MSE is proportional to the squared
  error of the waveform, the denominator of the SDR.
- Ruled out: crop length (L1 0.564 / 0.559 / 0.547 for 64 / 128 / 256
  frames; crop edges only 1.04-1.19x the error of the centre), remix (same
  loss), BatchNorm mode (identical outputs).

**Second round, MSE loss: better, but still no run beats HQ_3.** Best step
is again 0 for the 3 runs. Instrumental SDR gain over HQ_3 at the last
validation step (300 steps, validation songs, dB):

| Run | Loss | Change | Clean | Phone |
|---|---|---|---:|---:|
| `ft_ref` | L1 | reference (lr 1e-5) | -0.37 | -0.55 |
| `ft_lr_1e-4` | L1 | lr 1e-4 | -1.05 | -0.98 |
| `ft_lr_1e-6` | L1 | lr 1e-6 | -0.47 | -0.33 |
| `ft_freeze_encoder` | L1 | decoder only | -0.36 | -0.62 |
| `ft_clean_phone` | L1 | clean + phone | -0.49 | -0.48 |
| `ft_gain_swap` | L1 | + gain, L/R swap | -0.85 | -0.65 |
| `ft_mse` | MSE | reference (lr 1e-5) | -0.42 | **-0.25** |
| `ft_mse_lr_1e-6` | MSE | lr 1e-6 | **-0.10** | **-0.25** |
| `ft_mse_clean_phone` | MSE | clean + phone | -0.39 | -0.31 |

![Fine-tuning experiments](figures/finetune_experiments.png)

- At the same settings, the MSE halves the loss on the phone songs (-0.25
  instead of -0.55 dB): the loss mismatch explains about half of the drop.
- The other half remains: the training MSE is halved (from about 1.1 to
  0.47, i.e. +3 dB on the training crops) while the validation SDR goes
  down. The fine-tuning fits the training songs without generalising to
  the validation songs.
- Probable causes, not verified: 16.7 M weights adapted on 80 songs; HQ_3
  was trained on a much larger set (possibly including MUSDB songs), so it
  is already close to its best on this data; with 300 steps of 4 crops each
  run sees only about 30 minutes of audio. Checking the over-fitting would
  need the SDR of the last checkpoint on the training songs, which is not
  saved (only the best checkpoint is kept).
- No `HQ3_FT_Phone` model is exported: the best checkpoint of every run is
  HQ_3 itself, so the final model of 2.3.3 is HQ_3 unchanged.

**Conclusion (2.3.3).** Fine-tuning HQ_3 on phone recordings with a CPU
budget did not improve it: every run, whatever the learning rate, the
frozen layers, the data or the augmentation, lowered the validation SDR.
The first cause found was the loss: the L1 on the spectrogram rates HQ_3
worse than returning the mixture, while the MSE, equivalent to the
waveform error of the SDR, ranks it correctly; switching to the MSE halved
the drop. The remaining drop points to over-fitting a large pre-trained
network on a small dataset. Next steps would be adapting fewer weights
(e.g. only the last layers or low-rank adapters), more varied degradations
and songs, and keeping the last checkpoint to measure the train/validation
gap. The small networks of section 6 were also trained with the L1 loss
and could gain from the MSE.

---

## Research Notes

How the answers above were found, so they can be checked or extended.

- **Sources read in UVR** (`ultimatevocalremovergui/`, branch v5.6):
  `separate.py` (`SeperateMDX.initialize_model_settings`, `demix`,
  `run_model`) for chunking, trim, overlap and the zeroed low bins;
  `lib_v5/tfc_tdf_v3.py` (`STFT`) for the 4-channel layout;
  `gui_data/constants.py` for the default overlap (`Default` =
  `chunk - n_fft`). Our `src/spectrograms.py` reproduces the same STFT.
- **Why check the ONNX file instead of trusting the Python class:** the GUI
  only sees the ONNX file and its JSON. Running the exported file with
  onnxruntime proves that the export kept the behaviour.
- **Why measure M/S energy rather than listen only:** listening to a few
  songs cannot say how often the panning assumption holds. The centre share
  per clip and per frequency gives the answer for the whole test set, and
  explains both the success cases and the failures.
- **Why a paired gain:** the vocals-to-accompaniment ratio varies from
  -22 dB to +0.4 dB between clips. Comparing each output with the mixture
  *of the same clip* removes this variation. This is not the SDR (issue
  #21): it measures energy only, not distortion.
- **Why read HQ_3's settings from UVR's files:** the values in the issue
  (n_fft 6144, dim_f 3072) are confirmed, and the script would show any
  difference if UVR's model data were updated.
- **How the GUI's behaviour was pinned down for #20:** the defaults come
  from `gui_data/constants.py` (`overlap_mdx` = Default, `is_invert_spec`
  False, `wav_type_set` PCM_16, `is_normalization` False); the output file
  names from `UVR.py` (`<file number>_<name>_(<stem>).wav`). The flow in
  `SeperateMDX.seperate` shows that the secondary stem is
  `mix.T - source.T` unless Spectral Inversion is on.
- **Why run UVR's code instead of only reading it:** a port written from
  reading can miss a detail (the `raw_mix` trap above). Running UVR's own
  `demix` and `run_model` on the same inputs turns "I think it is the same"
  into a measured difference of 0. `separate.py` cannot be imported (it
  needs the GUI's packages), so only the two methods are extracted with
  `ast` and executed.
- **How the SDR scores were checked for #21:** plain SDR on synthetic
  signals (identical estimate, noise at -10 dB, gain 0.5 give the expected
  values); BSSEval's handling of a gain read in `museval/metrics.py`
  (`evaluate` calls `bss_eval` with `bsseval_sources_version=False`, i.e.
  images mode, where `SDR = Σ s² / Σ (e_spat + e_interf + e_artif)²`) and
  confirmed on the same synthetic signals. BSSEval is often described as
  forgiving a gain: that holds for the "sources" mode, not for this one.
- **museval and ffmpeg:** museval imports musdb, which imports stempeg,
  which fails at import time without ffmpeg on the PATH. Only
  `museval.evaluate` is used (pure numpy), so `src/metrics.py` registers a
  stand-in `musdb` module before the import.
- **Why the reverb and band-pass are applied to the stems, not to the
  mixture:** both are linear, so the sum of the degraded stems is exactly
  the degraded mixture, and the references stay consistent with the input.
  A non-linear degradation (MP3, #26) can only be applied to the mixture.
- **Limits:** 7 s AAC clips, 50 test songs. The GUI is the installed UVR
  application, not a package of the uv environment (UVR's pinned
  requirements, e.g. `torch==1.9.0+cu111`, do not install on Python 3.12):
  the scripts cannot drive it, so the GUI checks are done by hand.
