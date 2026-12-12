"""Step 5: make a "phone recording" copy of the MUSDB18-7 clips (needed by #21).

Usage (from task_3_uvr/uvr_my_models):  uv run 5_degrade_data.py
Needs: 0_download_data.py (clean clips).

For each clip, one random room and phone filter (src/degradation.py) is
applied to the vocals and to the accompaniment; the degraded mixture is their
sum. The degraded stems are the new references: the task is "separate a phone
recording", not "separate and restore the original sound".

The settings are drawn from a generator seeded with the clip name, so a new
run gives the same files. Clips already done are skipped.

Result, same layout as the clean data, plus the settings used:
    data/musdb7_phone/{train,test}/<clip>/
        mixture.wav, vocals.wav, accompaniment.wav, degradation.json
"""

import json
import zlib

import numpy as np
import soundfile as sf

from src.data_preparation import PHONE_TEST_DIR, PHONE_TRAIN_DIR, TEST_DIR, TRAIN_DIR
from src.degradation import SAMPLE_RATE, degrade, draw_params, make_impulse_response

SEED = 0
# Peak level of the loudest file of a clip after degradation: the reverb can
# add up and clip the 16-bit WAV files
MAX_PEAK = 0.9
STEMS = ("vocals", "accompaniment")


def degrade_clip(clip, out):
    # a fixed generator per clip, so a new run draws the same settings
    rng = np.random.default_rng([SEED, zlib.crc32(clip.name.encode())])
    params = draw_params(rng)
    ir = make_impulse_response(rt60=params["rt60"], rng=rng)
    stems = {
        stem: degrade(sf.read(str(clip / f"{stem}.wav"), dtype="float32")[0], params, ir)
        for stem in STEMS
    }
    stems["mixture"] = stems["vocals"] + stems["accompaniment"]
    # one gain for the three files, so that mixture = vocals + accompaniment still holds
    gain = min(1.0, MAX_PEAK / max(np.abs(audio).max() for audio in stems.values()))
    out.mkdir(parents=True, exist_ok=True)
    for stem, audio in stems.items():
        sf.write(str(out / f"{stem}.wav"), audio * gain, SAMPLE_RATE, subtype="FLOAT")
    (out / "degradation.json").write_text(json.dumps({**params, "gain": gain}, indent=2))


def main():
    for clean_dir, phone_dir in [(TRAIN_DIR, PHONE_TRAIN_DIR), (TEST_DIR, PHONE_TEST_DIR)]:
        for clip in sorted(clean_dir.iterdir()):
            out = phone_dir / clip.name
            if (out / "degradation.json").exists():
                continue
            degrade_clip(clip, out)
            print(phone_dir.parent.name, phone_dir.name, clip.name)
        print(f"{phone_dir}: {len(list(phone_dir.iterdir()))} clips")


if __name__ == "__main__":
    main()
