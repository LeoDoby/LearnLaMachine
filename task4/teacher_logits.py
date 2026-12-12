"""
Step 4 - compute once the teacher logits on the 75 750 train images, for knowledge
distillation (distill.py, layer_drop.py). Students are then trained against these stored
soft targets instead of running the 87M-parameter teacher at every step (on this CPU the
teacher forward costs more than the student forward + backward).

bf16 autocast is used (2x faster; quantization.py shows that bf16 does not change accuracy
in a measurable way).

Caveat: the teacher was fine-tuned on these same train images, so its train predictions
are more confident (and more often correct) than on unseen images. A distillation
temperature T > 1 softens them back.

Output: data/logits/<teacher>_train.npy (float16, 75 750 x 101)

usage: uv run teacher_logits.py swin_b
"""

import sys

import numpy as np

from common import DATA_DIR, accuracy, load_split, load_teacher, predict_logits

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "swin_b"
    model, norm = load_teacher(name)
    _, y = load_split("train")
    logits = predict_logits(model, "train", np.arange(len(y)), norm, autocast_bf16=True)
    (DATA_DIR / "logits").mkdir(exist_ok=True)
    np.save(DATA_DIR / "logits" / f"{name}_train.npy", logits.astype(np.float16))
    print(f"{name}: train accuracy {accuracy(logits, y):.4f}")
