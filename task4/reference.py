"""
Step 1 - evaluate the reference (uncompressed) networks, already fine-tuned on Food-101:
  - vit_b16: ViT-B/16 (nateraw/food)
  - swin_b:  Swin-B   (skylord/swin-finetuned-food101)
Both have ~86-87M parameters. Their scores are the "optimal performance" that
compressed models must stay close to.

Output: results/reference.csv, data/logits/<model>_fp32.npy (val + test logits).

usage: uv run reference.py
"""

from common import TEACHERS, check_label_order, full_report, load_teacher

if __name__ == "__main__":
    for name in TEACHERS:
        print(name)
        model, norm = load_teacher(name)
        check_label_order(model, norm)
        full_report(
            "reference.csv",
            model,
            norm,
            {"model": name, "method": "reference fp32"},
            save_logits=f"{name}_fp32",
        )
