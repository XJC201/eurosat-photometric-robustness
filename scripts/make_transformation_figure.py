"""Render compact training-only transformation examples for the IEEE report.

The two encoded training images must match the audited IDs and SHA256 values
in verification/transformation_examples_sources.json. No test images, models,
training, or inference are used. Run directly or via build_final_report.py.
"""
import hashlib
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from protocol_utils import ROOT, photometric


def build_figure(output=None):
    output = Path(output) if output is not None else ROOT / "report/figures/transformation_examples.png"
    source = json.loads((ROOT / "verification/transformation_examples_sources.json").read_text())
    examples = source["examples"]
    assert [(row["class"], row["image_id"], row["split"]) for row in examples] == [
        ("Forest", "Forest_2786", "train"), ("River", "River_1535", "train")]
    frame = pd.read_parquet(ROOT / "data/eurosat/train-00000-of-00001.parquet",
                            columns=["image_id", "label", "image"])
    settings = [("Original", 1.0, 1.0), (r"$b=0.5$", 0.5, 1.0),
                (r"$b=1.5$", 1.5, 1.0), (r"$s=0$", 1.0, 0.0),
                (r"$s=2$", 1.0, 2.0)]
    style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
    with matplotlib.rc_context(style):
        fig, axes = plt.subplots(2, 5, figsize=(3.5, 1.65), facecolor="white")
        fig.subplots_adjust(left=0.085, right=0.995, bottom=0.025, top=0.86,
                            wspace=0.06, hspace=0.08)
        for row_index, record in enumerate(examples):
            selected = frame[frame.image_id.eq(record["image_id"])]
            assert len(selected) == 1, record["image_id"]
            row = selected.iloc[0]
            assert int(row.label) == record["label"]
            encoded = row.image["bytes"]
            assert hashlib.sha256(encoded).hexdigest() == record["encoded_image_sha256"]
            with Image.open(io.BytesIO(encoded)) as image:
                original = image.convert("RGB")
            for column, (title, brightness, saturation) in enumerate(settings):
                ax = axes[row_index, column]
                ax.imshow(photometric(original, brightness, saturation), interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if row_index == 0:
                    ax.set_title(title, fontsize=7.5, pad=3)
                if column == 0:
                    ax.set_ylabel(record["class"], fontsize=7.5, labelpad=3)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
        plt.close(fig)
    return output


if __name__ == "__main__":
    print(build_figure().relative_to(ROOT))
