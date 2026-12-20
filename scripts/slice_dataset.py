"""Cut a labelled YOLO dataset into overlapping tiles for slice-aided fine-tuning.

    python scripts/slice_dataset.py SRC DST --tile 640 --overlap 0.2 --negatives 0.1

SRC holds images/ and labels/ (YOLO, person = class 0). Every tile with a person is kept;
tiles without people are kept with probability --negatives so the model also learns
empty terrain. Boxes cut by a tile edge are kept only if half of the box is inside.
Reference: Akyon et al., Slicing Aided Hyper Inference and Fine-tuning for Small Object
Detection, ICIP 2022.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from resq_sense.evaluate import load_yolo
from resq_sense.tiling import clip_boxes_to_window, tile_windows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--negatives", type=float, default=0.1, help="share of empty tiles to keep")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)  # noqa: S311 - sampling, not security
    dst = Path(a.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    kept = people = empty = 0
    for sample in load_yolo(Path(a.src)):
        image = cv2.imread(str(sample.image))
        height, width = image.shape[:2]
        for i, window in enumerate(tile_windows(height, width, a.tile, a.overlap)):
            boxes = clip_boxes_to_window(sample.boxes, window)
            if len(boxes) == 0 and rng.random() >= a.negatives:
                continue
            x1, y1, x2, y2 = window
            tile = image[y1:y2, x1:x2]
            name = f"{sample.image.stem}_t{i:03d}"
            cv2.imwrite(str(dst / "images" / f"{name}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
            th, tw = tile.shape[:2]
            lines = []
            for b in np.asarray(boxes):
                cx, cy = (b[0] + b[2]) / 2 / tw, (b[1] + b[3]) / 2 / th
                lines.append(f"0 {cx:.6f} {cy:.6f} {(b[2] - b[0]) / tw:.6f} {(b[3] - b[1]) / th:.6f}")
            (dst / "labels" / f"{name}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            kept += 1
            people += len(lines)
            empty += not lines
    print(f"{kept} tiles ({empty} without people), {people} labelled people")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
