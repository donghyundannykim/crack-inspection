"""Train a small YOLO segmentation model on simulated walls.

    pip install ultralytics
    python train_yolo.py

Writes the weights to runs/crack/weights/best.pt. The training walls are random
and never include the walls that demo.py uses for testing.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from simulate import FRAME_WIDTH, MM_PER_PIXEL, WALL_HEIGHT, Crack, draw_wall, film

ROOT = Path(__file__).parent
FRAME_MM = FRAME_WIDTH * MM_PER_PIXEL


def random_frame(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    cracks = [
        Crack(
            x=rng.uniform(0, FRAME_MM * 0.8),
            y=rng.uniform(20, WALL_HEIGHT * MM_PER_PIXEL - 20),
            angle=rng.uniform(-80, 80),
            length=rng.uniform(60, 400),
            width=rng.uniform(1, 4),
            seed=int(rng.integers(1_000_000)),
        )
        for _ in range(rng.integers(0, 4))
    ]
    joints = tuple(rng.uniform(0, FRAME_MM - 5, rng.integers(0, 3)))
    wall, truth = draw_wall(cracks, int(rng.integers(1_000_000)), joints, FRAME_WIDTH)
    frame, _ = next(film(wall, int(rng.integers(1_000_000))))
    return frame, truth


def label_lines(truth: np.ndarray) -> list[str]:
    """YOLO outlines: class number, then x and y of each point as shares of the image."""
    lines = []
    for number in np.unique(truth[truth > 0]):
        mask = cv2.dilate((truth == number).astype(np.uint8), np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = max(contours, key=cv2.contourArea).reshape(-1, 2)
        if len(outline) >= 3:
            points = outline / [truth.shape[1], truth.shape[0]]
            lines.append("0 " + " ".join(f"{v:.5f}" for v in points.ravel()))
    return lines


def write_dataset(folder: Path, sizes: dict[str, int], seed: int = 100) -> Path:
    rng = np.random.default_rng(seed)
    for split, size in sizes.items():
        for kind in ("images", "labels"):
            (folder / kind / split).mkdir(parents=True, exist_ok=True)
        for i in range(size):
            frame, truth = random_frame(rng)
            cv2.imwrite(str(folder / f"images/{split}/{i:04d}.jpg"), frame)
            (folder / f"labels/{split}/{i:04d}.txt").write_text("\n".join(label_lines(truth)))
    config = folder / "data.yaml"
    config.write_text(f"path: {folder.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: crack\n")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--size", type=int, default=640)
    args = parser.parse_args()

    from ultralytics import YOLO

    data = write_dataset(ROOT / "dataset", {"train": args.images, "val": args.images // 5})
    YOLO("yolo11n-seg.pt").train(
        data=data, epochs=args.epochs, imgsz=args.size, batch=8, seed=0,
        project=ROOT / "runs", name="crack", exist_ok=True, plots=False,
    )


if __name__ == "__main__":
    main()
