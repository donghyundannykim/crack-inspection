"""Find cracks in inspection video, count each one once, and measure it."""

from typing import Callable, Iterable

import cv2
import numpy as np
import pandas as pd
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

Detector = Callable[[np.ndarray], np.ndarray]  # frame -> boolean crack mask


# ---------- detectors ----------


def threshold_detector(frame: np.ndarray, contrast: int = 28, min_length: int = 40) -> np.ndarray:
    """Baseline without training: thin dark shapes that are long rather than round."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dark = cv2.morphologyEx(cv2.GaussianBlur(frame, (3, 3), 0), cv2.MORPH_BLACKHAT, kernel)
    mask = cv2.morphologyEx((dark > contrast).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, parts, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    longest = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = longest >= min_length
    keep[0] = False  # background
    return keep[parts]


class YoloDetector:
    """A trained Ultralytics segmentation model. Needs `pip install ultralytics`."""

    def __init__(self, weights: str, confidence: float = 0.25, image_size: int = 960):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.settings = {"conf": confidence, "imgsz": image_size, "retina_masks": True, "verbose": False}

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
        masks = self.model.predict(image, **self.settings)[0].masks
        if masks is None:
            return np.zeros(frame.shape[:2], bool)
        return masks.data.cpu().numpy().any(axis=0)


# ---------- from frames to one map of the wall ----------


def camera_shift(previous: np.ndarray, current: np.ndarray) -> int:
    """Pixels the camera moved to the right between two frames."""
    window = cv2.createHanningWindow(previous.shape[::-1], cv2.CV_32F)
    (dx, _), _ = cv2.phaseCorrelate(previous.astype(np.float32), current.astype(np.float32), window)
    return round(-dx)


def map_wall(frames: Iterable[np.ndarray], detect: Detector, agreement: float = 0.5) -> np.ndarray:
    """Line the frames up and keep pixels marked as crack in most of the frames that saw them.

    The same crack appears in many frames. Lining the frames up first means it is
    counted once, and a false alarm in a single frame is outvoted.
    """
    offsets, masks, previous = [], [], None
    for frame in frames:
        offsets.append(0 if previous is None else offsets[-1] + camera_shift(previous, frame))
        masks.append(detect(frame))
        previous = frame
    height, width = masks[0].shape
    votes = np.zeros((height, max(offsets) + width), np.uint16)
    seen = np.zeros_like(votes)
    for offset, mask in zip(offsets, masks):
        votes[:, offset : offset + width] += mask
        seen[:, offset : offset + width] += 1
    return votes >= np.maximum(seen * agreement, 1)


# ---------- measuring ----------


def path_length(skeleton: np.ndarray) -> float:
    """Length of a one-pixel-wide line, counting diagonal steps as the square root of 2."""
    s = np.pad(skeleton.astype(bool), 1)
    straight = (s[:, :-1] & s[:, 1:]).sum() + (s[:-1] & s[1:]).sum()
    # Skip diagonals that cut a corner already counted as two straight steps.
    down = s[:-1, :-1] & s[1:, 1:] & ~s[:-1, 1:] & ~s[1:, :-1]
    up = s[:-1, 1:] & s[1:, :-1] & ~s[:-1, :-1] & ~s[1:, 1:]
    return float(straight + np.sqrt(2) * (down.sum() + up.sum()))


def measure(wall_mask: np.ndarray, mm_per_pixel: float, min_length_mm: float = 30) -> pd.DataFrame:
    """One row per crack: position, length along the crack and average width."""
    joined = cv2.dilate(wall_mask.astype(np.uint8), np.ones((9, 9), np.uint8))  # bridge small gaps
    parts = label(joined, connectivity=2) * wall_mask
    rows = []
    for region in regionprops(parts):
        length = path_length(skeletonize(region.image))
        if length * mm_per_pixel < min_length_mm:
            continue
        top, left, bottom, right = region.bbox
        rows.append(
            {
                "left_mm": left * mm_per_pixel,
                "top_mm": top * mm_per_pixel,
                "right_mm": right * mm_per_pixel,
                "bottom_mm": bottom * mm_per_pixel,
                "length_mm": length * mm_per_pixel,
                "width_mm": region.area / length * mm_per_pixel,
            }
        )
    columns = ["left_mm", "top_mm", "right_mm", "bottom_mm", "length_mm", "width_mm"]
    table = pd.DataFrame(rows, columns=columns).sort_values("left_mm", ignore_index=True)
    table.index = pd.RangeIndex(1, len(table) + 1, name="crack")
    return table


def overlap(a: pd.Series, b: pd.Series, margin: float = 5) -> float:
    """Shared area of two bounding boxes, as a share of the smaller one."""
    width = min(a.right_mm, b.right_mm) - max(a.left_mm, b.left_mm) + margin
    height = min(a.bottom_mm, b.bottom_mm) - max(a.top_mm, b.top_mm) + margin
    if width <= 0 or height <= 0:
        return 0.0
    area = lambda c: (c.right_mm - c.left_mm + margin) * (c.bottom_mm - c.top_mm + margin)  # noqa: E731
    return width * height / min(area(a), area(b))


def compare(before: pd.DataFrame, after: pd.DataFrame, length_change: float = 15, width_change: float = 0.4) -> pd.DataFrame:
    """Match cracks between two visits and say what changed."""
    rows, unmatched = [], set(before.index)
    for number, crack in after.iterrows():
        scores = {i: overlap(before.loc[i], crack) for i in unmatched}
        match = max(scores, key=scores.get, default=None)
        if match is None or scores[match] < 0.5:
            rows.append({"crack": number, "status": "new", "length_mm": crack.length_mm, "width_mm": crack.width_mm})
            continue
        unmatched.remove(match)
        longer = crack.length_mm - before.loc[match, "length_mm"]
        wider = crack.width_mm - before.loc[match, "width_mm"]
        status = "longer" if longer > length_change else "wider" if wider > width_change else "unchanged"
        rows.append({"crack": number, "status": status, "length_mm": crack.length_mm, "width_mm": crack.width_mm, "length_change_mm": longer, "width_change_mm": wider})
    for number in sorted(unmatched):
        rows.append({"crack": number, "status": "not found again"})
    return pd.DataFrame(rows).set_index("crack")
