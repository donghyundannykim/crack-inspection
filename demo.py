"""Inspect the simulated wall on two visits and check the measurements.

    python demo.py                                      # threshold baseline
    python demo.py --weights runs/crack/weights/best.pt # trained model
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from inspection import YoloDetector, compare, map_wall, measure, threshold_detector
from simulate import FIRST_VISIT, MM_PER_PIXEL, draw_wall, film, second_visit

OUTPUT = Path(__file__).parent / "output"


def check(found: pd.DataFrame, wall_mask: np.ndarray, truth: np.ndarray, cracks: list) -> dict:
    """Compare what was measured with the cracks that were drawn."""
    truth = truth[:, : wall_mask.shape[1]]
    errors, matched = [], set()
    for number, row in found.iterrows():
        box = truth[
            int(row.top_mm / MM_PER_PIXEL) : int(row.bottom_mm / MM_PER_PIXEL) + 1,
            int(row.left_mm / MM_PER_PIXEL) : int(row.right_mm / MM_PER_PIXEL) + 1,
        ]
        inside = np.bincount(box.ravel(), minlength=len(cracks) + 1)[1:]
        if inside.max() == 0:
            continue
        true = cracks[inside.argmax()]
        matched.add(int(inside.argmax()))
        errors.append((abs(row.length_mm / true.length - 1), row.width_mm - true.width))
    lengths, widths = np.array(errors).T if errors else (np.array([np.nan]),) * 2
    return {
        "cracks_drawn": len(cracks),
        "found": len(matched),
        "false_alarms": len(found) - len(errors),
        "length_error": lengths.mean(),
        "width_error_mm": widths.mean(),
    }


def picture(wall: np.ndarray, found: pd.DataFrame, changes: pd.DataFrame) -> np.ndarray:
    """The second visit with a box and a label on every crack."""
    colours = {"unchanged": (120, 120, 120), "longer": (48, 114, 244), "wider": (48, 114, 244), "new": (70, 70, 236)}
    image = cv2.cvtColor(wall, cv2.COLOR_GRAY2BGR)
    for number, crack in found.iterrows():
        status = changes.loc[number, "status"]
        left, top, right, bottom = (int(v / MM_PER_PIXEL) for v in crack[["left_mm", "top_mm", "right_mm", "bottom_mm"]])
        cv2.rectangle(image, (left - 12, top - 12), (right + 12, bottom + 12), colours[status], 4)
        text = f"{number} {status}: {crack.length_mm:.0f} x {crack.width_mm:.1f} mm"
        size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
        x = min(max(left - 12, 0), image.shape[1] - size[0] - 10)
        y = top - 26 if top > 80 else min(bottom + 52, image.shape[0] - 16)
        cv2.rectangle(image, (x - 6, y - size[1] - 10), (x + size[0] + 6, y + 12), (255, 255, 255), -1)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (25, 25, 25), 2, cv2.LINE_AA)
    return cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", help="trained YOLO segmentation weights")
    weights = parser.parse_args().weights
    detect = YoloDetector(weights) if weights else threshold_detector

    OUTPUT.mkdir(exist_ok=True)
    tables, checks = [], []
    for visit, cracks in enumerate((FIRST_VISIT, second_visit()), start=1):
        wall, truth = draw_wall(cracks)
        mask = map_wall((frame for frame, _ in film(wall, seed=visit)), detect)
        tables.append(measure(mask, MM_PER_PIXEL))
        checks.append({"visit": visit, **check(tables[-1], mask, truth, cracks)})
    changes = compare(*tables)
    print(pd.DataFrame(checks).set_index("visit").round(2).to_string())
    print(changes.round(1).to_string())
    changes.round(2).to_csv(OUTPUT / "changes.csv")
    cv2.imwrite(str(OUTPUT / "second_visit.png"), picture(wall, tables[-1], changes))


if __name__ == "__main__":
    main()
