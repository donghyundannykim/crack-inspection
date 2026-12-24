import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from inspection import camera_shift, compare, map_wall, measure, path_length, threshold_detector
from simulate import MM_PER_PIXEL, Crack, crack_path, draw_wall, film

CRACK = Crack(150, 90, 35, 180, 2.0, 1)


@pytest.fixture(scope="module")
def footage():
    wall, truth = draw_wall([CRACK], seed=3, joints=(), width=1500)
    return wall, truth, list(film(wall, seed=3))


def test_drawn_crack_has_the_requested_length():
    steps = np.diff(crack_path(CRACK), axis=0)
    assert np.hypot(*steps.T).sum() == pytest.approx(CRACK.length)


def test_camera_shift_matches_the_true_movement(footage):
    _, _, frames = footage
    for (a, x), (b, y) in zip(frames, frames[1:]):
        assert abs(camera_shift(a, b) - (y - x)) <= 1


def test_crack_seen_in_many_frames_is_counted_once(footage):
    _, _, frames = footage
    found = measure(map_wall((f for f, _ in frames), threshold_detector), MM_PER_PIXEL)
    assert len(found) == 1
    assert found.iloc[0].length_mm == pytest.approx(CRACK.length, rel=0.1)


def test_a_false_alarm_in_one_frame_is_outvoted(footage):
    _, _, frames = footage
    calls = iter(range(len(frames)))

    def detect(frame):
        mask = np.zeros(frame.shape, bool)
        if next(calls) == 5:
            mask[300:304, 400:600] = True
        return mask

    assert not map_wall((f for f, _ in frames), detect).any()


def test_path_length_of_straight_and_diagonal_lines():
    assert path_length(np.ones((1, 11), bool)) == 10
    assert path_length(np.eye(11, dtype=bool)) == pytest.approx(10 * np.sqrt(2))


def test_compare_names_each_change():
    def crack(left, length, width):
        return {"left_mm": left, "top_mm": 0, "right_mm": left + length, "bottom_mm": 20, "length_mm": length, "width_mm": width}

    before = pd.DataFrame([crack(0, 100, 1), crack(300, 100, 1), crack(600, 100, 1), crack(900, 50, 1)], index=[1, 2, 3, 4])
    after = pd.DataFrame([crack(0, 100, 1), crack(300, 150, 1), crack(600, 100, 2), crack(1200, 80, 1)], index=[1, 2, 3, 4])
    assert compare(before, after)["status"].tolist() == ["unchanged", "longer", "wider", "new", "not found again"]
