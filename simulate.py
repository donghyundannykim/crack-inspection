"""Draw a concrete wall with known cracks and film it with a moving camera.

Real inspection footage belongs to the people who own the structures. A drawn
wall can be shared, and the true size of every crack is known.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

MM_PER_PIXEL = 0.5
WALL_HEIGHT, WALL_WIDTH = 720, 4800  # pixels, so 36 cm by 2.4 m
FRAME_WIDTH = 960
JOINTS = (430, 1080, 1720, 2260)  # mm along the wall


@dataclass(frozen=True)
class Crack:
    x: float  # start, mm along the wall
    y: float  # start, mm down the wall
    angle: float  # degrees
    length: float  # mm, measured along the crack
    width: float  # mm
    seed: int


FIRST_VISIT = [
    Crack(150, 90, 35, 180, 1.5, 1),
    Crack(520, 260, -20, 260, 2.0, 2),
    Crack(900, 60, 70, 220, 3.0, 3),
    Crack(1300, 200, 5, 320, 1.5, 4),
    Crack(1780, 280, -50, 200, 2.5, 5),
    Crack(2080, 100, 25, 150, 1.0, 6),
]


def second_visit() -> list[Crack]:
    """Cracks 2 and 4 grow, crack 5 widens and a new one appears."""
    cracks = list(FIRST_VISIT)
    cracks[1] = replace(cracks[1], length=330)
    cracks[3] = replace(cracks[3], length=400)
    cracks[4] = replace(cracks[4], width=3.5)
    return [*cracks, Crack(1180, 60, 20, 100, 1.5, 7)]


def crack_path(crack: Crack) -> np.ndarray:
    """A wandering line whose length along the path equals crack.length."""
    rng = np.random.default_rng(crack.seed)
    step = 4.0
    heading, angle, points = np.radians(crack.angle), 0.0, [np.array([crack.x, crack.y])]
    remaining = crack.length
    while remaining > 0:
        angle = 0.85 * angle + rng.normal(0, 0.16)
        size = min(step, remaining)
        points.append(points[-1] + size * np.array([np.cos(heading + angle), np.sin(heading + angle)]))
        remaining -= size
    return np.array(points)


def draw_wall(
    cracks: list[Crack], seed: int = 0, joints: tuple = JOINTS, width: int = WALL_WIDTH
) -> tuple[np.ndarray, np.ndarray]:
    """Return the wall as a grey image, and a mask with each crack numbered from 1."""
    rng = np.random.default_rng(seed)
    shape = (WALL_HEIGHT, width)
    wall = np.full(shape, 165, np.float32)
    for size, strength in ((90, 9), (12, 5), (2, 6)):  # stains, blotches, grain
        noise = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), size)
        wall += strength * noise / noise.std()
    for joint in joints:  # straight joints between panels: thin and dark, but not cracks
        x = int(joint / MM_PER_PIXEL)
        wall[:, x : x + 4] = 85
    for _ in range(width // 40):  # small dark air holes
        centre = (int(rng.integers(width)), int(rng.integers(WALL_HEIGHT)))
        cv2.circle(wall, centre, int(rng.integers(2, 5)), 95, -1, cv2.LINE_AA)

    # Draw at four times the size, then shrink, to keep fractions of a pixel.
    zoom = 4
    truth = np.zeros(shape, np.uint8)
    for number, crack in enumerate(cracks, start=1):
        points = np.round(crack_path(crack) / MM_PER_PIXEL * zoom).astype(np.int32)
        big = np.zeros((WALL_HEIGHT * zoom, width * zoom), np.uint8)
        cv2.polylines(big, [points], False, 255, max(1, round(crack.width / MM_PER_PIXEL * zoom)))
        cover = cv2.resize(big, shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        wall = wall * (1 - cover) + 60 * cover
        truth[cover > 0.5] = number
    return np.clip(wall, 0, 255).astype(np.uint8), truth


def film(wall: np.ndarray, seed: int = 0):
    """Yield (frame, true camera position) as the camera moves along the wall."""
    rng = np.random.default_rng(seed)
    x = 0
    while x + FRAME_WIDTH <= wall.shape[1]:
        frame = cv2.GaussianBlur(wall[:, x : x + FRAME_WIDTH], (0, 0), 0.7).astype(np.float32)
        frame *= rng.uniform(0.85, 1.1)  # lighting changes
        frame += rng.normal(0, 4, frame.shape)
        yield np.clip(frame, 0, 255).astype(np.uint8), x
        x += int(rng.integers(35, 66))
