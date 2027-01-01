"""Test fixtures build raw arrays in memory; no physical camera is opened."""

import math

import cv2
import numpy as np

from colliding.experiment import StableApp

RED = (0, 0, 230)
GREEN = (0, 200, 0)
BLUE = (220, 75, 15)
YELLOW = (8, 226, 246)


def scene(*discs, shape=(360, 640), blur=0):
    image = np.full((*shape, 3), 239, np.uint8)
    for disc in discs:
        if disc is None:
            continue
        x = disc["x"]
        y = disc.get("y", 160)
        if "body" in disc:
            cv2.circle(image, (x, y), disc.get("radius", 44), disc["body"], -1)
        for i in range(3):
            if i in disc.get("hide", ()):
                continue
            alpha = math.radians(-90 + 120 * i + disc.get("angle", 0))
            arm = disc.get("arm", 28)
            point = (x + round(arm * math.cos(alpha)), y + round(arm * math.sin(alpha)))
            color = disc.get("color", RED)
            if i == 0:
                color = disc.get("tip", color)
            cv2.circle(image, point, disc.get("r", 6), color, -1)
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    return image


def region(x, y=160, half=43):
    return [(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)]


def select(app, points):
    app.mouse(cv2.EVENT_LBUTTONDOWN, *points[0])
    for p in points[1:]:
        app.mouse(cv2.EVENT_MOUSEMOVE, *p)
    app.mouse(cv2.EVENT_LBUTTONUP, *points[-1])


def prepare(case, frame, regions, live=True, span=10, start=True, h=None, fps=100.0):
    app = StableApp(frame, fps)
    case.addCleanup(app.close)
    app.live_source = live
    app.calibrate(np.eye(3) if h is None else h)
    app.diff_span = span
    for i, points in enumerate(regions):
        select(app, points)
        case.assertEqual(len(app.proposals), i + 1, app.message)
    if start:
        app.confirm()
    return app
