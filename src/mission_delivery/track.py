"""Geometry of the track (geofence): corners as (north, east) in meters from HOME.

The corners are joined in the order given and the last one back to the first.
Either direction (clockwise or not) is valid; edges that cross are not.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import cv2
import numpy as np

from mission_delivery.projection import GroundPoint

Corners = Sequence[Sequence[float]]

_EPSILON = 1e-9


def track_clearance(track: Corners, point: GroundPoint) -> float:
    """Distance in meters from `point` to the edge of `track`: positive inside,
    negative outside."""
    contour = np.array([[east, north] for north, east in track], dtype=np.float32)
    return float(cv2.pointPolygonTest(contour, (point.east, point.north), measureDist=True))


def track_problem(track: Corners) -> str | None:
    """Why `track` is not a usable polygon, or None if it is."""
    corners = [(float(north), float(east)) for north, east in track]
    if len(corners) < 3:
        return f"needs 3 or more corners, got {len(corners)}"
    edges = list(zip(corners, corners[1:] + corners[:1], strict=True))
    for index, (start, end) in enumerate(edges):
        if _same(start, end):
            return f"corners {index + 1} and {(index + 1) % len(corners) + 1} are the same point"
    if all(abs(_cross(corners[0], corners[1], corner)) <= _EPSILON for corner in corners):
        return "has no area: every corner is on one line"
    for (i, first), (j, second) in itertools.combinations(enumerate(edges), 2):
        adjacent = j == i + 1 or (i == 0 and j == len(edges) - 1)
        if adjacent:
            if _folds_back(first, second) if j == i + 1 else _folds_back(second, first):
                return f"edges {i + 1} and {j + 1} fold back over each other"
        elif _segments_touch(*first, *second):
            return (f"edges {i + 1} and {j + 1} cross: list the corners in order "
                    "around the track")
    return None


def _same(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return abs(a[0] - b[0]) <= _EPSILON and abs(a[1] - b[1]) <= _EPSILON


def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
    return (abs(_cross(a, b, p)) <= _EPSILON
            and min(a[0], b[0]) - _EPSILON <= p[0] <= max(a[0], b[0]) + _EPSILON
            and min(a[1], b[1]) - _EPSILON <= p[1] <= max(a[1], b[1]) + _EPSILON)


def _segments_touch(a: tuple[float, float], b: tuple[float, float],
                    c: tuple[float, float], d: tuple[float, float]) -> bool:
    """Whether segments ab and cd share any point, touching included."""
    d1, d2 = _cross(c, d, a), _cross(c, d, b)
    d3, d4 = _cross(a, b, c), _cross(a, b, d)
    if ((d1 > _EPSILON and d2 < -_EPSILON) or (d1 < -_EPSILON and d2 > _EPSILON)) and (
            (d3 > _EPSILON and d4 < -_EPSILON) or (d3 < -_EPSILON and d4 > _EPSILON)):
        return True
    return (_on_segment(a, c, d) or _on_segment(b, c, d)
            or _on_segment(c, a, b) or _on_segment(d, a, b))


def _folds_back(first: tuple[tuple[float, float], tuple[float, float]],
                second: tuple[tuple[float, float], tuple[float, float]]) -> bool:
    """Whether `second`, which starts where `first` ends, goes back along `first`."""
    (a, b), (_, c) = first, second
    if abs(_cross(a, b, c)) > _EPSILON:
        return False
    forward = (b[0] - a[0], b[1] - a[1])
    onward = (c[0] - b[0], c[1] - b[1])
    return forward[0] * onward[0] + forward[1] * onward[1] < 0
