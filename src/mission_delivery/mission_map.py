"""One picture of a whole mission, drawn from its flight log.

Every photo of the run is projected onto the ground with the pose it was
taken at, building a top-down mosaic (north up, `CM_PER_PIXEL`). Over it, one
panel per leg (way out, way back) draws that leg's final occupancy grid (every
cell), the cartolinas the camera saw, every A* plan, the stops actually flown,
the track edge, HOME, the target and the `track_edge` warnings.

The mission writes it to `<run_dir>/mission_map.png` after landing;
`python -m mission_delivery.replay <run_dir> --map` draws it again from the log.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from mission_delivery.config import CameraConfig
from mission_delivery.occupancy import from_run_length
from mission_delivery.projection import Camera, Pose, polygon_to_ground

Payload = dict[str, Any]
Image = NDArray[np.uint8]

CM_PER_PIXEL = 1.0
FILE_NAME = "mission_map.png"
_MARGIN = 1.0  # meters of ground drawn around the track
_HEADER = 70  # pixels of text above each panel

# BGR
_UNSEEN = (45, 45, 45)
_BLOCKED = (60, 200, 240)
_PENDING = (0, 150, 255)
_OBSTACLE = (0, 0, 230)
_GRID_LINE = (255, 255, 255)
_TRACK = (255, 255, 255)
_PLANS = (230, 160, 60)
_LAST_PLAN = (255, 90, 0)
_FLOWN = (255, 0, 255)
_DETECTION = (0, 0, 255)
_HOME = (0, 255, 0)
_TARGET = (0, 255, 255)
_EDGE_WARNING = (0, 0, 255)
_LEGEND = (
    (_BLOCKED, "inflado"), (_PENDING, "pendente"), (_OBSTACLE, "cartolina"),
    (_PLANS, "planos"), (_LAST_PLAN, "ultimo plano"), (_FLOWN, "paradas"),
    (_HOME, "HOME"), (_TARGET, "alvo"), (_DETECTION, "caixa detectada"),
    (_EDGE_WARNING, "X = helice na borda"),
)


@dataclass
class Photo:
    leg: str  # "ida" or "volta"
    pose: Pose
    polygons: list[list[list[float]]]
    image: Path | None


@dataclass
class Leg:
    name: str
    snapshots: list[Payload]
    photos: list[Photo]


def save(run_dir: Path) -> Path:
    """Draws the mission of `run_dir` and writes it to `<run_dir>/mission_map.png`."""
    path = run_dir / FILE_NAME
    cv2.imwrite(str(path), render(run_dir))
    return path


def render(run_dir: Path, *, cm_per_pixel: float = CM_PER_PIXEL) -> Image:
    events = _events(run_dir / "mission_core.jsonl")
    payloads = [e["data"] for e in events if e["event"] == "mission_event"]
    configs = [p["payload"] for p in payloads if p["name"] == "mission_config"]
    if not configs:
        raise ValueError(f"{run_dir}: no mission_config event (flown before contract v5?)")
    config = configs[0]
    snapshots = [p["payload"] for p in payloads if p["name"] == "mission_snapshot"]
    warnings = [p["payload"] for p in payloads if p["name"] == "track_edge"]
    camera = Camera(CameraConfig.from_log(config["camera"]))
    photos = _photos(snapshots, _input_images(run_dir))
    canvas = _Canvas(config, snapshots, cm_per_pixel)
    mosaic = canvas.mosaic(photos, camera)
    legs = [Leg("ida", [s for s in snapshots if not s["returning"]], []),
            Leg("volta", [s for s in snapshots if s["returning"]], [])]
    for photo in photos:
        next(leg for leg in legs if leg.name == photo.leg).photos.append(photo)
    panels = [canvas.panel(mosaic, leg, config, warnings, run_dir.name)
              for leg in legs if leg.snapshots]
    image = np.hstack(panels) if len(panels) > 1 else panels[0]
    return np.vstack([image, _legend(image.shape[1])])


def _legend(width: int) -> Image:
    """Color legend, wrapped to `width`."""
    entries = [(color, text, 30 + 8 * len(text)) for color, text in _LEGEND]
    rows: list[list[tuple[tuple[int, int, int], str, int]]] = [[]]
    used = 8
    for entry in entries:
        if rows[-1] and used + entry[2] > width:
            rows.append([])
            used = 8
        rows[-1].append(entry)
        used += entry[2]
    legend = np.full((10 + 22 * len(rows), width, 3), 20, dtype=np.uint8)
    for index, row in enumerate(rows):
        x, y = 8, 8 + 22 * index
        for color, text, step in row:
            cv2.rectangle(legend, (x, y), (x + 12, y + 12), color, -1)
            cv2.putText(legend, text, (x + 16, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1, cv2.LINE_AA)
            x += step
    return legend


# ---------------------------------------------------------------- log


def _home(config: Payload) -> list[float]:
    """HOME in the UAV API's NED frame; logs before `home` was logged had it at 0, 0."""
    home: list[float] = config.get("home", [0.0, 0.0])
    return home


def _events(path: Path) -> list[Payload]:
    events = [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()]
    return sorted(events, key=lambda event: event["id"])


def _input_images(run_dir: Path) -> list[tuple[Path, list[list[list[float]]]]]:
    """The input image and the boxes of each successful detection, in order."""
    path = run_dir / "vision_core.jsonl"
    if not path.exists():
        return []
    events = _events(path)
    inputs = {e["parent_id"]: run_dir / e["data"]["path"] for e in events
              if e["event"] == "image_saved" and e["data"]["step"] == "input"}
    return [(inputs[e["parent_id"]], [d.get("region", []) for d in e["data"]["detections"]])
            for e in events
            if e["event"] == "detection_finished" and e["parent_id"] in inputs]


def _photos(snapshots: Sequence[Payload],
            images: Sequence[tuple[Path, list[list[list[float]]]]]) -> list[Photo]:
    """Every photo of the run, matched in order with the detector's input images.

    The mission runs the detector once per photo it keeps, so the n-th successful
    detection is the n-th photo. A photo whose box count differs from its image's
    detection is left without image.
    """
    photos = []
    for snapshot in snapshots:
        if snapshot["from"] != "OBSERVE":
            continue
        for logged in snapshot["last_stop"]:
            pose = Pose(north=logged["pose"]["north"], east=logged["pose"]["east"],
                        height=logged["pose"]["height"],
                        yaw=math.radians(logged["pose"]["heading"]),
                        roll=logged["pose"]["roll"], pitch=logged["pose"]["pitch"])
            photos.append(Photo("volta" if snapshot["returning"] else "ida", pose,
                                logged["polygons"], None))
    if len(images) == len(photos):
        for photo, (image, boxes) in zip(photos, images, strict=True):
            if len(boxes) >= len(photo.polygons):
                photo.image = image
    return photos


# ---------------------------------------------------------------- drawing


class _Canvas:
    """Ground in meters to canvas pixels: north up, east to the right."""

    def __init__(self, config: Payload, snapshots: Sequence[Payload],
                 cm_per_pixel: float) -> None:
        home = _home(config)
        norths = [north for north, _ in config["track"]] + [home[0], config["target"][0]]
        easts = [east for _, east in config["track"]] + [home[1], config["target"][1]]
        for snapshot in snapshots:
            if snapshot["position"] is not None:
                norths.append(snapshot["position"]["north"])
                easts.append(snapshot["position"]["east"])
        self.scale = 100.0 / cm_per_pixel  # pixels per meter
        self.north_max = max(norths) + _MARGIN
        self.east_min = min(easts) - _MARGIN
        self.width = math.ceil((max(easts) + _MARGIN - self.east_min) * self.scale)
        self.height = math.ceil((self.north_max - (min(norths) - _MARGIN)) * self.scale)

    def pixel(self, north: float, east: float) -> tuple[float, float]:
        return (east - self.east_min) * self.scale, (self.north_max - north) * self.scale

    def point(self, north: float, east: float) -> tuple[int, int]:
        x, y = self.pixel(north, east)
        return round(x), round(y)

    def mosaic(self, photos: Sequence[Photo], camera: Camera) -> Image:
        canvas = np.full((self.height, self.width, 3), _UNSEEN, dtype=np.uint8)
        w, h = camera.config.width, camera.config.height
        for photo in photos:
            if photo.image is None:
                continue
            image = cv2.imread(str(photo.image))
            ground = polygon_to_ground([(0, 0), (w, 0), (w, h), (0, h)], camera, photo.pose)
            if image is None or ground is None:
                continue
            ih, iw = image.shape[:2]
            source = np.array([[0, 0], [iw, 0], [iw, ih], [0, ih]], dtype=np.float32)
            target = np.array([self.pixel(p.north, p.east) for p in ground], dtype=np.float32)
            warp = cv2.getPerspectiveTransform(source, target)
            size = (self.width, self.height)
            warped = cv2.warpPerspective(image, warp, size)
            mask = cv2.warpPerspective(np.full((ih, iw), 255, np.uint8), warp, size)
            canvas[mask > 0] = warped[mask > 0]
        return canvas

    def panel(self, mosaic: Image, leg: Leg, config: Payload, warnings: Sequence[Payload],
              run_id: str) -> Image:
        image = mosaic.copy()
        last = leg.snapshots[-1]
        self._grid(image, last["grid"])
        for photo in leg.photos:
            for polygon in photo.polygons:
                points = np.array([self.point(n, e) for n, e in polygon], np.int32)
                cv2.polylines(image, [points], True, _DETECTION, 1, cv2.LINE_AA)
        track = np.array([self.point(n, e) for n, e in config["track"]], np.int32)
        cv2.polylines(image, [track], True, _TRACK, 2, cv2.LINE_AA)
        plans = [s for s in leg.snapshots if s["from"] == "PLAN" and s["path"]]
        for snapshot in plans:
            self._route(image, snapshot["plan_start"], snapshot["path"], _PLANS, 1)
        if plans:
            self._route(image, plans[-1]["plan_start"], plans[-1]["path"], _LAST_PLAN, 3)
        stops = [self.point(s["position"]["north"], s["position"]["east"])
                 for s in leg.snapshots if s["position"] is not None and s["from"] == "OBSERVE"]
        if stops:
            cv2.polylines(image, [np.array(stops, np.int32)], False, _FLOWN, 2, cv2.LINE_AA)
            for stop in stops:
                cv2.circle(image, stop, 4, _FLOWN, -1, cv2.LINE_AA)
        for warning in warnings:
            if warning["returning"] == (leg.name == "volta"):
                position = warning["position"]
                cv2.drawMarker(image, self.point(position["north"], position["east"]),
                               _EDGE_WARNING, cv2.MARKER_TILTED_CROSS, 18, 3)
        cv2.drawMarker(image, self.point(*_home(config)), _HOME, cv2.MARKER_SQUARE, 22, 3)
        cv2.drawMarker(image, self.point(*config["target"]), _TARGET, cv2.MARKER_STAR, 26, 2)
        return np.vstack([self._header(leg, last, run_id), image])

    def _grid(self, image: Image, grid: Payload) -> None:
        shape = (grid["rows"], grid["cols"])
        hits = from_run_length(grid["hits"], shape)
        blocked = from_run_length(grid["blocked"], shape).astype(bool)
        outside = from_run_length(grid["outside"], shape).astype(bool)
        layers = (
            (blocked & ~outside, _BLOCKED, 0.30),
            ((hits > 0) & (hits < grid["confirm_hits"]), _PENDING, 0.65),
            (hits >= grid["confirm_hits"], _OBSTACLE, 0.65),
        )
        size = grid["cell_size"]
        for layer, color, alpha in layers:
            overlay = image.copy()
            for row, col in zip(*np.nonzero(layer), strict=True):
                south = grid["north_min"] + row * size
                west = grid["east_min"] + col * size
                cv2.rectangle(overlay, self.point(south + size, west),
                              self.point(south, west + size), color, -1)
            cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, dst=image)
        lines = image.copy()
        inside = np.nonzero(~outside)
        if inside[0].size:
            row_lo, row_hi = inside[0].min(), inside[0].max() + 1
            col_lo, col_hi = inside[1].min(), inside[1].max() + 1
            north_lo = grid["north_min"] + row_lo * size
            north_hi = grid["north_min"] + row_hi * size
            east_lo = grid["east_min"] + col_lo * size
            east_hi = grid["east_min"] + col_hi * size
            for col in range(col_lo, col_hi + 1):
                east = grid["east_min"] + col * size
                cv2.line(lines, self.point(north_lo, east), self.point(north_hi, east),
                         _GRID_LINE, 1)
            for row in range(row_lo, row_hi + 1):
                north = grid["north_min"] + row * size
                cv2.line(lines, self.point(north, east_lo), self.point(north, east_hi),
                         _GRID_LINE, 1)
        cv2.addWeighted(lines, 0.12, image, 0.88, 0, dst=image)

    def _route(self, image: Image, start: Sequence[float] | None,
               path: Sequence[Sequence[float]], color: tuple[int, int, int],
               thickness: int) -> None:
        points = ([start] if start is not None else []) + list(path)
        cv2.polylines(image, [np.array([self.point(n, e) for n, e in points], np.int32)],
                      False, color, thickness, cv2.LINE_AA)

    def _header(self, leg: Leg, last: Payload, run_id: str) -> Image:
        header = np.full((_HEADER, self.width, 3), 20, dtype=np.uint8)
        stops = sum(1 for s in leg.snapshots if s["from"] == "OBSERVE")
        boxes = sum(len(p.polygons) for p in leg.photos)
        lines = [f"{leg.name.upper()}  run {run_id}",
                 f"{stops} paradas, {len(leg.photos)} fotos, {boxes} caixas",
                 f"fim: {last['from']} -> {last['to']}  {last['landing_reason']}"]
        for index, text in enumerate(lines):
            cv2.putText(header, text, (8, 20 + 22 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return header
