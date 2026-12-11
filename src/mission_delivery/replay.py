"""Rebuilds a flown mission from its flight log, to debug it.

Reads `mission_config` and the `mission_snapshot`s of a run (`flight_record`)
and replays them with the mission's own code: each stop's photos are
projected again and added to a fresh grid, the plans are made again, and both
are checked against what the drone logged. Prints one line per change of
state; with `--png DIR`, also draws the logged map of every snapshot.

Run: python -m mission_delivery.replay flight_logs/<run_id> [--png DIR] [--map]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from mission_delivery import mission_map
from mission_delivery.config import CameraConfig, MissionConfig, PlannerConfig
from mission_delivery.occupancy import OccupancyGrid, from_run_length
from mission_delivery.perception import record_coverage, record_photo
from mission_delivery.planner import plan_path, seen_prefix
from mission_delivery.projection import Camera, GroundPoint, Pose, polygon_to_ground

Payload = dict[str, Any]

_TOLERANCE = 1e-6  # meters, for points that were logged as floats
_GRID_LAYERS = ("hits", "seen", "blocked")


@dataclass
class Step:
    """One snapshot and what the replay found about it."""

    payload: Payload
    problems: list[str]


@dataclass
class Replay:
    config: Payload
    steps: list[Step]


def load(run_dir: Path) -> tuple[Payload, list[Payload]]:
    """The `mission_config` and the `mission_snapshot`s of a run, in order."""
    events = []
    for line in (run_dir / "mission_core.jsonl").read_text(encoding="ascii").splitlines():
        event = json.loads(line)
        if event["event"] == "mission_event":
            events.append(event)
    events.sort(key=lambda event: event["id"])
    configs = [e["data"]["payload"] for e in events if e["data"]["name"] == "mission_config"]
    if not configs:
        raise ValueError(f"{run_dir}: no mission_config event (flown before contract v5?)")
    snapshots = [e["data"]["payload"] for e in events if e["data"]["name"] == "mission_snapshot"]
    return configs[0], snapshots


def replay(config: Payload, snapshots: Sequence[Payload]) -> Replay:
    mission = _mission_config(config)
    planner = PlannerConfig(**config["planner"])
    camera = Camera(CameraConfig.from_log(config["camera"]))
    track = [GroundPoint(north, east) for north, east in mission.track]
    grid = OccupancyGrid(track, planner)
    steps = []
    for snapshot in snapshots:
        problems: list[str] = []
        if (snapshot["from"], snapshot["to"]) == ("ARRIVED", "OBSERVE"):
            grid = OccupancyGrid(track, planner)  # the way back starts from an empty map
        if snapshot["from"] == "OBSERVE":
            _replay_stop(grid, camera, mission, snapshot["last_stop"], problems)
        problems += _compare_grid(grid, snapshot["grid"])
        if snapshot["from"] == "PLAN":
            problems += _replan(grid, snapshot)
        steps.append(Step(snapshot, problems))
    return Replay(config, steps)


def _mission_config(config: Payload) -> MissionConfig:
    values = dict(config["mission"])
    values["track"] = tuple(tuple(corner) for corner in values["track"])
    return MissionConfig(**values)


def _replay_stop(grid: OccupancyGrid, camera: Camera, config: MissionConfig,
                 photos: Sequence[Payload], problems: list[str]) -> None:
    for index, photo in enumerate(photos):
        pose = _pose(photo["pose"])
        polygons = []
        for corners, logged in zip(photo["corners"], photo["polygons"], strict=True):
            polygon = polygon_to_ground(corners, camera, pose)
            if polygon is None or not _same_points(polygon, logged):
                problems.append(f"photo {index + 1}: projection differs from the log")
            polygons.append([GroundPoint(north, east) for north, east in logged])
        record_photo(grid, camera, config, pose, polygons)
    # The mission marks the stop as seen only when every photo succeeded.
    if photos and len(photos) == config.photos_per_stop:
        record_coverage(grid, camera, _pose(photos[0]["pose"]))


def _compare_grid(grid: OccupancyGrid, logged: Payload) -> list[str]:
    rebuilt: Payload = grid.to_log()
    problems = []
    for layer in _GRID_LAYERS:
        if rebuilt[layer] != logged[layer]:
            shape = (logged["rows"], logged["cols"])
            differing = int(np.count_nonzero(
                from_run_length(rebuilt[layer], shape) != from_run_length(logged[layer], shape)))
            problems.append(f"grid {layer}: {differing} cells differ from the rebuilt map")
    return problems


def _replan(grid: OccupancyGrid, snapshot: Payload) -> list[str]:
    if snapshot["plan_start"] is None:
        return []
    start = GroundPoint(*snapshot["plan_start"])
    goal = GroundPoint(*snapshot["goal"])
    path = plan_path(grid, start, goal) or []
    problems = []
    if not _same_points(path, snapshot["path"]):
        problems.append("plan differs from the log")
    elif snapshot["to"] == "FLY" and not _same_points(seen_prefix(grid, start, path),
                                                      snapshot["segment"]):
        problems.append("flown segment differs from the log")
    return problems


def _pose(logged: Payload) -> Pose:
    return Pose(north=logged["north"], east=logged["east"], height=logged["height"],
                yaw=math.radians(logged["heading"]), roll=logged["roll"],
                pitch=logged["pitch"])


def _same_points(points: Sequence[GroundPoint], logged: Sequence[Sequence[float]]) -> bool:
    return len(points) == len(logged) and all(
        abs(point.north - north) <= _TOLERANCE and abs(point.east - east) <= _TOLERANCE
        for point, (north, east) in zip(points, logged, strict=True)
    )


# ---------------------------------------------------------------- report


def describe(step: Step) -> str:
    s = step.payload
    position = s["position"]
    where = ("position ?" if position is None
             else f"N{position['north']:6.2f} E{position['east']:6.2f} "
                  f"alt {position['altitude']:4.1f}")
    parts = [f"{s['from'] or '-':>8} -> {s['to']:<8}", where, f"stops {s['stops']:3d}"]
    if s["from"] == "OBSERVE":
        boxes = [len(photo["polygons"]) for photo in s["last_stop"]]
        parts.append(f"boxes/photo {boxes}")
    if s["from"] == "PLAN":
        parts.append("no path" if not s["path"] else
                     f"plan {_route(s['path'])} | flies {_route(s['segment'])}")
    if s["to"] == "LAND" and s["landing_reason"]:
        parts.append(f"reason: {s['landing_reason']}")
    if s["error"]:
        parts.append(f"error: {s['error']}")
    parts.append("OK" if not step.problems else "MISMATCH: " + "; ".join(step.problems))
    return "  ".join(parts)


def _route(points: Sequence[Sequence[float]]) -> str:
    return " ".join(f"({north:.2f},{east:.2f})" for north, east in points) or "-"


# ---------------------------------------------------------------- drawing

_PIXELS_PER_CELL = 4
_COLORS = {  # BGR
    "unseen": (40, 40, 40),
    "seen": (200, 200, 200),
    "outside": (90, 60, 60),
    "blocked": (120, 200, 230),
    "pending": (0, 150, 255),
    "obstacle": (0, 0, 220),
    "path": (200, 120, 0),
    "segment": (0, 170, 0),
    "drone": (255, 0, 255),
    "goal": (0, 0, 0),
}


def draw(snapshot: Payload) -> NDArray[np.uint8]:
    """The logged map of a snapshot, north up, with the plan and the drone."""
    grid = snapshot["grid"]
    shape = (grid["rows"], grid["cols"])
    hits = from_run_length(grid["hits"], shape)
    layers = {name: from_run_length(grid[name], shape).astype(bool)
              for name in ("seen", "outside", "blocked")}
    image = np.zeros((*shape, 3), dtype=np.uint8)
    image[:] = _COLORS["unseen"]
    image[layers["seen"]] = _COLORS["seen"]
    image[layers["blocked"]] = _COLORS["blocked"]
    image[layers["outside"]] = _COLORS["outside"]
    image[(hits > 0) & (hits < grid["confirm_hits"])] = _COLORS["pending"]
    image[hits >= grid["confirm_hits"]] = _COLORS["obstacle"]
    image = cv2.resize(image, (shape[1] * _PIXELS_PER_CELL, shape[0] * _PIXELS_PER_CELL),
                       interpolation=cv2.INTER_NEAREST)

    def pixel(north: float, east: float) -> tuple[int, int]:
        col = (east - grid["east_min"]) / grid["cell_size"] * _PIXELS_PER_CELL
        row = (north - grid["north_min"]) / grid["cell_size"] * _PIXELS_PER_CELL
        return round(col), round(row)

    start = snapshot["plan_start"]
    for name in ("path", "segment"):
        points = ([start] if start else []) + snapshot[name]
        for a, b in itertools.pairwise(points):
            cv2.line(image, pixel(*a), pixel(*b), _COLORS[name], 2)
    cv2.drawMarker(image, pixel(*snapshot["goal"]), _COLORS["goal"], cv2.MARKER_CROSS, 14, 2)
    if snapshot["position"] is not None:
        position = snapshot["position"]
        cv2.circle(image, pixel(position["north"], position["east"]), 5, _COLORS["drone"], -1)
    image = np.ascontiguousarray(image[::-1])  # north up
    label = f"{snapshot['from']} -> {snapshot['to']}  stops {snapshot['stops']}"
    cv2.putText(image, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return image


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("run_dir", type=Path, help="flight_logs/<run_id>")
    parser.add_argument("--png", type=Path, help="directory for one map image per snapshot")
    parser.add_argument("--map", action="store_true",
                        help=f"draw the whole mission on the photo mosaic, in run_dir/"
                             f"{mission_map.FILE_NAME}")
    args = parser.parse_args(argv)

    config, snapshots = load(args.run_dir)
    result = replay(config, snapshots)
    print("command:", " ".join(config["argv"]))
    print(f"target {config['target']}  track {config['track']}  "
          f"inflation {config['inflation']:.2f} m")
    for step in result.steps:
        print(describe(step))
    mismatches = sum(1 for step in result.steps if step.problems)
    print(f"{len(result.steps)} snapshots, {mismatches} with mismatches")
    if args.png is not None:
        args.png.mkdir(parents=True, exist_ok=True)
        for index, step in enumerate(result.steps):
            s = step.payload
            name = f"{index:04d}_{s['from'] or 'START'}-{s['to']}.png"
            cv2.imwrite(str(args.png / name), draw(s))
        print(f"maps in {args.png}")
    if args.map:
        print(f"mission map: {mission_map.save(args.run_dir)}")


if __name__ == "__main__":
    main()
