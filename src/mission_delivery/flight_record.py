"""What the mission writes to the flight log, so a run can be rebuilt and debugged.

The `mission_event`s of the flight log (contract v5), in `mission_core.jsonl`:

* `mission_config`, once before takeoff: target, track and every setting the
  mission flies with, plus the command line.
* `mission_snapshot`, at the start and at every change of state, written just
  before the state machine's own `state_transition`: the states, the drone's
  position and heading, the goal and leg, the last plan and flown segment, the
  landing reason, the photos of the last stop, the whole occupancy grid and
  `track_clearance`, the distance from the drone's center to the track edge
  (negative outside the track).
* `track_edge`, with each snapshot whose drone body (`drone_radius`) touches or
  crosses the track edge. The planner keeps only the center inside the track,
  so this is a warning, not a failure.

`mission_delivery.replay` reads them back. Points are `[north, east]` in meters
from HOME. Reading the drone for a snapshot never stops the mission: a failed
read is logged as null with the error.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

import cv2
import numpy as np
from drone_mission_core import Drone, log_mission_event

from mission_delivery.perception import PhotoRecord
from mission_delivery.projection import GroundPoint, Pose

if TYPE_CHECKING:
    from mission_delivery.mission import Mission

_logger = logging.getLogger(__name__)


def log_config(mission: Mission) -> None:
    log_mission_event(
        "mission_config",
        {
            "argv": sys.argv,
            "target": _point(mission.target),
            "track": [list(corner) for corner in mission.config.track],
            "mission": dataclasses.asdict(mission.config),
            "planner": dataclasses.asdict(mission.planner),
            "camera": dataclasses.asdict(mission.camera.config),
            "inflation": mission.grid.inflation,
        },
    )


def log_snapshot(
    mission: Mission,
    drone: Drone,
    from_state: str | None,
    to_state: str,
    *,
    error: str | None = None,
) -> None:
    drone_state: dict[str, object] = {"position": None, "heading": None,
                                      "track_clearance": None}
    try:
        position = drone.get_ned_position()
        drone_state["position"] = {"north": position.north, "east": position.east,
                                   "altitude": position.altitude}
        clearance = track_clearance(mission.config.track,
                                    GroundPoint(position.north, position.east))
        drone_state["track_clearance"] = clearance
        drone_state["heading"] = drone.get_heading()
    except Exception as read_error:  # a snapshot must never stop the mission
        drone_state["read_error"] = repr(read_error)
    else:
        if clearance < mission.planner.drone_radius:
            _logger.warning("drone body on the track edge: center %.2f m from it (%s -> %s)",
                            clearance, from_state, to_state)
            log_mission_event("track_edge", {
                "from": from_state,
                "to": to_state,
                "returning": mission.returning,
                "position": drone_state["position"],
                "track_clearance": clearance,
                "drone_radius": mission.planner.drone_radius,
            })
    log_mission_event(
        "mission_snapshot",
        {
            "from": from_state,
            "to": to_state,
            **drone_state,
            "goal": _point(mission.goal),
            "returning": mission.returning,
            "stops": mission.stops,
            "landing_reason": mission.landing_reason,
            "error": error,
            "plan_start": None if mission.plan_start is None else _point(mission.plan_start),
            "path": _points(mission.path),
            "segment": _points(mission.segment),
            "last_stop": [_photo(photo) for photo in mission.last_stop],
            "grid": mission.grid.to_log(),
        },
    )


def track_clearance(track: Sequence[Sequence[float]], point: GroundPoint) -> float:
    """Distance in meters from `point` to the edge of `track` (corners as north, east):
    positive inside, negative outside."""
    contour = np.array([[east, north] for north, east in track], dtype=np.float32)
    return float(cv2.pointPolygonTest(contour, (point.east, point.north), measureDist=True))


def _point(point: GroundPoint) -> list[float]:
    return [point.north, point.east]


def _points(points: Sequence[GroundPoint]) -> list[list[float]]:
    return [_point(point) for point in points]


def _pose(pose: Pose) -> dict[str, float]:
    return {"north": pose.north, "east": pose.east, "height": pose.height,
            "heading": math.degrees(pose.yaw), "roll": pose.roll, "pitch": pose.pitch}


def _photo(photo: PhotoRecord) -> dict[str, object]:
    return {
        "pose": _pose(photo.pose),
        "corners": [[list(corner) for corner in box] for box in photo.corners],
        "polygons": [_points(polygon) for polygon in photo.polygons],
        "confidences": photo.confidences,
    }
