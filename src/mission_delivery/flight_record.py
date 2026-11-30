"""What the mission writes to the flight log, so a run can be rebuilt and debugged.

Two `mission_event`s of the flight log (contract v5), in `mission_core.jsonl`:

* `mission_config`, once before takeoff: target, track and every setting the
  mission flies with, plus the command line.
* `mission_snapshot`, at the start and at every change of state, written just
  before the state machine's own `state_transition`: the states, the drone's
  position and heading, the goal and leg, the last plan and flown segment, the
  landing reason, the photos of the last stop and the whole occupancy grid.

`mission_delivery.replay` reads them back. Points are `[north, east]` in meters
from HOME. Reading the drone for a snapshot never stops the mission: a failed
read is logged as null with the error.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

from drone_mission_core import Drone, log_mission_event

from mission_delivery.perception import PhotoRecord
from mission_delivery.projection import GroundPoint, Pose

if TYPE_CHECKING:
    from mission_delivery.mission import Mission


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
    drone_state: dict[str, object] = {"position": None, "heading": None}
    try:
        position = drone.get_ned_position()
        drone_state["position"] = {"north": position.north, "east": position.east,
                                   "altitude": position.altitude}
        drone_state["heading"] = drone.get_heading()
    except Exception as read_error:  # a snapshot must never stop the mission
        drone_state["read_error"] = repr(read_error)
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
