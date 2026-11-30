import itertools
import json
from typing import Any

import numpy as np
import pytest
from test_mission import FAST, REFERENCE, TARGET, FakeDetector, FakeDrone, cartolina, fly_mission

from mission_delivery import flight_record
from mission_delivery.config import MissionConfig
from mission_delivery.mission import Mission, run
from mission_delivery.occupancy import from_run_length, run_length
from mission_delivery.projection import GroundPoint
from mission_delivery.replay import draw, replay

Logged = list[tuple[str, dict[str, Any]]]


@pytest.fixture
def logged(monkeypatch: pytest.MonkeyPatch) -> Logged:
    """The mission events, as they come back from the JSON of the flight log."""
    events: Logged = []

    def record(name: str, payload: dict[str, object]) -> None:
        events.append((name, json.loads(json.dumps(payload))))

    monkeypatch.setattr(flight_record, "log_mission_event", record)
    return events


def snapshots(events: Logged) -> list[dict[str, Any]]:
    return [payload for name, payload in events if name == "mission_snapshot"]


def test_run_length_round_trip() -> None:
    layer = np.array([[0, 0, 2], [2, 2, 0]], dtype=np.int32)

    assert run_length(layer) == [[0, 2], [2, 3], [0, 1]]
    np.testing.assert_array_equal(from_run_length(run_length(layer), (2, 3)), layer)


def test_config_first_then_a_snapshot_at_every_change_of_state(logged: Logged) -> None:
    fly_mission(REFERENCE)

    name, config = logged[0]
    assert name == "mission_config"
    assert config["target"] == [TARGET.north, TARGET.east]
    assert config["track"] == [list(corner) for corner in FAST.track]
    assert config["mission"]["photos_per_stop"] == FAST.photos_per_stop
    states = snapshots(logged)
    assert (states[0]["from"], states[0]["to"]) == (None, "TAKEOFF")
    assert states[-1]["to"] == "DONE"
    for previous, current in itertools.pairwise(states):
        assert current["from"] == previous["to"]
        assert current["from"] != current["to"]
    assert all(state["grid"]["rows"] > 0 for state in states)


def test_a_snapshot_after_observing_carries_the_photos_of_the_stop(logged: Logged) -> None:
    fly_mission(REFERENCE)

    stop = next(s for s in snapshots(logged)
                if s["from"] == "OBSERVE" and any(p["polygons"] for p in s["last_stop"]))
    assert len(stop["last_stop"]) == FAST.photos_per_stop
    photo = next(p for p in stop["last_stop"] if p["polygons"])
    assert len(photo["corners"]) == len(photo["polygons"]) == len(photo["confidences"])
    assert set(photo["pose"]) == {"north", "east", "height", "heading", "roll", "pitch"}


def test_the_replay_rebuilds_every_map_and_plan_of_a_delivery(logged: Logged) -> None:
    fly_mission(REFERENCE, heading=37.0)

    result = replay(logged[0][1], snapshots(logged))

    assert [step.problems for step in result.steps if step.problems] == []
    assert any(step.payload["from"] == "ARRIVED" for step in result.steps)


def test_the_replay_explains_a_landing_with_no_free_path(logged: Logged) -> None:
    wall = [cartolina(8.0, east) for east in (-4.5, -3.9, -3.3, -2.7, -2.1, -1.5, -0.9, -0.3,
                                              0.3, 0.9, 1.5, 2.1, 2.7, 3.3, 3.9, 4.5)]
    fly_mission(wall)

    result = replay(logged[0][1], snapshots(logged))

    assert [step.problems for step in result.steps if step.problems] == []
    last_plan = [s.payload for s in result.steps if s.payload["from"] == "PLAN"][-1]
    assert last_plan["to"] == "LAND"
    assert last_plan["path"] == []
    assert last_plan["landing_reason"].startswith("no free path")


def test_a_failed_photo_keeps_the_photos_taken_before_it(logged: Logged) -> None:
    def fail_second_photo(drone: FakeDrone, detector: FakeDetector) -> None:
        original = drone.take_photo

        def take_photo(*, command: str, resolution: str) -> bytes:
            if drone.photos >= 1:
                drone.photos += 1
                raise RuntimeError("TAKE_PHOTO_FAIL: no camera")
            return original(command=command, resolution=resolution)

        drone.take_photo = take_photo  # type: ignore[method-assign]

    fly_mission([], setup=fail_second_photo)

    landing = next(s for s in snapshots(logged) if s["to"] == "LAND")
    assert landing["from"] == "OBSERVE"
    assert len(landing["last_stop"]) == 1
    result = replay(logged[0][1], snapshots(logged))
    assert [step.problems for step in result.steps if step.problems] == []


def test_an_unexpected_error_is_in_the_last_snapshot(logged: Logged) -> None:
    drone = FakeDrone(fail_go_to=True)
    mission = Mission(target=TARGET, detector=FakeDetector(drone, []), config=FAST)

    with pytest.raises(RuntimeError, match="link lost"):
        run(drone, mission)  # type: ignore[arg-type]

    last = snapshots(logged)[-1]
    assert (last["from"], last["to"]) == ("FLY", "LAND")
    assert "link lost" in last["error"]


def test_a_failed_drone_read_does_not_stop_the_snapshot(logged: Logged) -> None:
    class Unreachable(FakeDrone):
        def get_heading(self) -> float:
            raise ConnectionError("telemetry down")

    mission = Mission(target=GroundPoint(5.0, 0.0), detector=FakeDetector(FakeDrone(), []),
                      config=MissionConfig())
    flight_record.log_snapshot(mission, Unreachable(), None, "TAKEOFF")  # type: ignore[arg-type]

    snapshot = snapshots(logged)[0]
    assert snapshot["heading"] is None
    assert "telemetry down" in snapshot["read_error"]


def test_every_snapshot_can_be_drawn(logged: Logged) -> None:
    fly_mission(REFERENCE)

    for snapshot in snapshots(logged)[:5]:
        image = draw(snapshot)
        assert image.ndim == 3 and image.shape[2] == 3


def test_the_body_on_the_track_edge_is_logged(logged: Logged) -> None:
    track = ((-1.5, -1.45), (16.5, -1.45), (16.5, 1.45), (-1.5, 1.45))
    mission = Mission(target=GroundPoint(15.0, 0.0), detector=FakeDetector(FakeDrone(), []),
                      config=MissionConfig(track=track))

    flight_record.log_snapshot(mission, FakeDrone(position=GroundPoint(5.0, 0.0)),  # type: ignore[arg-type]
                               "FLY", "OBSERVE")
    flight_record.log_snapshot(mission, FakeDrone(position=GroundPoint(5.0, 1.3)),  # type: ignore[arg-type]
                               "FLY", "OBSERVE")

    names = [name for name, _ in logged]
    assert names == ["mission_snapshot", "track_edge", "mission_snapshot"]
    assert snapshots(logged)[0]["track_clearance"] == pytest.approx(1.45, abs=1e-3)
    edge = logged[1][1]
    assert edge["track_clearance"] == pytest.approx(0.15, abs=1e-3)
    assert edge["position"]["east"] == pytest.approx(1.3)


def test_track_clearance_is_negative_outside() -> None:
    track = ((0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (0.0, 4.0))

    assert flight_record.track_clearance(track, GroundPoint(5.0, 2.0)) == pytest.approx(2.0)
    assert flight_record.track_clearance(track, GroundPoint(5.0, 4.5)) == pytest.approx(-0.5)
