"""The simulated scenarios have, or lack, a path as they say (sim/scenarios.py)."""

import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))

from scenarios import (
    WIDTH_STEP,
    Scenario,
    fixed_scenarios,
    narrowest,
    random_layout,
    random_scenario,
    rotated,
    shifted,
    staggered_pair,
    zigzag,
)

from mission_delivery.config import PlannerConfig
from mission_delivery.projection import GroundPoint
from mission_delivery.track import track_clearance

FIXED = fixed_scenarios()


@pytest.mark.parametrize("scenario", FIXED, ids=[s.name for s in FIXED])
def test_fixed_scenario_matches_its_expectation(scenario: Scenario) -> None:
    """The exact-minimum scenario has a path only if detection is perfect."""
    assert scenario.has_path() is (scenario.expect in ("deliver", "uncertain"))


@pytest.mark.parametrize("scenario", [s for s in FIXED if s.expect == "deliver"],
                         ids=[s.name for s in FIXED if s.expect == "deliver"])
def test_delivering_scenarios_survive_detection_error(scenario: Scenario) -> None:
    """Every cartolina 5 cm bigger on each side still leaves a path."""
    grown = [dataclasses.replace(c, length=c.length + 0.1, width=c.width + 0.1)
             for c in scenario.cartolinas]
    assert dataclasses.replace(scenario, cartolinas=grown).has_path()


def test_the_width_is_the_narrowest_with_a_path() -> None:
    scenario = narrowest(zigzag)

    assert scenario.has_path()
    assert not zigzag(scenario.half_width - WIDTH_STEP / 2).has_path()


@pytest.mark.parametrize("seed", [3, 5, 7])
def test_random_scenarios_deliver_and_land(seed: int) -> None:
    assert random_scenario(seed, 7).has_path()
    assert not random_scenario(seed, 7, expect="land").has_path()


def test_a_random_layout_with_a_path_at_every_width_has_no_land_scenario() -> None:
    """With no margin at the track edge, some layouts cannot close the way."""
    assert random_scenario(1, 7).has_path()
    with pytest.raises(ValueError, match="every width that holds the cartolinas has a path"):
        random_scenario(1, 7, expect="land")


def test_random_scenario_is_repeatable() -> None:
    assert random_scenario(5, 7).cartolinas == random_scenario(5, 7).cartolinas


def test_too_many_cartolinas_for_the_track_are_rejected() -> None:
    with pytest.raises(ValueError, match="count must be"):
        random_layout(1, 50)


def _clearance(scenario: Scenario, point: GroundPoint) -> float:
    return track_clearance([(p.north, p.east) for p in scenario.track], point)


@pytest.mark.parametrize("scenario", FIXED, ids=[s.name for s in FIXED])
def test_the_drone_fits_at_home_and_at_the_target(scenario: Scenario) -> None:
    """Otherwise the mission refuses to take off (Mission.__post_init__)."""
    radius = PlannerConfig().drone_radius
    assert _clearance(scenario, GroundPoint(0.0, 0.0)) >= radius
    assert _clearance(scenario, scenario.target) >= radius


MOVED = [s for s in FIXED if s.name in ("diagonal_track", "offset_home", "origin_shift")]


@pytest.mark.parametrize("scenario", MOVED, ids=[s.name for s in MOVED])
def test_turned_and_moved_tracks_hold_every_cartolina(scenario: Scenario) -> None:
    for cartolina in scenario.cartolinas:
        for corner in cartolina.corners():
            assert _clearance(scenario, corner) >= -1e-6


def test_turning_and_moving_keep_every_distance() -> None:
    """Rotation and shift move the whole scene together, in either order."""
    plain = staggered_pair(1.5)
    for moved in (shifted(rotated(plain, 30.0), 0.4, -0.7),
                  rotated(shifted(plain, 0.4, -0.7), 30.0)):
        for before, after in zip(plain.cartolinas, moved.cartolinas, strict=True):
            assert _clearance(plain, GroundPoint(before.north, before.east)) == \
                pytest.approx(_clearance(moved, GroundPoint(after.north, after.east)))
        assert moved.has_path() is plain.has_path()


def test_a_home_too_close_to_the_edge_has_no_path() -> None:
    scenario = shifted(staggered_pair(1.0), 0.0, 0.8)  # HOME 0.2 m from the edge

    assert not scenario.has_path()
