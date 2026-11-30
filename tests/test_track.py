import pytest

from mission_delivery.projection import GroundPoint
from mission_delivery.track import track_clearance, track_problem

SQUARE = ((0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (0.0, 4.0))
FIRST_FLIGHT = ((-3.84, 2.97), (-1.63, -0.19), (8.88, 0.6), (5.49, 12.06))


def test_clearance_is_positive_inside_and_negative_outside() -> None:
    assert track_clearance(SQUARE, GroundPoint(5.0, 2.0)) == pytest.approx(2.0)
    assert track_clearance(SQUARE, GroundPoint(5.0, 4.5)) == pytest.approx(-0.5)


@pytest.mark.parametrize("track", [SQUARE, SQUARE[::-1], FIRST_FLIGHT, FIRST_FLIGHT[::-1],
                                   ((0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (3.0, 2.0),
                                    (0.0, 6.0))])
def test_a_simple_polygon_in_either_direction_is_valid(
    track: tuple[tuple[float, float], ...]
) -> None:
    assert track_problem(track) is None


@pytest.mark.parametrize(("track", "problem"), [
    (((0.0, 0.0), (1.0, 1.0)), "needs 3 or more corners"),
    (((0.0, 0.0), (0.0, 0.0), (5.0, 5.0), (0.0, 5.0)), "corners 1 and 2 are the same"),
    (((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)), "no area"),
    (((0.0, 0.0), (10.0, 4.0), (10.0, 0.0), (0.0, 4.0)), "edges 1 and 3 cross"),
    (((-3.84, 2.97), (8.88, 0.6), (-1.63, -0.19), (5.49, 12.06)), "edges 1 and 3 cross"),
    (((0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (5.0, 2.0), (0.0, 5.0)), "fold back"),
    (((0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 0.0 + 6.0), (3.0, 0.0)), "cross"),
])
def test_a_broken_polygon_is_refused(track: tuple[tuple[float, float], ...],
                                     problem: str) -> None:
    result = track_problem(track)
    assert result is not None and problem in result
