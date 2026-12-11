"""Measuring the track and the target with the drone in hand (mission_delivery.points)."""

import datetime
import shlex
from collections.abc import Iterator
from pathlib import Path

import pytest

from mission_delivery import mission, points
from mission_delivery.projection import GroundPoint

SQUARE = [GroundPoint(0.0, -2.0), GroundPoint(10.0, -2.0), GroundPoint(10.0, 2.0),
          GroundPoint(0.0, 2.0)]
TARGET = GroundPoint(8.0, 0.0)


class Field:
    """The drone carried through `positions`, and the keys pressed at each prompt."""

    def __init__(self, positions: list[GroundPoint], answers: list[str]) -> None:
        self._positions: Iterator[GroundPoint] = iter(positions)
        self._answers: Iterator[str] = iter(answers)
        self.prompts: list[str] = []
        self.said: list[str] = []

    def read(self) -> GroundPoint:
        return next(self._positions)

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return next(self._answers)


def test_five_enters_measure_four_corners_then_the_target() -> None:
    field = Field([*SQUARE, TARGET], [""] * 5)

    measured = points.measure(field.read, field.ask, field.said.append)

    assert measured == [*SQUARE, TARGET]
    assert [p.split(":")[0] for p in field.prompts] == points.LABELS
    assert field.said[-1] == "salvo: N 8.00  L 0.00"


def test_r_measures_the_previous_point_again() -> None:
    wrong = GroundPoint(50.0, 50.0)
    field = Field([SQUARE[0], wrong, *SQUARE[1:], TARGET], ["", "", "r", "", "", "", ""])

    measured = points.measure(field.read, field.ask, field.said.append)

    assert measured == [*SQUARE, TARGET]
    assert "refazendo: Canto 2/4 da pista" in field.said


def test_r_before_any_point_does_nothing() -> None:
    field = Field([*SQUARE, TARGET], ["r", "", "", "", "", ""])

    assert points.measure(field.read, field.ask, field.said.append) == [*SQUARE, TARGET]
    assert "nenhum ponto para refazer" in field.said


def test_corners_out_of_order_are_measured_again() -> None:
    crossed = [SQUARE[0], SQUARE[2], SQUARE[1], SQUARE[3]]
    field = Field([*crossed, TARGET, *SQUARE, TARGET], [""] * 5 + ["1"] + [""] * 5)

    measured = points.measure(field.read, field.ask, field.said.append)

    assert measured == [*SQUARE, TARGET]
    assert any("cross" in line for line in field.said)


@pytest.mark.parametrize(("target", "reason"), [
    (GroundPoint(20.0, 0.0), "alvo fora da pista"),
    (GroundPoint(8.0, 1.85), "alvo a 0.15 m da borda da pista"),
])
def test_a_target_the_mission_would_refuse_is_measured_again(target: GroundPoint,
                                                             reason: str) -> None:
    # Enter at the question measures again from the target, the point to blame.
    field = Field([*SQUARE, target, TARGET], [""] * 5 + ["", ""])

    measured = points.measure(field.read, field.ask, field.said.append)

    assert measured == [*SQUARE, TARGET]
    assert any(reason in line for line in field.said)


def test_giving_up_after_a_refusal_returns_nothing() -> None:
    field = Field([*SQUARE, GroundPoint(20.0, 0.0)], [""] * 5 + ["s"])

    assert points.measure(field.read, field.ask, field.said.append) is None


def test_the_command_is_what_the_mission_takes(monkeypatch: pytest.MonkeyPatch) -> None:
    text = points.command([*SQUARE, TARGET], "http://127.0.0.1:8020")
    received = {}

    class ParsedError(Exception):
        pass

    def fake_mission(*, target: GroundPoint, detector: object, config: object) -> None:
        received.update(target=target, track=config.track)  # type: ignore[attr-defined]
        raise ParsedError

    monkeypatch.setattr(mission, "Mission", fake_mission)
    monkeypatch.setattr("drone_vision_core.ObbDetector", lambda model: None)
    words = shlex.split(text)
    assert words[:3] == [".venv/bin/python", "-m", "mission_delivery.mission"]
    with pytest.raises(ParsedError):
        mission.main(words[3:])

    assert received["target"] == TARGET
    assert received["track"] == tuple((p.north, p.east) for p in SQUARE)


def test_the_default_address_is_left_out_of_the_command() -> None:
    assert "--base-url" not in points.command([*SQUARE, TARGET])


def test_the_points_and_the_command_are_saved(tmp_path: Path) -> None:
    text = points.command([*SQUARE, TARGET])
    when = datetime.datetime(2026, 12, 11, 9, 30, 5)

    path = points.save([*SQUARE, TARGET], text, tmp_path, when)

    assert path.name == "2026-12-11_093005.txt"
    saved = path.read_text(encoding="utf-8")
    assert "Alvo: N 8.00  L 0.00" in saved
    assert text in saved
