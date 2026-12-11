"""Measures the track corners and the target with the drone in hand.

Run it on the Pi with the UAV API up. Carry the drone to each corner of the
track, in order around it, then to the target, and press Enter at each one:
its position is read from the UAV API (NED, the frame of `--track` and
`--target`). `r` + Enter measures the previous point again. At the end the
points are checked as the mission checks them before takeoff, and the mission
command is printed and saved under `points/`.

Run: python -m mission_delivery.points [--base-url URL]
"""

from __future__ import annotations

import argparse
import datetime
from collections.abc import Callable, Sequence
from pathlib import Path

from drone_mission_core import DEFAULT_BASE_URL, Drone

from mission_delivery.config import PlannerConfig
from mission_delivery.projection import GroundPoint
from mission_delivery.track import track_clearance, track_problem

CORNERS = 4
LABELS = [f"Canto {index}/{CORNERS} da pista" for index in range(1, CORNERS + 1)] + ["Alvo"]
SAVE_DIR = Path("points")
MISSION = ".venv/bin/python -m mission_delivery.mission"


def collect(
    read_position: Callable[[], GroundPoint],
    ask: Callable[[str], str],
    say: Callable[[str], None] = print,
    points: Sequence[GroundPoint] = (),
) -> list[GroundPoint]:
    """Reads one position per Enter until every point of `LABELS` is measured,
    starting after `points`; `r` drops the last one to measure it again."""
    measured = list(points)
    while len(measured) < len(LABELS):
        label = LABELS[len(measured)]
        answer = ask(f"{label}: posicione o drone e aperte Enter (r = refazer o anterior) ")
        answer = answer.strip().lower()
        if answer == "r":
            if measured:
                measured.pop()
                say(f"refazendo: {LABELS[len(measured)]}")
            else:
                say("nenhum ponto para refazer")
            continue
        if answer:
            say("aperte só Enter, ou r + Enter para refazer o anterior")
            continue
        point = read_position()
        measured.append(point)
        say(f"salvo: N {point.north:.2f}  L {point.east:.2f}")
    return measured


def problem(points: Sequence[GroundPoint]) -> tuple[int, str] | None:
    """Why the mission would refuse these points before takeoff, with the index of
    the first point to measure again; None if it would accept them."""
    track = [(point.north, point.east) for point in points[:CORNERS]]
    found = track_problem(track)
    if found is not None:
        return 0, f"pista: {found}"
    target = points[CORNERS]
    clearance = track_clearance(track, target)
    radius = PlannerConfig().drone_radius
    if clearance < 0:
        return CORNERS, "alvo fora da pista"
    if clearance < radius:
        return CORNERS, (f"alvo a {clearance:.2f} m da borda da pista: o drone "
                         f"(raio {radius:.2f} m) não cabe")
    return None


def command(points: Sequence[GroundPoint], base_url: str = DEFAULT_BASE_URL) -> str:
    target = points[CORNERS]
    track = " ".join(f"{point.north:.2f} {point.east:.2f}" for point in points[:CORNERS])
    text = f"{MISSION} --target {target.north:.2f} {target.east:.2f} --track {track}"
    return text if base_url == DEFAULT_BASE_URL else f"{text} --base-url {base_url}"


def save(points: Sequence[GroundPoint], mission_command: str, directory: Path = SAVE_DIR,
         now: datetime.datetime | None = None) -> Path:
    """Writes the points and the command to `directory`/<date>_<time>.txt."""
    now = now or datetime.datetime.now()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{now:%Y-%m-%d_%H%M%S}.txt"
    lines = [f"{label}: N {point.north:.2f}  L {point.east:.2f}"
             for label, point in zip(LABELS, points, strict=True)]
    path.write_text("\n".join([*lines, "", mission_command, ""]), encoding="utf-8")
    return path


def measure(
    read_position: Callable[[], GroundPoint],
    ask: Callable[[str], str],
    say: Callable[[str], None] = print,
) -> list[GroundPoint] | None:
    """Collects the points until the mission would accept them; None if the user
    gives up after a refused set."""
    points = collect(read_position, ask, say)
    while (found := problem(points)) is not None:
        first, reason = found
        say(f"a missão recusaria esses pontos: {reason}")
        answer = ask(f"refazer a partir de qual ponto? (1-{len(LABELS)}, Enter = "
                     f"{first + 1}, s = sair) ").strip().lower()
        if answer == "s":
            return None
        start = first if not answer else int(answer) - 1 if answer.isdigit() else -1
        if not 0 <= start < len(LABELS):
            say(f"responda um número de 1 a {len(LABELS)}, Enter ou s")
            continue
        points = collect(read_position, ask, say, points[:start])
    return points


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="UAV API address")
    args = parser.parse_args(argv)

    with Drone(args.base_url) as drone:
        def read_position() -> GroundPoint:
            position = drone.get_ned_position()
            return GroundPoint(round(position.north, 2), round(position.east, 2))

        points = measure(read_position, input)
    if points is None:
        raise SystemExit("nenhum comando gerado")
    mission_command = command(points, args.base_url)
    path = save(points, mission_command)
    print(f"\nComando da missão (salvo em {path}):\n\n{mission_command}\n")
    print("Antes de voar: não desligue nem troque a bateria do drone (a origem das "
          "coordenadas muda e os pontos deixam de valer). Decole de dentro da pista, a "
          f"pelo menos {PlannerConfig().drone_radius:.2f} m da borda: a missão confere ao "
          "iniciar.")


if __name__ == "__main__":
    main()
