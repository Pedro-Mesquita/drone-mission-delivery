import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from test_mission import REFERENCE, fly_mission

from mission_delivery import flight_record, mission_map
from mission_delivery.mission import _save_mission_map

PHOTO_COLOR = (10, 200, 30)  # BGR of every fake photo


def write_run(run_dir: Path, events: list[tuple[str, dict[str, Any]]], *,
              images: bool = True, drop_detections: int = 0) -> None:
    """Writes the mission events as mission_core.jsonl, and one detection with its
    input image per photo as vision_core.jsonl."""
    run_dir.mkdir(parents=True)
    lines = [{"id": f"{index:08d}", "event": "mission_event",
              "data": {"name": name, "payload": payload}}
             for index, (name, payload) in enumerate(events)]
    (run_dir / "mission_core.jsonl").write_text("".join(json.dumps(line) + "\n"
                                                        for line in lines))
    photos = [photo for name, payload in events
              if name == "mission_snapshot" and payload["from"] == "OBSERVE"
              for photo in payload["last_stop"]]
    vision = []
    (run_dir / "images").mkdir()
    for index, photo in enumerate(photos[drop_detections:]):
        parent = f"{index:08d}a"
        path = f"images/{index:04d}.png"
        if images:
            cv2.imwrite(str(run_dir / path), np.full((72, 128, 3), PHOTO_COLOR, np.uint8))
        regions = [[[0, 0], [1, 0], [1, 1], [0, 1]]] * len(photo["polygons"])
        vision.append({"id": f"{index:08d}b", "event": "image_saved", "parent_id": parent,
                       "data": {"step": "input", "path": path}})
        vision.append({"id": f"{index:08d}c", "event": "detection_finished",
                       "parent_id": parent,
                       "data": {"detections": [{"region": r} for r in regions]}})
    (run_dir / "vision_core.jsonl").write_text("".join(json.dumps(line) + "\n"
                                                       for line in vision))


@pytest.fixture
def flown(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(flight_record, "log_mission_event",
                        lambda name, payload: events.append(
                            (name, json.loads(json.dumps(payload)))))
    fly_mission(REFERENCE)
    return events


def photo_pixels(image: np.ndarray) -> int:
    return int(np.count_nonzero(np.all(image == PHOTO_COLOR, axis=2)))


def test_a_delivery_is_drawn_as_two_panels_over_the_photo_mosaic(
    tmp_path: Path, flown: list[tuple[str, dict[str, Any]]]
) -> None:
    run_dir = tmp_path / "run"
    write_run(run_dir, flown)

    path = mission_map.save(run_dir)

    image = cv2.imread(str(path))
    assert path == run_dir / mission_map.FILE_NAME
    assert image is not None
    one_panel = mission_map.render(run_dir)[:, : image.shape[1] // 2]
    assert image.shape[1] == 2 * one_panel.shape[1]
    assert photo_pixels(image) > 0


def test_photos_that_do_not_match_the_detections_are_left_out(
    tmp_path: Path, flown: list[tuple[str, dict[str, Any]]]
) -> None:
    run_dir = tmp_path / "run"
    write_run(run_dir, flown, drop_detections=1)

    image = mission_map.render(run_dir)

    assert photo_pixels(image) == 0


def test_a_run_without_images_is_still_drawn(
    tmp_path: Path, flown: list[tuple[str, dict[str, Any]]]
) -> None:
    run_dir = tmp_path / "run"
    write_run(run_dir, flown, images=False)

    image = mission_map.render(run_dir)

    assert image.ndim == 3
    assert photo_pixels(image) == 0


def test_a_log_without_mission_config_is_refused(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    write_run(run_dir, [])

    with pytest.raises(ValueError, match="no mission_config"):
        mission_map.render(run_dir)


def test_drawing_the_map_after_the_flight_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AERORIO_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("AERORIO_RUN_ID", "missing-run")

    _save_mission_map()

    assert not (tmp_path / "missing-run" / mission_map.FILE_NAME).exists()
