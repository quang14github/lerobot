#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Stages, failure labels and the manual check, on made-up episodes whose right answer is known."""

import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

STUDY_DIR = Path(__file__).resolve().parents[2] / "examples" / "federated" / "vla_study"
sys.path.insert(0, str(STUDY_DIR))

import episode_report as er  # noqa: E402

STEPS, TARGET_X = 100, 0.30
TH = er.Thresholds()


def episode(
    *,
    closed=(20, 80),
    held=(22, 80),
    height=0.10,
    end_x=TARGET_X,
    on_target=True,
    success=False,
    touched_other=(),
    other_lift=0.0,
    closest=0.0,
    start_height=0.0,
):
    """An object carried in a straight line from x=0 to `end_x`, held in the steps `held`, then let go."""
    t = np.arange(STEPS + 1)
    pos = np.zeros((STEPS + 1, 3))
    pos[:, 2] = start_height
    contact = np.zeros(STEPS + 1, bool)
    if held:
        a, b = held
        contact[a:b] = True
        progress = np.clip((t - a) / (b - a), 0, 1)
        pos[:, 0] = progress * end_x
        up = (t > a + 3) & (t < b)
        pos[up, 2] = start_height * (1 - progress[up]) + height
        pos[t >= b, 2] = 0.005
    command = np.full(STEPS + 1, -1.0)
    if closed:
        command[closed[0] : closed[1]] = 1.0
    other = np.zeros((STEPS + 1, 1), bool)
    for s in touched_other:
        other[s] = True
    surface = np.where(contact, 0.0, 0.2)
    surface[closed[0] if closed else 10] = closest if not held else 0.0
    trace = {
        "object_pos": pos,
        "target_pos": np.tile([TARGET_X, 0.0, 0.0], (STEPS + 1, 1)),
        "finger_contact": contact,
        "supported": ~contact | (t <= (held[0] + 3 if held else STEPS)),
        "surface_distance": surface,
        "gripper_command": command,
        "others_contact": other,
        "others_z": np.where(other, other_lift, 0.0),
    }
    row = {
        "suite": "libero_spatial",
        "task_id": 0,
        "init_state": 0,
        "success": success,
        "timed_out": not success,
        "target": "plate_1",
        "target_body": "plate_1",
        "finger_contact": {
            "first_step": int(contact.argmax()) if contact.any() else None,
            "steps": int(contact.sum()),
        },
        "reach": {"min_surface_distance": float(100 * surface.min())},
        "final": {
            "horizontal_distance": float(100 * abs(pos[-1, 0] - TARGET_X)),
            "vertical_offset": float(100 * pos[-1, 2]),
            "target_contact": on_target,
            "libero_on_top": False,
        },
    }
    return row, trace


def passed(row, trace, th=TH):
    return [s for s, ok in er.stages(row, trace, th).items() if ok]


def test_a_success_passes_every_stage():
    row, trace = episode(success=True)
    assert passed(row, trace) == list(er.STAGES)
    assert er.label(row, trace, er.PICK, TH) == "success"


def test_place_ignores_the_horizontal_distance():
    row, trace = episode(end_x=TARGET_X - 0.045)
    assert passed(row, trace) == ["reach", "grasp", "carry", "place"]
    assert er.label(row, trace, er.PICK, TH) == "placed off target"


def test_place_on_a_region_is_over_the_region():
    row, trace = episode()
    row["target"], row["target_body"] = "basket_1_contain_region", "basket_1"
    assert "place" not in passed(row, trace)
    row["final"]["libero_on_top"] = True
    assert "place" in passed(row, trace)


def test_letting_go_next_to_the_target_is_off_target():
    row, trace = episode(end_x=0.2, on_target=False)
    assert passed(row, trace) == ["reach", "grasp", "carry"]
    assert er.label(row, trace, er.PICK, TH) == "placed off target"


def test_losing_the_object_with_a_closed_gripper_is_a_drop():
    row, trace = episode(closed=(20, STEPS + 1), held=(22, 60), end_x=0.2, on_target=False)
    assert er.label(row, trace, er.PICK, TH) == "dropped during carry"


def test_carry_works_for_objects_that_start_high_up():
    # From a 22 cm high cabinet down to the plate: most of the way it is below its start.
    row, trace = episode(start_height=0.22, height=0.05, success=True)
    assert (trace["object_pos"][30:79, 2] < 0.22).mean() > 0.5
    assert "carry" in passed(row, trace, er.Thresholds(carry=0.7))


def test_closing_without_lifting_is_a_missed_grasp():
    row, trace = episode(held=None, closed=(40, 60), closest=0.01, on_target=False)
    assert passed(row, trace) == ["reach"]
    assert er.label(row, trace, er.PICK, TH) == "missed grasp"


def test_closing_far_away_is_no_grasp_attempt():
    row, trace = episode(held=None, closed=(40, 60), closest=0.08, on_target=False)
    assert passed(row, trace) == []
    assert er.label(row, trace, er.PICK, TH) == "timeout"


def test_only_the_first_failure_counts():
    row, trace = episode(end_x=TARGET_X - 0.05, touched_other=range(5, 12))
    assert [f for _, f in er.failures(row, trace, TH)] == ["wrong object touched", "placed off target"]
    assert er.label(row, trace, er.PICK, TH) == "wrong object touched"


def test_brushing_another_object_is_not_a_failure():
    row, trace = episode(end_x=TARGET_X - 0.05, touched_other=(5, 6))
    assert er.label(row, trace, er.PICK, TH) == "placed off target"


def test_brushing_a_neighbour_while_grasping_is_not_a_failure():
    # Fingers on the neighbour for 10 steps, but within reach of the right object.
    row, trace = episode(end_x=TARGET_X - 0.05, touched_other=range(12, 22))
    trace["surface_distance"][12:22] = 0.01
    assert er.label(row, trace, er.PICK, TH) == "placed off target"


def test_lifting_the_neighbour_is_a_failure_even_next_to_the_object():
    row, trace = episode(
        held=None, closed=(10, 40), on_target=False, touched_other=range(12, 30), other_lift=0.05
    )
    trace["surface_distance"][10:40] = 0.01
    assert er.label(row, trace, er.PICK, TH) != "other"
    assert "wrong object touched" in [f for _, f in er.failures(row, trace, TH)]


def test_holding_the_object_until_time_runs_out_is_a_timeout():
    row, trace = episode(closed=(20, STEPS + 1), held=(22, STEPS + 1), on_target=False)
    assert er.label(row, trace, er.PICK, TH) == "timeout"


def test_pushing_the_object_without_closing_is_other():
    row, trace = episode(closed=None, held=(22, 40), height=0.0, end_x=0.05, on_target=False)
    assert er.label(row, trace, er.PICK, TH) == "other"


@pytest.mark.parametrize("th", [er.Thresholds(lift=12.0), er.Thresholds(carry=1.5)])
def test_thresholds_change_the_stages(th):
    row, trace = episode()
    assert "carry" in passed(row, trace) and "carry" not in passed(row, trace, th)


def test_task_types_cover_the_study_and_match_the_logged_instruction():
    types = json.loads(er.TASK_TYPES.read_text())
    for suite in ("libero_spatial", "libero_object", "libero_goal"):
        assert sorted(map(int, types[suite])) == list(range(10))
        assert {v["type"] for v in types[suite].values()} <= {er.PICK, er.OTHER_TASK}
    entry = types["libero_spatial"]["0"]
    row = {"suite": "libero_spatial", "task_id": 0, "instruction": entry["instruction"]}
    assert er.task_type(row, types) == er.PICK
    with pytest.raises(SystemExit, match="disagree"):
        er.task_type({**row, "instruction": "something else"}, types)


def write_run(folder: Path, instruction: str, episodes: list) -> Path:
    (folder / "traces").mkdir(parents=True)
    with (folder / "episodes.jsonl").open("w") as f:
        for state, (row, trace) in enumerate(episodes):
            np.savez(folder / "traces" / f"{state}.npz", **trace)
            row = {**row, "init_state": state, "instruction": instruction, "checkpoint": folder.name}
            row["final"]["held"] = False
            f.write(
                json.dumps({**row, "trace": f"traces/{state}.npz", "video": f"videos/{state}.mp4"}) + "\n"
            )
        f.write('{"cut short')
    return folder


def test_report_sample_and_agreement(tmp_path, capsys):
    instruction = json.loads(er.TASK_TYPES.read_text())["libero_spatial"]["0"]["instruction"]
    good = [episode(success=True) for _ in range(8)]
    off = [episode(end_x=TARGET_X - 0.045) for _ in range(4)]
    f = write_run(tmp_path / "fed", instruction, good[:4] + off)
    c = write_run(tmp_path / "cen", instruction, good)
    runs = [f"F={f}", f"C={c}"]
    assert er.report(Namespace(run=runs)) == 0
    text = capsys.readouterr().out
    assert "| success, given place | 4/8 = 50% [22, 78] | 8/8 = 100% [68, 100] |" in text
    assert "| 5 cm | 8/8" in text and "| 3 cm | 4/8" in text
    assert "the same in all 27: {'success': 27}" in text
    assert "F minus C = -50.0" in text

    out = tmp_path / "check.csv"
    assert er.sample(Namespace(run=runs, out=str(out), n=9, seed=0)) == 0
    rows = list(csv.DictReader(out.open()))
    assert sorted({(r["run"], r["auto_label"]) for r in rows}) == [
        ("C", "success"),
        ("F", "placed off target"),
        ("F", "success"),
    ]
    assert len(rows) == 9 and not any(r["manual_label"] for r in rows)
    with pytest.raises(SystemExit, match="exists already"):
        er.sample(Namespace(run=runs, out=str(out), n=9, seed=0))

    for i, r in enumerate(rows):
        r["manual_label"] = r["auto_label"] if i else "timeout"
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, er.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    capsys.readouterr()
    assert er.agreement(Namespace(csv=str(out))) == 0
    assert "Overall agreement: 8/9" in capsys.readouterr().out


def test_report_refuses_an_episode_twice(tmp_path):
    instruction = json.loads(er.TASK_TYPES.read_text())["libero_spatial"]["0"]["instruction"]
    f = write_run(tmp_path / "fed", instruction, [episode()])
    with pytest.raises(SystemExit, match="twice"):
        er.load([f"F={f}", f"F={f}"])
