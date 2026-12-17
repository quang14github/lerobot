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
"""The delay test's queue, matching rule and report, without a simulator."""

import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import pytest

STUDY_DIR = Path(__file__).resolve().parents[2] / "examples" / "federated" / "vla_study"
sys.path.insert(0, str(STUDY_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import delay_test as dt  # noqa: E402
import episode_report as er  # noqa: E402
from test_episode_report import TARGET_X, episode, write_run  # noqa: E402


def make_runs(tmp_path, points):
    """Train folders with fake weights for the given checkpoints, written long ago."""
    trains = {"F": tmp_path / "fed", "C": tmp_path / "cen"}
    for arm, train in trains.items():
        (train / "checkpoints").mkdir(parents=True)
        for n in [n for a, n in points if a == arm]:
            weights = train / "checkpoints" / f"{n:06d}" / "pretrained_model" / dt.WEIGHTS[0]
            weights.parent.mkdir(parents=True)
            weights.write_text("w")
            old = time.time() - 2 * dt.SETTLED_S
            os.utime(weights, (old, old))
    return trains


def arguments(tmp_path, trains, **changes):
    base = {"fed": trains["F"], "cen": trains["C"], "out": tmp_path / "out", "n_episodes": 2, "only": None}
    return Namespace(**{**base, "shard": "0/1", "device": "cpu", "videos": False, **changes})


@pytest.fixture
def calls(monkeypatch):
    """Evaluations that were started; each succeeds and writes a result."""
    made = []

    def fake(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        made.append((out.parent.name, out.name.split(".")[0]))
        (out / "result.json").write_text("{}")
        return Namespace(returncode=0)

    monkeypatch.setattr(dt.subprocess, "run", fake)
    return made


def test_shards_cover_everything_once_and_a_rerun_does_nothing(tmp_path, calls):
    trains = make_runs(tmp_path, dt.points())
    for i in range(8):
        assert dt.run(arguments(tmp_path, trains, shard=f"{i}/8")) == 0
    assert len(calls) == len(set(calls)) == 2 * 10 * 10
    calls.clear()
    assert dt.run(arguments(tmp_path, trains)) == 0
    assert calls == []


def test_missing_and_half_written_checkpoints_wait(tmp_path, calls):
    trains = make_runs(tmp_path, [("F", 200), ("C", 25_000), ("C", 50_000)])
    fresh = trains["C"] / "checkpoints" / "050000" / "pretrained_model" / dt.WEIGHTS[0]
    os.utime(fresh)
    assert dt.run(arguments(tmp_path, trains)) == 0
    assert {c for c, _ in calls} == {"F200", "C25000"}
    old = time.time() - 2 * dt.SETTLED_S
    os.utime(fresh, (old, old))
    calls.clear()
    assert dt.run(arguments(tmp_path, trains)) == 0
    assert {c for c, _ in calls} == {"C50000"}


def test_failures_are_kept_and_tried_again(tmp_path, monkeypatch, calls):
    trains = make_runs(tmp_path, [("F", 200), ("C", 250_000)])
    works = dt.subprocess.run
    monkeypatch.setattr(dt.subprocess, "run", lambda *a, **k: Namespace(returncode=1))
    with pytest.raises(SystemExit, match="first 3"):
        dt.run(arguments(tmp_path, trains))
    assert len(list((tmp_path / "out" / "F200").glob("*.part-*"))) == 3
    monkeypatch.setattr(dt.subprocess, "run", works)
    assert dt.run(arguments(tmp_path, trains)) == 0
    assert len(calls) == 20


def test_other_settings_need_another_folder(tmp_path, calls):
    trains = make_runs(tmp_path, [("F", 200), ("C", 250_000)])
    dt.run(arguments(tmp_path, trains))
    with pytest.raises(SystemExit, match="other settings"):
        dt.run(arguments(tmp_path, trains, n_episodes=3))


def test_bracket():
    cen = {"C25000": 60.0, "C50000": 85.0, "C75000": 93.0, "C100000": 93.0}
    assert dt.bracket(90.0, cen) == ("C50000", "C75000")
    assert dt.bracket(93.0, cen) == ("C75000", "C100000")
    assert dt.bracket(99.0, cen) == ("C75000", "C100000")
    assert dt.bracket(50.0, cen) == ("C25000", "C50000")


def test_reading_follows_the_fixed_rule():
    assert dt.reading(-20, -2).startswith("damage")
    assert dt.reading(-8, 5).startswith("delay")
    assert dt.reading(-15, 5) == "inconclusive"


def test_report_tells_damage_from_delay(tmp_path):
    instruction = json.loads(er.TASK_TYPES.read_text())["libero_spatial"]["0"]["instruction"]

    def write(point, good):
        """20 episodes, of which the first `good` succeed and the rest are placed 4.5 cm off."""
        episodes = [episode(success=True) if i < good else episode(end_x=TARGET_X - 0.045) for i in range(20)]
        write_run(tmp_path / "p1" / point / "task_0", instruction, episodes)
        machine = {"cpu": "x", "renderer": "osmesa"}
        (tmp_path / "p1" / point / "task_0" / "machine.json").write_text(json.dumps(machine))

    for point, good in (("F180", 5), ("F200", 6), ("C25000", 18), ("C50000", 20)):
        write(point, good)
    md = tmp_path / "delay.md"
    assert dt.report(Namespace(pass1=tmp_path / "p1", pass2=None, md=md)) == 0
    text = md.read_text()
    assert "**Not complete.**" in text and "**Warning:**" not in text
    assert "F200 against every centralized checkpoint" in text
    assert "against C25000: success given reach -60.0 points" in text and "*damage" in text
    assert "| F200 | 20/20 = 100% [84, 100] |" in text and "6/20 = 30% [15, 52]" in text
    assert (tmp_path / "delay_curves.png").stat().st_size > 10_000
