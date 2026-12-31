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
"""The short centralized run: same settings, early stop, and its stop signal, with a fake trainer."""

import json
import sys
import threading
from argparse import Namespace
from pathlib import Path

import pytest

STUDY_DIR = Path(__file__).resolve().parents[2] / "examples" / "federated" / "vla_study"
sys.path.insert(0, str(STUDY_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import delay_test as dt  # noqa: E402
import early_centralized as ec  # noqa: E402
import episode_report as er  # noqa: E402
import grid  # noqa: E402
import study  # noqa: E402
from test_episode_report import TARGET_X, episode, write_run  # noqa: E402

CONFIG = {"steps": 250_000, "seed": 1000, "save_freq": 25_000, "output_dir": "old", "policy": {"lr": 1e-4}}

# Saves every 500 steps, 20 ms each, until it is told to stop, like the trainer.
TRAINER = """
import json, pathlib, signal, sys, time
out, config = pathlib.Path(sys.argv[1]), sys.argv[2]
stop = []
signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
out.mkdir(parents=True)
(out / "checkpoints.csv").write_text("step,lr,checkpoint\\n")
for step in range(500, 250_001, 500):
    model = out / "checkpoints" / f"{step:06d}" / "pretrained_model"
    model.mkdir(parents=True)
    (model / "train_config.json").write_text(config)
    with (out / "checkpoints.csv").open("a") as f:
        f.write(f"{step},0.0001,{step:06d}\\n")
    time.sleep(0.02)
    if stop:
        sys.exit(75)
"""


def write_config(train, step, config):
    path = train / "checkpoints" / f"{step:06d}" / "pretrained_model" / "train_config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(config))


def test_only_settings_that_matter_count():
    new = {**CONFIG, "save_freq": 500, "output_dir": "new", "trackio": {"enable": True}}
    assert ec.differences(new, CONFIG) == {}
    assert ec.differences({**new, "steps": 25_000}, CONFIG) == {"steps": (25_000, 250_000)}
    assert ec.differences({**new, "policy": {"lr": 1e-3}}, CONFIG) == {"policy.lr": (1e-3, 1e-4)}


def test_the_command_keeps_the_full_schedule(monkeypatch, tmp_path):
    for key, value in ec.STUDY.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("STUDY_ROOT", str(tmp_path))
    monkeypatch.setattr(grid, "benchmark_episodes", lambda s, b: [0, 1])
    s = grid.Settings.from_env()
    spec = grid.RunSpec("libero_spatial", "centralized", None, 1000, None)
    command = grid.centralized_command(
        spec, s, tmp_path, resume=False, overrides=[f"--save_freq={ec.SAVE_STEPS}"]
    )
    for flag in ("--steps=250000", "--save_freq=500", "--policy.scheduler_decay_steps=250000", "--seed=1000"):
        assert command.count(flag) == 1
    assert "--policy.scheduler_warmup_steps=7500" in command and "--batch_size=64" in command
    assert not any(c.startswith("--save_freq=25") for c in command)
    assert spec.study_id(s).endswith("_early")


@pytest.mark.parametrize("same", [True, False])
def test_training_stops_after_the_last_step_or_at_a_wrong_setting(tmp_path, monkeypatch, capsys, same):
    for key in ec.STUDY:
        monkeypatch.setenv(key, "")  # restored after the test, train() sets them
    monkeypatch.setenv("STUDY_ROOT", str(tmp_path / "study"))
    monkeypatch.setitem(study._stop, "requested", False)
    monkeypatch.setattr(study, "ensure_prepared", lambda s, b: None)
    monkeypatch.setattr(ec, "watch", lambda *a, f=ec.watch: f(*a, every=0.01))
    config = json.dumps(CONFIG if same else {**CONFIG, "seed": 1})

    def fake(spec, s, out, *, resume, overrides):
        assert not resume and overrides == ["--save_freq=500"]
        return [sys.executable, "-c", TRAINER, str(out), config]

    monkeypatch.setattr(grid, "centralized_command", fake)
    write_config(tmp_path / "old", ec.LAST_STEP, CONFIG)
    args = Namespace(like=tmp_path / "old", dry_run=False)
    assert ec.train(args) == (0 if same else 1)
    printed = capsys.readouterr().out
    out = next((tmp_path / "study").glob("studies/*_early/*/train"))
    if same:
        assert ec.LAST_STEP <= max(ec.saved_steps(out)) < ec.LAST_STEP + 5_000
        assert "settings match" in printed
        assert ec.train(args) == 0 and "already done" in capsys.readouterr().out
    else:
        assert max(ec.saved_steps(out)) < 10_000 and "seed: 1 | 1000" in printed


def test_a_run_that_ends_by_itself_ends_the_watch(tmp_path):
    finished = threading.Event()
    finished.set()
    ec.watch(tmp_path, CONFIG, pytest.fail, finished, [])


def test_evaluation_refuses_steps_that_were_not_saved(tmp_path):
    args = Namespace(train=tmp_path, out=tmp_path / "out", steps=[2500, 2600])
    with pytest.raises(SystemExit, match="2600"):
        ec.evaluate(args)


def test_neighbours_are_where_reach_first_gets_there():
    reach = {2500: 10.0, 5000: 80.0, 7500: 95.0, 10000: 90.0, 12500: 99.0}
    assert ec.neighbours(89.0, reach) == (5000, 7500)
    assert ec.neighbours(80.0, reach) == (2500, 5000)
    assert ec.neighbours(5.0, reach) is None and ec.neighbours(99.5, reach) is None
    assert ec.more_steps(5000, 7500) == "5500 6000 6500 7000"
    assert ec.more_steps(5000, 5500) == ""


def test_a_round_needs_both_neighbours_to_agree():
    damage, delay = dt.reading(-20, -2), dt.reading(-5, 5)
    assert ec.verdict([damage, damage]) == "damage" and ec.verdict([delay, delay]) == "delay"
    assert ec.verdict([damage, delay]) == "inconclusive"


@pytest.mark.parametrize(
    ("good_fed", "last", "expected"),
    [(2, "E5000", "damage"), (14, "E5000", "delay"), (2, "E7000", "damage (provisional")],
)
def test_report(tmp_path, good_fed, last, expected):
    instruction = json.loads(er.TASK_TYPES.read_text())["libero_spatial"]["0"]["instruction"]

    def write(folder, reached, good):
        """100 episodes: the first `good` succeed, `reached` reach, the rest stay away."""
        near = episode(end_x=TARGET_X - 0.045)
        away = episode(held=None, closed=None, closest=0.2, on_target=False)
        episodes = [episode(success=True) if i < good else near if i < reached else away for i in range(100)]
        write_run(folder / "task_0", instruction, episodes)
        (folder / "task_0" / "machine.json").write_text('{"cpu": "x"}')

    early, pass1 = tmp_path / "early", tmp_path / "pass1"
    for name, reached, good in (("E4500", 60, 9), (last, 98, 14), ("E25000", 100, 74)):
        write(early / name, reached, good)
    for name, reached in (("F60", 89), ("F80", 94), ("F100", 96)):
        write(pass1 / name, reached, good_fed)
    write(pass1 / "C25000", 100, 74)
    for folder in (early, pass1):
        (folder / "settings.json").write_text(
            '{"suite": "libero_spatial", "seed": 1000, "device": "cpu", "renderer": "osmesa"}'
        )
    args = Namespace(early=early, pass1=pass1, md=tmp_path / "early.md")
    assert ec.report(args) == 0
    text = args.md.read_text()
    assert "No clear difference in success" in text and "not valid" not in text
    assert f"{last} (98.0%)" in text and f"- F60: **{expected.split()[0]}**" in text
    assert f"all three rounds together: **{expected}" in text
    assert ("provisional" in text) == (last == "E7000")
    assert ('STEPS="5000 5500 6000 6500"' in text) == (last == "E7000")
    assert (tmp_path / "early_curves.png").stat().st_size > 10_000
