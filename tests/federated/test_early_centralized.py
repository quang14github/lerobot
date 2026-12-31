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

import early_centralized as ec  # noqa: E402
import grid  # noqa: E402
import study  # noqa: E402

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
