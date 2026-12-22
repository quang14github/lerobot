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
"""The client test's queue, averaging check and report, without a simulator."""

import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import pytest
import torch

STUDY_DIR = Path(__file__).resolve().parents[2] / "examples" / "federated" / "vla_study"
sys.path.insert(0, str(STUDY_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import client_test as ct  # noqa: E402
import delay_test as dt  # noqa: E402
import episode_report as er  # noqa: E402
from test_episode_report import TARGET_X, episode, write_run  # noqa: E402

HELD = {0: [4, 8], 1: [0, 7]}
SETTINGS = {"fed": "run", "suite": "libero_spatial", "seed": 1000, "device": "cpu", "renderer": "osmesa"}


def instruction(task):
    return json.loads(er.TASK_TYPES.read_text())["libero_spatial"][str(task)]["instruction"]


@pytest.fixture
def train(tmp_path):
    """A federated run with two clients and old, fake weights of round 60."""
    folder = tmp_path / "train"
    folder.mkdir()
    clients = [{"client_id": c, "tasks": {instruction(t): {} for t in ts}} for c, ts in HELD.items()]
    (folder / "manifest.json").write_text(json.dumps({"clients": clients}))
    for c in HELD:
        weights = ct.client_model(folder, 60, c) / dt.WEIGHTS[0]
        weights.parent.mkdir(parents=True)
        weights.write_text("w")
        old = time.time() - 2 * dt.SETTLED_S
        os.utime(weights, (old, old))
    return folder


def test_each_client_runs_only_on_its_own_tasks(tmp_path, train, monkeypatch):
    made = []

    def fake(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        made.append((out.parent.name, out.name.split(".")[0], command[command.index("--checkpoint") + 1]))
        return Namespace(returncode=0)

    monkeypatch.setattr(dt.subprocess, "run", fake)
    args = {"fed": train, "out": tmp_path / "out", "rounds": [60, 100], "n_episodes": 2, "device": "cpu"}
    for shard in ("0/2", "1/2", "0/1"):  # the last one finds nothing left to do
        assert ct.run(Namespace(**args, shard=shard, videos=False)) == 0
    assert sorted(m[:2] for m in made) == [
        ("F60_client0", "task_4"),
        ("F60_client0", "task_8"),
        ("F60_client1", "task_0"),
        ("F60_client1", "task_7"),
    ]
    assert all(f"/{name.split('_')[1][:-1]}_{name[-1]}/" in path for name, _, path in made)


def test_averaging_error():
    a, b = "x.lm_expert.y.lora_A.weight", "x.lm_expert.y.lora_B.weight"
    torch.manual_seed(0)
    clients = [{a: torch.randn(2, 6), b: torch.randn(5, 2)} for _ in range(3)]
    shared = {k: sum(c[k] for c in clients) / 3 for k in (a, b)}
    off, parts = ct.averaging_error(clients, shared)
    assert off < 1e-6 and parts["expert"][0] > 0.1
    # With the same A everywhere, averaging the factors is exact. A wrong shared model is noticed.
    same = [{a: clients[0][a], b: c[b]} for c in clients]
    off, parts = ct.averaging_error(same, shared)
    assert off > 0.1 and parts["expert"][0] < 1e-5


def test_reading_follows_the_fixed_rule():
    assert ct.reading(-3, 8).startswith("averaging removes little")
    assert ct.reading(2, 9).startswith("averaging removes little")
    assert ct.reading(5, 20).startswith("averaging removes a skill")
    assert ct.reading(-5, 20) == "inconclusive"


def test_report_pairs_the_client_with_the_shared_model(tmp_path):
    def write(folder, task, good):
        episodes = [episode(success=True) if i < good else episode(end_x=TARGET_X - 0.045) for i in range(20)]
        for row, _ in episodes:
            row["task_id"] = task
        log = write_run(folder / f"task_{task}", instruction(task), episodes) / "episodes.jsonl"
        log.write_text(log.read_text().replace(f'"checkpoint": "task_{task}"', '"checkpoint": "same"'))
        (folder / f"task_{task}" / "machine.json").write_text('{"cpu": "x", "renderer": "osmesa"}')

    clients, shared = tmp_path / "clients", tmp_path / "pass1"
    write(clients / "F60_client0", 4, 18)
    for task, good in ((4, 6), (5, 20)):  # nobody evaluated a client on task 5: it must not count
        write(shared / "F60", task, good)
    for folder in (clients, shared):
        (folder / "settings.json").write_text(json.dumps(SETTINGS))
    args = Namespace(clients=clients, shared=shared, md=tmp_path / "client.md")
    assert ct.report(args) == 0
    text = args.md.read_text()
    assert "Success on 20 shared states: +60.0" in text and "*averaging removes a skill" in text
    assert "**Not complete:** 1 of 10 tasks" in text and "**Warning:**" not in text
    assert "| 0 | 4 | 20/20" in text and "6/20 = 30% [15, 52] |" in text
    (shared / "settings.json").write_text(json.dumps({**SETTINGS, "renderer": "egl"}))
    with pytest.raises(SystemExit, match="evaluated differently"):
        ct.report(args)
