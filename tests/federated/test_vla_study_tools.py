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
"""The study tooling in examples/federated/vla_study: grid order, trainer commands, aggregation."""

import csv
import dataclasses
import json
import sys
from pathlib import Path

import pytest

STUDY_DIR = Path(__file__).resolve().parents[2] / "examples" / "federated" / "vla_study"
sys.path.insert(0, str(STUDY_DIR))

import collect_results  # noqa: E402
import grid  # noqa: E402
import part_swap  # noqa: E402
import repair  # noqa: E402


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for key in (
        "ROUNDS",
        "LOCAL_STEPS",
        "SEEDS",
        "PARTITION_SEEDS",
        "BENCHMARKS",
        "RUN_FEDERATED",
        "RUN_CENTRALIZED",
        "TASKS",
        "CLIENT_EVAL",
        "CLIENT_EVAL_EPISODES",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STUDY_ROOT", str(tmp_path / "study"))
    monkeypatch.setenv("BENCHMARKS", "libero_object metaworld_mt10")
    s = grid.Settings.from_env()
    for bench in s.benchmarks:
        path = grid.task_map_path(s, bench)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"episode_tasks": {"3": "a", "1": "b"}}))
    return s


def test_runs_finish_complete_comparisons_first(settings):
    labels = [r.label() for r in grid.runs_for(1, settings)]
    assert labels[:4] == [
        "lora/libero_object/fed-lora-taskdisjoint-s1000-p1",
        "lora/libero_object/cen-lora-s1000",
        "lora/metaworld_mt10/fed-lora-taskdisjoint-s1000-p1",
        "lora/metaworld_mt10/cen-lora-s1000",
    ]
    assert labels[4].endswith("s2000-p2") and len(labels) == 12
    phase2 = [r.run_id() for r in grid.runs_for(2, settings)]
    assert phase2[:2] == ["fed-lora-iid-s1000-p1", "fed-lora-sharedcore-s1000-p1"]
    assert not any(r.startswith("cen") for r in phase2), "phase 2 reuses the centralized runs"


def _settings_with_tasks(monkeypatch, tmp_path, tasks: str, benchmarks: str = "libero_object metaworld_mt10"):
    monkeypatch.setenv("STUDY_ROOT", str(tmp_path / "study"))
    monkeypatch.setenv("BENCHMARKS", benchmarks)
    monkeypatch.setenv("TASKS", tasks)
    for key in ("ROUNDS", "LOCAL_STEPS", "NUM_CLIENTS", "SEEDS", "PARTITION_SEEDS", "TAG"):
        monkeypatch.delenv(key, raising=False)
    return grid.Settings.from_env()


def test_default_study_names_are_unchanged(settings):
    spec = grid.RunSpec("libero_object", "federated", "taskdisjoint", 1000, 1)
    assert spec.study_id(settings) == "libobject_smolvla_lora_taskdisjoint_5c_r200_ls250_bs64_uni"
    assert grid.prep_dir(settings, "libero_object").name == "libero_object"
    assert grid.baseline_dir(settings, "libero_object").name == "libobject_smolvla"
    assert grid.task_fields(settings, "libero_object")["task_set"] == "all"


def test_tasks_make_their_own_study(monkeypatch, tmp_path):
    s = _settings_with_tasks(monkeypatch, tmp_path, "libero_object_7,libero_object_3")
    assert s.bench_tasks("libero_object") == ("libero_object_3", "libero_object_7")
    assert s.bench_tasks("metaworld_mt10") == grid.BENCHMARKS["metaworld_mt10"].task_keys
    assert grid.bench_spec(s, "libero_object").task_keys == ("libero_object_3", "libero_object_7")

    cen = grid.RunSpec("libero_object", "centralized", None, 1000, None)
    assert cen.study_id(s).startswith("libobject-t3+7_smolvla_lora_pooled_")
    assert grid.prep_dir(s, "libero_object").name == "libero_object-t3+7"
    assert grid.baseline_dir(s, "libero_object").name == "libobject-t3+7_smolvla"
    assert cen.to_json(s)["tasks"] == ["libero_object_3", "libero_object_7"]
    assert cen.to_json(s)["task_set"] == "t3+7"
    mt10 = grid.RunSpec("metaworld_mt10", "centralized", None, 1000, None)
    assert mt10.study_id(s).startswith("mt10_smolvla_lora_pooled_")

    # Two tasks, five clients: no task-disjoint or shared-core split; Phase 1 trains IID instead,
    # which is the same run as Phase 2's IID run.
    phase1 = [r for r in grid.runs_for(1, s) if r.bench == "libero_object" and r.arm == "federated"]
    phase2 = [r for r in grid.runs_for(2, s) if r.bench == "libero_object"]
    assert [r.partition for r in phase1] == ["iid"] * 3
    assert phase2 == phase1
    assert grid.partition_problem(s, "libero_object", "sharedcore")
    assert [
        r.partition for r in grid.runs_for(1, s) if r.bench == "metaworld_mt10" and r.arm == "federated"
    ] == ["taskdisjoint"] * 3


def test_task_subset_slugs(monkeypatch, tmp_path):
    s = _settings_with_tasks(monkeypatch, tmp_path, "push-v3 reach-v3", "metaworld_mt10")
    assert grid.task_slug(s, "metaworld_mt10") == "reach+push"
    six = " ".join(grid.BENCHMARKS["metaworld_mt10"].task_keys[:6])
    s = _settings_with_tasks(monkeypatch, tmp_path, six, "metaworld_mt10")
    assert grid.task_slug(s, "metaworld_mt10").startswith("6tasks-")
    assert grid.partition_problem(s, "metaworld_mt10", "sharedcore") is None
    every = " ".join(grid.BENCHMARKS["libero_object"].task_keys)
    s = _settings_with_tasks(monkeypatch, tmp_path, every, "libero_object")
    assert grid.task_slug(s, "libero_object") == "" and s.task_subset("libero_object") == ()


def test_tasks_must_belong_to_the_benchmarks(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="libero_spatial_3"):
        _settings_with_tasks(monkeypatch, tmp_path, "libero_spatial_3", "libero_object")
    with pytest.raises(ValueError, match="libero_object_10"):
        _settings_with_tasks(monkeypatch, tmp_path, "libero_object_10", "libero_object")


@pytest.mark.parametrize(
    ("fed", "cen", "arms"),
    [("1", "1", {"federated", "centralized"}), ("off", "on", {"centralized"}), ("true", "0", {"federated"})],
)
def test_arm_switches(monkeypatch, tmp_path, fed, cen, arms):
    monkeypatch.setenv("RUN_FEDERATED", fed)
    monkeypatch.setenv("RUN_CENTRALIZED", cen)
    s = _settings_with_tasks(monkeypatch, tmp_path, "", "libero_object")
    assert {r.arm for r in grid.runs_for(1, s)} == arms
    # The switches choose runs, they do not rename them.
    both = dataclasses.replace(s, run_federated=True, run_centralized=True)
    assert {r.run_dir(s) for r in grid.runs_for(1, s)} <= {r.run_dir(both) for r in grid.runs_for(1, both)}


@pytest.mark.parametrize(("fed", "cen", "match"), [("0", "0", "both off"), ("of", "1", "RUN_FEDERATED")])
def test_arm_switches_refuse_nothing_and_typos(monkeypatch, tmp_path, fed, cen, match):
    monkeypatch.setenv("RUN_FEDERATED", fed)
    monkeypatch.setenv("RUN_CENTRALIZED", cen)
    with pytest.raises(ValueError, match=match):
        _settings_with_tasks(monkeypatch, tmp_path, "", "libero_object")


def test_seeds_and_partition_seeds_must_pair(monkeypatch, tmp_path):
    monkeypatch.setenv("STUDY_ROOT", str(tmp_path))
    monkeypatch.setenv("SEEDS", "1000 2000")
    monkeypatch.setenv("PARTITION_SEEDS", "1")
    with pytest.raises(ValueError, match="pair"):
        grid.Settings.from_env()


def _flags(cmd):
    return dict(a.split("=", 1) for a in cmd if a.startswith("--"))


def test_federated_and_centralized_commands_match_the_plan(settings):
    fed = grid.RunSpec("metaworld_mt10", "federated", "sharedcore", 2000, 2)
    flags = _flags(grid.federated_command(fed, settings, Path("/out")))
    assert flags["--dataset.episodes"] == "[1,3]"
    assert flags["--partition.strategy"] == "shared_core" and flags["--partition.seed"] == "2"
    assert flags["--partition.num_shared_tasks"] == "5"
    assert flags["--fl.rounds"] == "200" and flags["--fl.local_steps"] == "250"
    assert flags["--fl.client_weighting"] == "uniform" and flags["--fl.auto_resume"] == "true"
    assert flags["--peft.r"] == "64" and flags["--peft.lora_alpha"] == "128"
    assert (
        flags["--policy.scheduler_warmup_steps"] == "6" and flags["--policy.scheduler_decay_steps"] == "200"
    )

    cen = grid.RunSpec("metaworld_mt10", "centralized", None, 2000, None)
    flags = _flags(grid.centralized_command(cen, settings, Path("/out"), resume=False))
    assert flags["--steps"] == "250000" and flags["--save_freq"] == "25000"
    assert flags["--policy.scheduler_warmup_steps"] == "7500"
    assert flags["--policy.scheduler_decay_steps"] == "250000"
    assert flags["--peft.r"] == "64" and flags["--checkpoint_on_signal"] == "true"
    resume = grid.centralized_command(cen, settings, Path("/out"), resume=True)
    assert _flags(resume)["--config_path"].endswith("checkpoints/last/pretrained_model/train_config.json")


def test_overrides_replace_flags_instead_of_repeating_them(settings):
    cmd = grid.baseline_command("libero_object", settings, Path("/b"), "cpu")
    assert sum(a.startswith("--fl.rounds=") for a in cmd) == 1 and "--fl.rounds=0" in cmd
    assert "--policy.device=cpu" in cmd and "--policy.device=cuda" not in cmd


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload))


def _result(rates: dict) -> dict:
    return {
        "tasks": {k: {"success_rate": v, "n_episodes": 10} for k, v in rates.items()},
        "protocol": {"n_episodes_per_task": 10, "seed": 1000, "batch_size": 1, "n_action_steps": 10},
    }


def test_aggregation_tolerates_missing_and_broken_runs(tmp_path):
    root = tmp_path
    fed = root / "studies" / "s1" / "fed-lora-taskdisjoint-s1000-p1"
    _write(fed / "run.json", {"bench": "libero_object", "policy": "smolvla", "mode": "lora", "arm": "federated",
                              "partition": "taskdisjoint", "seed": 1000, "partition_seed": 1, "rounds": 40,
                              "save_every": 20, "round_steps": 1})  # fmt: skip
    _write(
        fed / "train" / "manifest.json",
        {"tasks": {"t0": {"clients_holding": 1, "episode_share": {"0": 1.0, "1": 0.0}}}},
    )
    _write(fed / "eval" / "round_0020" / "result.json", _result({"t0": 40.0}))
    _write(fed / "train" / "client_losses.csv", "round,client_id,loss\n1,0,0.5\n1,1,0.7\n")
    _write(
        fed / "train" / "checkpoints.csv",
        "round,step_equivalent,lr,next_lr,checkpoint\n20,25000,1e-4,9e-5,000020\n",
    )
    cen = root / "studies" / "s2" / "cen-lora-s1000"
    _write(cen / "run.json", {"bench": "libero_object", "policy": "smolvla", "mode": "lora", "arm": "centralized",
                              "partition": None, "seed": 1000, "partition_seed": None, "rounds": 40,
                              "save_every": 20, "round_steps": 1250})  # fmt: skip
    _write(cen / "train" / "TRAINING_COMPLETE", "{}")
    _write(cen / "train" / "checkpoints.csv", "step,lr,checkpoint\n25000,1e-4,025000\n")
    one = root / "studies" / "s4" / "cen-lora-s1000"
    _write(one / "run.json", {"bench": "libero_object", "policy": "smolvla", "mode": "lora", "arm": "centralized",
                              "partition": None, "seed": 1000, "partition_seed": None, "rounds": 20,
                              "save_every": 20, "round_steps": 1250, "tasks": ["libero_object_3"],
                              "task_set": "t3"})  # fmt: skip
    _write(one / "train" / "TRAINING_COMPLETE", "{}")
    _write(one / "eval" / "round_0020" / "result.json", _result({"libero_object_3": 90.0}))
    _write(cen / "eval" / "round_0020" / "result.json", _result({"t0": 60.0}))
    _write(cen / "eval" / "round_0040" / "result.json", _result({"t0": 70.0}))
    broken = root / "studies" / "s3" / "fed-full-iid-s1000-p1"
    _write(broken / "run.json", "{not json")
    base = root / "baselines" / "libobject_smolvla"
    _write(base / "run.json", {"bench": "libero_object", "policy": "smolvla", "mode": "pretrained", "arm": "pretrained",
                               "partition": None, "seed": None, "partition_seed": None, "rounds": 0})  # fmt: skip
    _write(base / "eval" / "round_0000" / "result.json", _result({"t0": 5.0}))

    assert collect_results.collect(root) == 0
    rows = list(csv.DictReader((root / "results.csv").open()))
    assert [r["arm"] for r in rows] == [
        "federated",
        "centralized",
        "centralized",
        "centralized",
        "pretrained",
    ]
    assert [r["task_set"] for r in rows] == ["all", "all", "all", "t3", "all"]
    assert rows[0]["n_clients_holding"] == "1" and rows[0]["task_share_by_client"] == "1.000;0.000"
    assert rows[1]["partition_type"] == "pooled" and rows[2]["round"] == "40"
    assert list(rows[0]) == collect_results.RESULT_COLUMNS
    missing = (root / "missing.txt").read_text()
    assert "fed-lora-taskdisjoint" in missing and "missing [40]" in missing
    assert "unreadable" in missing and "cen-lora-s1000" not in missing
    losses = list(csv.DictReader((root / "client_losses.csv").open()))
    assert len(losses) == 2 and losses[0]["mode"] == "lora"
    lrs = list(csv.DictReader((root / "checkpoint_lrs.csv").open()))  # the arms' columns differ
    assert [(r["arm"], r["round"], r["step"]) for r in lrs] == [
        ("federated", "20", ""),
        ("centralized", "", "25000"),
    ]


def test_client_eval_saves_client_models_without_renaming_runs(settings):
    fed = grid.RunSpec("libero_object", "federated", "taskdisjoint", 1000, 1)
    on = dataclasses.replace(settings, save_client_models=True)
    assert "--fl.save_client_models=true" in grid.federated_command(fed, on, Path("/out"))
    assert not any("save_client_models" in a for a in grid.federated_command(fed, settings, Path("/out")))
    assert fed.run_dir(on) == fed.run_dir(settings)
    assert settings.client_eval_episodes == settings.eval_episodes


def test_client_results_compare_each_client_with_the_global_model(tmp_path):
    root = tmp_path
    run = root / "studies" / "s1" / "fed-lora-taskdisjoint-s1000-p1"
    _write(run / "run.json", {"bench": "libero_object", "policy": "smolvla", "mode": "lora", "arm": "federated",
                              "partition": "taskdisjoint", "seed": 1000, "partition_seed": 1, "rounds": 20,
                              "save_every": 20, "round_steps": 1})  # fmt: skip
    _write(run / "train" / "TRAINING_COMPLETE", "{}")
    _write(
        run / "train" / "manifest.json",
        {
            "tasks": {
                "a": {"clients_holding": 1, "episode_share": {"0": 1.0, "1": 0.0}},
                "b": {"clients_holding": 1, "episode_share": {"0": 0.0, "1": 1.0}},
            }
        },
    )
    _write(run / "eval" / "round_0020" / "result.json", _result({"a": 30.0, "b": 80.0}))
    _write(run / "eval_clients" / "round_0020" / "client_0" / "result.json", _result({"a": 90.0}))
    _write(
        run / "train" / "client_checkpoints" / "000020" / "client_0" / "pretrained_model" / "config.json",
        "{}",
    )
    _write(
        run / "train" / "client_checkpoints" / "000020" / "client_1" / "pretrained_model" / "config.json",
        "{}",
    )

    assert collect_results.collect(root) == 0
    rows = list(csv.DictReader((root / "client_results.csv").open()))
    assert len(rows) == 1 and list(rows[0]) == collect_results.CLIENT_COLUMNS
    row = rows[0]
    assert (row["client"], row["task"], row["client_task_share"]) == ("0", "a", "1.000")
    assert (row["client_success_rate"], row["global_success_rate"]) == ("90.00", "30.00")
    assert row["aggregation_change"] == "-60.00"
    assert "client models not evaluated yet: 000020/client_1" in (root / "missing.txt").read_text()


@pytest.mark.parametrize(
    ("value", "save", "evaluate"),
    [("0", False, False), ("save", True, False), ("1", True, True), ("on", True, True)],
)
def test_client_eval_can_save_without_evaluating(monkeypatch, tmp_path, value, save, evaluate):
    monkeypatch.setenv("CLIENT_EVAL", value)
    s = _settings_with_tasks(monkeypatch, tmp_path, "", "libero_object")
    assert (s.save_client_models, s.client_eval) == (save, evaluate)


def test_client_eval_refuses_unknown_values(monkeypatch, tmp_path):
    monkeypatch.setenv("CLIENT_EVAL", "saved")
    with pytest.raises(ValueError, match="save"):
        _settings_with_tasks(monkeypatch, tmp_path, "", "libero_object")


def _part_swap_weights(value):
    prefix = "base_model.model.model."
    vlm = f"{prefix}vlm_with_expert.vlm.model."
    return {
        f"{vlm}vision_model.encoder.layers.0.mlp.fc1.lora_A.weight": value,
        f"{vlm}vision_model.encoder.layers.0.mlp.fc1.lora_B.weight": value,
        f"{vlm}text_model.layers.0.mlp.up_proj.lora_A.weight": value,
        f"{prefix}vlm_with_expert.lm_expert.layers.0.mlp.up_proj.lora_B.weight": value,
        f"{prefix}state_proj.weight": value,
        f"{prefix}action_time_mlp_in.bias": value,
    }


def test_part_swap_takes_each_part_whole_from_its_source():
    mixed = part_swap.mix_weights("CFPC", {k: _part_swap_weights(k) for k in "CFP"})
    assert list(mixed.values()) == ["C", "C", "F", "P", "C", "C"]
    with pytest.raises(ValueError, match="no known part"):
        part_swap.part_of("base_model.model.model.something_new.weight")


def test_part_swap_model_sets():
    assert part_swap.model_set("knockout") == ["CCCC", "PCCC", "CPCC", "CCPC", "CCCP"]
    addback = part_swap.model_set("addback")
    assert addback[0] == "PPPP" and [m.index("C") for m in addback[1:]] == [0, 1, 2, 3]
    assert all(m.count("P") == 3 for m in addback[1:])
    grid = part_swap.model_set("grid")
    assert len(set(grid)) == 16 and grid[0] == "FFFF" and grid[-1] == "CCCC"
    with pytest.raises(SystemExit):
        part_swap.model_set("CCXC")


def test_part_swap_effects_separate_single_parts_from_pairs():
    # Success needs the expert from C; final distance only improves when V and L both come from C.
    rows = {
        m: {(0, s): {"success": m[2] == "C", "dist": -8.0 if m[:2] == "CC" else 0.0} for s in range(3)}
        for m in part_swap.mixes("F", "C")
    }
    success = part_swap.effects(rows, "F", "C", "success")
    assert success["E"] == (1.0, 0.0)
    assert all(v == (0.0, 0.0) for k, v in success.items() if k != "E")
    dist = part_swap.effects(rows, "F", "C", "dist")
    # Alone each changes nothing, together -8: the extra of doing both is -8.
    assert dist["VxL"][0] == -8.0 and dist["V"][0] == dist["L"][0] == -4.0
    assert dist["VxE"][0] == 0.0


def test_part_swap_skips_a_line_cut_short(tmp_path):
    path = tmp_path / "5.jsonl"
    path.write_text('{"state": 40, "success": true}\n{"state": 41, "succ')
    assert list(part_swap.read_episodes(path)) == [40]


def test_part_swap_refuses_to_mix_checkpoints(tmp_path):
    part_swap.check_protocol(tmp_path, {"checkpoint_C": "/a", "checkpoint_F": None, "seed": 1})
    part_swap.check_protocol(tmp_path, {"checkpoint_C": "/a", "checkpoint_F": "/f", "seed": 1})
    with pytest.raises(SystemExit, match="other settings"):
        part_swap.check_protocol(tmp_path, {"checkpoint_C": "/b", "checkpoint_F": None, "seed": 1})


class _Policy:
    """Named parameters like the LoRA policy's: frozen base weights and trainable parts."""

    def __init__(self):
        import torch

        self.params = {
            name: torch.nn.Parameter(torch.zeros(2), requires_grad="lora" in name or "default" in name)
            for name in (
                "vlm.model.vision_model.encoder.layers.0.mlp.fc1.base_layer.weight",
                "vlm.model.vision_model.encoder.layers.0.mlp.fc1.lora_A.default.weight",
                "vlm.model.text_model.layers.0.mlp.up_proj.lora_B.default.weight",
                "vlm_with_expert.lm_expert.layers.0.mlp.up_proj.lora_A.default.weight",
                "model.state_proj.original_module.weight",
                "model.state_proj.modules_to_save.default.weight",
            )
        }

    def named_parameters(self):
        return self.params.items()


def test_repair_trains_only_the_chosen_parts():
    policy = _Policy()
    counts = repair.freeze_other_parts(policy, repair.RUNS["expert_proj"])
    assert counts == {"vision": 0, "language": 0, "expert": 2, "proj": 2}
    trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
    assert len(trainable) == 2 and "lm_expert" in trainable[0] and "modules_to_save" in trainable[1]
    with pytest.raises(RuntimeError, match="nothing to train"):
        repair.freeze_other_parts(policy, ("vision",))  # already frozen


def test_repair_refuses_to_mix_settings(tmp_path):
    repair.fix_settings(tmp_path, {"start_md5": "a", "steps": 5000})
    repair.fix_settings(tmp_path, {"start_md5": "a", "steps": 5000})
    with pytest.raises(SystemExit, match="steps differ"):
        repair.fix_settings(tmp_path, {"start_md5": "a", "steps": 9000})


def test_repair_compares_the_same_episodes():
    a = {(3, s): {"success": True} for s in range(8)}
    b = {(3, s): {"success": s >= 6} for s in range(10)}  # two more episodes than `a`
    n, points, half, p = repair.paired(a, b)
    assert (n, points) == (8, 75.0)
    assert p == pytest.approx(2 / 2**6) and 0 < half < 75
    assert repair.paired(a, a)[1:] == (0.0, 0.0, 1.0)
