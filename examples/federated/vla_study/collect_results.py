#!/usr/bin/env python
"""Collect every evaluation of the federated VLA study into one CSV.

  python examples/federated/vla_study/collect_results.py [STUDY_ROOT]

Writes, under STUDY_ROOT (default outputs/vla_study):

  results.csv          one row per (run, evaluated round, task)
  client_results.csv   federated runs with CLIENT_EVAL=1: one row per (run, round, client, task the
                       client holds): the client's model just before aggregation against the global
                       model after it, same round, same task, same eval seed
  client_losses.csv    every federated run's per-client, per-round training loss
  checkpoint_lrs.csv   the learning rate at every checkpoint, both arms
  missing.txt          runs without results yet, failed runs, unreadable files

`task_set` is "all" for runs over the whole benchmark, else the slug of the TASKS subset the run
trained on (e.g. `t3` for libero_object_3): compare rows only within one task set.

Missing, running and failed runs are reported, never fatal. Centralized runs are the pooled
reference for every partition; they appear once per seed with partition_type "pooled". The
untrained models appear with arm "pretrained" at round 0.
"""

import csv
import json
import sys
from pathlib import Path

RESULT_COLUMNS = [
    "benchmark",
    "task_set",
    "policy",
    "mode",
    "partition_type",
    "seed",
    "partition_seed",
    "arm",
    "round",
    "task",
    "n_clients_holding",
    "task_share_by_client",
    "success_rate",
    "n_episodes",
    "run",
]


CLIENT_COLUMNS = [
    "benchmark",
    "task_set",
    "policy",
    "mode",
    "partition_type",
    "seed",
    "partition_seed",
    "round",
    "client",
    "task",
    "client_task_share",
    "client_success_rate",
    "client_n_episodes",
    "global_success_rate",
    "global_n_episodes",
    "aggregation_change",
    "run",
]


def _read_json(path: Path, problems: list[str]):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        problems.append(f"unreadable {path}: {err}")
        return None


def _task_columns(manifest: dict | None, task: str, arm: str) -> tuple[str, str]:
    """(clients holding the task, its episode share at each client in client-id order)."""
    if arm in ("centralized", "pretrained"):
        return ("1", "1.000") if arm == "centralized" else ("", "")
    if not manifest or task not in manifest.get("tasks", {}):
        return "", ""
    row = manifest["tasks"][task]
    shares = row["episode_share"]
    return str(row["clients_holding"]), ";".join(f"{shares[c]:.3f}" for c in sorted(shares, key=int))


def _run_rows(run_dir: Path, root: Path, problems: list[str], protocols: set) -> list[dict]:
    run = _read_json(run_dir / "run.json", problems)
    if run is None:
        return []
    arm = run.get("arm", "")
    manifest = None
    if arm == "federated":
        manifest_path = run_dir / "train" / "manifest.json"
        manifest = _read_json(manifest_path, problems) if manifest_path.exists() else None
    rows = []
    for result_path in (
        sorted((run_dir / "eval").glob("round_*/result.json")) if (run_dir / "eval").exists() else []
    ):
        result = _read_json(result_path, problems)
        if result is None:
            continue
        protocols.add(json.dumps(result.get("protocol", {}), sort_keys=True))
        rnd = int(result_path.parent.name.removeprefix("round_"))
        for task, metrics in sorted(result["tasks"].items()):
            holding, shares = _task_columns(manifest, task, arm)
            rows.append(
                {
                    "benchmark": run.get("bench", ""),
                    "task_set": run.get("task_set", "all"),
                    "policy": run.get("policy", ""),
                    "mode": run.get("mode", ""),
                    "partition_type": "pooled" if arm == "centralized" else (run.get("partition") or ""),
                    "seed": run.get("seed") if run.get("seed") is not None else "",
                    "partition_seed": run.get("partition_seed")
                    if run.get("partition_seed") is not None
                    else "",
                    "arm": arm,
                    "round": rnd,
                    "task": task,
                    "n_clients_holding": holding,
                    "task_share_by_client": shares,
                    "success_rate": f"{metrics['success_rate']:.2f}",
                    "n_episodes": metrics["n_episodes"],
                    "run": str(run_dir.relative_to(root)),
                }
            )
    rounds = run.get("rounds", 0)
    expected = (
        {0}
        if arm == "pretrained"
        else set(range(run.get("save_every", 20), rounds + 1, run.get("save_every", 20)))
    )
    have = (
        {int(p.parent.name.removeprefix("round_")) for p in (run_dir / "eval").glob("round_*/result.json")}
        if (run_dir / "eval").exists()
        else set()
    )
    status = (
        "FAILED"
        if (run_dir / "FAILED").exists()
        else "complete"
        if (run_dir / "train" / "TRAINING_COMPLETE").exists()
        else "training"
    )
    if expected - have or (status != "complete" and arm != "pretrained"):
        problems.append(
            f"{run_dir.relative_to(root)}: {status}; evaluated rounds {sorted(have)}; missing {sorted(expected - have)}"
        )
    return rows


def _client_rows(run_dir: Path, root: Path, problems: list[str]) -> list[dict]:
    """Pre-aggregation client models against the global model of the same round.

    `aggregation_change` = global - client success rate (percentage points): negative where
    averaging lost what the client had learned on its own task.
    """
    client_eval = run_dir / "eval_clients"
    saved = run_dir / "train" / "client_checkpoints"
    if not client_eval.is_dir() and not saved.is_dir():
        return []
    run = _read_json(run_dir / "run.json", problems)
    if run is None:
        return []
    manifest_path = run_dir / "train" / "manifest.json"
    manifest = _read_json(manifest_path, problems) if manifest_path.exists() else None
    rows = []
    for result_path in sorted(client_eval.glob("round_*/client_*/result.json")):
        result = _read_json(result_path, problems)
        if result is None:
            continue
        rnd = int(result_path.parent.parent.name.removeprefix("round_"))
        cid = result_path.parent.name.removeprefix("client_")
        global_path = run_dir / "eval" / f"round_{rnd:04d}" / "result.json"
        global_result = _read_json(global_path, problems) if global_path.exists() else None
        global_tasks = (global_result or {}).get("tasks", {})
        for task, metrics in sorted(result["tasks"].items()):
            share = ""
            if manifest and task in manifest.get("tasks", {}):
                share = f"{manifest['tasks'][task]['episode_share'].get(cid, 0.0):.3f}"
            after = global_tasks.get(task)
            rows.append(
                {
                    "benchmark": run.get("bench", ""),
                    "task_set": run.get("task_set", "all"),
                    "policy": run.get("policy", ""),
                    "mode": run.get("mode", ""),
                    "partition_type": run.get("partition") or "",
                    "seed": run.get("seed", ""),
                    "partition_seed": run.get("partition_seed", ""),
                    "round": rnd,
                    "client": cid,
                    "task": task,
                    "client_task_share": share,
                    "client_success_rate": f"{metrics['success_rate']:.2f}",
                    "client_n_episodes": metrics["n_episodes"],
                    "global_success_rate": f"{after['success_rate']:.2f}" if after else "",
                    "global_n_episodes": after["n_episodes"] if after else "",
                    "aggregation_change": f"{after['success_rate'] - metrics['success_rate']:.2f}"
                    if after
                    else "",
                    "run": str(run_dir.relative_to(root)),
                }
            )
    pending = [
        f"{ckpt.name}/{client.name}"
        for ckpt in (sorted(p for p in saved.iterdir() if p.name.isdigit()) if saved.is_dir() else [])
        for client in sorted(ckpt.glob("client_*"))
        if (client / "pretrained_model").is_dir()
        and not (client_eval / f"round_{int(ckpt.name):04d}" / client.name / "result.json").exists()
    ]
    if pending:
        problems.append(
            f"{run_dir.relative_to(root)}: client models not evaluated yet: {', '.join(pending[:10])}"
            + (f" (+{len(pending) - 10} more)" if len(pending) > 10 else "")
        )
    return rows


def _read_csv(src: Path, extra: dict) -> list[dict]:
    with src.open() as f:
        return [{**extra, **row} for row in csv.DictReader(f)]


def _write_csv(rows: list[dict], out: Path) -> None:
    """Rows whose columns differ (federated checkpoints.csv counts rounds, centralized steps):
    the header is every column seen, in order of appearance, and a row leaves the others empty."""
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def collect(root: Path) -> int:
    root = Path(root)
    problems: list[str] = []
    protocols: set = set()
    run_dirs = sorted(p.parent for p in (root / "studies").glob("*/*/run.json")) + sorted(
        p.parent for p in (root / "baselines").glob("*/run.json")
    )
    rows, client_rows = [], []
    for run_dir in run_dirs:
        try:
            rows += _run_rows(run_dir, root, problems, protocols)
            client_rows += _client_rows(run_dir, root, problems)
        except Exception as err:  # noqa: BLE001 - one broken run must not hide the others
            problems.append(f"{run_dir}: {type(err).__name__}: {err}")
    if len(protocols) > 1:
        problems.append(f"WARNING: evaluations used different protocols: {sorted(protocols)}")

    tmp = root / "results.csv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root / "results.csv")
    if client_rows:
        tmp = root / "client_results.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CLIENT_COLUMNS)
            writer.writeheader()
            writer.writerows(client_rows)
        tmp.replace(root / "client_results.csv")

    losses: list[dict] = []
    lrs: list[dict] = []
    for run_dir in run_dirs:
        run_path = run_dir / "run.json"
        try:
            run = json.loads(run_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue  # already reported above
        identity = {
            k: run.get(k, "")
            for k in ("bench", "policy", "mode", "arm", "partition", "seed", "partition_seed")
        }
        identity["task_set"] = run.get("task_set", "all")
        identity["run"] = str(run_dir.relative_to(root))
        try:
            if (run_dir / "train" / "client_losses.csv").exists():
                losses += _read_csv(run_dir / "train" / "client_losses.csv", identity)
            if (run_dir / "train" / "checkpoints.csv").exists():
                lrs += _read_csv(run_dir / "train" / "checkpoints.csv", identity)
        except (OSError, csv.Error) as err:
            problems.append(f"{run_dir}: could not read its CSV logs: {err}")
    _write_csv(losses, root / "client_losses.csv")
    _write_csv(lrs, root / "checkpoint_lrs.csv")

    (root / "missing.txt").write_text("\n".join(problems) + ("\n" if problems else ""))
    print(f"{len(rows)} result rows from {len(run_dirs)} runs -> {root / 'results.csv'}")
    if client_rows:
        print(f"{len(client_rows)} client-vs-global rows -> {root / 'client_results.csv'}")
    print(f"{len(problems)} runs incomplete or with problems -> {root / 'missing.txt'}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import grid

    default = grid.Settings.from_env().study_root
    sys.exit(collect(Path(sys.argv[1]) if len(sys.argv) > 1 else default))
