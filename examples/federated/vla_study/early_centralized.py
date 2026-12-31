#!/usr/bin/env python
"""The start of the centralized run again, with many checkpoints, for the delay test.

The centralized run saved its first checkpoint after 25,000 steps, when it already reached the object every
time. This repeats those steps and saves every 500, so that federated checkpoints can be compared with
centralized ones that reach equally often. Question and decision rule: plan/PROBLEM_STATEMENT.md.

  S=examples/federated/vla_study
  python $S/early_centralized.py train --like OLD_RUN/train
  python $S/early_centralized.py eval --out OUT/early --steps 2500 5000 7500 10000 15000 20000 25000

`train` stops by itself after the last step it needs. Do not shorten --steps instead: the trainer would
squeeze the learning-rate schedule into it, and it would be another run. Rerun the same command to continue
after an interruption. At its first checkpoint it compares its settings with those of the old run (--like)
and stops if any that matters differs. `eval` continues and takes --shard I/N, like delay_test.py.

Checkpoints are called E500, E1000, ... (step number).
"""

import argparse
import csv
import json
import os
import signal
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import delay_test as dt  # noqa: E402

LAST_STEP, SAVE_STEPS = 25_000, 500
# The settings of the run to repeat (grid.py). TAG gives it a folder of its own.
STUDY = {
    "ROUNDS": "200",
    "LOCAL_STEPS": "250",
    "NUM_CLIENTS": "5",
    "BATCH_SIZE": "64",
    "SAVE_EVERY": "20",
    "SEEDS": str(dt.SEED),
    "PARTITION_SEEDS": "1",
    "BENCHMARKS": dt.SUITE,
    "TASKS": "",
    "RUN_FEDERATED": "0",
    "RUN_CENTRALIZED": "1",
    "MIXED_PRECISION": "bf16",
    "DEVICE": "cuda",
    "TAG": "early",
}
# Settings that may differ from the old run: where it writes, how often it saves, how it loads and logs.
FREE = ("output_dir", "job_name", "resume", "checkpoint_path", "save_freq", "num_workers", "prefetch_factor")
FREE_GROUPS = ("trackio.", "job.")


def flat(config: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in config.items():
        if isinstance(value, dict) and value:
            out |= flat(value, f"{prefix}{key}.")
        else:
            out[prefix + key] = value
    return out


def differences(new: dict, old: dict) -> dict[str, tuple]:
    """Settings that matter and are not the same in two train_config.json: name -> (new, old)."""
    a, b = flat(new), flat(old)
    names = [k for k in sorted(a.keys() | b.keys()) if k not in FREE and not k.startswith(FREE_GROUPS)]
    return {
        k: (a.get(k, "missing"), b.get(k, "missing"))
        for k in names
        if a.get(k, "missing") != b.get(k, "missing")
    }


def saved_steps(train: Path) -> list[int]:
    """Steps whose checkpoint is complete: the trainer logs them after writing."""
    log = train / "checkpoints.csv"
    if not log.is_file():
        return []
    with log.open(newline="") as f:
        return [
            int(r["step"])
            for r in csv.DictReader(f)
            if (r.get("step") or "").isdigit() and r.get("checkpoint")
        ]


def config_of(train: Path, step: int) -> dict:
    path = train / "checkpoints" / f"{step:06d}" / "pretrained_model" / "train_config.json"
    return json.loads(path.read_text())


def watch(train: Path, old: dict, stop, finished: threading.Event, problems: list, every: float = 10) -> None:
    """Call stop() once the last checkpoint is there, or at the first one if the settings differ."""
    checked = False
    while not finished.wait(every):
        steps = saved_steps(train)
        if steps and not checked:
            checked = True
            if found := differences(config_of(train, max(steps)), old):
                problems.append(found)
                return stop()
            print("*** settings match those of the old run", flush=True)
        if steps and max(steps) >= LAST_STEP:
            return stop()


def train(args: argparse.Namespace) -> int:
    os.environ.update(STUDY)
    import grid
    import study

    s = grid.Settings.from_env()
    spec = grid.RunSpec(dt.SUITE, "centralized", None, dt.SEED, None)
    out = study.train_dir(spec.run_dir(s))
    print(f"train folder: {out}", flush=True)
    old = config_of(Path(args.like), LAST_STEP)
    if any(step >= LAST_STEP for step in saved_steps(out)):
        print("already done")
        return 0
    if args.dry_run:
        study.ensure_prepared(s, spec.bench)
        command = grid.centralized_command(
            spec, s, out, resume=False, overrides=[f"--save_freq={SAVE_STEPS}"]
        )
        print(" ".join(c if len(c) < 200 else c[:200] + "..." for c in command))
        return 0
    finished, problems = threading.Event(), []
    # study.py passes SIGTERM on to the trainer, which saves its state and exits.
    stop = lambda: os.kill(os.getpid(), signal.SIGTERM)  # noqa: E731
    watcher = threading.Thread(target=watch, args=(out, old, stop, finished, problems), daemon=True)
    watcher.start()
    code = study.train_run(spec, s, overrides=[f"--save_freq={SAVE_STEPS}"])
    finished.set()
    watcher.join()
    if problems:
        print("STOPPED: these settings differ from the old run (new, old):")
        for name, (new, was) in problems[0].items():
            print(f"  {name}: {str(new)[:200]} | {str(was)[:200]}")
        return 1
    if any(step >= LAST_STEP for step in saved_steps(out)):
        print(f"done: checkpoints every {SAVE_STEPS} steps up to {LAST_STEP} in {out / 'checkpoints'}")
        return 0
    return code or 1


def evaluate(args: argparse.Namespace) -> int:
    folder, out = Path(args.train).resolve(), Path(args.out).resolve()
    if wrong := [n for n in args.steps if n % SAVE_STEPS or not 0 < n <= LAST_STEP]:
        raise SystemExit(f"--steps: no such checkpoint: {wrong}")
    pieces = [
        (f"E{n}", folder / "checkpoints" / f"{n:06d}" / "pretrained_model", task)
        for n in args.steps
        for task in range(dt.N_TASKS)
    ]
    settings = {"cen": str(folder), "suite": dt.SUITE, "seed": dt.SEED, "n_episodes": args.n_episodes}
    settings |= {"device": args.device, "renderer": dt.machine()["renderer"]}
    dt.check_settings(out, settings)
    return dt.evaluate(pieces, out, args)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--like", required=True, help="train folder of the centralized run to repeat")
    p.add_argument("--dry-run", action="store_true", help="only print the training command")
    p = sub.add_parser("eval")
    p.add_argument("--train", required=True, help="the train folder that `train` prints")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, nargs="+", required=True)
    p.add_argument("--n-episodes", type=int, default=20, help="per task")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--device", default="cpu")
    p.add_argument("--videos", action="store_true")
    args = ap.parse_args()
    return {"train": train, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
