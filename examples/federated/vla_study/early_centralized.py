#!/usr/bin/env python
"""The start of the centralized run again, with many checkpoints, for the delay test.

The centralized run saved its first checkpoint after 25,000 steps, when it already reached the object every
time. This repeats those steps and saves every 500, so that federated checkpoints can be compared with
centralized ones that reach equally often. Question and decision rule: plan/PROBLEM_STATEMENT.md.

  S=examples/federated/vla_study
  python $S/early_centralized.py train --like OLD_RUN/train
  python $S/early_centralized.py eval --train NEW_RUN/train --out OUT/early --steps 2500 5000 7500 10000 15000 20000 25000
  python $S/early_centralized.py report --early OUT/early --pass1 OUT/pass1 --md plan/results/early_centralized.md

`train` stops by itself after the last step it needs. Do not shorten --steps instead: the trainer would
squeeze the learning-rate schedule into it, and it would be another run. Rerun the same command to continue
after an interruption. At its first checkpoint it compares its settings with those of the old run (--like)
and stops if any that matters differs. `eval` continues and takes --shard I/N, like delay_test.py.

Checkpoints are called E500, E1000, ... (step number).
"""

import argparse
import csv
import json
import math
import os
import signal
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import delay_test as dt  # noqa: E402
import episode_report as er  # noqa: E402

LAST_STEP, SAVE_STEPS = 25_000, 500
# The federated rounds to compare, chosen before the run: their reach in pass 1 is 89%, 94% and 96%.
MATCHED_ROUNDS = (60, 80, 100)
# Neighbours further apart than this can differ a lot in reach: their reading is only provisional.
CLOSE_STEPS = 1_000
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


# --------------------------------------------------------------------------------------------
# Comparing with the federated run
# --------------------------------------------------------------------------------------------
def neighbours(level: float, reach: dict[int, float]) -> tuple[int, int] | None:
    """The two evaluated steps between which reach first gets to `level`, or None if it does not in between."""
    steps = sorted(reach)
    for before, after in zip(steps, steps[1:], strict=False):
        if reach[steps[0]] < level <= reach[after]:
            return before, after
    return None


def verdict(readings: list[str]) -> str:
    """damage or delay if every reading says so, else inconclusive."""
    kinds = {r.split(":")[0] for r in readings}
    return kinds.pop() if len(kinds) == 1 else "inconclusive"


def more_steps(before: int, after: int) -> str:
    """Up to four saved steps between two evaluated ones, to narrow the match."""
    between = list(range(before + SAVE_STEPS, after, SAVE_STEPS))
    return " ".join(map(str, between[:: max(1, math.ceil(len(between) / 4))]))


def report(args: argparse.Namespace) -> int:
    early, pass1, md = Path(args.early), Path(args.pass1), Path(args.md)
    warnings = dt.comparable(early, pass1, ("suite", "seed", "device", "renderer"))
    steps = sorted(int(d.name[1:]) for d in early.glob("E*") if d.name[1:].isdigit())
    cen = {n: e for n in steps if (e := dt.judged(early / f"E{n}"))}
    fed = {f"F{r}": dt.judged(pass1 / f"F{r}") for r in dt.ROUNDS}
    old = dt.judged(pass1 / f"C{LAST_STEP}")
    fed = {p: e for p, e in fed.items() if e}
    if missing := [f"F{r}" for r in MATCHED_ROUNDS if f"F{r}" not in fed]:
        raise SystemExit(f"{pass1} has no finished {', '.join(missing)}")
    if not cen:
        raise SystemExit(f"no finished checkpoints in {early}")
    reach = {n: dt.value(list(e.values()), "reach") for n, e in cen.items()}
    text = [
        "# Early centralized checkpoints against the federated run\n",
        "E is the repeated start of the centralized run (number: step), F the federated run (number: round), C the "
        "old centralized run. Rates are counts, percentages and 95% Wilson intervals. Differences are F minus E on "
        "shared starting states, with 95% bootstrap intervals over the episodes only: one training seed per run.\n",
        *warnings,
    ]
    full = max(len(e) for e in fed.values())
    if short := {f"E{n}": len(e) for n, e in cen.items() if len(e) < full}:
        text.append(f"**Not complete.** Episodes so far, of {full}: {short}\n")

    text.append(f"## Is it the same run?\n\nStep {LAST_STEP:,} of the new run against the old one.\n")
    same = None
    if LAST_STEP in cen and old:
        rows = []
        for metric in ("reach", "grasp given reach", "success"):
            d, low, high = dt.difference(cen[LAST_STEP], old, metric)
            cells = [er.rate(*dt.counts(list(x.values()), metric)) for x in (cen[LAST_STEP], old)]
            rows.append([metric, *cells, f"{d:+.0f} [{low:+.0f}, {high:+.0f}]"])
            if metric == "success":
                same = bool(low <= 0 <= high)
        text.append(
            er.table(["measure", f"E{LAST_STEP}, new", f"C{LAST_STEP}, old", "new minus old"], rows) + "\n"
        )
        text.append(
            "No clear difference in success.\n"
            if same
            else "**Success clearly differs, so the runs are not the same. Do not trust the comparison below.**\n"
        )
    else:
        text.append("**Not checked yet:** one of the two is not evaluated.\n")

    text.append("## At matched reach\n")
    rows, results, todo, wide = [], {}, [], False
    for r in MATCHED_ROUNDS:
        mine = fed[f"F{r}"]
        level = dt.value(list(mine.values()), "reach")
        pair = neighbours(level, reach)
        if pair is None:
            side = "earlier" if reach[min(reach)] >= level else "later"
            results[r] = f"no match ({side} checkpoints needed)"
            if side == "earlier":
                todo.append(more_steps(0, min(reach)))
            continue
        todo.append(more_steps(*pair))
        wide |= pair[1] - pair[0] > CLOSE_STEPS
        readings = []
        for n in pair:
            d, low, high = dt.difference(mine, cen[n], "success given reach")
            g, g_low, g_high = dt.difference(mine, cen[n], "grasp given reach")
            readings.append(dt.reading(low, high))
            rows.append(
                [f"F{r} ({level:.1f}%)", f"E{n} ({reach[n]:.1f}%)", len(mine.keys() & cen[n].keys())]
                + [
                    f"{d:+.0f} [{low:+.0f}, {high:+.0f}]",
                    f"{g:+.0f} [{g_low:+.0f}, {g_high:+.0f}]",
                    readings[-1],
                ]
            )
        results[r] = verdict(readings)
    head = [
        "federated (reach)",
        "centralized (reach)",
        "shared states",
        "success given reach",
        "grasp given reach",
    ]
    text.append(er.table([*head, "reading"], rows) + "\n")
    text.append("\n".join(f"- F{r}: **{result}**" for r, result in results.items()) + "\n")
    kinds = set(results.values())
    overall = kinds.pop() if len(kinds) == 1 and kinds <= {"damage", "delay"} else "mixed or inconclusive"
    if wide:
        overall += f" (provisional: some neighbours are more than {CLOSE_STEPS:,} steps apart)"
    if same is not True:
        overall += " (not valid until the check above passes)"
    text.append(f"By the rule fixed in advance, all three rounds together: **{overall}**.\n")
    if finer := " ".join(sorted({s for t in todo for s in t.split()}, key=int)):
        text.append(
            "The matches can be narrowed with checkpoints that are saved but not evaluated:\n\n"
            f'```bash\nPASS=early STEPS="{finer}" sbatch plan/slurm/delay_test.sbatch\n```\n'
        )

    data = {**fed, **{f"E{n}": e for n, e in cen.items()}, **({f"C{LAST_STEP}": old} if old else {})}
    text += [t + "\n" for t in dt._tables(data)]
    plot = md.with_name(f"{md.stem}_curves.png")
    dt._plot({**fed, **{f"C{n}": e for n, e in cen.items()}}, plot)
    text.append(
        f"### Precision against reach\n\nCentralized points are the new run's only.\n\n![curves]({plot.name})\n"
    )
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(text))
    print(f"wrote {md}")
    return 0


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
    p = sub.add_parser("report")
    p.add_argument("--early", required=True, help="the folder `eval` wrote")
    p.add_argument("--pass1", required=True, help="pass 1 of the delay test")
    p.add_argument("--md", required=True)
    args = ap.parse_args()
    return {"train": train, "eval": evaluate, "report": report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
