#!/usr/bin/env python
"""The delay test: is a federated model only behind a centralized one, or worse at the same stage?

Evaluates checkpoints of both runs from the same starting states with the same sampling noise, then
compares precision at matched reach.

  S=examples/federated/vla_study
  python $S/delay_test.py run --fed TRAIN_DIR --cen TRAIN_DIR --out OUT/pass1 --n-episodes 20
  python $S/delay_test.py status --out OUT/pass1
  python $S/delay_test.py report --pass1 OUT/pass1 --md plan/results/delay_test.md
  python $S/delay_test.py run ... --out OUT/pass2 --n-episodes 50 --videos --only F200 C75000 C100000
  python $S/delay_test.py report --pass1 OUT/pass1 --pass2 OUT/pass2 --md plan/results/delay_test.md

`run` works through one task of one checkpoint at a time. Run the same command again to continue: it
skips what is finished and picks up checkpoints that did not exist before. --shard 2/8 does every eighth
piece, starting with the third, so that eight processes share the work. A piece is written to a folder of
its own and renamed when complete, so nothing finished is ever overwritten.

F200 is the federated model after round 200, C250000 the centralized one after step 250,000.
"""

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import episode_report as er  # noqa: E402
from part_swap import paired  # noqa: E402

SUITE, N_TASKS, SEED = "libero_spatial", 10, 1000
ROUNDS = range(20, 201, 20)
STEPS_PER_ROUND = 1250  # 250 local steps x 5 clients
WEIGHTS = ("adapter_model.safetensors", "model.safetensors")
# A checkpoint whose files changed this recently may still be being written.
SETTLED_S = 600

# The reading of the result, fixed before any data: the paired difference in success given reach.
DELAY_MARGIN_POINTS = 10.0
BOOTSTRAP_SAMPLES = 2000


# --------------------------------------------------------------------------------------------
# Evaluating
# --------------------------------------------------------------------------------------------
def points() -> list[tuple[str, int]]:
    """(arm, round or step) of every checkpoint, both runs side by side."""
    return [p for r in ROUNDS for p in (("F", r), ("C", r * STEPS_PER_ROUND))]


def ready(checkpoint: Path) -> bool:
    """Whether a checkpoint's weights are there and no longer being written."""
    files = [checkpoint / n for n in WEIGHTS if (checkpoint / n).is_file()]
    return bool(files) and time.time() - max(f.stat().st_mtime for f in checkpoint.iterdir()) > SETTLED_S


def machine() -> dict:
    """What can change outcomes between machines: the renderer and the processor."""
    cpu = "unknown"
    info = Path("/proc/cpuinfo")
    if info.exists() and (m := re.search(r"model name\s*:\s*(.+)", info.read_text())):
        cpu = m.group(1)
    return {"host": platform.node(), "cpu": cpu, "renderer": os.environ.get("MUJOCO_GL", "default")}


def check_settings(out: Path, settings: dict) -> None:
    """Refuse to mix episodes of other runs or settings in one folder."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "settings.json"
    try:
        with path.open("x") as f:  # only the first process creates it
            json.dump(settings, f, indent=1)
        return
    except FileExistsError:
        pass
    for _ in range(20):  # another process may be writing it right now
        try:
            old = json.loads(path.read_text())
            break
        except json.JSONDecodeError:
            time.sleep(0.5)
    else:
        raise SystemExit(f"{path} is not readable")
    if clash := {k: (old.get(k), v) for k, v in settings.items() if old.get(k) != v}:
        raise SystemExit(f"{out} holds episodes with other settings (old, new): {clash}")


def run(args: argparse.Namespace) -> int:
    """Evaluate this shard's pieces that are not finished yet."""
    trains = {"F": Path(args.fed).resolve(), "C": Path(args.cen).resolve()}
    wanted = [(a, n) for a, n in points() if not args.only or f"{a}{n}" in args.only]
    if unknown := set(args.only or []) - {f"{a}{n}" for a, n in points()}:
        raise SystemExit(f"--only: no such checkpoint: {', '.join(sorted(unknown))}")
    for arm, train in trains.items():
        if not (train / "checkpoints").is_dir():
            raise SystemExit(f"{arm}: no checkpoints folder in {train}")
    out = Path(args.out).resolve()
    settings = {"fed": str(trains["F"]), "cen": str(trains["C"]), "suite": SUITE, "seed": SEED}
    settings |= {"n_episodes": args.n_episodes, "device": args.device}
    check_settings(out, {**settings, "renderer": machine()["renderer"]})

    pieces = [
        (f"{arm}{n}", trains[arm] / "checkpoints" / f"{n:06d}" / "pretrained_model", task)
        for arm, n in wanted
        for task in range(N_TASKS)
    ]
    return evaluate(pieces, out, args)


def evaluate(pieces: list[tuple[str, Path, int]], out: Path, args: argparse.Namespace) -> int:
    """Evaluate this shard's (name, checkpoint, task) pieces that have no finished folder yet."""
    index, count = map(int, args.shard.split("/"))
    if not 0 <= index < count:
        raise SystemExit("--shard I/N needs 0 <= I < N")
    done = failed = waiting = 0
    for name, checkpoint, task in pieces[index::count]:
        final = out / name / f"task_{task}"
        if final.exists():
            done += 1
            continue
        if not ready(checkpoint):
            waiting += 1
            continue
        final.parent.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        part = Path(tempfile.mkdtemp(prefix=f"{final.name}.part-{stamp}-", dir=final.parent))
        (part / "machine.json").write_text(json.dumps(machine()))
        command = [sys.executable, str(HERE / "eval_run.py"), "--checkpoint", str(checkpoint)]
        command += ["--benchmark", SUITE, "--tasks", f"{SUITE}_{task}", "--n-episodes", str(args.n_episodes)]
        command += ["--seed", str(SEED), "--batch-size", "1", "--device", args.device, "--out", str(part)]
        command += ["--episode-log", "--seed-per-episode", *(["--episode-videos"] if args.videos else [])]
        start = time.time()
        with (part / "eval.log").open("w") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        if code == 0 and not final.exists():
            part.rename(final)
            done += 1
        elif code:
            failed += 1
        result = "ok" if code == 0 else f"FAILED (exit {code}), see {part / 'eval.log'}"
        print(f"{name} task {task}: {result}, {(time.time() - start) / 60:.1f} min", flush=True)
        if failed >= 3 and not done:
            raise SystemExit("The first 3 pieces all failed, stopping.")
    print(f"shard {args.shard}: {done} finished, {failed} failed, {waiting} without a checkpoint yet")
    return int(failed > 0)


def status(args: argparse.Namespace) -> int:
    """Finished tasks per checkpoint."""
    out = Path(args.out)
    for arm, n in points():
        finished = len([d for d in (out / f"{arm}{n}").glob("task_*") if d.name[5:].isdigit()])
        if finished or not args.started:
            print(f"{arm}{n:<8} {finished}/{N_TASKS} tasks")
    return 0


# --------------------------------------------------------------------------------------------
# Comparing
# --------------------------------------------------------------------------------------------
METRICS = {
    "reach": ("reach", None),
    "grasp given reach": ("grasp", "reach"),
    "place given carry": ("place", "carry"),
    "success given place": ("success", "place"),
    # LIBERO's own success, also when an episode missed a stage by these thresholds.
    "success given reach": ("any_success", "reach"),
    "success": ("any_success", None),
}


def judged(folder: Path) -> dict[tuple, dict]:
    """(task, state) -> the stages, final distance and raw row of each finished episode of a checkpoint."""
    tasks = sorted(d for d in folder.glob("task_*") if d.name[5:].isdigit())
    if not tasks:
        return {}
    rows = er.load([f"x={d}" for d in tasks])["x"]
    out = {}
    for r in rows:
        s = er.stages(r, r["t"], er.Thresholds())
        # Like the episode report: a stage counts as passed only after the stages before it.
        through, ok = {}, True
        for stage in er.STAGES:
            ok = ok and s[stage]
            through[stage] = ok
        out[r["task_id"], r["init_state"]] = {
            **through,
            "final": r["final"]["horizontal_distance"],
            "any_success": r["success"],
            "row": {k: v for k, v in r.items() if k != "t"},
        }
    return out


def comparable(a: Path, b: Path, keys: tuple[str, ...]) -> list[str]:
    """Refuse to compare folders evaluated with other settings; return warnings about different machines."""
    old, new = (json.loads((f / "settings.json").read_text()) for f in (a, b))
    if clash := {k: (old.get(k), new.get(k)) for k in keys if old.get(k) != new.get(k)}:
        raise SystemExit(f"{a} and {b} were evaluated differently: {clash}")
    cpus = {
        json.loads(f.read_text())["cpu"]
        for folder in (a, b)
        for f in folder.glob("*/task_*/machine.json")
        if f.parent.name[5:].isdigit()
    }
    if len(cpus) < 2:
        return []
    return [f"**Warning:** different processors were used, which can change outcomes: {sorted(cpus)}\n"]


def counts(episodes: list[dict], metric: str) -> tuple[int, int]:
    """Numerator and denominator of one of METRICS."""
    top, given = METRICS[metric]
    among = [e for e in episodes if given is None or e[given]]
    return sum(e[top] for e in among), len(among)


def value(episodes: list[dict], metric: str) -> float:
    """A metric in percent, or the median final distance of carried objects in cm."""
    if metric == "distance":
        d = [e["final"] for e in episodes if e["carry"]]
        return float(np.median(d)) if d else math.nan
    k, n = counts(episodes, metric)
    return 100 * k / n if n else math.nan


def difference(a: dict, b: dict, metric: str) -> tuple[float, float, float]:
    """a minus b on the starting states both have, with a 95% bootstrap interval over those states."""
    keys = sorted(a.keys() & b.keys())
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(BOOTSTRAP_SAMPLES):
        chosen = [keys[i] for i in rng.integers(len(keys), size=len(keys))]
        draws.append(value([a[k] for k in chosen], metric) - value([b[k] for k in chosen], metric))
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return value([a[k] for k in keys], metric) - value([b[k] for k in keys], metric), low, high


def bracket(fed: float, cen: dict[str, float]) -> tuple[str, str]:
    """The centralized checkpoints with the nearest reach at or below, and at or above, the federated one.

    Ties go to the earlier checkpoint. When every checkpoint is on one side, that side's two nearest.
    """
    order = sorted(cen, key=lambda p: (abs(cen[p] - fed), int(p[1:])))
    below = [p for p in order if cen[p] <= fed]
    above = [p for p in order if cen[p] >= fed and p not in below[:1]]
    if below and above:
        return below[0], above[0]
    return order[0], order[1]


def reading(low: float, high: float) -> str:
    """What an interval of federated minus centralized success given reach says."""
    if high < 0:
        return "damage: worse at matched reach"
    if low > -DELAY_MARGIN_POINTS:
        return f"delay: not more than {DELAY_MARGIN_POINTS:g} points worse at matched reach"
    return "inconclusive"


def _plot(data: dict[str, dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = {
        "grasp given reach": "%",
        "place given carry": "%",
        "success given reach": "%",
        "distance": "cm",
    }
    titles = {"distance": "median final distance, carried (lower is better)"}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), constrained_layout=True)
    for ax, (metric, unit) in zip(axes, panels.items(), strict=True):
        for arm, color, name in (("C", "#2a6fbb", "centralized"), ("F", "#d1495b", "federated")):
            mine = [p for p in data if p[0] == arm]
            x = [value(list(data[p].values()), "reach") for p in mine]
            y = [value(list(data[p].values()), metric) for p in mine]
            ax.plot(x, y, "-o", color=color, label=name, alpha=0.85, markersize=5)
            for p, a, b in zip(mine, x, y, strict=True):
                r = int(p[1:]) / (STEPS_PER_ROUND if arm == "C" else 1)
                ax.annotate(
                    f"{r:g}", (a, b), textcoords="offset points", xytext=(4, 4), fontsize=7, color=color
                )
        ax.set(xlabel="reach success, %", ylabel=unit, title=titles.get(metric, metric))
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle(
        "One point per checkpoint, labelled with its round (centralized: the round with as many steps)"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def _tables(data: dict[str, dict]) -> list[str]:
    lists = {p: list(d.values()) for p, d in data.items()}
    names = list(METRICS)
    stages = [[p, *(er.rate(*counts(e, m)) for m in names)] for p, e in lists.items()]
    distance, tolerance = [], []
    for p, e in lists.items():
        cells = []
        for chosen in (e, [x for x in e if x["carry"]]):
            d = [x["final"] for x in chosen]
            cells += [len(d), *(f"{np.percentile(d, q):.2f}" if d else "-" for q in (50, 90))]
        distance.append([p, *cells])
        near = [
            er.rate(sum(er.placed(x["row"]) and x["final"] < limit for x in e), len(e))
            for limit in er.TOLERANCES_CM
        ]
        tolerance.append([p, *near])
    head = ["checkpoint", "n, all", "median cm", "90th pct", "n, carried", "median cm", "90th pct"]
    return [
        "### Stages\n\n" + er.table(["checkpoint", *names], stages),
        "### Final horizontal distance\n\n" + er.table(head, distance),
        "### Success if LIBERO's 3 cm limit were different\n\n"
        + er.table(["checkpoint", *(f"{t:g} cm" for t in er.TOLERANCES_CM)], tolerance),
    ]


def _against(data: dict[str, dict], fed: str, others: list[str]) -> str:
    rows = []
    for p in others:
        cells = []
        for m in (
            "reach",
            "grasp given reach",
            "place given carry",
            "success given reach",
            "success",
            "distance",
        ):
            d, low, high = difference(data[fed], data[p], m)
            digits = 2 if m == "distance" else 0
            cells.append(f"{d:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
        rows.append([p, len(data[fed].keys() & data[p].keys()), *cells])
    head = ["against", "shared states", "reach", "grasp given reach", "place given carry"]
    return er.table([*head, "success given reach", "success", "median distance cm"], rows)


def report(args: argparse.Namespace) -> int:
    """Write the tables, the curves and the matched comparison of both passes."""
    md, text = Path(args.md), ["# Delay test\n"]
    text.append(
        "F is federated (number: round), C centralized (number: step; 1,250 steps = 1 round). Rates are counts, "
        "percentages and 95% Wilson intervals. Differences are F minus C on shared starting states, with 95% "
        "bootstrap intervals.\n"
    )
    for title, folder in (("Pass 1", args.pass1), ("Pass 2", args.pass2)):
        if not folder:
            continue
        root = Path(folder)
        data = {f"{a}{n}": judged(root / f"{a}{n}") for a, n in points()}
        data = {p: d for p, d in data.items() if d}
        fed, cen = [p for p in data if p[0] == "F"], [p for p in data if p[0] == "C"]
        if not fed or not cen:
            raise SystemExit(f"{folder}: needs finished episodes of both runs")
        text.append(f"## {title}\n\n`{folder}`\n")
        sizes = {p: len(d) for p, d in data.items()}
        if len(set(sizes.values())) > 1 or (title == "Pass 1" and len(data) < len(points())):
            text.append(f"**Not complete.** Episodes per checkpoint so far: {sizes}\n")
        machines = {
            (m["cpu"], m["renderer"])
            for p in data
            for f in (root / p).glob("task_*/machine.json")
            if f.parent.name[5:].isdigit()
            for m in [json.loads(f.read_text())]
        }
        if len(machines) > 1:
            text.append(
                f"**Warning:** different machines were used, which can change outcomes: {sorted(machines)}\n"
            )
        text += [t + "\n" for t in _tables(data)]
        last = fed[-1]
        reach = {p: value(list(data[p].values()), "reach") for p in (last, *cen)}
        if title == "Pass 1":
            plot = md.with_name(f"{md.stem}_curves.png")
            _plot(data, plot)
            text.append(f"### Precision against reach\n\n![curves]({plot.name})\n")
        text.append(f"### {last} against every centralized checkpoint\n\n{_against(data, last, cen)}\n")
        if len(cen) < 2:
            continue
        pair = bracket(reach[last], {p: reach[p] for p in cen})
        text.append(
            f"### At matched reach\n\n{last} reached in {reach[last]:.1f}%. The centralized checkpoints around it are "
            f"{pair[0]} ({reach[pair[0]]:.1f}%) and {pair[1]} ({reach[pair[1]]:.1f}%).\n"
        )
        alike = [p for p in cen if (d := difference(data[last], data[p], "reach"))[1] <= 0 <= d[2]]
        if len(alike) > 2:
            text.append(
                f"**Reach cannot single out a match:** it does not differ clearly from {last}'s in {len(alike)} "
                f"centralized checkpoints ({', '.join(alike)}). Look at the table above, not only at these two.\n"
            )
        for p in sorted(pair, key=lambda p: abs(reach[p] - reach[last])):
            d, low, high = difference(data[last], data[p], "success given reach")
            as_success = [{k: {"success": e["any_success"]} for k, e in data[x].items()} for x in (last, p)]
            n, gap, half, pvalue = paired(*as_success)
            text.append(
                f"- against {p}: success given reach {d:+.1f} points [{low:+.1f}, {high:+.1f}], so *{reading(low, high)}*. "
                f"All {n} shared states: success {gap:+.1f} ± {half:.1f} points, exact McNemar p = {pvalue:.2g}."
            )
        text.append("")
    text.append(
        "## Verdict\n\nTo be written by hand. The readings above use a rule fixed in advance in `delay_test.py`: "
        "damage if the whole interval is below 0, delay if it stays above "
        f"-{DELAY_MARGIN_POINTS:g} points, otherwise inconclusive.\n"
    )
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(text))
    print(f"wrote {md}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--fed", required=True, help="train folder of the federated run")
    p.add_argument("--cen", required=True, help="train folder of the centralized run")
    p.add_argument("--out", required=True)
    p.add_argument("--n-episodes", type=int, required=True, help="per task")
    p.add_argument("--only", nargs="+", metavar="F200", help="only these checkpoints")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--device", default="cpu")
    p.add_argument("--videos", action="store_true", help="also save every episode's video, about 0.4 MB each")
    p = sub.add_parser("status")
    p.add_argument("--out", required=True)
    p.add_argument("--started", action="store_true", help="leave out checkpoints without a finished task")
    p = sub.add_parser("report")
    p.add_argument("--pass1", required=True)
    p.add_argument("--pass2")
    p.add_argument("--md", required=True)
    args = ap.parse_args()
    return {"run": run, "status": status, "report": report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
