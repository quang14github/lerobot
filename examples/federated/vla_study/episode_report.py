#!/usr/bin/env python
"""Judge logged episodes: how far each got, how each failure failed, and where two models differ.

Reads what `eval_run.py --episode-log` wrote (see episode_log.py). Every threshold is a constant below,
and all of it is computed from the raw log: change one and rerun this, no new rollouts are needed.

  S=examples/federated/vla_study
  python $S/episode_report.py report --run F=EVAL_DIR --run C=EVAL_DIR
  python $S/episode_report.py sample --run F=EVAL_DIR --run C=EVAL_DIR --out manual_check.csv
  python $S/episode_report.py agreement manual_check.csv      after filling in its manual_label column

A --run name may be given several times, e.g. one folder per task; its episodes are pooled. With two
runs, `report` also compares them on the starting states both have, and repeats the stages for every
combination of SWEEP thresholds.

Pick-and-place tasks (libero_task_types.json) have these stages, each needing the one before:

  reach   the fingers came within REACH_CM of the object's surface, or touched it
  grasp   the object rose LIFT_CM above its start while a finger touched it
  carry   while held after that, and off its support, the object got CARRY_FRACTION of the start-to-target
          distance away from its start. (Not "LIFT_CM above its start": some objects start on a cabinet.)
  place   at the end the object touches the target from above, however far off centre. For a target region
          (in the basket, on the stove) it touches what carries the region and is over the region.
  success LIBERO's own check. For an object on an object: place, within 3 cm horizontally.

A failed episode gets one label, its first failure in time:

  wrong object touched   before any grasp, for WRONG_OBJECT_STEPS, the fingers touched another object while
                         not within reach of the right one, or lifted it by LIFT_CM without touching the right
                         one. (Brushing a neighbour while grasping the right object is normal: in Spatial
                         task 6 the bowl stands against the cookie box, and successes do it too.)
  missed grasp           the gripper closed within reach of the object and did not lift it
  dropped during carry   a grasped object was lost without the gripper opening, or let go before the carry
  placed off target      a carried object was let go, without success
  timeout                none of these, and time ran out: never got there, or still held the object
  other                  none of these, but the object was touched without a grasp attempt

Other tasks report only reach, contact with the part that has to move, and success.
"""

import argparse
import csv
import itertools
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from episode_log import read_episodes, read_trace  # noqa: E402
from part_swap import paired, wilson  # noqa: E402

REACH_CM = 3.0
LIFT_CM = 2.0
CARRY_FRACTION = 0.5
TOLERANCES_CM = (1.0, 2.0, 3.0, 5.0)
# Contact that comes back within this many steps (0.25 s) was not lost.
CONTACT_GAP_STEPS = 5
# A shorter touch of another object, or a shorter close command, does not count.
WRONG_OBJECT_STEPS = 5
MIN_CLOSE_STEPS = 5
SWEEP = {"reach": (2.0, 3.0, 5.0), "lift": (1.0, 2.0, 4.0), "carry": (0.3, 0.5, 0.7)}

TASK_TYPES = HERE / "libero_task_types.json"
PICK, OTHER_TASK = "pick_and_place", "other"
STAGES = ("reach", "grasp", "carry", "place", "success")
FAILURES = (
    "wrong object touched",
    "missed grasp",
    "dropped during carry",
    "placed off target",
    "timeout",
    "other",
)


@dataclass(frozen=True)
class Thresholds:
    """What the sweep varies."""

    reach: float = REACH_CM
    lift: float = LIFT_CM
    carry: float = CARRY_FRACTION


def task_type(row: dict, types: dict) -> str:
    """The reviewed type of an episode's task."""
    entry = types[row["suite"]][str(row["task_id"])]
    if entry["instruction"] != row["instruction"]:
        raise SystemExit(f"{TASK_TYPES.name} and the log disagree on {row['suite']} {row['task_id']}")
    if entry["type"] not in (PICK, OTHER_TASK):
        raise SystemExit(f"{TASK_TYPES.name}: unknown type {entry['type']!r}")
    return entry["type"]


def runs_of(mask: np.ndarray, gap: int = 0) -> list[tuple[int, int]]:
    """(first, last) of every stretch of True, joining stretches separated by at most `gap` False."""
    out: list[tuple[int, int]] = []
    for i in np.flatnonzero(mask):
        if out and i - out[-1][1] <= gap + 1:
            out[-1] = (out[-1][0], int(i))
        else:
            out.append((int(i), int(i)))
    return out


def gripper_closed(trace: dict) -> np.ndarray:
    """Whether the gripper was last told to close, at every step."""
    closed, state = [], False
    for command in trace["gripper_command"]:
        state = command > 0 if command else state
        closed.append(state)
    return np.array(closed)


def grasps(trace: dict, th: Thresholds) -> list[dict]:
    """Every time the object was held and lifted: from when, until when, and whether it was carried."""
    position = trace["object_pos"] * 100
    lift = position[:, 2] - position[0, 2]
    moved = np.linalg.norm(position[:, :2] - position[0, :2], axis=1)
    distance = np.linalg.norm(position[0, :2] - trace["target_pos"][0, :2] * 100)
    off_support = ~trace["supported"] | (lift >= th.lift)
    closed, out = gripper_closed(trace), []
    for first, last in runs_of(trace["finger_contact"], CONTACT_GAP_STEPS):
        lifted = np.flatnonzero(
            trace["finger_contact"][first : last + 1] & (lift[first : last + 1] >= th.lift)
        )
        if not len(lifted):
            continue
        start = first + int(lifted[0])
        held = slice(start, last + 1)
        near = slice(max(0, last - CONTACT_GAP_STEPS), last + 2)
        out.append(
            {
                "start": start,
                "end": last,
                "carried": bool((off_support[held] & (moved[held] >= th.carry * distance)).any()),
                "opened": not closed[near].all(),
                "until_the_end": last >= len(lift) - 1 - CONTACT_GAP_STEPS,
            }
        )
    return out


def placed(row: dict) -> bool:
    """Whether the object ended on the target, however far off centre."""
    final = row["final"]
    if row["success"]:
        return True
    if not final["target_contact"]:
        return False
    if row["target_body"] != row["target"]:
        return bool(final["libero_on_top"])
    return final["vertical_offset"] >= 0


def stages(row: dict, trace: dict, th: Thresholds) -> dict[str, bool]:
    """The stages a pick-and-place episode got through. Each needs the one before, except success."""
    held = grasps(trace, th)
    grasp = bool(held)
    carry = any(g["carried"] for g in held)
    return {
        "reach": grasp or reached(row, th),
        "grasp": grasp,
        "carry": carry,
        "place": carry and placed(row),
        "success": row["success"],
    }


def reached(row: dict, th: Thresholds) -> bool:
    """Whether the fingers came close enough to the object, or touched it."""
    return row["finger_contact"]["first_step"] is not None or row["reach"]["min_surface_distance"] <= th.reach


def failures(row: dict, trace: dict, th: Thresholds) -> list[tuple[int, str]]:
    """Everything that went wrong in a pick-and-place episode, in order of time, as (step, label)."""
    found, held = [], grasps(trace, th)
    first_grasp = held[0]["start"] if held else len(trace["finger_contact"])
    near = trace["finger_contact"] | (trace["surface_distance"] * 100 <= th.reach)
    risen = (trace["others_z"] - trace["others_z"][0]) * 100 >= th.lift
    for touched, up in zip(trace["others_contact"].T, risen.T, strict=True):
        wrong = touched & (~near | (up & ~trace["finger_contact"]))
        before = np.flatnonzero(wrong[:first_grasp])
        if len(before) >= WRONG_OBJECT_STEPS:
            found.append((int(before[0]), "wrong object touched"))
    for first, last in runs_of(gripper_closed(trace)):
        if last - first + 1 < MIN_CLOSE_STEPS or not near[first : last + 1].any():
            continue
        # A grasp that overlaps this close: it lifted the object, or was already holding it.
        if not any(g["start"] <= last + CONTACT_GAP_STEPS and g["end"] >= first for g in held):
            found.append((first, "missed grasp"))
    for g in held:
        if not g["until_the_end"]:
            let_go = g["opened"] and g["carried"]
            found.append((g["end"], "placed off target" if let_go else "dropped during carry"))
    return sorted(found)


def label(row: dict, trace: dict, kind: str, th: Thresholds) -> str:
    """ "success", or the one failure label of the episode."""
    if row["success"]:
        return "success"
    if kind == PICK:
        if found := failures(row, trace, th):
            return found[0][1]
        if row["finger_contact"]["steps"] and not grasps(trace, th):
            return "other"
    return "timeout" if row["timed_out"] else "other"


# --------------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------------
def load(specs: list[str]) -> dict[str, list[dict]]:
    """Run name -> episodes with their task type and trace. Refuses repeated or incomparable episodes."""
    types, runs = json.loads(TASK_TYPES.read_text()), {}
    for spec in specs:
        name, _, folder = spec.partition("=")
        path = Path(folder)
        path = path / "episodes.jsonl" if path.is_dir() else path
        if not folder or not path.is_file():
            raise SystemExit(f"--run {spec}: expected NAME=folder with an episodes.jsonl")
        for row in read_episodes(path):
            runs.setdefault(name, []).append({**row, "type": task_type(row, types), "t": read_trace(row)})
    for name, rows in runs.items():
        if repeated := [k for k, n in Counter(map(key, rows)).items() if n > 1]:
            raise SystemExit(f"run {name} has some episodes twice, e.g. {repeated[0]}")
        if len({r["checkpoint"] for r in rows}) > 1:
            raise SystemExit(f"run {name} mixes checkpoints")
    return runs


def key(row: dict) -> tuple:
    """What two models share when they start from the same state."""
    return row["suite"], row["task_id"], row["init_state"]


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
def rate(k: int, n: int) -> str:
    """Count, percentage and 95% Wilson interval."""
    if not n:
        return "0/0"
    low, high = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.0f}% [{max(low, 0):.0f}, {min(high, 100):.0f}]"


def conditional(table: list[dict[str, bool]]) -> dict[str, tuple[int, int]]:
    """Stage -> (episodes that got through it, episodes that got through the stage before)."""
    out, before = {}, table
    for stage in STAGES:
        through = [s for s in before if s[stage]]
        out[stage] = (len(through), len(before))
        before = through
    return out


def table(header: list[str], rows: list[list]) -> str:
    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    return "\n".join(lines + [f"| {' | '.join(map(str, r))} |" for r in rows])


def biggest_gap(a: list[dict], b: list[dict], th: Thresholds) -> tuple[str, dict[str, float]]:
    """The stage whose conditional rate differs most between two sets of episodes, and every difference."""
    rates = []
    for rows in (a, b):
        counts = conditional([stages(r, r["t"], th) for r in rows])
        rates.append({s: 100 * k / n if n else float("nan") for s, (k, n) in counts.items()})
    gaps = {s: rates[0][s] - rates[1][s] for s in STAGES}
    known = {s: abs(g) for s, g in gaps.items() if g == g}
    return max(known, key=known.get), gaps


def report(args: argparse.Namespace) -> int:
    runs, th = load(args.run), Thresholds()
    pick = {n: [r for r in rows if r["type"] == PICK] for n, rows in runs.items()}
    rest = {n: [r for r in rows if r["type"] != PICK] for n, rows in runs.items()}
    say = print
    say("# Episode report\n")
    for name, rows in runs.items():
        tasks = len({key(r)[:2] for r in rows})
        say(f"- **{name}**: {len(rows)} episodes of {tasks} tasks, `{rows[0]['checkpoint']}`")
    say(f"\nReach {th.reach:g} cm (to the surface) or contact, lift {th.lift:g} cm, carry {th.carry:g}.")
    say("Rates are counts, percentages and 95% Wilson intervals.")

    if any(pick.values()):
        judged = {n: [stages(r, r["t"], th) for r in rows] for n, rows in pick.items()}
        say("\n## Stages, pick-and-place tasks\n")
        say("Of all episodes:\n")
        header = ["stage", *pick]
        say(
            table(
                header, [[s, *(rate(sum(j[s] for j in v), len(v)) for v in judged.values())] for s in STAGES]
            )
        )
        say("\nOf the episodes that got through the stage before:\n")
        given = {n: conditional(v) for n, v in judged.items()}
        names = [
            "reach",
            "grasp, given reach",
            "carry, given grasp",
            "place, given carry",
            "success, given place",
        ]
        rows = [[t, *(rate(*given[n][s]) for n in pick)] for s, t in zip(STAGES, names, strict=True)]
        say(table(header, rows))
        odd = {n: sum(j["success"] and not j["place"] for j in v) for n, v in judged.items()}
        if any(odd.values()):
            say(f"\nSuccesses without a carry by these thresholds (not in the second table): {odd}")

        say("\n## Final horizontal distance to the target, cm\n")
        rows = []
        for which in ("all", "carried"):
            for n in pick:
                d = [
                    r["final"]["horizontal_distance"]
                    for r, j in zip(pick[n], judged[n], strict=True)
                    if which == "all" or j["carry"]
                ]
                if d:
                    rows.append([n, which, len(d), f"{np.median(d):.2f}", f"{np.percentile(d, 90):.2f}"])
        say(table(["run", "episodes", "n", "median", "90th percentile"], rows))
        held = {
            n: f"{sum(r['final']['held'] for r in v if r['success'])}/{sum(r['success'] for r in v)}"
            for n, v in pick.items()
        }
        say(f"\nLIBERO stops at the first success. Successes that still held the object then: {held}")

        say("\n## Tolerance curve\n")
        say(
            "Success if the horizontal limit were different, keeping contact and on top. Only for tasks whose"
        )
        say("target is an object, where LIBERO's limit is 3 cm.\n")
        on_object = {n: [r for r in v if r["target_body"] == r["target"]] for n, v in pick.items()}
        rows = [
            [
                f"{limit:g} cm",
                *(
                    rate(sum(placed(r) and r["final"]["horizontal_distance"] < limit for r in v), len(v))
                    for v in on_object.values()
                ),
            ]
            for limit in TOLERANCES_CM
        ]
        say(table(["limit", *pick], rows))

        say("\n## Failures, by first failure in time\n")
        labels = {n: Counter(label(r, r["t"], PICK, th) for r in v) for n, v in pick.items()}
        say(table(["label", *pick], [[f, *(c[f] for c in labels.values())] for f in FAILURES]))
        say(f"\nTotal failures: { {n: sum(c[f] for f in FAILURES) for n, c in labels.items()} }")
        changed = {
            n: sum(
                len(f := failures(r, r["t"], th)) > 1 and f[0][1] != f[-1][1] for r in v if not r["success"]
            )
            for n, v in pick.items()
        }
        say(f"Failures whose last failure has another label than the first: {changed}")

    if any(rest.values()):
        say("\n## Other tasks\n")
        rows = []
        for task in sorted({key(r)[:2] for v in rest.values() for r in v}):
            for n, v in rest.items():
                if mine := [r for r in v if key(r)[:2] == task]:
                    touched = sum(r["finger_contact"]["first_step"] is not None for r in mine)
                    wins = sum(r["success"] for r in mine)
                    near = sum(reached(r, th) for r in mine)
                    rows.append(
                        [mine[0]["instruction"], n, *(rate(k, len(mine)) for k in (near, touched, wins))]
                    )
        say(table(["task", "run", "reach", "contact", "success"], rows))

    if len(runs) == 2:
        (a, rows_a), (b, rows_b) = runs.items()
        n, points, half, p = paired({key(r): r for r in rows_a}, {key(r): r for r in rows_b})
        say(f"\n## {a} against {b}\n")
        say(f"Success on the {n} shared starting states: {a} minus {b} = {points:+.1f} ± {half:.1f} points")
        say(f"(95% interval), exact McNemar p = {p:.2g}.")
        if all(pick.values()):
            say("\n## Threshold sweep\n")
            say(f"{a} minus {b}, in points, for each stage given the one before. Bold: the biggest.\n")
            rows, top = [], Counter()
            for values in itertools.product(*SWEEP.values()):
                stage, gaps = biggest_gap(pick[a], pick[b], Thresholds(*values))
                top[stage] += 1
                cells = [f"**{g:+.0f}**" if s == stage else f"{g:+.0f}" for s, g in gaps.items()]
                rows.append([*(f"{v:g}" for v in values), *cells])
            say(table(["reach cm", "lift cm", "carry", *STAGES], rows))
            same = len(top) == 1
            say(
                f"\nThe stage that differs most is {'the same' if same else 'NOT the same'} in all {len(rows)}: {dict(top)}"
            )
    return 0


# --------------------------------------------------------------------------------------------
# Manual check
# --------------------------------------------------------------------------------------------
COLUMNS = [
    "id",
    "run",
    "suite",
    "task_id",
    "init_state",
    "instruction",
    "video",
    "auto_label",
    "manual_label",
    "notes",
]


def sample(args: argparse.Namespace) -> int:
    """Draw episodes evenly over runs, successes and failures, and write them to a CSV to label by hand."""
    out, rng, groups = Path(args.out), random.Random(args.seed), {}
    if out.exists():
        raise SystemExit(f"{out} exists already; it may hold manual labels")
    for name, rows in load(args.run).items():
        for row in rows:
            if row["video"]:
                groups.setdefault((name, row["success"]), []).append((name, row))
    if not groups:
        raise SystemExit("no episode has a video: evaluate with --episode-videos")
    for group in groups.values():
        rng.shuffle(group)
    chosen = [x for turn in itertools.zip_longest(*groups.values()) for x in turn if x][: args.n]
    rng.shuffle(chosen)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for i, (name, row) in enumerate(chosen, 1):
            video = (Path(row["folder"]) / row["video"]).resolve()
            auto = label(row, row["t"], row["type"], Thresholds())
            writer.writerow({**row, "id": i, "run": name, "video": video, "auto_label": auto})
    counts = Counter((n, "success" if r["success"] else "failure") for n, r in chosen)
    print(f"{out}: {len(chosen)} episodes, {dict(counts)}")
    print(f"Fill in manual_label with one of: success, {', '.join(FAILURES)}")
    return 0


def agreement(args: argparse.Namespace) -> int:
    """Compare the automatic labels of a filled-in CSV with the manual ones."""
    with Path(args.csv).open(newline="") as f:
        rows = list(csv.DictReader(f))
    allowed = ("success", *FAILURES)
    done = [
        (r["auto_label"], r["manual_label"].strip().lower(), r) for r in rows if r["manual_label"].strip()
    ]
    if wrong := [f"{r['id']}: {m!r}" for _, m, r in done if m not in allowed]:
        raise SystemExit(
            f"unknown manual labels, episode {', '.join(wrong)}. Use one of: {', '.join(allowed)}"
        )
    print(f"{len(done)} of {len(rows)} episodes have a manual label.\n")
    if not done:
        return 1
    lines = []
    for name in allowed:
        auto, manual = sum(a == name for a, _, _ in done), sum(m == name for _, m, _ in done)
        both = sum(a == m == name for a, m, _ in done)
        if auto or manual:
            lines.append([name, auto, manual, both, f"{both}/{auto}", f"{both}/{manual}"])
    print(table(["label", "automatic", "manual", "both", "automatic is right", "manual is found"], lines))
    print(f"\nOverall agreement: {rate(sum(a == m for a, m, _ in done), len(done))}")
    for a, m, r in done:
        if a != m:
            print(f"- episode {r['id']}: automatic {a!r}, manual {m!r}, {r['video']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("report", "sample"):
        p = sub.add_parser(name)
        p.add_argument("--run", action="append", required=True, metavar="NAME=FOLDER")
        if name == "sample":
            p.add_argument("--out", required=True)
            p.add_argument("--n", type=int, default=30)
            p.add_argument("--seed", type=int, default=0)
    sub.add_parser("agreement").add_argument("csv")
    args = ap.parse_args()
    return {"report": report, "sample": sample, "agreement": agreement}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
