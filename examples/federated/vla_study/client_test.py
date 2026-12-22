#!/usr/bin/env python
"""The client test: what does a client's model lose, on its own tasks, when it is averaged?

Compares each client's model just before averaging with the shared model just after, on the tasks that
client holds, from the same starting states with the same sampling noise. The question, the expectation and
what each outcome changes are in plan/PROBLEM_STATEMENT.md. The shared model's episodes are not run again:
they come from pass 1 of the delay test (delay_test.py), so run this on the same kind of machine.

  S=examples/federated/vla_study
  python $S/client_test.py run --fed TRAIN_DIR --out OUT/clients
  python $S/client_test.py weights --fed TRAIN_DIR
  python $S/client_test.py report --clients OUT/clients --shared OUT/pass1 --md plan/results/client_test.md

`run` continues where it stopped and takes --shard I/N, like delay_test.py. `weights` needs no simulator. It
checks that the shared model is the average of the saved clients, and measures the error of averaging LoRA's
two factors separately instead of their product.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import delay_test as dt  # noqa: E402
import episode_report as er  # noqa: E402
from part_swap import paired, part_of  # noqa: E402

# The reading of the result, fixed before any data: client minus shared success on the client's own tasks.
LOSS_MARGIN_POINTS = 10.0


def held_tasks(train: Path) -> dict[int, list[int]]:
    """Client -> the LIBERO task ids it trained on, from the run's own manifest."""
    types = json.loads(er.TASK_TYPES.read_text())[dt.SUITE]
    ids = {t["instruction"]: int(i) for i, t in types.items()}
    manifest = json.loads((train / "manifest.json").read_text())
    if unknown := {t for c in manifest["clients"] for t in c["tasks"]} - ids.keys():
        raise SystemExit(f"tasks in the manifest that are not in {dt.SUITE}: {sorted(unknown)}")
    return {c["client_id"]: sorted(ids[t] for t in c["tasks"]) for c in manifest["clients"]}


def client_model(train: Path, round_: int, client: int) -> Path:
    return train / "client_checkpoints" / f"{round_:06d}" / f"client_{client}" / "pretrained_model"


def run(args: argparse.Namespace) -> int:
    """Evaluate this shard's clients on the tasks they hold."""
    train, out = Path(args.fed).resolve(), Path(args.out).resolve()
    held = held_tasks(train)
    pieces = [
        (f"F{r}_client{c}", client_model(train, r, c), task)
        for r in args.rounds
        for c, tasks in held.items()
        for task in tasks
    ]
    settings = {"fed": str(train), "suite": dt.SUITE, "seed": dt.SEED, "n_episodes": args.n_episodes}
    settings |= {"device": args.device, "renderer": dt.machine()["renderer"]}
    dt.check_settings(out, settings)
    return dt.evaluate(pieces, out, args)


# --------------------------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------------------------
def averaging_error(clients: list[dict], shared: dict) -> tuple[float, dict[str, tuple[float, float]]]:
    """How far the shared weights are from the clients' mean, and the LoRA averaging error by part.

    The first number is relative to the distance between the clients. The others are, for each part, the
    difference between the average product and the product of averages of LoRA's factors, relative to the
    clients' distance from their average product, and to that average product itself.
    """
    off = spread = 0.0
    sums = defaultdict(lambda: [0.0, 0.0, 0.0])
    for key, value in shared.items():
        models = [c[key].double() for c in clients]
        mean = sum(models) / len(models)
        off += float(((value.double() - mean) ** 2).sum())
        spread += sum(float(((m - mean) ** 2).sum()) for m in models) / len(models)
        if "lora_A" not in key:
            continue
        b = key.replace("lora_A", "lora_B")
        # In float32: these are full-size matrices, and the error is far above its rounding.
        products = [c[b].float() @ c[key].float() for c in clients]
        average = sum(products) / len(products)
        of_factors = (sum(c[b].float() for c in clients) @ sum(c[key].float() for c in clients)) / len(
            clients
        ) ** 2
        s = sums[part_of(key)]
        s[0] += float(((average - of_factors) ** 2).sum())
        s[1] += sum(float(((p - average) ** 2).sum()) for p in products) / len(products)
        s[2] += float((average**2).sum())
    ratio = lambda a, b: (a / b) ** 0.5 if b else float("nan")  # noqa: E731
    return ratio(off, spread), {p: (ratio(e, d), ratio(e, a)) for p, (e, d, a) in sums.items()}


def weights(args: argparse.Namespace) -> int:
    from safetensors.torch import load_file

    train = Path(args.fed).resolve()
    held, rows = held_tasks(train), []
    for r in args.rounds:
        shared = train / "checkpoints" / f"{r:06d}" / "pretrained_model"
        folders = [shared, *(client_model(train, r, c) for c in held)]
        if missing := [f for f in folders if not (f / dt.WEIGHTS[0]).is_file()]:
            print(f"round {r}: skipped, no {dt.WEIGHTS[0]} in {missing[0]}", flush=True)
            continue
        first, *clients = [load_file(f / dt.WEIGHTS[0]) for f in folders]
        off, parts = averaging_error(clients, first)
        rows.append(
            [r, f"{off:.2g}", *(f"{100 * d:.2f}% / {100 * a:.3f}%" for _, (d, a) in sorted(parts.items()))]
        )
        print(f"round {r} done", flush=True)
        names = sorted(parts)
    if not rows:
        return 1
    print(
        "\nShared model minus the clients' mean, relative to the distance between clients (should be near 0),"
    )
    print("and the error of averaging A and B separately, relative to client spread / to the adapter:\n")
    print(er.table(["round", "off the mean", *names], rows))
    return 0


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
def reading(low: float, high: float) -> str:
    """What an interval of client minus shared success says."""
    if high < LOSS_MARGIN_POINTS:
        return f"averaging removes little (less than {LOSS_MARGIN_POINTS:g} points)"
    if low > 0:
        return "averaging removes a skill the client had"
    return "inconclusive"


def comparable(clients: Path, shared: Path) -> list[str]:
    """Refuse to compare different runs or settings; return warnings about different machines."""
    a, b = (json.loads((f / "settings.json").read_text()) for f in (clients, shared))
    if clash := {
        k: (a[k], b.get(k)) for k in ("fed", "suite", "seed", "device", "renderer") if a[k] != b.get(k)
    }:
        raise SystemExit(f"the clients and the shared model were evaluated differently: {clash}")
    cpus = {
        json.loads(f.read_text())["cpu"]
        for folder in (clients, shared)
        for f in folder.glob("F*/task_*/machine.json")
        if f.parent.name[5:].isdigit()
    }
    if len(cpus) < 2:
        return []
    return [f"**Warning:** different processors were used, which can change outcomes: {sorted(cpus)}\n"]


def report(args: argparse.Namespace) -> int:
    root, shared_root, md = Path(args.clients), Path(args.shared), Path(args.md)
    text = [
        "# Client test\n",
        "Each client's model just before averaging against the shared model just after, on the client's own tasks "
        "and shared starting states. Rates are counts, percentages and 95% Wilson intervals. Differences are client "
        "minus shared. Their intervals cover the episodes only, not other tasks, clients or training seeds.\n",
        *comparable(root, shared_root),
    ]
    found = [
        (int(m[1]), int(m[2]), d)
        for d in root.iterdir()
        if (m := re.fullmatch(r"F(\d+)_client(\d+)", d.name))
    ]
    rounds = sorted({r for r, _, _ in found})
    if not rounds:
        raise SystemExit(f"no finished clients in {root}")
    for r in rounds:
        everything = dt.judged(shared_root / f"F{r}")
        client, shared, by_client = {}, {}, []
        for _, c, folder in sorted(x for x in found if x[0] == r):
            mine = {k: v for k, v in dt.judged(folder).items() if k in everything}
            if not mine:
                continue
            client |= mine
            shared |= {k: everything[k] for k in mine}
            for task in sorted({t for t, _ in mine}):
                states = [k for k in mine if k[0] == task]
                a, b = ([x[k] for k in states] for x in (mine, everything))
                cells = [er.rate(*dt.counts(x, m)) for m in ("grasp given reach", "success") for x in (a, b)]
                by_client.append([c, task, *cells])
        text.append(f"## Round {r}\n")
        if not client:
            text.append("No starting states in common with the shared model yet.\n")
            continue
        if len(by_client) < dt.N_TASKS:
            text.append(f"**Not complete:** {len(by_client)} of {dt.N_TASKS} tasks.\n")
        rows = []
        for metric in dt.METRICS:
            d, low, high = dt.difference(client, shared, metric)
            cells = [er.rate(*dt.counts(list(x.values()), metric)) for x in (client, shared)]
            rows.append([metric, *cells, f"{d:+.0f} [{low:+.0f}, {high:+.0f}]"])
        text.append(er.table(["measure", "client, before", "shared, after", "difference"], rows) + "\n")
        n, gap, half, p = paired(client, shared, "any_success")
        text.append(
            f"Success on {n} shared states: {gap:+.1f} ± {half:.1f} points, exact McNemar p = {p:.2g}. "
            f"By the rule fixed in advance: *{reading(gap - half, gap + half)}*.\n"
        )
        head = ["client", "task", "grasp given reach: client", "shared", "success: client", "shared"]
        text.append(er.table(head, by_client) + "\n")
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(text))
    print(f"wrote {md}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--fed", required=True, help="train folder of the federated run")
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, nargs="+", default=[60, 100])
    p.add_argument("--n-episodes", type=int, default=20, help="per task")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--device", default="cpu")
    p.add_argument("--videos", action="store_true")
    p = sub.add_parser("weights")
    p.add_argument("--fed", required=True)
    p.add_argument("--rounds", type=int, nargs="+", default=list(dt.ROUNDS))
    p = sub.add_parser("report")
    p.add_argument("--clients", required=True)
    p.add_argument("--shared", required=True, help="pass 1 of the delay test")
    p.add_argument("--md", required=True)
    args = ap.parse_args()
    return {"run": run, "weights": weights, "report": report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
