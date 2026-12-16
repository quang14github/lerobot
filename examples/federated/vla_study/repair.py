#!/usr/bin/env python
"""Repair a federated model by briefly training one part of it at a time on the pooled data.

Which part of the federated model (F) is most worth fixing? Swapping in parts of a centralized model
(C) cannot tell, because parts trained in different runs do not fit together (see part_swap.py).
Here every run starts from F itself, so the parts keep fitting. Each run trains some parts and
freezes the rest; the one that closes most of the gap between F and C points to the part to fix.

  all               every part: what this much training can repair at most
  language          the language LoRA
  expert_proj       the action expert's LoRA and the projections (they only work as a pair)
  vision            the vision LoRA
  lang_expert_proj  everything but the vision LoRA

  python examples/federated/vla_study/repair.py train  --start FED/pretrained_model
  python examples/federated/vla_study/repair.py status
  python examples/federated/vla_study/repair.py eval   --federated FED/pretrained_model \
      --centralized CEN/pretrained_model --baselines outputs/part_swap/main --parallel
  python examples/federated/vla_study/repair.py report --baselines outputs/part_swap/main

All runs use the same data, batches, steps and learning-rate schedule; dataset, episodes, seed and
batch size are read from F's own train_config.json. Every command can be stopped with Ctrl-C and
rerun to continue. Training and evaluation can run on different machines: copy `--root` across
(see README.md).
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import part_swap  # noqa: E402

REPO_ROOT = HERE.parents[2]
DEFAULT_ROOT = REPO_ROOT / "outputs" / "repair"
ADAPTER = "adapter_model.safetensors"

# Run name -> the parts it trains, in the order they run: `all` first, because if it repairs nothing,
# neither will the others, and the runs are too short or the learning rate is wrong.
RUNS = {
    "all": ("vision", "language", "expert", "proj"),
    "language": ("language",),
    "expert_proj": ("expert", "proj"),
    "vision": ("vision",),
    "lang_expert_proj": ("language", "expert", "proj"),
}


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------
def freeze_other_parts(policy, parts: tuple[str, ...]) -> dict[str, int]:
    """Leave only `parts` trainable. Returns the number of trainable weights in each part."""
    counts = dict.fromkeys(part_swap.PARTS, 0)
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        part = part_swap.part_of(name)
        if part in parts:
            counts[part] += param.numel()
        else:
            param.requires_grad = False
    if empty := [p for p in parts if not counts[p]]:
        raise RuntimeError(f"nothing to train in {empty}: is the starting checkpoint a LoRA checkpoint?")
    return counts


def trainer(parts: tuple[str, ...], trainer_args: list[str]) -> None:
    """lerobot-train with every other part frozen. Runs in its own process (`repair.py _train`)."""
    from lerobot.scripts import lerobot_train

    make_policy = lerobot_train.make_policy

    def make_partly_frozen_policy(*args, **kwargs):
        policy = make_policy(*args, **kwargs)
        counts = freeze_other_parts(policy, parts)
        print(f"repair: trainable weights {counts}", flush=True)
        return policy

    # The optimizer is built after this, and resuming builds the policy the same way.
    lerobot_train.make_policy = make_partly_frozen_policy
    sys.argv = ["lerobot-train", *trainer_args]
    lerobot_train.main()


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def settings(args: argparse.Namespace) -> dict:
    """What defines these repair runs, fixed by the first `train` and stored in <root>/repair.json."""
    trained = json.loads((args.start / "train_config.json").read_text())
    return {
        "start_md5": md5(args.start / ADAPTER),
        "dataset": trained["dataset"]["repo_id"],
        "episodes": trained["dataset"]["episodes"],
        "seed": trained["seed"],
        "batch_size": args.batch_size or trained["batch_size"],
        "steps": args.steps,
        "save_every": args.save_every,
        "lr": args.lr,
    }


def fix_settings(root: Path, new: dict) -> None:
    path = root / "repair.json"
    if path.exists():
        old = json.loads(path.read_text())
        if changed := [k for k in new if old.get(k) != new[k]]:
            raise SystemExit(
                f"{root} holds runs with other settings ({', '.join(changed)} differ): "
                "use the same ones, or another --root"
            )
        return
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(new))


def train_command(args: argparse.Namespace, s: dict, name: str, out: Path, *, resume: bool) -> list[str]:
    head = [sys.executable, str(HERE / "repair.py"), "_train", ",".join(RUNS[name])]
    if resume:
        config = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        return [*head, "--resume=true", f"--config_path={config}", f"--output_dir={out}"]
    return [
        *head,
        f"--policy.path={args.start}",
        "--policy.push_to_hub=false",
        f"--policy.device={args.device}",
        f"--policy.optimizer_lr={s['lr']}",
        # The study's schedule shape: warm up for 1/30 of the steps, then a cosine down to 2.5e-6.
        f"--policy.scheduler_warmup_steps={s['steps'] // 30}",
        f"--policy.scheduler_decay_steps={s['steps']}",
        f"--dataset.repo_id={s['dataset']}",
        f"--dataset.episodes=[{','.join(map(str, s['episodes']))}]",
        f"--steps={s['steps']}",
        f"--save_freq={s['save_every']}",
        f"--batch_size={s['batch_size']}",
        f"--num_workers={args.num_workers}",
        f"--seed={s['seed']}",
        f"--accelerator.mixed_precision={args.mixed_precision}",
        f"--output_dir={out}",
        f"--job_name=repair-{name}",
        "--checkpoint_on_signal=true",
        "--prune_checkpoints=true",
        "--env_eval_freq=0",
        "--log_freq=50",
        "--trackio.enable=false",
    ]


def changed_parts(a: Path, b: Path) -> set[str]:
    """Parts whose trained weights differ between two checkpoints."""
    import torch
    from safetensors.torch import load_file

    x, y = load_file(a / ADAPTER), load_file(b / ADAPTER)
    if x.keys() != y.keys():
        raise RuntimeError(f"{a} and {b} hold different weights")
    return {part_swap.part_of(k) for k in x if not torch.equal(x[k], y[k])}


def checkpoints(root: Path, name: str) -> dict[int, Path]:
    """Step -> pretrained_model folder of every finished checkpoint of one run."""
    found = (root / name / "train" / "checkpoints").glob(f"*/pretrained_model/{ADAPTER}")
    return {int(p.parents[1].name): p.parent for p in sorted(found) if p.parents[1].name.isdigit()}


def train(args: argparse.Namespace) -> int:
    from study import EXIT_INTERRUPTED, _stop, gpu_logger, run_logged, stamp

    s = settings(args)
    if s["steps"] % s["save_every"]:
        raise SystemExit("--steps must be a multiple of --save-every")
    fix_settings(args.root, s)
    for name in args.runs:
        run_dir = args.root / name
        out = run_dir / "train"
        print(f"\n=== {name}: train {' + '.join(RUNS[name])} for {s['steps']} steps ({run_dir})", flush=True)
        if not (out / "TRAINING_COMPLETE").is_file():
            resume = (out / "checkpoints" / "last" / "training_state").is_dir()
            if not resume and out.exists():
                # Stopped before its first checkpoint: nothing to resume, and the trainer refuses to
                # start in an existing folder.
                out.rename(out.with_name(f"train.aborted-{stamp()}"))
            cmd = train_command(args, s, name, out, resume=resume)
            with gpu_logger(run_dir / "logs" / f"gpu_{stamp()}.csv"):
                rc = run_logged(cmd, run_dir / "logs" / f"train_{stamp()}.log")
            if rc == EXIT_INTERRUPTED or _stop["requested"]:
                print("stopped; rerun the same command to continue")
                return EXIT_INTERRUPTED
            if rc or not (out / "TRAINING_COMPLETE").is_file():
                print(f"!! training exited with {rc}; see {run_dir / 'logs'}")
                return rc or 1
        changed = changed_parts(args.start, checkpoints(args.root, name)[s["steps"]])
        if changed != set(RUNS[name]):
            print(f"!! {name} should have changed only {RUNS[name]}, but changed {sorted(changed)}")
            return 1
        print(f"    complete; only {' + '.join(RUNS[name])} changed")
    return 0


# --------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------
def load_settings(root: Path) -> dict:
    path = root / "repair.json"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: copy it together with the checkpoints")
    return json.loads(path.read_text())


def eval_steps(args: argparse.Namespace, s: dict) -> list[int]:
    """Default: the last checkpoint (how much is repaired), then the first (how fast)."""
    return args.steps or list(dict.fromkeys([s["steps"], s["save_every"]]))


def roll_out(args: argparse.Namespace, out: Path, sources: list[str], models: list[str]) -> bool:
    """part_swap.py run on every task, one process per task with --parallel. False if any failed."""
    batches = [[t] for t in args.tasks] if args.parallel else [args.tasks]
    cmds = [
        [
            *[sys.executable, str(HERE / "part_swap.py"), "run", *sources, "--models", *models],
            *["--benchmark", args.benchmark, "--tasks", *map(str, tasks)],
            *["--n-episodes", str(args.n_episodes), "--device", args.device, "--out", str(out)],
        ]
        for tasks in batches
    ]
    procs = [subprocess.Popen(cmd, cwd=REPO_ROOT) for cmd in cmds]
    try:
        codes = [p.wait() for p in procs]
    except KeyboardInterrupt:
        for p in procs:  # Ctrl-C reached them too; episodes are saved one by one
            p.wait()
        raise
    return not any(codes)


def episodes(folder: Path, tasks: list[int], n: int) -> dict[tuple[int, int], dict]:
    """(task, starting state) -> episode, for the first `n` states of each task."""
    return {
        (t, state): row
        for t in tasks
        for state, row in part_swap.read_episodes(folder / f"{t}.jsonl").items()
        if state < n
    }


def evaluate(args: argparse.Namespace) -> int:
    s = load_settings(args.root)
    if md5(args.federated / ADAPTER) != s["start_md5"]:
        raise SystemExit(f"{args.federated} is not the model these runs started from")
    wanted = len(args.tasks) * args.n_episodes
    both = ["--federated", args.federated, "--centralized", args.centralized]
    todo = [("F and C", args.baselines, both, ["FFFF", "CCCC"])]
    for step in eval_steps(args, s):
        for name in args.runs:
            path = checkpoints(args.root, name).get(step)
            if path is None:
                print(f"-- {name} has no checkpoint at step {step} here: skipped")
                continue
            out = args.root / name / "eval" / f"{step:06d}"
            todo.append((f"{name} step {step}", out, ["--federated", path], ["FFFF"]))
    failed = []
    for label, out, sources, models in todo:
        if all(len(episodes(out / m, args.tasks, args.n_episodes)) == wanted for m in models):
            print(f"-- {label}: done")
            continue
        print(f"\n=== {time.strftime('%F %T')} evaluate {label}", flush=True)
        if not roll_out(args, out, list(map(str, sources)), models):
            print(f"!! {label} failed")
            failed.append(label)
    print(f"\nfailed: {failed}" if failed else "\nall evaluated")
    return 1 if failed else 0


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
def paired(a: dict, b: dict, metric: str = "success") -> tuple[int, float, float, float]:
    """a minus b over the episodes both have: (count, points, 95% half-width, exact McNemar p)."""
    shared = a.keys() & b.keys()
    diffs = [int(a[k][metric]) - int(b[k][metric]) for k in shared]
    n, up, down = len(diffs), diffs.count(1), diffs.count(-1)
    if not n:
        return 0, math.nan, math.nan, math.nan
    mean = (up - down) / n
    half = 1.96 * math.sqrt(((up + down) / n - mean**2) / n)
    flips = up + down
    p = min(1.0, 2 * sum(math.comb(flips, i) for i in range(min(up, down) + 1)) / 2**flips)
    return n, 100 * mean, 100 * half, p


def report(args: argparse.Namespace) -> int:
    s = load_settings(args.root)
    f = episodes(args.baselines / "FFFF", args.tasks, args.n_episodes)
    c = episodes(args.baselines / "CCCC", args.tasks, args.n_episodes)
    if not f or not c:
        raise SystemExit(f"no FFFF and CCCC episodes in {args.baselines}")
    rows = [("F (start)", "", f), ("C (target)", "", c)]
    for step in sorted({p for name in RUNS for p in checkpoints_evaluated(args.root, name)}):
        for name in RUNS:
            found = episodes(args.root / name / "eval" / f"{step:06d}" / "FFFF", args.tasks, args.n_episodes)
            if found:
                rows.append((name, step, found))
    print(f"Repair runs: {s['steps']} steps, batch {s['batch_size']}, peak LR {s['lr']}, seed {s['seed']}.")
    print(f"Tasks {args.tasks}, starting states 0-{args.n_episodes - 1}. Rates in %.\n")
    by_task = " | ".join(f"task {t}" for t in args.tasks)
    print(f"| trained | step | n | reach | grasp | success | {by_task} | vs F (points) | p | gap closed |")
    print("|---" * (9 + len(args.tasks)) + "|")
    for name, step, eps in rows:
        rate = {k: 100 * sum(r[k] for r in eps.values()) / len(eps) for k in ("reach", "grasp", "success")}
        tasks = []
        for t in args.tasks:
            wins = [r["success"] for (task, _), r in eps.items() if task == t]
            tasks.append(f"{sum(wins)}/{len(wins)}")
        change = p_value = closed = ""
        if eps is not f:
            _, points, half, p = paired(eps, f)
            change, p_value = f"{points:+.0f} ± {half:.0f}", f"{p:.2g}"
            # The gap on the episodes this model has, so that unfinished runs compare like with like.
            gap = paired({k: c[k] for k in c.keys() & eps.keys()}, f)[1]
            closed = f"{100 * points / gap:.0f}%" if gap > 0 else "-"
        print(
            f"| {name} | {step} | {len(eps)} | {rate['reach']:.0f} | {rate['grasp']:.0f} "
            f"| {rate['success']:.0f} | {' | '.join(tasks)} | {change} | {p_value} | {closed} |"
        )
    print("\nvs F: same starting states and noise, 95% interval, exact McNemar p (not corrected for")
    print("comparing several runs). Gap closed is 100% at C; it is noisy while the F-C gap is small.")
    return 0


def checkpoints_evaluated(root: Path, name: str) -> list[int]:
    return [int(p.name) for p in (root / name / "eval").glob("*") if p.name.isdigit()]


def status(args: argparse.Namespace) -> int:
    s = load_settings(args.root)
    for name, parts in RUNS.items():
        saved = list(checkpoints(args.root, name))
        complete = (args.root / name / "train" / "TRAINING_COMPLETE").is_file()
        evaluated = {
            step: len(list(part_swap_lines(args.root / name / "eval" / f"{step:06d}")))
            for step in sorted(checkpoints_evaluated(args.root, name))
        }
        print(
            f"{name:17} trains {'+'.join(parts):32} {'complete' if complete else 'not complete':13}"
            f" checkpoints {saved or '-'} of {s['steps']}  episodes evaluated {evaluated or '-'}"
        )
    return 0


def part_swap_lines(folder: Path):
    for path in folder.glob("*/*.jsonl"):
        yield from part_swap.read_episodes(path).values()


def main() -> int:
    if sys.argv[1:2] == ["_train"]:
        trainer(tuple(sys.argv[2].split(",")), sys.argv[3:])
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text)
        p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="where the runs are (%(default)s)")
        return p

    t = command("train", "train the repair runs in order (resumes)")
    t.add_argument("--start", type=Path, required=True, help="pretrained_model folder of F")
    t.add_argument("--steps", type=int, default=5000)
    t.add_argument("--save-every", type=int, default=1000)
    t.add_argument("--lr", type=float, default=1e-4, help="peak learning rate (default: the study's)")
    t.add_argument("--batch-size", type=int, default=0, help="default: the batch size F was trained with")
    t.add_argument("--num-workers", type=int, default=12)
    t.add_argument("--mixed-precision", default="bf16")
    e = command("eval", "roll out F, C and the saved checkpoints in LIBERO (resumes)")
    e.add_argument("--federated", type=Path, required=True, help="pretrained_model folder of F")
    e.add_argument("--centralized", type=Path, required=True, help="pretrained_model folder of C")
    e.add_argument("--steps", type=int, nargs="+", help="checkpoints (default: the last, then the first)")
    e.add_argument("--benchmark", default="libero_spatial")
    e.add_argument("--parallel", action="store_true", help="one process per task (about 2.5 GB of GPU each)")
    r = command("report", "print the results as a Markdown table")
    command("status", "progress of every run")
    for p in (t, e):
        p.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
        p.add_argument("--device", default="cuda")
    for p in (e, r):
        p.add_argument("--baselines", type=Path, required=True, help="part_swap.py --out with FFFF and CCCC")
        p.add_argument("--tasks", type=int, nargs="+", default=[3, 4, 8])
        p.add_argument("--n-episodes", type=int, default=40, help="per model and task, at most 50")
    args = ap.parse_args()
    if getattr(args, "n_episodes", 0) > 50:
        ap.error("LIBERO has 50 initial states per task; more episodes would repeat them")
    for key in ("root", "start", "federated", "centralized", "baselines"):
        if getattr(args, key, None) is not None:
            setattr(args, key, getattr(args, key).resolve())
    return {"train": train, "eval": evaluate, "report": report, "status": status}[args.command](args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("stopped; rerun the same command to continue")
