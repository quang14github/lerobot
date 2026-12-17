#!/usr/bin/env python
"""Find which part of the fine-tuned SmolVLA carries precision, and which part federation damaged.

The fine-tuned weights split into four parts, always in this order:

  V  vision LoRA      L  language LoRA      E  action-expert LoRA      J  state/action/time projections

A model is named by where each part comes from: C (centralized), F (federated) or P (pretrained:
LoRA removed, original projections). `CCFC` is the centralized model with the federated expert. Sets
of models (`--models`, or list names directly):

  screen    CCCC FFFF                  find the tasks where C clearly beats F
  knockout  CCCC + one part from P     Test 1: what does precision depend on?
  addback   PPPP + one part from C     Test 1, reverse
  grid      all 16 mixes of C and F    Test 2: repair, break, and every pair

  python examples/federated/vla_study/part_swap.py run --centralized DIR --federated DIR \
      --models screen --first-state 40 --n-episodes 10 --out outputs/part_swap/screen
  python examples/federated/vla_study/part_swap.py report --out outputs/part_swap/screen

DIR is a checkpoint's pretrained_model folder. `run` appends one line per episode to
<out>/<model>/<task>.jsonl and skips episodes already there, so Ctrl-C and rerun continues. To use
two terminals, give each its own --tasks. Episode k of a task starts from LIBERO's fixed initial
state k and uses the same sampling noise for every model, so models are compared pairwise. Screen on
states that the tests do not use (as above), or the chosen tasks' C-F gap is biased upwards.
"""

import argparse
import itertools
import json
import math
import os
import sys
from pathlib import Path

PARTS = ("vision", "language", "expert", "proj")
LETTERS = "VLEJ"

# A finger pad touches the target, or the gripper came this close to its centre (the bowl's rim, where
# it is grasped, is about 6 cm from the centre).
REACH_M = 0.08
# Raised this far above where it started while the gripper touches it. (Requiring both finger pads, as
# robosuite's own grasp check does, misses bowls held by the rim with another part of a finger.)
LIFT_M = 0.02


def part_of(key: str) -> str:
    """The part a weight of adapter_model.safetensors belongs to."""
    if "vision_model" in key:
        return "vision"
    if "lm_expert" in key:
        return "expert"
    if "text_model" in key:
        return "language"
    if any(f".{m}." in key for m in ("state_proj", "action_in_proj", "action_out_proj")) or (
        ".action_time_mlp_" in key
    ):
        return "proj"
    raise ValueError(f"weight of no known part: {key}")


def mixes(a: str, b: str) -> list[str]:
    """All 16 ways to take each part from `a` or `b`, fewest changes to `a` first."""
    return sorted(("".join(m) for m in itertools.product(a + b, repeat=4)), key=lambda m: m.count(b))


def one_part(base: str, donor: str) -> list[str]:
    return [base * i + donor + base * (3 - i) for i in range(4)]


def model_set(name: str) -> list[str]:
    sets = {
        "screen": ["CCCC", "FFFF"],
        "knockout": ["CCCC", *one_part("C", "P")],
        "addback": ["PPPP", *one_part("P", "C")],
        "grid": mixes("F", "C"),
    }
    if name in sets:
        return sets[name]
    if len(name) == 4 and set(name) <= set("CFP"):
        return [name]
    raise SystemExit(f"--models: {name!r} is neither one of {sorted(sets)} nor four letters of C, F, P")


def mix_weights(spec: str, sources: dict[str, dict]) -> dict:
    """The adapter weights of model `spec`: each part whole (both LoRA matrices) from its source."""
    source_of = dict(zip(PARTS, spec, strict=True))
    keys = next(iter(sources.values())).keys()
    return {key: sources[source_of[part_of(key)]][key] for key in keys}


# --------------------------------------------------------------------------------------------
# Episode measurements
# --------------------------------------------------------------------------------------------
class StageRecorder:
    """Follows one LIBERO pick-and-place episode; called after the reset and after every step."""

    def __init__(self):
        self.reach_dist, self.lift, self.grasp_step, self.reach_step = math.inf, 0.0, None, None
        self.other_grasped, self.step, self.start_z = False, -1, None

    def __call__(self, vec_env) -> None:
        import numpy as np

        sim_env = vec_env._envs[0].unwrapped._env.env
        data, robot = sim_env.sim.data, sim_env.robots[0]
        goals = sim_env.parsed_problem["goal_state"]
        if len(goals) != 1 or goals[0][0].lower() not in ("on", "in"):
            raise SystemExit(f"part_swap only measures single pick-and-place goals, not {goals}")
        target, destination = goals[0][1], goals[0][2]
        pads = robot.gripper.important_geoms

        self.step += 1
        pos = np.array(data.body_xpos[sim_env.obj_body_id[target]])
        dest = np.array(sim_env.object_states_dict[destination].get_geom_state()["pos"])
        eef = np.array(data.site_xpos[robot.eef_site_id])
        if self.start_z is None:
            self.start_z = pos[2]
        geoms = sim_env.get_object(target).contact_geoms
        dist = float(np.linalg.norm(eef - pos))
        self.reach_dist = min(self.reach_dist, dist)
        touched = sim_env.check_contact(pads["left_fingerpad"] + pads["right_fingerpad"], geoms)
        if self.reach_step is None and (touched or dist < REACH_M):
            self.reach_step = self.step
        lift = float(pos[2] - self.start_z)
        if sim_env.check_contact(robot.gripper, geoms):
            self.lift = max(self.lift, lift)
            if self.grasp_step is None and lift > LIFT_M:
                self.grasp_step = self.step
        # Scenes hold a second object of the same kind (e.g. another black bowl): taking that one is
        # a failure to find the target, not a lack of precision.
        kind = target.rsplit("_", 1)[0]
        for name in sim_env.obj_body_id:
            if name != target and name.rsplit("_", 1)[0] == kind and not self.other_grasped:
                self.other_grasped = bool(
                    sim_env._check_grasp(robot.gripper, sim_env.get_object(name).contact_geoms)
                )
        self.final_dist = float(np.linalg.norm(pos[:2] - dest[:2]))

    def result(self) -> dict:
        return {
            "reach": self.reach_step is not None,
            "grasp": self.grasp_step is not None,
            "reach_step": self.reach_step,
            "grasp_step": self.grasp_step,
            "min_reach_cm": round(100 * self.reach_dist, 2),
            "max_lift_cm": round(100 * self.lift, 2),
            "final_dist_cm": round(100 * self.final_dist, 2),
            "wrong_object": self.other_grasped,
            "steps": self.step,
        }


# --------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------
def read_episodes(path: Path) -> dict[int, dict]:
    """Episode lines by initial state; a line cut short by an abort is ignored (and rerun)."""
    out = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[row["state"]] = row
    return out


def check_protocol(out: Path, protocol: dict) -> None:
    """Refuse to add episodes of other checkpoints or settings to an existing folder."""
    path = out / "protocol.json"
    if path.exists():
        old = json.loads(path.read_text())
        # Sources a run did not name may be added later (e.g. C, after a run of F alone).
        clash = {k: (old[k], v) for k, v in protocol.items() if old.get(k) and v and old[k] != v}
        if clash:
            raise SystemExit(f"{out} holds episodes with other settings (old, new): {clash}")
        protocol = {k: v or old.get(k) for k, v in protocol.items()}
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")  # other tasks' processes may be reading it
    tmp.write_text(json.dumps(protocol, indent=1))
    tmp.replace(path)


def run(args: argparse.Namespace) -> int:
    from eval_run import _set_render_backend

    _set_render_backend(args.device, args.benchmark)

    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.scripts.lerobot_eval import rollout
    from lerobot.utils.random_utils import set_seed

    specs = list(dict.fromkeys(s for name in args.models for s in model_set(name)))
    folders = {"C": args.centralized, "F": args.federated}
    needed = {letter for s in specs for letter in s} - {"P"}
    if missing := sorted(n for n in needed if not folders[n]):
        raise SystemExit(f"models {specs} need a checkpoint for {missing}")
    folders = {k: Path(v).resolve() for k, v in folders.items() if v}
    if not folders:
        raise SystemExit("give at least one checkpoint")

    out = Path(args.out)
    check_protocol(
        out,
        {
            **{f"checkpoint_{k}": str(folders[k]) if k in folders else None for k in "CF"},
            "benchmark": args.benchmark,
            "seed": args.seed,
            "n_action_steps": args.n_action_steps,
        },
    )
    states = range(args.first_state, args.first_state + args.n_episodes)
    todo = {}
    for task in args.tasks:
        for spec in specs:
            done = read_episodes(out / spec / f"{task}.jsonl")
            if left := [s for s in states if s not in done]:
                todo[(task, spec)] = left
    print(f"{len(specs)} models x {len(args.tasks)} tasks: {sum(map(len, todo.values()))} episodes to run")
    if not todo:
        return 0

    sources = {k: load_file(d / "adapter_model.safetensors") for k, d in folders.items()}
    first = next(iter(folders))
    stats = "policy_preprocessor_step_5_normalizer_processor.safetensors"
    for k, d in folders.items():
        if sources[k].keys() != sources[first].keys():
            raise SystemExit(f"{d} has other trained weights than {folders[first]}")
        for name in (stats, "policy_postprocessor_step_0_unnormalizer_processor.safetensors"):
            a, b = load_file(d / name), load_file(folders[first] / name)
            for key in ("action.mean", "action.std", "observation.state.mean", "observation.state.std"):
                if key in b and not torch.allclose(a[key], b[key]):
                    raise SystemExit(f"{d} normalizes {key} differently from {folders[first]}")

    env_cfg = LiberoEnvConfig(task=args.benchmark, task_ids=list(args.tasks))
    cfg = PreTrainedConfig.from_pretrained(folders[first])
    cfg.pretrained_path, cfg.device, cfg.n_action_steps = folders[first], args.device, args.n_action_steps
    policy = make_policy(cfg=cfg, env_cfg=env_cfg).eval()
    # Pretrained: zero LoRA, and the projections PEFT keeps from the base model.
    base = {
        n.replace(".original_module", ""): p for n, p in policy.named_parameters() if "original_module" in n
    }
    sources["P"] = {
        k: base[k].detach().cpu().to(v.dtype) if part_of(k) == "proj" else torch.zeros_like(v)
        for k, v in sources[first].items()
    }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=folders[first],
        preprocessor_overrides={
            "device_processor": {"device": str(cfg.device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)

    for task in args.tasks:
        env = None
        for spec in specs:
            if (task, spec) not in todo:
                continue
            if env is None:
                env = env_cfg.create_env(args.benchmark, task)
                env.call("_max_episode_steps")  # builds the simulator, so its initial state can be set
            weights = mix_weights(spec, sources)
            set_peft_model_state_dict(policy, dict(weights))  # PEFT renames keys in place
            loaded = get_peft_model_state_dict(policy)
            wrong = [k for k, v in weights.items() if not torch.equal(loaded[k].cpu().to(v.dtype), v)]
            if wrong:
                raise RuntimeError(f"{spec}: {len(wrong)} weights were not loaded, e.g. {wrong[0]}")
            path = out / spec / f"{task}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            for state in todo[(task, spec)]:
                env._envs[0].unwrapped.init_state_id = state
                recorder = StageRecorder()
                set_seed(args.seed + state)
                with torch.no_grad():
                    ret = rollout(
                        env=env,
                        policy=policy,
                        env_preprocessor=env_pre,
                        env_postprocessor=env_post,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        seeds=[args.seed + state],
                        render_callback=recorder,
                    )
                rows.append({"state": state, "success": bool(ret["success"].any()), **recorder.result()})
                with path.open("a") as f:
                    f.write(json.dumps(rows[-1]) + "\n")
            n = len(rows)
            counts = " ".join(f"{k} {sum(r[k] for r in rows)}/{n}" for k in ("reach", "grasp", "success"))
            print(f"task {task} {spec}: {counts}", flush=True)
        if env is not None:
            env.close()
    return 0


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
def wilson(k: int, n: int) -> tuple[float, float]:
    """95% interval of a success rate, in percent."""
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (mid - half) / (1 + z * z / n), 100 * (mid + half) / (1 + z * z / n)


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


def effects(rows: dict[str, dict], a: str, b: str, metric: str) -> dict[str, tuple[float, float]]:
    """Factorial effects of taking parts from `b` instead of `a`: name -> (effect, 95% half-width).

    `V` is the average change from swapping vision across the 8 settings of the other parts. `VxE` is
    how much more the two swaps do together than the sum of each alone. Each is computed per starting
    state and then averaged, so the interval reflects the variation between starting states.
    """
    grid = mixes(a, b)
    shared = sorted(set.intersection(*(set(rows[m]) for m in grid)))
    terms = [(i,) for i in range(4)] + list(itertools.combinations(range(4), 2))
    out = {}
    for term in terms:
        per_state = []
        for s in shared:
            total = 0.0
            for m in grid:
                total += math.prod(1 if m[i] == b else -1 for i in term) * float(rows[m][s][metric])
            per_state.append(total / (8 if len(term) == 1 else 4))
        n, mean = len(per_state), sum(per_state) / len(per_state)
        sd = math.sqrt(sum((x - mean) ** 2 for x in per_state) / (n - 1)) if n > 1 else math.nan
        out["x".join(LETTERS[i] for i in term)] = (mean, 1.96 * sd / math.sqrt(n))
    return out


def report(args: argparse.Namespace) -> int:
    out = Path(args.out)
    rows: dict[str, dict] = {}
    for path in sorted(out.glob("[CFP]*/*.jsonl")):
        for state, row in read_episodes(path).items():
            rows.setdefault(path.parent.name, {})[(int(path.stem), state)] = row
    if not rows:
        raise SystemExit(f"no episodes in {out}")
    tasks = sorted({t for r in rows.values() for t, _ in r})
    order = {"C": 0, "F": 1, "P": 2}
    print("Parts in order: V vision, L language, E expert, J projections. Rates in %.\n")
    for task in [*tasks, None] if len(tasks) > 1 else tasks:
        print(f"### {'all tasks' if task is None else f'task {task}'}\n")
        print("| model | n | reach | grasp | success | 95% | final dist. (median cm) | wrong object |")
        print("|---|---|---|---|---|---|---|---|")
        for spec in sorted(rows, key=lambda m: [order[c] for c in m]):
            eps = [r for (t, _), r in rows[spec].items() if task in (None, t)]
            if not eps:
                continue
            n = len(eps)
            rate = {
                k: 100 * sum(r[k] for r in eps) / n for k in ("reach", "grasp", "success", "wrong_object")
            }
            lo, hi = wilson(sum(r["success"] for r in eps), n)
            dist = sorted(r["final_dist_cm"] for r in eps)[n // 2]
            print(
                f"| {spec} | {n} | {rate['reach']:.0f} | {rate['grasp']:.0f} | {rate['success']:.0f} "
                f"| {lo:.0f}-{hi:.0f} | {dist:.1f} | {rate['wrong_object']:.0f} |"
            )
        print()
    if all(m in rows for m in mixes("F", "C")):
        print("### Repair: federated part -> centralized\n")
        print("| swap | reach | grasp | success | final dist. (cm) |\n|---|---|---|---|---|")
        table = {m: effects(rows, "F", "C", m) for m in ("reach", "grasp", "success", "final_dist_cm")}
        for term in table["success"]:
            cells = []
            for metric, values in table.items():
                mean, half = values[term]
                scale = 1 if metric == "final_dist_cm" else 100
                cells.append(f"{scale * mean:+.1f} ± {scale * half:.1f}")
            print(f"| {term} | {' | '.join(cells)} |")
        print()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="roll out the models (resumes)")
    r.add_argument("--centralized", help="pretrained_model folder of C")
    r.add_argument("--federated", help="pretrained_model folder of F")
    r.add_argument("--models", nargs="+", required=True, help="sets and/or names such as CCFC")
    r.add_argument("--benchmark", default="libero_spatial")
    r.add_argument("--tasks", type=int, nargs="+", default=list(range(10)), help="task ids")
    r.add_argument("--n-episodes", type=int, default=20, help="per model and task")
    r.add_argument("--first-state", type=int, default=0, help="first of LIBERO's 50 initial states")
    r.add_argument("--seed", type=int, default=1000)
    r.add_argument("--n-action-steps", type=int, default=10)
    r.add_argument("--device", default="cuda")
    r.add_argument("--out", required=True)
    p = sub.add_parser("report", help="print the results as Markdown tables")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.command == "run" and args.first_state + args.n_episodes > 50:
        ap.error("LIBERO has 50 initial states per task; more episodes would repeat them")
    return {"run": run, "report": report}[args.command](args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("stopped; rerun the same command to continue")
