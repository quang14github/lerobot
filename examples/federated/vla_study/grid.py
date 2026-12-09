"""The grid of the federated SmolVLA (LoRA) fine-tuning study, and the commands that train each run.

Settings are environment variables. The defaults reproduce the planned study:

  ROUNDS=200 LOCAL_STEPS=250 NUM_CLIENTS=5 BATCH_SIZE=64 SAVE_EVERY=20
  SEEDS="1000 2000 3000" PARTITION_SEEDS="1 2 3"     (paired: seed 1000 uses partition seed 1, ...)
  BENCHMARKS="libero_object libero_goal libero_spatial metaworld_mt10"
  TASKS=                       (empty: every task; else task keys, e.g. "libero_object_3 libero_object_7")
  RUN_FEDERATED=1 RUN_CENTRALIZED=1          (arm switches: 1/0, on/off; not part of run names)
  CLIENT_WEIGHTING=uniform CLIENT_OPT_STATE=reset NUM_WORKERS=3 CEN_NUM_WORKERS=12
  DEVICE=cuda MIXED_PRECISION=bf16
  EVAL_EPISODES=10 EVAL_SEED=1000 EVAL_DEVICE=cuda
  CLIENT_EVAL=0 CLIENT_EVAL_EPISODES=$EVAL_EPISODES   (clients' models before aggregation:
                     0 off, save: save them only, 1: save them and evaluate them in `run` / `eval`)
  STUDY_ROOT=outputs/vla_study TAG= TRACKIO_PROJECT=

Run identity (no timestamps, so rerunning a command finds and continues the same run):

  $STUDY_ROOT/studies/<bench>_smolvla_lora_<partition>_<K>c_r<R>_ls<L>_bs<B>_<weighting>[_TAG]/
      fed-lora-<partition>-s<seed>-p<partition seed>/
  $STUDY_ROOT/studies/<bench>_smolvla_lora_pooled_r<R>x<L>x<K>_bs<B>[_TAG]/
      cen-lora-s<seed>/          (one per seed: the reference for every partition)
  $STUDY_ROOT/baselines/<bench>_smolvla/   (the untrained pretrained model, evaluated once)
  $STUDY_ROOT/prep/<benchmark>/            (task map and partition checks)

TASKS restricts every benchmark it names to those tasks (benchmarks it does not name keep all ten),
for training, partitioning and evaluation alike. A restricted benchmark is its own study: <bench>
above becomes e.g. `libobject-t3+7` (LIBERO task ids) or `mt10-reach+push`, and its prep directory
`prep/libero_object-t3+7`. A partition needs enough tasks: task-disjoint at least NUM_CLIENTS,
shared-core more than SHARED_CORE_TASKS. Phase 1 trains IID instead of task-disjoint when there are
too few tasks; partitions that cannot be drawn are left out (`study.py plan` says which and why).
"""

import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

from lerobot.federated import vla_study  # noqa: E402
from lerobot.federated.tasks import BENCHMARKS, BenchmarkSpec  # noqa: E402

POLICY = vla_study.POLICY
MODE = vla_study.MODE

# Tasks split across every client by the shared-core partition (the others go to one client each).
SHARED_CORE_TASKS = 5

# Partition name -> (partition.strategy, extra flags).
PARTITIONS = {
    "taskdisjoint": ("task", []),
    "iid": ("iid", []),
    "sharedcore": ("shared_core", [f"--partition.num_shared_tasks={SHARED_CORE_TASKS}"]),
}
PHASE_PARTITIONS = {1: ("taskdisjoint",), 2: ("iid", "sharedcore")}

WEIGHTING_SHORT = {"uniform": "uni", "frames": "frm", "episodes": "epi"}

# Optimizer steps per second at batch 64, used only for time estimates (throughput.py) until
# `study.py bench-workers` measures it. SmolVLA with only its action expert trainable ran at
# 1.9 (LIBERO) / 2.4 (Meta-World) steps/s on an A100 80GB; LoRA backpropagates through the whole
# VLM, hence the lower guess.
DEFAULT_SPS = 1.2


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _flag(name: str, default: str = "1") -> bool:
    return _parse_flag(name, _env(name, default))


def _parse_flag(name: str, value: str) -> bool:
    value = value.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name}={value!r}: use 1/0 (or true/false, yes/no, on/off)")


def _ints(name: str, default: str) -> tuple[int, ...]:
    return tuple(int(x) for x in _env(name, default).split())


def _client_eval(value: str) -> tuple[bool, bool]:
    """CLIENT_EVAL -> (save client models, evaluate them)."""
    value = value.strip().lower()
    if value == "save":
        return True, False
    try:
        on = _parse_flag("CLIENT_EVAL", value)
    except ValueError:
        raise ValueError(
            f"CLIENT_EVAL={value!r}: use 0 (off), save (save only) or 1 (save and evaluate)"
        ) from None
    return on, on


def _words(name: str, default: str = "") -> tuple[str, ...]:
    """A space- or comma-separated list, without repeats."""
    return tuple(dict.fromkeys(_env(name, default).replace(",", " ").split()))


@dataclass(frozen=True)
class Settings:
    study_root: Path
    rounds: int
    local_steps: int
    num_clients: int
    batch_size: int
    save_every: int
    seeds: tuple[int, ...]
    partition_seeds: tuple[int, ...]
    benchmarks: tuple[str, ...]
    tasks: tuple[str, ...]
    run_federated: bool
    run_centralized: bool
    client_weighting: str
    client_opt_state: str
    num_workers: int
    cen_num_workers: int
    device: str
    mixed_precision: str
    eval_episodes: int
    eval_seed: int
    eval_batch_size: int
    eval_device: str
    save_client_models: bool
    client_eval: bool
    client_eval_episodes: int
    tag: str
    trackio_project: str
    trackio_space_id: str

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls(
            study_root=Path(_env("STUDY_ROOT", str(REPO_ROOT / "outputs" / "vla_study"))).resolve(),
            rounds=int(_env("ROUNDS", "200")),
            local_steps=int(_env("LOCAL_STEPS", "250")),
            num_clients=int(_env("NUM_CLIENTS", "5")),
            batch_size=int(_env("BATCH_SIZE", "64")),
            save_every=int(_env("SAVE_EVERY", "20")),
            seeds=_ints("SEEDS", "1000 2000 3000"),
            partition_seeds=_ints("PARTITION_SEEDS", "1 2 3"),
            benchmarks=_words("BENCHMARKS", " ".join(BENCHMARKS)),
            tasks=_words("TASKS"),
            run_federated=_flag("RUN_FEDERATED"),
            run_centralized=_flag("RUN_CENTRALIZED"),
            client_weighting=_env("CLIENT_WEIGHTING", "uniform"),
            client_opt_state=_env("CLIENT_OPT_STATE", "reset"),
            num_workers=int(_env("NUM_WORKERS", "3")),
            cen_num_workers=int(_env("CEN_NUM_WORKERS", "12")),
            device=_env("DEVICE", "cuda"),
            mixed_precision=_env("MIXED_PRECISION", "bf16"),
            eval_episodes=int(_env("EVAL_EPISODES", "10")),
            eval_seed=int(_env("EVAL_SEED", "1000")),
            eval_batch_size=int(_env("EVAL_BATCH_SIZE", "1")),
            eval_device=_env("EVAL_DEVICE", "cuda"),
            save_client_models=_client_eval(_env("CLIENT_EVAL", "0"))[0],
            client_eval=_client_eval(_env("CLIENT_EVAL", "0"))[1],
            client_eval_episodes=int(_env("CLIENT_EVAL_EPISODES", _env("EVAL_EPISODES", "10"))),
            tag="".join(c if c.isalnum() or c in ".-" else "-" for c in _env("TAG", "")),
            trackio_project=_env("TRACKIO_PROJECT", ""),
            trackio_space_id=_env("TRACKIO_SPACE_ID", ""),
        )
        s.check()
        return s

    def check(self) -> None:
        if not (self.run_federated or self.run_centralized):
            raise ValueError("RUN_FEDERATED and RUN_CENTRALIZED are both off: no run to train.")
        if len(self.seeds) != len(self.partition_seeds):
            raise ValueError(
                f"SEEDS {self.seeds} and PARTITION_SEEDS {self.partition_seeds} must pair up one to one."
            )
        unknown = [b for b in self.benchmarks if b not in BENCHMARKS]
        if unknown:
            raise ValueError(f"Unknown BENCHMARKS {unknown}; choose from {list(BENCHMARKS)}")
        known = {key for b in self.benchmarks for key in BENCHMARKS[b].task_keys}
        stray = [key for key in self.tasks if key not in known]
        if stray:
            raise ValueError(
                f"TASKS {stray} are not tasks of BENCHMARKS {list(self.benchmarks)}. Task keys: "
                + "; ".join(f"{b}: {', '.join(BENCHMARKS[b].task_keys)}" for b in self.benchmarks)
            )
        if self.client_opt_state not in ("reset", "keep"):
            raise ValueError("CLIENT_OPT_STATE must be reset or keep")
        if self.rounds % self.save_every:
            raise ValueError(
                "ROUNDS must be a multiple of SAVE_EVERY so the final round is on the checkpoint grid"
            )

    def bench_tasks(self, bench: str) -> tuple[str, ...]:
        """The tasks of `bench` this study trains and evaluates, in the benchmark's order."""
        keys = BENCHMARKS[bench].task_keys
        return tuple(k for k in keys if k in self.tasks) or keys

    def task_subset(self, bench: str) -> tuple[str, ...]:
        """`bench_tasks`, or () when that is the whole benchmark."""
        keys = self.bench_tasks(bench)
        return () if keys == BENCHMARKS[bench].task_keys else keys

    def as_env(self) -> dict[str, str]:
        out = {}
        for key, value in asdict(self).items():
            out[key.upper()] = " ".join(map(str, value)) if isinstance(value, tuple) else str(value)
        return out


@dataclass(frozen=True)
class RunSpec:
    """One training run: a (benchmark, arm, partition, seed) cell of the grid."""

    bench: str
    arm: str  # federated | centralized
    partition: str | None
    seed: int
    partition_seed: int | None

    @property
    def policy(self) -> str:
        return POLICY

    @property
    def mode(self) -> str:
        return MODE

    def study_id(self, s: Settings) -> str:
        head = f"{bench_label(s, self.bench)}_{POLICY}_{self.mode}"
        if self.arm == "federated":
            name = (
                f"{head}_{self.partition}_{s.num_clients}c_r{s.rounds}_ls{s.local_steps}_bs{s.batch_size}"
                f"_{WEIGHTING_SHORT.get(s.client_weighting, s.client_weighting)}"
            )
            if s.client_opt_state == "keep":
                name += "_keepopt"
        else:
            name = f"{head}_pooled_r{s.rounds}x{s.local_steps}x{s.num_clients}_bs{s.batch_size}"
        return name + (f"_{s.tag}" if s.tag else "")

    def run_id(self) -> str:
        if self.arm == "federated":
            return f"fed-{self.mode}-{self.partition}-s{self.seed}-p{self.partition_seed}"
        return f"cen-{self.mode}-s{self.seed}"

    def study_dir(self, s: Settings) -> Path:
        return s.study_root / "studies" / self.study_id(s)

    def run_dir(self, s: Settings) -> Path:
        return self.study_dir(s) / self.run_id()

    def total_steps(self, s: Settings) -> int:
        return s.rounds * s.local_steps * s.num_clients

    def round_steps(self, s: Settings) -> int:
        """Optimizer steps (of this arm's checkpoint numbering) per round-equivalent."""
        return 1 if self.arm == "federated" else s.local_steps * s.num_clients

    def label(self) -> str:
        return f"{self.mode}/{self.bench}/{self.run_id()}"

    def to_json(self, s: Settings) -> dict:
        return {**asdict(self), "policy": POLICY, "mode": MODE, **task_fields(s, self.bench)}


def task_slug(s: Settings, bench: str) -> str:
    """'' for the whole benchmark; else a short name of the task subset (`t3+7`, `reach+push`)."""
    keys = s.task_subset(bench)
    if not keys:
        return ""
    if BENCHMARKS[bench].env_type == "libero":
        slug = "t" + "+".join(k.rsplit("_", 1)[1] for k in keys)
    else:
        slug = "+".join(k.removesuffix("-v3") for k in keys)
    if len(slug) > 32:
        slug = f"{len(keys)}tasks-{hashlib.sha1(' '.join(keys).encode()).hexdigest()[:8]}"
    return slug


def bench_label(s: Settings, bench: str) -> str:
    """The benchmark's short name in study and baseline names, with its task subset if any."""
    slug = task_slug(s, bench)
    return BENCHMARKS[bench].short + (f"-{slug}" if slug else "")


def bench_spec(s: Settings, bench: str) -> BenchmarkSpec:
    """The benchmark, restricted to the study's tasks."""
    return replace(BENCHMARKS[bench], task_keys=s.bench_tasks(bench))


def task_fields(s: Settings, bench: str) -> dict:
    """What run.json records about the task subset: `tasks` (the keys) and `task_set` (its slug)."""
    return {"tasks": list(s.bench_tasks(bench)), "task_set": task_slug(s, bench) or "all"}


def partition_problem(s: Settings, bench: str, partition: str) -> str | None:
    """Why `partition` cannot be drawn over this study's tasks of `bench`, or None if it can."""
    n = len(s.bench_tasks(bench))
    if partition == "taskdisjoint" and n < s.num_clients:
        return f"task-disjoint needs at least NUM_CLIENTS={s.num_clients} tasks, {bench} has {n}"
    if partition == "sharedcore" and n <= SHARED_CORE_TASKS:
        return (
            f"shared-core splits {SHARED_CORE_TASKS} tasks across all clients and needs more besides, "
            f"{bench} has {n}"
        )
    return None


def phase_partitions(phase: int, s: Settings, bench: str) -> tuple[str, ...]:
    """The federated partitions of one phase that this benchmark's tasks allow.

    Phase 1's task-disjoint run becomes IID when there are too few tasks to give each client its
    own; Phase 2's IID run is then the same run (its name says `iid`), and is found complete.
    """
    out = []
    for partition in PHASE_PARTITIONS[phase]:
        if partition_problem(s, bench, partition) is None:
            out.append(partition)
        elif phase == 1 and partition == "taskdisjoint":
            out.append("iid")
    return tuple(out)


def baseline_dir(s: Settings, bench: str) -> Path:
    return s.study_root / "baselines" / f"{bench_label(s, bench)}_{POLICY}"


def prep_dir(s: Settings, bench: str) -> Path:
    slug = task_slug(s, bench)
    return s.study_root / "prep" / (f"{bench}-{slug}" if slug else bench)


def task_map_path(s: Settings, bench: str) -> Path:
    return prep_dir(s, bench) / "task_map.json"


def benchmark_episodes(s: Settings, bench: str) -> list[int]:
    path = task_map_path(s, bench)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `study.py prepare` first.")
    return sorted(int(ep) for ep in json.loads(path.read_text())["episode_tasks"])


def runs_for(phase: int, s: Settings) -> list[RunSpec]:
    """Runs of one phase, in the order that finishes complete comparisons first:
    for each seed, for each benchmark, the federated run(s), then the centralized reference.
    Partitions this study's tasks cannot be drawn with are left out (see `phase_partitions`)."""
    runs = []
    for seed, partition_seed in zip(s.seeds, s.partition_seeds, strict=True):
        for bench in s.benchmarks:
            if s.run_federated:
                for partition in phase_partitions(phase, s, bench):
                    runs.append(RunSpec(bench, "federated", partition, seed, partition_seed))
            if s.run_centralized and phase == 1:
                runs.append(RunSpec(bench, "centralized", None, seed, None))
    return runs


def _apply_overrides(args: list[str], overrides: list[str] | None) -> list[str]:
    """Replace flags of `args` by the same flags in `overrides` (and append the new ones)."""
    if not overrides:
        return args
    keys = {o.split("=", 1)[0] for o in overrides}
    return [a for a in args if a.split("=", 1)[0] not in keys] + list(overrides)


def _trackio_args(s: Settings) -> list[str]:
    if not s.trackio_project:
        return ["--trackio.enable=false"]
    args = [
        "--trackio.enable=true",
        f"--trackio.project={s.trackio_project}",
        "--trackio.disable_artifact=true",
    ]
    if s.trackio_space_id:
        args.append(f"--trackio.space_id={s.trackio_space_id}")
    return args


def _dataset_args(s: Settings, bench_name: str) -> list[str]:
    eps = benchmark_episodes(s, bench_name)
    return [
        f"--dataset.repo_id={BENCHMARKS[bench_name].dataset}",
        f"--dataset.episodes=[{','.join(map(str, eps))}]",
    ]


def federated_command(
    spec: RunSpec, s: Settings, output_dir: Path, overrides: list[str] | None = None
) -> list[str]:
    strategy, extra = PARTITIONS[spec.partition]
    args = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_fl_train",
        *_dataset_args(s, spec.bench),
        f"--partition.strategy={strategy}",
        f"--partition.num_clients={s.num_clients}",
        f"--partition.seed={spec.partition_seed}",
        f"--partition.task_map={task_map_path(s, spec.bench)}",
        *extra,
        f"--fl.rounds={s.rounds}",
        f"--fl.local_steps={s.local_steps}",
        f"--fl.save_freq_rounds={s.save_every}",
        f"--fl.client_weighting={s.client_weighting}",
        f"--fl.reset_optimizer_each_round={'true' if s.client_opt_state == 'reset' else 'false'}",
        "--fl.auto_resume=true",
        "--fl.resume_save_freq_rounds=1",
        "--server.type=fedavg",
        f"--batch_size={s.batch_size}",
        f"--num_workers={s.num_workers}",
        f"--seed={spec.seed}",
        f"--accelerator.mixed_precision={s.mixed_precision}",
        f"--output_dir={output_dir}",
        f"--job_name={spec.study_id(s)}-{spec.run_id()}",
        *vla_study.policy_args(device=s.device),
        *vla_study.peft_args(),
        *vla_study.scheduler_args(s.rounds, s.local_steps, s.num_clients, "federated"),
        *_trackio_args(s),
        # Not part of the run's identity: it only adds files, so it can be switched mid-run.
        *(["--fl.save_client_models=true"] if s.save_client_models else []),
    ]
    return _apply_overrides(args, overrides)


def centralized_command(
    spec: RunSpec, s: Settings, output_dir: Path, *, resume: bool, overrides: list[str] | None = None
) -> list[str]:
    head = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    if resume:
        config = output_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        return _apply_overrides(
            [*head, "--resume=true", f"--config_path={config}", f"--output_dir={output_dir}"], overrides
        )
    per_round = s.local_steps * s.num_clients
    args = [
        *head,
        *_dataset_args(s, spec.bench),
        f"--steps={s.rounds * per_round}",
        f"--save_freq={s.save_every * per_round}",
        f"--batch_size={s.batch_size}",
        f"--num_workers={s.cen_num_workers}",
        f"--seed={spec.seed}",
        f"--accelerator.mixed_precision={s.mixed_precision}",
        f"--output_dir={output_dir}",
        f"--job_name={spec.study_id(s)}-{spec.run_id()}",
        "--checkpoint_on_signal=true",
        "--prune_checkpoints=true",
        "--env_eval_freq=0",
        "--log_freq=250",
        *vla_study.policy_args(device=s.device),
        *vla_study.peft_args(),
        *vla_study.scheduler_args(s.rounds, s.local_steps, s.num_clients, "centralized"),
        *_trackio_args(s),
    ]
    return _apply_overrides(args, overrides)


def baseline_command(bench: str, s: Settings, output_dir: Path, device: str) -> list[str]:
    """Build the untrained model (pretrained weights + this benchmark's normalization) as round 0.

    The LoRA adapters start at zero, so the model is the pretrained one, and the checkpoint holds
    only the adapters: no copy of the base model is written.
    """
    spec = RunSpec(bench, "federated", "iid", s.seeds[0], s.partition_seeds[0])
    return federated_command(
        spec,
        s,
        output_dir,
        overrides=[
            "--fl.rounds=0",
            "--fl.save_initial_checkpoint=true",
            "--num_workers=0",
            f"--policy.device={device}",
        ],
    )
