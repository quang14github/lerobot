# Federated LoRA fine-tuning of SmolVLA

This study fine-tunes the pretrained SmolVLA (`lerobot/smolvla_base`) with LoRA (rank 64, alpha 128).
- **Arms:** federated (5 clients, FedAvg, equal client weights) against a centralized reference
  with the same total compute.
- **Benchmarks:** LIBERO-Object, LIBERO-Goal and LIBERO-Spatial (task ids 0-9), and Meta-World MT10.
- **Machine:** everything runs from a terminal on any machine with an NVIDIA GPU, and evaluation
  can also run on a CPU.

REPORT.md explains the settings.

| File | What it is |
|---|---|
| `grid.py` | the study grid: settings (environment variables), run names and order, trainer commands |
| `study.py` | the commands below |
| `eval_run.py` | evaluates one checkpoint |
| `collect_results.py` | builds `results.csv` from everything evaluated so far |
| `throughput.py` | turns benchmark and smoke-test outputs into a throughput / GPU-hours report |
| `part_swap.py` | swaps parts between trained models to find what federation damaged (see [Swapping parts](#swapping-parts-between-models)) |
| `repair.py` | trains one part of a federated model at a time to find the part most worth fixing (see [Repairing one part](#repairing-one-part-at-a-time)) |

Run every command from the repository root, in the environment where LeRobot is installed. It
needs SmolVLA, PEFT, LIBERO and Meta-World:
`pip install -e '.[smolvla,peft,libero,metaworld,training]'`.
`S=examples/federated/vla_study` shortens the commands below.

## Settings

All settings are environment variables; `grid.py` lists them with their defaults. The defaults
are the planned study:

| Variable | Default | |
|---|---|---|
| `STUDY_ROOT` | `outputs/vla_study` | where everything is written |
| `ROUNDS`, `LOCAL_STEPS`, `NUM_CLIENTS`, `BATCH_SIZE` | 200, 250, 5, 64 | the centralized arm takes ROUNDS x LOCAL_STEPS x NUM_CLIENTS steps |
| `SAVE_EVERY` | 20 | checkpoint (and evaluation) interval in rounds |
| `SEEDS`, `PARTITION_SEEDS` | `1000 2000 3000`, `1 2 3` | paired one to one |
| `BENCHMARKS` | all four | `libero_object libero_goal libero_spatial metaworld_mt10` |
| `TASKS` | empty (every task) | train and evaluate only these tasks, e.g. `libero_object_3` (see [Task subsets](#task-subsets)) |
| `RUN_FEDERATED`, `RUN_CENTRALIZED` | 1, 1 | which arms to train: `1`/`0` (or `on`/`off`); switching one off leaves run names unchanged, so the arms can run on different machines |
| `NUM_WORKERS` | 3 | data-loader workers per client (5 clients: 15 processes) |
| `CEN_NUM_WORKERS` | 12 | data-loader workers of the centralized arm |
| `CLIENT_WEIGHTING`, `CLIENT_OPT_STATE` | `uniform`, `reset` | |
| `DEVICE`, `EVAL_DEVICE` | `cuda`, `cuda` | `EVAL_DEVICE=cpu` evaluates on the CPU |
| `EVAL_EPISODES`, `EVAL_SEED` | 10, 1000 | per task, for every evaluation |
| `CLIENT_EVAL`, `CLIENT_EVAL_EPISODES` | 0, `EVAL_EPISODES` | each client's model just before aggregation: `0` off, `save` save only, `1` save and evaluate (see [Client models before aggregation](#client-models-before-aggregation)) |
| `TAG`, `TRACKIO_PROJECT`, `TRACKIO_SPACE_ID` | empty | a note in study names; track runs with Trackio (local database, or a Hugging Face Space if `TRACKIO_SPACE_ID` is set) |

## 1. Prepare

```bash
python $S/study.py prepare
python $S/study.py prefetch     # optional: download the checkpoint and the episodes up front
```

`prepare` maps every task key to its episodes. Meta-World's `push-v3` is separated from
`push-back-v3` by the per-frame `task_id`. It also checks that every partition (task-disjoint,
IID and shared-core, for every partition seed and benchmark) assigns every episode exactly once.
It writes `$STUDY_ROOT/prep/<benchmark>/tasks.tsv` and `partition_checks.json`.

## 2. Smoke tests (minutes each)

```bash
python $S/study.py smoke                       # all cases
python $S/study.py smoke --only metaworld      # a subset
```

The suite runs these cases:

- **Main cases:** federated and centralized, on LIBERO-Object and on one Meta-World task
  (`reach-v3`). Each case trains 2 rounds of 3 local steps (or 30 centralized steps), then
  evaluates the final checkpoint on one episode.
- **`smoke-resume`:** interrupts a federated and a centralized run with Ctrl-C (SIGINT) partway,
  restarts them, and checks that they continue from the saved round and finish. A run refuses to
  resume if a setting that defines it changed.

Summaries are in `$STUDY_ROOT/smoke/*/summaries/`. They hold train and eval status, timings,
checkpoint and state sizes, the trainable-parameter count, and a gradient audit (trainable
parameters that receive no gradient; there should be none).

## 3. Measure throughput (optional, before the long runs)

```bash
python $S/study.py bench-workers               # steps/s for 1-4 workers per client, batch 64
python $S/study.py bench-eval                  # evaluation episodes/hour on cuda and on cpu
python $S/throughput.py > throughput.md
```

`throughput.md` reports:
- steps/s, GPU peak memory and RAM for each worker count;
- disk per checkpoint;
- evaluation episodes/hour on GPU and CPU;
- the planned grid in GPU-hours, with options to reduce `ROUNDS` or `LOCAL_STEPS`.

Use it to set `NUM_WORKERS`, and to decide whether evaluation should run on the CPU.

## 4. Phase 1: task-disjoint partition

```bash
python $S/study.py run
```

- **Order:** `run` first evaluates the untrained model on each benchmark. It then trains the runs
  in this order: for each seed (1000 with partition seed 1, then 2000/2, then 3000/3), and for each
  benchmark, the federated run, then its centralized reference. That way complete comparisons
  finish early.
- **Evaluation:** each run is evaluated once its training completes: rounds 20, 40, ..., 200 on
  all 10 tasks, 10 episodes each, with the same initial states for every arm.
- **Previewing the order:** `python $S/study.py plan` lists the runs without running them.

**Stopping and continuing.**
- **Stopping:** press Ctrl-C. The current run finishes its training step, saves, and the command
  exits. A second Ctrl-C aborts without saving.
- **Continuing:** rerun the same command. Finished runs are skipped, and the interrupted one
  continues exactly where it stopped: weights, round, LR schedule, random state, each client's
  position in its data.
- **One part only:** `--only 'libero_goal/fed'` runs only the matching runs.

**Evaluating in parallel.**
- To keep the GPU on training, run `python $S/study.py run --no-eval` in one terminal and
  `EVAL_DEVICE=cpu python $S/study.py eval` in another.
- `eval` evaluates every saved checkpoint that is not evaluated yet, and can be rerun at any time.
- Locks stop two processes from evaluating the same checkpoint.

**Progress.**

```bash
python $S/study.py status
```

Each run folder `$STUDY_ROOT/studies/<study>/<run>/` contains:
- `run.json`: the run's identity.
- `sessions.tsv`: one row per `run` session, with rounds before and after and rounds/hour.
- `logs/`: training and eval logs, and `gpu_*.csv`, nvidia-smi utilization and memory every 30 s.
- `train/`:
  - `rounds.csv`: steps/s, GPU peak and RAM per round;
  - `client_losses.csv`: each client's training loss per round;
  - `checkpoints.csv`: the LR at every checkpoint;
  - `manifest.json`: each client's episodes, and each task's share at each client;
  - `trainable_params.json`, plus the checkpoints.
- `eval/round_XXXX/result.json`: per-task success rates.

Each study folder also holds `study.env` (every setting and the git commit).

**Results.** Aggregation tolerates missing and failed runs, and can be rerun at any time:

```bash
python $S/study.py aggregate
```

It writes `$STUDY_ROOT/results.csv` with these columns: benchmark, task set, policy, mode, partition type,
seed, partition seed, arm, round, task, clients holding the task, task share at each client,
success rate, episodes. It also writes `client_losses.csv`, `checkpoint_lrs.csv` and
`missing.txt` (runs still training or not yet evaluated). Round 200 is the headline result; the
whole curve is kept.

## 5. Phase 2: IID and shared-core partitions

```bash
python $S/study.py run --phase 2
```

Phase 2 is federated only: the centralized runs of Phase 1 are the reference for every partition.
- **IID:** each client gets a random, equal share (within one episode) of every task's episodes.
- **Shared-core:** the partition seed picks 5 tasks that are split equally across all clients;
  each of the other 5 tasks goes whole to one client.

## Client models before aggregation

Does averaging cost a client what it learned on its own tasks? With `CLIENT_EVAL=1`, each federated
run also saves every client's local model at each checkpoint round, right after its local steps and
before its delta is averaged. `run` and `eval` then evaluate each of them on the tasks that client
holds, with the same seed as the global model, so the two face the same initial states:

```bash
CLIENT_EVAL=1 python $S/study.py run
```

`CLIENT_EVAL=save` only saves them, to evaluate later or elsewhere; `eval --clients-only`
evaluates saved client models (whatever `CLIENT_EVAL` is) and nothing else: no baseline, no
global checkpoints. To evaluate on another machine, copy what it needs (the run's identity, the
partition manifest, the client models, and the global results to compare with), then run `eval`
there with the study's settings (`ROUNDS`, `SEEDS`, `TASKS`, ...: they locate the runs):

```bash
# on the training machine: train and save, evaluate the global model as usual
CLIENT_EVAL=save python $S/study.py run
# copy to the other machine (OTHER:$STUDY_ROOT, same layout)
rsync -a --prune-empty-dirs --include='*/' --include='run.json' --include='study.env' \
  --include='train/manifest.json' --include='train/TRAINING_COMPLETE' \
  --include='train/client_checkpoints/***' --include='eval/***' --exclude='*' $STUDY_ROOT/studies OTHER:$STUDY_ROOT/
# on the other machine
python $S/study.py eval --clients-only
python $S/study.py aggregate        # client_results.csv
```

The models load `lerobot/smolvla_base` from the Hub (or the Hugging Face cache) on the other
machine. Rerun the rsync and `eval --clients-only` as more rounds are saved: evaluated models
are skipped. Copy `eval/` again before `aggregate`, so the newest global results are there.

- **Output:** `<run>/eval_clients/round_XXXX/client_K/result.json`, next to the global model's
  `<run>/eval/round_XXXX/result.json`. `aggregate` writes `client_results.csv`: one row per round,
  client and task it holds, with the client's and the global model's success rates and
  `aggregation_change` (global minus client, in points; negative where averaging lost skill).
  `missing.txt` lists client models not evaluated yet.
- **Not part of the run's identity:** it can be switched on for a run already in progress (client
  models are saved from its next checkpoint round on), and off again.
- **Cost:** per eval round, 5 clients x the tasks each holds x `CLIENT_EVAL_EPISODES`. Each
  client holds 2 tasks under task-disjoint (100 episodes: as many as the global evaluation), 6
  under shared-core (3x) and all 10 under IID (5x). `CLIENT_EVAL_EPISODES` lowers it. Disk: about 0.16 GB per
  client per checkpoint round (8 GB per run at the defaults), in `<run>/train/client_checkpoints/`;
  delete that folder once `eval_clients/` is complete.

## Swapping parts between models

Which part of the model does precision depend on, and which part did federation damage?
`part_swap.py` mixes the trained weights of a centralized model (C), a federated model (F) and the
pretrained model (P), and measures each stage of the episode. It needs no training, only LIBERO
pick-and-place tasks (every task of Spatial and Object).

A model is named by the source of its four parts, in the order vision LoRA, language LoRA, expert
LoRA, projections: `CCFC` is the centralized model with the federated expert.

```bash
CK="--centralized CEN/pretrained_model --federated FED/pretrained_model"
SWAP="python $S/part_swap.py"
# 1. find the tasks where C clearly beats F, on starting states that the tests do not use
$SWAP run $CK --models screen --first-state 40 --n-episodes 10 --out outputs/part_swap/screen
# 2. the tests, on 2 or 3 of those tasks
$SWAP run $CK --models knockout addback grid --tasks 1 2 3 --n-episodes 20 --out outputs/part_swap/test
$SWAP report --out outputs/part_swap/test
```

- **Stages:** *reach* (a finger pad touches the target, or the gripper came within 8 cm of its
  centre), *grasp* (lifted 2 cm while the gripper touches it), *success* (LIBERO's own check), the
  final distance between target and destination, and *wrong object* (grasped the other bowl).
- **Paired:** episode k starts from the same state with the same sampling noise for every model.
- **Effects:** with all 16 mixes, `report` averages each part's effect over the 8 settings of the
  others, and gives the extra effect of each pair (`VxE`), with 95% intervals.
- **Trust repairs more than breaks.** Parts trained in different runs may not fit together, whatever
  federation did. A C part that improves F is evidence of damage in F's part; an F part that breaks C
  may only be a misfit.
- **Resuming:** rerun the same command. Two terminals can share an `--out` with different `--tasks`.

## Repairing one part at a time

Parts of two separately trained models may not fit together, so `part_swap.py` cannot always tell
which part federation damaged. `repair.py` starts from the federated model itself (F) and trains it
briefly on the pooled data with only some parts trainable. The run that closes most of the gap to the
centralized model (C) points to the part most worth fixing.

| Run | Trains |
|---|---|
| `all` | every part: what this much training can repair at most |
| `language`, `vision` | that LoRA |
| `expert_proj` | the expert LoRA and the projections |
| `lang_expert_proj` | everything but the vision LoRA |

```bash
# 1. on the training machine: five runs of 5,000 steps, resumable
python $S/repair.py train --start FED/pretrained_model
# 2. copy the two evaluated checkpoints of every run to the evaluation machine (about 1.7 GB)
tar cf repair.tar -C outputs repair/repair.json $(cd outputs && ls -d repair/*/train/checkpoints/00{1,5}000/pretrained_model)
tar xf repair.tar -C outputs
# 3. there: F, C, then every run at step 5,000 and step 1,000, on tasks 3, 4 and 8 (40 episodes each)
python $S/repair.py eval --federated FED/pretrained_model --centralized CEN/pretrained_model \
  --baselines outputs/part_swap/main --parallel
python $S/repair.py report --baselines outputs/part_swap/main
```

- **Comparable runs:** every run sees the same batches, steps and learning-rate schedule. The
  episodes, seed and batch size come from F's own `train_config.json`. After each run, `train`
  checks that the frozen parts are bit-identical to F.
- **Settings:** `--steps`, `--save-every`, `--lr`, `--batch-size` define the runs and are fixed by the
  first `train`; use another `--root` to try others. `--runs language vision` selects runs, for example
  to train on two GPUs at once.
- **Baselines:** `--baselines` is a `part_swap.py` output folder. `eval` reuses its F and C episodes
  and adds the missing ones.
- **Reading the report:** look at `all` first. If it does not improve F, the runs are too short (or
  the learning rate is wrong) and the others say nothing. Compare the rest with `all` and with each
  other at both steps. Differences below about 10 points are within the noise at 120 episodes. The
  parts also differ in size, so a small part that repairs much is stronger evidence than a large one.

## Task subsets

`TASKS` restricts a study to some tasks, for both arms, the partitions, the baseline and every
evaluation:

```bash
TASKS=libero_object_3 BENCHMARKS=libero_object python $S/study.py plan     # check first
TASKS=libero_object_3 BENCHMARKS=libero_object python $S/study.py run
TASKS="libero_object_3 libero_object_7" BENCHMARKS=libero_object python $S/study.py run
```

- **Task keys:** `libero_<suite>_<id>` with id 0-9 for LIBERO (`prep/<benchmark>/tasks.tsv` lists
  them with their instructions), the Meta-World names for MT10 (`reach-v3`). Spaces or commas
  separate them. A key that is not a task of `BENCHMARKS` is refused; a benchmark with none of its
  tasks in `TASKS` keeps all ten.
- **Its own study:** the subset is part of the study's name, so it never mixes with the full
  study: `studies/libobject-t3+7_smolvla_lora_.../`, `prep/libero_object-t3+7/`,
  `baselines/libobject-t3+7_smolvla/` (`mt10-reach+push` for Meta-World). Everything else works
  as above: resuming, `eval`, `status`, `aggregate` (the `task_set` column of `results.csv` is
  `t3+7` for these runs and `all` for full runs). Keep `TASKS` set for every command of the study,
  as with the other settings: `study.py` finds runs by their settings.
- **Partitions:** task-disjoint needs at least `NUM_CLIENTS` tasks, and shared-core more than 5.
  With fewer, Phase 1 splits the episodes IID instead (`fed-lora-iid-...`), and Phase 2 has
  nothing left to add. `plan` says which partitions are left out and why.
- **Training length:** `ROUNDS` and `LOCAL_STEPS` are not scaled down: one task (about 46
  episodes) gets the same number of steps as ten. Lower `ROUNDS` (a multiple of `SAVE_EVERY`) for
  a shorter run.

## Disk

Each checkpoint holds the adapters and the full-rank layers, about 0.16 GB. A centralized
checkpoint also carries its optimizer state, about 0.48 GB, but only the newest one keeps it. All
10 checkpoints of a run are kept, plus the federated run state (~0.16 GB). A run therefore needs
about 2 GB, and the 48 runs of both phases need about 100 GB.
