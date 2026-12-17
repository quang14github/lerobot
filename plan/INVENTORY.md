# Phase A inventory

Written 2026-12-17 on branch `plan/precision-study` (created from `federated-smolvla-lora` at
611b4c5b).

**Corrected later the same day.** The first version had these errors:
- Section 6 said `part_swap.py` measures its final distance differently from LIBERO. It does not.
- Section 6 gave LIBERO's height condition the wrong way round.
- Section 3.1 said the repair runs had only checkpoints 1,000 and 2,000 here. All five are here.
- Section 5 counted 16 versions of `noniid.sh`. There are 15.

Added: the tasks each client holds (3.1), where the 3 cm rule applies (6), and evidence that a 3 cm
reach threshold is too strict (6).

## 0. Read this first: what I could not check

- **Boole is not reachable from this machine.** Claude Code runs on the WSL laptop. The laptop has no
  SSH configuration for Boole, and `boole.cloudcix.com` does not resolve here. Boole accepts SSH only
  from HEAnet and CloudCIX addresses. So I could not list any run directory on Boole, and I cannot
  submit Slurm jobs. Section 3 uses the laptop's copies and the paths written inside their saved
  configs. Section 3.3 has a read-only command that fills in the rest when run on Boole.
- **No run is called `federated_200rounds_seed1000`.** The study tooling names runs
  `<study>/<run>`. The run that matches the description (LIBERO-Spatial, 200 rounds, seed 1000) is
  `outputs/vla_study/studies/libspatial_smolvla_lora_taskdisjoint_5c_r200_ls250_bs64_uni_clients/fed-lora-taskdisjoint-s1000-p1`
  on Boole. You confirmed this on 2026-12-17.
- **Slurm.** On 2026-11-08 you had the Slurm tooling removed from this branch ("I want the code to be
  universal"). Since then you have run the study in a terminal inside an interactive allocation on
  gpu0. The plan now asks for batch jobs. My suggestion: keep every tool a plain terminal command, and
  add thin `sbatch` wrappers under `plan/slurm/` that call those commands. Either way, you will need
  to run `sbatch` on Boole yourself.

## 1. Repository map

### Top level

| Path | What it is |
|---|---|
| `src/lerobot/` | the library: policies, datasets, envs, training scripts, and `federated/` |
| `examples/` | upstream tutorials, plus `examples/federated/vla_study/` (this study) |
| `tests/` | pytest suite; `tests/federated/` covers the federated code and the study tools |
| `docs/source/` | upstream HF docs; `federated_training.mdx` documents `lerobot-fl-train` |
| `benchmarks/` | upstream `benchmarks.yaml` only |
| `docker/` | upstream Dockerfiles |
| `scripts/ci/` | upstream CI helpers |
| `utils/` | upstream docstring and doctest checkers |
| `media/` | README images |
| `outputs/` | **git-ignored.** Local run outputs and copied checkpoints (section 3.1) |
| root files | `pyproject.toml`, `uv.lock`, `Makefile`, `setup.py`, `conftest.py`, README / CONTRIBUTING / AGENT_GUIDE / AGENTS / CLAUDE / AI_POLICY / SECURITY / CODE_OF_CONDUCT, LICENSE, MANIFEST.in |
| `__pycache__/` (root) | stray bytecode cache, not tracked |

`examples/` also holds upstream folders that this study does not use: `backward_compatibility`,
`dataset`, `flux3`, `isaac_teleop_to_so101`, `lekiwi`, `notebooks`, `omx`, `phone_to_so100`,
`port_datasets`, `remote_inference`, `rtc`, `so100_to_so100_EE`, `training`, `tutorial`.

### `src/lerobot/federated/`

| File | What it does |
|---|---|
| `__init__.py` | re-exports the aggregation, config and partition API |
| `config.py` | `FederatedTrainPipelineConfig`: `TrainPipelineConfig` plus `--fl.*`, `--partition.*`, `--server.*`, and their validation |
| `aggregate.py` | exchange of trainable tensors only; FedAvg, FedAvgM, FedAdam; FedProx term; weighted mean |
| `partition.py` | splits episodes across clients (uniform, iid, dirichlet, task, shared_core, explicit), with an exact-cover check |
| `run_state.py` | resumable run state (weights, round, LR, RNGs, data positions) and clean stop on Ctrl-C/SIGTERM |
| `tasks.py` | benchmark task keys and their episodes; Meta-World `push-v3` resolved by per-frame `task_id` |
| `vla_study.py` | the study's policy definition: `--policy.path=lerobot/smolvla_base`, LoRA r64/α128 targets, full-rank projections, stretched LR schedule |

### `src/lerobot/scripts/`, used by the study

| File | What it does |
|---|---|
| `lerobot_fl_train.py` | federated trainer (`lerobot-fl-train`). It simulates every client in one process and can save client models before aggregation |
| `lerobot_train.py` | centralized trainer. Branch additions: checkpoint-and-exit on a signal, `--prune_checkpoints` |
| `lerobot_eval.py` | upstream evaluation; `eval_run.py` calls its `eval_policy_all` |

### `examples/federated/`

There is no shell script here any more. `noniid.sh` and the other old study scripts were removed in
f70a96c6 (2026-11-08). The folder holds only `vla_study/`:

| File | What it does |
|---|---|
| `README.md` | the study's procedure |
| `REPORT.md` | decisions, settings, throughput and open issues |
| `grid.py` | settings (environment variables), run names, and the exact trainer command of each run |
| `study.py` | the commands: `prepare`, `prefetch`, `smoke`, `bench-workers`, `bench-eval`, `plan`, `run`, `eval`, `baseline`, `status`, `aggregate` |
| `eval_run.py` | evaluates one checkpoint, writes `result.json` and `eval_info.json` |
| `collect_results.py` | gathers every `result.json` into `results.csv` and `client_results.csv` |
| `throughput.py` | turns bench and smoke outputs into a GPU-hours report |
| `part_swap.py` | swaps vision, language, expert and projection parts between C, F and P. Records per-episode stages to JSONL |
| `repair.py` | retrains chosen parts of F on pooled data, then evaluates and reports |

## 2. Training entry points and arguments

Both arms are launched by `study.py run`, which builds commands in `grid.py`:

| Arm | Command built | Function |
|---|---|---|
| federated | `python -m lerobot.scripts.lerobot_fl_train …` | `grid.federated_command` |
| centralized | `python -m lerobot.scripts.lerobot_train …` | `grid.centralized_command` |
| untrained baseline | the federated command with `--fl.rounds=0 --fl.save_initial_checkpoint=true` | `grid.baseline_command` |
| local (one client alone) | **none.** The current tooling has no local arm (`noniid.sh` had one) | — |

Where each setting comes from (variables are environment variables read by `grid.py`):

| Setting | Federated | Centralized |
|---|---|---|
| rounds | `ROUNDS` (200) → `--fl.rounds` | `--steps = ROUNDS × LOCAL_STEPS × NUM_CLIENTS` (250,000) |
| local steps | `LOCAL_STEPS` (250) → `--fl.local_steps` | — |
| clients | `NUM_CLIENTS` (5) → `--partition.num_clients`; strategy `task` | pooled data |
| checkpoints | `SAVE_EVERY` (20) → `--fl.save_freq_rounds` | `--save_freq = SAVE_EVERY × LOCAL_STEPS × NUM_CLIENTS` (25,000) |
| batch size | `BATCH_SIZE` (64) → `--batch_size` | same |
| client weighting | `CLIENT_WEIGHTING` (`uniform`) → `--fl.client_weighting` | — |
| client optimizer | `CLIENT_OPT_STATE` (`reset`) → `--fl.reset_optimizer_each_round` | — |
| seed | `SEEDS` (1000 2000 3000) → `--seed`; `PARTITION_SEEDS` (1 2 3) → `--partition.seed` | `--seed` |
| LoRA | `vla_study.peft_args()`: r 64, α 128, fixed targets, 5 full-rank projections | same |
| model | `vla_study.policy_args()`: `--policy.path=lerobot/smolvla_base` | same |
| LR schedule | warmup 6 rounds, decay over 200 rounds | warmup 7,500, decay over 250,000 steps |
| client models | `CLIENT_EVAL=save` or `1` → `--fl.save_client_models=true` | — |
| task subset | `TASKS` | `TASKS` |

## 3. Existing runs

### 3.1 On this laptop (`outputs/`, git-ignored)

All of these come from Boole. The `train_config.json` inside each one gives its Boole path.

| Local folder | Boole run (`outputs/vla_study/studies/…`) | Arm | Suite / tasks | Rounds × local steps, seed | Round of this copy | `pretrained_path` | adapter md5 |
|---|---|---|---|---|---|---|---|
| `models/libspatial_fed_s1000` (F) | `libspatial_smolvla_lora_taskdisjoint_5c_r200_ls250_bs64_uni_clients/fed-lora-taskdisjoint-s1000-p1` | federated, task-disjoint, uniform, partition seed 1 | LIBERO-Spatial, all 10 (432 episodes) | 200 × 250, seed 1000 | **not recorded** (assumed 200) | `lerobot/smolvla_base` | dd0237ff… |
| `models/libspatial_fed_s1000_client3` | same run, client 3 | client model before aggregation | holds Spatial tasks 5 and 9 | same | **not recorded** | `lerobot/smolvla_base` | c52dcb21… |
| `models/libspatial_fed_s1000_client4` | same run, client 4 | client model before aggregation | holds Spatial tasks 3 and 6 | same | **not recorded** | `lerobot/smolvla_base` | c8159382… |
| `models/libspatial_cen_s1000` (C) | `libspatial_smolvla_lora_pooled_r200x250x5_bs64/cen-lora-s1000` | centralized | LIBERO-Spatial, all 10 (432 episodes) | 250,000 steps, seed 1000 | **not recorded**; your "lastcp" archive, assumed 250,000 | `lerobot/smolvla_base` | c6d434b0… |
| (archive only) `Downloads/libspatial-t5_…_pooled_r100x50x5_bs64_cen-lora-s1000.tar.gz` | `libspatial-t5_smolvla_lora_pooled_r100x50x5_bs64/cen-lora-s1000` | centralized, task 5 only | LIBERO-Spatial task 5 (39 episodes) | 25,000 steps, seed 1000 | not recorded | `lerobot/smolvla_base` | — |
| `repair/{all,language,vision,expert_proj,lang_expert_proj}` | (trained from F) | F + 5,000 pooled steps on some parts | LIBERO-Spatial | checkpoints 1,000 to 5,000, every 1,000; since the cleanup only in `Downloads/repair.zip` | — | — | — |
| `part_swap/{screen,main}` | (evaluations only) | — | Spatial tasks 3, 4, 8 | — | — | — | — |
| `vla_study/smoke/*` | (smoke tests, batch 8, 2–4 rounds) | both arms | LIBERO-Object, MT10 `reach-v3` | — | — | — | — |

The local folders under `models/` hold only `pretrained_model/` (adapters, projections and
normalizer statistics). None holds a round number, `rounds.csv`, or the partition manifest.

I recomputed the partition with the study's code, from the saved settings (partition seed 1). It
covers the same 432 episodes as the saved config. The run's own `manifest.json` on Boole was not read.

| Client | Spatial tasks | Episodes |
|---|---|---|
| 0 | 4, 8 | 89 |
| 1 | 0, 7 | 80 |
| 2 | 1, 2 | 91 |
| 3 | 5, 9 | 83 |
| 4 | 3, 6 | 89 |

The federated `train_config.json` has
`save_client_models: true` and `save_freq_rounds: 20`. On Boole, client models should therefore
exist for clients 0–4 at rounds 20, 40, …, 200, under
`<run>/train/client_checkpoints/<round>/client_<id>/`. **Not verified.**

The failed November federated run (its `.tar.gz` is no longer in Downloads) must not be used. That
is your instruction from 2026-12-15.

### 3.2 On Boole (from saved configs; not listed)

| Run | Checkpoints expected | Per-client models expected |
|---|---|---|
| `…_uni_clients/fed-lora-taskdisjoint-s1000-p1` | `train/checkpoints/000020` … `000200` (10) | rounds 20–200, all 5 clients |
| `…_pooled_r200x250x5_bs64/cen-lora-s1000` | `train/checkpoints/025000` … `250000` (10); `--prune_checkpoints` drops only `training_state/` from older ones, and keeps the weights | — (not federated) |
| `libspatial-t5_…/cen-lora-s1000` | every 5,000 steps to 25,000 | — |
| Object (gpu0) and other runs from `~/vla_env.sh` | unknown | unknown |

### 3.3 Filling this in on Boole

`plan/list_runs.py` lists every run under an outputs folder: settings, checkpoints, client models,
which tasks each client holds, and evaluations. It also finds which round or step the laptop's copies
come from. It only reads. The smoke job (`plan/slurm/smoke.sbatch`) runs it and writes
`outputs/precision_study/smoke_<job id>/runs.md`. (This replaces a shell one-liner that was never
tested.)

## 4. Matching centralized run

**It exists by configuration.** `libspatial_smolvla_lora_pooled_r200x250x5_bs64/cen-lora-s1000`
matches the federated run on:

- suite and data: the same 432 LIBERO-Spatial episodes;
- seed 1000;
- total budget: 200 × 250 × 5 = 250,000 optimizer steps at batch 64;
- LoRA and model: identical, via the same `vla_study` functions;
- LR schedule: stretched so that each 20-round point sits at the same place on both schedules;
- checkpoints: `save_freq` 25,000 = 20 rounds × 250 × 5, so one per 20-round equivalent.

**What is missing or unverified:**

1. That all 10 centralized checkpoints still exist on Boole. The laptop has only the last one.
2. Which step the laptop's C copy is. The files do not record it.
3. Evaluations of the intermediate checkpoints of either run. None are on the laptop. Run
   `study.py status` on Boole to see whether any exist there.

One difference by design: the centralized arm keeps its AdamW state, while federated clients reset
theirs every round (REPORT.md, issue 4).

**Update 2026-12-17, from `list_runs.py` on Boole:**

- Federated run: all 10 checkpoints (rounds 20 to 200) are there, each with its 5 client models.
- Centralized run: the folder above is not on Boole. The one there is
  `libspatial_smolvla_lora_pooled_r200x250x5_bs64_clients/cen-lora-s1000`, with 7 of 10 checkpoints
  (25,000 to 175,000) and not complete. Same data, seed, batch size and planned steps.
- So the laptop's C copy comes from a run that is not on Boole, or no longer is.
- No evaluation of either run is listed there.

## 5. Older runs from `noniid.sh`

`noniid.sh` never went through `vla_study.py`. In every one of its 15 committed versions
(e77c007a, 2026-08-21, to 981e6e33, 2026-11-08), it passed its own `POLICY_ARGS`:

```
--policy.type=smolvla --policy.load_vlm_weights=true --policy.push_to_hub=false
```

It never passed `--policy.path`, and the string `smolvla_base` never appears in its history.
`train_expert_only` was left at its default (true). So every `noniid.sh` run trained **an action
expert from scratch** on a frozen VLM. This covers the 53 W&B runs in `qduongminh3tcd/fedvla`, which
REPORT.md describes as "SmolVLA expert-only".

**Not confirmed from a saved config.** No `noniid.sh` output is on the laptop. To confirm on Boole,
read `pretrained_path` in any `outputs/trains/*/checkpoints/last/pretrained_model/train_config.json`.
It should be `null`.

| Run family | Entry | Verdict |
|---|---|---|
| `noniid.sh` runs (Aug–Nov 2026, `outputs/trains`, W&B `fedvla`) | `POLICY_ARGS` directly | **expert from scratch** (from the code; saved config not read) |
| `study.py` / `vla_study` runs (Nov–Dec 2026, `outputs/vla_study`) | `vla_study.policy_args()` | **pretrained expert** (confirmed in 5 saved configs, section 3.1) |

## 6. Evaluation code

- **Script:** `examples/federated/vla_study/eval_run.py`, called by `study.py run` and `study.py eval`
  for every checkpoint. It wraps `lerobot.scripts.lerobot_eval.eval_policy_all` with batch size 1,
  seed 1000, `n_action_steps=10`, float32, one task at a time. LIBERO-Spatial episodes stop at 280
  steps.
- **What it records:** `result.json` has the success rate and episode count per task, the protocol,
  and timing. `eval_info.json` has, per task, lists of `successes`, `sum_rewards` and `max_rewards`,
  one entry per episode, plus video paths when videos are rendered. There is nothing else per episode:
  no positions, distances, gripper events or episode lengths.
- **Fixed initial states: yes.** `LiberoEnvConfig.init_states=True` is the default.
  `sim/integrations/libero.py` makes episode k of a task start from that task's fixed initial state
  k (`init_state_id = episode_index`, stride 1 with one environment). Each task has 50 stored states,
  so up to 50 episodes per task are distinct. Higher indices wrap around (`% len`).
- **Initial-state index recorded? Not explicitly.** It is implied only by the episode's position in
  the `successes` list. The per-episode seed is not written either.
- **Existing per-episode logging to reuse in Phase C:** `part_swap.py` (`StageRecorder`) already
  writes one JSON line per episode, keyed by initial state. Fields: reach, grasp, their steps,
  minimum gripper–object distance, maximum lift, final distance, wrong object, steps. Phase C should
  extend this recorder. What it lacks or does differently:
  1. Its reach threshold is 8 cm (or finger contact), against 3 cm in the plan. **3 cm does not work
     for the bowl.** The distance is measured to the bowl's centre, but the bowl is grasped by its rim,
     about 6 cm away. In `outputs/part_swap/main` (tasks 3, 4, 8), the gripper came within 3 cm in only
     3 of 193 successful episodes (C 3/106, F 0/87). The medians were 5.0 and 5.2 cm, the maxima 6.7
     and 6.6 cm. The delay test matches models on reach success, so this threshold has to be settled first.
  2. It has no gripper open/close events, no loss of finger contact, no vertical offset, no final
     contact or "on top" result, and no timeout flag.
- **Its final distance is the one LIBERO checks.** For object targets, both use the horizontal
  distance between body origins. LIBERO's `On(object, target)` then requires
  `z_target ≤ z_object`, contact, and a distance below 0.03 m.
- **The 3 cm rule does not apply to every suite.** It applies only when the target is an object:

| Suite | Goals under the 3 cm rule | Other goals |
|---|---|---|
| LIBERO-Spatial | 10 of 10 (`On(akita_black_bowl_1, plate_1)`) | — |
| LIBERO-Object | 0 of 10 | 10 × `In(…, basket_1_contain_region)`: the object's origin inside a box |
| LIBERO-Goal | 2 of 10 (bowl on plate, cream cheese on bowl) | 6 placements on or in a region, 1 `Open`, 1 `Turnon` |

  So the tolerance curve at 1, 2, 3 and 5 cm is defined for Spatial, but needs another definition for
  Object and most of Goal. This also matters for claim 4 (how general the result is).

## 7. Things that affect the next phases

1. **Evaluation speed and the 8 GPU-hour limit.** On gpu0, LIBERO renders through Mesa's software
   EGL (device 2) at about 40 episodes per hour. Delay-test pass 1 is 2 runs × 10 checkpoints ×
   10 tasks × 20 episodes = 4,000 episodes: about 100 GPU-hours on gpu0. At the laptop's measured rate
   of 140 per hour it is about 29 hours. On the Jetson (about 290 per hour) it is about 14 hours.
   Pass 2 adds 3 × 500 = 1,500 episodes. This needs your approval in Phase D, and possibly a decision
   about where to evaluate.
2. **Client models before aggregation are already supported** (`--fl.save_client_models`). They are
   saved at every checkpoint round (20, 40, …, 200), which includes the 20/100/200 that Phase E2
   asks for. They cost about 8 GB per run. The federated run above was started with it on.
3. **Known confound** (from the part-swap work): C's LoRA moved 2–3 times further from the pretrained
   model than F's. The delay test is the right way to separate "less trained" from "damaged".
4. **Headline numbers.** The plan quotes 67% (federated) against 80% (centralized). The laptop
   screen gave F 66/100 against C 85/100 (Spatial, states 40–49). In the repair baselines, tasks 3,
   4 and 8 over states 0–39 gave F 87/120 against C 106/120. I have not seen the source of the
   67/80 numbers.
5. **The renderer changes outcomes.** On this laptop I ran the same six episodes (federated checkpoint,
   Spatial task 6, states 0-5) twice with GPU rendering and twice with CPU rendering (Mesa llvmpipe).
   Repeats were identical, but state 1 failed on the GPU and succeeded on the CPU. So paired comparisons
   are only valid when every model is evaluated on the same machine with the same renderer. Phase C
   must compare old and new evaluations that way, and Phase D must not split its checkpoints across
   machines. Results are in `outputs/precision_study/render_check/`.
