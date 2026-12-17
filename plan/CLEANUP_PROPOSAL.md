# Phase B cleanup proposal

Written 2026-12-17 on `plan/precision-study`. **Carried out the same day, with these decisions:**

- **Archived:** `throughput.py` and `repair.py`, with two of the three `repair.py` tests. They still run from
  `archive/`; see [archive/README.md](../archive/README.md).
- **Kept from `repair.py`:** the paired comparison `paired`, with its test. It is now in `part_swap.py`,
  because Phase D needs it.
- **Left in place:** the 11 upstream example folders and `part_swap.py`.
- **`outputs/` on this laptop:** cleaned at your request.
  - Removed: `repair.zip` and the repair checkpoints (both are in `Downloads/repair.zip`, checked file
    by file), and the weights and resume state of the old smoke tests.
  - Kept: all of `models/` and `part_swap/`, the repair evaluations, logs and report, and the smoke
    tests' summaries, logs and evaluations.
- **Smoke test, run on this laptop (not on Boole, not through Slurm):** passed. It trained 2 federated
  rounds of 3 steps at batch 4. All 592 trainable tensors got a gradient. The global and client models
  were evaluated. Two evaluation episodes of the federated checkpoint on Spatial task 6 gave the same
  outcomes as the earlier evaluation (success, failure). Logs are in
  `outputs/precision_study/smoke_phase_b/`.

The rest of this file is the proposal as it was before those decisions. It still lists `repair.py`
under Keep.

## Summary

| Class | What | Tracked files |
|---|---|---|
| **Archive** | `examples/federated/vla_study/throughput.py` | 1 |
| **Unsure** (your call) | 11 upstream example folders that nothing in the code or tests uses | 50 |
| **Keep** | everything else | the rest of 1,421 |

The list is short because the cleanup was mostly done already. The old study scripts (`noniid.sh`,
`eval_archive.sh`, `eval_queue.sh`, `gather_evals.py`, `pretrain_then_federate.sh`,
`push_archives.sh`) were removed in f70a96c6 on 2026-11-08, and git history still has them. What is
left is the current study plus upstream LeRobot.

**My recommendation:** archive `throughput.py` and leave the upstream folders alone.

## Archive

| File | Why | What moving it involves |
|---|---|---|
| `examples/federated/vla_study/throughput.py` | A one-off report that sized the full grid (24 runs per phase). The precision plan does not use that grid. | Nothing imports it and no test covers it. I would remove its mentions from `README.md`, `REPORT.md` and a comment in `grid.py`. `study.py bench-workers` and `bench-eval` keep working. The archived copy would need its import path changed to run again, because it imports `grid.py` from its own folder. |

## Unsure: upstream example folders

These are not needed for the plan. They are also not old experiments of yours: they come from
upstream LeRobot, and this fork never changed them.

| Folder | Files | Docs pages that link to it |
|---|---|---|
| `examples/backward_compatibility` | 1 | 1 |
| `examples/isaac_teleop_to_so101` | 14 | 1 |
| `examples/lekiwi` | 5 | 1 |
| `examples/notebooks` | 1 | 2 |
| `examples/omx` | 3 | 0 |
| `examples/phone_to_so100` | 5 | 2 |
| `examples/port_datasets` | 5 | 1 |
| `examples/rtc` | 1 | 1 |
| `examples/so100_to_so100_EE` | 5 | 2 |
| `examples/training` | 2 | 0 |
| `examples/tutorial` | 8 | 0 |

- **For moving them:** a shorter `examples/` folder.
- **Against:** the links in the docs break, and later merges from upstream that touch these files
  become harder. You last synced with upstream on 2026-11-08.
- No test, `src/` file or CI file mentions them, so moving them should not break the code.

## Keep

### The study (files this fork added)

| Path | Needed for |
|---|---|
| `src/lerobot/federated/` (7 files) | federated logic, partitions, the LoRA and model definition |
| `src/lerobot/scripts/lerobot_fl_train.py` | federated training, saving client models (Phase E2) |
| `vla_study/grid.py`, `study.py` | launching both arms, resuming, smoke tests |
| `vla_study/eval_run.py` | evaluation |
| `vla_study/collect_results.py` | `study.py aggregate` imports it |
| `vla_study/part_swap.py` | its per-episode recorder is the base for Phase C; Stage 2 needs its part swaps |
| `vla_study/repair.py` | see below |
| `vla_study/README.md`, `REPORT.md` | procedure, and the record of decisions |
| `tests/federated/` (12 files), `tests/datasets/test_partial_cache_load.py` | tests of the above |
| `docs/source/federated_training.mdx` | documents the trainer |
| `plan/` | this plan |

**`repair.py` was the closest call.** Its experiment is finished. I would still keep it, because:
- `freeze_other_parts` trains only chosen parts of the model, which is what the Stage 3 specialist needs;
- `paired` does the paired comparison on shared starting states that Phase D asks for;
- three tests in `test_vla_study_tools.py` cover it.

### Upstream files this fork changed

`pyproject.toml`, `docs/source/_toctree.yml`, `src/lerobot/common/train_utils.py`,
`src/lerobot/configs/train.py`, `src/lerobot/datasets/dataset_reader.py`,
`src/lerobot/scripts/lerobot_train.py`.

### Upstream files left as they are

| Path | Why |
|---|---|
| the rest of `src/lerobot/` | See the next section. |
| the rest of `tests/` | They test the code that stays. |
| `examples/flux3`, `examples/remote_inference` | Upstream tests load files from them. |
| `examples/dataset` | Files in `src/` refer to it. |
| `docs/`, `docs-requirements.txt` | Upstream documentation. |
| `docker/`, `benchmarks/`, `scripts/ci/`, `.github/` | CI workflows use them. |
| `utils/` | `Makefile` checks use it. |
| `media/` | README images. |
| root files: `uv.lock`, `setup.py`, `conftest.py`, `Makefile`, `MANIFEST.in`, `LICENSE`, the `.md` files, dotfiles | Packaging, tests and project rules. |

### Why unused policies and robots have to stay

It is tempting to archive the roughly 30 policies this study does not use. That would break training.
I imported the two trainers, the evaluator and SmolVLA, then listed what was loaded. The list
includes modules from nearly every policy folder (`groot`, `wall_x`, `lawam`, …), and from `rewards`,
`robots`, `motors` and `teleoperators`.

A few packages were not loaded: `annotations`, `cameras`, `data_processing`, `inference`, `model`,
`remote_inference`, `rl`, `rollout`, `templates`. I would keep them too. They have upstream tests or
command-line entry points, and moving them gains nothing for this study.

## Not touched

- **`outputs/` on this laptop:** git-ignored, so `git mv` does not apply. `outputs/repair.zip` (4.5 GB)
  looks like the archive that `outputs/repair/` (5.0 GB) was unpacked from. I did not compare them.
- **Run outputs and checkpoints on Boole.**
- **`src/lerobot/async_inference/`, `tests/async_inference/`:** untracked folders that hold only
  Python cache files. Upstream's removed package left them behind. They are harmless.

## After you approve

1. `git mv` the approved items into `archive/`, keeping their paths
   (`archive/examples/federated/vla_study/throughput.py`), in one labelled commit.
2. Check that nothing under Keep imports an archived file, and rerun `tests/federated`. Before any
   move, on this laptop, all 140 tests pass.
3. Write the smoke test as a Slurm script: one federated round with tiny settings, plus 2 evaluation
   episodes of one existing checkpoint. **I cannot submit it, because this laptop cannot reach
   Boole.** You would run `sbatch` there and send me the log. I can run the same smoke test on this
   laptop first.
