# Archive

Code that the precision study (`plan/`) no longer uses. It was moved here on 2026-12-17 with `git mv`,
so `git log --follow` shows its history. Nothing outside this folder imports it. Paths mirror the
repository root.

| File | Why it is here |
|---|---|
| `examples/federated/vla_study/repair.py` | Finished experiment: 5,000 steps of pooled training on chosen parts did not improve the federated model. Results stay in `outputs/repair/`. Its `paired` comparison moved to `part_swap.py`. |
| `examples/federated/vla_study/throughput.py` | One-off report that sized the full study grid. |
| `tests/federated/test_repair.py` | Tests of `repair.py`: `python -m pytest archive/tests/federated/test_repair.py` |

The scripts still run from here. Below, `A=archive/examples/federated/vla_study`.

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
python $A/repair.py train --start FED/pretrained_model
# 2. copy the two evaluated checkpoints of every run to the evaluation machine (about 1.7 GB)
tar cf repair.tar -C outputs repair/repair.json $(cd outputs && ls -d repair/*/train/checkpoints/00{1,5}000/pretrained_model)
tar xf repair.tar -C outputs
# 3. there: F, C, then every run at step 5,000 and step 1,000, on tasks 3, 4 and 8 (40 episodes each)
python $A/repair.py eval --federated FED/pretrained_model --centralized CEN/pretrained_model \
  --baselines outputs/part_swap/main --parallel
python $A/repair.py report --baselines outputs/part_swap/main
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
