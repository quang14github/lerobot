# Problem statement (draft, 2026-12-21)

**Decided 2026-12-21: the first paper is about understanding, not about the specialist method.**

*Drafted by Claude for you to correct. Lines marked **[you]** are decisions only you can make.*

## The question

When robots with different tasks fine-tune one small vision-language-action model without sharing data,
the shared model ends up worse than one trained on all data. **Is it only behind, or does averaging remove
skills that the clients had just learned, and which ones?**

**Who has this problem [you]:** for example, labs or companies with a few robots each, small models that run on
the robot, and demonstrations they may not share. Is that who you mean, and is a gap of about 9 points
important to them?

## What we know from our own runs (LIBERO-Spatial, one seed)

- At the same training budget, federated succeeds in 365/500 = 73%, centralized in 410/500 = 82%. Reaching is
  equal; nearly all of the gap is in grasping (84% against 92%). See `results/delay_test.md`.
- Whether this is delay or damage is still open.

## What others have already shown

All are recent preprints except FedVLA (ICCV 2025). Success in %, federated averaging (FedAvg) against centralized.

| Paper | Setting | Result | What it means for us |
|---|---|---|---|
| [Co-VLA](https://arxiv.org/abs/2609.19923) | SmolVLA, LoRA rank 64, 10 clients with 1 task each | Spatial: FedAvg 61, **theirs 75**, centralized 76 | **Nearly our setting, and a better shared model closes the gap** |
| [Empirical study](https://arxiv.org/abs/2609.22973) | 3 models, 40 LIBERO tasks, 8 clients | SmolVLA 75 against 90 (with LoRA 55); π0.5 97.5 against 97 | **A private action head brings SmolVLA to 86**, but then no usable shared model is left. π0.5 has no gap |
| [Shared motor experience](https://arxiv.org/abs/2612.22644) | π0.5 and GR00T N1.7, LIBERO | 64 to 66 against about 93; theirs 91 to 95 | Disagrees with the row above on π0.5. The setups differ |
| [ForgeVLA](https://arxiv.org/abs/2605.07474) | 10 clients with 3 tasks each | Spatial 69 against 86, Goal 29 against 76 | Blames mixed-up vision-language features, not drifting clients |
| [FedVLA](https://arxiv.org/abs/2508.02190) | Mixture of experts | Comparable to centralized | The first federated VLA method |

**From your ICLR 2027 and NeurIPS 2026 reading lists.** Findings are quoted from your notes, not checked by me.
I read papers A, B and C as: A = a private specialist, B = critical moments, C = a skill library. Correct me if not.

| Paper | Finding | What it means for us |
|---|---|---|
| FedReCall | Client-specific LoRA directions are lost in averaging; they are stored and recalled | Closest to paper A's claim, outside robotics |
| [FedStabLoRA](https://openreview.net/forum?id=4oYHhkEtbA) | Federated LoRA provably converges more slowly, more so with larger adapters | Theory for **delay**. Predicts a smaller gap at a lower rank |
| PhaseLoRA; [PRISM: Precision Forcing](https://openreview.net/forum?id=HutWB3IC6c) | Treat grasping and other decisive moments specially; large gains, not federated | Paper B's idea exists in the centralized setting |
| [RoboFL](https://openreview.net/forum?id=TnEbK1fFpq); PRISM: Primitive Routing | Libraries of adapters with a router | Paper C's idea is partly taken. RoboFL is federated but does not measure precision |
| [Train Together or Merge Later?](https://openreview.net/forum?id=3lIZSoGERt) | Models fail to merge mainly when their action normalization and projections differ | Reconsider placing the specialist in the projections |
| SimVLA | Training settings can explain most of a gap | Match schedules (checked below) |

**Consequences**

- "FedAvg hurts small VLAs" and "keep part of the model private" are **not new**. A specialist must be compared
  with Co-VLA, a private action head and FedReCall.
- **What neither my search nor your lists show:** a test of delay against damage at matched progress, or of *which stage of the
  movement* is lost in the averaging step itself. The empirical study does report stages, but only for π0.5 on
  a simulated copy of its real robots, and at the end of training.
- What could still be new in a specialist: it is small, and the shared model stays complete and usable.

## Possible explanations, and what each predicts

| Explanation | Prediction | What we know so far |
|---|---|---|
| **1. Delay:** federated training makes slower progress | At the same reach, grasping is equal | F200 looks like centralized at 10% of the budget, but that is weak evidence |
| **2. Averaging removes skills:** clients pull in different directions | A client grasps better on its own tasks just before averaging than the shared model does just after | Unclear: client 4 on task 6, 45/50 against 39/50; client 3 on task 5, 4/50 against 6/50. The learning rate was near its minimum there |
| **3. LoRA error:** A and B are averaged separately | The error is large compared with the differences between clients | **Unlikely late in training:** 0.2% of the difference between clients 3 and 4. Earlier rounds not checked |

**Ruled out as simple causes** (checked in the code and in the laptop's copies of the final models): clients do not
normalize differently, since the shared model, clients 3 and 4 and the centralized model have identical action
and state statistics. The learning-rate schedules have the same shape and range. One difference remains: each
client restarts its optimizer every round, the centralized run never does.

## The smallest experiments, cheapest first

1. **Free, existing data.** (a) Success per task in pass 2: is the gap spread out, or in one or two tasks such as
   task 5 ("on the ramekin")? (b) Explanation 3 at all ten saved rounds.
2. **3 to 5 hours on the CPU nodes, no training: the client test.** Run the saved client models of rounds 60 and
   100 on their own two tasks (400 episodes) and compare them with the shared model of the same round, which pass 1
   already evaluated on the same starting states. Details below.
3. **GPU, needs approval.** The short centralized run with early checkpoints. *This separates delay from damage.*

### The client test, written down before any result

**Question.** On a client's own tasks, how much does its model lose at the moment it is averaged, and at which stage?

**Expectation.** The client is clearly better, mostly at grasping, because it has just practised only these two
tasks. Reaching should hardly change, because all clients share it. That is a guess, not a finding.

| Client minus shared, success on own tasks | Reading | What we do next |
|---|---|---|
| Whole 95% interval below +10 points | Averaging removes little | Clients learn too little per round. Drop the specialist, study the slow learning |
| Whole interval above 0, and not the case above | Averaging removes a skill | Look at which stage, then run the short centralized run (3 below) |
| Neither | Inconclusive | Extend to 50 episodes per task |

**What it cannot show.** A loss does not mean damage. If their updates are unrelated, averaging five clients keeps
roughly a fifth of what each one learned, and repeated every round that looks like *slow* learning too. So this
test locates the loss; only the centralized run separates delay from damage. With 20 episodes per task it is a
pilot, not a final number.

### The short centralized run, written down before any result

**Question.** When both models reach equally often, does the federated one still grasp and place worse?

**Run.** The first 25,000 steps of the centralized run again: same data, seed and settings, and the same
learning-rate schedule (stretched over 250,000 steps, then stopped early). It saves every 500 steps.

**Comparison.** Pass 1 has F60, F80 and F100 at 89%, 94% and 96% reach. For each, take the two neighbouring saved
centralized checkpoints between which reach first passes that level, evaluated on the same starting states. The
measure and the rule are the delay test's own: success given reach, "damage" if the whole 95% interval is below 0,
"delay" if it stays above -10 points, otherwise inconclusive. A round counts as damage or delay only if both
neighbours say so, and only once they are at most 1,000 steps apart. Grasp given reach is reported next to it. (`early_centralized.py report` applies this.)

| Result for F60, F80 and F100 | Reading | What we do next |
|---|---|---|
| Damage in all three | Federated is worse at the same stage | Client test to locate it, then a 400-round run and more seeds |
| Delay in all three | Federated is only behind | Study what makes it slow. The precision story does not hold |
| Mixed or inconclusive | 20 episodes per task are too few | 50 episodes per task on the matched checkpoints |

**Check first.** The new checkpoint 25,000 should score like the old one (148/200 in pass 1). If it does not, the
runs are not the same and the comparison is off.

**What it cannot show.** One seed per arm. Equal reach is not equal learning rate: the centralized run is still
warming up during its first 7,500 steps. And "damage" would not yet say that averaging is the cause.

### More training seeds (2000 and 3000), written down before any result

**Question.** Is the gap of 9 points between F200 and C250000 larger than the difference between training runs?

**Runs.** Both arms in full, with everything else as in seed 1000 (`plan/slurm/seeds.sbatch`). The split of tasks
over clients stays the same, so another split is *not* tested. About 105 GPU-hours per run, 420 for all four.

**Evaluation.** F200 and C250000 of every seed, 50 episodes per task, same starting states. Report each seed's gap.
If all three gaps have the same sign and similar size, the gap is not one lucky run. With three seeds this is
still weak evidence about the average gap, so give the three numbers, not only their mean.

## When to stop or change direction

- **Clients are not better than the shared model on their own tasks:** a private specialist has nothing to
  keep. Drop it.
- **Same grasping at matched reach:** it is delay. Work on faster federated training, not on a specialist.
- **A better shared model (such as Co-VLA) closes the gap here too:** a specialist needs another reason to exist.

## Decisions for you

1. **Which contribution? Decided: understanding first.** Each of A, B and C has a close competitor, while the
   diagnosis (which stage averaging removes, and whether it is delay) still looks open.
2. **[you] What should the result be?** One shared model for everyone, or a good model for each client? A specialist
   only helps the second.
3. **[you] Which model?** If π0.5 has no gap, the paper is about small models. That is a fair scope, but say so.

### Decided about logging (2026-12-22)

- **Velocity spikes at contact and fixed-horizon success: dropped.** They are not logged and will not be added.
  The reading lists suggested them against simulator artefacts and against stop-at-success evaluation.
- **Critical-interval annotations: wait until the next phase.** They need the training demonstrations, which
  are on Boole (35 GB with images) and not on the laptop.
- Already logged for every episode: gripper events, lift height, and contact (`episode_log.py`).

## Limits of this review

A quick search, not a full survey. I read the setup and results of the first two papers, and only abstracts and result
tables of the others in the first table. Papers in the second table come from your notes only. The numbers come from their web versions; check them in the PDFs before citing.
