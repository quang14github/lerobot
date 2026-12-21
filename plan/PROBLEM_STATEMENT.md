# Problem statement (draft, 2026-12-21)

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
2. **About 3 hours on the CPU nodes, no training.** Run the saved client models of rounds 60 and 100 on their own
   two tasks (400 episodes) and compare them with the shared model of the same round, which pass 1 already
   evaluated on the same starting states. *This tells whether there is any lost skill for a private part to keep.*
3. **GPU, needs approval.** The short centralized run with early checkpoints. *This separates delay from damage.*

## When to stop or change direction

- **Clients are not better than the shared model on their own tasks:** a private specialist has nothing to
  keep. Drop it.
- **Same grasping at matched reach:** it is delay. Work on faster federated training, not on a specialist.
- **A better shared model (such as Co-VLA) closes the gap here too:** a specialist needs another reason to exist.

## Decisions for you

1. **[you] Which contribution?** *Understanding* (what averaging removes, when and why) or *method* (the
   specialist). My advice: understanding first. Each of A, B and C now has a close competitor, while the
   diagnosis (which stage averaging removes, and whether it is delay) still looks open. The method follows from it.
2. **[you] What should the result be?** One shared model for everyone, or a good model for each client? A specialist
   only helps the second.
3. **[you] Which model?** If π0.5 has no gap, the paper is about small models. That is a fair scope, but say so.

## Limits of this review

A quick search, not a full survey. I read the setup and results of the first two papers, and only abstracts and result
tables of the others in the first table. Papers in the second table come from your notes only. The numbers come from their web versions; check them in the PDFs before citing.
