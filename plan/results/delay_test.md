# Delay test

F is federated (number: round), C centralized (number: step; 1,250 steps = 1 round). Rates are counts, percentages and 95% Wilson intervals. Differences are F minus C on shared starting states, with 95% bootstrap intervals.

Source: `delay_test.py report` on Boole, 4,000 episodes in pass 1 and 1,500 in pass 2. The tables are its output,
unchanged; the verdict is written by hand. The plot is on Boole, in `plan/results/`. Pass 2 used C25000 (closest
success) and C250000 (same budget) instead of the two checkpoints that the reach rule picked from a ten-way tie.

## Verdict

**Inconclusive by the planned test, leaning towards delay.** At the same training budget the federated model
is clearly worse: 365/500 = 73% [69, 77] against 410/500 = 82% [78, 85], a difference of -9.0 ± 4.1 points
(p = 2.3e-05). Nearly all of it is grasping: 84% against 92% given reach, -8 points [-12, -5]. Against the
centralized checkpoint after 25,000 steps, a tenth of the budget, no difference is clear on any measure:
success -3.2 ± 4.3 points, grasp given reach -3 [-6, +1], median distance +0.14 cm [-0.08, +0.32]. So the
federated point lies at the start of the centralized curve and not below all of it, which is what delay
predicts. It is not proof, because the plan's test needs checkpoints matched on reach, and every centralized
checkpoint already reaches in about 100%. The rule fixed in advance therefore says "delay" against C25000 and
"damage" against C250000, and reach gives no reason to prefer one of them.

### What limits this conclusion

1. **The part of the centralized curve that matters was not saved.** The federated checkpoints whose reach is
   not yet near 100% (F20 to F100: 64% to 96%) have no centralized counterpart: C25000 is already past that.
2. **C25000 was chosen after seeing pass 1**, because its success was closest to F200's. Matching success also
   makes the stages similar, so the agreement is weaker evidence than a match on reach would have been.
3. **Pass 2 repeats pass 1's starting states 0-19 with the same noise.** On the new states 20-49 alone the
   picture is the same: F200 221/300 = 74%, C25000 233/300 = 78%, C250000 248/300 = 83%.
4. **"A tenth of the budget" counts all clients' steps.** One after another, F200 is 200 x 250 = 50,000 steps
   deep. Its closest centralized checkpoint by that count is C50000 (pass 1: -6.0 ± 6.7 points). Federated is
   slower by that count too: F100, 25,000 steps deep, succeeds in 30%, C25000 in 74%.
5. **Both learning rates end at their minimum.** That can explain why the federated curve flattens (64%, 70%,
   72% at F160, F180, F200), and it means that adding rounds to this run would not show whether the gap closes.
6. **One training seed per arm.** The intervals cover the episodes, not differences between training runs.
7. **Distances describe the moment LIBERO accepted a success**, with the bowl often still held.

### Manual check of the labels

30 pass 2 videos (16 of F200, 14 of C250000; 15 successes, 15 failures) were labelled by hand: `manual_check.csv`.
All 30 automatic labels agree, 100% [89, 100]; among the 15 failures, 15/15 [80, 100].

- Three hand labels described several failures in a row (episodes 5, 14, 15). By the rule "first failure in
  time" they count as their first one; the original words are in the `notes` column. Episode 5, "struggle to
  grasp then placed off target", was read as "missed grasp".
- Only "missed grasp" (9) and "placed off target" (6) occurred. The other labels are untested.
- The sheet showed the automatic label next to the empty column, so the hand labels may not be independent.
- In this sample 7 of 8 federated failures start with a missed grasp, against 2 of 7 centralized ones. That
  fits the grasping gap above, but it is a small sample; the counts over all episodes are not in here yet.

### What would decide it

Centralized checkpoints from the first 25,000 steps (same seed and schedule), evaluated like pass 1. Then
F20 to F100 can be compared at matched reach, as planned: the same precision means delay, lower means damage.

## Pass 1

`outputs/precision_study/delay_test/pass1`

### Stages

| checkpoint | reach | grasp given reach | place given carry | success given place | success given reach | success |
|---|---|---|---|---|---|---|
| F20 | 127/200 = 64% [57, 70] | 33/127 = 26% [19, 34] | 29/29 = 100% [88, 100] | 13/29 = 45% [28, 62] | 13/127 = 10% [6, 17] | 13/200 = 6% [4, 11] |
| C25000 | 200/200 = 100% [98, 100] | 170/200 = 85% [79, 89] | 167/169 = 99% [96, 100] | 148/167 = 89% [83, 93] | 148/200 = 74% [68, 80] | 148/200 = 74% [68, 80] |
| F40 | 164/200 = 82% [76, 87] | 55/164 = 34% [27, 41] | 46/46 = 100% [92, 100] | 17/46 = 37% [25, 51] | 17/164 = 10% [7, 16] | 17/200 = 8% [5, 13] |
| C50000 | 200/200 = 100% [98, 100] | 176/200 = 88% [83, 92] | 171/171 = 100% [98, 100] | 156/171 = 91% [86, 95] | 156/200 = 78% [72, 83] | 156/200 = 78% [72, 83] |
| F60 | 178/200 = 89% [84, 93] | 83/178 = 47% [39, 54] | 74/75 = 99% [93, 100] | 29/74 = 39% [29, 51] | 29/178 = 16% [12, 22] | 29/200 = 14% [10, 20] |
| C75000 | 200/200 = 100% [98, 100] | 180/200 = 90% [85, 93] | 178/178 = 100% [98, 100] | 163/178 = 92% [87, 95] | 163/200 = 82% [76, 86] | 163/200 = 82% [76, 86] |
| F80 | 189/200 = 94% [90, 97] | 99/189 = 52% [45, 59] | 89/90 = 99% [94, 100] | 45/89 = 51% [40, 61] | 45/189 = 24% [18, 30] | 45/200 = 22% [17, 29] |
| C100000 | 200/200 = 100% [98, 100] | 181/200 = 90% [86, 94] | 178/179 = 99% [97, 100] | 165/178 = 93% [88, 96] | 165/200 = 82% [77, 87] | 165/200 = 82% [77, 87] |
| F100 | 193/200 = 96% [93, 98] | 120/193 = 62% [55, 69] | 106/110 = 96% [91, 99] | 59/106 = 56% [46, 65] | 59/193 = 31% [25, 37] | 59/200 = 30% [24, 36] |
| C125000 | 200/200 = 100% [98, 100] | 186/200 = 93% [89, 96] | 184/185 = 99% [97, 100] | 168/184 = 91% [86, 95] | 168/200 = 84% [78, 88] | 168/200 = 84% [78, 88] |
| F120 | 198/200 = 99% [96, 100] | 136/198 = 69% [62, 75] | 128/132 = 97% [92, 99] | 85/128 = 66% [58, 74] | 85/198 = 43% [36, 50] | 85/200 = 42% [36, 49] |
| C150000 | 200/200 = 100% [98, 100] | 185/200 = 92% [88, 95] | 177/181 = 98% [94, 99] | 163/177 = 92% [87, 95] | 163/200 = 82% [76, 86] | 163/200 = 82% [76, 86] |
| F140 | 199/200 = 100% [97, 100] | 139/199 = 70% [63, 76] | 133/135 = 99% [95, 100] | 108/133 = 81% [74, 87] | 108/199 = 54% [47, 61] | 108/200 = 54% [47, 61] |
| C175000 | 200/200 = 100% [98, 100] | 184/200 = 92% [87, 95] | 177/178 = 99% [97, 100] | 164/177 = 93% [88, 96] | 164/200 = 82% [76, 87] | 164/200 = 82% [76, 87] |
| F160 | 199/200 = 100% [97, 100] | 149/199 = 75% [68, 80] | 145/145 = 100% [97, 100] | 129/145 = 89% [83, 93] | 129/199 = 65% [58, 71] | 129/200 = 64% [58, 71] |
| C200000 | 200/200 = 100% [98, 100] | 184/200 = 92% [87, 95] | 177/181 = 98% [94, 99] | 161/177 = 91% [86, 94] | 161/200 = 80% [74, 85] | 161/200 = 80% [74, 85] |
| F180 | 199/200 = 100% [97, 100] | 159/199 = 80% [74, 85] | 154/155 = 99% [96, 100] | 141/154 = 92% [86, 95] | 141/199 = 71% [64, 77] | 141/200 = 70% [64, 76] |
| C225000 | 200/200 = 100% [98, 100] | 182/200 = 91% [86, 94] | 178/179 = 99% [97, 100] | 164/178 = 92% [87, 95] | 164/200 = 82% [76, 87] | 164/200 = 82% [76, 87] |
| F200 | 199/200 = 100% [97, 100] | 166/199 = 83% [78, 88] | 163/164 = 99% [97, 100] | 144/163 = 88% [83, 92] | 144/199 = 72% [66, 78] | 144/200 = 72% [65, 78] |
| C250000 | 200/200 = 100% [98, 100] | 183/200 = 92% [87, 95] | 179/179 = 100% [98, 100] | 162/179 = 91% [85, 94] | 162/200 = 81% [75, 86] | 162/200 = 81% [75, 86] |

### Final horizontal distance

| checkpoint | n, all | median cm | 90th pct | n, carried | median cm | 90th pct |
|---|---|---|---|---|---|---|
| F20 | 200 | 26.34 | 46.83 | 29 | 3.99 | 7.28 |
| C25000 | 200 | 1.97 | 19.14 | 169 | 1.66 | 3.44 |
| F40 | 200 | 26.01 | 47.27 | 46 | 4.08 | 7.01 |
| C50000 | 200 | 2.03 | 20.69 | 171 | 1.77 | 2.98 |
| F60 | 200 | 19.12 | 47.49 | 75 | 4.07 | 6.98 |
| C75000 | 200 | 1.79 | 16.26 | 178 | 1.55 | 2.98 |
| F80 | 200 | 13.44 | 47.94 | 90 | 3.05 | 5.95 |
| C100000 | 200 | 1.79 | 15.43 | 179 | 1.62 | 2.98 |
| F100 | 200 | 6.14 | 45.77 | 110 | 2.94 | 6.04 |
| C125000 | 200 | 1.71 | 6.45 | 185 | 1.61 | 2.99 |
| F120 | 200 | 4.04 | 42.29 | 132 | 2.68 | 5.20 |
| C150000 | 200 | 1.92 | 13.02 | 181 | 1.74 | 2.99 |
| F140 | 200 | 2.88 | 33.58 | 135 | 2.06 | 3.92 |
| C175000 | 200 | 1.76 | 14.80 | 178 | 1.51 | 2.96 |
| F160 | 200 | 2.52 | 30.61 | 145 | 1.97 | 3.13 |
| C200000 | 200 | 1.84 | 15.62 | 181 | 1.70 | 3.30 |
| F180 | 200 | 2.05 | 30.27 | 155 | 1.72 | 2.99 |
| C225000 | 200 | 1.67 | 13.29 | 179 | 1.58 | 2.97 |
| F200 | 200 | 2.14 | 26.86 | 164 | 1.78 | 3.49 |
| C250000 | 200 | 1.74 | 15.47 | 179 | 1.54 | 2.98 |

### Success if LIBERO's 3 cm limit were different

| checkpoint | 1 cm | 2 cm | 3 cm | 5 cm |
|---|---|---|---|---|
| F20 | 0/200 = 0% [0, 2] | 8/200 = 4% [2, 8] | 13/200 = 6% [4, 11] | 21/200 = 10% [7, 16] |
| C25000 | 39/200 = 20% [15, 26] | 101/200 = 50% [44, 57] | 148/200 = 74% [68, 80] | 160/200 = 80% [74, 85] |
| F40 | 1/200 = 0% [0, 3] | 6/200 = 3% [1, 6] | 17/200 = 8% [5, 13] | 32/200 = 16% [12, 22] |
| C50000 | 35/200 = 18% [13, 23] | 99/200 = 50% [43, 56] | 156/200 = 78% [72, 83] | 168/200 = 84% [78, 88] |
| F60 | 5/200 = 2% [1, 6] | 15/200 = 8% [5, 12] | 29/200 = 14% [10, 20] | 51/200 = 26% [20, 32] |
| C75000 | 42/200 = 21% [16, 27] | 110/200 = 55% [48, 62] | 163/200 = 82% [76, 86] | 173/200 = 86% [81, 91] |
| F80 | 3/200 = 2% [1, 4] | 21/200 = 10% [7, 16] | 45/200 = 22% [17, 29] | 69/200 = 34% [28, 41] |
| C100000 | 53/200 = 26% [21, 33] | 117/200 = 58% [52, 65] | 165/200 = 82% [77, 87] | 174/200 = 87% [82, 91] |
| F100 | 8/200 = 4% [2, 8] | 26/200 = 13% [9, 18] | 59/200 = 30% [24, 36] | 86/200 = 43% [36, 50] |
| C125000 | 48/200 = 24% [19, 30] | 119/200 = 60% [53, 66] | 168/200 = 84% [78, 88] | 178/200 = 89% [84, 93] |
| F120 | 14/200 = 7% [4, 11] | 39/200 = 20% [15, 26] | 85/200 = 42% [36, 49] | 116/200 = 58% [51, 65] |
| C150000 | 50/200 = 25% [20, 31] | 104/200 = 52% [45, 59] | 163/200 = 82% [76, 86] | 176/200 = 88% [83, 92] |
| F140 | 22/200 = 11% [7, 16] | 63/200 = 32% [25, 38] | 108/200 = 54% [47, 61] | 130/200 = 65% [58, 71] |
| C175000 | 43/200 = 22% [16, 28] | 115/200 = 58% [51, 64] | 164/200 = 82% [76, 87] | 174/200 = 87% [82, 91] |
| F160 | 21/200 = 10% [7, 16] | 75/200 = 38% [31, 44] | 129/200 = 64% [58, 71] | 143/200 = 72% [65, 77] |
| C200000 | 42/200 = 21% [16, 27] | 106/200 = 53% [46, 60] | 161/200 = 80% [74, 85] | 176/200 = 88% [83, 92] |
| F180 | 28/200 = 14% [10, 19] | 96/200 = 48% [41, 55] | 141/200 = 70% [64, 76] | 152/200 = 76% [70, 81] |
| C225000 | 44/200 = 22% [17, 28] | 114/200 = 57% [50, 64] | 164/200 = 82% [76, 87] | 177/200 = 88% [83, 92] |
| F200 | 32/200 = 16% [12, 22] | 93/200 = 46% [40, 53] | 144/200 = 72% [65, 78] | 160/200 = 80% [74, 85] |
| C250000 | 43/200 = 22% [16, 28] | 115/200 = 58% [51, 64] | 162/200 = 81% [75, 86] | 176/200 = 88% [83, 92] |

### Precision against reach

![curves](delay_test_curves.png)

### F200 against every centralized checkpoint

| against | shared states | reach | grasp given reach | place given carry | success given reach | success | median distance cm |
|---|---|---|---|---|---|---|---|
| C25000 | 200 | -0 [-2, +0] | -2 [-8, +4] | +1 [-1, +2] | -2 [-9, +5] | -2 [-9, +5] | +0.12 [-0.19, +0.40] |
| C50000 | 200 | -0 [-2, +0] | -5 [-10, +1] | -1 [-2, +0] | -6 [-12, +1] | -6 [-12, +0] | +0.01 [-0.33, +0.29] |
| C75000 | 200 | -0 [-2, +0] | -7 [-13, -1] | -1 [-2, +0] | -9 [-16, -2] | -10 [-16, -3] | +0.23 [-0.16, +0.48] |
| C100000 | 200 | -0 [-2, +0] | -7 [-13, -1] | -0 [-2, +2] | -10 [-17, -4] | -10 [-18, -4] | +0.16 [-0.20, +0.49] |
| C125000 | 200 | -0 [-2, +0] | -10 [-15, -4] | -0 [-2, +2] | -12 [-18, -5] | -12 [-18, -6] | +0.17 [-0.17, +0.47] |
| C150000 | 200 | -0 [-2, +0] | -9 [-15, -3] | +2 [-1, +4] | -9 [-16, -2] | -10 [-16, -3] | +0.04 [-0.31, +0.37] |
| C175000 | 200 | -0 [-2, +0] | -9 [-14, -3] | -0 [-2, +2] | -10 [-16, -3] | -10 [-16, -3] | +0.26 [-0.11, +0.56] |
| C200000 | 200 | -0 [-2, +0] | -9 [-14, -3] | +2 [-1, +4] | -8 [-15, -1] | -8 [-15, -2] | +0.08 [-0.25, +0.36] |
| C225000 | 200 | -0 [-2, +0] | -8 [-14, -2] | -0 [-2, +2] | -10 [-16, -3] | -10 [-17, -3] | +0.20 [-0.09, +0.49] |
| C250000 | 200 | -0 [-2, +0] | -8 [-14, -3] | -1 [-2, +0] | -9 [-16, -2] | -9 [-16, -2] | +0.24 [-0.10, +0.51] |

### At matched reach

F200 reached in 99.5%. The centralized checkpoints around it are C25000 (100.0%) and C50000 (100.0%).

**Reach cannot single out a match:** it does not differ clearly from F200's in 10 centralized checkpoints (C25000, C50000, C75000, C100000, C125000, C150000, C175000, C200000, C225000, C250000). Look at the table above, not only at these two.

- against C25000: success given reach -1.6 points [-8.7, +5.3], so *delay: not more than 10 points worse at matched reach*. All 200 shared states: success -2.0 ± 7.1 points, exact McNemar p = 0.68.
- against C50000: success given reach -5.6 points [-12.2, +1.2], so *inconclusive*. All 200 shared states: success -6.0 ± 6.7 points, exact McNemar p = 0.11.

## Pass 2

`outputs/precision_study/delay_test/pass2`

### Stages

| checkpoint | reach | grasp given reach | place given carry | success given place | success given reach | success |
|---|---|---|---|---|---|---|
| C25000 | 499/500 = 100% [99, 100] | 430/499 = 86% [83, 89] | 421/425 = 99% [98, 100] | 381/421 = 90% [87, 93] | 381/499 = 76% [72, 80] | 381/500 = 76% [72, 80] |
| F200 | 497/500 = 99% [98, 100] | 415/497 = 84% [80, 87] | 408/410 = 100% [98, 100] | 365/408 = 89% [86, 92] | 365/497 = 73% [69, 77] | 365/500 = 73% [69, 77] |
| C250000 | 500/500 = 100% [99, 100] | 460/500 = 92% [89, 94] | 450/451 = 100% [99, 100] | 410/450 = 91% [88, 93] | 410/500 = 82% [78, 85] | 410/500 = 82% [78, 85] |

### Final horizontal distance

| checkpoint | n, all | median cm | 90th pct | n, carried | median cm | 90th pct |
|---|---|---|---|---|---|---|
| C25000 | 500 | 1.89 | 20.96 | 425 | 1.65 | 3.05 |
| F200 | 500 | 2.17 | 26.98 | 410 | 1.79 | 3.17 |
| C250000 | 500 | 1.76 | 10.26 | 451 | 1.61 | 2.98 |

### Success if LIBERO's 3 cm limit were different

| checkpoint | 1 cm | 2 cm | 3 cm | 5 cm |
|---|---|---|---|---|
| C25000 | 101/500 = 20% [17, 24] | 264/500 = 53% [48, 57] | 381/500 = 76% [72, 80] | 410/500 = 82% [78, 85] |
| F200 | 85/500 = 17% [14, 21] | 233/500 = 47% [42, 51] | 365/500 = 73% [69, 77] | 399/500 = 80% [76, 83] |
| C250000 | 106/500 = 21% [18, 25] | 293/500 = 59% [54, 63] | 410/500 = 82% [78, 85] | 443/500 = 89% [86, 91] |

### F200 against every centralized checkpoint

| against | shared states | reach | grasp given reach | place given carry | success given reach | success | median distance cm |
|---|---|---|---|---|---|---|---|
| C25000 | 500 | -0 [-1, +0] | -3 [-6, +1] | +0 [-1, +2] | -3 [-7, +1] | -3 [-7, +1] | +0.14 [-0.08, +0.32] |
| C250000 | 500 | -1 [-1, +0] | -8 [-12, -5] | -0 [-1, +0] | -9 [-13, -5] | -9 [-13, -5] | +0.18 [-0.04, +0.41] |

### At matched reach

F200 reached in 99.4%. The centralized checkpoints around it are C25000 (99.8%) and C250000 (100.0%).

- against C25000: success given reach -2.9 points [-7.2, +1.2], so *delay: not more than 10 points worse at matched reach*. All 500 shared states: success -3.2 ± 4.3 points, exact McNemar p = 0.17.
- against C250000: success given reach -8.6 points [-12.6, -4.6], so *damage: worse at matched reach*. All 500 shared states: success -9.0 ± 4.1 points, exact McNemar p = 2.3e-05.
