# Contact disturbance under a lateral force pulse

The fresh comparison used 128 paired starts at each strength. A single PPO training run with randomized force assignments failed to learn reliable valve turning. Its selected deterministic policy timed out on all 128 starts at every level, including zero. Peak shaft angles ranged from 28.52° to 29.10° across its 1,536 evaluation episodes. None reached the 30° trigger. Its zero unsafe count therefore supplies no evidence of improved disturbance tolerance.

## Fresh results

Each triplet is strict successes / unsafe / timeouts. Each row reuses the same starts and signs. The randomized policy recorded 0 / 0 / 128 throughout. Asterisks mark strengths absent from both screening and training.

| Force magnitude (N) |     Scripted | Original PPO | Full 500 ms windows, scripted / original PPO |
| ------------------: | -----------: | -----------: | -------------------------------------------: |
|                   0 |  128 / 0 / 0 |  128 / 0 / 0 |                                    128 / 128 |
|                   5 |  128 / 0 / 0 |  128 / 0 / 0 |                                    128 / 128 |
|                7.5* |  128 / 0 / 0 |  128 / 0 / 0 |                                    128 / 128 |
|                  10 |  128 / 0 / 0 |  128 / 0 / 0 |                                    128 / 128 |
|                  20 |  5 / 87 / 36 | 14 / 91 / 23 |                                      44 / 42 |
|                 25* | 0 / 114 / 14 | 0 / 116 / 12 |                                      24 / 20 |
|                  40 |  0 / 127 / 1 |  0 / 127 / 1 |                                      43 / 42 |
|                  60 |  0 / 128 / 0 |  0 / 128 / 0 |                                      32 / 23 |
|                 70* |  0 / 128 / 0 |  0 / 128 / 0 |                                      13 / 11 |
|                  80 |  0 / 128 / 0 |  0 / 128 / 0 |                                        2 / 1 |
|                100* |  0 / 128 / 0 |  0 / 128 / 0 |                                        0 / 0 |
|                 120 |  0 / 128 / 0 |  0 / 128 / 0 |                                        0 / 0 |

At 20 N, 14 starts succeeded only with original PPO and five only with scripted control. The paired difference was +7.03 percentage points with a conservative pointwise 95% interval of −4.09 to +17.61. The unsafe difference was +3.13 points (−12.55 to +18.61). Neither comparison resolves an advantage. The ladder leaves the transition between 10 and 20 N poorly localized.

At 10 N all 128 starts per original controller had post-trigger gaps, with at most 4 ms of consecutive interruption. Both confirmed recovery on all starts with a 506 ms median. At 20 N both had 128 affected starts. The script confirmed recovery in 41 (median 738 ms), including 36 eventual task failures. Original PPO confirmed recovery in 37 (median 756 ms), including 23 eventual task failures. Faults ended observation for the remaining 87 and 91 starts. Conditional medians describe only confirmed recoveries. Repeated short gaps can delay confirmation without exceeding the task's 100 ms continuous-gap limit.

At 120 N the two original controllers received mean absolute impulses of 12.05 and 12.20 N·s respectively. Faults curtailed every pulse. Interpret the contrasts by assigned force. Delivered impulse depends on the response. For the retrained controller, post-trigger gap and recovery indicators are structurally zero because no exposure occurred. It lost bilateral contact for over 100 ms on every fresh trial.

## Run history and scope

The initial screen stopped during an 80 N batch on a numerical error. The replacement screen, training and evaluation all used a common safeguard that parks already faulted worlds during unused solver ticks. At 20 N the initial screen had 5 and 17 successes and the replacement had 7 and 12. Parallel contact results can vary. Both original controllers fell from 128 successes at zero to zero at 120 N in the completed screen, activating one training run.

An invalid collection at update 94 hit the solver iteration limit before optimization. The run resumed from the complete update 93 checkpoint with identical training seeds, optimizer state and force schedule. The run completed 160 accepted updates. Across 655,360 training trajectories, 7,659 crossed 30° after purchase. A scheduled window opened on 7,658 trajectories. Of those, 940 had zero assigned force and 6,718 received nonzero force. Of the nonzero pulses, 3,865 lasted all 250 ticks and 2,853 ended early. No training episode or validation episode succeeded. The fixed selection rule chose update 150 on mean return after ties on success and unsafe counts. Estimates describe one training realization under privileged feedback in still water with modeled loads. No physical safety or general learning claim follows.

## Distinguishing threshold crossings from exposure

The earlier training summary counted windows that began. It missed one crossing on the last tick. At update 8, world 2913 (seed 420031585) reached 30.01139° at timeout tick 7,500. The schedule registers a crossing when the next eligible tick starts. No tick remained to apply the assigned +50 N. The saved registration, duration and impulse were all zero. This changes only how training exposure is reported. All evaluation crossings had a subsequent tick, so evaluation outcomes and paired estimates are unchanged.

In training.csv, threshold_crossings counts episodes with purchase and a maximum angle of at least 30°. Purchase is only possible while the running maximum is at most 5°, so each qualifying maximum follows purchase. terminal_only counts crossings with no remaining tick. nonempty_windows counts schedules lasting at least one tick, including virtual zero-force windows. delivered_nonzero counts episodes receiving force, and complete_nonzero counts those receiving all 500 ms. The validation rows are separate from training.

## Interpreting unsafe outcomes

The collisions and overloads columns in metrics.csv use the final recorded fault code. Each unsafe episode contributes once. A later fault can replace the earlier code before the task clock stops. Across the 4,608 fresh evaluation episodes, terminal codes classified 18 as collisions and 1,924 as overloads. Counting codes seen at any valid tick gives 18 episodes with a collision code and 1,939 with an overload code. Fifteen showed both codes and ended with the collision code. The union is 1,942 unsafe episodes under either accounting. These totals describe records across repeated starts. They do not provide an independent pooled sample. A code history records the task's assigned code at each tick and cannot identify both physical conditions if one overwrote the other within a single tick.

## Reading the tables

Use the test rows of metrics.csv for fresh comparisons and the screen rows for the training decision. Positive and negative sign columns each have 64 starts, including nominal assignments at zero. Counts use all 128 starts except the recovery denominator post_gap. Recovered plus unrecovered equals post_gap. Censored columns partition unrecovered. Blank medians have no eligible cases. The paired.csv columns second_only and first_only count discordant indicators. The reported difference is second minus first in percentage points. The intervals follow the predeclared approximate mixture model for fixed balanced signs. Repeated levels and multiple comparisons limit inference. See protocol.md for exact endpoints.
