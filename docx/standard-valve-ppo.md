# Standard Pipeline valve PPO

Use the project interpreter from the repository root. This experiment uses simulation only. Each spawned CPU process owns one ValveEnv and accepts one bounded action per control interval. The parent computes batched policy predictions. This is process parallelism on CPU. Inference needs privileged, normalized simulator observations and the same environment revision.

Run the pure checks without a simulator.

```sh
python -m unittest discover -s tests -p 'test_ppo_valve*.py'
python -m tools.standard_valve_ppo --help
```

## Experiment sequence

Verify the physical task first. Supply its approved SHA-256 seal as ID and an external output directory as RUN. Use a fresh subdirectory for each command. The manifest has inclusive reset intervals for physical, smoke and train in increasing order, followed by explicit validation and held_out lists and distinct optimizer seeds. For example, place the following in $RUN/seeds.json.

```json
{
  "physical": [0, 9999], "smoke": [10000, 19999], "train": [20000, 99999999],
  "validation": [100000000, 100000001], "held_out": [200000000, 200000001],
  "optimizer_smoke": 300000000, "optimizer_train": 300000001
}
```

```sh
umask 077
python -m tools.standard_valve_ppo smoke "$RUN/smoke" --manifest "$RUN/seeds.json" --identity "$ID" --workers 8
python -m tools.standard_valve_ppo train "$RUN/train" --manifest "$RUN/seeds.json" --identity "$ID" --workers 8 --updates 160
python -m tools.standard_valve_ppo validation "$RUN/dev" --manifest "$RUN/seeds.json" --identity "$ID" --policies "$RUN/dev.json"
python -m tools.standard_valve_ppo held_out "$RUN/test" --manifest "$RUN/seeds.json" --identity "$ID" --policies "$RUN/frozen.json"
```

Choose the training budget using measured smoke throughput. Both runs start from independent initializations. Worker i receives reset seeds start + i + episode * worker count. Each update uses one complete fresh episode per worker. Workers whose episodes end early wait for the rest of the batch. The learner excludes idle slots. Workers restart after every ten scenes to bound native resource lifetime. Independent two-layer tanh networks predict the latent mean and scalar value. A learned diagonal log standard deviation controls exploration. PPO uses the tanh Jacobian, clipped ratios, standardized advantages, shuffled minibatches and separate Adam states. Timeouts bootstrap from the last observation. All resets cut the advantage recursion. Inference applies tanh to the mean. No additional observation transform is fitted.

Each policy specification is a JSON object mapping labels to objects with absolute path and sha256 fields from policies.jsonl. Reserve zero and reference with null values for zero commands and scripted feedback. Select using validation only. Freeze the initial and selected policy paths and hashes alongside both baselines before the single matched held-out run. Checkpoints include normalization identity and environment seal and support deterministic inference only.

Use run.jsonl for commands and aggregate throughput including startup and shutdown, episodes.jsonl for completed episodes, updates.jsonl for optimization and trace.jsonl for evaluation observations, actions, rewards and post-step telemetry. Keep outputs outside Git.

## Policy responsibility

The [physical task](standard-valve.md) uses the default ValveEnv on the Standard vehicle in still water with an open one-command gripper near the Pipeline valve. Reset draws a 120–180 mm axial gap, lateral offset within 18 mm and vertical jitter within 15 mm at a nominal 55 mm below the shaft. Use ValveEnv.observation_names in order for the 31 normalized privileged inputs. The environment evaluates contact after every 2 ms physics tick and updates feedback every 20 ms. Actions last 200 ms unless stopped early for safety. The episode limit is 75 actions or 15 simulated seconds.

| Index | Requested command                 | Limits and interlocks                                                                                                                                                                               |
| ----- | --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0     | Approach or withdraw              | Positive integrates up to 0.13 m/s and negative to 0.32 m/s away. The axial target stays between -0.65 and 0 m. Docking locks this command until the angle threshold is reached and jaws are clear. |
| 1     | Turn or unwind using vehicle roll | Signed up to 0.48 rad/s with a 0–92 degree target. Requires a qualifying purchase. After reaching the threshold, bilateral contact is required to continue rolling.                                 |
| 2     | Close or open                     | Positive closes. PWM equals round(1500 - 400 times the command). The jaws stay open until docked.                                                                                                   |

The servo tracks the tool offset and orientation using body feedback and six motor sites. The policy must generate the commands for progress, release and withdrawal. The reference controller provides a separate baseline. PPO trains on the environment's signed progress change, step cost and terminal bonuses. No reference actions enter learning.

## Replay

Keep the same source, physics dependencies, environment identity and seed manifest. Repeat the evaluation command from run.jsonl with a new output directory and the same hashed policies. For a single episode instantiate ValveEnv, call reset(seed), then pass each matching trace.jsonl action in stored order until terminated or truncated. Compare the reported time, angle, load and end reason. Always close the environment. Model inference uses tanh of the actor mean for both initial and learned policies.

Each evaluation file named POLICY-SEED.npz holds tick, time_s, qpos, qvel, position_m and tip_m at reset and after each command in native model order and world coordinates. Row zero precedes the first action. Subsequent rows match post-action info in trace.jsonl. The trace includes pre-action x, requested action, reward, both solved finger loads, stroke, approach, roll and release telemetry. Solver peak loads can differ from loads sampled at policy boundaries. These simulation estimates do not establish hardware force limits. Keep these state arrays local and use only selected numeric summaries for figures.
