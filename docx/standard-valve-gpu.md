# Standard valve PPO on CUDA

This headless experiment learns three commands for the [Newton CUDA task](standard-valve-gpu-env.md). A simulated Standard BlueROV2 uses six motors, vehicle roll and one fixed gripper. It starts open, near the passive Pipeline v2 valve in still water. The actor sees 31 privileged state variables. An existing servo aligns the tool and enforces the docking, purchase and release interlocks. The policy commands approach, turn and grip. No camera, arm, wrist, imitation data or hardware is involved.

## Reproduce the experiment

Use the project Python environment with CUDA, Warp 1.20.1, Newton 1.9.0, MuJoCo and MJWarp 4.1.0 and NumPy 1.26.4. The independent CPU learner in `tools.standard_valve_ppo.model` supplies the orthogonal initializer and test oracle. Run from the approved checkout with `PHYSICS` set to the local GPU physics evidence directory. The driver verifies the original seal digest and checks all four local physics modules against that manifest. The sealed checkout may have moved. Each module must appear exactly once under the same `tools/standard_valve_gpu` directory in the seal. A changed module requires a new review and seal.

```bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export OUT="$(mktemp -d)"
export TMPDIR="$OUT" WARP_CACHE_PATH="$OUT/warp"
SEAL=e28990478ca17ae7a15dd40b164fd260c5a23c825b0e082760f6e9e78c0b0725
echo "$SEAL  $PHYSICS/SEAL.sha256" | sha256sum --check -
sha256sum --check --quiet --strict "$PHYSICS/SEAL.sha256"
python -m pytest -q -p no:cacheprovider tests/test_gpu_valve_ppo*.py
python - <<'PY'
import json
import os
from pathlib import Path

def group(worlds, updates, start, key):
    return dict(worlds=worlds, seeds=list(range(start, start+worlds*updates)),
                optimizer=list(range(key, key+3)), epochs=6, lr=.0003)

plan = dict(validation=list(range(620000000, 620000032)),
            held_out=list(range(630000000, 630000128)),
            runs=dict(smoke=group(8, 1, 410000000, 610000000),
                      main=group(4096, 160, 420000000, 610000003)))
with (Path(os.environ["OUT"])/"manifest.json").open("x") as stream:
    json.dump(plan, stream)
PY
common=(--seal "$PHYSICS/SEAL.sha256" --identity "$SEAL" --manifest "$OUT/manifest.json")
python -u -m tools.standard_valve_gpu train "$OUT/smoke" --run smoke "${common[@]}"
python -u -m tools.standard_valve_gpu train "$OUT/main" --run main "${common[@]}"
python -u -m tools.standard_valve_gpu validation "$OUT/dev" --run main "${common[@]}"
sha256sum "$OUT/dev/frozen.json" > "$OUT/selection.sha256"
read -r selected _ < "$OUT/selection.sha256"
python -u -m tools.standard_valve_gpu held_out "$OUT/test" --run main "${common[@]}" \
  --freeze "$OUT/dev/frozen.json" --freeze-sha "$selected"
```

Run one process at a time. The example is sized for the tested RTX 5080 with nearly all device memory available. The simulation checks headroom and caps the batch at 4,096. Use fresh output directories. Keep each evaluation directory beside the training directory. The run name identifies that training directory. Supply explicit nonnegative integer seeds in disjoint lists for initialization, sampling, shuffling, all training resets, validation and test. The three optimizer seeds appear in that order. This protocol reserves numbers below 400,000,000 for prior work. Evaluation resets every policy to the same starts within its split.

## What runs on the device

The simulation and both networks use the same Warp CUDA stream. A batch keeps one Newton model for all worlds. The solver advances every slot for 75 decisions of 100 native 2 ms ticks. Terminated slots retain their last task state and contribute no further samples. The last action can end early after a fault. The driver checks the device error latch and verifies the pre-action mask against the actual tick counts.

Separate 31–64–64 tanh networks produce three Gaussian means and one value. The initial standard deviation is 0.35. Sampled latent actions pass through tanh. GPU kernels compute the transformed log density, the clipped PPO objective (0.2), GAE (0.995 discount and 0.95 decay), normalized advantages, analytic derivatives and Adam. Timeouts bootstrap the actual final observation. Termination suppresses bootstrap. Both stop the advantage recursion. Random device keys shuffle active samples ahead of padding each epoch. Six epochs use minibatches of 16 times the world count, at least 128. Actor and critic gradients have separate 0.5 norm limits. The critic learning rate is three times the actor rate. The reward and physical criteria are unchanged.

The host handles initialization, reset seeds, kernel launches, synchronized counts, timing, diagnostics and artifact I/O. It reads poses at selected training boundaries. There is no observation round trip per decision. Checkpoints include both networks, log deviations, optimizer moments, RNG stream identities and counters. Each entry in `updates.jsonl` names the collecting policy and, for training, the policy after optimization. `first-rollout.npz` and `first-minibatch.npz` permit checks against NumPy alongside the initial and first Adam checkpoints. Evaluation traces hold time-major flattened observations, actions, rewards, masks, end flags and final observations. The controller reference runs only as a separate evaluation baseline.

## Measured run

Main training from scratch completed 160 updates and 655,360 episodes in 2,138.99 s, including 5.98 s setup with a warm kernel cache. There were 33,937,692 active decisions and 3,393,765,820 active native world steps, or 15,866 decisions/s and 1,586,622 steps/s end to end. The solver processed 4,915,200,000 world steps including idle slots. There were 535,590 successes, 119,689 timeouts, 72 collisions and nine overloads during training. The first full batch of successes was update 61. The smallest sampled free device memory was 7.92 GB. These figures cover a single unpaced run.

Validation tested every tenth checkpoint on 32 starts. Success count ranked first, then fewer unsafe outcomes, higher mean return and earlier update. Update 90 won with 32 successes. Its SHA-256 is `a1fd89bb0a4255fd354fc99b751d609ad8436326f448beecb702ef79adb19ea4`. A fresh process used the frozen deterministic policy and three baselines on 128 distinct held-out starts.

| Policy         | Successes | Wilson 95% interval | Mean final angle | Mean simulated duration | Maximum peak load |
| -------------- | --------: | ------------------: | ---------------: | ----------------------: | ----------------: |
| Zero           |     0/128 |             0–2.91% |               0° |                 15.00 s |               0 N |
| Untrained mean |     0/128 |             0–2.91% |               0° |                 15.00 s |               0 N |
| Reference      |   128/128 |          97.09–100% |           89.25° |                  9.04 s |          225.29 N |
| Frozen PPO     |   128/128 |          97.09–100% |           87.56° |                  8.84 s |          216.05 N |

All held-out failures were timeouts. The learned controller maintained at least 84.81° of bilateral coverage, a maximum 2 ms gap, at least 2.042 s released and stable, and at least 0.515 m retreat. The intervals describe marginal counts under this reset distribution. Loads are modeled solver outputs. These results do not establish field safety, performance under different disturbances or an advantage over the reference.

## Training captures and replay limits

Every tenth collection includes all native worlds after actions 14, 20, 24 and 29, with one JSON file per boundary. Training collection 80 after action 20 used checkpoint 79. The selection rule preferred all slots active, then more bilateral contacts, higher angular spread and earlier boundaries. All 4,096 worlds had bilateral contact at tick 2,000. Poses use world coordinates, wxyz quaternions, signed joint radians and no display separation. The corresponding action arrays and masks are in `actions-0080.npz`.

Parallel contact solves can vary. Replaying that action prefix reproduced all bilateral flags but the largest shaft difference was 0.09252 rad. A separate replay of the first training batch matched every terminal result but exceeded a 1e-5 absolute observation tolerance. The original synchronized poses remain the source for visualization. Exact synthetic optimizer restoration does not imply bitwise physical replay.
