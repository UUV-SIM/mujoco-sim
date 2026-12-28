# Resident Standard valve hull transfer

Use `tools.standard_valve_r147` for the experimental R147 v5 hull on the [Standard valve CUDA task](standard-valve-gpu-env.md). The original [direct PPO entry point](standard-valve-gpu.md) keeps its own load law and checkpoint identity. These tools require the same local CAD cache, CUDA device and project Python environment.

## Run a checkpoint

Set `MANIFEST` to the existing PPO seed manifest and `BASE_SEAL` to the reviewed direct physics SHA-256 file for this checkout. Supply its trusted digest as `BASE_SHA`. Set `POLICY` and `POLICY_SHA` to the selected checkpoint and its trusted digest. Use a fresh output path. The example uses the original manifest's main optimizer streams and held-out seeds. Reuse of previously evaluated starts is an engineering replay.

```bash
.venv/bin/python -m tools.standard_valve_r147 \
  --manifest "$MANIFEST" --run main --seal "$BASE_SEAL" --identity "$BASE_SHA" \
  rollout "$OUT" --source direct --policy "$POLICY" --sha256 "$POLICY_SHA" --split held_out
```

Use `--source calibrated` to load a checkpoint from this implementation. Use `--split validation` to select the manifest's validation list. The driver verifies the base seal, checkpoint hash, embedded source identity and optimizer streams. The deterministic actor receives the original 31 inputs. Report all episodes in `episodes.jsonl`. The setup records the checkpoint source, model manifest, runtime versions and a separate digest for this implementation. Collection timing, decision counts and outcome summaries are in `updates.jsonl`. A replay does not select or tune a policy.

## Select the precision

The default `--precision fp64` computes all hull terms in binary64. For experimental throughput work, specify `--precision mixed` **before** `rollout` or `train`, or use `CalibratedValveEnv(2, precision="mixed")`. Both modes compute one normalized body-frame COM twist per world and preweight each area once in FP64. Both visit all 59,004 facets in the same order for pressure and shear. Until the next CFD study, each panel uses Cd = 1.0 on the positive outward normal component of the full local velocity and the shared effective Cf = 0.026957039455246874 on its tangent. The panel kernel receives Cf in the selected panel precision. The balance kernel uses the reduced sum without an additional translation or spin load. Mixed mode converts the preweighted panel table and the panel inputs to FP32 and computes each panel force and moment in FP32. Each contribution converts to FP64 before summation. The fixed reduction tree, coupled balance and trim stay in FP64.

Mixed mode accepts body-frame velocity components up to 1.5 m/s and angular velocity components up to 5 rad/s in magnitude, including after termination. A violation invalidates the batch. There is no automatic precision switch. Choose FP64 for a wider range or for reference comparisons. Small changes in a load or contact can change subsequent trajectories and peak forces. The two modes have different checkpoint identities. Supply the original precision and matching source version when restoring a calibrated checkpoint. A direct checkpoint requires `--source direct` in either mode.

## Train from scratch

Use this separate command only for an intended new training run. Use a fresh directory and a manifest with the [existing format](standard-valve-gpu.md#reproduce-the-experiment). Each group of `worlds` training seeds produces one collection and PPO update. Reserve validation and evaluation seeds separately.

```bash
.venv/bin/python -m tools.standard_valve_r147 \
  --manifest "$MANIFEST" --run main --seal "$BASE_SEAL" --identity "$BASE_SHA" \
  train "$TRAIN_OUT"
```

The driver reuses the CUDA learner, rollout masks, reward, advantage computation, optimizer and checkpoint writer. New checkpoints carry the calibrated implementation digest. The GPU memory guard checks assembly, the FP64 panel reduction and the learner separately. Reduce the manifest's world count and keep complete batches if headroom is insufficient. The original upper bound is 4,096 worlds.

## Use the environment directly

```python
from tools.standard_valve_r147 import CalibratedValveEnv

env = CalibratedValveEnv(2)
try:
    obs = env.reset([701, 702])
    for _ in range(env.horizon):
        env.step(env.reference_actions())  # Scripted diagnostic only
    results = env.metrics()
finally:
    env.close()
```

Calling `reference_actions()` explicitly adjusts only the axial approach speed while the gripper is unaligned. The R147 diagnostic keeps the normal advance while the tip is more than 10 cm away even after allowing for one decision at its current closing speed. Nearer the valve, it uses tip tracking error, tip velocity and pitch motion to slow or briefly reverse the target before closing. The shared 2 mm alignment check and all subsequent commands remain unchanged. Bilateral contact alone does not establish a successful turn and retreat. Policy actions passed to `step()` bypass this feedback.

The calibrated checkpoint identity includes the diagnostic source. For a historical checkpoint, use its matching source revision and precision. The model manifest alone cannot establish a match.

Keep one owner thread and CUDA stream until close. Each decision enqueues 100 solver ticks at 2 ms. Every slot continues to integrate after termination until the batch ends at 75 decisions. The inherited mask freezes completed task rows and removes padded rewards. Call `metrics()` or `snapshot()` at a readout boundary to check all slots before accepting results. Reset only after every slot finishes. The first integration uses the captured pair. For diagnostics, `graph=False` executes MJWarp's fixed iteration loop to avoid polling the convergence flag on the host. Both modes require CUDA.

## Scope and checks

Only setup opens a validated bare Standard R147 Live reference at its registered 0.5 ms timestep. The task separately checks the common dry bodies, inertia, transmissions and passive payload layout. The reference closes before collection. No loaded Live profile is registered. The transfer uses the [revised R147 law](validation/r147-replay.md#live-standard-and-dfki-replay) with approximate gripper loads. The model omits coupled payload added mass and does not establish field accuracy. Earlier checkpoint results apply only to their original implementation.

The original servo and lag determine the first six of eight controls. At every tick the shared Warp evaluator uses the normalized attitude, world COM twist, still water, full submersion, zero shaft torque and 59,004 facets. The root receives the FP64 world wrench plus the rotated fixed gripper trim, rounded to FP32 once for the solver. Gravity, site thrust, link loads, contacts and scoring retain their original owners.

In addition to [task errors](standard-valve-gpu-env.md), the synchronized error bit mask uses 32 for invalid water input, 64 for invalid pose or twist, 128 for insufficient immersion, 256 for invalid thrust, 512 for a nonfinite load, 1024 for a hull tick mismatch and 2048 for a mixed-mode velocity violation. Discard the batch on any error. Do not modify captured model or state bindings. Recreate the environment to change the device or graph mode.

Package discovery and `python -m tools.standard_valve_r147 --help` need only Python. Run `.venv/bin/python -m pytest -q tests/test_gpu_valve_r147.py tests/test_valve_r147_discovery.py` on CUDA for registration, same-state force comparisons, adverse inputs, solver graph inspection, contact, padding and reset checks.
