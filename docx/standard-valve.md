# Turn the Pipeline valve with Standard

This opt-in task starts a BlueROV2 Standard near the existing lower lever. Use the stock one-command Newton gripper and roll the whole vehicle. The stock arm mission still requires the four-axis arm.

## Run the physical reference and negative controls

From the checkout, with the simulator environment active, select a fresh output directory outside the repository.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
python -m uuv_mujoco.subsea.standard_valve_trials /tmp/standard-valve-run
```

The command runs reference seeds 701, 702 and 703 and four adverse trials on seed 701. Each subdirectory contains the setup, policy steps, native ticks and result. The summary includes all trials. Zero action, always open, disabled jaw collision and the locked rotor should all fail the task. Open and disabled cannot pass the grasp interlock. The locked fixture permits a grasp and a real turn attempt. These are simulator checks. They do not establish hardware ratings or learned-policy performance.

## Control one episode

```python
from uuv_mujoco.subsea.standard_valve import ValveEnv

env = ValveEnv()
try:
    obs = env.reset(seed=701)
    print(env.observation_names, env.action_names)
    while True:
        obs, reward, terminated, truncated, info = env.step(env.reference_action())
        if terminated or truncated:
            print(info)
            break
finally:
    env.close()
```

Each reset compiles a fresh Pipeline v2 survey assembly with DVL, sonar off, still water, default trim, stock segmented finger contacts and the unmodified passive +X hinge. The optional `SceneConfig.valve_start` selects a bounded initial position before compilation. The stock wire format omits that field. For this task the map seed stays zero. NumPy default_rng uses the episode seed to sample independent offsets in metres. Relative to the shaft, the nominal gripper throat starts 0.12–0.18 m back, within ±0.018 m laterally, and 0.055 ± 0.015 m below. The jaws start fully open and the vehicle starts level at rest.

The Newton SolverMuJoCo CPU direct-force path uses the bluerov2_cfd profile with 2 ms physics and 55 ms thruster lag. The six site forces are bounded at ±35 N. This differs from the 2 kHz T200 controller. A geometric servo updates at 50 Hz. It compensates the measured tool offset and rotational velocity, tracks a point 55 mm below the rotating shaft in the hull roll frame, and damps yaw. Differential vertical thrust supplies roll. Pitch is passive.

Supply three finite signed values in [-1, 1] every 0.2 s. The episode truncates at 75 actions. There is no automatic reset.

| Index | Command  | Servo behavior                                                                                                                                                                                      |
| ----- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0     | Approach | Integrate the axial setpoint at up to +0.13 or −0.32 m/s within [−0.65, 0] m. At zero setpoint and ≤2 mm tracking error, latch station until 85° and clear. Then allow signed withdrawal or return. |
| 1     | Turn     | Integrate the roll target at up to ±0.48 rad/s within [0, 92]°. Block until purchase, and after 85° without bilateral contact.                                                                      |
| 2     | Grip     | Keep open until aligned. Then use PWM round(1500 − 400 × command). Positive closes.                                                                                                                 |

The feedback reference advances to alignment, closes, waits for 0.30 s of consecutive opposing contact, turns, opens at 87° and retreats at zero load with at least 12.5 mm piston extension. The policy supplies its own actions in place of this reference. The servo enforces interlocks for both. It never advances a setpoint on a timer.

Observations are privileged simulator quantities clipped to [-1, 1]. Read `observation_names` for exact order. Indices 0–4 cover axial target, throat offset and tracking error. Indices 5–13 cover hull velocity, rates and orientation. Indices 14–21 cover roll target, valve angle and speed, aperture, loads, bilateral state and streak. Indices 22–30 cover docking, purchase, first-pass coverage, gap, target crossing, clearance, hold, retreat and remaining time.

Reward is the change in a progress score, less 0.01 per action. The score allocates 2 points for approach, 2 for closure and purchase, 4 for new covered angle, 1 each for opening and holding, and 2 for withdrawal. Success adds 5 and unsafe contact subtracts 5. Use terminal info to evaluate success.

## Interpret the native-rate checks

Every 2 ms the scorer uses solved contact normals and points on opposite handle faces. Each finger must contribute at least 0.5 N through its finger segments. A signed normal projection above 0.5 and a signed lateral position beyond 10 mm identify each face. Purchase requires 50 consecutive qualifying ticks before exceeding 5°. From purchase through the first 85° crossing, gaps may last at most 50 ticks. At least 76.5° of first forward progress must occur under bilateral load. Reversing cannot earn those degrees again.

The final 1,000 or more consecutive ticks must be contact-free with piston extension at least 90%, angle 85–95° and absolute speed ≤5°/s. The hull must finish at least 0.50 m back along world X from purchase. Any solved collision above 1 micronewton outside finger-to-handle contact or summed normal load over 500 N fails the run. Force values are solver outputs for the existing contact and drive models. The 500 N guard is a simulation rejection threshold.
