# UUV-SIM · BlueROV2 and Scout

Pilot an underwater robot in your browser, hand control to a mission and replay the run with its sensor readings. UUV-SIM connects ArduSub to Newton SolverMuJoCo on CPU or CUDA.

[Start](#run-the-shared-simulator) · [Without SITL](#quick-start-without-sitl) · [Missions](#missions) · [Vehicles and maps](#vehicles-and-maps) · [Sensors](#sensors) · [Performance](#performance) · [Docs](docx/index.md)

![BlueROV2 Heavy following the pipeline in a simulated inspection replay at 2× speed](docx/assets/readme/inspection.gif)

## Run the shared simulator

Use Ubuntu 24.04 with Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.7 or later, Make, OpenGL and GLFW. The locked packages support Linux on x86-64 and macOS on Apple silicon, but not Linux on arm64. For live control, follow only the [ArduSub software-in-the-loop (SITL) build steps](docx/validation/blue-standard-release.md#reproduce-the-installation) in the `thirdparty/ardupilot` submodule. Stop before `make blue`. Check for `build/sitl/bin/ardusub` and `Tools/autotest/default_params/sub.parm` there. To use another ArduPilot checkout, set `ARDUPILOT_ROOT` to its path.

From the UUV-SIM root, run the setup commands once.

```bash
make setup
make viser-setup
make sim
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/) in a WebGL browser. The station starts with **BlueROV2 Standard** in **Pool**. Wait for **Ready** and **Disarmed**.

1. On the **Manual** tab, check that **ArduSub mode** reads **MANUAL**. To change it, open **ArduSub mode**, select **Manual**, then **Set mode**.
2. Select **Start control** and wait for arming. Use the left stick to ascend, descend and turn. Use the right stick to move forward, backward and sideways.
3. Press **Esc** and confirm **Disarmed**. Before launching another session, stop the station with Ctrl+C in the terminal.

**Standard dynamics.** On all eight maps, `make sim` automatically selects `bluerov2_r147_live` for the unladen six-thruster Standard CAD model in still water. This applies to the default T200 controller on CPU and CUDA. Heavy, Scout, tool-equipped vehicles, nonzero currents and simplified models retain their existing profiles.

Use `make sim ARGS="--profile bluerov2_cfd"` for the previous CFD profile. See [live and replay conditions](docx/validation/r147-replay.md#live-standard-and-dfki-replay) for the waterline approximation and loading assumptions.

## Quick start without SITL

For a physics check without a display, firmware or ROS 2, run these commands from the repository root. Skip `make setup` if you already installed the base environment.

```bash
make setup
make headless ARGS="--steps 2000"
```

This advances the 10 × 5 × 5 m pool by one simulated second at 0.5 ms per step. Use `make run` for the MuJoCo viewer or `make headless` to run until Ctrl+C.

Run `make test` separately for regression tests. Tests that use manufacturer CAD are skipped without the [local CAD cache](docx/subsea.md#manufacturer-models). The default station runs without it.

## Missions

|                                Pipeline valve                                 |                                 Pool lift                                 |
| :---------------------------------------------------------------------------: | :-----------------------------------------------------------------------: |
| ![Simulated gripper turning the pipeline valve](docx/assets/readme/valve.gif) | ![Gripper lifting a free sample in the pool](docx/assets/readme/lift.gif) |

The three six-second clips show simulated replays with adjusted lighting and fog. The inspection above runs at 2× speed, the valve at 1.33× and the lift at 1.71×.

Try [**Pipeline inspection**](docx/subsea.md) to follow the pipe, find defects with sonar and operate the valve. Start with `make subsea` instead of `make sim` for the Heavy inspection preset, or change the setup in the running station.

1. Skip to step 2 if the setup already matches. Otherwise, while disarmed, open [**Configure**](docx/communication.md#configure-the-vehicle-and-map). Choose a **Full mission** and the matching vehicle, map and equipment below. Select **Apply setup**.
2. Wait for **Ready**. Choose **Record** if you want a replay. Check that **ArduSub mode** reads **MANUAL**, then select **Start control**. Wait for arming and stay near the start for full route coverage.
3. Open **Mission**, choose **Full · Pipeline inspection** or the matching **Full** entry, then **Start mission**. Keep the tab visible. **Survey line** and **Right yaw scan** each run only six seconds of guidance.
4. Select **Return to manual** to take over at the current pose. **Stop & disarm** or **Esc** ends control. Completion and failure also request disarming. Confirm **Disarmed** before leaving.

| Full mission        | Vehicle and map              | Equipment and objective                                                                                 |
| ------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------- |
| Survey              | Any vehicle and map          | Follow a transect. ECHO adds acoustic scoring. Ping360 or no sonar scores transit only.                 |
| Pipeline inspection | Heavy or Standard · Pipeline | **4-axis arm + Newton** and **ECHO imaging sonar**. Track coverage and detections, then turn the valve. |
| Pipeline valve      | Heavy or Standard · Pipeline | **4-axis arm + Newton**. Grasp, turn, release and retreat.                                              |
| Pool lift           | Heavy or Standard · Pool     | **Newton gripper** or **4-axis arm + Newton**. Lift, hold, lower and release the sample.                |

The controller uses simulated navigation and known current. A valid setup can still miss a grasp. See [mission scoring](docx/subsea.md#evaluation) and [control handover](docx/communication.md#manual-and-mission-handover).

**Replay a recording.** Select **Stop recording** and wait for the save to finish. With one browser connected and the vehicle disarmed, select **Replay** and scrub the timeline. **Return to live** restores the disarmed session. **Reset** and **Apply setup** start fresh runs. [Replay guide](docx/subsea.md#record-and-replay)

<details>
<summary>View the station controls during a pipeline inspection</summary>

![Live station with the Heavy inspection, mission controls and instruments](docx/validation/live-inspection.png)

</details>

<details>
<summary>Run a finite inspection without ArduSub and open the saved trace</summary>

Choose a new output directory. The first command runs without a browser. The second opens read-only playback and requires the browser setup (`make setup` and `make viser-setup`).

```bash
make sim ARGS="--headless --task inspection --vehicle heavy --world pipeline --tool arm --sonar echo --save-echo --out ../runs/inspection"
make sim ARGS="--trace ../runs/inspection"
```

</details>

## Vehicles and maps

|                  BlueROV2 Standard                  |                BlueROV2 Heavy                 |               Scout survey AUV                |
| :-------------------------------------------------: | :-------------------------------------------: | :-------------------------------------------: |
| ![Standard model](docx/assets/readme/standard.webp) | ![Heavy model](docx/assets/readme/heavy.webp) | ![Scout model](docx/assets/readme/scout.webp) |
|                6 thrusters · default                |        8 thrusters · six-axis control         |           3 thrusters · survey only           |

Scout has no lateral thruster or tool mount. Heavy and Scout use estimated parameters. The [hardware guide](docx/subsea.md#manufacturer-models) describes the optional local models required for **Precise jaws**.

|                                 Pool                                 |                              Pipeline                               |
| :------------------------------------------------------------------: | :-----------------------------------------------------------------: |
|     ![Pool simulation scene](docx/assets/readme/maps/pool.webp)      | ![Pipeline simulation scene](docx/assets/readme/maps/pipeline.webp) |
|                           **Aquaculture**                            |                             **Harbor**                              |
|  ![Aquaculture simulation scene](docx/assets/readme/maps/farm.webp)  |   ![Harbor simulation scene](docx/assets/readme/maps/harbor.webp)   |
|                          **Offshore wind**                           |                              **Wreck**                              |
| ![Offshore wind simulation scene](docx/assets/readme/maps/wind.webp) |    ![Wreck simulation scene](docx/assets/readme/maps/wreck.webp)    |
|                               **Reef**                               |                              **Cave**                               |
|     ![Reef simulation scene](docx/assets/readme/maps/reef.webp)      |     ![Cave simulation scene](docx/assets/readme/maps/cave.webp)     |

## Sensors

|                   ECHO · forward-looking imaging sonar                    |                                 Ping360 · rotating scan                                 |
| :-----------------------------------------------------------------------: | :-------------------------------------------------------------------------------------: |
| ![Simulated ECHO returns along the pipeline](docx/assets/readme/echo.gif) | ![Polar image assembled from simulated Ping360 returns](docx/assets/readme/ping360.png) |
|                              **RGB camera**                               |                                   **Rendered depth**                                    |
|    ![Simulated underwater camera view](docx/assets/readme/camera.jpg)     |      ![Color-coded depth from the simulated camera](docx/assets/readme/depth.png)       |

Choose one sonar in **Configure**. The [ECHO fan](docx/subsea.md#imaging-sonar-and-field-evidence) spans 120° and 10 m during the Heavy inspection. The clip shows every other frame of the 5 Hz stream at 5× speed. The [Ping360](docx/communication.md#ping360) image combines a separate 12 m scan in the Standard pool. The station reports its scan bearing.

Both [simulated views](docx/subsea.md#camera-water-and-offline-rendering) use one camera pose at 19.5 s into the inspection. RGB simulates clear water and lamp illumination. MuJoCo renders aligned depth by projecting scene geometry along the optical axis. The 0–6 m color scale shows nearby surfaces in yellow and distances of 6 m or more in purple. This display scale is independent of any physical sensor range.

Open **Readings** to compare IMU angular velocity and acceleration, Bar30 pressure and DVL A50 bottom-relative velocity and altitude. Removing the DVL disables bottom tracking.

## Performance

**These figures describe the original test configurations.** The 48 live checks and archived throughput tests predate the current solver migration. See [engine commands](#engine-selection) for CPU and CUDA options.

At a **0.5 ms** physics step, **2,000 steps/s per vehicle** equals real time (1×). Real-time factor (RTF) measures simulated seconds per wall-clock second. An average of 1× can still include [late steps](docx/validation/ut27-cpu.md).

### Live station

The live tests used CFD for Standard and hull-specific estimates for Heavy and Scout. Manual control worked in **24 of 24 CPU cases** (0.993–1.001×). All **24 CUDA Graph cases** ran below the 0.8× arming threshold (0.515–0.650×), so the station blocked arming. The browser can show **Waiting** even after the pilot reports **Ready**.

![Paired CPU and CUDA Graph real-time factors after Ready for three vehicles on eight maps.](docx/assets/readme/live-matrix.svg)

Each combination had one short manual control attempt with `make sim`, Chrome and ArduSub SITL. All 48 ended disarmed with neutral motor commands. These checks covered simulated manual control only.

The live tests used an isolated snapshot of the code later published in [`a425b5e`](https://github.com/UUV-SIM/mujoco-sim/commit/a425b5e7c0ff4fe8246bd2c13a4b185a1fda5309) on Ubuntu 24.04.5 with a Ryzen 9 9950X3D and RTX 5080.

### CPU and GPU throughput

The archived 14 December 2026 replay and GPU sweep ran as fast as possible without the live controller, sensor publication or rendering. Each setting was measured once. The [single-vehicle replay](docx/validation/ut27-gpu.md#a-single-vehicle-physics) used the same motor commands and initial state in all four modes.

![Single-vehicle replay rates by CPU and GPU mode, with aggregate GPU throughput across independent worlds.](docx/assets/readme/throughput.svg)

[Native MuJoCo on CPU](docx/validation/ut27-data/gpu/physics.csv) averaged **13,633 steps/s (6.82×)**, Newton CPU 2.33×, CUDA Graph 1.66× and direct CUDA 0.11×.

**Batch throughput adds up all vehicles.** In the [one-step CUDA Graph sweep](docx/validation/ut27-gpu.md#c-independent-worlds), 16,384 worlds peaked at 11,004,219 vehicle steps/s in total. Each world averaged 672 steps/s (0.336×). Of the [batch sizes tested](docx/validation/ut27-data/gpu/worlds.csv) up to 32,768, the largest to average at least 1× per world was 2,048.

<details>
<summary>When did CUDA Graph overtake a serial CPU loop?</summary>

A [separate free-water test](docx/validation/ut27-follow-up.md#numerical-agreement-and-throughput) used five steps per graph. With one world, the CPU averaged 24,935 steps/s (12.47×) and CUDA Graph averaged 3,902 (1.95×).

The GPU first outpaced the serial CPU loop at eight worlds in the [three tested batches](docx/validation/ut27-data/follow-up/endpoints.csv). At 32 worlds the GPU averaged 121,433 vehicle steps/s in total, compared with 24,174 on CPU.

</details>

### Real2Sim and Stonefish

Both figures below use processed [DFKI BlueROV2 v3 recordings](https://zenodo.org/records/17360027) by J. Khanmeh, B. Wehbe, E. Simetti and G. Indiveri (2025), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The [20 December 2026 replay](docx/validation/r147-replay.md) compared the fixed-load DFKI R147 model on CPU and CUDA with a calibrated Stonefish 1.5 model. All three used the same 12 starts from one previously studied serpentine recording and the same six reconstructed thruster forces. The study did not control for calibration budget. All five R147 v5 profiles use full local panel pressure with Cd = 1.0 and share one effective tangential coefficient (Cf = 0.026957039455246874). They omit direct wake interception. These historical results do not validate the revised model or the unladen live Standard.

![Full 30 s RMSE for surge and sway velocity, relative depth, roll, pitch and accumulated yaw. R147 had lower errors in five measures and higher roll error.](docx/assets/readme/real2sim.svg)

**R147 had lower 30 s root mean square error (RMSE) on five of six measures. Stonefish had lower roll error.** All trajectories continued for 30 s under fully immersed conditions, even after leaving the tank bounds. R147 stayed inside on 8 of 12 starts on each device and Stonefish on 7 of 12.

![Cumulative relative depth and accumulated yaw RMSE from release through 30 s. Stonefish had lower error at 5 s and R147 at 30 s.](docx/assets/readme/dfki-replay.svg)

The result depends on the time window. Stonefish had lower depth and yaw errors over the first 5 s. Removing start `r220` reduced yaw errors for both simulators. In [eleven other 5 s windows withheld during calibration](docx/validation/r147-replay.md#transfer-to-withheld-windows), R147 had higher errors on four measures. These reused recordings cannot establish performance on new dives.

## Advanced usage

[Viewers](#pilot-bluerov2-with-mujoco-viewer-and-web-instruments) · [Remote access](#connect-from-a-mac-over-ssh) · [Engines](#engine-selection) · [MAVSDK](#run-ardusub-sitl-with-mavsdk) · [ROS 2](#optional-ros-2-sensor-bridge) · [Real2Sim](#dfki-replay-and-real2sim) · [Vehicle import](#import-a-vehicle-and-calibrate-it)

### Pilot BlueROV2 with MuJoCo Viewer and web instruments

Use `make blue` for a separate [MuJoCo viewer](docx/validation/station-mujoco.png) and [web instruments](docx/validation/station-instruments.png). Closing the viewer leaves the station running. For the native viewer alone, install dependencies with `make setup` and `make blue-setup`. The browser setup above already includes the station dependencies.

| Command                                        | View or profile                                      |
| ---------------------------------------------- | ---------------------------------------------------- |
| `make viser`                                   | Browser 3D, also the default for `make sim`          |
| `make blue ARGS="--viewer none"`               | Instruments only                                     |
| `make blue ARGS="--profile bluerov2_cad"`      | [CAD configuration](docx/validation/bluerov2-cad.md) |
| `make blue ARGS="--profile bluerov2_cad_fine"` | Finer buoyancy grid                                  |

Check **Zenoh 4/4** for the default setup. The count changes with the installed sensors. Release the sticks to center them. Momentum and buoyancy can still move the vehicle. See [controls and motion tests](docx/communication.md#viser) and [installation and release notes](docx/validation/blue-standard-release.md).

### Connect from a Mac over SSH

The web station listens on the Ubuntu loopback interface. Verify the server key on your first SSH connection, then run [UUV-SIM-Web.command](tools/UUV-SIM-Web.command) and enter the SSH target. To forward the port manually, substitute your username and hostname below.

```bash
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 user@ubuntu-host
```

Keep the terminal open and open the [station on your Mac](http://127.0.0.1:8765/). Optional Viser 3D uses the same tunnel. Press Ctrl+C to close the tunnel. The launcher reuses an existing tunnel. Keep the port private because it provides control access.

For the [read-only viewer](docx/validation/zenoh-view.png), run `make web-setup` and `make web` in the same Ubuntu X11 session as `make research`. Both viewers default to the same port. To run both, start Viser with `ARGS="--port 8766"` and update the SSH forward accordingly.

### Engine selection

All new runs use Newton 1.9.0 SolverMuJoCo with MuJoCo Warp (MJWarp) on the selected device. CPU runs capture Warp graphs automatically after two steps. The CUDA graph flags apply only to CUDA. Choose **CPU** or **CUDA** under **Configure → Device** while disarmed. Applying a device change starts a fresh run. CPU is the default. CUDA requires a visible compatible GPU. An unavailable device or an obsolete engine name stops startup. MuJoCo 4.1.0 remains a dependency for the solver, scene queries and rendering. See the [migration guide](docx/migration.md#default-cpu-engine-after-d0935b1) for ROS 2, custom vehicles and older commands.

| Goal                                     | Command or option                                                                              |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Standard pool on CPU                     | `make sim`                                                                                     |
| Original Heavy inspection controller     | `make subsea ARGS="--controller direct-force"`                                                 |
| Finite inspection with force lag on CUDA | `make subsea DEVICE=cuda ARGS="--headless --controller direct-force --out ../runs/inspection"` |
| Experimental CUDA with graph capture     | `make sim DEVICE=cuda GRAPH=1` or `make blue DEVICE=cuda GRAPH=1`                              |
| CUDA without graph capture               | `make viser DEVICE=cuda GRAPH=0`                                                               |
| Check a CUDA research session            | `make research DEVICE=cuda ARGS="--check"`                                                     |
| Independent CUDA worlds                  | `make research DEVICE=cuda WORLDS=32 ARGS="--steps 2000"`                                      |

Check the reported device and [clock](docx/vehicle-lab.md#live-gpu-timing) before arming. Direct CUDA lost the flight-controller connection in the [original trials](docx/validation/ut27-gpu.md) and a follow-up on that host. The original force allocation, trim, drag and motor lag are available on both devices. See [CPU qualification steps](docx/communication.md#cpu-qualification) and the optional [balanced schedule](docx/validation/blue-standard-phased.md#balanced-cpu-calendar).

### Run ArduSub SITL with MAVSDK

With the ArduSub build above and `make setup` complete, run the following without ROS 2. Skip `make sitl-setup` if you installed the browser station.

```bash
make sitl-setup
make sitl ARGS="--check"
make sitl
```

`--check` verifies a vehicle response without opening a window, then exits. `make sitl` starts the viewer and local firmware together.
To control the vehicle from Python, stop the previous session and use the native MAVSDK 4.5.0 bindings.

```python
from uuv_mujoco.sitl import simulation

with simulation(sim_args=["--headless"]) as (sub, process):
    print(sub.read("ATTITUDE"))
    print(sub.check_link())
```

`sub.manual(x, y, z, r)` sends one normalized manual input. Neutral is `(0, 0, 0.5, 0)`. See the [API](docx/api/python.md) and [MAVROS migration guide](docx/migration.md).

### Optional ROS 2 sensor bridge

For ROS 2 Jazzy, install colcon, rclpy, the standard sensor and navigation messages and `ros-jazzy-rmw-zenoh-cpp`. Add the bridge to a MAVSDK session with `make sitl ARGS="--ros2"` or run it from a separate shell as shown below. Use the same `ROS_DOMAIN_ID` across communicating ROS 2 nodes.

```bash
make ros2-build
make ros2 ARGS="--headless --steps 4000"
```

Zenoh is the default transport. Look for `[ros2] loaded rmw_zenoh_cpp` in the log. Before starting a subscriber or MAVROS in another terminal, run `source ros2/env.bash` from the repository root and set the same domain.

For Fast DDS, run `RMW_IMPLEMENTATION=rmw_fastrtps_cpp make ros2`. On the same host, the launcher requests shared memory for Zenoh when enough space is available. Run `bash tools/compare_transport.bash` in a fresh shell to compare all three configurations and write a CSV. See [ROS 2 transport validation](docx/architecture.md#ros-2-transport-validation) for the measurement method and limitations.

For external ArduSub SITL, use the VECTORED frame and JSON interface. `make headless ARGS="--sitl"` enables the simulator link. The default servo input is UDP 9002. Start the firmware and QGroundControl separately. To include ROS 2, run `make ros2 ARGS="--headless --sitl"`.

### Newton and Zenoh experiments

With the ArduSub build above, run `make setup`, `make research-setup` and `make research` in order.
In another terminal, run `.venv/bin/python tools/check_zenoh.py --seconds 10 --vehicle` to check the clock, sensor streams, battery estimates and vehicle state.
Run `make ros2-adapter` to subscribe from ROS 2. See [communication and validation](docx/communication.md) for configuration changes and command expiry tests.

Review the [runtime and sensor residuals](docx/architecture.md#newton-and-sensor-experiments) before selecting a profile. The experimental CFD profile produced higher relative depth RMSE than the baseline across the 12 evaluation windows.

### DFKI replay and Real2Sim

Download [DFKI recordings](https://zenodo.org/records/17360027) separately. Keep fitting and evaluation runs separate. The separate `evaluate_bag.py` replay uses a [1 ms step](docx/migration.md#default-cpu-engine-after-d0935b1). Inspect options with `.venv/bin/python uuv_mujoco/real2sim/real2sim_auto.py --help`.

- **Dynamics** — Match the [tracking point and start](docx/validation/bluerov2-cad.md#dfki-tracking-start), frame, clock and [voltage samples](docx/validation/bluerov2-cad.md#voltage-sampling-for-recorded-motion). Replay [measured motor PWM](docx/validation/bluerov2-cad.md#recorded-motion) over the same interval on each device.
- **Controller** — In SITL the firmware generates motor outputs. Compare command timing and PWM against motion. Check the [sensor clock](docx/communication.md#fixed-rate-json-sensor-replay) and [controller tests](docx/validation/blue-standard-phased.md#controller-process).
- **Evidence** — See the [R147 comparison](#real2sim-and-stonefish). The separate [CAD study](docx/validation/bluerov2-cad.md#matched-standard-six-open-loop-regression) documents its [frozen fit](docx/validation/bluerov2-cad.md#thirty-second-replay-with-a-frozen-fit) and [archive checker](docx/validation/bluerov2-cad.md#verify-a-local-archive).

The [archived evaluation](docx/validation/real2sim-score.md) scores relative depth and body angular rates. Position and linear velocity need a motion reference. The [UT27 fit](docx/validation/ut27-follow-up.md) remains experimental because it reused previously analyzed data.

### Import a vehicle and calibrate it

Select **Calibration** or run `make viser ARGS="--calibration-only"` to work offline. Choose **Create from model and bags** to assemble an input folder and review missing physical data. The [vehicle import guide](docx/vehicle-lab.md) covers ROS 2 bag checks, CPU calibration, optional CUDA screening and saved replays. The [six-motor example](docx/vehicle-lab.md#local-ardusub-and-viser) also supports local ArduSub control with the generated 3D model.

## Validation scope

- The default vehicle defines IMU and Bar30 locations. Physical mounting and measurement accuracy still require independent validation for DVL and Ping360.
- Compare [matched replays and motion references](docx/validation/bluerov2-cad.md#matched-replay-and-motion-reference) before drawing conclusions about physical accuracy.
- See the [migration guide](docx/migration.md) for competition missions, YOLO, HAN, VLA and RL training, and the original GUI.

## Branches and documentation

[Main](https://github.com/UUV-SIM/mujoco-sim/tree/main) · [Simulator development](https://github.com/UUV-SIM/mujoco-sim/tree/feature/simulator-only) · [Legacy competition code](https://github.com/UUV-SIM/mujoco-sim/tree/legacy) · [Historical checkout](https://github.com/UUV-SIM/mujoco-sim/tree/89000c154978aa106a6b4eccedf40ad01f8aa735) · [Previous main](https://github.com/UUV-SIM/mujoco-sim/tree/24708fee09e3d81d7f99d5eb29ba68616d51879e)

Write project content in English. Use `make agent-status` to inspect [local automation](context/project/automation.md). Run `make test` for regressions. For the documentation, install Doxygen and Graphviz, then run `make docs-setup` and `make docs-check BASE=origin/main`. [Developer docs runs](https://github.com/UUV-SIM/mujoco-sim/actions?query=workflow%3A%22Developer+docs%22+branch%3Afeature%2Fsimulator-only) attach the generated site.

## Repository layout

- [Shared launcher](uuv_mujoco/simulator.py) and [standalone runner](uuv_mujoco/run_uuv_mujoco.py) start station and headless sessions.
- [Station](uuv_mujoco/station/) and [subsea](uuv_mujoco/subsea/) contain controls, instruments, mission scoring and replay.
- [Scenes](uuv_mujoco/scenes/), [assets](uuv_mujoco/assets/) and [configuration](uuv_mujoco/config/) define geometry, instruments and T200 curves.
- [Physics](uuv_mujoco/physics/) and [simulation](uuv_mujoco/sim/) handle fluid loads, thrusters and stepping.
- [Bridge](uuv_mujoco/bridge/) and [ROS 2](ros2/) provide sensor output and SITL integration.
- [Real2Sim](uuv_mujoco/real2sim/) covers DFKI preprocessing, fitting and held-out replay.
- [Tests](tests/) · [Developer documentation](docx/index.md) · [Tools](tools/)
