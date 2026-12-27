# Migration guide

## Newton host loads and contacts

Existing calls to `NewtonMuJoCoStep` default to the Warp CPU device. The new keyword arguments are `device="cpu"` and `graph=False`. For direct construction on CUDA, pass `device="cuda"` and set `graph=True` to enable CUDA Graph replay. CPU capture is automatic after two warmup steps.

Call `mj_step(model, data)` as before. Read `contact_samples()` before the next step for the solved geom pairs, contact points, normals and normal forces. Use `physics.engines.warp_plant(driver, device, graph=None)` to retrieve the plant and verify its device. Pass a boolean for `graph` to check the requested CUDA Graph setting too.

## Manufacturer CAD cache and Newton diagnostics

Rebuild the [manufacturer cache](subsea.md#manufacturer-models) in a new directory. Set `UUV_SUBSEA_ASSETS` to that directory for new runs. Keep the previous cache and simulator revision together for old recordings. The new mesh ordering changes prepared file hashes and scene identities.

The API inventory now includes the existing keyword-only argument `proxy=False` on `NewtonMuJoCoStep`. Vehicle callers can keep their current arguments. Only offline single-body diagnostics such as wrench replay use `proxy=True`. This setting is independent of jaw contact quality and visual detail.

## Sensor layouts and hull profiles

Existing sensor layouts and recorded traces need no conversion. The optional final field `sensor_mounts` on `Setup` and `SceneConfig` defaults to an empty tuple. Empty layouts retain the original wire keys, model and scene digest. A [nonempty list](communication.md#sensor-mounts) becomes part of the scene identity. Use `--sensor-layout layout.json` when creating a session. Playback reads its layout from the recording. Restore factory poses and remove extra devices by applying an empty list. Enabling a primary override requires the corresponding factory instrument.

Original sensor topics keep their names. Consumers of [named measurements](api/python.md#sensor-layouts) should read by ID and delivery time. The recorder writes each new named sequence once. Use `Replay.measurements(time_s)` to recover held values between deliveries. The station clears old readings on reset. The primary mission imager binds to the source clock before its first capture, including after a session reload.

Hull selection retains the existing defaults. Heavy and Scout reject incompatible Standard-only profile fields. For diagonal delayed added mass, each linear term in kg must be below the rigid body mass and each angular term in kg m² below its smallest principal inertia. The host and resident paths enforce the same conservative bound. Contact stability still requires testing. `physics.hull.cross_momentum` accepts either diagonal coefficients or a coupled matrix in forward, left, up axes about the centre of mass. `bridge.rigid_sensors.specific_force_at` includes rotational acceleration at a mounted offset. The Zenoh publisher uses `measurement_values` for payloads and `SensorPublisher.reset_named()` to clear mounted observations.

Verify these paths with `.venv/bin/python -B -m pytest -q tests/test_station_sensor_mounts*.py tests/test_sensor_layout.py tests/test_hull_dynamics_assembly.py`.

## Standard vehicle profile selection

The shared launcher now passes `pilot.Options(profile=None)` when you omit `--profile`. The station resolves that choice for each new assembly. With the default T200 controller, the unladen Standard CAD vehicle in still water uses `bluerov2_r147_live` with Newton SolverMuJoCo on CPU and CUDA across all eight maps. Other configurations keep the previous selection. The standalone `Options()` constructor still defaults to `bluerov2_cfd`.

To retain the earlier profile, use `make sim ARGS="--profile bluerov2_cfd"`. Explicit selections persist through setup changes. An incompatible forced profile fails validation. The [fixed-load replay](validation/r147-replay.md#live-standard-and-dfki-replay) uses a separate, fully immersed model.

## One live simulator and finite missions

Use `make sim` to start the shared station. The default is Standard in the pool with Ping360 and DVL. The `viser`, `blue` and `subsea` targets use the same command parser. The last target selects the Heavy pipeline preset. Pass simulator flags inside `ARGS`, for example `make sim ARGS="--headless --out ../runs/survey"`. The former independent mission server is no longer launched from the pilot. See [mission commands](subsea.md) for scored finite runs and recorded playback. The `subsea run` and `subsea serve` subcommands use the same launcher. The `subsea matrix` benchmark uses the same finite executor and defaults to the original CPU direct-force controller. Select `--device cuda` for a GPU run or `--controller t200` for the T200 inverse curve.

The live station offers short guidance and full reference missions on the existing armed vehicle. **Return to manual** centers the sticks. A fixture change requires an idle, disarmed run and starts a new generation. A saved trace opens read-only with `--trace PATH`. Playback uses the same console. It opens the recorded scene and timeline without starting ArduSub or stepping a solver. The station keeps local field reports separate from live sensor frames.

`viser_app.main(argv=None)` accepts the shared simulator flags. `viser_scene.PoolScene` is now an import alias of `station_session.LiveView`. Existing scene construction, `view(mode)` and `draw(frame)` work through that class. The old per-client `focus` method is no longer exposed. The shared display owns camera setup and teardown.

`SensorRuntime` accepts `enable_dvl`, which defaults to true. `SensorPublisher` accepts optional keyword-only `setup` and `arm` arguments for assembly measurements. `NewtonMuJoCoStep` accepts keyword-only `composed=False`. Existing calls keep the default behavior. Pilot runtime identity and handover metadata are included in optional station logs. Existing replay bundles retain their recording format.

Use `make subsea ARGS="--controller direct-force"` for the original Heavy pipeline inspection with force allocation, drag, trim and motor lag. The controller works on either device. Live SITL requires `--dt 0.0005`. Finite direct-force trials default to `--dt 0.002` and accept 0.0001 to 0.002 seconds. Leave `--profile` unset in this mode. The pool and subsea presets choose the scene independently of the controller.

For an isolated station, set `UUV_STATION_BASE_PORT` to the first of eight unused local ports. The active and staged runs use MAVSDK offsets 0 and 1, simulation pairs 2–3 and 4–5, Zenoh offsets 6 and 7, and SITL instances 180 and 181. Choose an independent HTTP port with `--port`. Omitting the environment variable preserves the original endpoints.

## Separate local viewer and web station

`viser_app.Console(pilot, port)` now starts MuJoCo Viewer when the live station runs.
Use the keyword-only argument `viewer_mode="none"` to skip the desktop window or
`viewer_mode="viser"` to start the browser on Viser 3D. The default `viewer_mode="mujoco"`
opens the web dashboard on Instruments, even when the browser previously saved a 3D preference.
The offline calibration station never launches a renderer.

Use `make blue-setup` for local operation. Existing installations with `make viser-setup`
already include the web dependencies. The `make viser` shortcut starts in browser 3D and uses
the same profile selection as `make sim`. See [station modes](communication.md#viser) for CAD and remote options.

## Offline vehicle calibration

Existing calls to `viser_app.Console(pilot, port)` keep the live station behavior.
The new keyword-only `offline=False` accepts `True` to serve calibration without a pilot.
Use `make viser ARGS="--calibration-only"` for this mode. The [vehicle calibration guide](vehicle-lab.md)
describes the optional import file and the existing version 1 package route.

## Optional CUDA execution

The device fields on `pilot.Options` are `device="cpu"` and
`cuda_graph=None`. Existing CPU invocations need no changes. Select
`--device cuda` or `make sim DEVICE=cuda` to use MJWarp on the first
visible CUDA GPU. Graph replay is on by default for this device. Use
`--no-cuda-graph` for plain execution. A disarmed station can change **Device** under **Configure**.
Applying a change starts a new run and resets the pose. Unsupported combinations fail explicitly.

## Mounted sensor inputs

After `75d2227`, the native runtime requires a free `base_link` with rigidly attached `imu_site`, `bar30_site` and `dvl_site`. Enable the IMU, Bar30 and A50 models. When using Ping360, provide its configured mount. Preserve these sites when editing a scene. Direct ROS 2 and Zenoh use the mounted input for sensorless scenes. The mounted input ignores `ROS2_UUV_IMU_ACCEL_SOURCE` and uses motion at the IMU mount.

## Python environments with uv

Dependencies moved from the requirements files to `pyproject.toml` and `uv.lock`. Install [uv](https://docs.astral.sh/uv/) 0.13.7 or later and keep using the `make` setup targets, which accept an existing `.venv` with Python 3.12 and keep packages you added yourself. They stop without changes if the environment has another Python version. Move that environment aside first. To set up another environment, use `SIM_ENV`. The setup targets ignore `PYTHON`, which selects the interpreter only for the targets that run something. The CAD tools now use `make cad-setup`. Environments that uv creates have no `pip`, so use `uv pip check --python .venv/bin/python` and `uv pip install --python .venv/bin/python`.

## ArduSub checkout

The SITL commands and `uuv_mujoco.sitl.simulation` now default to the ArduSub build in the `thirdparty/ardupilot` submodule. `ARDUPILOT_ROOT` and an explicit path take precedence, so existing setups keep working.

## Default CPU engine after d0935b1

Create a fresh Python 3.12 environment with `make setup` and `make viser-setup`. Keep the old environment and source together for rollback. The engine used for a run is logged at startup.

Newton SolverMuJoCo uses MJWarp for every new simulation. CPU selects the Warp CPU device and automatically captures the step after two warmup ticks. CUDA selects the first visible GPU. Both devices use float32 rigid states, so historical native CPU contact and timing results need fresh comparison. Omit `--engine` or use `--engine newton-mujoco`. The retired values `mujoco`, `newton` and `legacy` fail at selection. Historical recordings retain the original solver name and physical timestamps. Opening a station trace does not start a solver.

MJWarp integrates positions in float32. At 8 m from the origin the spacing of float32 numbers is about 1e-6 m. The host-load step keeps free-body and single-slide translation in float64, except in scenes that use RK4. Default (resident) and batched runs keep state in float32, so they lose or round motion that is small against that spacing in one step. Run slow drift studies near the origin.

| Earlier use                                   | Current entry point                                                                                                 |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Standard pool, manual control or missions     | `make sim` on CPU or `make sim DEVICE=cuda`                                                                         |
| Heavy inspection with the original controller | `make subsea ARGS="--controller direct-force"`                                                                      |
| Benchmarks                                    | `.venv/bin/python -m uuv_mujoco.subsea matrix --device cpu --out ../runs/matrix`                                    |
| Direct ROS 2, custom vehicles or recorded PWM | Use the corresponding runner with `--device cpu` or `--device cuda`. Each scene must pass the Newton import checks. |
| Paired DFKI `evaluate_bag.py`                 | Select a device for the plane scene and its 1 ms step.                                                              |

The old `physics.newton_step.NewtonStep` and `physics.legacy.semi_implicit` imports have been removed. Use the [shared runtime](api/python.md#newton-and-zenoh) for assembled scenes. The hydrodynamic model named `legacy` denotes external forces. The passive MuJoCo viewer and the native renderer remain available. Neither advances a second state.

Both devices support host-evaluated loads before a single MJWarp solve. This applies to direct forces, custom vehicles and certain external profiles. It also applies when the diagonal resident hull or the resident T200 cannot evaluate an active option, such as the empirical pitch, lift and heave terms or thrust curves without current data. In that mode graph capture covers the solver only. Setting `planar_fluid_memory` on the underwater wrench runtime before step setup selects host evaluation of `PlanarFluidMemory`. Setup rejects this option with direct forces, R147 or a CPU fluid backend. With resident loads on CPU or CUDA, you can attach or detach the state after setup if the hull uses diagonal damping and has zero XY added mass. While the state is attached, the host computes the linear XY drag correction before each unpaused solve. On coupled resident hulls such as R147, attaching the state raises an error before the next unpaused solve. Attach `transverse_disk`, `body_transfer`, `tension_line` or `axial_disk` before step setup to select host loads. Resident loads raise an error for a later attachment. Setup rejects a term that the selected host path would skip. R147 rejects all four. The fully coupled added-mass calculation still requires CPU. A CUDA request cannot silently select CPU.

### Research and calibration outputs

The `vehicle_sitl`, `verify_native_sitl`, `replay_bluerov2_dfki.py` and `evaluate_bag.py` launchers accept `--device cpu` or `--device cuda` and the CUDA graph flags. CUDA screening in the vehicle lab still uses a reduced model before Newton CPU confirmation. A calibration device choice does not switch a running station.

For a new device comparison, `compare_engines.py prepare` creates `newton-cpu` and `newton-cuda` cases. Use `run --device cpu` and `run --device cuda` for the respective runs. Cohort and extension comparisons now use the CPU reference. New wrench replay outputs use `newton-cpu.txt`, `reference_sha256` and `rmse_against_newton_cpu_proxy`. Keep earlier artifacts in their original directories with their recorded identities.

For a full rollback, check out `d0935b1` in a separate worktree and install that revision's requirements. Keep the original virtual environment at its original path when restoring it because entry points can contain absolute paths. Zenoh keys and units are unchanged.

## English interface and documentation

Refresh the browser tab after updating from `ae0d98b`. The station and read-only viewer now display English labels. Select **Manual** and **Start control** to arm the local simulator. Select **Stop & disarm** or press Esc to disarm. The station URL, SSH forwarding, command identifiers, sensor keys and units are unchanged.

## Joysticks and sensor instruments

After `7ab5332`, `make viser` serves an integrated control station at its default address. Run `make viser-setup` once after upgrading and refresh any existing browser tabs. The optional Viser client connects at `/scene`. Keep the existing SSH forward. `viser_app.panel` now returns telemetry values in place of HTML. Use `Pilot.steer` for manual input. See [the control station](communication.md#viser) for controls and disconnect behavior.

## Viser and live thruster mapping

The reference commit is `549575a`. On the default BlueROV2 SITL path, VECTORED already handles the sign of the two front channels. The simulator now applies that sign once. Repeat earlier runs if horizontal thrust canceled out or sway and yaw appeared to be swapped.
Offline replay retains both standard wiring and the explicit `dfki` mapping. Check the mixer before applying this correction to other vehicles.

The MAVSDK process forwards verified FCU heartbeats to the physics process through a local socket. The physics process cuts thruster input when the last valid heartbeat is more than 2.5 s old.
The four original manual axes remain available with an optional `roll` input. Viser and motion tests start a dedicated local SITL instance. Use `make web` for the original read-only viewer.

## Native communication and power consumption

The previous baseline is `62f1d24`. The original four sensor keys and fields and the commands `make ros2` and `make research` remain compatible.
Subscribers to `uuv/bluerov2/*` must distinguish the new `clock`, `battery` and `vehicle` streams.
The battery model replaces the fixed `ROS2_UUV_MAVROS_BATTERY_*` values. Check the sign of ROS discharge current and the handling of missing charge estimates.

Use `make research` for a simulator independent of ROS 2. Run `make ros2-adapter` in another terminal to receive the same session on ROS 2 topics.
[Communication and validation](communication.md) lists the new keys, units and scope of `make transport-check`. The embedded ROS 2 compatibility path has no scheduled retirement date.

## MAVROS compatibility

At `7b15885`, `make ros2` provided MAVROS-style topics and services by default. It now starts the sensor bridge. For controllers that need the old `/mavros/*` topics or services, install `ros-jazzy-mavros-msgs` and add `--ros2-mavros-compat`. For an external MAVROS node, keep `--ros2-real-pkg-compat`. The flags are mutually exclusive.

In new code, start the simulator with `uuv_mujoco.sitl.simulation` or use `uuv_mujoco.mavsdk_client.connect_ardusub` to connect to the MAVLink port of an existing ArduSub instance. Give each client a distinct port. The client supports manual commands and status queries. Some older services have no direct equivalent. Record the active topics when comparing benchmarks.

## Compatibility policy

| Status       | Expectations                                                                          |
| ------------ | ------------------------------------------------------------------------------------- |
| Experimental | Behavior and failure conditions are under evaluation.                                 |
| Stable       | Preserve the documented calling conventions and units.                                |
| Deprecated   | Announce the replacement and planned retirement version. Keep testing existing calls. |
| Legacy       | Preserve the baseline commit and settings needed to reproduce earlier experiments.    |
| Removed      | Identify the last supported version and the replacement.                              |

## Changing a public interface

1. Register Python modules with `::: package.module` in `docx/api/python.md`. Add C++ header directories and file patterns to MkDoxy in `mkdocs.yml`. Update the Makefile preview watch paths when adding a directory.
2. Document public functions and classes in the source. Regenerate the baseline with `make docs-api` and review `git diff -- docx/api/signatures.json`.
3. For a changed or removed entry, record affected calls, alternatives, unit conversions, retirement dates and verification commands in the change history below. Explain why existing calls still work when applicable.
4. When moving a page, map the old path to the new one under `redirect_maps` in `mkdocs.yml`. Preserve permanent URLs for historical versions.
5. Run `make docs-check BASE=origin/main`. Include code, comments, the baseline and migration notes in the same change.

The check covers registered Python classes, public fields, functions and methods, plus public C++ function declarations.
Changes to physics equations, coordinate frames and voltage interpolation can leave signatures intact. Review these changes and add numerical tests.

## Change history

### Simulator-only branch

- In C++, use `#include "depth_conversion.hpp"` and `uuv_sim::pose_z_to_positive_down_depth`. The [full version](https://github.com/UUV-SIM/mujoco-sim/tree/legacy) retains competition code and headers in the `auv_buoy_vision_control` namespace. Argument order, units and sign handling are unchanged.
- Import the corresponding `sim.contracts` submodule directly in place of `bridge.sitl_contract`. The full version retains unused GUI readiness indicators, competition contact materials, older SLAM evaluation and input checks, experiment-specific sensor settings and geometry for unmounted sonar. The simulator keeps the Ping360 model and messages.
- Run `make docs-check BASE=origin/legacy` to compare APIs and `make test` to check thruster and sensor behavior.

### Standalone BlueROV2 layout

The [original project](https://github.com/UUV-SIM/mujoco-sim/tree/89000c154978aa106a6b4eccedf40ad01f8aa735) preserves competition control, perception and training, the previous GUI and earlier experiments. Use that commit for historical reproduction.

| Previous path or behavior                                | Current equivalent                                        |
| -------------------------------------------------------- | --------------------------------------------------------- |
| `uuv_mujoco/current/run_uuv_mujoco.py`                   | `make run` or `uuv_mujoco/run_uuv_mujoco.py`              |
| Pool with competition missions                           | Default BlueROV2 pool and a separate DFKI replay scene    |
| `rospkg/src/`                                            | Build only the three message packages in `ros2/src/`      |
| Eight thrusters and competition vehicle sensor locations | Six BlueROV2 thrusters and sensor locations from MJCF     |
| Standalone fallback when ROS 2 initialization fails      | Exit with an error when `--ros2` was requested explicitly |
| Earlier physics and bridge documentation                 | Run `make docs-check` to check public APIs and links      |

Verify startup with `make test` and `make headless ARGS="--steps 2000"`.

### Automated documentation

Existing calls and experiment paths from `24708fee09` remain valid. No configuration changes are required.
Start at `docx/index.md`. The site redirects `reference/` to the Python API.

## Newton and Zenoh experiments

Existing commands still work. Use `make research` for CPU integration and native transport of the four sensor streams. The initial vehicle position and both acoustic sensor mounts changed in the research pool. See [experimental conditions](architecture.md) for coordinate-dependent runs and pressure sensor density settings.

### Independent motor calculation after ff51c74

Run with `PYTHONPATH=uuv_mujoco .venv/bin/python`. Existing actuator and battery
entry points are unchanged. To evaluate a single motor without a simulation,
use the same measured voltage surface and pass signed RPM between steps.

```python
from physics.t200 import T200

motor = T200()
rpm = 0.0
for pwm in (1500, 1700, 1700, 1300):
    sample = motor.step(pwm, 14.8, 0.01, rpm, immersion=1.0)
    rpm = sample.rpm
    print(rpm, sample.thrust_n, sample.reaction_torque_nm, sample.current_a, sample.power_w)
```

The standalone axis follows native PWM. Apply mounting direction once when
converting to a vehicle frame. The adapter handles clipping, site geometry and
air scaling. Reaction torque is signed about the thrust axis. Its gain defaults
to zero. Inflow is off by default. The 40/60 ms acceleration/braking times
remain assumptions. Electrical estimates use rotor-equivalent command, even
in air. Run `python -m pytest tests/test_t200.py` to check the extraction.
