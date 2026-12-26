# Subsea missions

Follow a pipe, detect coating defects in forward-looking sonar returns, grip a passive handle and turn it through 90°. You can run the scored controller from the live pilot or use a finite headless run. Both use the same reference and contact criteria. The live station keeps the current vehicle, clock and run identifier when you change control source.

![Heavy inspecting the pipeline in the live station](validation/live-inspection.png)

## First run

Install the [station dependencies and local ArduSub firmware](communication.md#viser). From the repository root, run `make sim`. It uses the ArduSub build in `thirdparty/ardupilot`, or the checkout in `ARDUPILOT_ROOT`. Open [the loopback station](http://127.0.0.1:8765/) in a WebGL-capable browser. The initial scene is Standard in the Pool. The shortcuts `make blue`, `make viser` and `make subsea` select a native viewer, browser 3D or the Heavy inspection preset. Use `ARGS="--port 8790"` to choose another browser port. Separate live sessions also need separate SITL and Zenoh ports.

With T200 control and no profile override, the bare Standard CAD vehicle uses [R147 live dynamics](validation/r147-replay.md#live-standard-and-dfki-replay) in still water on all maps with Newton SolverMuJoCo. Use `make sim DEVICE=cuda GRAPH=1` to run the same model on CUDA. The station checks the clock before allowing control. A working C++17 compiler accelerates the CPU calculation. If compilation fails, the slower NumPy calculation can miss real-time deadlines.

### Change a scene

The station chooses the physics profile again after each setup change. Adding a tool, enabling a current, or choosing a different vehicle leaves the unladen R147 configuration. An explicit override such as `make sim ARGS="--profile bluerov2_cfd"` persists across setup changes. An incompatible forced R147 configuration is rejected.

While ready and disarmed, select **Configure**. Choose the vehicle, manipulator, sonar, DVL, map, **Device** (CPU or CUDA), full mission and seed. **Apply setup** creates a new disarmed run. **Reset** repeats the current setup from its initial state. Changing cameras or returning to manual leaves the current physical state intact.

[Earlier setup screen with the retired solver menu](validation/live-setup.png)

| Full mission        | Required setup                                                 | What the controller does                                                                                           |
| ------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Survey              | Any map and vehicle                                            | Track the structure or cross the transect. With Ping360 or no sonar, score transit only. ECHO adds acoustic gates. |
| Pipeline inspection | Pipeline, Standard or Heavy, 4-axis arm + Newton, ECHO         | Survey the pipe, report defects, approach the handle and perform the valve task.                                   |
| Pipeline valve      | Pipeline, Standard or Heavy, 4-axis arm + Newton               | Close both jaws, turn the handle, release and retreat.                                                             |
| Pool lift           | Pool, Standard or Heavy, Newton gripper or 4-axis arm + Newton | Grip the free sample, lift, hold, lower and release.                                                               |

A supported combination can still fail the physical gates. In particular, the Standard with a straight arm can miss the lift. **Precise jaws** requires the manufacturer contact assets. A missing DVL leaves bottom tracking unavailable. Expand **Water current · m/s** to set East, North and Up independently from −3 to 3 m/s. **Zero** clears all three pending values. With **ECHO imaging sonar** selected, set **Range · m**, **Rate · Hz** and a 5° or 20° downward tilt. The range must exceed 0.2 m and can reach 200 m. The maximum rate is the lower of 25 Hz and 750 divided by the range in metres, allowing a full two-way return. For example, 150 m permits up to 5 Hz. **Apply setup** commits these choices to the next disarmed run. Equivalent command-line options are `--current E N U`, `--range`, `--hz` and `--echo-tilt`.

Open **Manipulator** or **Gripper** to inspect the nominal jaw gap in millimetres and **Contact** in newtons. The latter sums jaw normal forces reported by the solver. A dash means unavailable. Contact alone does not establish a successful two-jaw grasp.

### Start and interrupt a mission

1. Choose **MANUAL**, then **Start control**. Wait for the armed state, fresh instruments and neutral jaws. Start near the route origin for full survey coverage. A handover partway along the route can miss the first bins.
2. Select **Mission**, choose the **Full** entry for your setup and select **Start mission**. Watch the stage and XYZ target. Survey and inspection report coverage and detections. The six-second survey line and right yaw scan are separate guidance exercises.
3. To take over before completion, select **Return to manual**. Starting again begins a new evaluation at the current pose. It does not rewind the scene. **Stop & disarm** or Escape ends control. Check for a confirmed disarm after completion, failure or interruption.

Keep the controlling tab visible. Missing acknowledgments, delayed feedback or a mode change can end guidance. CUDA requires a measured real-time factor of at least 0.8 before control starts. Cold compilation, a busy GPU or software rendering can prevent a run from meeting this gate. See [control and lease checks](communication.md#manual-and-mission-handover).

For CPU raster output on headless Linux with Mesa EGL, set the following in the launch shell. These settings hide CUDA. Finite missions that do not render images need no GL context.

```bash
export CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## Manufacturer models

The [Blue Robotics technical reference](https://bluerobotics.com/learn/technical-reference/) supplies hardware models. Keep the following ZIPs in a local archive directory. Use the exact file names. `hardware.py` checks SHA-256 before conversion and fails on a changed revision. Review a newer archive's axes, revision and component identities before accepting a new digest.

| Hardware                | Original file                                                                                               |
| ----------------------- | ----------------------------------------------------------------------------------------------------------- |
| Newton R3               | [NEWTON-GRIPPER-ASM-R3-PUBLIC.zip](https://cad.bluerobotics.com/NEWTON-GRIPPER-ASM-R3-PUBLIC.zip)           |
| Newton mount            | [NEWTON-MOUNT-ASM-R1-PUBLIC.zip](https://cad.bluerobotics.com/NEWTON-MOUNT-ASM-R1-PUBLIC.zip)               |
| Heavy frames and floats | [BROV2-HEAVY-FILES.zip](https://cad.bluerobotics.com/BROV2-HEAVY-FILES.zip)                                 |
| Vertical thrusters      | [T200_THRUSTER_BR-100545_BR-100228.zip](https://cad.bluerobotics.com/T200_THRUSTER_BR-100545_BR-100228.zip) |
| ECHO                    | [SONOPTIX-ECHO-PUBLIC.zip](https://cad.bluerobotics.com/SONOPTIX-ECHO-PUBLIC.zip)                           |
| Lumen R3                | [LUMEN-LIGHT-R3-PUBLIC.zip](https://cad.bluerobotics.com/LUMEN-LIGHT-R3-PUBLIC.zip)                         |

`make cad-setup` adds Pooch for the download and Gmsh 5.0.0 for the ECHO STEP file. `fetch-cad` downloads the six archives, checks their digests and reuses valid files. `prepare-cad` works offline. The remaining instruments and kits use the published STLs. Detailed meshes are optional local data. Do not put the archives, converted assets or field bags in Git.

```bash
make cad-setup
.venv/bin/python -m uuv_mujoco.subsea fetch-cad ../archives
.venv/bin/python -m uuv_mujoco.subsea prepare-cad ../archives --out .subsea-assets
.venv/bin/python -m uuv_mujoco.subsea serve --jaw-contact cad
```

Prepare the cache on Linux x86-64. Gmsh meshes the ECHO differently on macOS, so a cache built there fails verification. A finished cache can be copied to other machines.

Prepare caches again if they were built before `fetch-cad` was added. With an old cache, even a default session exits with `Prepared asset hash mismatch for catalogue.json`. Move the old cache aside to start without it, or to rebuild in the same place, because `prepare-cad` needs a new output directory. Recordings made with an old cache do not match a rebuilt one. To replay them, use a revision from before `fetch-cad` was added, together with the old cache.

An external cache can be selected with `UUV_SUBSEA_ASSETS`. The simulator uses the cache automatically when available. `--jaw-contact cad` requires it. `--jaw-contact fast` retains the visual model and uses a smaller collision envelope. `--simple` selects lightweight visuals. Check `hardware` and `precise_jaws` in each result before comparing runs.

![Archived view of Newton from the tool-mounted camera and Viser](validation/subsea-jaws.png)

The [Newton gripper](https://bluerobotics.com/store/thrusters/grippers/newton-gripper-asm-r2-rp/) has two pivoting, interleaved jaws with a coupled pin and slot. The CAD collision option partitions three stepped sections per jaw into convex pieces. This preserves the serrated contact surfaces and window openings without using a single convex hull across the gap. The reported gap follows nominal piston travel. Actual clearance depends on where the object touches the teeth. Grip is the sum of contact normal forces.

The Standard keeps its registered hull. The Heavy uses kit parts with estimated mounting offsets. The four-axis arm is a configurable reference mechanism with yaw, shoulder, elbow and roll. Its links have simple collision bodies. Each link sees its own current-relative velocity and buoyancy, with an approximate projected drag area in link axes. The vehicle is trimmed once at the initial pose. Link motion, tool reaction and object contact then act through the same Newton SolverMuJoCo step. The test bar and valve move through contact. Neither is attached to the gripper by a scripted constraint.

## Record and replay

Select **Record** before taking control to capture manual input, a full mission and the handover in one trace. **Stop recording** finalizes the recording under `logs/recordings/<run>/`. The recorder accepts one destination per run and preserves earlier directories. Wait until the recording is saved and the vehicle is disarmed. With one browser connected, select **Replay**. Use **Play**, **Pause** and the timeline to inspect the recorded state. Choose **Speed** to play at 0.25×, 0.5×, 1× or 2×. This changes only the playback clock. Recorded timestamps, delivery order and contact samples stay fixed. **Return to live** restores the disarmed session. The playback controls cannot steer the vehicle.

![Read-only replay with recorded instruments and timeline](validation/live-replay.png)

To open a saved trace from a new station, use `make sim ARGS="--trace PATH"`. This mode starts no SITL or physics loop. A trace recorded before the pipeline was shortened retains the original 21 m valve location, timestamps and observations. Playback never rescales those coordinates or stretches the recorded time. The older commands also accept the following forms.

```bash
.venv/bin/python -m uuv_mujoco.subsea run --task lift --vehicle standard --tool gripper --out ../lift
.venv/bin/python -m uuv_mujoco.subsea run --task lift --vehicle heavy --tool arm --out ../arm-lift
.venv/bin/python -m uuv_mujoco.subsea run --task inspection --vehicle heavy --save-echo --out ../inspection
.venv/bin/python -m uuv_mujoco.subsea serve --trace ../inspection --port 0
```

`run` selects the common assembly and a 0.5 ms physics step. Newton SolverMuJoCo defaults to CPU and accepts `--device cuda`. On both devices, `--controller direct-force` uses a 2 ms step by default offline and the 0.5 ms station step live. Commands use a nominal 20 ms interval. The controller reads simulated navigation state. It allocates a bounded wrench to named site motors. The T200 path inverts the steady thrust curve and applies RPM dynamics. Direct-force control uses the original fixed trim, drag and 55 ms first-order motor lag. The four-axis arm and gripper have their own channels. The controller receives polar sonar intensities and vehicle pose for tracking. Only the scorer reads the hidden defect locations.

Add `--sensor-layout layout.json` to `make sim` arguments or to `subsea run` and `subsea serve` for a [custom sensor layout](communication.md#sensor-mounts). The trace keeps the resolved poses and the delivered packets under `sensor_<id>`. Playback uses the recorded layout. Omit the flag with `--trace`.

The recorder saves `manifest.json`, `trace.npz` and `result.json`. The manifest identifies source files, scene geometry, hardware settings, sample times and acoustic returns. Playback validates the recording, resolves its scene and checks the compiled input digest. Restore the same CAD revision to open a recording made with manufacturer hardware. Time interpolation is for display. Contact forces and available sensor packets come from recorded samples. Live traces retain raw ECHO returns. For finite runs, `--save-echo` keeps lossless float32 arrays. Without that option the station recomputes each return at its recorded capture pose and checks the intensity digest.

| Profile    | Capability and constraints                                                                                                                                                              |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `standard` | Six thrusters. Surge, sway, heave, roll and yaw. Pitch depends on trim, speed and payload.                                                                                              |
| `heavy`    | Eight thrusters. Full wrench allocation and a reference four-axis arm.                                                                                                                  |
| `scout`    | Three-thruster survey AUV with a [SPARUS II](https://iquarobotics.com/sparus-ii/) size and mass reference. Assumed inertia, drag, drive and geometry. No lateral thruster or arm mount. |

All three controllers use the known uniform current to compensate for drag. The Scout also steers upstream and anticipates passive sideways drift during braking. It finishes the transition back to the terminal course one lookahead distance before braking. A physical vehicle would need a current estimate.

| Environment | Testable scene content                                                      | Reference mission                  |
| ----------- | --------------------------------------------------------------------------- | ---------------------------------- |
| `pool`      | Tank, pole targets and a loose bar                                          | Survey or lift, retain and release |
| `pipeline`  | Main and branch lines, flanges, saddles, partial burial, defects and handle | Survey, inspection or valve        |
| `farm`      | Curved net, frames and moorings                                             | Structure tracking                 |
| `harbor`    | Berth and piles                                                             | Acoustic transect                  |
| `wind`      | Offshore foundation and protection works                                    | Acoustic transect                  |
| `wreck`     | Broken hull sections and debris                                             | Acoustic transect                  |
| `reef`      | Rock and branching reef features                                            | Acoustic transect                  |
| `cave`      | Submerged rock passage                                                      | Acoustic transect                  |

## Imaging sonar and field evidence

The [Sonoptix ECHO](https://bluerobotics.com/store/sonars/imaging-sonars/sonoptix-echo/) profile on the shared runtime uses 192 bearings, 384 range bins and seven elevation samples at 5 Hz over 0.2–10 m. The finite direct-force profile defaults to 256 bearings, 512 bins and nine elevation samples at 10 Hz. The near preset spans 120° at 700 kHz. Beyond 30 m the far preset uses 90° at 400 kHz. Frequency identifies the preset. The current approximation uses configurable attenuation, incidence, surface response, beam spreading, seeded speckle and noise. Each elevation sample contributes a first intersection. Multiple bounce paths, instrument processing and range-dependent firmware gain remain unmodelled.

Open the **ECHO** tab to read the delivered frame’s range, field of view, configured rate, frequency, beam count and range bins. The instrument rate elsewhere on the panel reflects received messages. Adjust **Gain** from −18 to +30 dB, enable **−42 dB threshold** to suppress weaker returns before applying gain, or select **Mono**. These choices change the displayed fan only. The controller, saved intensities and detections keep the same source observations.

The simulation timestamps capture and delivery separately. The two-way time is twice the configured range divided by the sound speed. Polar arrays stay linear when the display palette or threshold changes. Sonar and DVL exclude group 4 display geometry and group 5 water. The DVL rejects a first return from the vehicle or a moving body. No ray is recast through an occluder.

To compare bags locally, use the paired video and data files from [SOLAQUA](https://data.sintef.no/feature/fe-a8f86232-5107-495e-a3dd-a86460eebef6). See the [dataset paper](https://arxiv.org/abs/2504.01790) for the field setup. The reader needs no live ROS installation.

```bash
make research-setup
.venv/bin/python -m uuv_mujoco.subsea field \
  ../field/2024-08-22_14-06-43_video.bag \
  ../field/2024-08-22_14-06-43_data.bag --out ../field-review
.venv/bin/python -m uuv_mujoco.subsea serve --field-review ../field-review
```

Place both generated HTML files in `.subsea-assets/field-review/` for automatic discovery by the live Make targets, or pass `--field-review` explicitly. Use trusted local reports. The server exposes only `timeline.html` and `comparison.html` from this folder.

Open **Field data** to scrub through measured images, matched synthetic frames and timestamp-aligned optical previews. The numerical report and example arrays remain available offline. Only the two generated HTML files are exposed by the station. Use a trusted output directory.

In this recording, 516 of 592 processed 1024 × 256 ECHO frames matched a locked net-distance estimate. Nearest optical frames covered all 516 matches within 24.54 ms. The synthetic comparison assumes a 10 m range, a 5° downward tilt and normal incidence in azimuth. The recorded range, gain, time offset, beam orientation and extrinsics are unknown. The images are independently scaled for display.

The first 258 matched frames selected a −42 dB display floor. On the remaining 258, the mean absolute error in the zero-pixel fraction fell from 0.98524 to 0.00240. The **raw normalized row-energy profiles still differed by 0.850 in mean total variation**, where 0 means identical and 1 means disjoint. A similar background fraction does not establish range or amplitude accuracy. Adjacent frames are correlated. Use a separate deployment for independent evaluation.

## Camera, water and offline rendering

In **Camera**, select **RGB** and enable **Underwater optics**. The **Water** selector offers Default, Clear, Coastal and Dark. Default follows the launch profile. **Lights** switches the simulated lamps on or off. These display settings leave the scene’s waterline, buoyancy, pressure and sonar unchanged. Depth and recorded RTX frames bypass these controls.

Select `subsea_cam` for the mounted forward view. The station also offers a virtual comparison view at 70° horizontal field of view. The mounted camera is a pinhole approximation to the [Blue Robotics low-light camera](https://bluerobotics.com/store/sensors-cameras/cameras/cam-usb-low-light-r1/). The mount points down 10° and uses 50.53° vertical field of view. The two [Lumen R3](https://bluerobotics.com/store/thrusters/lights/lumen-r2-rp/) emitters use the nominal 1,500 lm, 5,700 K and 135° specifications. The light axes and optical pose come from the same sample as the depth image.

```bash
.venv/bin/python -m uuv_mujoco.subsea render ../inspection --renderer native \
  --camera subsea_cam --time 12 --water coastal --out ../front
.venv/bin/python -m uuv_mujoco.subsea render ../inspection --renderer native \
  --camera valve_cam --time 26 --seconds 10 --fps 24 --out ../valve
.venv/bin/python -m uuv_mujoco.subsea render ../inspection --renderer usd \
  --camera valve_cam --time 26 --seconds 10 --fps 24 --out ../stage
```

Select `clear`, `coastal` or `dark` water and optionally `--no-lamps`. Use even dimensions between 64 × 64 and 1920 × 1080. A positive clip duration requires FFmpeg with libx264 for RGB video. The native path uses MuJoCo RGB and metric depth, with separate unshadowed lamp approximations. Live simulation uses this lightweight path even when RTX is installed. The station can also decode pre-rendered RTX frames with OpenCV. `usd` exports an animated stage and a sibling `materials` directory. Move them together.

The optional [Newton 1.9.0 RTX viewer](https://newton-physics.github.io/newton/1.9.0/guide/visualization.html#rtx-viewer) needs its own compatible NVIDIA environment. The isolated setup uses `usd-core==26.11`, `newton-usd-schemas==0.9.0`, `ovstage==0.3.0.1791986420`, `ovrtx==0.6.0.1791947691` and `pyglet==2.1.19`. Install these in a dedicated rendering environment with the repository's pinned Newton and Warp. NVIDIA packages are available from `https://pypi.nvidia.com`. Make the GPU visible only to the offline process. MuJoCo also needs an offscreen backend for depth. Use a free GPU, with the capture environment kept separate from flight trials.

```bash
python -m uuv_mujoco.subsea render ../inspection --renderer rtx --samples 6 \
  --camera valve_cam --time 26 --seconds 10 --fps 24 --out ../rtx-valve
```

### Add synchronized RTX playback

To generate a local reference bundle, use the same manufacturer cache and simulator revision in both environments. Create the trace first in the CPU environment. The two render commands use the dedicated Newton RTX environment.

```bash
.venv/bin/python -m uuv_mujoco.subsea run --task inspection --out ../bundle/trace
python -m uuv_mujoco.subsea render ../bundle/trace --renderer rtx --samples 4 \
  --camera chase --time 0 --seconds 10 --fps 24 --out ../bundle/chase
python -m uuv_mujoco.subsea render ../bundle/trace --renderer rtx --samples 4 \
  --camera valve_cam --time 26 --seconds 10 --fps 24 --out ../bundle/valve
make subsea ARGS="--reference ../bundle"
```

Keep the recording in `trace/` and each clip's `render.json` and `video.mp4` in its named folder. With the station disarmed, select **Details** and choose **Pipeline RTX** or **Valve RTX**. The viewer checks the scene, trace and video digests. The examples cover 0–9.958 s and 26–35.958 s at 24 fps. The 3D pose, recorded contacts and most recently delivered ECHO return use the same timeline. Check the actual recording bounds before exporting a clip from a different run.

### Renderer details

The OpenUSD export preserves body transforms and local lamp offsets. During Newton replay, the adapter sends absolute transforms directly to moving meshes and disk lights. This prevents stale leaf poses in a rendering-only OVStage. Geometry offsets are already baked into mesh vertices. The camera transform includes roll. The adapter pins two private viewer hooks to 1.9.0. A missing GPU, an incompatible renderer or a failed readback stops the export. The RTX stage uses material textures, disk lights and environment lighting. Underwater attenuation and backscatter are applied once in linear RGB using the submerged ray distance. Scattering coefficients, particle motion, LED exposure and vignetting are illustrative. Validate lens refraction, spectral response and illumination against physical references before making photometric claims.

The initial shader build can take several minutes. Keep the renderer cache between runs. On an idle, dedicated RTX device, use the following optional check to move a test object twice and verify the pixels returned by the same renderer. The default test suite leaves the GPU untouched for this check.

```bash
UUV_TEST_NEWTON_RTX=1 python -m pytest -q tests/test_subsea_stage.py::test_gpu_retained_mesh_moves_in_the_image
```

The image exporter saves the first source image, axial depth in metres, processed RGB, per-frame optical poses and timing, intrinsics and an output digest. `subsea_cam` is the onboard optical sensor. `observer`, `chase`, `overview` and `valve_cam` are diagnostic cameras. `tool_cam` and `jaw_cam` follow the tool. The `wrist` view is an external inspection view rigidly mounted on the hull.

## Evaluation

```bash
.venv/bin/python -m uuv_mujoco.subsea matrix --out ../benchmark
.venv/bin/python -m uuv_mujoco.subsea matrix --cross-current --out ../matched-current
.venv/bin/python -m uuv_mujoco.subsea run --task survey --vehicle scout \
  --world farm --current 0 0.10 0 --seed 31 --out ../cross-current
.venv/bin/python -m pytest -q tests/test_subsea_*.py
```

`matrix` writes the complete run list and gates to `protocol.json` before execution. `suite.json` includes failures. A correct refusal or a failed negative control is an expected outcome. The default matrix uses lightweight hull visuals. If installed, the CAD jaw contacts remain active. Check optional test skips for CAD, OpenUSD and software EGL.

| Cases                 | Same criterion across the eligible vehicles                                                                                                                                                 |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 30 structure surveys  | Standard, Heavy and Scout on the pipeline and farm with five seeds. At least 90% structure coverage, median true standoff error below 0.25 m and final error below 0.25 m.                  |
| 30 acoustic transects | All three vehicles on the other five survey maps with two seeds. At least 90% return-supported route coverage and eight projected cells observed again on another ping. Same end tolerance. |
| 6 lifts               | Heavy with each tool, at three initial offsets. Lift at least 0.10 m, hold for 3 s and return the sample within 0.02 m of its original height.                                              |
| 3 valve runs          | Heavy at three offsets. Contact with both jaws, 90° within 5°, hold for at least 2 s after release and retreat at least 0.50 m.                                                             |
| 3 integrated runs     | Heavy tracks the pipe and meets the valve gates. Every visible simulated defect must be found without a false positive.                                                                     |
| 4 negative controls   | Lock the valve, remove jaw contact, raise resistance to 50 N m or leave the gripper open. Each must fail its task.                                                                          |

The separate `--cross-current` protocol repeats each configuration at zero flow and ±0.10 m/s in the world Y direction for seeds 31 and 73. It uses full visual profiles and the locally available hardware. This gives 126 surveys across seven maps and three vehicles, plus 12 integrated inspections across both ROVs. The three flow conditions within each group share the map, vehicle, sensor seed, start and acceptance gates. These are selected stress cases, including development seeds.

The reference speed remains 0.68 m/s. The Pool survey ends at x = 1 m. Pipeline ends its survey at x = 13.75 m, then inspection approaches the grip position at x = 13.915 m for a valve at x = 14.7 m. The other routes end at x = 20 m. Pipeline uses 55 bins of 0.25 m each. The valve, arm, pipe diameter and contact dimensions retain their physical scale. The new route shortens travel without accelerating the physics clock. A historical 45.712 s inspection of the 21 m layout should be compared by phase and distance. The current finite Heavy inspection from the origin lasts about 36.52 simulated seconds.

Use a 5° downward mount for structures or try a 20° downward mount for seabed transects. The transect scorer requires two adjacent bearings above 0.0002 beyond 0.9 m to credit a 25 cm route bin. This measures sampling along the route, without claiming full-area mapping accuracy. The structure detector accepts a candidate only when its projected beam footprint along the pipe fits a 25 cm interval. It requires at least four distinct observations spanning at least 0.55 m along the route before confirming a protrusion. The implementation projects the centre of each beam using the recorded sensor attitude. It has no access to the elevation of an individual reflection.

The worlds are controlled fixtures. The farm uses a solid effective net with decorative lines. The pipeline defects represent visible protrusions. Entanglement, internal corrosion and leak physics are outside these tests. The reference uses submerged rigid-body dynamics, uniform current and estimated drag. It establishes repeatable execution across layouts without demonstrating hardware performance or superiority over other simulators.

## Measurements still needed

1. Register the actual four-axis links, joint limits, masses, centres of buoyancy, mount strength and cable clearance. Check the Heavy bracket positions and loaded trim with the arm extended and folded.
2. Measure force across the Newton stroke at the tooth tips and middle of the jaw. The preliminary middle-position simulation overestimated the nominal combined force by about 10%. Validate wet friction, motor limits and compliance with an instrumented sample.
3. Recover the sonar range, gain, extrinsics and time offset. Validate absolute return position and shadow extent in a separately recorded scene. Preserve the unmodified field arrays.
4. Measure the lamp beam in water, camera response, housing refraction and visibility using a known target. Compare images at the same exposure and physical pose.
5. Identify the third-party hull dynamics and repeat the surveys with estimated state and flow, held-out currents and independent maps. Keep failed runs and report per-vehicle limitations.

## Finite mission runs

Finite runs accept the `survey`, `inspection`, `lift` and `valve` fixtures. These commands invoke the common assembly directly, create a recording and exit when the selected mission finishes. They do not open the station GUI or run ArduSub SITL.

```bash
make sim ARGS="--headless --out ../runs/pipeline-survey --task survey --world pipeline --vehicle scout --no-sonar"
make sim ARGS="--headless --out ../runs/pipeline-inspection --save-echo --task inspection --world pipeline --vehicle heavy --tool arm --sonar echo"
make sim ARGS="--headless --out ../runs/pool-lift --task lift --world pool --vehicle heavy --tool gripper --no-sonar"
make sim ARGS="--headless --out ../runs/pipeline-valve --task valve --world pipeline --vehicle heavy --tool arm --sonar echo"
```

The Scout example scores transit. Replace `--no-sonar` with `--sonar echo` for acoustic scoring. Use a new output directory for each run. The exit code is zero for a passing evaluation and one for failed mission gates.

The matrix uses the same mission runner and records the solver, device and controller separately in `protocol.json` and `suite.json`. Its default is direct-force control on CPU. Use a fresh directory for each comparison.

```bash
.venv/bin/python -m uuv_mujoco.subsea matrix --out ../runs/direct-cpu
.venv/bin/python -m uuv_mujoco.subsea matrix --device cuda --out ../runs/direct-cuda
.venv/bin/python -m uuv_mujoco.subsea matrix --controller t200 --out ../runs/t200-cpu
```

Add `--cross-current` to select the paired current scenarios. Offline evaluation does not exercise the browser, operator lease, ArduSub link or paced deadlines.
