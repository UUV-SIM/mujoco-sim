# Python API

## ArduSub SITL and MAVSDK

Install the dependencies with `make sitl-setup`. From the project root, import the session manager with `from uuv_mujoco.sitl import simulation`.

::: sitl

::: mavsdk_client

## Viser and motion tests

The [BlueROV2 station](../communication.md#viser) starts a passive native viewer by default. The web station handles commands and telemetry. Viser is optional.

::: pilot

::: viser_app

::: station_viewer

::: viser_scene

::: bridge.plant_link

## Sensor layouts

Pass the [JSON list](../communication.md#sensor-mounts) or a tuple of frozen `SensorMount` objects to `Setup(sensor_mounts=...)` or `SceneConfig(sensor_mounts=...)`. Each entry has `id`, `kind`, `position_m`, `quaternion_wxyz` and optional `role`. Camera entries also accept [`camera_mode` and `camera_water`](../communication.md#mounted-optical-rgb). The wire format omits both fields for the default light mode. The parser returns an immutable tuple. A setup change replaces the complete list. Omitting `sensor_mounts` in a reconfiguration keeps the existing entries. Send `[]` to remove them.

```python
import json
from pathlib import Path
from uuv_mujoco.sensor_layout import parse_sensor_layout, sensor_layout_wire
from uuv_mujoco.station_setup import Setup

mounts = parse_sensor_layout(json.loads(Path("layout.json").read_text(encoding="utf-8")))
setup = Setup(sensor_mounts=mounts)
assert Setup.parse(setup.wire()) == setup
assert setup.scene_config().sensor_mounts == mounts
print(json.dumps(sensor_layout_wire(mounts)))
```

The native Zenoh topic is `uuv/bluerov2/sensor_<id>`. The finite observer exposes `named_samples[id]` and `measurements["sensor_" + id]`. Packets include `id`, `kind`, `role`, `run`, `epoch`, `generation`, `seq`, `valid`, `frame`, `units`, `values`, `capture_s`, `arrival_s` and `delivered_s`. Use the device sequence within its run, discard old generations and check validity before using values. The original channels remain available. The station sends named readings in `sensor_samples` and fetches JPEGs separately while the details panel is open.

## Newton and Zenoh

::: physics.engines

Use `uuv_mujoco.assembly_runtime.open_assembly(config, device="cpu")` for a scoped station assembly. The context manager accepts `device="cuda"` and `controller="direct-force"`. The T200 controller requires a 0.5 ms step. The public `uuv_mujoco.subsea.plant.Plant(config, device="cpu")` selects direct motor forces with lag. Close it after use. Neither entry point selects a second integrator.

The engine identifier is `newton-mujoco`. The engine policy rejects retired identifiers. A read-only recording exposes its original runtime metadata independently of that policy.

::: physics.newton_mujoco_step

::: bridge.zenoh_sensors

::: zenoh_vehicle

## Sensor runtime and shared clock

::: bridge.sensor_runtime

::: bridge.rigid_sensors

::: bridge.free_joint_input

::: bridge.simulation_clock

::: bridge.ping360_inbox

## Power consumption

::: bridge.battery

## T200 thrusters

The real-time and offline paths handle voltage differently. When comparing logs, record the path and the effective voltage used for each run.

### Real-time voltage interpolation

::: sim.physics.thruster_performance_loader

### Transient response to normalized commands

::: sim.physics.thruster_dynamics

::: physics.t200

::: physics.hull

::: physics.displacement

### Offline curve at a single voltage

::: physics.thruster_performance

## Inertial measurement unit

::: bridge.imu_sensor_model

## Bar30 pressure sensor

::: bridge.bar30_sensor_model

## A50 Doppler velocity log

::: bridge.dvl_a50_sensor_model
