"""Prepare and retire one local FCU, plant and telemetry subscription together."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from .pilot import _session
from .station_setup import Setup, supports_assembly
from .station_viewer import apply_frame


def joint_layout(model, motors):
    """Describe the actual state addresses, including non-physical rotor animation."""
    import mujoco

    propellers = {f"prop_{name}_j" for name in motors}
    rows = []
    for i in range(model.njnt):
        name = model.joint(i).name
        kind = mujoco.mjtJoint(model.jnt_type[i]).name.removeprefix("mjJNT_").lower()
        rows.append(dict(name=name, qpos=int(model.jnt_qposadr[i]), qvel=int(model.jnt_dofadr[i]),
                         kind="propeller" if name in propellers else kind))
    return rows


class Simulation:
    """Own a complete bench. Stage a disarmed replacement before retiring the old one."""

    def __init__(self, launch, request_stream, setup=None, generation=0):
        self.launch = launch
        self.generation = generation
        self.setup = setup or Setup()
        options = launch
        # Use a second private set of endpoints only while staging the next run.
        if generation % 2:
            options = replace(launch, sdk_port=launch.sdk_port + 1, sim_port=launch.sim_port + 2,
                              zenoh_port=launch.zenoh_port + 1, instance=launch.instance + 1)
        self.record_path = Path("logs/recordings").resolve() / uuid4().hex
        options = replace(options, record_path=self.record_path)
        with ExitStack() as stack:
            if not supports_assembly(options.engine, options.device):
                raise ValueError("Unsupported station engine or device")
            if options.engine == "newton" and self.setup != Setup():
                raise ValueError("The original Newton solver supports the stock scene only")
            if (options.engine == "legacy") != (self.setup.legacy_dt is not None):
                raise ValueError("Legacy dynamics require the legacy controller")
            from .subsea.scene import build
            # Keep self.launch unresolved so a staged replacement can select a different hull.
            profile = self.setup.resolve_profile(options.profile, options.engine, options.device)
            options = replace(options, profile=profile)
            self.scene = build(self.setup.scene_config(), profile=options.profile)
            directory = stack.enter_context(TemporaryDirectory(prefix="uuv-scene-"))
            self.path = Path(directory) / "live.xml"
            self.path.write_text(self.scene.xml)
            pilot = stack.enter_context(_session(options, self.setup))
            pilot.scene_digest = self.scene.digest
            pilot.expected_setup = self.setup
            m = self.scene.model
            pilot.propulsion_names = self.scene.hull.motors
            pilot.actuator_names = tuple(m.actuator(i).name for i in range(m.nu))
            pilot.frame_length = 2 + m.nq + m.nu
            pilot.joint_layout = joint_layout(m, pilot.propulsion_names)
            self.pilot = pilot
            request_stream(pilot.sub)
            if generation:
                self._wait_ready()
            self.resources = stack.pop_all()

    def _wait_ready(self):
        p = self.pilot
        deadline = time.monotonic() + 25.
        streams = ["imu", "bar30", "vehicle", "clock"]
        if self.scene:
            streams.append("runtime")
        if self.setup.dvl:
            streams.append("dvl")
        if self.setup.sonar != "off":
            streams.append(self.setup.sonar)
        if self.setup.tool != "none":
            streams.append("tool")
        while time.monotonic() < deadline:
            p.tick()
            if (p.phase == "Ready" and p.frame is not None and time.monotonic() - p.last_frame < .4
                    and all(p.fresh(key) for key in streams)
                    and (self.scene is None or p.runtime_identity() is not None)
                    and p.latest["vehicle"].get("armed") is False
                    and p.latest["vehicle"].get("connected") is True):
                if self.scene and len(p.frame) != 2 + self.scene.model.nq + self.scene.model.nu:
                    raise RuntimeError("Mismatched vehicle and display model")
                return
            time.sleep(.025)
        raise TimeoutError("New vehicle or sensors did not become ready")

    def close(self):
        self.resources.close()


class LiveView:
    """Draw a composed model from private render frames without integrating it."""

    _views = {"Orbit": "follow", "Side": "side", "Pool": "overview", "Tool": "tool"}

    def __init__(self, server, scene, frame=None):
        import mujoco
        from .subsea.display import Display

        self.model = scene.model if hasattr(scene, "model") else mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        if frame is None:
            mujoco.mj_forward(self.model, self.data)
        elif not apply_frame(self.model, self.data, frame):
            raise ValueError("Invalid initial render frame")
        self.display = Display(server, self.model, self.data)
        self.camera_mode = "Orbit"
        self.trail = True

    # Older clients read these observer attributes directly.
    @property
    def center(self):
        return self.display.center

    @property
    def anchor(self):
        return self.display.anchor

    @property
    def world(self):
        return self.display.root

    @property
    def pool(self):
        return self.display.pool

    @property
    def pool_center(self):
        if self.pool:
            return self.pool.center
        import mujoco
        floor = self.model.geom("pool_floor")
        plane = int(floor.type[0]) == mujoco.mjtGeom.mjGEOM_PLANE
        center = floor.pos.copy()
        center[2] = (center[2] + (0 if plane else floor.size[2])) / 2
        return center

    @property
    def preview(self):
        return self.display.preview

    def close(self):
        self.display.close()

    def view(self, mode):
        self.camera_mode = mode
        self.display.set_view(self._views[mode])

    def draw(self, frame):
        if frame is None or frame[0] == self.data.time:
            return
        if not apply_frame(self.model, self.data, frame):
            raise ValueError("Mismatched live scene frame")
        self.display.trail = self.trail
        self.display.update(self.data)
