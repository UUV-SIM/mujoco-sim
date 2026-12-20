"""Run finite and interactive mission controls on the common physics clock."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from time import perf_counter
from uuid import uuid4

import mujoco
import numpy as np

from .arm import Arm
from .mission import Mission
from .plant import Allocation
from .record import Recorder
from ..assembly_runtime import advance_assembly, open_assembly
from ..physics.hull import damping_coefficients


class CommonMissionPlant(Allocation):
    """Mission allocation backed by the station step and its contact solver."""

    def __init__(self, args, initial, runtime, physics):
        scene, arm = args.assembly, args.arm
        curve = physics.thruster_actuator_runtime.perf_cfg
        if not curve.get("active") or not curve.get("direct"):
            raise ValueError("T200 inverse curve unavailable")
        forces = np.asarray(curve["force"])
        order = np.argsort(forces)
        self.forces, self.pwm_curve = forces[order], np.asarray(curve["pwm"])[order]
        self.wrench_runtime = physics.underwater_wrench_runtime
        self.identity = dict(args.runtime_info)
        self.identity.setdefault("run", uuid4().hex[:16])
        self._configure(scene)
        self.model, self.data = initial.model, initial.data
        self.arm = arm if arm is not None else Arm(self.model, "none")
        self.runtime = runtime
        self.enabled = False
        self.demand = np.zeros(len(self.channels))
        if arm is None:
            self.arm.contact_samples = getattr(runtime.mujoco, "contact_samples", None)
            self.arm.contact_data = getattr(runtime.mujoco, "contact_data", None)
            if runtime.mujoco is mujoco:
                runtime.native_contact_data = self.arm.contact_data = mujoco.MjData(self.model)

    @property
    def tick(self):
        """Count completed integrations at the solver guard, including contacts."""
        return self.runtime.contact_counts["steps"]

    def surface_at(self, site):
        wrench = self.wrench_runtime
        hyd = wrench.hydrodynamics
        if hyd.free_surface.active:
            return float(hyd.water_environment_runtime.surface_height_world_m(
                self.data.site(site).xpos, self.data.time))
        return float(wrench.water_surface_z)

    def drag(self, body_velocity):
        """Use the active fully immersed steady drag law for controller feed-forward."""
        if hasattr(self.runtime, "legacy"):
            return self.runtime.legacy.drag(body_velocity)
        v = np.asarray(body_velocity, dtype=float)
        if self.identity["profile"].startswith("bluerov2_r147"):
            model = self.wrench_runtime.cpu_fluid
            return model.evaluate(np.eye(3), v, np.zeros(6), np.zeros(3))["wet"]
        scale = np.ones(6)
        linear, quadratic = damping_coefficients(self.wrench_runtime.hydrodynamics, v, scale, scale)
        return -(linear + quadratic * np.abs(v)) * v

    def reset(self):
        raise RuntimeError("Start a new assembly run to reset physics, clocks and sensor history")

    def enable(self):
        if self.arm.jaws:
            self.runtime.payload.enable()
        self.enabled = True

    def stop(self):
        if self.arm.jaws:
            self.runtime.payload.stop()
        self.enabled = False
        self.demand.fill(0.)
        if hasattr(self.runtime, "legacy"):
            self.runtime.legacy.set_forces(self.demand)
        if not self.runtime.sitl_enabled:
            self.data.ctrl.fill(0.)
        for name in self.channels:
            self.runtime.thr_target[name] = 0.

    def _set_targets(self):
        if hasattr(self.runtime, "legacy"):
            self.runtime.legacy.set_forces(self.demand)
            return
        for name, force in zip(self.channels, self.demand, strict=True):
            pwm = np.interp(force, self.forces, self.pwm_curve)
            self.runtime.thr_target[name] = float(np.clip((pwm-1500.)/400., -1., 1.)) if self.enabled else 0.

    def _advance(self):
        advance_assembly(self.runtime, self._set_targets)
        observer = getattr(self, "observer", None)
        if observer is not None and self.tick % max(1, round(.01 / self.config.dt)) == 0:
            observer.advance(self.data)

    def step(self, count=1, *, after_step=None):
        """Observe each solved contact before refreshing the query scene."""
        if type(count) is not int or count < 0:
            raise ValueError("Expected a nonnegative integer step count")
        for _ in range(count):
            self._advance()
            if abs(self.data.time - self.tick * self.config.dt) > 1.e-6:
                self.stop()
                raise RuntimeError("Unexpected assembly clock discontinuity")
            if after_step is not None:
                after_step()


@contextmanager
def open_mission(config, *, engine, device, physics_profile, cuda_graph=None, echo=None):
    """Use a fresh solver, per-vehicle actuator state and independent clock."""
    if not config.live_instruments:
        # Accept original SceneConfig inputs at this public API boundary.
        config = replace(config, dt=config.dt if engine == "legacy" else .0005, live_instruments=True,
                         echo_mount_deg=int(config.echo_tilt_deg) if config.sonar else None)
    with open_assembly(config, engine=engine, device=device, profile=physics_profile,
                       cuda_graph=cuda_graph, echo=echo) as env:
        plant = CommonMissionPlant(env["args"], env["initial_setup"],
                                   env["step_setup"].step_runtime, env["physics_setup"].physics)
        from ..bridge.assembly_observer import AssemblyObserver
        observer = None
        def device_sample(stamp):
            step = plant.runtime
            if hasattr(step, "_sensor_sample"):
                return step._sensor_sample(stamp)
            return None
        try:
            observer = AssemblyObserver(plant.model, env["args"].setup, int(config.seed),
                                        device_sample=device_sample, mission=True)
            observer.runtime._water_surface_z = plant.wrench_runtime.water_surface_z
            hyd = plant.wrench_runtime.hydrodynamics
            if hyd.free_surface.active:
                observer.runtime._surface_height_sampler = hyd.water_environment_runtime.surface_height_world_m
            plant.observer = observer
            plant.measurements = observer.measurements
            yield plant
        finally:
            if observer is not None:
                observer.runtime.shutdown()
            plant.stop()


def execute_common(config, output, profile=None, *, save_echo=False, grip=True,
                   engine="newton-mujoco", device="cpu", physics_profile="bluerov2_cfd", cuda_graph=None):
    """Use one controller, recording and evaluation loop for all solver adapters."""
    before = perf_counter()
    with open_mission(config, engine=engine, device=device, physics_profile=physics_profile,
                      cuda_graph=cuda_graph, echo=profile) as plant:
        mission = Mission(plant, profile, grip=grip)
        built = perf_counter()
        with Recorder(output, save_echo=save_echo) if output is not None else nullcontext() as record:
            result = mission.run(record)
            wall = perf_counter() - built
            info = plant.identity
            result.update(engine=engine, device=device, device_actual=info["device_actual"],
                          physics_dt_s=plant.config.dt, thruster_hz=100,
                          physics_profile=info["profile"],
                          controller="direct force lag" if engine == "legacy" else "steady T200 inverse curve",
                          build_s=built-before, run_s=wall, unpaced_rtf=result["time_s"]/wall,
                          grasp_command=grip, echo=asdict(profile) if profile is not None else None,
                          runtime=info, steps=plant.tick, solver=dict(plant.runtime.contact_counts),
                          sensor_seq={k: p["seq"] for k, p in plant.measurements.items()})
            if record:
                record.finish(result)
        return result
