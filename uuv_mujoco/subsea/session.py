"""Transport-independent state machine for isolated trials, manual control and replay."""
from __future__ import annotations

from contextlib import ExitStack
import math
from dataclasses import replace
from time import monotonic

import numpy as np

from ..physics.engines import require_engine
from .arm import Arm
from .control import hold
from .echo import EchoConfig, Imager
from .mission import Mission
from .record import Replay, intensity_digest


class Session:
    """Only one execution path may advance the local timeline."""

    def __init__(self, config, profile, trace=None, *, engine=None, device="cpu", physics_profile="bluerov2_cfd",
                 controller=None):
        self.engine = require_engine(engine)
        # SceneConfig predates station instruments. Preserve the original controls for those API calls.
        if controller is None:
            controller = "direct-force" if config and not config.live_instruments else "t200"
        self.controller = controller
        self.device, self.physics_profile = device, physics_profile
        self._resources = ExitStack()
        self.epoch = 0
        self.rate = 1.
        self.replay = Replay(trace) if trace is not None else None
        self.error = ""
        self.info = None
        self.plant = self.mission = None
        self._imager = None
        self._ping_index = -1
        self.ping = self.ping_delivery_s = None
        self._echo_mount = None
        self._delivered = np.array([])
        if self.replay:
            rows = self.replay.manifest["pings"]
            self._delivered = np.array([r["delivered_s"] for r in rows])
            self.profile = EchoConfig(**rows[0]["config"]) if rows else None
            self.scene = self.replay.scene
            self.model, self.data = self.scene.model, self.replay.data
            self.arm = Arm(self.model, self.scene.config.tool)
            self.duration = self.replay.duration
            self.seek(0.)
        else:
            self.load(config, profile)

    @property
    def config(self):
        return self.scene.config

    @property
    def active(self):
        return self.state in ("running", "manual")

    @property
    def time(self):
        return float(self.data.time)

    @property
    def interval(self):
        if self.mission is None:
            return .02
        return self.mission.interval * self.config.dt

    def load(self, config, profile):
        if self.replay:
            raise ValueError("A recording cannot change its scene")
        with ExitStack() as stage:
            from .mission_runtime import open_mission
            p = stage.enter_context(open_mission(config, engine=self.engine, device=self.device,
                                                 physics_profile=self.physics_profile, echo=profile,
                                                 controller=self.controller))
            mission = Mission(p, profile, epoch=self.epoch+1)
            # Prime on the simulation clock, without publishing an in-flight return.
            mission._scan(0., None)
            while mission.echo and not mission.echo.latest:
                p.step(mission.interval)
                mission._scan(p.data.time, None)
            self._resources.close()
            self._resources = stage.pop_all()
        self.scene, self.model, self.data = p.scene, p.model, p.data
        self.plant, self.arm, self.mission = p, p.arm, mission
        self.profile, self.duration = profile, mission.goal_steps * p.config.dt
        if p.config.echo_mount_deg is not None:
            self._echo_mount = p.config.echo_mount_deg
        self.state, self.phase = "ready", "Ready"
        self.info = None
        self.manual_used = False
        self._resume = None
        self.epoch += 1
        self.error = ""
        self._scan_state()

    def close(self):
        self._resources.close()

    def _scan_state(self):
        echo = self.mission.echo if self.mission is not None else None
        self.ping = echo.latest.frame if echo and echo.latest else None
        self.ping_delivery_s = echo.delivery_s if echo else None

    def configure(self, payload):
        if self.active or self.replay:
            raise ValueError("Stop the local run before changing the scene")
        seed = payload["seed"]
        if type(seed) is not int:
            raise ValueError("Expected an integer seed")
        current = payload.get("current", self.config.current)
        if (not isinstance(current, (list, tuple)) or len(current) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 3 for v in current)):
            raise ValueError("Invalid current")
        span = payload.get("echo_range_m", self.profile.range_m if self.profile else None)
        hz = payload.get("echo_hz", self.profile.hz if self.profile else 10.)
        if span is not None and (type(span) not in (int, float) or not math.isfinite(span) or not .2 < span <= 200.):
            raise ValueError("Invalid sonar range")
        if hz is not None and (type(hz) not in (int, float) or not math.isfinite(hz) or not 0 < hz <= 25.):
            raise ValueError("Invalid sonar rate")
        if span is not None and hz is None:
            raise ValueError("Sonar rate is required")
        base = self.profile or (EchoConfig() if self.controller == "direct-force" else EchoConfig.live(seed))
        if span is not None and 2 * span * hz > base.sound_speed_m_s:
            raise ValueError("Sonar rate exceeds the two-way propagation limit")
        precise = self.config.precise_jaws if payload["tool"] == self.config.tool else None
        if "precise_jaws" in payload:
            precise = payload["precise_jaws"]
            if type(precise) is not bool or (precise and (payload["tool"] == "none" or not self.config.hardware)):
                raise ValueError("CAD jaw contact requires the Newton gripper and manufacturer meshes")
        tilt = self._echo_mount or (5 if self.config.live_instruments else None)
        if "echo_tilt_deg" in payload:
            tilt = payload["echo_tilt_deg"]
            if type(tilt) is not int or tilt not in (5, 20) or span is None:
                raise ValueError("Choose a mounted ECHO tilt of 5 or 20 degrees")
        cfg = replace(self.config, current=tuple(current), sonar=span is not None,
                      echo_mount_deg=tilt if span is not None else None,
                      world=payload["world"], tool=payload["tool"],
                      vehicle=payload["vehicle"], fixture=payload["task"], seed=seed,
                      locked=False, jaw_contact=True, precise_jaws=precise)
        profile = None
        if span is not None:
            mode = ("near" if span <= 30 else "far") if "echo_range_m" in payload else base.mode
            profile = replace(base, seed=seed, range_m=span, hz=hz, mode=mode)
        self.load(cfg, profile)

    def reset(self):
        if self.replay:
            self.seek(0.)
        else:
            self.load(self.config, self.profile)

    def _replay_frame(self, t):
        if self.replay is None:
            raise ValueError("No recording to seek")
        j = int(np.searchsorted(self._delivered, t+1e-9, side="right")) - 1
        if self._ping_index == j:
            return
        if j < 0:
            self.ping = None
        elif self.replay.manifest["save_echo"]:
            self.ping = self.replay.ping(j).frame
        else:
            # Captures in the reference trace coincide with exact saved poses.
            meta = self.replay.manifest["pings"][j]
            if self._imager is None:
                self._imager = Imager(self.model, self.profile)
            if self._imager.config_hash != meta["config_hash"]:
                raise ValueError("The recorded ECHO profile changed")
            frame = self.replay.seek(meta["capture_s"])
            self.ping = self._imager.capture(frame, meta["sequence"], meta["epoch"])
            if "intensity_sha256" in meta and intensity_digest(self.ping) != meta["intensity_sha256"]:
                raise ValueError("Recomputed acoustic data differs from the recording")
        self._ping_index = j
        self.ping_delivery_s = float(self._delivered[j]) if j >= 0 else None

    def seek(self, t, *, pause=True):
        if not self.replay:
            raise ValueError("Only a recording has a seekable timeline")
        if not math.isfinite(t) or not 0 <= t <= self.duration + 1e-8:
            raise ValueError("Outside the recorded time interval")
        if pause:
            self.epoch += 1
            self.state = "paused"
            self.error = ""
        t = min(t, self.duration) + float(self.replay.times[0])
        self._replay_frame(t)
        self.data = self.replay.seek(t)
        self.phase = self.replay.phase(t)
        self.row = max(0, int(np.searchsorted(self.replay.times, t, side="right")) - 1)
        self.arm.pwm = int(self.replay.arrays["pwm"][self.row])
        self.arm.target[:] = self.replay.arrays["arm_target"][self.row]
        self.arm.enabled = False
        self.info = self.replay.result if t >= self.replay.times[-1] else None

    def run(self):
        if self.active or self.state in ("stopped", "complete"):
            raise ValueError("Reset to start a new run")
        if self.plant is not None:
            if self.manual_used:
                raise ValueError("Reset before resuming a reference mission")
            p = self.plant
            p.enable()
            if self._resume is not None:
                demand, control, target, pwm = self._resume
                p.demand[:] = demand
                p.data.ctrl[:] = control
                p.arm.command(target, pwm)
                self._resume = None
        self.state = "running"

    def pause(self, *, abort=False):
        if self.plant:
            p = self.plant
            if abort:
                self._resume = None
            elif self.state == "running":
                # Freeze the simulated lag and gripper controller. No physics
                # advances while disarmed. A manual demand is never restored.
                self._resume = (p.demand.copy(), p.data.ctrl.copy(), p.arm.target.copy(), p.arm.pwm)
            p.stop()
        if abort:
            self.state = "stopped"
        elif self.active:
            self.state = "paused"

    def manual(self):
        if self.plant is None or self.active or self.state in ("stopped", "complete"):
            raise ValueError("Manual mode needs an idle simulation")
        p = self.plant
        p.enable()
        self._resume = None
        self.manual_used = True
        self.state, self.phase = "manual", "Manual"
        self._target = p.position.copy()
        self._heading = math.atan2(p.rotation[1, 0], p.rotation[0, 0])
        self._velocity = np.zeros(4)
        self._last_cmd = monotonic()
        self._last_seq = -1

    def demand(self, message):
        if self.state != "manual" or self.replay:
            raise ValueError("Manual control is not enabled")
        seq = message["seq"]
        velocity = np.asarray(message["motion"], dtype=float)
        joints = np.asarray(message["joints"], dtype=float)
        pwm = message["pwm"]
        if (type(seq) is not int or seq <= self._last_seq or velocity.shape != (4,)
                or not np.isfinite(velocity).all() or np.max(abs(velocity)) > 1
                or joints.shape != (4,) or not np.isfinite(joints).all()
                or type(pwm) is not int or pwm not in (1100, 1500, 1900)):
            raise ValueError("Invalid or stale manual command")
        if self.config.vehicle == "scout" and velocity[1]:
            raise ValueError("Scout has no sway thruster")
        if (not self.arm.jaws and pwm != 1500) or (not self.arm.joints and np.any(joints)):
            raise ValueError("The selected loadout cannot accept this tool command")
        self.arm.command(np.deg2rad(joints) if self.arm.joints else None, pwm)
        self._velocity = velocity
        self._last_seq, self._last_cmd = seq, monotonic()

    def advance(self):
        if not self.active:
            return
        if self.replay:
            self.seek(min(self.duration, self.time - self.replay.times[0] + self.interval),
                      pause=False)
            if self.time >= self.replay.times[-1] - 1e-9:
                self.state = "complete"
            return
        p, m = self.plant, self.mission
        if p is None or m is None:
            raise RuntimeError("Missing simulation state")
        if self.state == "manual":
            if monotonic() - self._last_cmd > .5:
                self.pause(abort=True)
                self.error = "Manual input timed out"
                return
            ahead, port, up, yaw = self._velocity
            self._heading += yaw * self.interval * .7
            c, s = math.cos(self._heading), math.sin(self._heading)
            delta = np.array((c*ahead-s*port, s*ahead+c*port, up*.60))
            self._target += delta * .48 * self.interval
            self._target = p.position + np.clip(self._target-p.position, -.45, .45)
            self._target[2] = np.clip(self._target[2], -4.67, -.81)
            hold(p, self._target, heading=self._heading)
            p.step(m.interval)
            m._scan(self.time, None, manual=True)
        else:
            m.advance()
            self.phase = m.phase
            if m.done:
                self.state = "complete"
                self.info = m.result()
        self._scan_state()

    def packet(self):
        cfg, data, model = self.config, self.data, self.model
        q = data.joint("world_joint").qpos
        rotation = data.body("base_link").xmat.reshape(3, 3)
        jaw = self.arm.state(data)
        valve = None
        if cfg.world == "pipeline":
            valve = float(np.rad2deg(data.joint("valve").qpos[0]))
        held = self.mission.hold_s if self.mission else None
        if self.replay:
            ar = self.replay.arrays
            if "hold_s" in ar:
                held = float(ar["hold_s"][self.row])
            start, end = ar["contact_offsets"][self.row:self.row+2]
            contacts = [(model.geom(int(a)).name, model.geom(int(b)).name, f)
                        for a, b, f in ar["contacts"][start:end]]
            beams = int(np.isfinite(ar["dvl_ranges"][self.row]).sum())
        else:
            if self.plant is None or self.mission is None:
                raise RuntimeError("Missing simulation state")
            contacts = list(self.plant.contacts())
            dvl = self.mission.dvl
            beams = dvl[2].count("ok") if dvl is not None else 0
        grip = sum(f for a, b, f in contacts if a.startswith("jaw_") or b.startswith("jaw_"))
        lift = None
        if cfg.fixture == "lift":
            lift = float(data.joint("test_bar_free").qpos[2] - model.body("test_bar").pos[2])
        if self.info:
            held = self.info.get("hold_s", self.info.get("released_hold_s", held))
        payload = {
            "measurements": (self.replay.measurements(self.time) if self.replay
                             else getattr(self.plant, "measurements", {})),
            "runtime": (self.replay.manifest.get("runtime") if self.replay
                        else getattr(self.plant, "identity", {"engine": self.engine, "device": self.device})),
            "sound_speed_m_s": self.profile.sound_speed_m_s if self.profile else EchoConfig.sound_speed_m_s,
            "echo_range_m": self.profile.range_m if self.profile else None,
            "echo_hz": self.profile.hz if self.profile else None,
            "held": held, "lift": lift,
            "epoch": self.epoch, "config": cfg.wire(), "task": cfg.fixture,
            "state": self.state, "phase": self.phase, "time": self.time,
            "elapsed": self.time-float(self.replay.times[0]) if self.replay else self.time,
            "duration": self.duration, "rate": self.rate, "replay": bool(self.replay),
            "manual_used": getattr(self, "manual_used", False),
            "enabled": bool(self.plant and self.plant.enabled), "fault": self.error,
            "position": q[:3].tolist(), "speed": float(np.linalg.norm(data.joint("world_joint").qvel[:3])),
            "heading": math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])) % 360.,
            "joints": np.rad2deg(jaw["joints"]).tolist(), "target": np.rad2deg(self.arm.target).tolist(),
            "pwm": jaw["pwm"], "stroke": jaw["piston_mm"], "aperture": jaw["aperture_mm"], "valve": valve,
            "grip": float(grip), "dvl": beams,
            "thrust": [float(data.actuator(name).ctrl[0]) for name in self.scene.hull.motors],
            "channels": self.scene.hull.motors,
            "ping": self.ping.sequence if self.ping is not None else None,
            "passed": self.info["pass"] if self.info else None,
            "coverage": None, "targets": [], "standoff": None, "cells": None,
        }
        if cfg.sonar and cfg.fixture in ("survey", "inspection"):
            if self.mission and self.mission.echo:
                payload.update(self.mission.survey.observation(self.time))
            elif self.replay and self._ping_index >= 0:
                meta = self.replay.manifest["pings"][self._ping_index]
                payload.update(meta.get("survey", {}))
            if self.info:
                payload.update(coverage=self.info.get("coverage"), targets=self.info.get("detections_m", []))
        return payload
