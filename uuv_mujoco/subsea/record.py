"""Recorded mission samples and deterministic kinematic playback."""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from ..station_sensors import matches_sample, streams
from .scene import SceneConfig, build

_DVL_REASONS = ("unavailable", "ok", "no_return", "self", "moving", "dry")


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _sources():
    package = Path(__file__).resolve().parent
    files = [*package.glob("*.py"), *package.joinpath("web").glob("*"),
             package.parent / "actuator_layout.py",
             package.parent / "bridge" / "ros2_dvl_beam_geometry.py"]
    return {f.relative_to(package.parent).as_posix(): _sha(f)
            for f in sorted(files) if f.is_file()}


def intensity_digest(frame):
    """Identify raw linear samples independently from display or compression."""
    return hashlib.sha256(frame.intensity.astype("<f4", copy=False).tobytes()).hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


class Recorder:
    """Record samples in memory and stream optional lossless ping files to disk."""

    def __init__(self, out: Path, *, save_echo=False):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.save_echo = bool(save_echo)
        self.rows = []
        self.phases = []
        self.contacts = []
        self.pings = []
        self.measurement_rows = []
        self._mounted_sequences = {}
        self.config = self.digest = None
        self.finished = False
        if self.save_echo:
            (self.out / 'echo').mkdir()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def sample(self, mission):
        if self.finished:
            raise RuntimeError('Recording is already finished')
        p, d = mission.plant, mission.plant.data
        if self.config is None:
            self.config, self.digest = p.config.wire(), p.scene.digest
            self.runtime = getattr(p, "identity", None)
        elif p.scene.digest != self.digest:
            raise ValueError('Scene changed during recording')
        time = float(d.time)
        if not np.isfinite(time) or (self.rows and time <= self.rows[-1]['time']):
            raise ValueError('Sample times must be finite and strictly increasing')
        phase = str(mission.phase)
        if phase not in self.phases:
            self.phases.append(phase)
        dvl = mission.dvl
        ranges = [np.nan if x is None else x for x in dvl[0]] if dvl is not None else [np.nan]*4
        incidence = dvl[1] if dvl is not None else [0.]*4
        reasons = dvl[2] if dvl is not None else ['unavailable']*4
        self.contacts.append(list(p.contact_forces()))
        measured = getattr(p, "measurements", {})
        # A camera frame can span many recorder ticks. Replay already holds
        # each channel until its next delivery. Keep legacy rows unchanged.
        row = {}
        for name, packet in measured.items():
            if name.startswith("sensor_"):
                if self._mounted_sequences.get(name) == packet["seq"]:
                    continue
                self._mounted_sequences[name] = packet["seq"]
            row[name] = dict(packet)
        self.measurement_rows.append(row)
        self.rows.append({"time": time, "qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "ctrl": d.ctrl.copy(),
                              "demand": p.demand.copy(), "arm_target": p.arm.target.copy(), "pwm": p.arm.pwm,
                              "enabled": p.enabled, "hold_s": getattr(mission, "hold_s", 0.),
                              "phase": self.phases.index(phase), "ranges": ranges,
                              "incidence": incidence, "reasons": reasons})

    def ping(self, ping, now, survey=None):
        if self.finished:
            raise RuntimeError('Recording is already finished')
        f = ping.frame
        meta = {"sequence": int(f.sequence), "epoch": int(f.epoch), "capture_s": float(f.capture_s),
                    "arrival_s": float(f.arrival_s), "delivered_s": float(now), "valid": bool(f.valid),
                    "config": asdict(f.config), "config_hash": f.config_hash, "sensor_frame": f.sensor_frame,
                    "parent_frame": f.parent_frame, "origin": np.asarray(ping.origin).tolist(),
                    "heading": float(ping.heading), "lateral": float(ping.lateral), "along": float(ping.along),
                    "intensity_sha256": intensity_digest(f)}
        if ping.basis_xy is not None:
            meta["basis_xy"] = ping.basis_xy.tolist()
        if survey is not None:
            meta["survey"] = survey.observation(now)
        if self.save_echo:
            filename = f'{len(self.pings):08d}.npz'
            path = self.out / 'echo' / filename
            np.savez_compressed(path, intensity=f.intensity, ranges_m=f.ranges_m,
                                bearings_rad=f.bearings_rad, range_edges_m=f.range_edges_m)
            meta.update(file='echo/' + filename, sha256=_sha(path))
        self.pings.append(meta)

    def finish(self, result):
        if self.finished or not self.rows:
            raise ValueError('Recording requires samples and may only be finished once')
        rows = self.rows
        offsets = [0]
        contacts = []
        for row in self.contacts:
            contacts.extend(row)
            offsets.append(len(contacts))
        keys = ('qpos', 'qvel', 'ctrl', 'demand', 'arm_target')
        arrays = {key: np.stack([r[key] for r in rows]) for key in keys}
        arrays.update(times=np.asarray([r['time'] for r in rows]),
                      phase=np.asarray([r['phase'] for r in rows], dtype=np.int32),
                      pwm=np.asarray([r['pwm'] for r in rows], dtype=np.int32),
                      enabled=np.asarray([r['enabled'] for r in rows], dtype=np.bool_),
                      hold_s=np.array([r['hold_s'] for r in rows]),
                      dvl_ranges=np.asarray([r['ranges'] for r in rows], dtype=float),
                      dvl_incidences=np.asarray([r['incidence'] for r in rows], dtype=float),
                      dvl_reasons=np.asarray([[_DVL_REASONS.index(x) for x in r['reasons']] for r in rows], dtype=np.uint8),
                      contact_offsets=np.asarray(offsets, dtype=np.int64),
                      contacts=np.asarray(contacts, dtype=float).reshape(-1, 3))
        trace = self.out / 'trace.npz'
        np.savez_compressed(trace, **arrays)
        _json(self.out / 'result.json', result)
        _json(self.out / 'manifest.json', {"version": 1, "config": self.config, "scene_sha256": self.digest,
              "runtime": self.runtime,
              "trace_sha256": _sha(trace), "result_sha256": _sha(self.out / 'result.json'),
              "source_sha256": _sources(), "python": platform.python_version(), "numpy": np.__version__,
              "mujoco": mujoco.__version__, "platform": platform.machine(),
              "phases": self.phases, "dvl_reason_codes": _DVL_REASONS, "pings": self.pings, "save_echo": self.save_echo,
              "measurements": self.measurement_rows})
        self.finished = True


class Replay:
    """Rebuild the recorded scene and interpolate configurations on MuJoCo's manifold."""

    def __init__(self, out: Path):
        self.out = Path(out)
        try:
            self.manifest = json.loads((self.out / 'manifest.json').read_text(encoding='utf-8'))
            if self.manifest['version'] != 1:
                raise ValueError('Unsupported recording version')
            trace = self.out / 'trace.npz'
            if _sha(trace) != self.manifest['trace_sha256']:
                raise ValueError('Trace checksum mismatch')
            if _sha(self.out / 'result.json') != self.manifest['result_sha256']:
                raise ValueError('Result checksum mismatch')
            self.result = json.loads((self.out / 'result.json').read_text(encoding='utf-8'))
            info = self.manifest.get("runtime")
            profile = info["base_profile"] if info is not None else None
            config = SceneConfig(**{"assembly_version": 1, "mount_layout": 0, "pipeline_version": 1, **self.manifest["config"]})
            if info is not None and (not isinstance(profile, str) or not config.live_instruments
                                     or info["scene_sha256"] != self.manifest["scene_sha256"]
                                     or info["dt_s"] != config.dt):
                raise ValueError("Scene profile or runtime digest mismatch")
            if info is not None and config.sensor_mounts:
                setup = info.get("setup")
                if not isinstance(setup, dict) or setup.get("sensor_mounts") != config.wire()["sensor_mounts"]:
                    raise ValueError("Recorded sensor layout differs from the runtime setup")
            self.scene = build(config, profile=profile)
            if self.scene.digest != self.manifest['scene_sha256']:
                raise ValueError('Scene digest mismatch')
            self.model = self.scene.model
            self.data = mujoco.MjData(self.model)
            with np.load(trace, allow_pickle=False) as data:
                self.arrays = {k: data[k] for k in data.files}
            self.times = self.arrays['times']
            n = len(self.times)
            if (self.times.ndim != 1 or not n or not np.isfinite(self.times).all()
                    or np.any(np.diff(self.times) <= 0)
                    or self.arrays['qpos'].shape != (n, self.model.nq)
                    or self.arrays['qvel'].shape != (n, self.model.nv)
                    or self.arrays['ctrl'].shape != (n, self.model.nu)
                    or self.arrays['phase'].shape != (n,)
                    or np.any(self.arrays['phase'] < 0)
                    or np.any(self.arrays['phase'] >= len(self.manifest['phases']))):
                raise ValueError('Invalid trace dimensions or timestamps')
            offsets, contacts = self.arrays["contact_offsets"], self.arrays["contacts"]
            if (offsets.shape != (n + 1,) or offsets[0] != 0 or offsets[-1] != len(contacts)
                    or np.any(np.diff(offsets) < 0) or contacts.shape != (len(contacts), 3)
                    or any(not np.isfinite(self.arrays[k]).all()
                           for k in ("qpos", "qvel", "ctrl", "arm_target", "contacts"))):
                raise ValueError("Invalid contacts or non-finite state")
            last = -np.inf
            for i, row in enumerate(self.manifest["pings"]):
                if not (np.isfinite(row["delivered_s"]) and last <= row["delivered_s"]
                        and 0 <= row["capture_s"] <= row["arrival_s"] <= row["delivered_s"] + 1e-9):
                    raise ValueError("Non-causal echo timestamps")
                if self.manifest["save_echo"] and row["file"] != f"echo/{i:08d}.npz":
                    raise ValueError("Unexpected echo sample path")
                last = row["delivered_s"]
            measurements = self.manifest.get("measurements")
            if measurements is not None:
                if not isinstance(measurements, list) or len(measurements) != n:
                    raise ValueError("Invalid measurement row count")
                allowed = {"imu", "bar30", "dvl"}
                if config.ping360:
                    allowed.add("ping360")
                mounted = streams(config.sensor_mounts)
                allowed.update(mounted)
                for row in measurements:
                    if not isinstance(row, dict):
                        raise ValueError("Invalid measurement row")
                    for name, packet in row.items():
                        if name not in allowed or not isinstance(packet, dict):
                            raise ValueError("Invalid measurement packet")
                        if name in mounted and not matches_sample(mounted[name], packet):
                            raise ValueError("Invalid mounted sensor packet")
                        stamps = [packet.get(k) for k in ("capture_s", "arrival_s", "delivered_s")]
                        if (type(packet.get("seq")) is not int or packet["seq"] < 0
                                or any(type(x) not in (int, float) or not np.isfinite(x) for x in stamps)
                                or not 0 <= stamps[0] <= stamps[1] <= stamps[2]):
                            raise ValueError("Invalid measurement timestamps")
            self.duration = float(self.times[-1] - self.times[0])
            self.seek(float(self.times[0]))
        except (KeyError, OSError, TypeError, IndexError) as exc:
            raise ValueError('Invalid recording') from exc

    def _index(self, time_s):
        t = float(time_s)
        if not np.isfinite(t) or t < self.times[0] or t > self.times[-1]:
            raise ValueError('Playback time outside recording')
        return t, max(0, int(np.searchsorted(self.times, t, side='right')) - 1)

    def seek(self, time_s):
        t, i = self._index(time_s)
        d, m = self.data, self.model
        d.qpos[:] = self.arrays['qpos'][i]
        d.qvel[:] = self.arrays['qvel'][i]
        d.ctrl[:] = self.arrays['ctrl'][i]
        if i + 1 < len(self.times) and t > self.times[i]:
            dt = self.times[i+1] - self.times[i]
            alpha = (t - self.times[i]) / dt
            tangent = np.empty(m.nv)
            mujoco.mj_differentiatePos(m, tangent, dt, self.arrays['qpos'][i], self.arrays['qpos'][i+1])
            mujoco.mj_integratePos(m, d.qpos, tangent, t - self.times[i])
            d.qvel[:] = (1-alpha)*self.arrays['qvel'][i] + alpha*self.arrays['qvel'][i+1]
        d.time = t
        mujoco.mj_forward(m, d)
        return d

    def phase(self, time_s):
        _, i = self._index(time_s)
        return self.manifest['phases'][int(self.arrays['phase'][i])]

    def measurements(self, time_s):
        """Return the newest measured packet per channel delivered by playback time.

        Old version-1 recordings have no measurements field and return an empty
        mapping. Packet payloads remain the modeled measurements captured by the
        sensor runtime, with delivery timestamps preserved verbatim.
        """
        t, i = self._index(time_s)
        rows = self.manifest.get("measurements")
        if rows is None:
            return {}
        if len(rows) != len(self.times):
            raise ValueError("Invalid measurement row count")
        latest = {}
        for row in rows[:i + 1]:
            for name, packet in row.items():
                if packet["delivered_s"] <= t + 1e-9:
                    if name not in latest or packet["seq"] > latest[name]["seq"]:
                        latest[name] = dict(packet)
        return latest

    def ping(self, index):
        """Reconstruct a delivered ping; raw samples must have been saved."""
        from .echo import EchoConfig, EchoFrame
        from .survey import Ping

        meta = self.manifest['pings'][index]
        if 'file' not in meta:
            raise ValueError('Raw echo samples were not saved')
        path = self.out / meta['file']
        if not path.resolve().is_relative_to(self.out.resolve()):
            raise ValueError("Echo samples must be inside the recording")
        if _sha(path) != meta['sha256']:
            raise ValueError('Echo checksum mismatch')
        with np.load(path, allow_pickle=False) as data:
            frame = EchoFrame(data['intensity'].copy(), meta['capture_s'], meta['arrival_s'],
                              meta['valid'], EchoConfig(**meta['config']), data['ranges_m'].copy(),
                              data['bearings_rad'].copy(), data['range_edges_m'].copy(),
                              meta['sequence'], meta['epoch'], meta['config_hash'],
                              meta['sensor_frame'], meta['parent_frame'])
        if 'intensity_sha256' in meta and intensity_digest(frame) != meta['intensity_sha256']:
            raise ValueError('Echo intensity mismatch')
        return Ping(frame, np.asarray(meta['origin']), meta['heading'], meta['lateral'],
                    meta.get("along", 0.),
                    np.asarray(meta["basis_xy"]) if "basis_xy" in meta else None)
