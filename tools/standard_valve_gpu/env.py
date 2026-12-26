"""Opt-in simultaneous Standard gripper environments on one CUDA stream."""

from numbers import Integral

import mujoco as mj
import numpy as np
import warp as wp

from uuv_mujoco.subsea.standard_valve import ValveEnv, _DT, _TIP, VALVE
from . import dynamics, task
from .physical_assembly import Assembly


class GPUValveEnv:
    """One physical solver per batch. Reset and readout are synchronization points."""

    action_names = ValveEnv.action_names
    observation_names = ValveEnv.observation_names
    horizon = ValveEnv.horizon
    action_dt = ValveEnv.action_dt
    action_dim = ValveEnv.action_dim

    def __init__(self, worlds: int, *, device="cuda:0", fixture="normal", graph=True, trace=False):
        self.device = wp.get_device(device)
        if not self.device.is_cuda or type(worlds) is not int or worlds < 1:
            raise ValueError("Expected a positive CUDA world count")
        self.worlds = worlds
        self.graph = graph
        self.seeds = None
        self._capture = None
        with wp.ScopedDevice(self.device):
            self.plant = p = Assembly(worlds, self.device, fixture)
            self._forces = dynamics.parameters(p)
            self.obs = wp.zeros((worlds, len(self.observation_names)), dtype=float)
            self.reward = wp.zeros(worlds, dtype=float)
            self.terminated = wp.zeros(worlds, dtype=int)
            self.truncated = wp.zeros(worlds, dtype=int)
            self.active = wp.zeros(worlds, dtype=int)
            self._errors = wp.zeros(worlds, dtype=int)
            self._rows = wp.zeros(worlds, dtype=dynamics.Record)
            self._axial = wp.empty(worlds, dtype=float)
            self._reference = wp.zeros((worlds, 3), dtype=float)
            self._loads = wp.zeros((worlds, 5), dtype=float)
            self.trace = wp.zeros((worlds if trace else 0, 100), dtype=dynamics.Record)
            self._handle = p.model.geom("valve_handle").id
            # Confirm the controller and task agree on the exact segmented fingers.
            expected = np.full(p.model.ngeom, -1)
            for i in range(p.model.ngeom):
                for side, label in enumerate(("left", "right")):
                    if p.model.geom(i).name.startswith(f"jaw_{label}_finger"):
                        expected[i] = side
            if not np.array_equal(p.arm.fingers.numpy(), expected) or not np.any(expected == 1):
                raise ValueError("Unexpected finger mapping")

    def _launch(self, kernel, *args):
        wp.launch(kernel, self.worlds, inputs=list(args), device=self.device)

    def _require_reset(self):
        if self.seeds is None:
            raise RuntimeError("Call reset on an open environment first")

    def _sync(self):
        wp.synchronize_stream(wp.get_stream(self.device))
        errors = self._errors.numpy()
        if errors.any():
            i = int(np.flatnonzero(errors)[0])
            raise RuntimeError(f"Invalid batch in world {i}, command/overflow/load/state/clock bits {errors[i]}")

    def reset(self, seeds):
        """Start a whole batch from actual CPU task seeds. No per-slot reuse."""
        seeds = tuple(seeds)
        if self.plant is None:
            raise RuntimeError("Environment closed")
        if len(seeds) != self.worlds or any(not isinstance(i, Integral) or isinstance(i, bool)
                                            or i < 0 for i in seeds):
            raise ValueError("Expected one nonnegative integer seed per world")
        if self.seeds is not None:
            self._sync()
            if self.active.numpy().any():
                raise RuntimeError("Cannot reset an active batch")
        self.seeds = tuple(map(int, seeds))
        with wp.ScopedDevice(self.device):
            self._axial.assign(self.plant.reset(self.seeds))
            for array in (self.reward, self.terminated, self.truncated, self._errors,
                          self._loads, self._reference, self.trace):
                array.zero_()
            self.active.fill_(1)
            d = self.plant.data
            self._launch(task.initialize, self._rows, self._axial, d.qpos, d.qvel, self.obs)
            self._sync()
        return self.obs

    def reference_actions(self):
        """Explicit diagnostic feedback only. Never invoked by step."""
        self._require_reset()
        self._launch(task.reference, self._rows, self._reference)
        return self._reference

    def _pair(self):
        p = self.plant
        d, m = p.data, p.solver.mjw_model
        c = d.contact
        for idx in (0, 1):
            src, dst = p.states[idx], p.states[1-idx]
            src.clear_forces()
            p.arm.launch(src)
            self._launch(dynamics.apply, self._rows, self.active, self._forces, p.model.nbody-1,
                         src.body_q, src.body_qd, src.body_f, p.control.mujoco.ctrl)
            p.solver.step(src, dst, p.control, None, p.dt)
            self._loads.zero_()
            wp.launch(task.contacts, d.naconmax, device=self.device, inputs=[
                int(m.opt.cone), self._handle, p.arm.fingers, d.qpos, d.nacon, c.worldid, c.geom,
                c.pos, c.frame, c.friction, c.dim, c.efc_address, c.adhesion, d.efc.force, self._loads])
            self._launch(task.sample, self._rows, self.active, self._loads, d.qpos, d.qvel, d.qacc,
                         d.overflow, d.nacon, d.naconmax, d.time, self._errors, self.trace)

    def step(self, actions):
        """Enqueue ten 20 ms controls. Invalid values latch until synchronized readout."""
        self._require_reset()
        if (not isinstance(actions, wp.array) or actions.dtype != wp.float32
                or actions.shape != (self.worlds, 3) or actions.device != self.device
                or not actions.is_contiguous):
            raise ValueError("Expected contiguous float32 [worlds, 3] actions on the environment device")
        self._launch(task.command, self._rows, actions, self.active, self.plant.arm.commands, self._errors)
        for _ in range(10):
            self._launch(dynamics.servo, self._rows, self.active, self._forces)
            for _ in range(5):
                if not self.graph:
                    self._pair()
                elif self._capture is None:
                    self._pair()
                    with wp.ScopedCapture(device=self.device) as capture:
                        self._pair()
                    self._capture = capture.graph
                else:
                    wp.capture_launch(self._capture)
        self._launch(task.finish, self._rows, self.obs, self.reward, self.terminated,
                     self.truncated, self.active)

    def _read(self):
        self._require_reset()
        self._sync()
        return self._rows.numpy()

    def snapshot(self):
        """Current solved pose for each active world, last solved task pose for done slots."""
        return [_pose(i, self.seeds[i], s) for i, s in enumerate(self._read())]

    def metrics(self):
        """CPU-compatible, JSON-safe diagnostics from one synchronized readback."""
        rows = self._read()
        term, trunc = self.terminated.numpy(), self.truncated.numpy()
        return [_info(i, self.seeds[i], s, bool(term[i]), bool(trunc[i]))
                for i, s in enumerate(rows)]

    def close(self):
        if self.plant is not None:
            wp.synchronize_stream(wp.get_stream(self.device))
            self._capture = None
            self.plant.arm.plant = None
            self.plant = None
            self.seeds = None


def _matrix(q):
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, q[3:7].astype(float))
    return matrix.reshape(3, 3)


def _pose(i, seed, s):
    q = s["q"]
    return dict(env_id=i, seed=seed, tick=int(s["ticks"]), position_m=(q[:3]+VALVE).tolist(),
                quat_wxyz=q[3:7].tolist(), prop_rad=q[7:13].tolist(),
                jaw_left_rad=float(q[14]), jaw_right_rad=float(q[15]), valve_rad=float(q[16]),
                tip_m=(q[:3] + VALVE + _matrix(q) @ _TIP).tolist(), bilateral=bool(s["streak"]))


def _info(i, seed, s, terminated, truncated):
    row = _pose(i, seed, s)
    q, v, loads = s["q"], s["v"], s["loads"]
    r = _matrix(q)
    fault = ("", "collision", "overload")[s["fault"]]
    purchased = bool(s["purchased"])
    clear = loads[2] == 0 and q[13] >= .0125
    phase = ("approach" if not s["aligned"] else "grip" if not purchased else
             "turn" if not s["reached"] else "retreat" if clear else "release")
    reason = fault or ("success" if terminated else "timeout" if truncated else "running")
    row.update(success=reason == "success", unsafe=bool(fault), phase=phase, reason=reason,
               physics_steps=row["tick"], elapsed_s=row["tick"]*_DT,
               angle_deg=float(np.degrees(float(q[16]))), max_angle_deg=float(s["high"]),
               speed_deg_s=float(np.degrees(float(v[15]))), bilateral_s=int(s["bilateral_ticks"])*_DT,
               coverage_deg=float(s["covered"]), longest_gap_s=int(s["longest_gap"])*_DT,
               hold_s=int(s["held"])*_DT, purchase_x_m=float(s["purchase_x"])+VALVE[0] if purchased else None,
               retreat_m=float(s["purchase_x"]-q[0]) if purchased else 0.,
               peak_force_n=float(s["peak"]), load_n=float(loads[2]), finger_loads_n=loads[:2].tolist(),
               roll_deg=float(np.degrees(np.arctan2(r[2, 1], r[2, 2]))),
               target_deg=float(np.degrees(float(s["target"]))), stroke_m=float(q[13]),
               pwm=int(s["pwm"]), axial_target_m=float(s["axial"]), demand_n=s["demand"].tolist(),
               applied_n=s["applied"].tolist())
    return row
