"""Fully submerged R147 transfer on the existing Standard valve CUDA stream."""

from threading import current_thread
from types import SimpleNamespace

import warp as wp

from tools.standard_valve_gpu import dynamics, task
from tools.standard_valve_gpu.env import GPUValveEnv
from tools.standard_valve_gpu.physical_assembly import memory
from uuv_mujoco.physics.r147 import TERMS
from uuv_mujoco.physics.warp_r147 import _rotation
from uuv_mujoco.subsea.standard_valve import VALVE

from .registration import bind

_WORLD = wp.constant(TERMS.index("world"))


@wp.kernel
def _replace_root(
    ids: wp.array(dtype=int), poses: wp.array(dtype=wp.transform),
    twists: wp.array(dtype=wp.spatial_vector), loads: wp.array(dtype=wp.spatial_vector),
    currents: wp.array(dtype=wp.vec3), control: wp.array2d(dtype=float),
    surface: wp.float64, radius: wp.float64, terms: wp.array2d(dtype=wp.spatial_vectord),
    extra_lift: wp.float64, extra_moment: wp.vec3d, result: wp.array(dtype=wp.spatial_vectord),
    ticks: wp.array(dtype=int), errors: wp.array(dtype=int),
):
    i = wp.tid()
    h = ids[i]
    pose = poses[h]
    origin = wp.transform_get_translation(pose)
    q = wp.quatd(wp.transform_get_rotation(pose))
    code = errors[i]
    if (not wp.isfinite(origin) or not wp.isfinite(q) or not wp.isfinite(twists[h])
            or wp.abs(wp.length(q) - wp.float64(1.0)) >= wp.float64(1.e-4)):
        code = code | 64
    if surface - wp.float64(origin[2]) <= radius:
        code = code | 128
    for axis in range(3):
        if currents[i][axis] != 0.0:
            code = code | 32
    for j in range(6):
        thrust = wp.float64(control[i, j])
        if not wp.isfinite(thrust) or wp.abs(thrust) > wp.float64(35.00001):
            code = code | 256

    # Keep the coupled balance at the unladen COM. Only the gripper's
    # apparent-weight trim remains outside it. The solver owns site forces.
    arm = wp.quat_rotate(_rotation(pose), extra_moment)
    wrench = terms[i, _WORLD]
    wrench[2] += extra_lift
    wrench[3] += arm[1]
    wrench[4] -= arm[0]
    result[i] = wrench
    applied = wp.spatial_vector(wp.vec3(wp.spatial_top(wrench)), wp.vec3(wp.spatial_bottom(wrench)))
    if not wp.isfinite(wrench) or not wp.isfinite(applied):
        code = code | 512
    errors[i] = code
    ticks[i] += 1
    if code != 0:
        loads[h] = wp.spatial_vector()
    else:
        loads[h] = applied


@wp.kernel(module="unique", enable_backward=False)
def _approach(rows: wp.array(dtype=dynamics.Record), active: wp.array(dtype=int),
              errors: wp.array(dtype=int), dt: float, actions: wp.array2d(dtype=float)):
    i = wp.tid()
    s = rows[i]
    if active[i] == 0 or errors[i] != 0 or s.fault != 0 or s.aligned != 0:
        return

    # Use the servo's roll-following lever and body angular rates.
    q = dynamics.rotation(s)
    w = wp.vec3(s.v[3], s.v[4], s.v[5])
    lever = dynamics.TIP + wp.vec3(0.0, 0.0, dynamics.DEPTH)
    velocity = wp.vec3(s.v[0], s.v[1], s.v[2]) + wp.quat_rotate(q, wp.cross(w, lever))
    # Keep the normal advance until the tip is within one decision of
    # the final 10 cm. Account for the current closing speed.
    if -task.axial_offset(s) - dt*wp.max(velocity[0], 0.0) > 0.10:
        return

    error = dynamics.error(s)
    # At rest within the final millimetre let the servo clamp the target
    # exactly to zero. Proportional feedback alone can approach it forever.
    if (-s.axial <= 0.001 and wp.length(error) + dt*wp.length(velocity) <= 0.001):
        return

    # Leave room for pitch motion over the next decision. Axial thrust
    # excites pitch, so feed vertical tracking and pitch rate back into
    # the target speed (m/s), allowing a temporary reversal to damp it.
    clearance = dynamics.TIP[0]*(wp.abs(wp.quat_to_matrix(q)[2, 0]) + dt*wp.abs(w[1]))
    advance = 0.5*(-s.axial - clearance)
    tracking = 3.0*error[0] - 0.85*velocity[0]
    damping = 7.5*error[2] - 2.0*velocity[2] + 0.7*w[1]
    speed = advance - tracking + damping
    limit = 0.13 if speed > 0.0 else 0.32
    actions[i, 0] = wp.clamp(speed/limit, -1.0, 1.0)


@wp.kernel
def _check_ticks(ticks: wp.array(dtype=int), expected: int, errors: wp.array(dtype=int)):
    i = wp.tid()
    if ticks[i] != expected:
        errors[i] = errors[i] | 1024


def check_headroom(device, worlds, *, learner=False):
    """Budget after assembly, then again after the hull for a PPO learner."""
    m = memory(device)
    # WarpR147's FP64 reduction levels (7376 + 231 + 8 + 1 six-vectors)
    # plus geometry, root scratch and the shared coefficient tables.
    per_world = (96 if learner else 384) << 10
    if m["gpu_free"] < .30 * m["gpu_total"] + (1 << 30) + worlds * per_world:
        raise MemoryError(f"Insufficient calibrated valve headroom for {worlds} worlds: {m}")


class CalibratedValveEnv(GPUValveEnv):
    """Experimental still-water hull transfer. Use one owner and one CUDA stream."""

    def __init__(self, worlds, *, device="cuda:0", graph=True, trace=False, precision="fp64"):
        if precision not in ("fp64", "mixed"):
            raise ValueError("Unknown R147 precision")
        if type(graph) is not bool:
            raise ValueError("Expected a boolean CUDA graph selection")
        super().__init__(worlds, device=device, graph=graph, trace=trace)
        self._owner = current_thread()
        self._stream = wp.get_stream(self.device)
        try:
            with wp.ScopedDevice(self.device):
                # In eager mode Warp's capture_while polls the solver condition
                # on the host. Use MJWarp's bounded device iteration path instead.
                if not graph:
                    self.plant.solver.mjw_model.opt.graph_conditional = False
                check_headroom(self.device, worlds)
                self.hull, self._lift, self._moment = bind(self.plant, self._errors, precision)
                self._shaft = wp.zeros(worlds, dtype=wp.vec3)
                self.hull_ticks = wp.zeros(worlds, dtype=int)
                self.world_wrench = wp.empty(worlds, dtype=wp.spatial_vectord)
                self._expected = 0
                # The standard evaluator also accumulates an FP32 wrench.
                # Keep that side effect away from the solver's force array.
                scratch = wp.zeros_like(self.plant.states[0].body_f)
                self._inputs = {
                    s.body_q.ptr: SimpleNamespace(body_q=s.body_q, body_qd=s.body_qd, body_f=scratch)
                    for s in self.plant.states
                }
                self._bindings = self._graph_inputs()
        except BaseException:
            self.close()
            raise

    def _graph_inputs(self):
        # Keep captured allocations alive and reject rebinding between decisions.
        p, h = self.plant, self.hull
        states = tuple(a for s in p.states for a in (s.body_q, s.body_qd, s.body_f))
        return (*states, p.control.mujoco.ctrl, p.hull.currents, p.data.qpos, p.data.qvel,
                p.arm.commands, h.force, h.ids, h.panels, h.fractions, h.centroids,
                h.velocity, *h.levels, h.terms, h.errors, self._shaft, self.hull_ticks,
                self.world_wrench, self._errors, self.active, self._rows, self.trace)

    def _check_owner(self):
        if current_thread() is not self._owner or wp.get_stream(self.device) is not self._stream:
            raise RuntimeError("Use the constructing thread and CUDA stream for this environment")

    def _launch(self, kernel, *args):
        super()._launch(kernel, *args)
        if kernel is task.initialize:
            self._expected = 0
            self.hull_ticks.zero_()
            self.world_wrench.zero_()
            self.hull.terms.zero_()
        elif kernel is task.command and self.graph and self._capture is None:
            # Capture before the very first integration. The parent's initial
            # eager pair would otherwise read the MJWarp convergence flag.
            with wp.ScopedCapture(device=self.device) as capture:
                self._pair()
            self._capture = capture.graph
        elif kernel is dynamics.apply:
            # The parent advances arm and motor lag first, even on graph capture.
            self._transfer(*args[3:])

    def _transfer(self, bodies, pose, twist, loads, ctrl):
        state = self._inputs[pose.ptr]
        hull = self.hull
        if bodies != 13 or ctrl.ptr != hull.force.ptr or twist.ptr != state.body_qd.ptr:
            raise RuntimeError("Valve state or control binding changed")
        state.body_f.zero_()
        hull._launch_wet(state, self._shaft)
        super()._launch(_replace_root, hull.ids, pose, twist, loads, hull.currents, hull.force,
                        self.plant.hull.surface, hull.geometry.radius, hull.terms, self._lift,
                        self._moment, self.world_wrench, self.hull_ticks, self._errors)

    def _sync(self):
        self._check_owner()
        super()._launch(_check_ticks, self.hull_ticks, self._expected, self._errors)
        super()._sync()

    def reset(self, seeds):
        """Reset a completed batch and clear diagnostic loads and tick counters."""
        self._check_owner()
        return super().reset(seeds)

    def _require_reset(self):
        self._check_owner()
        super()._require_reset()

    def reference_actions(self):
        """Damp pitch during the diagnostic approach on the owner stream."""
        actions = super().reference_actions()
        self._launch(_approach, self._rows, self.active, self._errors, self.action_dt, actions)
        return actions

    def step(self, actions):
        """Enqueue a complete decision on the original stream, including padded slots."""
        # A replay holds the original pointers and scalar launch arguments.
        # Reject a changed binding before enqueueing even a partial decision.
        self._require_reset()
        p = self.plant
        if (p.dt != .002 or p.solver.use_mujoco_cpu or p.hull.surface != -VALVE[2]
                or self.graph != p.solver.mjw_model.opt.graph_conditional
                or self.worlds != p.worlds or self._graph_inputs() != self._bindings
                or p.hull.currents is not self.hull.currents
                or p.control.mujoco.ctrl.ptr != self.hull.force.ptr):
            raise RuntimeError("Calibrated solver binding changed")
        if self._expected >= 100 * self.horizon:
            raise RuntimeError("Reset after 75 decisions")
        super().step(actions)
        self._expected += 100

    def close(self):
        """Synchronize the owner stream before releasing the graph and hull storage."""
        if self.plant is not None:
            self._check_owner()
            super().close()
            self._bindings = self._inputs = self.hull = self._shaft = None
            self.hull_ticks = self.world_wrench = None
