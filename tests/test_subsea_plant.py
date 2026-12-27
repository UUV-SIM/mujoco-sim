"""The direct-force plant must keep controls, contact and force ownership separate."""
import numpy as np
import pytest

from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.scene import SceneConfig


@pytest.mark.parametrize("name,count,rank", [("standard", 6, 5), ("heavy", 8, 6), ("scout", 3, 3)])
def test_layout_authority_and_safe_stop(name, count, rank):
    p = Plant(SceneConfig(vehicle=name, tool="none", cad=False))
    assert len(p.indices) == count
    assert np.linalg.matrix_rank(p.allocation[p.axes]) == rank
    assert not p.data.ncon
    p.enable()
    for axis in p.axes:
        w = np.zeros(6)
        w[axis] = .25
        p.wrench(w)
        np.testing.assert_allclose((p.allocation @ p.demand)[p.axes], w[p.axes], atol=1e-12)
    p.step(15)
    assert np.linalg.norm(p.data.ctrl) > 0.
    p.stop()
    p.wrench((1, 0, 0, 0, 0, 0))
    p.step(2)
    assert np.max(np.abs(p.data.ctrl)) == 0.
    assert p.data.joint("valve").qpos[0] == pytest.approx(0., abs=1e-9)


def test_gripper_does_not_wind_up_past_stop():
    p = Plant(SceneConfig(tool="gripper", cad=False))
    p.enable()
    for pwm, expected in ((1900, 62.), (1100, 0.), (1900, 62.)):
        p.arm.command(pwm=pwm)
        p.step(1300)
        assert p.arm.state(p.data)["aperture_mm"] == pytest.approx(expected, abs=.5)
    assert not np.any(p.data.ctrl[p.indices])


def test_submerged_current_and_trim():
    p = Plant(SceneConfig(tool="arm", cad=False, current=(.16, 0., 0.)))
    v = np.array([-.16, .2, .1, .18, .41, -.2])
    assert p.drag(v) @ v < 0
    p._loads()
    assert p.data.xfrc_applied[p.base, 0] > 0.
    assert p.lift_offset[0] > 0
    for body in p.arm.bodies:
        assert p.data.xfrc_applied[body, 0] > 0.
    untrimmed = Plant(SceneConfig(tool="arm", trim=False, cad=False))
    assert p.displacement > untrimmed.displacement


def test_wrong_loadout_rejected():
    for kwargs in ({"vehicle": "scout"}, {"fixture": "valve", "tool": "gripper"},
                   {"fixture": "lift"}, {"dt": .04}, {"current": (0, 0, np.nan)}):
        with pytest.raises(ValueError):
            SceneConfig(**kwargs)


def test_manipulator_drag_follows_link_area_and_relative_flow():
    p = Plant(SceneConfig(tool="arm", cad=False))
    tool = p.model.body("arm_tool").id
    piston = p.model.body("arm_piston").id

    def drag(current):
        p.current[:] = current
        p._loads()
        return p.data.xfrc_applied[:, :2].copy()

    axial = drag([.5, 0., 0.])
    lateral = drag([0., .5, 0.])
    assert 0 < axial[piston, 0] < axial[tool, 0] / 4
    assert lateral[tool, 1] > 2 * axial[tool, 0]
    np.testing.assert_allclose(drag([-.5, 0., 0.]), -axial, atol=1e-10)
    np.testing.assert_allclose(drag([.25, 0., 0.])[tool], axial[tool] / 4, atol=1e-10)
    # Match the velocity of the water. All submerged links then feel zero drag.
    p.data.joint("world_joint").qvel[:3] = [.5, 0., 0.]
    import mujoco
    mujoco.mj_forward(p.model, p.data)
    np.testing.assert_allclose(drag([.5, 0., 0.])[p.arm.bodies], 0., atol=1e-10)


def test_direct_forces_follow_bridge_targets_only_outside_a_mission():
    from types import SimpleNamespace

    p = Plant(SceneConfig(tool="none", cad=False, sonar=False))
    try:
        forces = p.runtime.direct_forces
        forces.bridge_commands = True
        for name in forces.channels:
            p.runtime.thr_target[name] = .25
        forces.prepare_step(p.runtime)
        np.testing.assert_allclose(forces.demand, .25 * p.scene.hull.max_force)
        p.runtime.live = SimpleNamespace(mission=object())
        forces.set_forces(np.ones(len(forces.channels)))
        forces.prepare_step(p.runtime)
        np.testing.assert_allclose(forces.demand, 1.)
        p.runtime.live = None
    finally:
        p.close()


def test_public_plant_owns_one_shared_solver_and_retires_it_on_reset():
    p = Plant(SceneConfig(tool="none", cad=False, sonar=False))
    try:
        first = p.runtime
        assert p.data is first.data and p.model is first.model
        assert p.identity["engine"] == "newton-mujoco"
        assert p.identity["controller"] == "direct-force"
        samples = []
        p.step(15, after_step=lambda: samples.append(first.contact_counts["steps"]))
        assert samples == list(range(1, 16))
        assert p.tick == 15 and p.data.time == pytest.approx(.03)
        assert "imu" in p.measurements
        p.reset()
        assert p.runtime is not first and p.tick == 0 and not p.measurements
        p.step()
        assert first.contact_counts["steps"] == 15
    finally:
        p.close()
    with pytest.raises(RuntimeError, match="closed"):
        p.step()
