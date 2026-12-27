"""Standard-only Pipeline regression checks on the common CPU solver."""
from dataclasses import replace
import json

import numpy as np
import pytest

from uuv_mujoco.subsea.scene import SceneConfig, build
from uuv_mujoco.subsea.standard_valve import ValveEnv, _Purchase
from uuv_mujoco.subsea.standard_valve_trials import trial


def test_pipeline_start_is_opt_in_and_replayable():
    stock = SceneConfig(vehicle="standard", tool="gripper", sonar=False, live_instruments=True,
                        hardware=False, precise_jaws=False)
    assert "valve_start" not in stock.wire()
    scene = build(stock, profile="bluerov2_cfd")
    assert scene.model.body("base_link").pos == pytest.approx([0., 0., -3.2])
    local = replace(stock, valve_start=(14.21, .092, -3.28))
    replay = SceneConfig(**json.loads(json.dumps(local.wire())))
    compiled = build(replay, profile="bluerov2_cfd")
    assert compiled.model.body("base_link").pos == pytest.approx(local.valve_start)
    assert compiled.digest == build(local, profile="bluerov2_cfd").digest != scene.digest
    for args in ({"fixture": "valve"}, {"world": "pool"}, {"start_offset": .1},
                 {"valve_start": (14.38, 0., -3.3)}, {"valve_start": (np.nan, .08, -3.28)}):
        with pytest.raises(ValueError):
            replace(local, **args)
    with pytest.raises(ValueError, match="four-axis"):
        replace(stock, fixture="valve")


def test_first_passage_cannot_be_farmed_or_replaced_by_a_final_touch():
    score = _Purchase()
    for _ in range(49):
        score.update(0., 0., 14., True, False)
    assert score.purchase_x is None
    score.update(0., 0., 14., True, False)
    for _ in range(10):
        score.update(40., 10., 14., True, False)
        score.update(1., -10., 14., True, False)
    assert score.covered == 40.
    score.update(84., 10., 14., False, False)
    score.update(85., 10., 14., True, False)
    for _ in range(1000):
        score.update(90., 0., 13., False, True)
    assert score.hold == 1000 and score.covered == 41.
    assert not score.success(13.)


@pytest.mark.parametrize("gap", [50, 51])
def test_native_gap_and_consecutive_hold_boundaries(gap):
    score = _Purchase()
    for _ in range(50):
        score.update(0., 0., 14., True, False)
    for _ in range(gap):
        score.update(0., 0., 14., False, False)
    score.update(85., 10., 14., True, False)
    for angle, speed, released in [(84., 0., True), (90., 6., True), (90., 0., False)]:
        score.update(90., 0., 13., False, True)
        score.update(angle, speed, 13., False, released)
        assert score.hold == 0
    for _ in range(999):
        score.update(90., 0., 13., False, True)
    assert not score.success(13.)
    score.update(90., 0., 13., False, True)
    assert not score.success(13.501)
    assert score.success(13.5) == (gap == 50)


@pytest.mark.slow
def test_reference_through_real_policy_api():
    env = ValveEnv()
    try:
        obs = env.reset(701)
        p = env.plant
        assert not p.data.ncon and not p.arm.joints and len(p.arm.jaws) == 2
        assert p.model.joint("valve").range == pytest.approx([0., np.pi / 2])
        assert p.model.joint("valve").axis == pytest.approx([1., 0., 0.])
        assert p.model.dof_frictionloss[p.model.joint("valve").dofadr[0]] == pytest.approx(.08)
        assert p.model.dof_damping[p.model.joint("valve").dofadr[0]] == pytest.approx(.038)
        assert p.runtime.direct_forces._lag == pytest.approx(1 - np.exp(-.002 / .055))
        assert p.identity["engine"] == "newton-mujoco"
        assert p.identity["controller"] == "direct-force"
        for a in ([0., 0.], [np.nan, 0., 0.], [0., 0., 1.001]):
            with pytest.raises(ValueError):
                env.step(a)
        assert p.tick == 0
        for i in range(1, env.horizon + 1):
            assert obs.shape == (len(env.observation_names),)
            assert np.all(np.abs(obs) <= 1.)
            obs, reward, term, trunc, info = env.step(env.reference_action())
            json.dumps(info, allow_nan=False)
            assert np.isfinite(reward) and not info["unsafe"]
            assert info["physics_steps"] == 100 * i
            assert info["elapsed_s"] == pytest.approx(env.action_dt * i)
            assert max(map(abs, info["applied_n"])) <= 35.
            if term or trunc:
                break
        assert term and not trunc and info["success"]
        assert 85 <= info["angle_deg"] <= 95
        assert info["coverage_deg"] >= .90 * 85 and info["longest_gap_s"] <= .10
        assert .5 <= info["peak_force_n"] <= 500
        assert info["hold_s"] >= 2 and info["retreat_m"] >= .5
        assert info["stroke_m"] >= .9 * .0135 and not info["load_n"]
        with pytest.raises(RuntimeError):
            env.step(np.zeros(3))
        obs2 = env.reset(701)
        assert env.plant.tick == 0 and env.score == _Purchase()
        assert np.isfinite(obs2).all()
    finally:
        env.close()


@pytest.mark.parametrize("mode", ["zero", "open", "disabled",
                                  pytest.param("locked", marks=pytest.mark.slow)])
def test_no_false_success(tmp_path, mode):
    result = trial(tmp_path, 701, mode)
    assert not result["success"] and result["reason"] == "timeout"
    assert result["max_angle_deg"] < .01
    assert result["physics_steps"] == 7500
    assert (result["bilateral_s"] > 0) == (mode == "locked")
    if mode == "zero":
        assert abs(result["roll_deg"]) < 1.
        assert result["phase"] == "approach"


def test_latched_grasp_does_not_supply_turn_or_mask_contact_faults(monkeypatch):
    """Command no turn on the plant, then exercise scorer faults on samples only."""
    env = ValveEnv()
    try:
        env.reset(701)
        for _ in range(25):
            action = env.reference_action()
            action[1] = 0.
            _, _, _, _, info = env.step(action)
        assert info["bilateral_s"] >= 1. and info["max_angle_deg"] < 1.
        assert info["target_deg"] == 0.
        p = env.plant
        left, right = (p.model.geom("jaw_" + side + "_finger").id for side in ("left", "right"))
        rows = []
        monkeypatch.setattr(p.arm, "solved_contacts", lambda _: iter(rows))

        def sample(finger, sign, load):
            normal = np.array([0., sign, 0.])
            point = p.data.geom("valve_handle").xpos + .015 * normal
            return env.handle, finger, point, normal, load

        rows.extend([sample(left, 1, 2.), sample(right, 1, 2.)])
        env._sample()
        assert not env.bilateral
        rows[1] = sample(right, -1, .49)
        env._sample()
        assert not env.bilateral
        rows[1] = sample(right, -1, 499.)
        env._sample()
        assert env.bilateral and env.fault == "overload"
        rows[:] = [sample(p.model.geom("arm_tool_head").id, 1, 1.)]
        env._sample()
        assert "arm_tool_head" in env.fault
    finally:
        env.close()
