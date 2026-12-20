"""Short, CPU-only guards for the Heavy stability harness and live mapping."""
import argparse
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tools.heavy_stability import mapping_report, run


def test_heavy_and_scout_channel_mapping_signs_are_explicit():
    result = mapping_report()
    assert result["heavy_pwm7_pwm8"] == ["ver_rr", "ver_lr"]
    assert result["heavy_spin_signs"] == [1, 1, -1, -1, 1, -1, -1, 1]
    assert result["scout_channels"] == ["starboard", "port", "dive"]
    assert result["scout_pwm_signs"] == [1, 1, -1]
    assert result["scout_spin_signs"] == [1, -1, 1]


@pytest.mark.parametrize("tool", ["none", "gripper"])
def test_short_heavy_release_uses_live_cpu_assembly(tool):
    args = argparse.Namespace(tool=tool, scenario="release", axis=0, sign=1,
                              seconds=.005, engine="mujoco", device="cpu", current=(0., 0., 0.))
    report = run(args)
    result = report["results"][0]
    assert result["tool"] == tool
    assert result["duration_s"] == pytest.approx(.005)
    assert np.isfinite(result["end_position_m"]).all()
    assert np.isfinite(result["end_velocity"]).all()
    assert len(result["samples"]) >= 1
    assert report["gates"]["passive_60s"]["tilt_deg"] == 5.


def test_scout_tool_rejection_is_preserved():
    from uuv_mujoco.subsea.scene import SceneConfig

    with pytest.raises(ValueError, match="Scout has no manipulation mount"):
        SceneConfig(vehicle="scout", tool="gripper")


def test_tilt_scenario_applies_ten_degree_offset_from_trim():
    args = argparse.Namespace(tool="none", scenario="tilt", axis=4, sign=-1,
                              seconds=.001, engine="mujoco", device="cpu", current=(0., 0., 0.))
    result = run(args)["results"][0]
    assert result["checks"]["finite"]
    assert result["initial_rpy_deg"][1] == pytest.approx(-10., abs=.02)
    assert result["trim_rpy_deg"][1] == pytest.approx(0., abs=.02)


def test_channel_audit_is_per_thruster_and_checks_scout_and_heavy_rear():
    from tools.heavy_stability import channel_audit

    for vehicle in ("heavy", "scout"):
        result = channel_audit(vehicle, engine="mujoco", device="cpu", command=.8, seconds=.05)
        assert len(result["channels"]) == (8 if vehicle == "heavy" else 3)
        assert all(channel["positive_force_n"] > 0 for channel in result["channels"])
        assert all(channel["negative_force_n"] < 0 for channel in result["channels"])
        if vehicle == "heavy":
            assert all(channel["site_moment_norm_nm"] > 0 for channel in result["channels"])
        else:
            assert result["channels"][2]["site_moment_norm_nm"] == pytest.approx(0.)
        if vehicle == "heavy":
            assert result["channels"][6]["name"] == "ver_rr"
            assert result["channels"][7]["name"] == "ver_lr"
        else:
            assert [x["name"] for x in result["channels"]] == ["starboard", "port", "dive"]


def test_named_channel_pulses_move_in_expected_supported_axes():
    from tools.heavy_stability import channel_audit

    heavy = channel_audit("heavy", seconds=.05)
    scout = channel_audit("scout", seconds=.05)
    for result in (heavy, scout):
        for channel in result["channels"]:
            positive = np.asarray(channel["positive_motion_body_m"])
            negative = np.asarray(channel["negative_motion_body_m"])
            # A fresh identical state and opposite command must reverse the initial displacement.
            assert np.dot(positive, negative) < 0.
    assert abs(heavy["channels"][6]["positive_motion_body_m"][2]) > 0.
    assert abs(heavy["channels"][7]["positive_motion_body_m"][2]) > 0.
    assert abs(scout["channels"][0]["positive_motion_body_m"][0]) > 0.
    assert abs(scout["channels"][1]["positive_motion_body_m"][0]) > 0.
    assert abs(scout["channels"][2]["positive_motion_body_m"][2]) > 0.


@pytest.mark.parametrize("probe", ["release", "pulse", "native"])
def test_contact_ticks_include_transient_solver_contacts(monkeypatch, probe):
    from tools import heavy_stability as audit
    from uuv_mujoco.sim.runtime.physics_step_guard import record_contacts

    data = SimpleNamespace(ncon=0, time=0., xpos=np.zeros((1, 3)), qpos=np.zeros(7),
                           qvel=np.zeros(6), ctrl=np.zeros(1))
    driver = audit.mujoco if probe == "native" else SimpleNamespace(contact_data=SimpleNamespace(ncon=0))
    model = SimpleNamespace(body=lambda name: SimpleNamespace(id=0), opt=SimpleNamespace(timestep=.0005))
    runtime = SimpleNamespace(model=model, data=data, mujoco=driver, contact_counts={"contact_steps": 0},
                              initial_depth_hold={}, thr_target={})
    physics = MagicMock()
    physics.thruster_actuator_runtime.actuator_ids = {"ver_rr": 0}
    env = {"step_setup": SimpleNamespace(step_runtime=runtime), "physics_setup": SimpleNamespace(physics=physics)}
    monkeypatch.setattr(audit, "open_assembly", lambda *args, **kwargs: nullcontext(env))
    monkeypatch.setattr(audit.mujoco, "mj_forward", lambda *args: None)
    monkeypatch.setattr(audit, "_rotation_rpy", lambda *args: np.zeros(3))
    solved = iter([3, 1, 0])

    def advance(owner, set_targets):
        getattr(driver, "contact_data", data).ncon = next(solved)
        record_contacts(driver, data, owner.contact_counts)
        data.ncon = 0  # The display refresh no longer sees the solved contacts.
        data.time += model.opt.timestep

    monkeypatch.setattr(audit, "advance_assembly", advance)
    if probe == "pulse":
        result = audit._channel_pulse("heavy", "ver_rr", 1, engine="newton-mujoco",
                                      device="cpu", command=.8, seconds=.0015)
    else:
        engine = "mujoco" if probe == "native" else "newton-mujoco"
        result = audit._scenario("none", "release", 0, 1, .0015, engine, "cpu", (0., 0., 0.))
        assert [row["contacts"] for row in result["samples"]] == [1 if probe == "native" else 3, 0]
        assert not result["checks"]["no_contact"]
    assert result["contact_ticks"] == 2
