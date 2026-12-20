import pytest

from tools.common_scene_parity import actual_default, run
from uuv_mujoco.station_setup import Setup


def test_resolved_simulator_default_is_setup_default():
    setup, profile = actual_default()
    assert setup == Setup()
    assert profile == "bluerov2_r147_live"


@pytest.mark.parametrize("engine,device,expected", [
    ("newton-mujoco", "cpu", "bluerov2_r147_live"),
    ("newton-mujoco", "cuda", "bluerov2_r147_live"),
    ("mujoco", "cpu", "bluerov2_cfd"),
])
def test_default_calibration_tracks_the_selected_solver(engine, device, expected):
    assert actual_default(engine, device) == (Setup(), expected)


@pytest.mark.parametrize("engine,device,requested,expected", [
    ("newton-mujoco", "cpu", "bluerov2_cfd", "bluerov2_r147_live"),
    ("newton-mujoco", "cuda", "bluerov2_cfd", "bluerov2_r147_live"),
    ("mujoco", "cpu", "bluerov2_r147_live", "bluerov2_cfd"),
    ("mujoco", "cpu", "bluerov2_cad", "bluerov2_cfd"),
])
def test_nondefault_calibration_rejected_before_opening(engine, device, requested, expected, monkeypatch):
    monkeypatch.setattr("tools.common_scene_parity.open_mission", lambda *a, **kw: pytest.fail("Opened a solver"))
    with pytest.raises(ValueError, match=f"Actual default calibration is {expected}, requested {requested}"):
        run(engine=engine, device=device, profile=requested)


@pytest.mark.parametrize("engine,profile,expected", [
    ("newton-mujoco", None, "bluerov2_r147_live"),
    ("mujoco", None, "bluerov2_cfd"),
    ("newton-mujoco", "bluerov2_r147_live", "bluerov2_r147_live"),
    ("mujoco", "bluerov2_cfd", "bluerov2_cfd"),
])
def test_actual_default_explicit_return_and_dvl_toggle_parity(engine, profile, expected):
    result = run(device="cpu", engine=engine, profile=profile)
    assert result["profile"] == expected
    assert result["passed"]
    assert "stereo_left" in result["checks"] and "subsea_cam" in result["checks"]


@pytest.mark.parametrize("engine,device", [("mujoco", "cuda"), ("newton", "cpu"), ("legacy", "cuda"),
                                           ("legacy", "cpu"), ("newton-mujoco", "auto")])
def test_unsupported_backend_fails_closed(engine, device, monkeypatch):
    def unexpected_session(*args, **kwargs):
        pytest.fail("Unsupported comparisons must fail before opening a solver")

    monkeypatch.setattr("tools.common_scene_parity.open_mission", unexpected_session)
    with pytest.raises(ValueError, match="Unsupported engine/device"):
        run(device=device, engine=engine)
