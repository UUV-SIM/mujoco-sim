import pytest

from tools.common_scene_parity import actual_default, run
from uuv_mujoco.station_setup import Setup


def test_resolved_simulator_default_is_setup_default():
    setup, profile = actual_default()
    assert setup == Setup()
    assert profile == "bluerov2_cfd"


def test_actual_default_explicit_return_and_dvl_toggle_parity():
    result = run(device="cpu", engine="newton-mujoco")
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
