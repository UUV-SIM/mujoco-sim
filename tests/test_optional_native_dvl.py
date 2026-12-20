"""Check capability validation at the native Zenoh publisher boundary."""
from types import SimpleNamespace
from unittest.mock import MagicMock
import sys

import pytest

from bridge.zenoh_sensors import SensorPublisher


def owner(enabled, site):
    return SimpleNamespace(_imu_sensor_model_enabled=True, _bar30_sensor_model_enabled=True,
                           _dvl_sensor_model_enabled=enabled, _dvl_site_id=site,
                           sensor_input=object(), _ping360=None, enable_sitl=False,
                           _dvl_device_emulator_enabled=False,
                           model=SimpleNamespace(opt=SimpleNamespace(timestep=.0005)))


def test_disabled_dvl_opens_native_publisher(monkeypatch):
    session = MagicMock()
    monkeypatch.setitem(sys.modules, 'zenoh', SimpleNamespace(Config=MagicMock, open=lambda _: session))
    publisher = SensorPublisher(owner(False, -1), 17447)
    publisher.close()
    session.close.assert_called_once()


def test_enabled_dvl_requires_mount(monkeypatch):
    monkeypatch.setitem(sys.modules, 'zenoh', SimpleNamespace())
    with pytest.raises(ValueError, match='Enabled A50 has no sensor site'):
        SensorPublisher(owner(True, -1), 17447)


def test_composed_scene_without_dvl_publishes_native_measurements():
    import mujoco
    from uuv_mujoco.station_setup import Setup
    from uuv_mujoco.subsea.scene import build
    from bridge.sensor_runtime import SensorRuntime

    model = build(Setup(dvl=False, sonar='off').scene_config()).model
    runtime = SensorRuntime(model, lambda *_: None, enable_dvl=False, enable_ping360=False)
    try:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        runtime.publish(data)
        assert not runtime._dvl_sensor_model_enabled
        assert runtime._dvl_sensor_new_deliveries == ()
    finally:
        runtime.shutdown()


def test_enabled_dvl_with_missing_site_is_rejected():
    from uuv_mujoco.station_setup import Setup
    from uuv_mujoco.subsea.scene import build
    from bridge.sensor_runtime import SensorRuntime

    model = build(Setup(dvl=False, sonar='off').scene_config()).model
    with pytest.raises(ValueError, match='Mount imu_site'):
        SensorRuntime(model, lambda *_: None, enable_dvl=True, enable_ping360=False)


def test_first_ping_shares_prepublication_clock(monkeypatch):
    import numpy as np

    session = MagicMock()
    monkeypatch.setitem(sys.modules, 'zenoh', SimpleNamespace(Config=MagicMock, open=lambda _: session))
    runtime = owner(False, -1)
    publisher = SensorPublisher(runtime, 17447)
    try:
        runtime.simulation_clock.update(.14)
        publisher._send = MagicMock()
        publisher._send_ping(SimpleNamespace(sim_time_s=.13, angle_grad=3, profile=np.arange(2)))
        assert publisher._send.call_args.args[1]["arrival_s"] == pytest.approx(.14)
    finally:
        publisher.close()


def test_first_assembly_failure_closes_zenoh(monkeypatch):
    from bridge import assembly_observations

    session = MagicMock()
    monkeypatch.setitem(sys.modules, 'zenoh', SimpleNamespace(Config=MagicMock, open=lambda _: session))
    monkeypatch.setattr(assembly_observations, "AssemblyObservations", MagicMock(side_effect=ValueError("setup")))
    with pytest.raises(ValueError, match="setup"):
        SensorPublisher(owner(False, -1), 17447, setup=object())
    session.close.assert_called_once()
