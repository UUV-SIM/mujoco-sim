"""Exercise the station's independent mission clock with actual ECHO captures."""
from dataclasses import replace

import pytest

from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea.echo import EchoConfig
from uuv_mujoco.subsea.session import Session
from uuv_mujoco.subsea.survey import EchoClock


def test_session_binds_each_primary_echo_before_capture_and_rejects_retired_returns():
    mount = dict(kind="echo", id="nose", role="primary", position_m=[.32, 0., 0.],
                 quaternion_wxyz=[1., 0., 0., 0.])
    cfg = Setup(vehicle="scout", cad=False, sonar="echo", sensor_mounts=[mount]).scene_config()
    profile = EchoConfig.live(bins=32, beams=24, elevation_samples=1)
    session = Session(cfg, profile, engine="newton-mujoco")
    try:
        initial = session.ping
        assert initial.epoch == 1
        first = session.plant.measurements["sensor_nose"]
        assert first["capture_s"] == initial.capture_s and first["seq"] == 0
        session.load(cfg, profile)
        assert session.ping.epoch == 2
        plant = session.plant
        obs = plant.observer
        current = obs.named_samples["nose"]
        assert current["seq"] == 0 and current["epoch"] == current["generation"] == 0
        assert current is not first and current["values"]["jpeg"]
        obs.deliver_echo(initial, session.time)
        assert obs.named_samples["nose"] is current

        # Rewind the existing observer. Source epochs follow the bound origin.
        data = plant.data
        data.time = 0.
        obs.advance(data)
        assert "nose" not in obs.named_samples and "sensor_nose" not in plant.measurements
        fresh = EchoClock(plant.model, profile, epoch=3, min_delay_s=.02)
        assert not fresh.update(data)
        data.time = .0195
        obs.advance(data)
        data.time = .021
        ping, = fresh.update(data)
        for frame, when in ((session.ping, .021), (ping.frame, .019),
                            (replace(ping.frame, capture_s=float("nan")), .021),
                            (ping.frame, float("inf")), (ping.frame, .022)):
            obs.deliver_echo(frame, when)
            assert "nose" not in obs.named_samples
        obs.deliver_echo(ping.frame, .021)
        new = obs.named_samples["nose"]
        assert new["seq"] == new["generation"] == new["epoch"] == 1
        assert new["delivered_s"] == pytest.approx(.021)
    finally:
        session.close()
