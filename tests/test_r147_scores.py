"""Regression scores must retain the clock, masks and start weights."""
import numpy as np
import pytest

from tools.r147_scores import METRICS, errors, pool


def test_unwrapped_yaw_and_joint_validity_mask():
    real = np.zeros((3, 6))
    real[0, :2] = np.nan
    real[1, 3:] = [-179., 179., -179.]
    sim = real.copy()
    sim[:, :2] = 1.
    sim[1, 3:] = [179., -179., 181.]
    rmse = errors(real, sim)
    assert rmse[0] == 1.
    assert rmse[3:] == pytest.approx([2. / np.sqrt(3), 2. / np.sqrt(3), 360. / np.sqrt(3)])
    assert METRICS[-1] == "accumulated_yaw_deg"
    sim[0, 2] = np.nan
    with pytest.raises(ValueError):
        errors(real, sim)


def test_equal_weight_per_start_not_per_sample():
    assert pool([[1., 3.], [3., 1.]]) == pytest.approx([np.sqrt(5)] * 2)
    with pytest.raises(ValueError):
        pool([])


def test_first_boundary_counts_only_strictly_earlier_samples():
    from tools.r147_compare import in_tank_samples

    assert in_tank_samples(None) == 300
    assert in_tank_samples(200) == 0
    assert in_tank_samples(201) == 1
    assert in_tank_samples(60000) == 299
    with pytest.raises(ValueError):
        in_tank_samples(60001)


def test_matched_replay_requires_identical_release_voltage_and_command_stream():
    from tools.r147_compare import check_pair

    params = dict(key="r0", mode="pwm", command_hz=100., voltage=13.4, command_sha256="a"*64,
                  release_sha256="b"*64, sources=dict(scene="c"*64, archive="d"*64))
    check_pair(params, dict(params, profile="other"))
    for key, bad in [("voltage", 13.5), ("release_sha256", "b"*63+"a"), ("command_sha256", "b"*64),
                     ("mode", "nominal"), ("command_hz", 80.)]:
        with pytest.raises(ValueError, match="Unequal"):
            check_pair(params, dict(params, **{key: bad}))


def test_open_water_cli_wont_accept_a_station_only_profile(tmp_path, monkeypatch, capsys):
    import sys
    from tools import r147_replay
    from uuv_mujoco.physics.r147 import LIVE_PROFILE

    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "r147_replay", str(tmp_path), str(out), "--device", "cpu", "--key", "r0", "--profile", LIVE_PROFILE,
    ])
    with pytest.raises(SystemExit) as exc:
        r147_replay.main()
    assert exc.value.code == 2 and not out.exists()
    message = capsys.readouterr().err
    assert "--profile" in message and "bluerov2_r147_pool" in message and LIVE_PROFILE in message
