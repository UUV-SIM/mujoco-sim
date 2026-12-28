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


def test_native_balance_and_pressure_keep_their_archived_columns():
    from tools.r147_replay import _load_deltas

    terms = np.arange(84.).reshape(2, 7, 6)
    balance = np.arange(66.).reshape(2, 33)
    resistance = np.arange(24.).reshape(2, 12)
    loads, pressure = _load_deltas(terms, balance, resistance)
    for i, start in enumerate((6, 15, 21, 27)):
        np.testing.assert_array_equal(loads[:, 6*i:6*i+6], terms[:, i+3] - balance[:, start:start+6])
    np.testing.assert_array_equal(pressure, terms[:, 0] + terms[:, 1] - resistance[:, 6:])
    for invalid in ((np.zeros((2, 8, 6)), balance, resistance),
                    (terms, balance[:1], resistance), (terms, balance, resistance[:, :-1])):
        with pytest.raises(ValueError, match="load comparison"):
            _load_deltas(*invalid)


def test_replay_trace_requires_current_model_and_ordered_terms(tmp_path):
    import json
    from tools.r147_compare import load
    from tools.r147_replay import DT, MANIFEST, TERMS, sha

    profile = "bluerov2_r147"
    folder = tmp_path / f"nominal-{profile}-cpu-r0"
    folder.mkdir()
    path = folder / "trajectory.npz"
    raw = np.zeros((301, 13))
    raw[:, 3] = 1.
    np.savez_compressed(path, raw=raw, signals=np.zeros((301, 6)), applied=np.ones((2400, 6)),
                        terms=np.zeros((300, len(TERMS), 6)))
    row = dict(key="r0", mode="nominal", profile=profile, device="cpu", samples=300, ticks=60000,
               dt=DT, contacts=0, actual="cpu", cpu_solver=False, command_hz=80, trajectory_sha256=sha(path))
    metrics = folder / "metrics.json"
    args = tmp_path, "nominal", profile, "cpu", "r0"
    v4 = "55748298a3e4f4e1f3dbfb48058cdaeffaafbf81614393ed57b247cf23aa32f3"
    for labels in ({}, dict(model_sha256="0"*64, term_names=TERMS),
                   dict(model_sha256=v4, term_names=TERMS),
                   dict(model_sha256=MANIFEST, term_names=TERMS[::-1])):
        metrics.write_text(json.dumps(row | labels))
        with pytest.raises(ValueError, match="replay identity"):
            load(*args)
    metrics.write_text(json.dumps(dict(row, model_sha256=MANIFEST, term_names=TERMS)))
    assert load(*args)[1]["terms"].shape == (300, 7, 6)
