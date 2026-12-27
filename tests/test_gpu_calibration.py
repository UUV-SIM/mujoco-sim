"""Exercise bounded GPU calibration input and world isolation."""
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import pytest
wp = pytest.importorskip("warp")

from tools import gpu_calibration as gpu


def test_schedule_preserves_causal_pwm_and_voltage():
    rc = np.array([[0., 1500, 1500], [.02, 1700, 1300], [.08, 1400, 1600]])
    battery = np.array([[0., 14.], [1., 16.]])
    commands, dt, volts = gpu.schedule(rc, battery, .01, ['a', 'b'], ['a', 'b'], [1., -1.], 1., duration=.1)
    assert commands[0].tolist() == [0., 0.]
    assert commands[10].tolist() == [.5, .5]
    assert commands[70].tolist() == [-.25, -.25]
    assert dt[0] == pytest.approx(.001)
    assert np.count_nonzero(dt > 0) == 8
    assert volts[0] == pytest.approx(14.02)
    with pytest.raises(ValueError, match='Missing causal'):
        gpu.schedule(rc, battery, -.01, ['a', 'b'], ['a', 'b'], [1., -1.], 1., duration=.1)


def test_transient_voltage_at_motor_deadline(monkeypatch):
    rc = np.full((3, 7), 1500.)
    rc[:, 0] = [0., .012, .024]
    rc[1, 1] = 1790
    battery = np.array([[0., 14.6], [.012, 14.6], [.013, 14.6], [.014, 14.6], [.05, 14.6]])
    streams = {'rc-out': rc, 'battery': battery}

    def unexpected_setup(*args):
        pytest.fail('Invalid voltage reached GPU setup')

    monkeypatch.setattr(gpu, '_setup', unexpected_setup)
    for voltage in (np.nan, np.inf, -np.inf, 9., 21.):
        battery[2, 1] = voltage
        with pytest.raises(ValueError, match='voltage'):
            gpu.gpu_window(streams, 0., None, [{}], duration=.041)

    for voltage in (10., 14.6, 20.):
        battery[2, 1] = voltage
        commands, elapsed, volts = gpu.schedule(rc, battery, 0., ['a'], ['a'], [1.], 1., duration=.041)
        np.testing.assert_array_equal(np.flatnonzero(elapsed > 0), [0, 13, 25, 38])
        np.testing.assert_allclose(commands[elapsed > 0, 0], [0., .725, 0., 0.])
        assert volts[13] == pytest.approx(voltage)


@pytest.mark.parametrize('stream, column', [('rc-out', 0), ('rc-out', 1), ('battery', 0)])
def test_schedule_rejects_nonfinite_samples(stream, column):
    rc = np.array([[0., 1500.], [.012, 1790.], [.024, 1500.]])
    battery = np.array([[0., 14.6], [.013, 14.6], [.05, 14.6]])
    streams = {'rc-out': rc, 'battery': battery}
    streams[stream][1, column] = np.nan
    with pytest.raises(ValueError, match='finite'):
        gpu.schedule(rc, battery, 0., ['a'], ['a'], [1.], 1., duration=.041)


def test_screen_grid_is_bounded_and_scoped():
    profiles = gpu.candidates()
    assert len(profiles) == 27
    assert len({p['linear_damping_linear'][2] for p in profiles.values()}) == 3
    for name, candidate in profiles.items():
        original = 'prior_seeded' if name == gpu.BASELINE else name
        assert candidate == gpu.fit.grid()[original][0]
    assert set(gpu.cal.TRAINING).isdisjoint(gpu.cal.EVALUATION)


def test_setup_seeds_rotating_com_in_each_world(tmp_path):
    from scipy.spatial.transform import Rotation

    profile = gpu.candidates()[gpu.BASELINE]
    profile['hydro_pitch_moment_coeff'] = 0.
    path = tmp_path / 'base.json'
    path.write_text(json.dumps({'offline_candidate': profile}))
    rpy = [.3, -.2, .4]
    rates = [.7, -.45, .23]
    replay = gpu.cal.replay
    streams = {'attitude': np.array([[0., *rpy, *rates]]),
               'pressure2': np.array([[0., replay.SURFACE_PA + replay.RHO * replay.G]])}
    plant, _, _, _ = gpu._setup(streams, 0., path, 2, device='cpu')

    # With one pressure sample the origin is stationary, but the COM moves.
    rotation = Rotation.from_euler('xyz', rpy)
    offset = plant.model.body('base_link').ipos
    linear = rotation.apply(np.cross(rates, offset))
    assert np.linalg.norm(linear) > 1.e-4
    expected = np.r_[linear, rotation.apply(rates)]
    np.testing.assert_allclose(plant.state.body_qd.numpy()[plant.ids], np.tile(expected, (2, 1)), atol=1.e-6)


def test_actual_cuda_world_independence_with_recorded_pwm(tmp_path):
    bag = Path(os.environ.get("UUV_DFKI_BAGS", "")) / "random"
    if not bag.is_dir() or not wp.is_cuda_available():
        pytest.skip('Local recorded DFKI bag and CUDA device required')
    gpu.fit.setup_environment()
    streams = gpu.fit.streams_for(bag)
    t0 = max(a[0, 0] for a in streams.values())
    profiles = list(gpu.candidates().values())
    base = deepcopy(profiles[0])
    base['hydro_pitch_moment_coeff'] = 0.
    path = tmp_path/'base.json'
    path.write_text(json.dumps({'offline_candidate': base}))
    reference, _ = gpu.gpu_window(streams, t0, path, [profiles[0]] * 5, duration=1.)
    perturbed, _ = gpu.gpu_window(streams, t0, path,
                                   [profiles[0], profiles[1], profiles[3], profiles[9], profiles[0]], duration=1.)
    for world in range(1, 5):
        assert np.array_equal(reference[0], reference[world])
    assert np.array_equal(reference[0], perturbed[0])
    assert np.array_equal(reference[4], perturbed[4])
    # Gain, buoyancy and damping changes affect only the corresponding world.
    for world in (1, 2, 3):
        assert np.max(np.abs(perturbed[world] - reference[world])) > 1.e-6


def test_frozen_gpu_route_rechecks_scores_and_profile(tmp_path, monkeypatch):
    """A modified fit, source or training score must invalidate a saved selection."""
    sources = {"source": "unchanged"}
    monkeypatch.setattr(gpu.fit, "provenance", lambda _: sources)
    profiles = gpu.candidates()
    for key, profile in profiles.items():
        gpu.fit.save(tmp_path / f"{key}.json", {"offline_candidate": profile})
    ranking = sorted(profiles)
    metric = {"relative_depth_m": {"n": 1, "rmse": [0.]}, "rates_rad_s": {"n": 1, "rmse": [0.] * 3}}
    windows = [dict(trial=t, index=i, start_s=i * 10., horizons={str(h): metric for h in (1, 3, 5, 10)})
               for t in gpu.cal.TRAINING for i in range(3)]
    score = gpu.score_windows(windows, set(gpu.cal.TRAINING))
    screen = {k: score for k in ranking}
    cpu = {k: score for k in (gpu.BASELINE, ranking[0])}
    selected = min(cpu)
    hashes = {k: gpu.cal.sha256(tmp_path / f"{k}.json") for k in profiles}
    report = dict(training_only=True, selected=selected, gpu_ranked=ranking, gpu_screen=screen,
                  cpu_confirmation=cpu, profile_sha256=hashes[selected], candidates=hashes)
    gpu.fit.save(tmp_path / "report.json", report)
    gpu.fit.save(tmp_path / "gpu-freeze.json", dict(report_sha256=gpu.fit.digest(report),
                                                    sources_sha256=gpu.fit.digest(sources)))
    gpu.fit.save(tmp_path / "gpu-windows.json", dict.fromkeys(screen, windows))
    gpu.fit.save(tmp_path / "cpu-windows.json", dict.fromkeys(cpu, windows))
    assert gpu.check_freeze(None, tmp_path) == selected
    sources["source"] = "changed"
    with pytest.raises(ValueError, match="provenance"):
        gpu.check_freeze(None, tmp_path)
    sources["source"] = "unchanged"
    cpu_path = tmp_path / "cpu-windows.json"
    data = json.loads(cpu_path.read_text())
    data[selected][0]["horizons"]["1"]["relative_depth_m"]["rmse"][0] = 1.
    cpu_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="selection mismatch"):
        gpu.check_freeze(None, tmp_path)
    (tmp_path / f"{selected}.json").write_text("{}")
    with pytest.raises(ValueError, match="candidate changed"):
        gpu.check_freeze(None, tmp_path)
