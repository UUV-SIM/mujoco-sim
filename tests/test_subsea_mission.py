"""Reference task acceptance, timing and adversarial controls."""
from dataclasses import replace

import numpy as np
import pytest

from uuv_mujoco.subsea.echo import EchoConfig
from uuv_mujoco.subsea.mission import Mission
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.scene import SceneConfig
from uuv_mujoco.subsea.suite import scenarios
from uuv_mujoco.subsea.survey import EchoClock


def test_one_transient_finger_impact_between_control_samples_fails(monkeypatch):
    p = Plant(SceneConfig(fixture="valve", cad=False))
    m = Mission(p)
    old = p.contacts
    def contacts():
        if p.tick == 3:
            yield "jaw_left_finger", "seabed", 25.
        yield from old()
    monkeypatch.setattr(p, "contacts", contacts)
    p.enable()
    m.advance()
    assert p.tick == 10 and not p.data.ncon
    assert m.hull_hits == 1 and m.peak_hull_contact == 25.


@pytest.mark.slow
@pytest.mark.parametrize("kwargs", [{}, {"locked": True}, {"jaw_contact": False}, {"resistance": 50.}])
def test_passive_valve_requires_real_contact_and_a_movable_rotor(kwargs):
    mission = Mission(Plant(SceneConfig(fixture="valve", cad=False, **kwargs)))
    result = mission.run()
    assert result["pass"] == (not kwargs)
    if not kwargs:
        assert result["angle_deg"] == pytest.approx(90., abs=5.)
        assert result["released_hold_s"] >= 2 and result["retreat_m"] >= .5
        assert result["both_jaws_contact_samples"] > 0
    else:
        assert result["angle_deg"] < 5.


@pytest.mark.slow
def test_valid_timestamps_with_blank_images_cannot_pass_an_acoustic_survey(monkeypatch):
    cfg = SceneConfig(world="harbor", tool="none", cad=False)
    m = Mission(Plant(cfg), EchoConfig(bins=64, beams=32, elevation_samples=1, noise=False))
    real = m.echo.sensor.capture
    def blank(*args, **kwargs):
        frame = real(*args, **kwargs)
        return replace(frame, intensity=np.zeros_like(frame.intensity))
    monkeypatch.setattr(m.echo.sensor, "capture", blank)
    result = m.run()
    assert result["goal_error_m"] < .25
    assert result["echo_delivered"] > 300 and not result["pass"]
    assert result["observed_cells"] == 0


def test_all_transfer_maps_use_every_hull_with_multiple_seeds():
    plan = list(scenarios())
    assert len({r[0] for r in plan}) == len(plan)
    for world in ("harbor", "wind", "wreck", "reef", "cave"):
        runs = [r[2] for r in plan if r[1] == "transfer" and r[2].world == world]
        seeds = {c.seed for c in runs}
        assert len(seeds) >= 2
        for seed in seeds:
            assert {c.vehicle for c in runs if c.seed == seed} == {"scout", "heavy", "standard"}


def test_60_second_clock_has_600_causal_pings_and_no_reset_leak():
    p = Plant(SceneConfig(world="pool", tool="none", cad=False))
    sensor = EchoClock(p.model, EchoConfig(bins=24, beams=16, elevation_samples=1), epoch=88)
    for i in range(3001):
        p.data.time = i / 50.
        packets = sensor.update(p.data, capture=i < 3000)
        for ping in packets:
            f = ping.frame
            assert f.epoch == 88 and f.arrival_s <= p.data.time
            assert f.capture_s == pytest.approx(f.sequence/10.)
    assert sensor.next_sequence == sensor.delivered == 600 and not sensor.pending
    p.data.time = 0.
    with pytest.raises(ValueError, match="epoch"):
        sensor.update(p.data)
    fresh = EchoClock(p.model, sensor.sensor.config, epoch=89)
    assert fresh.update(p.data) == [] and fresh.latest is None


def test_two_useful_pings_cannot_mask_dropout_over_the_remaining_transect():
    from uuv_mujoco.subsea.survey import Ping, Survey

    p = Plant(SceneConfig(world="harbor", tool="none", cad=False))
    sensor = EchoClock(p.model, EchoConfig(bins=64, beams=32, elevation_samples=1, noise=False))
    frame = sensor.sensor.capture(p.data)
    useful = np.zeros_like(frame.intensity)
    useful[32, :] = .01
    survey = Survey("harbor")
    for i in range(80):
        image = useful if i < 2 else np.zeros_like(useful)
        survey.accept(Ping(replace(frame, sequence=i, capture_s=i*.1, intensity=image),
                           np.zeros(3), 0., 0., i*.25))
    assert len(survey.cells) >= 8
    assert survey.coverage == pytest.approx(2/80)


@pytest.mark.slow
@pytest.mark.parametrize("cross", [-.10, .10])
def test_scout_holds_survey_line_in_known_cross_current(cross):
    cfg = SceneConfig(world="harbor", vehicle="scout", tool="none", fixture="survey",
                      sonar=False, cad=False, current=(0., cross, 0.))
    plant = Plant(cfg)
    mission = Mission(plant)
    result = mission.run()
    assert plant.axes.tolist() == [0, 2, 5]
    assert result["goal_error_m"] < .25
    assert result["pass"]


def test_structure_tracker_projects_the_recorded_sonar_roll():
    from uuv_mujoco.subsea.survey import Ping, Survey

    p = Plant(SceneConfig(world="pipeline", tool="none", cad=False))
    clock = EchoClock(p.model, EchoConfig(bins=12, beams=12, elevation_samples=1, noise=False))
    frame = clock.sensor.capture(p.data)
    bearings = np.linspace(-.9, -.6, 12)
    # A 30-degree roll shortens the horizontal projection of each port ray.
    projected = np.cos(np.pi / 6)
    ranges = 1.37 / (-np.sin(bearings) * projected)
    frame = replace(frame, intensity=np.eye(12), ranges_m=ranges, bearings_rad=bearings)
    target = Survey("pipeline")
    target.accept(Ping(frame, np.zeros(3), 0., 0., basis_xy=np.diag([1., projected])))
    assert target.line == pytest.approx(1.37)
    assert abs(target.lateral_target) < 1.e-9


def test_stationary_or_short_baseline_echoes_do_not_confirm_a_defect():
    from uuv_mujoco.subsea.survey import Survey

    survey = Survey("pipeline")
    # Four distinct pings are not four independent views of a target.
    survey.votes.extend((i, 7.0, i*.02) for i in range(20))
    assert survey.detections() == []
    survey.votes.append((20, 7.1, .75))
    assert survey.detections() == [7.0]


def test_cross_current_protocol_pairs_hulls_and_currents_within_each_seed():
    from collections import defaultdict

    from uuv_mujoco.subsea.suite import current_scenarios

    plan = list(current_scenarios())
    groups = defaultdict(set)
    assert len(plan) == len({row[0] for row in plan}) == 138
    for _, _, cfg, _, expected in plan:
        assert expected and cfg.cad
        assert cfg.current[0] == cfg.current[2] == 0.
        groups[cfg.fixture, cfg.world, cfg.seed].add((cfg.vehicle, cfg.current[1]))
    assert len(groups) == 16
    for (task, _, _), observed in groups.items():
        hulls = ("standard", "heavy", "scout") if task == "survey" else ("standard", "heavy")
        assert observed == {(hull, flow) for hull in hulls for flow in (-.10, 0., .10)}


@pytest.mark.slow
@pytest.mark.parametrize("seed,cross", [(31, -.10), (73, 0.)])
def test_standard_can_complete_an_inspection_without_direct_pitch_control(seed, cross):
    cfg = SceneConfig(vehicle="standard", fixture="inspection", seed=seed, cad=False,
                      current=(0., cross, 0.))
    plant = Plant(cfg)
    assert 4 not in plant.axes
    result = Mission(plant, EchoConfig(seed=cfg.seed)).run()
    assert result["pass"] and result["true_positive"] == 3
    assert result["false_positive"] == result["hull_contact_samples"] == 0
    assert result["released_hold_s"] >= 2.


@pytest.mark.parametrize("distance, visible", [(1.8, True), (4.0, False)])
def test_grazing_beam_footprint_must_resolve_the_pipe_interval(distance, visible):
    from uuv_mujoco.subsea.survey import Ping, Survey

    p = Plant(SceneConfig(world="pipeline", tool="none", cad=False))
    sensor = EchoClock(p.model, EchoConfig(beams=256, bins=256, elevation_samples=1, noise=False))
    frame = sensor.sensor.capture(p.data)
    # Draw the same apparent protrusion at two incidence angles.
    angles = frame.bearings_rad
    active = angles < -.2
    image = np.zeros_like(frame.intensity)
    indices = np.flatnonzero(active)
    image[indices, indices] = 1.
    y = np.full_like(angles, 1.37)
    closest = np.abs(angles + np.arctan2(1.1, distance)).argsort()[:4]
    y[closest] = 1.1
    ranges = y / np.maximum(-np.sin(angles), .01)
    target = Survey("pipeline")
    target.accept(Ping(replace(frame, intensity=image, ranges_m=ranges), np.zeros(3), 0., 0.))
    assert bool(target.votes) is visible
