import mujoco
import numpy as np
import pytest

from uuv_mujoco.subsea.echo import EchoConfig, Imager, fan_rgb


def scene(objects='', z=-1):
    xml = f'''<mujoco><worldbody><site name="echo_site" pos="0 0 {z}"/>
    {objects}</worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_wall_range_delay_and_mode():
    m, d = scene('<geom name="pipe_wall" type="box" pos="4 0 -1" size=".1 10 10"/>')
    c = EchoConfig(noise=False, beams=65, elevation_samples=3)
    f = Imager(m, c).capture(d, 2, 3)
    assert f.valid and f.sequence == 2 and f.epoch == 3
    assert abs(f.ranges_m[np.argmax(f.intensity[:, 32])] - 3.9) < (c.range_m-c.min_range_m)/c.bins
    assert f.arrival_s == pytest.approx(20/1500)
    assert EchoConfig(mode='far').fov_deg == 90
    assert fan_rgb(f, 100).shape == (51, 100, 3)


def test_dry_empty_and_seed():
    m, d = scene(z=1)
    f = Imager(m, EchoConfig()).capture(d)
    assert not f.valid and not f.intensity.any()
    m, d = scene()
    sensor = Imager(m, EchoConfig(noise=False))
    f = sensor.capture(d)
    assert f.valid and not f.intensity.any()
    sensor = Imager(m, EchoConfig())
    assert np.array_equal(sensor.capture(d, 1, 2).intensity, sensor.capture(d, 1, 2).intensity)
    assert not np.array_equal(sensor.capture(d, 1, 2).intensity, sensor.capture(d, 2, 2).intensity)


def test_left_and_occlusion():
    target = '<geom name="pipe_target" type="sphere" pos="4 1 -1" size=".4"/>'
    m, d = scene(target)
    c = EchoConfig(noise=False, beams=121, elevation_samples=1)
    f = Imager(m, c).capture(d)
    assert f.bearings_rad[np.argmax(f.intensity.sum(axis=0))] < 0
    m, d = scene(target + '<geom name="arm_plate" type="box" pos="2 .5 -1" size=".1 1 1" group="3"/>')
    g = Imager(m, c).capture(d)
    assert not g.intensity[f.ranges_m > 3].any()


@pytest.mark.parametrize('kwargs', [
    {'range_m': float('nan')}, {'hz': float('inf')}, {'sound_speed_m_s': 0},
    {'range_m': .2}, {'bins': 0}, {'beams': 1.5}, {'bins': 100000, 'beams': 100000},
    {'mode': 'other'}, {'beamwidth_deg': float('nan')}, {'radial_spread_bins': -1},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        EchoConfig(**kwargs)


def test_single_beam_material_and_bin_boundary():
    c = EchoConfig(beams=1, elevation_samples=1, noise=False, beamwidth_deg=0,
                   radial_spread_bins=0, bins=98)
    values = []
    for name in ('pipe_target', 'net_target'):
        m, d = scene(f'<geom name="{name}" type="box" pos="4 0 -1" size=".1 1 1"/>')
        frame = Imager(m, c).capture(d)
        assert frame.bearings_rad[0] == 0
        assert frame.ranges_m[np.argmax(frame.intensity)] == pytest.approx(3.85)
        values.append(frame.intensity.max())
    assert values[0] / values[1] == pytest.approx(.8 / .25)


def test_elevation_targets_and_convergence():
    # The two planes intercept different elevation rays at distinct slant ranges.
    objects = ('<geom name="pipe_a" type="sphere" pos="3 0 -.7" size=".25"/>'
               '<geom name="pipe_b" type="sphere" pos="5 0 -1.5" size=".35"/>')
    m, d = scene(objects)
    def capture(samples):
        return Imager(m, EchoConfig(beams=1, elevation_samples=samples, noise=False,
                                    radial_spread_bins=0)).capture(d).intensity[:, 0]
    fine = capture(101)
    finer = capture(201)
    assert fine[(np.arange(512) > 125) & (np.arange(512) < 170)].sum() > 0
    assert fine[(np.arange(512) > 210) & (np.arange(512) < 270)].sum() > 0
    assert fine.sum() == pytest.approx(finer.sum(), rel=.12)


def test_spread_edges_and_epoch_replay():
    from uuv_mujoco.subsea.echo import _spread
    image = np.zeros((5, 5), dtype=np.float32)
    image[0, 0] = 1
    assert _spread(_spread(image, 1, 0), 1, 1).sum() == pytest.approx(1)
    m, d = scene()
    imager = Imager(m, EchoConfig())
    assert np.array_equal(imager.capture(d, 0, 4).intensity, imager.capture(d, 0, 4).intensity)
    assert not np.array_equal(imager.capture(d, 0, 4).intensity, imager.capture(d, 0, 5).intensity)
    with pytest.raises(ValueError):
        imager.capture(d, -1)
    d.time = float('nan')
    with pytest.raises(ValueError):
        imager.capture(d)


def test_fan_overlay_and_mono():
    m, d = scene()
    f = Imager(m, EchoConfig(noise=False)).capture(d)
    raw = fan_rgb(f, 720, overlay=False, color=False)
    assert not raw.any()
    assert fan_rgb(f, 720, overlay=True).any()
    with pytest.raises(ValueError):
        fan_rgb(f, gain_db=float('nan'))


def test_display_floor_is_pre_gain_and_nonmutating():
    from dataclasses import replace
    m, d = scene()
    frame = Imager(m, EchoConfig(noise=False, bins=8, beams=8)).capture(d)
    image = np.full((8, 8), 1e-4, dtype=np.float32)
    frame = replace(frame, intensity=image)
    before = image.copy()
    assert not fan_rgb(frame, 128, gain_db=60, floor_db=-30, overlay=False).any()
    assert fan_rgb(frame, 128, floor_db=-50, overlay=False).any()
    assert np.array_equal(image, before)
    with pytest.raises(ValueError):
        fan_rgb(frame, floor_db=float('nan'))


@pytest.mark.parametrize("vehicle", ["standard", "heavy", "scout"])
def test_seabed_survey_aims_array_at_bottom_and_structure_survey_looks_forward(vehicle):
    from uuv_mujoco.subsea.plant import Plant
    from uuv_mujoco.subsea.scene import SceneConfig

    for world, degrees in (("wreck", 20), ("pipeline", 5)):
        plant = Plant(SceneConfig(world=world, vehicle=vehicle, tool="none", cad=False))
        site = plant.data.site("echo_site")
        forward = site.xmat.reshape(3, 3)[:, 0]
        assert -np.rad2deg(np.arcsin(forward[2])) == pytest.approx(degrees)
        np.testing.assert_allclose(plant.data.geom("echo_array").xmat, site.xmat)
        if world == "wreck":
            assert 5 < (site.xpos[2] + 5.) / -forward[2] < 6.2
