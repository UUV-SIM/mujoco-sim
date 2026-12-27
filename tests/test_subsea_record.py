from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from uuv_mujoco.subsea.echo import EchoConfig, EchoFrame
from uuv_mujoco.subsea.record import Recorder, Replay
from uuv_mujoco.subsea.scene import SceneConfig, build
from uuv_mujoco.subsea.survey import Ping


def fake_mission():
    scene = build(SceneConfig(world='pool', vehicle='standard', tool='none', cad=False))
    data = mujoco.MjData(scene.model)
    mujoco.mj_forward(scene.model, data)
    arm = SimpleNamespace(target=np.zeros(4), pwm=1500)
    plant = SimpleNamespace(scene=scene, config=scene.config, model=scene.model, data=data,
                            demand=np.zeros(len(scene.hull.motors)), arm=arm, enabled=True,
                            contact_forces=list)
    return SimpleNamespace(plant=plant, phase='Ready', dvl=None)


def test_roundtrip_and_quaternion_interpolation(tmp_path):
    mission = fake_mission()
    p = mission.plant
    out = tmp_path / 'run'
    with Recorder(out) as record:
        record.sample(mission)
        p.data.time = 1
        p.data.qpos[0] += 2
        p.data.qpos[3:7] = [0, 0, 0, 1]
        mission.phase = 'Done'
        record.sample(mission)
        record.finish({'ok': True})
    replay = Replay(out)
    assert replay.duration == 1
    data = replay.seek(.5)
    assert data.qpos[0] == pytest.approx(p.data.qpos[0] - 1)
    assert np.abs(data.qpos[3:7]) == pytest.approx([2**-.5, 0, 0, 2**-.5])
    assert replay.phase(.5) == 'Ready'
    assert replay.phase(1) == 'Done'
    with pytest.raises(ValueError):
        replay.seek(2)
    with np.load(out / 'trace.npz', allow_pickle=False) as arrays:
        assert all(arrays[k].dtype.kind != 'O' for k in arrays.files)


def test_ping_lossless(tmp_path):
    mission = fake_mission()
    cfg = EchoConfig(bins=2, beams=2)
    frame = EchoFrame(np.array([[.1, .2], [.3, .4]], dtype=np.float32), 0., .1, True,
                      cfg, np.array([1., 2.]), np.array([-.1, .1]), np.array([.5, 1.5, 2.5]),
                      7, 3, 'abc')
    ping = Ping(frame, np.array([1., 2., 3.]), .3, .4, basis_xy=np.diag([.94, 1.]))
    out = tmp_path / 'run'
    with Recorder(out, save_echo=True) as record:
        record.sample(mission)
        record.ping(ping, .12)
        record.finish({'ok': True})
    replay = Replay(out)
    metadata = replay.manifest['pings'][0]
    assert metadata['epoch'] == 3 and metadata['delivered_s'] == .12
    restored = replay.ping(0)
    np.testing.assert_array_equal(restored.frame.intensity, frame.intensity)
    np.testing.assert_array_equal(restored.basis_xy, ping.basis_xy)
    assert restored.frame.config == cfg and restored.heading == ping.heading
    with np.load(out / metadata['file'], allow_pickle=False) as data:
        np.testing.assert_array_equal(data['intensity'], frame.intensity)
        np.testing.assert_array_equal(data['range_edges_m'], frame.range_edges_m)


def test_invalid_and_corrupt_recordings(tmp_path):
    out = tmp_path / 'run'
    mission = fake_mission()
    record = Recorder(out)
    record.sample(mission)
    with pytest.raises(ValueError):
        record.sample(mission)
    record.finish({'ok': True})
    with pytest.raises(FileExistsError):
        Recorder(out)
    (out / 'trace.npz').write_bytes(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        Replay(out)
    with pytest.raises(ValueError):
        Replay(tmp_path / 'missing')


def test_recorder_reads_solver_contacts(tmp_path, monkeypatch):
    mission = fake_mission()
    from uuv_mujoco.subsea.plant import Plant

    solved = SimpleNamespace(contact=[SimpleNamespace(geom1=1, geom2=2, pos=np.zeros(3), frame=np.eye(3).ravel())])
    mission.plant = Plant(mission.plant.scene)
    mission.plant.arm.contact_samples = None  # Without Warp samples, read MuJoCo contacts.
    mission.plant.arm.contact_data = solved
    def contact_force(model, data, index, wrench):
        assert data is solved and index == 0
        wrench[:] = [7., 0., 0., 0., 0., 0.]
    monkeypatch.setattr(mujoco, 'mj_contactForce', contact_force)
    recorder = Recorder(tmp_path / 'contacts')
    recorder.sample(mission)
    assert recorder.contacts == [[(1, 2, 7.)]]


def test_record_uses_the_same_solved_forces_as_the_mission(tmp_path):
    mission = fake_mission()
    solved = [(1, 2, 19.5), (2, 4, 3.4)]
    from uuv_mujoco.subsea.plant import Plant

    mission.plant = Plant(mission.plant.scene)
    mission.plant.arm.contact_samples = lambda: ((a, b, None, None, f) for a, b, f in solved)
    assert [sample[2] for sample in mission.plant.contacts()] == [19.5, 3.4]
    with Recorder(tmp_path / 'run') as record:
        record.sample(mission)
        assert record.contacts == [solved]
