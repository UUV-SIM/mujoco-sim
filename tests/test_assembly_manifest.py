import json

from uuv_mujoco.subsea.assembly_manifest import assembly_manifest


def test_manifest_does_not_assume_contact_quality(tmp_path):
    missing = assembly_manifest(tmp_path)
    assert missing['jaw_asset']['status'] == 'missing_or_invalid'
    assert missing['jaw_asset']['quality'] == 'unknown'
    (tmp_path / 'newton').mkdir()
    (tmp_path / 'catalogue.json').write_text(json.dumps({
        'source_sha256': {'archive.zip': 'abc'},
        'newton_parts': {'left': 1, 'right': 1, 'body': 1},
    }))
    partial = assembly_manifest(tmp_path)
    assert partial['jaw_asset']['status'] == 'missing_or_invalid'
    for path in partial['jaw_asset']['files_sha256']:
        (tmp_path / path).write_bytes(b'fixture')
    present = assembly_manifest(tmp_path)
    assert present['jaw_asset']['status'] == 'present_unverified'
    assert all(len(digest) == 64 for digest in present['jaw_asset']['files_sha256'].values())
    assert present['jaw_asset']['quality'] == 'unknown'
    assert present['mounts_m']['arm'] == [.2, 0, -.105]
    assert [joint['name'] for joint in present['joints']] == [
        'arm_yaw', 'arm_shoulder', 'arm_elbow', 'arm_roll']
    (tmp_path / 'catalogue.json').write_text('{')
    assert assembly_manifest(tmp_path)['jaw_asset']['status'] == 'missing_or_invalid'


def test_compiled_hull_mounts_and_detachment():
    import numpy as np
    import pytest
    from uuv_mujoco.subsea.assembly_manifest import compiled_assembly
    from uuv_mujoco.subsea.scene import SceneConfig, build

    for vehicle, count in [('standard', 6), ('heavy', 8), ('scout', 3)]:
        scene = build(SceneConfig(vehicle=vehicle, world='pool', tool='none', cad=False,
                                  hardware=False, precise_jaws=False, sonar=True))
        data = compiled_assembly(scene)
        assert len(data['thrusters']) == count
        assert not data['bodies'] and not data['joints']
        assert data['echo']['tilt_deg'] == 5
        for motor in data['thrusters']:
            assert motor['parent'] == 'base_link'
            assert np.linalg.norm(motor['force_axis']) == pytest.approx(1.0)
            np.testing.assert_allclose(motor['position_m'], scene.model.site('thr_' + motor['name']).pos)
        if vehicle == 'heavy':
            assert sum(abs(motor['force_axis'][2]) > .99 for motor in data['thrusters']) == 4


def test_compiled_arm_parent_frames_and_buoyancy():
    from uuv_mujoco.subsea.assembly_manifest import compiled_assembly
    from uuv_mujoco.subsea.scene import SceneConfig, build
    scene = build(SceneConfig(vehicle='standard', world='reef', tool='arm', cad=False,
                              hardware=False, precise_jaws=False, sonar=True))
    data = compiled_assembly(scene)
    assert data['echo']['tilt_deg'] == 20
    assert {x['name'] for x in data['joints']} >= {'arm_yaw', 'arm_shoulder', 'arm_elbow',
                                                   'arm_roll', 'jaw_left_joint', 'jaw_right_joint'}
    mount = next(x for x in data['bodies'] if x['name'] == 'arm_mount')
    assert mount['parent'] == 'base_link'
    assert mount['position_m'] == [.2, 0., -.105]
    assert all(x['mass_kg'] >= 0 and x['buoyant_mass_kg_estimate'] >= 0 for x in data['bodies'])


def test_unreadable_inventory_does_not_upgrade_quality(tmp_path):
    for raw in ('[]', '{"source_sha256": {}, "newton_parts": []}', 'null'):
        (tmp_path / 'catalogue.json').write_text(raw)
        assert assembly_manifest(tmp_path)['jaw_asset']['status'] == 'missing_or_invalid'


def test_compiled_axes_and_slider_units():
    import numpy as np
    from uuv_mujoco.subsea.assembly_manifest import compiled_assembly
    from uuv_mujoco.subsea.scene import SceneConfig, build

    for vehicle, rank in [('standard', 5), ('heavy', 6), ('scout', 3)]:
        scene = build(SceneConfig(vehicle=vehicle, world='pool', tool='none' if vehicle == 'scout' else 'arm',
                                  cad=False, hardware=False, precise_jaws=False))
        data = compiled_assembly(scene)
        axes = np.array([motor['force_axis_parent'] for motor in data['thrusters']])
        positions = np.array([motor['position_m'] for motor in data['thrusters']])
        assert np.linalg.matrix_rank(np.c_[axes, np.cross(positions, axes)], tol=1e-7) == rank
        if vehicle != 'scout':
            joints = {row['name']: row for row in data['joints']}
            assert joints['newton_stroke']['unit'] == 'm'
            assert joints['jaw_left_joint']['unit'] == 'rad'
            assert joints['jaw_left_joint']['axis'] == [0, 0, 1]
            assert joints['jaw_right_joint']['axis'] == [0, 0, -1]
            assert data['tool_tip_m'] == [.285, 0., 0.]
            assert any(row['contact'] for row in data['parts'] if row['name'].startswith('jaw_'))
