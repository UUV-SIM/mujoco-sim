"""CAD conversion and visual-only composition without proprietary fixtures."""
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest
import trimesh

from uuv_mujoco.subsea.heavy_cad import apply_heavy, prepare_heavy
from uuv_mujoco.subsea.scene import SceneConfig, build


def test_prepare_and_apply_preserves_physics(tmp_path, monkeypatch):
    mesh = trimesh.creation.box(extents=(100, 80, 60))
    stl = trimesh.exchange.stl.export_stl(mesh)
    heavy, t200 = tmp_path / 'heavy.zip', tmp_path / 't200.zip'
    with zipfile.ZipFile(heavy, 'w') as z:
        for suffix in ('GUARD-X1B', 'BUOYANCY-X1B1', 'FAIRING-X1G'):
            z.writestr(f'BROV2-HEAVY-P-{suffix}.STL', stl)
    with zipfile.ZipFile(t200, 'w') as z:
        z.writestr('T200.STL', stl)
    paths = prepare_heavy(heavy, tmp_path / 'cache', t200_archive=t200)
    assert set(paths) == {'guard', 'foam', 'fairing', 'guard_mirror', 'foam_mirror', 'fairing_mirror', 't200', 'stock_dark'}
    source = trimesh.load(paths['t200'], force='mesh')
    np.testing.assert_allclose(source.extents, [.08, .06, .1], atol=1e-7)
    original = trimesh.load(Path(__file__).resolve().parents[1] / 'uuv_mujoco/assets/bluerov2_standard/body_material_10.obj', force='mesh')
    filtered = trimesh.load(paths['stock_dark'], force='mesh')
    assert 0 < len(original.faces) - len(filtered.faces) < len(original.faces) // 4
    root = ET.fromstring(build(SceneConfig(vehicle='heavy', tool='none', cad=False)).xml)
    base = root.find("./worldbody/body[@name='base_link']")
    sites = ET.tostring(root.find('actuator'))
    guard = base.find("geom[@name='heavy_guard_1_0.12']")
    before = (guard.get('contype'), guard.get('conaffinity'), guard.get('pos'), guard.get('size'))
    apply_heavy(root, base, Path('cache'))
    assert ET.tostring(root.find('actuator')) == sites
    assert (guard.get('contype'), guard.get('conaffinity'), guard.get('pos'), guard.get('size')) == before
    assert guard.get('rgba') == '0 0 0 0'
    assert len(base.findall("geom[@mesh='heavy_cad_t200']")) == 4
    assert base.find("geom[@name='ver_rf_duct_0']") is None
    monkeypatch.chdir(tmp_path)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    assert model.ngeom > 0
    with pytest.raises(ValueError):
        apply_heavy(root, base, 'cache')


def test_absolute_asset_path_is_supported(tmp_path):
    root = ET.fromstring('<mujoco><asset/><worldbody><body/></worldbody></mujoco>')
    apply_heavy(root, root.find('./worldbody/body'), tmp_path)
    assert root.find("./asset/mesh[@name='heavy_cad_t200']").get('file') == str(tmp_path / 't200.stl')


def test_heavy_stock_filter_removes_only_inboard_motor_components():
    from uuv_mujoco.subsea.heavy_cad import filtered_stock
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    source = Path(__file__).resolve().parents[1] / 'uuv_mujoco/assets/bluerov2_standard/body_material_10.obj'
    original = trimesh.load_mesh(source)
    filtered = trimesh.load_mesh(filtered_stock(source))
    # Horizontal motor geometry lies well ahead and behind the former central pair.
    for sign in (-1, 1):
        before = original.vertices[sign * original.vertices[:, 0] > .09]
        after = filtered.vertices[sign * filtered.vertices[:, 0] > .09]
        assert len(before) == len(after)
        np.testing.assert_allclose(np.sort(before, axis=0), np.sort(after, axis=0))
    faces = filtered.faces
    a, b, c = faces.T
    _, labels = connected_components(coo_matrix((np.ones(len(a) * 3),
        (np.r_[a, b, c], np.r_[b, c, a])), shape=(len(filtered.vertices), len(filtered.vertices))),
        directed=False)
    for label in np.unique(labels[a]):
        points = filtered.vertices[labels == label]
        lo, hi = points.min(axis=0), points.max(axis=0)
        center, size = (lo + hi) / 2, hi - lo
        assert not (abs(center[0] - .0025) < .012 and .095 < abs(center[1]) < .125
                    and -.065 < center[2] < .04 and .025 < size[0] < .105
                    and .025 < size[1] < .105 and size[2] < .065)
