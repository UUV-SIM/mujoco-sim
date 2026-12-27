"""The mesh cache in conftest.py must not change an imported scene."""

import numpy as np
import pytest

SCENE = """<mujoco><asset><mesh name="part" file="part.obj"/></asset><worldbody>
<body name="base"><freejoint/><geom type="mesh" mesh="part" rgba=".2 .4 .6 1"/></body>
</worldbody></mujoco>"""
FACES = "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"


def _import(folder, size):
    import newton

    folder.mkdir(exist_ok=True)
    (folder / "scene.xml").write_text(SCENE)
    (folder / "part.obj").write_text(f"v 0 0 0\nv {size} 0 0\nv 0 1 0\nv 0 0 1\n{FACES}")
    builder = newton.ModelBuilder()
    builder.add_mjcf(str(folder / "scene.xml"))
    return builder


def test_reused_mesh_matches_a_new_import_and_follows_the_file(tmp_path):
    pytest.importorskip("newton")
    first, again = _import(tmp_path / "a", 1), _import(tmp_path / "b", 1)
    mesh, copy = first.shape_source[0], again.shape_source[0]
    assert mesh is not copy
    np.testing.assert_array_equal(mesh.vertices, copy.vertices)
    np.testing.assert_array_equal(mesh.indices, copy.indices)
    assert first.body_mass == again.body_mass and first.body_mass[0] > 0
    mesh.vertices[:] = 7
    np.testing.assert_array_equal(_import(tmp_path / "c", 1).shape_source[0].vertices, copy.vertices)
    # The same path with new content is parsed again.
    changed = _import(tmp_path / "a", 2)
    assert changed.shape_source[0].vertices.max() == 2
    assert changed.body_mass[0] == pytest.approx(2 * again.body_mass[0])


def test_second_import_is_not_parsed(tmp_path, monkeypatch):
    pytest.importorskip("newton")
    import trimesh

    load, calls = trimesh.load, []
    monkeypatch.setattr(trimesh, "load", lambda *a, **k: calls.append(1) or load(*a, **k))
    _import(tmp_path / "a", 3)
    parsed = len(calls)
    _import(tmp_path / "b", 3)
    assert parsed and len(calls) == parsed
