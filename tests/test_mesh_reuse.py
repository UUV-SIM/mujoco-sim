"""The mesh cache in conftest.py must not change an imported scene."""

from itertools import count

import numpy as np
import pytest

SCENE = """<mujoco><asset><mesh name="part" file="part.obj" inertia="{inertia}"/></asset><worldbody>
<body name="base"><freejoint/><geom type="mesh" mesh="part" rgba=".2 .4 .6 1"/></body>
</worldbody></mujoco>"""
FACES = "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
# Each run needs a mesh that no earlier test has imported.
SIZES = count(3)


def _import(folder, size, inertia="legacy"):
    import newton

    folder.mkdir(exist_ok=True)
    (folder / "scene.xml").write_text(SCENE.format(inertia=inertia))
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
    size = next(SIZES)
    _import(tmp_path / "a", size)
    parsed = len(calls)
    _import(tmp_path / "b", size)
    assert parsed and len(calls) == parsed


def test_second_import_does_not_compute_mass_properties(tmp_path, monkeypatch):
    pytest.importorskip("newton")
    from newton._src.utils import import_mjcf

    # Only the convex mode calls a function that can be counted.
    hull, calls = import_mjcf._mesh_hull_faces, []
    monkeypatch.setattr(import_mjcf, "_mesh_hull_faces", lambda *a: calls.append(1) or hull(*a))
    size = next(SIZES)
    _import(tmp_path / "a", size, "convex")
    computed = len(calls)
    _import(tmp_path / "b", size, "convex")
    assert computed and len(calls) == computed


# A cube with its top face dented inward, so the convex hull and a vertex limit change the result.
CUBE = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)] + [[0.5, 0.5, 0.6]])
CUBE_FACES = np.array([
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
    [0, 2, 6], [0, 6, 4], [1, 5, 8], [5, 7, 8], [7, 3, 8], [3, 1, 8],
])


def _assert_same_properties(actual, expected):
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, reference)


@pytest.mark.parametrize("mode", ["legacy", "convex", "shell"])
def test_reused_mass_properties_are_exact_copies(mode):
    pytest.importorskip("newton")
    from newton._src.utils import import_mjcf

    reuse = import_mjcf._mesh_mass_properties
    expected = reuse.__wrapped__(CUBE, CUBE_FACES, mode, 0)
    for _ in range(3):
        properties = reuse(CUBE, CUBE_FACES, mode, 0)
        _assert_same_properties(properties, expected)
        properties[1][:] = 7
        properties[2][:] = 7


@pytest.mark.parametrize(
    "first, second",
    [
        ((CUBE, CUBE_FACES, "legacy", 0, None), (CUBE * 2, CUBE_FACES, "legacy", 0, None)),
        ((CUBE, CUBE_FACES, "legacy", 0, None), (CUBE, CUBE_FACES[:-2], "legacy", 0, None)),
        ((CUBE, CUBE_FACES, "legacy", 0, None), (CUBE, CUBE_FACES, "shell", 0, None)),
        ((CUBE, CUBE_FACES, "convex", 0, None), (CUBE, CUBE_FACES, "convex", 4, None)),
        (
            (CUBE, CUBE_FACES, "convex", 4, CUBE),
            (CUBE, CUBE_FACES, "convex", 4, CUBE * [3, 1, 0.2] + CUBE[:, [1, 2, 0]]),
        ),
    ],
    ids=["vertices", "faces", "mode", "maxhullvert", "hull_vertices"],
)
def test_different_arguments_do_not_share_mass_properties(first, second):
    pytest.importorskip("newton")
    from newton._src.utils import import_mjcf

    reuse = import_mjcf._mesh_mass_properties
    expected = [reuse.__wrapped__(*arguments) for arguments in (first, second)]
    assert expected[0][0] != expected[1][0]
    for arguments, reference in zip((first, second), expected, strict=True):
        _assert_same_properties(reuse(*arguments), reference)


def test_flat_mesh_has_no_mass_properties_on_either_call():
    pytest.importorskip("newton")
    from newton._src.utils import import_mjcf

    reuse = import_mjcf._mesh_mass_properties
    for _ in range(2):
        assert reuse(np.zeros((3, 3)), np.array([[0, 1, 2]]), "legacy", 0) is None
