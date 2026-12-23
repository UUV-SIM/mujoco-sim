"""Canonical CAD solids and the pinned archive download, without vendor files."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from uuv_mujoco.subsea import hardware
from uuv_mujoco.subsea.cad_mesh import split_solids


def _assembly():
    # The two boxes share a face count, so their order rests on the geometry.
    first, second = trimesh.creation.box((1., 2., 3.)), trimesh.creation.box((2., 1., 1.))
    second.apply_translation((5., 0., 0.))
    ball = trimesh.creation.icosphere(subdivisions=1)
    ball.apply_translation((-5., 0., 0.))
    return trimesh.util.concatenate((first, second, ball))


def _shuffled(mesh, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(mesh.vertices))
    faces = np.argsort(order)[mesh.faces][rng.permutation(len(mesh.faces))]
    faces = np.array([np.roll(face, rng.integers(3)) for face in faces])
    return trimesh.Trimesh(vertices=mesh.vertices[order], faces=faces, process=False)


def test_split_solids_ignores_face_and_vertex_order():
    mesh = _assembly()
    expected = split_solids(mesh)
    assert [len(solid.faces) for solid in expected] == [12, 12, 80]
    assert all(solid.is_watertight for solid in expected)
    # Positive volumes confirm that every triangle kept its outward winding.
    assert sorted(solid.volume for solid in expected) == pytest.approx(
        sorted(solid.volume for solid in mesh.split(only_watertight=False)))
    assert min(solid.volume for solid in expected) > 0
    for seed in range(5):
        actual = split_solids(_shuffled(mesh, seed))
        for a, b in zip(actual, expected, strict=True):
            assert a.vertices.tobytes() == b.vertices.tobytes()
            np.testing.assert_array_equal(a.faces, b.faces)


def test_split_solids_ignores_the_sign_of_zero():
    mesh = trimesh.creation.box((1., 1., 1.))
    mesh.apply_translation((.5, .5, .5))
    vertices = mesh.vertices + 0.0
    zeros = vertices == 0
    vertices[zeros] = -0.0
    signed = trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)
    # The input must hold signed zeros, or the comparison below proves nothing.
    assert zeros.any() and np.signbit(signed.vertices[zeros]).all()
    assert not np.signbit(mesh.vertices[zeros]).any()
    (expected,), (actual,) = split_solids(mesh), split_solids(signed)
    assert actual.vertices.tobytes() == expected.vertices.tobytes()
    np.testing.assert_array_equal(actual.faces, expected.faces)


def test_fetch_uses_pinned_urls_and_hashes(monkeypatch, tmp_path):
    calls = {}

    def create(**options):
        calls.update(options)
        return SimpleNamespace(fetch=lambda name: str(options["path"] / name))

    monkeypatch.setitem(sys.modules, "pooch", SimpleNamespace(create=create))
    result = hardware.fetch(tmp_path)
    assert calls["base_url"] == "https://cad.bluerobotics.com/"
    assert calls["registry"] == {name: "sha256:" + digest for name, digest in hardware.SOURCES.items()}
    assert calls["path"] == tmp_path and calls["retry_if_failed"] == 2
    assert result["files"] == [str(tmp_path / name) for name in hardware.SOURCES]


def test_fetch_names_the_requirements_without_pooch(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pooch", None)
    with pytest.raises(ImportError, match="requirements-cad.txt"):
        hardware.fetch(tmp_path)
