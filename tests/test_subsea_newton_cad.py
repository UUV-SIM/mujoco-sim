"""CAD preparation, mechanical clearances and visual-only hardware boundaries."""
import json

import numpy as np
import pytest

from uuv_mujoco.subsea.hardware import asset_dir
from uuv_mujoco.subsea.jaw_contact import _partition
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.scene import SceneConfig


def test_partition_keeps_a_tooth_and_an_internal_window():
    cv2 = pytest.importorskip("cv2")
    outer = np.array([(0, 0), (2, 0), (3, 1), (4, 0), (6, 0), (6, 4), (0, 4)], np.float32)
    hole = np.array([(1, 2), (5, 2), (5, 3), (1, 3)], np.float32)
    shapes = _partition([outer, hole])
    assert all(cv2.isContourConvex(p) for p in shapes)
    assert sum(cv2.contourArea(p) for p in shapes) == pytest.approx(19.)
    for point in ((3., .5), (2., 2.5)):
        assert all(cv2.pointPolygonTest(p, point, False) < 0 for p in shapes)


requires_cad = pytest.mark.skipif(not (asset_dir() / "catalogue.json").is_file(),
                                  reason="Requires locally prepared manufacturer CAD")


@requires_cad
@pytest.mark.parametrize("side,faces", [("left", 3248), ("right", 3952)])
def test_actual_jaws_preserve_mesh_and_section_volume(side, faces):
    import trimesh

    folder = asset_dir() / "newton"
    jaw = trimesh.load_mesh(folder / (side + ".stl"))
    assert jaw.is_watertight and len(jaw.faces) == faces
    assert jaw.extents == pytest.approx([.07503, .04065, .0156], abs=.0001)
    layers = json.loads((folder / "contact.json").read_text())[side]
    volume = sum((hi-lo)*row["area_mm2"] for row in layers for lo, hi in row["intervals_mm"])
    assert volume * 1.e-9 == pytest.approx(jaw.volume, rel=.015)
    assert len(layers) == 2 and min(len(layer["polygons_mm"]) for layer in layers) > 30


@pytest.mark.slow
@requires_cad
def test_cad_visual_and_collision_geometry_are_distinct():
    p = Plant(SceneConfig(fixture="valve", cad=True, precise_jaws=True))
    m = p.model
    assert m.nmesh > 600 and p.data.ncon == 0
    for side, count in (("left", 3248), ("right", 3952)):
        jaw = m.geom("newton_" + side)
        assert m.mesh_facenum[jaw.dataid[0]] == count
        assert jaw.group[0] == 4 and not jaw.contype[0] and not jaw.conaffinity[0]
        assert m.geom("jaw_" + side + "_finger").group[0] == 3
        assert m.geom("jaw_" + side + "_finger").contype[0] > 0
    for key in ("newton_pusher", "newton_slide_pin"):
        assert m.geom(key).bodyid[0] == m.body("arm_piston").id
    assert m.geom("newton_pivot").bodyid[0] == m.body("arm_tool").id
    simple = Plant(SceneConfig(fixture="valve", cad=True, precise_jaws=False))
    np.testing.assert_array_equal(simple.model.body_mass, m.body_mass)
    np.testing.assert_array_equal(simple.model.body_inertia, m.body_inertia)
    np.testing.assert_allclose(simple.data.site_xpos, p.data.site_xpos)
    assert simple.model.ngeom < m.ngeom - 500


@pytest.mark.slow
@requires_cad
@pytest.mark.parametrize("tool", ["gripper", "arm"])
def test_detailed_jaw_lift_checks_both_sides_and_release(tool):
    from uuv_mujoco.subsea.mission import Mission

    p = Plant(SceneConfig(world="pool", fixture="lift", tool=tool, sonar=False,
                          cad=False, precise_jaws=True))
    result = Mission(p).run()
    assert result["pass"] and result["hold_s"] >= 3.
    assert result["max_lift_m"] >= .10 and abs(result["final_height_m"]) < .02
    assert 10 < result["peak_sum_jaw_normal_n"] < 250.
    assert not any("jaw_" in a or "jaw_" in b for a, b, _ in p.contacts())
