import numpy as np
import pytest

from uuv_mujoco.subsea.optics import underwater


@pytest.mark.parametrize('z', [-.1, 0., .1])
def test_horizon_and_occlusion(z):
    rgb = np.zeros((41, 81, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 100., np.float32)
    rgb[:, 15:25] = (240, 50, 20)
    depth[:, 15:25] = .02
    rotation = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    image = underwater(rgb, depth, 65., position=[0, 0, z], rotation=rotation,
                       lamps=False, far_m=100.)
    assert image[2, 40, 2] > 80
    assert image[2, 40].tolist() != image[-3, 40].tolist()
    assert image[2, 20, 0] > 220
    assert image[-3, 20, 0] > 220
    assert not np.any(rgb[:, 40])
    assert np.all(depth[:, 40] == 100.)
