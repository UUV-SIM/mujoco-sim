"""Propulsion identity survives reordered payload actuators."""
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from uuv_mujoco import viser_app
from uuv_mujoco.physics.thruster_mapping import BLUEROV2_SERVO_MAP


@pytest.mark.parametrize("slot", [0, 3, 6])
def test_display_reorders_only_named_motors(slot):
    class Packets:
        def read(self, *args, **kwargs):
            raise TimeoutError

    names = list(BLUEROV2_SERVO_MAP)
    names.insert(slot, "jaw_left_motor")
    controls = np.insert(np.arange(1., 7.), slot, 30.)
    pilot = SimpleNamespace(
        options=SimpleNamespace(device="cpu", engine="newton-mujoco", cuda_graph=None),
        fresh=lambda _: False, sub=Packets(), frame=np.r_[0., 0., np.zeros(12), controls],
        last_frame=monotonic(), phase="Ready", status="", manual=False,
        results=[], actuator_names=tuple(names), propulsion_names=BLUEROV2_SERVO_MAP,
    )
    assert viser_app.panel(pilot)["force"] == [1., 2., 3., 4., 5., 6.]


def test_reject_wrong_channels():
    from uuv_mujoco.actuator_layout import channel_indices

    assert channel_indices(("jaw", "right", "left"), ("left", "right")) == (2, 1)
    with pytest.raises(ValueError):
        channel_indices(("jaw", "left", "left"), ("left",))
    with pytest.raises(ValueError):
        channel_indices(("left",), ("missing",))
    with pytest.raises(ValueError):
        channel_indices(("left",), ("left", "left"))
