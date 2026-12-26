"""Offline and live-era optical products stay tied to one immutable pose."""
import asyncio
import os
from io import BytesIO
from types import SimpleNamespace
import time

import mujoco
import numpy as np
from PIL import Image
import pytest

from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea.scene import build
from uuv_mujoco.station_viewer import apply_frame


@pytest.fixture
def station_scene():
    setup = Setup("scout", "none", "echo", False, "reef")
    scene = build(setup.scene_config())
    data = mujoco.MjData(scene.model)
    frame = np.r_[.2, 1., data.qpos, np.ones(scene.model.nu)]
    return setup, scene, frame


def test_pose_and_physical_actuator_frame_are_applied_together(station_scene):
    _, scene, frame = station_scene
    data = mujoco.MjData(scene.model)
    assert apply_frame(scene.model, data, frame)
    assert (data.ctrl == 1.).all() and data.time == .2
    assert not apply_frame(scene.model, data, frame[:-1])
    assert not apply_frame(scene.model, data, np.r_[-.5, frame[1:]])


def test_live_optics_advertise_registered_cameras_and_fence_run_and_sequence(station_scene):
    from uuv_mujoco.station_visual import VisualFeed
    setup, scene, frame = station_scene
    feed = VisualFeed("trial", scene.model)

    async def check():
        frames = feed.publish(2, frame, time.monotonic())
        assert feed.camera_ids[0] == "inspection_forward" and "subsea_cam" in feed.camera_ids
        assert len(frames) == 3 * len(feed.camera_ids)
        assert not any(item["camera"] in ("observer", "chase", "tool_cam") for item in frames)
        item = frames[0]
        assert item["seq"] == 2 and item["run"] == "trial" and item["capture_s"] == .2
        assert await feed.get(item["src"].replace("trial", "x")) is None
        assert await feed.get(item["src"] + "&seq=2") is None
        assert await feed.get("/camera.jpg") is None
        frame[:] = 0.
        assert feed.snapshots[2][1][0] == .2
        feed.clear()
        assert await feed.get(item["src"]) is None

    try:
        asyncio.run(check())
    finally:
        feed.close()


def test_sensor_reports_keep_loss_invalidity_and_simulated_age_separate():
    from uuv_mujoco.station_visual import sensor_reports
    pilot = SimpleNamespace(fresh=lambda k: k != "tool",
                            latest={"imu": dict(capture_s=1., arrival_s=1.02, seq=6,
                                                gyro_rad_s=[0.] * 3, accel_m_s2=[0.] * 3),
                                    "dvl": dict(capture_s=1., arrival_s=1.06, seq=4, valid=False),
                                    "tool": dict(capture_s=0., seq=0),
                                    "echo": dict(capture_s=1.08, arrival_s=1.1, seq=1, valid=True, lost=1)},
                            lost={"imu": 4, "echo": 1})
    rows = sensor_reports(pilot, 1100000000)
    assert rows["imu"] == pytest.approx(dict(valid=True, age_ms=100., delay_ms=20., lost=4))
    assert rows["dvl"]["valid"] is False and "tool" not in rows and "bar30" not in rows
    assert rows["echo"]["lost"] == 2
    assert not sensor_reports(pilot, 999000000)


@pytest.mark.skipif(not os.environ.get("MUJOCO_GL"), reason="requires offscreen GL")
def test_capture_registered_rgb_depth_and_water_on_one_worker(station_scene, monkeypatch):
    from uuv_mujoco import station_visual
    from uuv_mujoco.station_visual import VisualFeed
    # Software rendering can miss the live deadline while other tests use the CPU.
    monkeypatch.setattr(station_visual, "_MAX_AGE_S", 30.)
    setup, scene, frame = station_scene
    feed = VisualFeed("raster", scene.model)
    try:
        # Do not include context compilation in the live deadline.
        for camera in feed.camera_ids[:2]:
            product = feed.executor.submit(feed.capture, frame, camera).result(timeout=30)
            images = [np.asarray(Image.open(BytesIO(product[k])).convert("RGB")) for k in ("rgb", "wet", "depth")]
            assert images[0].shape == images[1].shape == images[2].shape
            assert not np.array_equal(images[0], images[1])
            assert np.isfinite(images).all()

        async def verify():
            import json
            frames = feed.publish(71, frame, time.monotonic())
            depth = next(f for f in frames if f["kind"] == "depth" and f["camera"] == "subsea_cam")
            raw = await feed.get(depth["raw_src"])
            with np.load(BytesIO(raw), allow_pickle=False) as packet:
                assert packet["depth_m"].shape == (270, 480)
                assert packet["depth_m"].dtype == np.float32
                assert packet["rgb"].shape == packet["wet"].shape == (270, 480, 3)
                assert np.isfinite(packet["depth_m"]).all()
                assert str(packet["run"]) == "raster" and int(packet["seq"]) == 71
                spec = json.loads(str(packet["spec"]))
                assert spec["time_s"] == depth["capture_s"] and spec["name"] == "subsea_cam"
                assert spec["source"] == "mounted" and not spec["rtx"]
            assert await feed.get(depth["raw_src"].replace("seq=71", "seq=70")) is None
            feed.clear()
            assert await feed.get(depth["raw_src"]) is None

        asyncio.run(verify())
    finally:
        feed.close()
