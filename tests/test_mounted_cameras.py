"""Exercise the named RGB stream at the observer and station boundaries."""
from base64 import b64decode
from dataclasses import replace
from io import BytesIO
import json
from threading import Event, get_ident
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image
import pytest

from uuv_mujoco import simulator, viser_app
from uuv_mujoco.bridge.mounted_sensors import MountedSensors
from uuv_mujoco.bridge.underwater_camera_sensor_model import (
    UnderwaterCameraSensorModel, UnderwaterOpticsConfig, load_underwater_camera_profile,
)
from uuv_mujoco.sensor_layout import parse_sensor_layout, sensor_layout_wire
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea import viewer_optics
from uuv_mujoco.subsea.optics import underwater
from uuv_mujoco.subsea.scene import build


BOW = dict(id="bow", kind="camera", role="primary", position_m=[.255, 0, .064],
           quaternion_wxyz=[.5, .5, -.5, -.5], camera_mode="optical-hd")
SIDE = dict(BOW, id="side", role="auxiliary", position_m=[0, .32, 0],
            quaternion_wxyz=[1, 0, 0, 0], camera_mode="optical", camera_water="dark")


def test_layout_round_trip_and_validation(tmp_path):
    light = dict(BOW, camera_mode="light")
    wire = sensor_layout_wire([light, SIDE])
    assert wire[0].keys() == BOW.keys() - {"camera_mode"}
    path = tmp_path / "mounts.json"
    path.write_text(json.dumps(wire))
    args = ["--sensor-layout", str(path), "--simple"]
    setup = simulator.selection(simulator.parser().parse_args(args))
    assert setup.mount_wire() == wire
    assert simulator.selection(simulator.parser().parse_args(args + ["--headless"])) == setup
    assert Setup.parse(setup.wire()) == setup
    for changes in (dict(kind="imu"), dict(camera_mode="other"), dict(camera_water="fog"),
                    dict(camera_mode="light", camera_water="dark")):
        with pytest.raises(ValueError):
            parse_sensor_layout([dict(BOW, **changes)])


def rig(*mounts, offline=True):
    setup = Setup(cad=False, world="pipeline", sensor_mounts=mounts)
    model = build(setup.scene_config()).model
    data = mujoco.MjData(model)
    data.qpos[:3] = [13.3, .25, -3.1]
    mujoco.mj_forward(model, data)
    owner = SimpleNamespace(model=model, _base_id=model.body("base_link").id,
                            native_sensors=SimpleNamespace(reset_named=lambda: None),
                            _water_surface_z=-1.5)
    packets = []
    sensors = MountedSensors(owner, setup, 17, lambda k, p: packets.append((k, p)), offline=offline)

    def tick(stamp):
        data.time = stamp
        sensors.clock.update(stamp)
        sensors.inputs = SimpleNamespace(motion=SimpleNamespace(time_s=stamp, position_enu=data.qpos[:3]),
                                         rotation=np.eye(3))
        sensors.advance(data, True)

    return sensors, data, packets, tick


def test_mounted_snapshot_matches_one_optical_pass_and_station_jpeg():
    sensors, data, packets, tick = rig(BOW, SIDE, dict(SIDE, id="light", camera_mode="light",
                                                     camera_water="coastal"))
    model = data.model
    initial = data.qpos.copy()
    model.cam_fovy[model.camera("sensor_side").id] = 63.
    seen = []
    sensors.owner._surface_height_sampler = lambda p, t: seen.append((p, t)) or -1.5
    try:
        tick(0.)
        data.qpos[0] += 3.
        sensors.owner._surface_height_sampler = lambda *_: 0.
        tick(.01)
        assert not packets
        tick(.02)
        assert data.qpos[0] == initial[0] + 3.
        np.testing.assert_allclose(seen[1][0], initial[:3] + SIDE["position_m"])
        assert [key for key, _ in packets] == ["sensor_bow", "sensor_side", "sensor_light"]
        assert packets[-1][1]["values"]["width"] == 320
        pilot = SimpleNamespace(run_id="test", latest=dict(packets), fresh=lambda _: True)
        pilot.latest["clock"] = sensors.clock.packet()
        desk = viser_app.Console(pilot, 8765, viewer_mode="none", missions=False)
        desk.simulation = SimpleNamespace(setup=SimpleNamespace(sensor_mounts=sensors.mounts))
        ws = SimpleNamespace(respond=lambda status, _: status)
        data.qpos[:] = initial
        data.time = 0.
        mujoco.mj_fwdPosition(model, data)
        for mount, (_, packet), size in zip(sensors.mounts, packets, [(960, 540), (320, 180)]):
            assert (packet["seq"], packet["capture_s"], packet["arrival_s"], packet["delivered_s"]) == (
                0, 0., .02, .02)
            values = packet["values"]
            assert (values["width"], values["height"]) == size
            jpeg = b64decode(values["jpeg"], validate=True)
            assert Image.open(BytesIO(jpeg)).size == size
            request = SimpleNamespace(headers={"Host": "localhost:8765"},
                                      path=f"/mounted.jpg?run=test&id={mount.id}&epoch=0&seq=0")
            assert desk._request(ws, request).body == jpeg
            request.path = request.path.replace("seq=0", "seq=1")
            assert desk._request(ws, request) == 404
            with viewer_optics.OpticalView(model, *size, mounted_names=(mount.name,)) as view:
                frame = view.capture(data, mount.name, water=mount.camera_water, surface_z_m=-1.5)
            assert frame["spec"]["lamps"] == "mounted sites"
            assert frame["spec"]["shadow_pass"] and frame["spec"]["surface_materials"]
            profile = replace(load_underwater_camera_profile(), optics=UnderwaterOpticsConfig())
            seed = int(np.random.SeedSequence(17, spawn_key=tuple(mount.id.encode())).generate_state(1)[0])
            electronics = UnderwaterCameraSensorModel(profile, camera_name=mount.name, seed=seed)
            rgb, diagnostics = electronics.process(frame["wet"], sequence=0)
            assert diagnostics.noise_applied
            expected = BytesIO()
            Image.fromarray(rgb).save(expected, format="JPEG", quality=90)
            assert jpeg == expected.getvalue()
    finally:
        sensors.close()


def test_water_paths_and_submerged_horizon():
    image = np.full((1, 2, 3), 180, dtype=np.uint8)
    depth = np.array([[.4, 8.]])
    options = dict(lamps=False, position=[0, 0, 2], rotation=np.eye(3))
    dry = underwater(image, depth, 50, surface_z_m=-7., **options)
    wet = underwater(image, depth, 50, surface_z_m=3., **options)
    np.testing.assert_array_equal(dry, image)
    assert wet[0, 1, 0] < wet[0, 0, 0] < dry[0, 0, 0]
    assert underwater(image, depth, 50, "clear", surface_z_m=3., **options)[0, 1, 0] > wet[0, 1, 0]
    # A nearly horizontal ray ends before it reaches the surface.
    options.update(rotation=np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]]), surface_z_m=3.)
    far = np.full_like(depth, 100.)
    np.testing.assert_array_equal(underwater(image, far, 50, far_m=100., **options),
                                  underwater(image, far, 50, **options))


def test_busy_live_worker_rewind_expiry_and_gl_thread(monkeypatch):
    entered, resume = Event(), Event()
    threads = []

    class SlowView:
        def __init__(self, *args, **kwargs):
            threads.append(get_ident())

        def __enter__(self):
            return self

        def __exit__(self, *args):
            threads.append(get_ident())

        def capture(self, scene, *args, **kwargs):
            threads.append(get_ident())
            entered.set()
            assert resume.wait(5)
            return {"wet": np.full((8, 12, 3), 255, np.uint8)}

    monkeypatch.setattr(viewer_optics, "OpticalView", SlowView)
    sensors, _, packets, tick = rig(SIDE, offline=False)
    batch = sensors.cameras
    try:
        tick(1.)
        assert entered.wait(5)
        first = batch.job
        tick(1.4)
        tick(0.)
        assert batch.job is first and not packets
        resume.set()
        first.result(timeout=5)
        tick(.01)
        batch.job.result(timeout=5)
        tick(.21 + 1.e-6)
        assert not packets
        batch.job.result(timeout=5)
        tick(.24)
        assert len(packets) == 1
        assert packets[0][1]["epoch"] == packets[0][1]["generation"] == 1
        assert packets[0][1]["capture_s"] == pytest.approx(.210001)
        tick(.4)
        sensors.reset()
        batch.job.result(timeout=5)
        tick(.42)
        assert not sensors.latest and len(packets) == 1
    finally:
        resume.set()
        sensors.close()
    assert len(set(threads)) == 1 and threads[0] != get_ident()


def test_gl_failure_closes_already_created_context(monkeypatch):
    closed = []

    class Broken(viewer_optics.OpticalView):
        def __init__(self, model, width, *args, **kwargs):
            if width == 960:
                raise RuntimeError("unavailable")
            super().__init__(model, width, *args, **kwargs)

        def __exit__(self, *args):
            super().__exit__(*args)
            closed.append(get_ident())

    monkeypatch.setattr(viewer_optics, "OpticalView", Broken)
    with pytest.raises(RuntimeError, match="offscreen GL"):
        rig(SIDE, BOW)
    assert len(closed) == 1 and closed[0] != get_ident()


def test_optical_camera_leaves_cpu_plant_and_other_deliveries_unchanged():
    from uuv_mujoco.subsea.mission_runtime import open_mission

    def run(mounts):
        setup = Setup(cad=False, sensor_mounts=mounts, sonar="ping360", world="pipeline")
        with open_mission(setup.scene_config(), device="cpu", physics_profile="bluerov2_cfd") as plant:
            received = []
            plant.observer.send = lambda k, p: received.append((k, p)) if not k.startswith("sensor_") else None
            plant.enable()
            plant.demand[:] = [3., -2., 1., -1., 1., 1.]
            plant.step(240)
            assert ("sensor_bow" in plant.measurements) == bool(mounts)
            assert {key for key, _ in received} >= {"dvl", "imu", "bar30", "ping360"}
            return np.r_[plant.data.qpos, plant.data.qvel, plant.data.ctrl], received

    original, before = run([])
    actual, after = run([dict(BOW, camera_mode="optical")])
    np.testing.assert_array_equal(actual, original)
    assert before == after


@pytest.mark.parametrize("capture, observation, status", [
    (.4, .599999, 200),
    (.4, .6, 404),
    (np.cumsum(np.full(800, .0005))[-1], np.cumsum(np.full(1200, .0005))[-1], 404),
    (.4, .600001, 404),
])
def test_live_optical_expiry_on_station_clock(capture, observation, status, tmp_path, monkeypatch):
    from uuv_mujoco.pilot import Options, Pilot, ROOT
    from uuv_mujoco.station_sensors import streams

    monkeypatch.setenv("UUV_RUN_ID", "expiry")
    sensors, _, packets, tick = rig(dict(BOW, camera_mode="optical"), offline=False)
    pilot = Pilot(None, None, None, Options(record_path=tmp_path / "expiry"))
    pilot.mount_streams = streams(sensors.mounts)
    desk = viser_app.Console(pilot, 8765, viewer_mode="none", missions=False)
    desk.simulation = SimpleNamespace(setup=SimpleNamespace(sensor_mounts=sensors.mounts))
    request = SimpleNamespace(headers={"Host": "localhost:8765"},
                              path="/mounted.jpg?run=expiry&id=bow&epoch=0&seq=0")
    ws = SimpleNamespace(respond=lambda code, _: SimpleNamespace(status_code=code))

    def receive(key, row):
        payload = SimpleNamespace(to_bytes=lambda: json.dumps(row).encode())
        pilot.receive(SimpleNamespace(key_expr=ROOT + key, payload=payload))

    try:
        tick(capture)
        sensors.cameras.job.result(timeout=10)
        tick(observation)
        receive("clock", dict(seq=0, **sensors.clock.packet()))
        for key, row in packets:
            receive(key, row)
        response = desk._request(ws, request)
        assert response.status_code == status
        assert len(packets) == int(status == 200)
        if status == 200:
            assert response.body == b64decode(packets[0][1]["values"]["jpeg"])
            # Even a frame delivered just in time expires before the next job finishes.
            receive("clock", dict(seq=1, epoch=0, sim_ns=600_000_000))
            assert desk._request(ws, request).status_code == 404
    finally:
        sensors.close()


def test_water_level_preserves_submerged_coating_in_delivered_jpeg():
    def capture(level):
        sensors, data, packets, tick = rig(BOW)
        try:
            sensors.owner._water_surface_z = level
            tick(0.)
            tick(.02)
            jpeg = b64decode(packets[0][1]["values"]["jpeg"])
            return data, np.asarray(Image.open(BytesIO(jpeg))).astype(float)
        finally:
            sensors.close()

    data, initial = capture(0.)
    _, raised = capture(.1)
    # Identify the actual static pipework independent of rasterizer edge rules.
    model = data.model
    with viewer_optics.OpticalView(model, 960, 540) as view:
        view.capture(data, "subsea_cam", wet=False)
        view.renderer.enable_segmentation_rendering()
        labels = view.renderer.render()
    ids = [model.geom(name).id for name in ("valve_line", "valve_body", "skid_brace")]
    pipe = (labels[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(labels[:, :, 0], ids)
    assert pipe.sum() > 10000
    # Small light-gain and JPEG changes are expected. A moving texture shifts
    # thousands of pixels by tens of counts with identical seed, pose and time.
    assert np.abs(initial[pipe] - raised[pipe]).mean() < 2.
    assert np.abs(initial[~pipe] - raised[~pipe]).mean() > 0.
