"""Headless checks of composed geometry and camera state."""
from contextlib import nullcontext
from types import SimpleNamespace

import mujoco
import numpy as np

from uuv_mujoco.subsea.display import Display


class Handle:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.removed = False

    def remove(self):
        self.removed = True


class Scene:
    def __init__(self):
        self.meshes = []

    def set_up_direction(self, *args): pass
    def set_background_image(self, *args, **kwargs): pass
    def configure_environment_map(self, *args, **kwargs): pass
    def configure_default_lights(self, *args, **kwargs): pass
    def configure_fog(self, *args, **kwargs): pass
    def add_light_ambient(self, *args, **kwargs): return Handle(**kwargs)
    def add_frame(self, name, **kwargs): return Handle(**kwargs)
    def add_light_directional(self, name, **kwargs): return Handle(**kwargs)
    def add_mesh_simple(self, name, vertices, faces, **kwargs):
        handle = Handle(name=name, vertices=vertices, faces=faces, **kwargs)
        self.meshes.append(handle)
        return handle
    def add_line_segments(self, name, points, **kwargs): return Handle(points=points)


class Server:
    def __init__(self):
        self.scene = Scene()
        self.callbacks = []
        self.clients = {}
    def on_client_connect(self, callback): self.callbacks.append(callback)
    def get_clients(self): return self.clients
    def atomic(self): return nullcontext()


def fixture():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="box" size="1 2 .1" pos="2 0 -1" rgba=".2 .3 .4 .5"/>
      <geom type="sphere" size=".2" rgba="1 1 1 0"/>
      <body name="base_link" pos="1 2 3"><freejoint/>
        <geom type="box" size=".1 .2 .3" pos=".5 0 0" euler="0 0 90" mass="1"/>
      </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_geometry_transform_alpha_and_body_motion():
    model, data = fixture()
    server = Server()
    display = Display(server, model, data)
    assert len(server.scene.meshes) == 2
    world, body = server.scene.meshes
    assert world.opacity == .5
    assert np.allclose(world.vertices.mean(axis=0), [2, 0, -1])
    assert np.allclose(np.ptp(body.vertices, axis=0), [.4, .2, .6])
    assert np.allclose(body.vertices.mean(axis=0), [.5, 0, 0])
    data.qpos[:3] = [3, 4, 5]
    mujoco.mj_forward(model, data)
    display.update(data)
    assert np.allclose(display.bodies[1].position, [3, 4, 5])


def test_camera_follow_preserves_orbit_and_replacement():
    model, data = fixture()
    server = Server()
    display = Display(server, model, data)
    client = SimpleNamespace(camera=SimpleNamespace())
    server.clients[1] = client
    server.callbacks[0](client)
    client.camera.position = np.array([5., 6., 7.])
    client.camera.look_at = np.array([1., 2., 3.])
    data.qpos[:3] += [1, 0, 0]
    mujoco.mj_forward(model, data)
    display.update(data)
    display.update(data)
    # A browser can echo its old pose after each update. The scene root,
    # independent of that feedback, keeps the vehicle pinned to the orbit.
    assert np.allclose(client.camera.position, [5, 6, 7])
    assert np.allclose(client.camera.position - display.root.position, [6, 6, 7])
    assert np.allclose(client.camera.look_at - display.root.position, [2, 2, 3])
    data.qpos[0] += 19.
    mujoco.mj_forward(model, data)
    display.update(data)
    assert np.allclose(display.bodies[1].position + display.root.position, [1., 2., 3.])
    late = SimpleNamespace(camera=SimpleNamespace())
    server.callbacks[0](late)
    assert np.allclose(late.camera.look_at, [1, 2, 3])
    display.set_view("free")
    frozen = display.root.position.copy()
    data.qpos[0] -= 3.
    mujoco.mj_forward(model, data)
    display.update(data)
    assert np.array_equal(display.root.position, frozen)
    display.set_view("overview")
    assert np.allclose(display.root.position, 0.)
    display.trail = True
    display.update(data)
    data.qpos[0] += 1
    mujoco.mj_forward(model, data)
    display.update(data)
    assert display.track is not None
    previous = list(display.handles)
    new = Display(server, model, data)
    assert all(h.removed for h in previous)
    assert len(server.callbacks) == 1
    assert server._subsea_display is new
    new.set_view('free')


def test_heightfield_is_rendered():
    model = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <hfield name="terrain" nrow="2" ncol="2" size="2 3 1 .1" elevation="0 0 0 1"/>
      </asset><worldbody><geom type="hfield" hfield="terrain"/></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    server = Server()
    Display(server, model, data)
    mesh = server.scene.meshes[0]
    assert np.allclose(np.ptp(mesh.vertices, axis=0), [4, 6, 1])
    assert mesh.faces.shape == (2, 3)


def test_cave_map_faces_the_corridor_below_the_roof():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <site name="mission_goal" pos="20 0 -3.2"/>
        <site name="cave_return" pos="0 0 -3.2"/>
        <body name="base_link" pos="0 0 -3.2"><geom size=".2"/></body>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    display = Display(Server(), model, data)
    client = SimpleNamespace(camera=SimpleNamespace())
    display.focus(client, "overview")
    eye, target = client.camera.position, client.camera.look_at
    assert eye[0] < -2 < 0 < target[0]
    assert max(abs(eye[1]), abs(target[1])) < 1.
    assert -5 < eye[2] < -1 and -5 < target[2] < -1
