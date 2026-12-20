"""Viser adapter for an already composed MuJoCo model and its live data.

Create ``Display(server, model, data)`` after MuJoCo kinematics. Call ``update``
with fresh data, and ``set_view`` to select a camera. Creating another display
on the same dedicated server removes the preceding scene. ``trail`` controls
whether the vehicle path is drawn. No simulation or server is started here.
"""
from collections import deque

import mujoco as mj
import numpy as np

from .geometry import surface_mesh
from .observer_preview import ObserverPreview
from .pool_faces import pool_from_model
from .pool_view import PoolView, open_water


def _sand(scene, vertices, faces):
    """Tile a matte seabed on the existing box with unchanged world coordinates."""
    from tempfile import TemporaryDirectory

    import trimesh
    from PIL import Image
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    from .materials import texture_files

    with TemporaryDirectory(prefix="subsea-seabed-") as work:
        albedo, _ = texture_files(work, "sand", 0)
        with Image.open(albedo) as tile:
            pigment = np.asarray(tile).astype(float) * (.49, .57, .55)
        material = PBRMaterial(
            baseColorTexture=Image.fromarray(pigment.astype(np.uint8)), roughnessFactor=.98,
            metallicFactor=0., doubleSided=True)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        mesh.visual = TextureVisuals(uv=vertices[:, :2] / 2.4, material=material)
        return scene.add_mesh_trimesh('/Subsea/Seabed', mesh, cast_shadow=False, receive_shadow=False)


class Display:
    """Display model geoms and track bodies using MuJoCo's world transforms."""

    def __init__(self, server, model, data):
        old = getattr(server, '_subsea_display', None)
        if old is not None:
            old.close()
        self.server, self.model = server, model
        self.mode = 'follow'
        self.air = {}
        self.trail = False
        self.path = deque(maxlen=400)
        self.track = None
        self.handles = []
        self.bodies = {}
        self.base = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'base_link')
        if self.base < 0:
            self.base = 1 if model.nbody > 1 else 0
        self.center = np.array(data.xpos[self.base], dtype=float)
        self.tip = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "tool_tip")
        self.scout = any(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name) >= 0
                         for name in ("scout_hull", "scout_hull_1"))
        self.overview = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "mission_goal") >= 0
        self.cave = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "cave_return") >= 0
        self.tool_center = data.site_xpos[self.tip].copy() if self.tip >= 0 else self.center.copy()
        scene = server.scene
        scene.set_up_direction('+z')
        self.anchor = self.center.copy()
        self.root = scene.add_frame('/Subsea', show_axes=False, position=np.zeros(3))
        self.root.position = np.zeros(3)
        self.handles.append(self.root)
        self.preview = ObserverPreview(model)
        tank = pool_from_model(model)
        self.pool = PoolView(scene, "/Subsea/Pool", tank) if tank else None
        tiled = {face.geom_id for face in tank.faces} if tank else set()
        if not self.pool:
            gradient = np.linspace([21, 66, 79], [17, 60, 74], 256).astype(np.uint8)
            scene.set_background_image(np.repeat(gradient[:, None, :], 32, axis=1), format='png')
            scene.configure_environment_map(None)
            scene.configure_default_lights(enabled=False, cast_shadow=False)
            scene.configure_fog(1.4, 9.5, color=(2, 15, 21))
            self.handles.append(scene.add_light_ambient('/Subsea/Ambient', intensity=1.1,
                                                        color=(173, 204, 214)))
            self.handles.append(scene.add_light_directional('/Subsea/Sun', position=(2, -3, 6),
                                                            intensity=2., color=(242, 251, 255)))
            self.handles.append(scene.add_light_directional('/Subsea/Fill', position=(-3, 1, 2),
                                                            intensity=.93, color=(158, 221, 242)))
        batches = {}
        for i in range(model.ngeom):
            mat = int(model.geom_matid[i])
            rgba = np.array(model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[i])
            if i in tiled or rgba[3] <= 0 or model.geom_group[i] in (3, 5):
                continue
            body = int(model.geom_bodyid[i])
            vertices, faces = surface_mesh(model, i)
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, model.geom_quat[i])
            vertices = vertices @ rot.reshape(3, 3).T + model.geom_pos[i]
            if model.geom(i).name == "seabed":
                self.handles.append(_sand(scene, vertices, faces))
                self.handles.append(scene.add_glb('/Subsea/Water', open_water(model.geom(i)),
                                                  cast_shadow=False, receive_shadow=False))
                continue
            # Keep box corners crisp while smoothing curved parts.
            flat = int(model.geom_type[i]) == mj.mjtGeom.mjGEOM_BOX
            key = (body, tuple(float(x) for x in rgba), flat)
            batches.setdefault(key, []).append((vertices, faces))
        for (body, rgba, flat), meshes in batches.items():
            if body not in self.bodies:
                self.bodies[body] = scene.add_frame(f'/Subsea/body{body}', show_axes=False,
                                                    position=data.xpos[body].copy(), wxyz=data.xquat[body].copy())
                self.handles.append(self.bodies[body])
            vertices, faces, offset = [], [], 0
            for v, f in meshes:
                vertices.append(v)
                faces.append(f + offset)
                offset += len(v)
            handle = scene.add_mesh_simple(f'/Subsea/body{body}/batch{len(self.handles)}',
                                           np.concatenate(vertices), np.concatenate(faces),
                                           color=tuple(round(c*255) for c in rgba[:3]),
                                           opacity=rgba[3] if rgba[3] < 1. else None,
                                           side='front', flat_shading=flat,
                                           cast_shadow=bool(self.pool), receive_shadow=bool(self.pool))
            self.handles.append(handle)
        server._subsea_display = self
        if getattr(server, '_subsea_connect_registered', False) is not True:
            def connected(client):
                current = getattr(server, '_subsea_display', None)
                if current is not None:
                    if hasattr(client.camera, "on_update"):
                        def orbit(_):
                            active = getattr(server, '_subsea_display', None)
                            if active is not None:
                                active._medium(client)
                        client.camera.on_update(orbit)
                    current.focus(client, 'follow' if current.mode == 'free' else current.mode)
            async def disconnected(client):
                current = getattr(server, '_subsea_display', None)
                if current is not None:
                    current.air.pop(id(client), None)
                    current.preview.disconnect(client)
                    if current.pool:
                        current.pool.disconnect(client)
            server.on_client_connect(connected)
            if hasattr(server, 'on_client_disconnect'):
                server.on_client_disconnect(disconnected)
            server._subsea_connect_registered = True
        elif self.pool or self.preview.names:
            for client in server.get_clients().values():
                self.focus(client)

    def close(self):
        """Remove the scene without adding or retaining client callbacks."""
        self.preview.close()
        if self.pool:
            self.pool.close()
        if self.track is not None:
            self.track.remove()
            self.track = None
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()
        if getattr(self.server, '_subsea_display', None) is self:
            self.server._subsea_display = None

    def _medium(self, client):
        """Use the eye in world coordinates, including follow-mode root motion."""
        if not hasattr(client, "scene") or not hasattr(client.camera, "position"):
            return
        in_air = bool(client.camera.position[2] >= self.root.position[2])
        if self.air.get(id(client)) == in_air:
            return
        self.air[id(client)] = in_air
        if self.pool:
            self.pool.set_air(client, in_air)
        else:
            client.scene.configure_fog(1.4, 9.5, color=(21, 66, 79), enabled=not in_air)
        colours = ([122, 185, 228], [233, 245, 250]) if in_air else ([46, 119, 143], [9, 39, 54])
        gradient = np.linspace(*colours, 256).astype(np.uint8)
        client.scene.set_background_image(np.repeat(gradient[:, None, :], 32, axis=1), format="png")

    def focus(self, client, mode='follow'):
        if mode not in ('follow', 'side', 'overview', 'tool', 'free'):
            raise ValueError(f'Unknown view: {mode}')
        if mode == 'free':
            return
        offsets = {'follow': (1.04, -1.38, .72), 'side': (0, -1.66, .23),
                   'overview': (0, -15, 13), 'tool': (-.133, -.261, .137)}
        target = self.center.copy()
        if mode == 'overview':
            target = np.array((10., .8, -3.55)) if self.overview else np.array((0., 0., -3.35))
            if self.overview:
                target[0] = self.model.site("mission_goal").pos[0] / 2
            if self.cave:
                # Look through the entrance. An overhead map shows only the roof.
                target = np.array((6., 0., -2.7))
                offsets['overview'] = (-11.5, -.45, .35)
            elif not self.overview:
                offsets['overview'] = (0, -5, 8)
        elif mode == 'tool':
            target = self.tool_center.copy()
        elif self.tip >= 0:
            target += (self.tool_center-self.center)*.39
        elif self.scout:
            offsets['follow'] = (1.35, -2.27, .95)
            offsets['side'] = (0., -2.6, .3)
        target += np.asarray(self.root.position)
        if self.pool:
            self.pool.focus(client, target, mode, scout=self.scout)
            self.preview.connect(client)
            self.air.pop(id(client), None)
            self._medium(client)
            return
        self.preview.connect(client)
        client.camera.up_direction = (0., 0., 1.)
        client.camera.position = target + offsets[mode]
        client.camera.look_at = target
        client.camera.fov = .86 if mode == 'overview' else .59
        client.camera.near = .01
        self._medium(client)

    def set_view(self, mode):
        if mode not in ('follow', 'side', 'overview', 'tool', 'free'):
            raise ValueError(f'Unknown view: {mode}')
        self.mode = mode
        if mode == 'free':
            return
        self.anchor = (self.tool_center if mode == 'tool' else self.center).copy()
        self.root.position = np.zeros(3)
        for client in self.server.get_clients().values():
            self.focus(client, mode)

    def update(self, data):
        point = np.array(data.xpos[self.base], dtype=float)
        self.preview.offer(data.qpos, data.time)
        self.tool_center = data.site_xpos[self.tip].copy() if self.tip >= 0 else point.copy()
        with self.server.atomic():
            for body, handle in self.bodies.items():
                handle.position = data.xpos[body].copy()
                handle.wxyz = data.xquat[body].copy()
            # Preserve the user's orbit. Delayed camera events from the client
            # must never accumulate as drift during a long transect.
            if self.mode in ('follow', 'side', 'tool'):
                focus = self.tool_center if self.mode == 'tool' else point
                self.root.position = self.anchor - focus
                for client in self.server.get_clients().values():
                    self._medium(client)
            if self.trail:
                if not self.path or np.linalg.norm(point-self.path[-1]) >= .025:
                    self.path.append(point.copy())
                if len(self.path) >= 2:
                    points = np.asarray(self.path)
                    segments = np.stack((points[:-1], points[1:]), axis=1)
                    if self.track is None:
                        self.track = self.server.scene.add_line_segments('/Subsea/Trail', segments, colors=(239,188,100), thickness=2., thickness_units='screen')
                    else:
                        self.track.points = segments
            elif self.track is not None:
                self.track.remove()
                self.track = None
                self.path.clear()
        self.center = point
