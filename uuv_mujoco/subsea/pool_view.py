"""Shared Viser observer for the research and composed pools."""
from functools import lru_cache
from threading import RLock
from weakref import WeakValueDictionary

import numpy as np

from .pool_finish import corners, paint
from .pool_faces import Pool


def _triangles(side):
    # The inside of the tank is visible. Looking down from above reveals
    # the interior through the surface and the outside of the near wall.
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    return triangles[:, ::-1] if side in ("+x", "-y", "surface") else triangles


def open_water(seabed):
    """Bound the display surface to the same plan view as the floor."""
    x, y, z = seabed.pos
    a, b, c = seabed.size
    return _tank_glb(Pool(x-a, x+a, y-b, y+b, z+c, 0., ()))


@lru_cache(maxsize=6)
def _tank_glb(pool):
    import trimesh
    from PIL import Image
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    tank = trimesh.Scene()
    uv = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    for side in [f.side for f in pool.faces] + ["surface"]:
        surface = side == "surface"
        pixels = paint(pool, side)
        if surface:
            # Preserve sight lines through the surface in either direction.
            # Vary reflectivity across the same world-space ripple pattern.
            alpha = np.clip(.36*pixels[..., 0]+17, 22, 109).astype(np.uint8)
            pixels = np.dstack((pixels, alpha))
        texture = Image.fromarray(pixels)
        material = PBRMaterial(name=side, baseColorTexture=texture, metallicFactor=0.,
                               roughnessFactor=.12 if surface else .47, doubleSided=surface)
        if surface:
            material.alphaMode = "BLEND"
            material.emissiveFactor = [.02, .09, .13]
        tile = trimesh.Trimesh(vertices=corners(pool, side), faces=_triangles(side), process=False)
        tile.visual = TextureVisuals(uv=uv, material=material)
        tank.add_geometry(tile, geom_name=side)
    return tank.export(file_type="glb")


class _Layer:
    """One browser owns its own appearance settings and scene nodes."""

    def __init__(self, client, path, pool, in_air):
        scene = self.scene = client.scene
        self.in_air = in_air
        self.closed = False
        self.wet = scene.add_glb(path + "/Ceramic", _tank_glb(pool), cast_shadow=False,
                                 receive_shadow=True)
        points = np.concatenate([corners(pool, f.side) for f in pool.faces])
        faces = np.concatenate([_triangles(f.side) + 4*i for i, f in enumerate(pool.faces)])
        self.plain = scene.add_mesh_simple(path + "/Plain", points, faces, color=(88, 133, 157),
                                           flat_shading=True, side="front", visible=False,
                                           cast_shadow=False, receive_shadow=False)
        self.fill = scene.add_light_ambient("/PoolLight/Fill", intensity=1.42, color=(178, 222, 243))
        self.sun = scene.add_light_directional("/PoolLight/Sun", position=(1.6, -2., 6.),
                                               intensity=2.45, color=(243, 252, 255), cast_shadow=True)
        self.bounce = scene.add_light_directional("/PoolLight/Bounce", position=(-3., 2., 1.5),
                                                  intensity=1., color=(153, 218, 255))
        self.toggle = client.gui.add_checkbox("Underwater", True,
            hint="Glazed tiles, refracted light, water surface and haze in this observer only.")
        self.toggle.on_update(self.refresh)
        self.fog(in_air)

    def fog(self, in_air):
        self.in_air = in_air
        self.scene.configure_fog(.26, 9.4, color=(15, 102, 148),
                                 enabled=self.toggle.value and not in_air)

    def refresh(self, _):
        if self.closed:
            return
        wet = self.toggle.value
        self.wet.visible, self.plain.visible = wet, not wet
        self.fill.color = (178, 222, 243) if wet else (235, 235, 235)
        self.bounce.visible = wet
        self.sun.cast_shadow = wet
        self.fog(self.in_air)

    def close(self):
        self.closed = True
        for node in (self.toggle, self.bounce, self.sun, self.fill, self.plain, self.wet):
            node.remove()


class PoolView:
    """Track browser-local layers while the live body and world remain shared."""

    def __init__(self, scene, path, pool):
        self.path, self.pool = path, pool
        self.center = np.array([pool.x0+pool.x1, pool.y0+pool.y1, pool.bottom+pool.top]) / 2.
        self.closed = False
        self.lock = RLock()
        # A client's checkbox callback owns its layer. Disconnected clients
        # must not accumulate here if a viewer stays open for a long run.
        self.layers = WeakValueDictionary()
        scene.configure_environment_map("studio", background=False, environment_intensity=.225)
        scene.configure_default_lights(enabled=False, cast_shadow=False)
        gradient = np.linspace([72, 152, 181], [10, 43, 65], 256).astype(np.uint8)
        scene.set_background_image(np.repeat(gradient[:, None, :], 32, axis=1), format="png")

    def close(self):
        with self.lock:
            self.closed = True
            for layer in list(self.layers.values()):
                layer.close()
            self.layers.clear()

    def disconnect(self, client):
        with self.lock:
            layer = self.layers.pop(id(client), None)
            if layer is not None:
                layer.closed = True

    def set_air(self, client, in_air):
        with self.lock:
            layer = self.layers.get(id(client))
            if layer is not None and layer.in_air != in_air:
                layer.fog(in_air)

    def focus(self, client, target, mode, *, scout=False):
        overview = mode == "overview"
        with self.lock:
            if self.closed:
                return
            layer = self.layers.get(id(client))
            if layer is None:
                self.layers[id(client)] = _Layer(client, self.path, self.pool, overview)
            else:
                layer.fog(overview)
        offsets = {"follow": (-.94, -.99, .53), "side": (0., -1.28, .10),
                   "tool": (-.133, -.261, .137), "overview": (1.4, -7.8, 7.3)}
        if scout:
            offsets.update(follow=(1.35, -2.27, .95), side=(0., -2.6, .3))
        if overview:
            target = self.center.copy()
        client.camera.up_direction = (0., 0., 1.)
        client.camera.position = target + offsets[mode]
        client.camera.look_at = target.copy()
        client.camera.fov = .96 if overview else .59
        client.camera.near = .008
