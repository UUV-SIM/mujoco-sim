"""Local ceramic and refracted light maps shared by external and optical views.

The finish is a deterministic visual approximation. It has no collision,
depth or acoustic geometry. World coordinates are in metres, with Z up.
"""
from functools import lru_cache

import cv2
import numpy as np


def corners(pool, side):
    """Return the four corners in UV order (00, 10, 11, 01) on the inner face."""
    x0, x1, y0, y1, z0, z1 = pool.x0, pool.x1, pool.y0, pool.y1, pool.bottom, pool.top
    if side in ("floor", "surface"):
        z = z0 if side == "floor" else z1
        quad = [(x0,y0,z), (x1,y0,z), (x1,y1,z), (x0,y1,z)]
    elif side in ("-x", "+x"):
        x = x0 if side == "-x" else x1
        quad = [(x,y0,z0), (x,y1,z0), (x,y1,z1), (x,y0,z1)]
    elif side in ("-y", "+y"):
        y = y0 if side == "-y" else y1
        quad = [(x0,y,z0), (x1,y,z0), (x1,y,z1), (x0,y,z1)]
    else:
        raise ValueError(f"Unknown pool surface {side!r}")
    return np.asarray(quad, dtype=np.float32)


@lru_cache(maxsize=1)
def _ripples():
    """Accumulate a refracted ray footprint under a periodic wave field."""
    n = 1024
    rng = np.random.default_rng(2031)
    # Smooth random waves of two length scales. The displacement of a
    # normally incident ray is proportional to the local surface gradient.
    phase = rng.standard_normal((n, n), dtype=np.float32)
    freq = np.fft.fftfreq(n).astype(np.float32) * n
    radial = np.hypot(freq[:, None], freq[None, :])
    spectrum = np.exp(-((radial-6)/2.5)**2) + .09 * np.exp(-((radial-13)/4)**2)
    height = np.fft.ifft2(np.fft.fft2(phase) * spectrum).real.astype(np.float32)
    dx, dy = (np.roll(height, 1, k)-np.roll(height, -1, k) for k in (1, 0))
    dx *= .016 * n / dx.std()
    dy *= .016 * n / dy.std()
    x = (np.arange(n) + np.rint(dx).astype(np.int32)) % n
    y = (np.arange(n)[:, None] + np.rint(dy).astype(np.int32)) % n
    flux = np.bincount((y*n+x).ravel(), minlength=n*n).reshape(n, n).astype(np.float32)
    flux = cv2.GaussianBlur(np.pad(flux, 12, mode="wrap"), (23, 23), 3.)[12:-12, 12:-12]
    return np.clip(np.sqrt(flux)-1., -.8, 2.2), dx / n, dy / n


def _light(u, v):
    flux, dx, dy = _ripples()
    x = np.floor(u * (len(flux) / 4.)).astype(np.int32) % len(flux)
    y = np.floor(v * (len(flux) / 4.)).astype(np.int32) % len(flux)
    return flux[y, x], dx[y, x], dy[y, x]


@lru_cache(maxsize=18)
def paint(pool, side):
    """Bake an immutable RGB image. Its top row is the positive V edge."""
    p, q, _, r = corners(pool, side)
    width, height = np.linalg.norm(q-p), np.linalg.norm(r-p)
    w, h = (max(1, min(round(size*128), 1536)) for size in (width, height))
    u = ((np.arange(w, dtype=np.float32)+.5)/w-.5) * width
    v = (.5-(np.arange(h, dtype=np.float32)[:, None]+.5)/h) * height
    du, dv = width/2-abs(u), height/2-abs(v)
    if side == "surface":
        light, dx, dy = _light(u+.14*v, v-.18*u)
        # Broken overhead light reflections seen only from below.
        strip = np.exp(-((abs(v + 5.*dy)-1.15)/.105)**2)
        beam = np.exp(-((abs(u + 6.*dx)-2.2)/1.8)**6)
        glint = np.clip(.43 + dx*7. + dy*9. + light*.18 + .58*strip*beam, 0, 1)
        image = [36, 128, 171] + glint[..., None] * [205, 123, 81]
    else:
        # A 125 mm tile pitch with narrow grout. Markings have no thickness.
        a, b = u*8, v*8
        col, row = np.floor(a), np.floor(b)
        tile = np.sin(127.1*col+311.7*row) * 43758.5
        grain = tile - np.floor(tile) - .5
        seam = np.minimum(abs(a-np.rint(a)), abs(b-np.rint(b)))
        grout = np.clip(1. - seam*15., 0., 1.)
        if side == "floor":
            lane = ((abs(v) < .125) & (du > .72)) | ((abs(du-.8) < .10) & (abs(v) < .57))
            ceramic = np.array([79., 149., 175.], dtype=np.float32)
            light = _light(u+.14*v, v-.18*u)[0] * .7
            gain = .93 + .115 * np.cos(u*1.38) * np.cos(v*.94)
        else:
            below = height/2-v
            lane = (below > .125) & (below < .25)
            if side in ("-x", "+x"):
                lane = lane | ((abs(u) < .125) & (below > .45)) | (
                    (abs(u) < .57) & (abs(below-1.1) < .10))
            phase = {"-x": .37, "+x": 1.15, "-y": 2.74, "+y": 3.18}[side]
            wave = _light(u*1.64+.16*v+phase, v*1.12-.23*u+phase)[0]
            light = wave * (.78 - .57*below/height)
            ceramic = np.array([89., 160., 187.], dtype=np.float32)
            gain = 1.23 - .58 * below/height + .06*np.cos(2.5*u + .2*v)
        edge = .24*np.exp(-np.minimum(du, dv)/.28)
        shade = (gain-edge + .094*grain - .13*grout) * (1. + .45*light)
        image = shade[..., None] * ceramic
        lane = np.broadcast_to(lane, light.shape)
        image[lane] = (1. + .25*light[lane, None] + .12*grout[lane, None]) * [16, 53, 92]
    image = np.rint(image).clip(0, 255).astype(np.uint8)
    image.flags.writeable = False
    return image


def finish_frame(rgb, depth, pool, position, rotation, vfov, *, labels=None, surface=True):
    """Shade actual pool hits in a display copy, preserving raw pixels and range.

    Use the visible geom when available. A preview with only axial depth
    instead checks coincidence with the inner plane to within 0.5 mm.
    """
    h, w = depth.shape
    origin = np.asarray(position, dtype=np.float32)
    focal = h * .5 / np.tan(np.deg2rad(vfov) * .5)
    ray = np.empty((h, w, 3), dtype=np.float32)
    ray[:, :, 0] = (np.arange(w)-(w-1)*.5) / focal
    ray[:, :, 1] = ((h-1)*.5-np.arange(h)[:, None]) / focal
    ray[:, :, 2] = -1.
    ray = ray @ np.asarray(rotation, dtype=np.float32).reshape(3, 3).T
    points = origin + ray * depth[..., None]
    valid = (depth > 0.) & np.isfinite(depth)
    result = rgb.copy()
    for side, geom in [(face.side, face.geom_id) for face in pool.faces] + [("surface", None)]:
        p, q, _, r = corners(pool, side)
        i, j = np.argmax(q-p), np.argmax(r-p)
        k = 3-i-j
        if geom is None:
            if not surface or origin[2] >= pool.top:
                continue
            distance = (pool.top-origin[2]) / np.maximum(ray[:, :, 2], 1e-6)
            hit = valid & (ray[:, :, 2] > 0) & (distance < depth)
            coords = origin + ray[hit] * distance[hit, None]
        else:
            hit = valid & (abs(points[:, :, k] - p[k]) < .0005)
            if labels is not None:
                hit &= labels == geom
            coords = points[hit]
        if not len(coords):
            continue
        u = (coords[:, i]-p[i])/(q[i]-p[i])
        v = (coords[:, j]-p[j])/(r[j]-p[j])
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        y, x = np.nonzero(hit)
        tex = paint(pool, side)
        ix = np.clip((u[inside]*tex.shape[1]).astype(int), 0, tex.shape[1]-1)
        iy = np.clip(((1-v[inside])*tex.shape[0]).astype(int), 0, tex.shape[0]-1)
        result[y[inside], x[inside]] = tex[iy, ix]
    return result
