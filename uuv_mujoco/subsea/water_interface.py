"""Display-only air and water interface for the shared raster camera path."""
import numpy as np


def compose(image, depth, position, rotation, focal, far_m, pool, stamp, surface_z_m=0.):
    """Shade visible crossings in linear RGB without altering the depth pass.

    Approximate Snell refraction with a screen-space lookup at the visible
    hit's height. Missing/offscreen samples fall back to the original ray.
    Reflection uses an environment colour, not a second scene render.
    """
    h, w = depth.shape
    u = (np.arange(w, dtype=np.float32) - (w-1)/2)[None, :] / focal
    v = ((h-1)/2 - np.arange(h, dtype=np.float32))[:, None] / focal
    normal = rotation[2].astype(np.float32)
    dz = u*normal[0] + v*normal[1] - normal[2]
    height = float(position[2]) - surface_z_m
    above = height >= 0.
    sky = (depth >= far_m*.999) & (dz >= 0.)
    if not above:
        # A shallow upward ray can end at the far plane still underwater.
        sky &= dz * depth > -height
    if np.any(sky):
        elevation = np.minimum(dz[sky], 1.)[:, None]
        image[sky] = [.74, .86, .94] - elevation * [.49, .35, .16]
    direction = -dz if above else dz
    crossing = direction * depth > abs(height)
    if not np.any(crossing):
        return
    row, col = np.nonzero(crossing)
    distance = abs(height) / direction[row, col]
    rays = np.column_stack((u[0, col], v[row, 0], -np.ones_like(distance)))
    xy = position[:2].astype(np.float32) + (rays @ rotation[:2].astype(np.float32).T)*distance[:, None]
    if pool:
        inside = ((xy[:, 0] >= pool.x0) & (xy[:, 0] <= pool.x1)
                  & (xy[:, 1] >= pool.y0) & (xy[:, 1] <= pool.y1))
        crossing[row, col] = inside
        row, col, distance, rays, xy = (a[inside] for a in (row, col, distance, rays, xy))
    if not len(row):
        return
    x, y = xy.T
    phase = 6*x + 4*y + stamp*.73 + np.sin(3*y - .6*stamp)
    ripple = np.sin(phase) * np.cos(8*y - 2*x + stamp*.5)
    cosine = direction[row, col] / np.sqrt((rays*rays).sum(axis=1))
    eta = 1/1.333 if above else 1.333
    transmitted = 1 - eta**2 * (1 - cosine**2)
    reflect = np.where(transmitted <= 0., 1., .02 + .98*(1-cosine)**5)
    # Reproject the refracted segment. Reject foreground and depth edges
    # rather than dragging outlines of dry objects into the water.
    target = depth[row, col]
    factor = eta*cosine / np.sqrt(np.maximum(transmitted, .001))
    tangent = rays + direction[row, col, None] * normal * (1 if above else -1)
    sample = rays + tangent * ((factor-1)*(1-distance/target))[:, None]
    scale = focal/np.maximum(.01, -sample[:, 2])
    ix = np.rint((w-1)/2 + sample[:, 0]*scale + ripple*focal*.006).astype(int)
    iy = np.rint((h-1)/2 - sample[:, 1]*scale + ripple*focal*.009).astype(int)
    valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & (sample[:, 2] < 0.)
    ix, iy = ix.clip(0, w-1), iy.clip(0, h-1)
    valid &= crossing[iy, ix] & (np.abs(depth[iy, ix]-target) < .25*target)
    colour = image[row, col]
    colour[valid] = image[iy[valid], ix[valid]]
    tint = np.array([.44, .72, .9] if above else [.045, .28, .36], dtype=np.float32)
    reflected = tint * (1. + .32*ripple[:, None])
    # Fade underside reflections into the distant water column.
    if not above:
        reflected *= np.exp(-.12 * distance[:, None])
        reflected += [.04, .085, .095]
    image[row, col] = colour + reflect[:, None]*(reflected-colour)
