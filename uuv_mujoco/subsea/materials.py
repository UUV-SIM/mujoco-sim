"""Deterministic, tileable surface maps for generated marine scenes.

All patterns are authored locally. Distances are approximate texture repeats
in metres and do not alter bathymetry, contact or the acoustic return.
"""
from pathlib import Path

import numpy as np


def finish(name, rgb):
    """Return texture family, repeat length, roughness and metallic fraction."""
    if name.startswith(("seabed", "foot_")):
        return "sand", 2.4, .93, 0.
    if name.startswith(("rock", "cave", "scour", "coral", "vault", "hanging")):
        return "reef", .92, .89, .01
    if name.startswith(("net_j_",)):
        return "net", .30, .79, 0.
    if name.startswith(("pipe_", "flange", "skid", "valve_", "defect", "support", "saddle",
                        "pile", "piling", "jacket", "mast", "wreck", "debris", "deck",
                        "tower", "rigging", "salvage", "broken_", "bolt", "berth")):
        return "coating", .68, .54, .34
    if name.startswith(("arm_", "jaw_", "test_bar", "lamp_body")):
        return "anodized", .23, .31, .56
    if name.startswith(("lamp_lens", "echo_window")):
        return "", .16, .13, .26
    if max(rgb)-min(rgb) < .12 and max(rgb) > .32:
        return "", .25, .38, .52
    return "", .25, .49, .04


def texture_files(directory, family, seed):
    """Generate RGB albedo modulation and tangent-space normals in a private directory."""
    import cv2

    directory = Path(directory)
    paths = [directory / f"{family}_{seed}_{tag}.png" for tag in ("albedo", "normal")]
    if all(p.is_file() for p in paths):
        return paths
    rng = np.random.default_rng(seed)
    size = 512
    y, x = np.indices((size, size), dtype=np.float32) / size

    def noise(n):
        lattice = rng.standard_normal((n, n)).astype(np.float32)
        return cv2.remap(lattice, x*n, y*n, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)

    coarse, medium, fine, grit = noise(6), noise(27), noise(109), noise(412)
    mottled = coarse*.47 + medium*.31 + fine*.16 + grit*.06
    if family == "sand":
        ridges = np.sin(2*np.pi*(y*17 + x*4 + .36*coarse + .085*medium))
        height = .07*ridges + .06*mottled + .014*grit
        brightness = .79 + .085*ridges + .12*mottled + .065*grit
        rgb = np.stack([brightness, brightness*.99, brightness*.95], axis=-1)
    elif family == "reef":
        height = .42*mottled + .04*grit
        brightness = .70 + .29*mottled + .07*grit
        rgb = np.stack([brightness, brightness+.08*fine, brightness-.11*medium], axis=-1)
    elif family == "net":
        span = np.minimum(np.abs(np.sin(5*np.pi*(x-y))), np.abs(np.sin(5*np.pi*(x+y))))
        mesh = np.exp(-np.square(span/.24))
        height = .1*mesh
        rgb = np.repeat((.28 + .61*mesh + .04*grit)[:, :, None], 3, axis=2)
    elif family == "coating":
        oxide = np.clip((mottled + .11*fine + .045*grit - .44)*4.5, 0., 1.)
        height = .027*mottled + .034*oxide + .006*grit
        light = .82 + .11*mottled + .04*grit
        rgb = light[:, :, None] * (1-oxide[:, :, None]*np.array([.05, .65, .82]))
    elif family == "anodized":
        rings = np.sin(2*np.pi*113*x + .02*fine)
        height = .0025*(grit+rings)
        rgb = np.repeat((.88 + .03*rings + .03*grit + .04*mottled)[:, :, None], 3, axis=2)
    else:
        raise ValueError(f"Unknown texture family {family}")
    u = np.roll(height, 1, axis=1) - np.roll(height, -1, axis=1)
    v = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    normal = np.stack([u, v, np.full_like(u, .55)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    for target, plane in zip(paths, (rgb, .5 + .5*normal)):
        image = np.rint(255*np.clip(plane, 0., 1.)).astype(np.uint8)
        if not cv2.imwrite(str(target), image[:, :, ::-1]):
            raise OSError(f"Could not write {target.name}")
    return paths
