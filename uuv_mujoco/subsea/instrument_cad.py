"""Opt-in private manufacturer instrument visuals; never changes dynamics or sites.

Conversion requires the separately supplied Gmsh Python module. Archives and
converted meshes remain local; check manufacturer terms before redistribution.
"""
import hashlib
import json
import struct
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

ECHO_URL = 'https://cad.bluerobotics.com/SONOPTIX-ECHO-PUBLIC.zip'
LUMEN_URL = 'https://cad.bluerobotics.com/LUMEN-LIGHT-R3-PUBLIC.zip'
_DTYPE = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])


def _extract(archive, suffix, destination):
    with ZipFile(archive) as z:
        members = [n for n in z.namelist() if n.upper().endswith(suffix)]
        if len(members) != 1:
            raise ValueError(f'Expected exactly one {suffix} file in {archive}')
        info = z.getinfo(members[0])
        if info.file_size > 100_000_000:
            raise ValueError('CAD archive member is too large')
        destination.write_bytes(z.read(info))


def _convert_stl(source, output, axes, signs):
    raw = source.read_bytes()
    if len(raw) < 84:
        raise ValueError('Invalid binary STL')
    count = struct.unpack_from('<I', raw, 80)[0]
    if not count or len(raw) != 84 + count * 50 or count > 3_000_000:
        raise ValueError('Invalid binary STL triangle count')
    triangles = np.frombuffer(raw, dtype=_DTYPE, offset=84).copy()
    v = triangles['vertices'].astype(np.float64)
    lo, hi = v.min(axis=(0, 1)), v.max(axis=(0, 1))
    v = ((v - (lo + hi) / 2)[:, :, axes] * np.asarray(signs)) * .001
    triangles['vertices'] = v
    normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-30)
    triangles['normal'] = normals
    output.write_bytes(b'Private manufacturer CAD'.ljust(80, b'\0') + struct.pack('<I', count) + triangles.tobytes())
    return {'source_bounds_mm': [lo.tolist(), hi.tolist()], 'triangles': count}


def _prepare_lumen(archive, directory):
    """Reference the actual R3 lens apex, with +X along the optical axis."""
    import trimesh

    from ..viser_scene import compact_mesh
    from .cad_mesh import split_solids
    from .heavy_cad import _read_stl

    with ZipFile(archive) as source:
        mesh = _read_stl(source, "LUMEN-ASM-R3-PUBLIC.STL")
    solids = split_solids(mesh)
    if len(solids) != 23 or not all(part.is_watertight for part in solids):
        raise ValueError("Unexpected Lumen assembly")
    lens, = (item for item in solids if len(item.faces) == 21606)
    centre = lens.bounds.mean(0)
    centre[2] = lens.bounds[0, 2]
    groups = {"lumen": [], "lumen_window": [], "lumen_fasteners": []}
    for part in solids:
        # Vendor STL axes (mm) to forward, port, up (m). Preserve all lens
        # facets. Cluster only small threads and seals at 0.25 mm.
        xyz = (part.vertices - centre)[:, (2, 0, 1)] * (-.001, -.001, .001)
        xyz[:, 0] -= .001
        faces = part.faces
        if part is lens:
            name = "lumen_window"
        elif len(faces) in (4944, 4582):
            name = "lumen"
        else:
            name = "lumen_fasteners"
            if len(faces) > 12000:
                xyz, faces = compact_mesh(xyz * 8, faces)
                xyz = xyz / 8
        groups[name].append(trimesh.Trimesh(vertices=xyz, faces=faces, process=False))
    for name, parts in groups.items():
        trimesh.util.concatenate(parts).export(directory / (name + ".stl"))
    return {'source_bounds_mm': mesh.bounds.tolist(), 'triangles': len(mesh.faces),
                'parts': {key: len(items) for key, items in groups.items()}}


def prepare_instruments(archive, directory, *, lumen_archive=None):
    """Convert the ECHO STEP and optional Lumen STL to local binary meshes.

    Gmsh uses millimetres for the supplied ECHO STEP. Its face registration
    is approximate. The Lumen uses the actual lens apex as its datum.
    """
    import gmsh

    archive, directory = Path(archive), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {'echo': {'url': ECHO_URL, 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}}
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        temp = Path(temp)
        step, stl = temp / 'echo.step', temp / 'echo.stl'
        _extract(archive, '.STEP', step)
        gmsh.initialize()
        try:
            gmsh.option.setNumber('General.Terminal', 0)
            gmsh.open(str(step))
            gmsh.option.setNumber('Mesh.MeshSizeMin', .6)
            gmsh.option.setNumber('Mesh.MeshSizeMax', 2.)
            gmsh.model.mesh.generate(2)
            gmsh.option.setNumber('Mesh.Binary', 1)
            gmsh.write(str(stl))
        finally:
            gmsh.finalize()
        metadata['echo'].update(_convert_stl(stl, directory / 'echo.stl', (0, 2, 1), (1, 1, -1)))
        if lumen_archive is not None:
            lumen_archive = Path(lumen_archive)
            metadata['lumen'] = {'url': LUMEN_URL, 'sha256': hashlib.sha256(lumen_archive.read_bytes()).hexdigest()}
            metadata['lumen'].update(_prepare_lumen(lumen_archive, directory))
    (directory / 'sources.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


def apply_instruments(root, base, directory):
    """Replace present proxy geoms only; preserve sensor sites and collision geoms."""
    directory = Path(directory)
    assets = root.find('asset')
    if assets is None:
        raise ValueError('Missing asset element')
    echo = base.find("geom[@name='echo_array']")
    if echo is not None:
        mesh = directory / 'echo.stl'
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        ET.SubElement(assets, 'mesh', name='instrument_echo', file=str(mesh.resolve()))
        pos, euler = echo.get('pos'), echo.get('euler', '0 0 0')
        for name in ('echo_array', 'echo_window'):
            node = base.find(f"geom[@name='{name}']")
            if node is not None:
                base.remove(node)
        ET.SubElement(base, 'geom', name='instrument_echo_visual', type='mesh', mesh='instrument_echo',
                      pos=pos, euler=euler, rgba='.18 .21 .23 1', group='4', contype='0', conaffinity='0', mass='0')
    if not (directory / 'lumen.stl').is_file():
        return
    meshes = (('lumen', 'instrument_lumen_', '.25 .28 .29 1'),
              ('lumen_window', 'lamp_lens_', '.85 .91 .94 1'),
              ('lumen_fasteners', 'instrument_screws_', '.58 .62 .63 1'))
    for kind, prefix, color in meshes:
        mesh = directory / (kind + '.stl')
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        ET.SubElement(assets, 'mesh', name='instrument_' + kind, file=str(mesh.resolve()))
    for side in ('left', 'right'):
        site = base.find(f"site[@name='lamp_{side}']")
        if site is None:
            continue
        for name in ('lamp_body_', 'lamp_lens_'):
            node = base.find(f"geom[@name='{name}{side}']")
            if node is not None:
                base.remove(node)
        for kind, prefix, color in meshes:
            ET.SubElement(base, 'geom', name=prefix + side, type='mesh', mesh='instrument_' + kind,
                          pos=site.get('pos'), euler=site.get('euler', '0 0 0'), rgba=color,
                          group='4', contype='0', conaffinity='0', mass='0')
