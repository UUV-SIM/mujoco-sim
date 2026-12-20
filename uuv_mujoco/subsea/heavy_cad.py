"""Prepare and attach manufacturer Heavy and T200 CAD as visual-only meshes.

Sources: https://cad.bluerobotics.com/BROV2-HEAVY-FILES.zip and
https://cad.bluerobotics.com/T200_THRUSTER_BR-100545_BR-100228.zip.
The Heavy archive contains parts, not an assembly: placements are approximate.
Supply the T200 archive explicitly to prepare_heavy. The caller is responsible
for normalizing asset paths in any model hash.
"""
import zipfile
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from trimesh.exchange.stl import export_stl

_HEAVY_PARTS = {
    'guard': 'BROV2-HEAVY-P-GUARD-X1B.STL',
    'foam': 'BROV2-HEAVY-P-BUOYANCY-X1B1.STL',
    'fairing': 'BROV2-HEAVY-P-FAIRING-X1G.STL',
}


def _read_stl(archive, suffix):
    matches = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {suffix} in archive')
    info = archive.getinfo(matches[0])
    if info.file_size > 100_000_000:
        raise ValueError('CAD member exceeds size limit')
    return trimesh.load_mesh(BytesIO(archive.read(info)), file_type='stl')


def prepare_heavy(archive, directory, *, t200_archive):
    """Write centered meter-scale STL files into directory from two official zips.

    ``archive`` is BROV2-HEAVY-FILES.zip and ``t200_archive`` is the T200 zip.
    Returned paths are for inspection; no assets are downloaded by this function.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    parts = {}
    with zipfile.ZipFile(archive) as source:
        for name, suffix in _HEAVY_PARTS.items():
            parts[name] = _read_stl(source, suffix)
    with zipfile.ZipFile(t200_archive) as source:
        parts['t200'] = _read_stl(source, 'T200.STL')
    # Local axes: x fore, y port, z up. Original manufacturer parts use mm.
    matrices = {
        'guard': [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        'foam': [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
        'fairing': [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        't200': [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    }
    paths = {}
    for name, mesh in parts.items():
        vertices = (np.asarray(mesh.vertices) - mesh.bounds.mean(axis=0)) * .001
        vertices = vertices @ np.asarray(matrices[name], dtype=float).T
        faces = np.asarray(mesh.faces)
        if name == 't200':
            # MuJoCo's STL decoder limits meshes to 200,000 triangles.
            # Cluster at 0.5 mm, preserving the original extrema exactly.
            _, index, counts = np.unique(np.rint(vertices / .0005).astype(np.int32),
                                         axis=0, return_inverse=True, return_counts=True)
            reduced = np.column_stack([np.bincount(index, weights=axis) / counts
                                       for axis in vertices.T])
            for axis in range(3):
                for point in (np.argmin(vertices[:, axis]), np.argmax(vertices[:, axis])):
                    reduced[index[point], axis] = vertices[point, axis]
            faces = index[faces]
            faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) &
                          (faces[:, 2] != faces[:, 0])]
            _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
            faces, vertices = faces[np.sort(keep)], reduced
        out = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        path = directory / f'{name}.stl'
        path.write_bytes(export_stl(out))
        paths[name] = path
        if name in _HEAVY_PARTS:
            mirrored = vertices.copy()
            mirrored[:, 1] *= -1
            reflected = trimesh.Trimesh(vertices=mirrored, faces=faces[:, ::-1], process=False)
            mirror_path = directory / f'{name}_mirror.stl'
            mirror_path.write_bytes(export_stl(reflected))
            paths[f'{name}_mirror'] = mirror_path
    # The stock merged dark material contains separate connected vertical duct
    # pieces. Remove only components located at the two former vertical motors.
    stock = Path(__file__).resolve().parents[1] / 'assets/bluerov2_standard/body_material_10.obj'
    mesh = trimesh.load_mesh(stock)
    faces = np.asarray(mesh.faces)
    a, b, c = faces.T
    row = np.concatenate((a, b, c, b, c, a))
    col = np.concatenate((b, c, a, a, b, c))
    graph = coo_matrix((np.ones(len(row), dtype=np.uint8), (row, col)),
                       shape=(len(mesh.vertices), len(mesh.vertices))).tocsr()
    _, labels = connected_components(graph, directed=False)
    component = labels[a]
    remove = np.zeros(len(faces), dtype=bool)
    sides = set()
    for label in np.unique(component):
        mask = component == label
        vertices = mesh.vertices[np.unique(faces[mask])]
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        center, extent = (lower + upper) / 2, upper - lower
        if (abs(center[0] - .0025) < .012 and .095 < abs(center[1]) < .125
                and -.04 < center[2] < .04 and .05 < extent[0] < .105
                and .05 < extent[1] < .105 and extent[2] < .06):
            remove |= mask
            sides.add(int(np.sign(center[1])))
    if sides != {-1, 1}:
        raise ValueError('Stock vertical duct components not found on both sides')
    filtered = trimesh.Trimesh(vertices=mesh.vertices, faces=faces[~remove], process=False)
    paths['stock_dark'] = directory / 'stock_dark.stl'
    paths['stock_dark'].write_bytes(export_stl(filtered))
    return paths



def filtered_stock(source):
    """Remove disconnected remnants of the former inboard vertical motors."""
    # Asset bytes, algorithm revision and source content determine a stable path.
    return _filtered_stock(str(Path(source).resolve()))


from functools import lru_cache


@lru_cache(maxsize=8)
def _filtered_stock(source):
    import hashlib
    import os
    import tempfile

    source = Path(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    cache_root = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
    cache_dir = cache_root.resolve() / 'uuv-sim' / 'heavy'
    cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = cache_dir / f'uuv-heavy-stock-v2-{digest}.stl'
    if path.is_file():
        return path
    mesh = trimesh.load_mesh(source)
    faces = np.asarray(mesh.faces)
    a, b, c = faces.T
    graph = coo_matrix((np.ones(len(a) * 3, dtype=np.uint8),
                        (np.r_[a, b, c], np.r_[b, c, a])),
                       shape=(len(mesh.vertices), len(mesh.vertices))).tocsr()
    _, labels = connected_components(graph, directed=False)
    component = labels[a]
    remove = np.zeros(len(faces), dtype=bool)
    sides = set()
    for label in np.unique(component):
        mask = component == label
        vertices = mesh.vertices[np.unique(faces[mask])]
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        center, extent = (lo + hi) / 2, hi - lo
        if (abs(center[0] - .0025) < .012 and .095 < abs(center[1]) < .125
                and -.065 < center[2] < .04 and .025 < extent[0] < .105
                and .025 < extent[1] < .105 and extent[2] < .065):
            remove |= mask
            sides.add(int(np.sign(center[1])))
    if sides != {-1, 1}:
        raise ValueError('Former vertical motor parts not found on both sides')
    data = export_stl(trimesh.Trimesh(vertices=mesh.vertices, faces=faces[~remove], process=False))
    fd, temporary = tempfile.mkstemp(prefix='.uuv-heavy-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def apply_heavy(root, base, directory, *, legacy=False):
    """Replace procedural Heavy visuals with cached CAD; retain logical colliders.

    ``directory`` may be absolute or relative to the MJCF asset root. Does not change
    sites, actuators, inertials, contact masks or sonar geometry groups.
    """
    directory = Path(directory)
    asset = root.find('asset')
    if asset is None:
        raise ValueError('MJCF root has no asset element')
    names = (*_HEAVY_PARTS, *(f'{name}_mirror' for name in _HEAVY_PARTS), 't200')
    for name in names:
        if asset.find(f"mesh[@name='heavy_cad_{name}']") is not None:
            raise ValueError('Heavy CAD already applied')
    for name in names:
        ET.SubElement(asset, 'mesh', name=f'heavy_cad_{name}', file=(directory / f'{name}.stl').as_posix())

    # Substitute the filtered stock material only for this Heavy instance.
    stock = asset.find("mesh[@name='bluerov2_body_material_10']")
    if stock is not None:
        stock.set('file', (directory / 'stock_dark.stl').as_posix() if legacy else str(filtered_stock(Path(__file__).resolve().parents[1] / 'assets/bluerov2_standard/body_material_10.obj')))

    # Hide collider graphics without changing physical geometry. Delete only
    # massless, non-colliding duplicated procedural and original rotor visuals.
    for parent in base.iter():
        for geom in list(parent.findall('geom')):
            name = geom.get('name', '')
            procedural = (name.startswith(('heavy_float_', 'heavy_guard_', 'heavy_mount_', 'prop_ver_rf_visual', 'prop_ver_lf_visual')) or name.startswith('ver_') and any(tag in name for tag in ('_rim_', '_duct_', '_hub', '_blade_', '_grille_')))
            if not procedural:
                continue
            if geom.get('contype') == '0' and geom.get('conaffinity') == '0':
                parent.remove(geom)
            else:
                geom.set('rgba', '0 0 0 0')

    def add(name, mesh, pos, rgba, quat='1 0 0 0'):
        ET.SubElement(base, 'geom', name=name, type='mesh', mesh=f'heavy_cad_{mesh}',
                      pos=' '.join(map(str, pos)), quat=quat, rgba=rgba,
                      group='4', mass='0', contype='0', conaffinity='0')

    if not legacy:
        for sign in (-1, 1):
            suffix = '' if sign > 0 else '_mirror'
            roll = '0.7071067812 0.7071067812 0 0' if sign > 0 else '0.7071067812 -0.7071067812 0 0'
            add(f'heavy_cad_guard_{sign}', 'guard' + suffix, (-.00953, sign * .2281, .0548), '.09 .11 .12 1', roll)
            add(f'heavy_cad_foam_{sign}', 'foam' + suffix, (.00093, sign * .1105, .09115), '.90 .62 .13 1', '0.7071067812 0 0.7071067812 0')
            add(f'heavy_cad_fairing_{sign}', 'fairing' + suffix, (.00275, sign * .1095, .0998), '.14902 .6 .815686 1', roll)
            for x in (-.12, .12):
                yaw = '1 0 0 0' if sign > 0 else '0 0 0 1'
                add(f'heavy_cad_t200_{sign}_{x}', 't200', (x + .0027, sign * .21766, .05935), '.12 .13 .14 1', yaw)
        return

    for sign in (-1, 1):
        # Reflect across the center plane, keeping the same fore/aft direction.
        suffix = '' if sign > 0 else '_mirror'
        add(f'heavy_cad_guard_{sign}', 'guard' + suffix, (0, sign * .281, .045), '.09 .11 .12 1')
        add(f'heavy_cad_foam_{sign}', 'foam' + suffix, (0, sign * .112, .105), '.90 .62 .13 1')
        add(f'heavy_cad_fairing_{sign}', 'fairing' + suffix, (0, sign * .112, .13), '.85 .55 .08 1')
        for x in (-.12, .12):
            add(f'heavy_cad_t200_{sign}_{x}', 't200', (x, sign * .218, .079), '.12 .13 .14 1')
