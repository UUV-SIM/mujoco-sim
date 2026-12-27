"""Read-only assembly information for visual clients and integration review.

This does not select collision geometry or validate an asset for physics.
"""
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .arm import Arm, MOUNTS, _LIMITS, _NAMES


def assembly_manifest(asset_directory):
    """Describe the existing assembly and inspect the prepared asset inventory."""
    folder = Path(asset_directory)
    catalog = folder / 'catalogue.json'
    components = ('body', 'left', 'right', 'bushing', 'cap', 'clamp', 'fork', 'gland',
                  'knob', 'pivot', 'pusher', 'screws', 'seals', 'slide_pin')
    required = [f'newton/{name}.stl' for name in components] + ['newton/contact.json']
    files = {}
    for name in required:
        path = folder / name
        try:
            with path.open('rb') as stream:
                files[name] = hashlib.file_digest(stream, 'sha256').hexdigest() if path.stat().st_size else None
        except OSError:
            files[name] = None
    try:
        payload = json.loads(catalog.read_text())
        hashes = payload['source_sha256']
        parts = payload['newton_parts']
        if not isinstance(hashes, dict) or not isinstance(parts, dict):
            raise ValueError('invalid catalogue')
        if not all(type(parts.get(name)) is int and parts[name] > 0 for name in ('left', 'right', 'body')):
            raise ValueError('missing Newton parts')
        if not (folder / 'newton').is_dir():
            raise ValueError('missing Newton directory')
        status = 'present_unverified' if all(files.values()) else 'missing_or_invalid'
    except (OSError, ValueError, KeyError, TypeError):
        hashes = {}
        status = 'missing_or_invalid'
    return {
        'version': 1,
        'units': {'length': 'm', 'angle': 'rad', 'mass': 'kg'},
        'frame': 'base_link FLU, +X forward, +Y port, +Z up',
        'assembly_version': 3,
        'mounts_m': {name: list(pos) for name, pos in MOUNTS.items()},
        'joints': [dict(name='arm_' + name, axis=axis, range_rad=list(map(float, limits)))
                   for name, axis, limits in zip(_NAMES, ([0, 0, 1], [0, 1, 0],
                                                         [0, 1, 0], [1, 0, 0]), _LIMITS)],
        'jaw_joints': ['newton_stroke', 'jaw_left_joint', 'jaw_right_joint'],
        'jaw_asset': {'id': 'newton-r3', 'status': status, 'source_sha256': hashes,
                      'quality': 'unknown', 'contact_selection': 'core-owned', 'files_sha256': files},
        'provenance': {'arm': 'synthetic estimated dimensions and masses',
                       'heavy_cad': 'manufacturer parts with approximate placement',
                       'scout': 'synthetic generic hull',
                       'decoration': 'visual only, zero mass and contact',
                       'collision': 'simplified proxies; exact selection is core-owned'},
    }


def compiled_assembly(scene):
    """Inspect the actual compiled model without changing its configuration or state."""
    model = scene.model
    arm = Arm(model, scene.config.tool)
    bodies = []
    for i in range(1, model.nbody):
        body = model.body(i)
        if body.name.startswith(('arm_', 'jaw_')):
            mass = float(model.body_mass[i])
            bodies.append({'name': body.name, 'parent': model.body(int(model.body_parentid[i])).name,
                           'position_m': body.pos.tolist(), 'quaternion_wxyz': body.quat.tolist(),
                           'mass_kg': mass, 'inertia_kg_m2': body.inertia.tolist(),
                           'buoyant_mass_kg_estimate': float(arm.buoyant_mass[i]),
                           'com_m': body.ipos.tolist(), 'inertia_quaternion_wxyz': body.iquat.tolist(),
                           'provenance': 'simulation estimate, not measured'})
    joints = []
    for i in range(model.njnt):
        joint = model.joint(i)
        if joint.name.startswith(('arm_', 'jaw_', 'newton_')):
            joints.append({'name': joint.name, 'parent': model.body(int(joint.bodyid[0])).name,
                           'axis': joint.axis.tolist(), 'position_m': joint.pos.tolist(),
                           'unit': 'm' if joint.type[0] == mj.mjtJoint.mjJNT_SLIDE else 'rad',
                           'range': joint.range.tolist(), 'type': mj.mjtJoint(int(joint.type[0])).name})
    thrusters = []
    for name in scene.hull.motors:
        site = model.site('thr_' + name)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, site.quat)
        axis = model.actuator(name).gear[:3]
        thrusters.append({'name': name, 'parent': model.body(int(site.bodyid[0])).name,
                          'position_m': site.pos.tolist(), 'quaternion_wxyz': site.quat.tolist(),
                          'force_axis': axis.tolist(),
                          'force_axis_parent': (rotation.reshape(3, 3) @ axis).tolist()})
    echo = None
    if scene.config.sonar:
        site = model.site('echo_site')
        echo = {'parent': model.body(int(site.bodyid[0])).name, 'position_m': site.pos.tolist(),
                'quaternion_wxyz': site.quat.tolist(), 'tilt_deg': scene.config.echo_tilt_deg,
                'selection': 'legacy world-derived' if scene.config.echo_mount_deg is None else 'explicit' }
        if any(m.role == "primary" and m.kind == "echo" for m in scene.config.sensor_mounts):
            axis = np.empty(3)
            mj.mju_rotVecQuat(axis, np.array([1., 0., 0.]), site.quat)
            echo.update(selection="sensor layout", tilt_deg=float(np.degrees(np.arcsin(np.clip(-axis[2], -1., 1.)))))
    parts = []
    for i in range(model.ngeom):
        g = model.geom(i)
        body = model.body(int(g.bodyid[0]))
        if int(model.body_rootid[body.id]) != model.body('base_link').id:
            continue
        parts.append({'name': g.name, 'parent': body.name, 'position_m': g.pos.tolist(),
                      'quaternion_wxyz': g.quat.tolist(), 'group': int(g.group[0]),
                      'shape': mj.mjtGeom(int(g.type[0])).name, 'size_m': g.size.tolist(),
                      'contact': bool(g.contype[0] or g.conaffinity[0]),
                      'drawn': g.group[0] not in (3, 5) and float(
                          model.mat_rgba[g.matid[0], 3] if g.matid[0] >= 0 else g.rgba[3]) > 0})
    return {'parts': parts, 'assembly_version': scene.config.assembly_version,
            'tool_tip_m': model.site('tool_tip').pos.tolist() if arm.jaws else None,
            'scene_sha256': scene.digest, 'vehicle': scene.config.vehicle, 'tool': scene.config.tool,
            'bodies': bodies, 'joints': joints, 'thrusters': thrusters, 'echo': echo,
            'notes': ['poses are parent-local', 'contact shapes are proxies',
                      'mass and buoyancy estimates are not independently measured']}
