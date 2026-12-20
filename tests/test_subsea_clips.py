"""Recorded media must correspond to the replay before decoding."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from uuv_mujoco.subsea.clips import load_clip


@pytest.fixture
def bundle(tmp_path):
    folder = tmp_path / 'chase'
    folder.mkdir()
    video = folder / 'video.mp4'
    video.write_bytes(b'video')
    meta = {'renderer': 'rtx', 'file': 'video.mp4', 'sha256': hashlib.sha256(b'video').hexdigest(),
                'scene_sha256': 'scene', 'trace_sha256': 'trace', 'sensor': 'chase', 'water': 'coastal', 'lamps': True,
                'start_s': 0., 'end_sample_s': 1., 'fps': 2, 'frames': 3, 'width': 1280, 'height': 720}
    (folder / 'render.json').write_text(json.dumps(meta))
    replay = SimpleNamespace(scene=SimpleNamespace(digest='scene'), manifest={'trace_sha256': 'trace'}, times=[0., 2.])
    return tmp_path, meta, replay


def test_matching_clip_and_reject_tampering(bundle):
    root, meta, replay = bundle
    clip = load_clip(root, 'chase', replay)
    assert (clip.start, clip.end, clip.fps, clip.sensor) == (0., 1., 2, 'chase')
    for key, value in [('scene_sha256', 'other'), ('trace_sha256', 'other'), ('fps', 3),
                       ('end_sample_s', 5.), ('renderer', 'native'), ('lamps', 1), ('sensor', 'valve_cam')]:
        changed = dict(meta, **{key: value})
        (root / 'chase/render.json').write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            load_clip(root, 'chase', replay)
    (root / 'chase/render.json').write_text(json.dumps(meta))
    (root / 'chase/video.mp4').write_bytes(b'tampered')
    with pytest.raises(ValueError):
        load_clip(root, 'chase', replay)
    with pytest.raises(ValueError):
        load_clip(root, '../chase', replay)


def test_symlink_rejected(bundle, tmp_path):
    root, _, replay = bundle
    video = root / 'chase/video.mp4'
    video.unlink()
    other = tmp_path / 'other.mp4'
    other.write_bytes(b'video')
    video.symlink_to(other)
    with pytest.raises(ValueError):
        load_clip(root, 'chase', replay)
