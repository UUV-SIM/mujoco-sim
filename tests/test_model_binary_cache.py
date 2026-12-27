"""Model binary cache isolation between scenes that share a file name."""

import os

import mujoco
import pytest

from sim.runtime import model_binary_cache as cache


def _scene(directory, actuator, stem="scene"):
    directory.mkdir()
    path = directory / f"{stem}.xml"
    path.write_text(
        '<mujoco><worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>'
        f'<actuator><motor name="{actuator}" joint="j"/></actuator></mujoco>'
    )
    return path


def _load(scene, cache_dir, log=lambda message: None):
    model = cache.load_model_with_binary_cache(
        mujoco_module=mujoco, scene=scene, enabled=True, cache_dir=cache_dir, log=log
    )
    return model.actuator(0).name


def _after_metadata_check(monkeypatch, action):
    """Run *action* once, between the next metadata check and the binary read."""

    real = cache._cache_metadata_matches

    def check(*args, **kwargs):
        matched = real(*args, **kwargs)
        assert matched
        monkeypatch.setattr(cache, "_cache_metadata_matches", real)
        action()
        return matched

    monkeypatch.setattr(cache, "_cache_metadata_matches", check)


def test_refresh_by_same_named_scene_keeps_requested_model(tmp_path, monkeypatch):
    first = _scene(tmp_path / "a", "drive_a")
    second = _scene(tmp_path / "b", "drive_b")
    cache_dir = tmp_path / "cache"
    _load(first, cache_dir)
    _after_metadata_check(monkeypatch, lambda: _load(second, cache_dir))

    assert _load(first, cache_dir) == "drive_a"


def test_second_load_is_a_cache_hit(tmp_path):
    scene = _scene(tmp_path / "a", "drive_a")
    messages = []

    assert _load(scene, tmp_path / "cache") == "drive_a"
    assert _load(scene, tmp_path / "cache", messages.append) == "drive_a"
    assert len(messages) == 1 and "cache hit" in messages[0]


@pytest.mark.parametrize("age_s", [-1000, 1000], ids=["older", "future"])
def test_pruning_keeps_newest_entries_of_the_stem(tmp_path, age_s):
    scene = _scene(tmp_path / "a", "drive_a")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    now = scene.stat().st_mtime

    def entry(name, mtime):
        paths = [cache_dir / name, cache_dir / f"{name}.json"]
        for path in paths:
            path.touch()
            os.utime(path, (mtime, mtime))
        return {path.name for path in paths}

    seeded = [entry(f"scene-{index:016x}.mjb", now + age_s + index) for index in range(6)]
    others = set()
    for stem in ("scene_b", "scene-b"):
        for index in range(5):
            others |= entry(f"{stem}-{index:016x}.mjb", now - 5000)
    others |= entry("scene.mjb", now - 5000)

    _load(scene, cache_dir)

    written = cache.model_cache_paths(
        scene, cache_dir=cache_dir, fingerprint=cache.scene_dependency_fingerprint(scene)
    )
    expected = others.union({path.name for path in written}, *seeded[-3:])
    assert {path.name for path in cache_dir.iterdir()} == expected


def test_scene_edited_while_compiling_is_not_cached(tmp_path, monkeypatch):
    scene = _scene(tmp_path / "a", "drive_a")
    original = scene.read_bytes()
    real = mujoco.MjModel.from_xml_path

    def edit_then_compile(path):
        monkeypatch.setattr(mujoco.MjModel, "from_xml_path", real)
        scene.write_bytes(original.replace(b"drive_a", b"drive_b"))
        return real(path)

    monkeypatch.setattr(mujoco.MjModel, "from_xml_path", edit_then_compile)

    assert _load(scene, tmp_path / "cache") == "drive_b"
    scene.write_bytes(original)
    assert _load(scene, tmp_path / "cache") == "drive_a"


def test_binary_removed_after_metadata_check_recompiles(tmp_path, monkeypatch):
    scene = _scene(tmp_path / "a", "drive_a")
    cache_dir = tmp_path / "cache"
    _load(scene, cache_dir)
    binary = cache.model_cache_paths(
        scene, cache_dir=cache_dir, fingerprint=cache.scene_dependency_fingerprint(scene)
    ).binary
    _after_metadata_check(monkeypatch, binary.unlink)
    messages = []

    assert _load(scene, cache_dir, messages.append) == "drive_a"
    assert any("rejected; recompiling" in message for message in messages)


def test_sensorless_cache_isolated_by_mode_and_scene(tmp_path):
    scenes = [_scene(tmp_path / name, name) for name in ("first", "second")]
    for scene in scenes:
        scene.write_text(scene.read_text().replace(
            "</mujoco>", '<sensor><jointpos joint="j"/></sensor></mujoco>'
        ))
    for repeat in (False, True):
        for scene in scenes:
            for sensorless in (True, False):
                messages = []
                model = cache.load_model_with_binary_cache(
                    mujoco_module=mujoco, scene=scene, enabled=True, cache_dir=tmp_path / "cache",
                    sensorless=sensorless, log=messages.append,
                )
                assert model.nsensor == int(not sensorless)
                assert model.actuator(0).name == scene.parent.name
                assert any("cache hit" in msg for msg in messages) == repeat
