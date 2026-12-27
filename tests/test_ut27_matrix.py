from tools.ut27_matrix import combinations, compare


def test_combinations_cover_supported_setup_space():
    rows = list(combinations())
    assert len(rows) == 8 * 3 * 2 * 7
    assert all(row.vehicle != 'scout' or row.tool == 'none' for row in rows)
    assert {row.world for row in rows} == {'pool', 'pipeline', 'reef', 'wreck', 'cave', 'harbor', 'farm', 'wind'}


def test_comparison_reports_largest_absolute_error():
    result = compare({'qpos': [[1, 2], [3, 4]]}, {'qpos': [[1, 3], [4, 6]]})
    assert result['qpos_max_abs'] == 2


def test_comparison_rejects_unmatched_inputs_and_missing_frames():
    import pytest
    from tools.ut27_matrix import compare_pair

    result = dict(status="completed", setup={"vehicle": "heavy", "tool": "none", "world": "pool",
                                            "sonar": "off", "dvl": False},
                  device_actual="cpu", device_requested="cpu", steps=1, dt=.0005, seed=27,
                  initial_qpos=[0., 0., -2., 1., 0., 0., 0.], initial_qvel=[0.] * 6,
                  scene_digest="scene", input_sha256="a", profile_sha256="b",
                  motor_names=list("abcdefgh"), qpos=[[0., 0., -2., 1., 0., 0., 0.]],
                  qvel=[[0.] * 6], ctrl=[[0.] * 8], rpm=[[0.] * 8], wrench=[[0.] * 6],
                  contacts=[0], time_s=[.0005])
    other = dict(result, device_requested="cuda", device_actual="cuda:0")
    assert compare_pair(result, other)["position_peak_m"] == 0.
    for change in [dict(device_actual="cpu"), dict(steps=2), dict(input_sha256="z"),
                   dict(qpos=[]), dict(profile_sha256="c"), dict(time_s=[.001]),
                   dict(rpm=[[float("nan")] * 8]), dict(status="error"),
                   dict(initial_qvel=[1.] * 6), dict(ctrl=[[0.]])]:
        with pytest.raises(ValueError):
            compare_pair(result, {**other, **change})


def test_sensor_audit_rejects_missing_extra_or_time_reversed_packets():
    import pytest
    from tools.ut27_matrix import validate_sensors
    from uuv_mujoco.station_setup import Setup

    config = Setup(sonar="off", dvl=False)
    sample = {"capture_s": .05, "arrival_s": .06}
    packets = {"imu": [sample], "bar30": [sample], "dvl": [], "echo": [], "ping360": []}
    validate_sensors(config, packets, .1)
    for change in [dict(imu=[]), dict(dvl=[sample]), dict(bar30=[sample, sample]),
                   dict(imu=[dict(sample, arrival_s=.04)]), dict(imu=[dict(sample, arrival_s=.12)])]:
        with pytest.raises(ValueError):
            validate_sensors(config, {**packets, **change}, .1)


def test_ledger_indexes_by_setup_and_rejects_incomplete_or_duplicate_cases(tmp_path):
    from dataclasses import asdict
    import json
    import pytest
    from tools.ut27_matrix import ledger_index

    expected = list(combinations())[:2]
    rows = [json.dumps(dict(setup=asdict(setup))) + "\n" for setup in expected]
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(reversed(rows)))
    with path.open("rb") as stream:
        offsets = ledger_index(stream, expected)
        assert offsets == {expected[1]: 0, expected[0]: len(rows[1])}
    for wrong in [rows[:1], rows + rows[:1], rows + ['{"setup": {}}\n']]:
        path.write_text("".join(wrong))
        with path.open("rb") as stream, pytest.raises(ValueError):
            ledger_index(stream, expected)


def test_sensor_parity_rejects_broadcast_arrays_or_missing_streams():
    import pytest
    from tools.ut27_matrix import compare_sensors

    imu = [{"accel_m_s2": [2., 2., 2.]}]
    with pytest.raises(ValueError):
        compare_sensors({"imu": imu}, {"imu": [{"accel_m_s2": [2.]}]})
    with pytest.raises(ValueError):
        compare_sensors({"imu": imu}, {"imu": imu, "dvl": []})


def test_sensor_parity_requires_matching_echo_profiles_and_preserves_ping_bins():
    import pytest
    from tools.ut27_matrix import compare_sensors

    profile = dict(range_m=10., hz=5., fov_deg=90., bins=384, beams=192, frequency_khz=400)
    first = {"echo": [{"profile": profile}], "ping360": [{"profile": [3, 7]}]}
    second = {"echo": [{"profile": profile.copy()}], "ping360": [{"profile": [1, 6]}]}
    report = compare_sensors(first, second)
    assert report["echo"]["count"] == 1
    assert report["ping360"]["profile"] == 2
    for other in (dict(profile, hz=4.), {"hz": 5.}, None, dict(profile, range_m=float("inf"))):
        with pytest.raises(ValueError, match="echo profile"):
            compare_sensors(first, {**second, "echo": [{"profile": other}]})
    with pytest.raises(ValueError, match="echo profile"):
        invalid = {"echo": [{"profile": dict(profile, range_m=float("inf"))}]}
        compare_sensors(invalid, invalid)


def test_read_archived_setup_without_enabling_legacy_controller_selection():
    from dataclasses import asdict
    from io import BytesIO
    import json
    import pytest
    from tools.ut27_matrix import ledger_index

    setup = next(combinations())
    fields = asdict(setup)
    fields["legacy_dt"] = fields.pop("direct_force_dt")

    def archive():
        return BytesIO(json.dumps({"setup": fields}).encode())

    assert ledger_index(archive(), [setup]) == {setup: 0}
    fields["direct_force_dt"] = .0005
    with pytest.raises(ValueError, match="Ambiguous"):
        ledger_index(archive(), [setup])
