import json

import pytest

from tools.sim_station_report import analyze, read_records


def record(i, *, phase="Manual", status="Manual control", x=None):
    x = i * .004 if x is None else x
    return {
        "stamp": i * .02, "sim": i * 20_000_000, "phase": phase, "status": status,
        "online": True, "armed": False, "manual": phase == "Manual", "enabled": True,
        "generation": 0, "command_seq": i, "sensor_seq": [i * 4, i, i, i * 8],
        "attitude": [0., .1, 90.], "pwm": [1500] * 6,
        "truth": {"t_s": i * .02, "steps": i * 40, "position_m": [x, 0., -2.],
                  "qpos": [x, 0., -2., 1., 0., 0., 0.], "qvel": [.1, 0., 0., 0., 0., 0.],
                  "layout": [{"name": "world_joint", "qpos": 0, "qvel": 0, "kind": "free"}]},
        "visual_v1": {"run": "run-a", "seq": i,
                      "sensors": {k: {"valid": True, "lost": 0, "age_ms": 20., "delay_ms": 3.}
                                  for k in ("imu", "bar30", "dvl", "ping360")}},
        "rtf": 1.0,
        "runtime": {"device_actual": "cpu"},
    }


def write_log(tmp_path, rows):
    p = tmp_path / "station.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_transfer_accepts_continuous_handover_and_reports_evidence(tmp_path):
    rows = [record(0), record(1), record(2, phase="Mission", status="Running survey"),
            record(3, phase="Manual", status="Manual stopped"),
            record(4, phase="Ready", status="Completed")]
    result = analyze(write_log(tmp_path, rows), mode="transfer")
    assert result["passed"]
    assert result["checks"]["lifecycle"]["passed"]
    assert result["metrics"]["displacement_m"] == pytest.approx(.016)


@pytest.mark.parametrize("pwm", [
    [], [1500] * 5, [1500] * 7, [1500] * 5 + [1900],
    [1499] + [1500] * 5, [1500] * 3 + [1501] + [1500] * 2, [None] + [1500] * 5,
])
def test_stop_rejects_incomplete_or_non_neutral_pwm(tmp_path, pwm):
    rows = [record(i) for i in range(4)] + [record(4, phase="Ready", status="Completed")]
    rows[-1]["pwm"] = pwm
    result = analyze(write_log(tmp_path, rows))
    assert not result["checks"]["safe_stop"]["passed"]
    assert not result["passed"]


@pytest.mark.parametrize("source", ["runtime", "visual_v1"])
def test_stop_requires_declared_motor_count_even_if_every_sample_is_short(tmp_path, source):
    rows = [record(i) for i in range(4)] + [record(4, phase="Ready", status="Completed")]
    rows[-1][source]["motor_count"] = 8
    result = analyze(write_log(tmp_path, rows))
    assert not result["checks"]["safe_stop"]["passed"]
    assert not result["passed"]
    for row in rows:
        row["pwm"] = [1500] * 8
    assert analyze(write_log(tmp_path, rows))["passed"]


@pytest.mark.parametrize("mutate,gate", [
    (lambda r: r[2].update(sim=1), "monotonicity"),
    (lambda r: r[2].update(command_seq=0), "sequences"),
    (lambda r: r[2].update(manual=True) or r[2].update(mission={"active": True}), "ownership"),
    (lambda r: [x["truth"].update(position_m=[0., 0., -2.]) for x in r], "movement"),
    (lambda r: r[-1].update(armed=True), "safe_stop"),
    (lambda r: r[2]["visual_v1"]["sensors"]["dvl"].update(valid=False, lost=8, age_ms=900), "sensors"),
])
def test_transfer_rejects_adverse_cases(tmp_path, mutate, gate):
    rows = [record(i, phase="Mission" if i == 2 else "Manual") for i in range(5)]
    mutate(rows)
    result = analyze(write_log(tmp_path, rows), mode="transfer")
    assert not result["passed"]
    assert not result["checks"][gate]["passed"]


def test_smoke_requires_online_valid_completed_motion_and_rtf(tmp_path):
    rows = [record(0), record(1), record(2, phase="Ready", status="Completed")]
    rows[-1]["online"] = False
    result = analyze(write_log(tmp_path, rows), mode="smoke")
    assert not result["passed"]
    assert not result["checks"]["run_valid"]["passed"]


def test_generation_aggregation_keeps_boundaries(tmp_path):
    rows = [record(0), record(1)]
    rows += [record(0), record(1)]
    rows[2]["generation"] = rows[3]["generation"] = 1
    rows[2]["visual_v1"]["run"] = rows[3]["visual_v1"]["run"] = "run-b"
    result = analyze(write_log(tmp_path, rows), mode="smoke", aggregate=True)
    assert result["metrics"]["groups"] == 2
    assert result["checks"]["monotonicity"]["passed"]


def test_reader_rejects_malformed_jsonl(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"stamp": 1}\nnot-json\n')
    with pytest.raises(ValueError, match="line 2"):
        read_records(p)


def test_typed_layout_accepts_fast_rotor_motion_without_treating_it_as_metres(tmp_path):
    rows = [record(i) for i in range(3)]
    layout = [{"name": "world_joint", "qpos": 0, "qvel": 0, "kind": "free"},
              {"name": "prop_yaw_rf_j", "qpos": 7, "qvel": 6, "kind": "propeller"}]
    for i, row in enumerate(rows):
        row["truth"]["qpos"].append(i * 8.)
        row["truth"]["qvel"].append(0.)
        row["truth"]["layout"] = layout
    result = analyze(write_log(tmp_path, rows), mode="smoke")
    assert result["checks"]["layout"]["passed"]
    assert result["checks"]["state"]["passed"]


@pytest.mark.parametrize("layout,change", [
    (None, "missing"),
    ([{"name": "world_joint", "qpos": 0, "qvel": 0, "kind": "free"},
      {"name": "bad", "qpos": 3, "qvel": 3, "kind": "hinge"}], "overlap"),
])
def test_assembly_layout_is_required_and_must_have_consistent_addresses(tmp_path, layout, change):
    rows = [record(i) for i in range(3)]
    for row in rows:
        row["setup"] = {"tool": "arm"}
        row["setup"]["tool"] = "arm"
        row["truth"]["layout"] = layout
    result = analyze(write_log(tmp_path, rows), mode="smoke")
    assert not result["checks"]["layout"]["passed"]


def test_typed_hinge_jump_beyond_velocity_bound_fails(tmp_path):
    rows = [record(i) for i in range(3)]
    layout = [{"name": "world_joint", "qpos": 0, "qvel": 0, "kind": "free"},
              {"name": "arm_hinge", "qpos": 7, "qvel": 6, "kind": "hinge"}]
    for row in rows:
        row["truth"]["qpos"].append(0.)
        row["truth"]["qvel"].append(0.)
        row["truth"]["layout"] = layout
    rows[1]["truth"]["qpos"][7] = 1.
    result = analyze(write_log(tmp_path, rows), mode="smoke")
    assert not result["checks"]["state"]["passed"]
