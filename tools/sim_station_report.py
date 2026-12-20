"""Verify continuity and safety evidence in station status JSONL logs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def read_records(path):
    records = []
    try:
        lines = Path(path).open(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read station log: {exc}") from exc
    with lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {number}: {exc.msg}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"line {number} must contain an object")
            records.append(item)
    if not records:
        raise ValueError("station log has no records")
    return records


def _check(ok, detail):
    return {"passed": bool(ok), "detail": detail}


def _validate_layout(layout, nq, nv):
    if not isinstance(layout, list) or not layout:
        return False, "layout must be a nonempty list", []
    widths = {"free": (7, 6), "ball": (4, 3), "hinge": (1, 1), "slide": (1, 1), "propeller": (1, 1)}
    seen_q, seen_v, parsed = set(), set(), []
    for joint in layout:
        if not isinstance(joint, dict) or joint.get("kind") not in widths or not isinstance(joint.get("name"), str) or not joint["name"]:
            return False, "each layout entry must define a supported joint kind", []
        qa, va = joint.get("qpos"), joint.get("qvel")
        qw, vw = widths[joint["kind"]]
        if type(qa) is not int or type(va) is not int or qa < 0 or va < 0 or qa+qw > nq or va+vw > nv:
            return False, f"invalid addresses for {joint.get('name', '<unnamed>')}", []
        if any(i in seen_q for i in range(qa, qa+qw)) or any(i in seen_v for i in range(va, va+vw)):
            return False, "overlapping joint address ranges", []
        seen_q.update(range(qa, qa+qw)); seen_v.update(range(va, va+vw))
        parsed.append((joint["name"], joint["kind"], qa, va))
    if len({entry[0] for entry in parsed}) != len(parsed):
        return False, "joint names must be unique", []
    if seen_q != set(range(nq)) or seen_v != set(range(nv)):
        return False, "layout does not cover every qpos and qvel address", []
    if not parsed or parsed[0][0] != "world_joint" or parsed[0][1] != "free" or parsed[0][2:] != (0, 0):
        return False, "first layout entry must be the free world_joint at qpos/qvel zero", []
    return True, "joint names, kinds and nonoverlapping qpos/qvel addresses validated", parsed


def _groups(records, aggregate):
    if not aggregate:
        return [("all", records)]
    result = {}
    for row in records:
        key = (row.get("generation"), row.get("visual_v1", {}).get("run"))
        result.setdefault(key, []).append(row)
    return [(f"generation={key[0]} run={key[1]}", rows) for key, rows in result.items()]


def analyze(path, *, mode="smoke", aggregate=False, dt_s=.0005, max_attitude_deg=35.,
            max_sensor_age_ms=250., max_sensor_loss=0, min_rtf=.5, neutral_pwm=(1500, 0),
            max_state_jump_m=.25, max_rotor_rpm=5000., joint_tolerance=.05):
    if mode not in ("smoke", "transfer"):
        raise ValueError("mode must be smoke or transfer")
    if dt_s <= 0 or max_attitude_deg <= 0 or max_sensor_age_ms < 0 or min_rtf < 0:
        raise ValueError("thresholds must be finite and in range")
    rows = read_records(path)
    groups = _groups(rows, aggregate)
    checks = {}
    errors = []
    all_groups = []
    for label, group in groups:
        gchecks = {}
        stamps = [r.get("sim") for r in group]
        truth = [r.get("truth") if isinstance(r.get("truth"), dict) else {} for r in group]
        times = [t.get("t_s") for t in truth]
        steps = [t.get("steps") for t in truth]
        seqs = [r.get("visual_v1", {}).get("seq") for r in group]
        def monotonic(values):
            return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values) and all(b >= a for a, b in zip(values, values[1:]))
        mono = all(monotonic(v) for v in (stamps, times, steps, seqs))
        physics_ok = mono
        for i in range(1, len(group)):
            ds, dt_truth, dn = stamps[i] - stamps[i-1], times[i] - times[i-1], steps[i] - steps[i-1]
            if abs(dn * dt_s - dt_truth) > max(dt_s * 2, 1e-6):
                physics_ok = False
        gchecks["monotonicity"] = _check(mono, f"{len(group)} samples, sim/truth time/steps/visual seq nondecreasing")
        gchecks["physics_clock"] = _check(physics_ok, f"dt={dt_s:g}s, truth steps agree with truth time; sim clock checked for monotonicity separately")

        command = [r.get("command_seq") for r in group]
        sensor = [r.get("sensor_seq") for r in group]
        seq_ok = monotonic(command) and all(isinstance(v, list) and len(v) > 0 for v in sensor)
        if seq_ok:
            widths = {len(v) for v in sensor}
            seq_ok = len(widths) == 1 and all(monotonic([v[j] for v in sensor]) for j in range(len(sensor[0])))
        gchecks["sequences"] = _check(seq_ok, "command and sensor sequences are present and nondecreasing")
        owner_ok = all(not (r.get("manual") and (r.get("mission") or {}).get("active")) for r in group)
        gchecks["ownership"] = _check(owner_ok, "manual and mission control are never active simultaneously")

        positions = [t.get("position_m") for t in truth]
        valid_pos = all(isinstance(p, list) and len(p) == 3 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in p) for p in positions)
        displacement = math.dist(positions[-1], positions[0]) if valid_pos else 0.
        jump_ok = valid_pos and all(math.dist(b, a) <= max_state_jump_m for a, b in zip(positions, positions[1:]))
        qpos = [t.get("qpos") for t in truth]
        qvel = [t.get("qvel") for t in truth]
        shape_ok = bool(qpos) and all(isinstance(q, list) and len(q) == len(qpos[0]) and all(math.isfinite(x) for x in q) for q in qpos)
        shape_ok = shape_ok and all(isinstance(v, list) and len(v) == len(qvel[0]) and all(math.isfinite(x) for x in v) for v in qvel)
        layouts = [t.get("layout") for t in truth]
        layout_present = any(x is not None for x in layouts)
        layout_consistent = not layout_present or all(x == layouts[0] for x in layouts)
        tool = (group[0].get("setup") or {}).get("tool", "none")
        # Reports are strict about model address provenance. Old JSONL remains readable,
        # but its state gate stays unresolved until the caller supplies a layout-bearing run.
        layout_required = True
        layout_valid, layout_detail, layout = _validate_layout(layouts[0], len(qpos[0]), len(qvel[0])) if layout_present and shape_ok else (not layout_required, "legacy layout unavailable" if not layout_required else "truth.layout is missing; typed state continuity cannot be accepted", [])
        layout_ok = layout_consistent and layout_valid
        max_joint_step = 0.
        joint_ok = shape_ok and layout_ok
        if joint_ok and layout_present:
            for _, kind, qa, va in layout:
                width = {"free": 7, "ball": 4, "hinge": 1, "slide": 1, "propeller": 1}[kind]
                for i in range(1, len(group)):
                    interval = max(0., times[i] - times[i-1])
                    if kind == "propeller":
                        limit = 2. * math.pi * max_rotor_rpm / 60. * interval + joint_tolerance
                        delta = abs(qpos[i][qa] - qpos[i-1][qa])
                    elif kind in ("hinge", "slide"):
                        delta = abs(qpos[i][qa] - qpos[i-1][qa])
                        limit = max(abs(qvel[i-1][va]), abs(qvel[i][va])) * interval + joint_tolerance
                    elif kind == "ball":
                        delta = max(abs(qpos[i][qa+j] - qpos[i-1][qa+j]) for j in range(width))
                        limit = max((abs(x) for x in qvel[i-1][va:va+3] + qvel[i][va:va+3]), default=0.) * interval + joint_tolerance
                    else:
                        delta = max(abs(qpos[i][qa+j] - qpos[i-1][qa+j]) for j in range(3))
                        limit = max((abs(x) for x in qvel[i-1][va:va+3] + qvel[i][va:va+3]), default=0.) * interval + joint_tolerance
                    max_joint_step = max(max_joint_step, delta)
                    if delta > limit:
                        joint_ok = False
        elif joint_ok:
            # Legacy standard logs contain qpos propeller accumulators but no model layout.
            # Do not infer their meaning from vector width. Check finite state and root pose only.
            joint_ok = True
        velocity_ok = shape_ok and all(max((abs(x) for x in v), default=0.) < 50. for v in qvel)
        attitude = [r.get("attitude") for r in group]
        attitude_ok = all(isinstance(a, list) and len(a) >= 2 and all(math.isfinite(x) for x in a[:2]) and max(abs(x) for x in a[:2]) <= max_attitude_deg for a in attitude)
        if not layout_present:
            max_joint_step = None
        max_speed = max((abs(x) for v in qvel for x in v), default=0.) if shape_ok else None
        gchecks["state"] = _check(jump_ok and attitude_ok and joint_ok and velocity_ok,
                                   f"displacement={displacement:.6g} m, max typed joint step={max_joint_step}, layout={layout_detail}, max speed={max_speed}, max attitude={max_attitude_deg:g} deg")
        gchecks["layout"] = _check(layout_ok, layout_detail if layout_consistent else "layout changed within run")
        handover_ok, handover_count = True, 0
        for i in range(1, len(group)):
            if group[i].get("phase") != group[i-1].get("phase"):
                handover_count += 1
                if valid_pos and math.dist(positions[i], positions[i-1]) > max_state_jump_m:
                    handover_ok = False
                if shape_ok and any(abs(a-b) > 2. for a,b in zip(qvel[i-1],qvel[i])):
                    handover_ok = False
                a0, a1 = group[i-1].get("attitude"), group[i].get("attitude")
                if not isinstance(a0, list) or not isinstance(a1, list) or len(a0) < 2 or len(a1) < 2:
                    handover_ok = False
                elif any(abs((a1[k] - a0[k] + 180.) % 360. - 180.) > 10. for k in range(2)):
                    handover_ok = False
        gchecks["handover_state"] = _check(handover_ok, f"{handover_count} phase boundaries; position and velocity remain bounded")
        gchecks["movement"] = _check(valid_pos and displacement > .01, f"endpoint displacement={displacement:.6g} m")

        sensor_ok, sensor_detail = True, {}
        sensor_names = set()
        for r in group:
            visual = r.get("visual_v1")
            sensors = visual.get("sensors", {}) if isinstance(visual, dict) else {}
            sensor_names.update(sensors)
            for name, sample in sensors.items():
                age, lost, valid = sample.get("age_ms"), sample.get("lost"), sample.get("valid")
                if valid is not True or not isinstance(age, (int, float)) or age > max_sensor_age_ms or not isinstance(lost, (int, float)) or lost > max_sensor_loss:
                    sensor_ok = False
                stat = sensor_detail.setdefault(name, {"max_age_ms": 0., "max_lost": 0, "invalid": 0})
                if isinstance(age, (int, float)): stat["max_age_ms"] = max(stat["max_age_ms"], age)
                if isinstance(lost, (int, float)): stat["max_lost"] = max(stat["max_lost"], lost)
                if valid is not True: stat["invalid"] += 1
        sensor_ok = sensor_ok and bool(sensor_names)
        gchecks["sensors"] = _check(sensor_ok, sensor_detail if sensor_detail else "no sensor measurement records")

        moving = [i for i, t in enumerate(truth) if isinstance(t.get("qvel"), list) and any(abs(v) > 1.e-4 for v in t["qvel"][:6])]
        rtfs = [group[i].get("rtf") for i in moving if isinstance(group[i].get("rtf"), (int, float)) and math.isfinite(group[i]["rtf"])]
        gchecks["rtf"] = _check(bool(rtfs) and min(rtfs) >= min_rtf, f"moving samples={len(rtfs)}, min={min(rtfs):.4g}" if rtfs else "no RTF measurements during motion")
        last = group[-1]
        pwm = last.get("pwm")
        counts = [meta["motor_count"] for row in group
                  for meta in (row.get("runtime"), row.get("visual_v1"))
                  if isinstance(meta, dict) and "motor_count" in meta]
        if not counts:
            counts = [len(row["pwm"]) for row in group[:-1]
                      if isinstance(row.get("pwm"), list) and row["pwm"]]
        center, tolerance = neutral_pwm
        safe = (last.get("armed") is False and isinstance(pwm, list) and len(pwm) > 0
                and bool(counts) and all(type(n) is int and n == len(pwm) for n in counts)
                and all(type(x) in (int, float) and abs(x - center) <= tolerance for x in pwm))
        gchecks["safe_stop"] = _check(safe, "final sample disarmed with neutral PWM" if safe else f"final armed={last.get('armed')} pwm={pwm}")
        valid_run = any(r.get("status") == "Completed" and r.get("online") is True and isinstance(r.get("runtime"), dict) for r in group)
        gchecks["run_valid"] = _check(valid_run, "completed online run includes runtime metadata" if valid_run else "no completed online run with runtime metadata")
        if mode == "transfer":
            phases = [r.get("phase") for r in group]
            mission = next((i for i, p in enumerate(phases) if p == "Mission"), None)
            lifecycle = mission is not None and any(p == "Manual" for p in phases[:mission]) and any(p == "Manual" for p in phases[mission+1:])
            gchecks["lifecycle"] = _check(lifecycle, "manual → mission → manual phases observed" if lifecycle else "required handover phases absent")
        all_groups.append({"group": label, "checks": gchecks, "metrics": {"samples": len(group), "displacement_m": displacement, "sensor_names": sorted(sensor_names)}})

    gate_names = ["monotonicity", "physics_clock", "sequences", "ownership", "state", "handover_state", "movement", "sensors", "rtf", "safe_stop", "run_valid"]
    gate_names.append("layout")
    if mode == "transfer": gate_names.append("lifecycle")
    for name in gate_names:
        checks[name] = _check(all(g["checks"].get(name, {}).get("passed", False) for g in all_groups), f"passed in {sum(g['checks'].get(name, {}).get('passed', False) for g in all_groups)}/{len(all_groups)} groups")
        if not checks[name]["passed"]: errors.append(name)
    metrics = {"samples": len(rows), "groups": len(groups), "displacement_m": max((g["metrics"]["displacement_m"] for g in all_groups), default=0.)}
    return {"mode": mode, "passed": not errors, "checks": checks, "metrics": metrics, "groups": all_groups, "failed_gates": errors,
            "limits": ["JSONL status evidence does not prove rendered image quality or physical accuracy.", "sampled status cannot establish absence of unobserved sub-sample events."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-log", required=True)
    parser.add_argument("--mode", choices=("smoke", "transfer"), default="smoke")
    parser.add_argument("--aggregate-generations", action="store_true")
    parser.add_argument("--dt", type=float, default=.0005)
    parser.add_argument("--max-attitude-deg", type=float, default=35.)
    parser.add_argument("--max-sensor-age-ms", type=float, default=250.)
    parser.add_argument("--max-sensor-loss", type=int, default=0)
    parser.add_argument("--min-rtf", type=float, default=.5)
    parser.add_argument("--max-rotor-rpm", type=float, default=5000.)
    parser.add_argument("--joint-tolerance", type=float, default=.05)
    args = parser.parse_args(argv)
    try:
        result = analyze(args.station_log, mode=args.mode, aggregate=args.aggregate_generations,
                         dt_s=args.dt, max_attitude_deg=args.max_attitude_deg,
                         max_sensor_age_ms=args.max_sensor_age_ms, max_sensor_loss=args.max_sensor_loss,
                         min_rtf=args.min_rtf, max_rotor_rpm=args.max_rotor_rpm,
                         joint_tolerance=args.joint_tolerance)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
