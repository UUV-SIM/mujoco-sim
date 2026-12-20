"""Reference benchmark using the common mission executor."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ..assembly_runtime import CONTROLLERS
from ..physics.engines import DEFAULT_ENGINE, require_engine
from .echo import EchoConfig
from .hardware import resolve
from .pipeline import SURVEY_END
from .scene import BIOMES, VEHICLES, SceneConfig


def execute(config, output, profile=None, *, save_echo=False, grip=True, engine=DEFAULT_ENGINE,
            device="cpu", controller="direct-force"):
    """Preserve the original trial API and its timing fields."""
    from .mission_runtime import execute_common

    return execute_common(config, output, profile, save_echo=save_echo, grip=grip,
                          engine=engine, device=device, controller=controller)


def scenarios():
    """Define inputs and expected outcomes before running any configuration."""
    # All platforms use the same map-specific line, observer and success gates.
    for world in ("pipeline", "farm"):
        for seed in range(5):
            for vehicle in VEHICLES:
                cfg = SceneConfig(world=world, vehicle=vehicle, seed=seed, tool="none",
                                  cad=False, fixture="survey")
                yield f"{world}-{vehicle}-{seed}", "shared", cfg, True, True
    for world in BIOMES[1:]:
        for seed in (17, 43):
            for vehicle in VEHICLES:
                cfg = SceneConfig(world=world, vehicle=vehicle, seed=seed, tool="none", cad=False)
                yield f"{world}-{vehicle}-{seed}", "transfer", cfg, True, True
    for j, offset in enumerate((0., -.008, .008)):
        for tool in ("gripper", "arm"):
            cfg = SceneConfig(world="pool", tool=tool, fixture="lift", cad=False,
                              start_offset=offset, sonar=False)
            yield f"lift-{tool}-{j}", "lift", cfg, True, True
        cfg = SceneConfig(fixture="valve", start_offset=offset, cad=False, sonar=False)
        yield f"valve-{j}", "valve", cfg, True, True
        cfg = SceneConfig(fixture="inspection", start_offset=offset, seed=(0, 13, 29)[j], cad=False)
        yield f"inspection-{j}", "integrated", cfg, True, True
    valve = SceneConfig(fixture="valve", cad=False, sonar=False)
    for cfg, label in ((replace(valve, locked=True), "locked"),
                       (replace(valve, jaw_contact=False), "no-contact"),
                       (replace(valve, resistance=50.), "jammed")):
        yield f"valve-{label}", "control", cfg, True, False
    cfg = SceneConfig(world="pool", fixture="lift", tool="gripper", cad=False, sonar=False)
    yield "lift-open", "control", cfg, False, False


def current_scenarios():
    """Pair the same physical scene with both signs of flow and a still baseline."""
    for seed in (31, 73):
        for label, flow in (("still", 0.), ("port", .10), ("starboard", -.10)):
            current = (0., flow, 0.)
            for world in ("pipeline", *BIOMES):
                group = "shared" if world in ("pipeline", "farm") else "transfer"
                for vehicle in VEHICLES:
                    cfg = SceneConfig(world=world, vehicle=vehicle, seed=seed, current=current,
                                      fixture="survey", tool="none")
                    yield f"{world}-{vehicle}-{seed}-{label}", group, cfg, True, True
            for vehicle in ("standard", "heavy"):
                cfg = SceneConfig(vehicle=vehicle, seed=seed, current=current, fixture="inspection")
                yield f"inspection-{vehicle}-{seed}-{label}", "integrated", cfg, True, True


def matrix(output, *, cross_current=False, engine=DEFAULT_ENGINE, device="cpu", controller="direct-force"):
    """Write every failure as well as every success; do not adjust gates per hull."""
    engine = require_engine(engine)
    if controller not in CONTROLLERS or device not in ("cpu", "cuda"):
        raise ValueError("Unknown matrix controller or device")
    target = Path(output)
    target.mkdir(parents=True, exist_ok=False)
    # Use the same prepared contacts in the lightweight and full visual runs.
    from .hardware import asset_dir

    precise = (asset_dir() / "catalogue.json").is_file()
    cases = current_scenarios() if cross_current else scenarios()
    plan = [(name, group, resolve(replace(cfg, precise_jaws=precise and cfg.tool != "none")), grip, expected)
            for name, group, cfg, grip, expected in cases]
    plan = [(name, group, replace(cfg, live_instruments=True, dt=cfg.dt if controller == "direct-force" else .0005,
                                  echo_mount_deg=int(cfg.echo_tilt_deg) if cfg.sonar else None), grip, expected)
            for name, group, cfg, grip, expected in plan]
    (target / "protocol.json").write_text(json.dumps({
        "engine": engine, "device": device, "controller": controller,
        "protocol": "cross_current" if cross_current else "reference",
        "gates": {
            "shared": {"structure_coverage_min": .90, "median_standoff_error_m_below": .25},
            "transfer": {"return_supported_route_coverage_min": .90, "repeat_return_cells_min": 8,
                         "min_range_m": .9, "min_adjacent_beams": 2, "intensity_above": .0002,
                         "down_tilt_deg": 20.},
            "survey": {"end_error_m_below": .25, "speed_m_s": .68, "length_m": 20.,
                       "pipeline_end_m": SURVEY_END},
            "integrated": {"structure_coverage_min": .90, "median_standoff_error_m_below": .25,
                           "misses_max": 0, "false_positive_max": 0, "valve_required": True},
            "valve": {"angle_deg": 90., "tolerance_deg": 5., "released_hold_s_min": 2.,
                      "retreat_m_min": .5, "bilateral_contact_required": True},
            "lift": {"height_m_min": .10, "hold_s_min": 3., "final_height_error_m_below": .02},
            "all": {"unintended_vehicle_contact_steps_max": 0, "feedback": "simulated_state"},
        },
        "runs": [{"id": name, "group": group, "config": cfg.wire(), "grip": grip, "expected": expected}
                 for name, group, cfg, grip, expected in plan]}, indent=2) + "\n")
    rows = []
    for name, group, config, grip, expected in plan:
        row: dict = {"id": name, "group": group, "expected": expected}
        try:
            sensor = EchoConfig if controller == "direct-force" else EchoConfig.live
            profile = sensor(seed=config.seed) if config.sonar else None
            row["result"] = execute(config, target / name, profile, grip=grip, engine=engine,
                                    device=device, controller=controller)
            row["matched"] = row["result"]["pass"] == expected
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            row.update(error=str(exc), matched=False)
        rows.append(row)
        print(f"{name:30} {'matched' if row['matched'] else 'FAILED'}", flush=True)
    # A task requiring a wrist cannot run on the underactuated explorer.
    try:
        SceneConfig(vehicle="scout", tool="none", fixture="valve")
    except ValueError as exc:
        refusal = str(exc)
    else:
        refusal = None
    groups = {}
    for name in sorted({row["group"] for row in rows}):
        subset = [row for row in rows if row["group"] == name]
        groups[name] = {"matched": sum(row["matched"] for row in subset), "total": len(subset)}
    result = {"engine": engine, "device": device, "controller": controller, "pass": bool(refusal) and all(row["matched"] for row in rows),
              "expected_scout_rejection": refusal, "groups": groups, "rows": rows}
    (target / "suite.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
