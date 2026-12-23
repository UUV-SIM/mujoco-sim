"""Local-only experiments. No connection to a running vehicle or Real2Sim."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..assembly_runtime import CONTROLLERS
from ..physics.engines import DEFAULT_ENGINE, ENGINES, require_engine


def _solver_options(parser, controller):
    parser.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE,
                        help="Newton SolverMuJoCo")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--controller", choices=CONTROLLERS, default=controller,
                        help="T200 inverse curve or direct motor force with lag")


def _scene_options(parser, *, station=False):
    from .scene import TOOLS, VEHICLES, WORLDS

    parser.add_argument("--task", choices=("inspection", "survey", "valve", "lift"))
    parser.add_argument("--vehicle", choices=VEHICLES, default="heavy")
    parser.add_argument("--tool", choices=TOOLS)
    parser.add_argument("--world", choices=WORLDS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offset", type=float, default=0., help="Initial sway offset in metres")
    parser.add_argument("--current", type=float, nargs=3, default=(0., 0., 0.), metavar=("E", "N", "U"))
    _solver_options(parser, "t200")
    parser.add_argument("--profile", help="Override automatic physics selection (live R147 for unladen "
                        "Standard CAD in still water on any map with CPU or CUDA SolverMuJoCo, otherwise bluerov2_cfd)"
                        if station else "Shared physics profile, default bluerov2_cfd")
    parser.add_argument("--dt", type=float, help="Live step is 0.0005 s. Direct-force trials default to 0.002 s")
    parser.add_argument("--sensor-layout", type=Path, help="UTF-8 JSON list of hull-local sensor mounts")
    parser.add_argument("--no-dvl", action="store_true", help="Omit the bottom tracking sensor")
    parser.add_argument("--echo-tilt", type=int, choices=(5, 20), help="ECHO mount tilt in degrees down")
    parser.add_argument("--simple", action="store_true", help="Use a reduced-detail vehicle")
    parser.add_argument("--jaw-contact", choices=("cad", "fast"),
                        help="CAD serrations or a small contact envelope, independent of visuals")
    parser.add_argument("--no-sonar", action="store_true")
    parser.add_argument("--range", type=float, dest="span", help="ECHO range in metres")
    parser.add_argument("--hz", type=float, help="Imaging sonar frames per second")
    parser.add_argument("--resistance", type=float, default=.08, help="Valve resistance in Nm")
    parser.add_argument("--locked", action="store_true", help="Lock the passive valve at zero")


def resolve(args):
    from .echo import EchoConfig
    from .scene import SceneConfig

    require_engine(args.engine)
    direct = args.controller == "direct-force"
    if direct and args.profile is not None:
        raise ValueError("Direct-force control uses its original trim and drag")
    finite = getattr(args, "headless", getattr(args, "action", None) == "run")
    dt = args.dt if args.dt is not None else (.002 if direct and finite else .0005)
    if dt != .0005 and not (direct and finite):
        raise ValueError("Only headless direct-force missions accept a step other than 0.0005 s")
    if args.no_sonar and any(x is not None for x in (args.span, args.hz, args.echo_tilt)):
        raise ValueError("Cannot configure the disabled ECHO imager")
    world = args.world or ("pool" if args.task == "lift" else "pipeline")
    task = args.task or ("inspection" if world == "pipeline" and args.vehicle != "scout"
                         and args.tool in (None, "arm") and not args.no_sonar else "survey")
    tool = args.tool or {"survey": "none", "valve": "arm", "inspection": "arm",
                         "lift": "gripper"}[task]
    cfg = SceneConfig(world=world, tool=tool, vehicle=args.vehicle, fixture=task,
                      seed=args.seed, current=tuple(args.current), dt=dt, dvl=not args.no_dvl,
                      live_instruments=True, echo_mount_deg=args.echo_tilt or (5 if not direct and not args.no_sonar else None),
                      cad=not args.simple, sonar=not args.no_sonar,
                      precise_jaws=None if args.jaw_contact is None else args.jaw_contact == "cad",
                      resistance=args.resistance, start_offset=args.offset, locked=args.locked)
    if not cfg.sonar:
        return cfg, None
    span = args.span if args.span is not None else 10.
    hz = args.hz if args.hz is not None else (10. if direct else 5.)
    if not .20 < span <= 200. or not 0 < hz <= 25.:
        raise ValueError("ECHO requires range in (0.2, 200] m and rate in (0, 25] Hz")
    sensor = EchoConfig if direct else EchoConfig.live
    profile = sensor(seed=args.seed, hz=hz, range_m=span, mode="near" if span <= 30 else "far")
    return cfg, profile


def _output(parser, required=True):
    parser.add_argument("--out", required=required, type=Path, help="A new output directory")


def _record_options(run, required=True):
    _output(run, required=required)
    run.add_argument("--save-echo", action="store_true", help="Retain lossless float32 pings")
    run.add_argument("--open-jaws", action="store_true", help="Omit the grasp as a negative control")
    run.add_argument("--disable-contact", action="store_true", help="Disable jaw contact for a control")


def parser():
    root = argparse.ArgumentParser(prog="python -m uuv_mujoco.subsea", description=__doc__)
    sub = root.add_subparsers(dest="action", required=True)
    get = sub.add_parser("fetch-cad", help="Download six pinned manufacturer ZIP files")
    get.add_argument("archives", type=Path)
    cad = sub.add_parser("prepare-cad", help="Prepare six local manufacturer ZIP files")
    cad.add_argument("archives", type=Path)
    _output(cad)
    run = sub.add_parser("run", help="Run a mission and save its trace")
    _scene_options(run)
    _record_options(run)
    test = sub.add_parser("matrix", help="Run the common mission benchmark and controls")
    _solver_options(test, "direct-force")
    test.add_argument("--cross-current", action="store_true",
                      help="Pair still water and both signs of 0.10 m/s cross-flow for each seed")
    _output(test)
    field = sub.add_parser("field", help="Compare two local, paired SOLAQUA ROS 1 bags")
    field.add_argument("video_bag", type=Path)
    field.add_argument("data_bag", type=Path)
    field.add_argument("--range", type=float, default=10., dest="span")
    field.add_argument("--seed", type=int, default=0)
    _output(field)
    render = sub.add_parser("render", help="Render a frozen trace to still, MP4 or animated USD")
    render.add_argument("trace", type=Path)
    _output(render)
    render.add_argument("--renderer", choices=("native", "rtx", "usd"), default="native")
    render.add_argument("--camera", default="subsea_cam")
    render.add_argument("--width", type=int, default=1280)
    render.add_argument("--height", type=int, default=720)
    render.add_argument("--time", type=float, default=0.)
    render.add_argument("--seconds", type=float, default=0., help="Use zero for a still")
    render.add_argument("--fps", type=int, default=24)
    render.add_argument("--samples", type=int, default=3, help="RTX passes per output frame")
    render.add_argument("--water", choices=("coastal", "clear", "dark"), default="coastal")
    render.add_argument("--no-lamps", action="store_true")
    serve = sub.add_parser("serve", help="Open an isolated local Viser station")
    _scene_options(serve)
    serve.add_argument("--port", type=int, default=0, help="Loopback port, zero for automatic")
    serve.add_argument("--trace", type=Path, help="Open an existing recording read-only")
    serve.add_argument("--reference", type=Path,
                       help="Enable time-aligned RTX playback from a local inspection bundle")
    serve.add_argument("--field-review", type=Path,
                       help="Link the two offline HTML reports from a local field run")
    serve.add_argument("--no-camera", action="store_true", help="Disable the RGB worker")
    serve.add_argument("--water", choices=("coastal", "clear", "dark"), default="coastal")
    return root


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    return compatibility(argv)


def compatibility(argv):
    """Keep the old subcommands without creating another simulation or server."""
    if argv and argv[0] in ("run", "serve"):
        from ..simulator import main as simulate

        replay = any(flag.split("=", 1)[0] == "--trace" for flag in argv)
        preset = [] if replay else ["--preset", "subsea"]
        return simulate([*preset, *(["--headless"] if argv[0] == "run" else []), *argv[1:]])
    args = parser().parse_args(argv)
    try:
        if args.action == "fetch-cad":
            from .hardware import fetch
            result = fetch(args.archives)
        elif args.action == "prepare-cad":
            from .hardware import prepare
            result = prepare(args.archives, args.out)
        elif args.action == "matrix":
            from .suite import matrix
            report = matrix(args.out, cross_current=args.cross_current, engine=args.engine, device=args.device,
                            controller=args.controller)
            result = {k: v for k, v in report.items() if k != "rows"}
        elif args.action == "field":
            from .field import compare_field
            report = compare_field(args.video_bag, args.data_bag, args.out,
                                   range_m=args.span, seed=args.seed)
            result = {k: v for k, v in report.items() if k != "held_out"}
            result["held_out"] = {k: v for k, v in report["held_out"].items()
                                  if not k.startswith("holdout_mean_")}
        elif args.action == "render":
            from .render import render
            result = render(args)
        else:
            raise ValueError(f"Unknown action {args.action}")
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0 if result.get("pass", True) else 1
    except KeyboardInterrupt:
        # Ctrl+C is the normal exit for an interactive station. A batch job
        # interrupted before its output is complete must still fail.
        return 0 if args.action == "serve" else 130
    except (ImportError, ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"Subsea: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
