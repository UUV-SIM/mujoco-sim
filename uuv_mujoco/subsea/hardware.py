"""Prepare published manufacturer files once, separate from runtime and source."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

CAD_URL = "https://cad.bluerobotics.com/"
# The public archives can change independently of a simulator release.
SOURCES = {
    "NEWTON-GRIPPER-ASM-R3-PUBLIC.zip": "d7ca1fc9adcca9dc0c63baa9b2548327f9e96fe3405743a905b68e909f444f05",
    "NEWTON-MOUNT-ASM-R1-PUBLIC.zip": "0d5598ae7790e6c84ba6ed3d41644005bfb061e15ce55568a03a362f7f7f6053",
    "BROV2-HEAVY-FILES.zip": "9a39dbb9ef8969497367915d04691a93f71a45d2760237746f2e845d20dddbd3",
    "T200_THRUSTER_BR-100545_BR-100228.zip": "73c88f44eb6e89191c5e432d839c7bc3e6407cea87ef5a5c2ad6ece602c07103",
    "SONOPTIX-ECHO-PUBLIC.zip": "89e4265fb82aefb483eb879f5bf77d2a3f0a3158c2a0d468bc32c88a3df63028",
    "LUMEN-LIGHT-R3-PUBLIC.zip": "46d2ece99e14256a165038045b3b1bf1831fea46659175069d05a84696d5721e",
}


def asset_dir():
    default = Path(__file__).resolve().parents[2] / ".subsea-assets"
    return Path(os.environ.get("UUV_SUBSEA_ASSETS", default)).expanduser().resolve()


def fetch(destination):
    """Download the pinned vendor ZIPs, reusing files whose hashes already match."""
    try:
        import pooch
    except ImportError as exc:
        raise ImportError("fetch-cad needs pooch. Install requirements-cad.txt") from exc

    store = pooch.create(path=Path(destination), base_url=CAD_URL,
                         registry={name: "sha256:" + digest for name, digest in SOURCES.items()},
                         retry_if_failed=2)
    return {"files": [store.fetch(name) for name in SOURCES]}


def prepare(source, output):
    """Compile user-supplied vendor ZIPs in a new directory. No network I/O."""
    from .heavy_cad import prepare_heavy
    from .instrument_cad import prepare_instruments
    from .jaw_contact import prepare_contacts
    from .newton_cad import prepare_newton

    files = []
    for name, expected in SOURCES.items():
        path = Path(source) / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unknown CAD archive revision: {name}")
        files.append(path)
    newton, mount, heavy, t200, echo, lumen = files
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    groups = prepare_newton(newton, output / "newton", mount_archive=mount)
    prepare_contacts(output / "newton")
    prepare_heavy(heavy, output / "heavy", t200_archive=t200)
    prepare_instruments(echo, output / "instruments", lumen_archive=lumen)
    report = {"version": 1, "source_sha256": SOURCES, "newton_parts": groups}
    (output / "catalogue.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def verify_assets(config, hardware, precise):
    """Require the registered archive provenance and exact prepared files in use."""
    folder = asset_dir()
    manifest = Path(__file__).resolve().parents[1] / "config" / "station_assets.json"
    expected = json.loads(manifest.read_text())
    try:
        catalogue = json.loads((folder / "catalogue.json").read_text())
        if (not isinstance(catalogue, dict) or catalogue.get("version") != 1
                or catalogue.get("source_sha256") != SOURCES):
            raise ValueError("Unexpected CAD archive revision")
    except (OSError, ValueError) as exc:
        raise ValueError("Missing or invalid CAD archive catalogue") from exc
    groups = set()
    if hardware:
        groups.add("instruments")
        if config.vehicle == "heavy":
            groups.add("heavy")
    if precise or (hardware and config.tool != "none"):
        groups.add("newton")
    for name, digest in expected.items():
        if name != "catalogue.json" and name.split("/")[0] not in groups:
            continue
        try:
            with (folder/name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            raise ValueError(f"Missing prepared asset {name}") from exc
        if digest != actual:
            raise ValueError(f"Prepared asset hash mismatch for {name}")


def resolve(config):
    available = (asset_dir() / "catalogue.json").is_file()
    hardware = config.hardware if config.hardware is not None else config.cad and available
    # Old recordings bind their original, resolved configuration and scene hash.
    legacy = config.assembly_version < 3 or config.mount_layout == 0
    accurate = config.precise_jaws
    if accurate is None:
        accurate = legacy and hardware and config.tool != "none"
    if (hardware or accurate) and not available:
        raise ValueError("Missing vendor CAD. Run prepare-cad or set UUV_SUBSEA_ASSETS.")
    if (hardware or accurate) and not legacy:
        verify_assets(config, hardware, accurate)
    return replace(config, hardware=hardware, precise_jaws=accurate)


def attach(root, base, config):
    folder = asset_dir()
    if config.hardware:
        from .instrument_cad import apply_instruments

        apply_instruments(root, base, folder / "instruments")
        if config.vehicle == "heavy":
            from .heavy_cad import apply_heavy

            apply_heavy(root, base, folder / "heavy", legacy=config.assembly_version == 1)
    if config.tool != "none" and (config.hardware or config.precise_jaws):
        from .newton_cad import apply_newton

        apply_newton(root, base, folder / "newton", config.tool)
        if config.precise_jaws:
            from .jaw_contact import apply_contacts

            apply_contacts(root, base, folder / "newton")
