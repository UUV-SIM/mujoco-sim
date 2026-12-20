"""Stop a numerically failed step before an automatic reset reaches the controller."""

from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np


def solver_contacts(driver, data):
    """Return the last solver contact count before refreshing the query scene."""
    if getattr(driver, "resident_cuda", False):
        return int(driver.plant.frame.status[3])
    if getattr(driver, "host_cuda", False):
        return driver.contact_count
    return int(getattr(driver, "contact_data", data).ncon)


def record_contacts(driver, data, counts):
    contacts = solver_contacts(driver, data)
    counts["steps"] = counts.get("steps", 0) + 1
    if contacts:
        counts["contact_steps"] = counts.get("contact_steps", 0) + 1
        counts["max_contacts"] = max(counts.get("max_contacts", 0), contacts)


def step_with_reset_guard(driver, model, data, counts=None) -> None:
    """Advance physics, saving the preceding state if MuJoCo resets or diverges."""
    if not getattr(driver, "newton_mujoco", False):
        raise ValueError("Integration requires a Newton SolverMuJoCo adapter")
    previous_time = float(data.time)
    timestep = float(model.opt.timestep)
    # Save a compact state, not the mesh/model or the full contact workspace.
    previous = {
        name: getattr(data, name).copy()
        for name in (
            "qpos",
            "qvel",
            "qacc",
            "qacc_warmstart",
            "ctrl",
            "eq_active",
            "xfrc_applied",
            "qfrc_applied",
        )
    }
    warning = driver.mjtWarning
    warning_ids = (warning.mjWARN_BADQPOS, warning.mjWARN_BADQVEL, warning.mjWARN_BADQACC)
    # SolverMuJoCo owns its warning counters, separate from the display model.
    warnings = getattr(driver, "warning_data", data).warning
    old_counts = [int(warnings[i].number) for i in warning_ids]
    failure = None
    try:
        driver.mj_step(model, data)
    except RuntimeError as exc:
        failure = exc
    elapsed = float(data.time) - previous_time
    single_step = elapsed > 0 and math.isclose(elapsed, timestep, rel_tol=0., abs_tol=1.e-9)
    failed = failure is not None or not single_step or any(
        int(warnings[i].number) > old for i, old in zip(warning_ids, old_counts)
    )
    failed |= not (math.isfinite(data.time) and _finite(data.qpos) and _finite(data.qvel) and _finite(data.qacc))
    if not failed:
        if counts is not None:
            record_contacts(driver, data, counts)
        return
    folder = Path(__file__).resolve().parents[2] / "generated" / "physics_failures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f") + ".npz")
    np.savez_compressed(
        path,
        time=previous_time,
        timestep=timestep,
        integrator=int(model.opt.integrator),
        dof_armature=np.array(model.dof_armature),
        dof_damping=np.array(model.dof_damping),
        dof_joint_names=np.asarray([model.joint(int(j)).name for j in model.dof_jntid]),
        **previous
    )
    raise RuntimeError(
        f"Physics instability at {previous_time:.6f} s; stopped instead of continuing "
        f"after an automatic reset. Previous state: {path}"
    ) from failure


def _finite(vector):
    # Free-root vehicle vectors have only 12 or 13 entries.
    if vector.size <= 16:
        return all(map(math.isfinite, vector.tolist()))
    return np.isfinite(vector).all()
