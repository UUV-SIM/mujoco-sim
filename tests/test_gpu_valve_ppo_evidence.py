"""Adverse seed manifests and deterministic validation-only selection."""
from copy import deepcopy

import pytest

pytest.importorskip("warp")

from tools.standard_valve_gpu import evidence
from tools.standard_valve_gpu.experiment import evaluate_policies


def manifest():
    return {
        "runs": {
            "smoke": {"worlds": 1, "optimizer": [410000000, 410000001, 410000002],
                      "seeds": [410000003]},
            "main": {"worlds": 2, "optimizer": [420000000, 420000001, 420000002],
                     "seeds": [420000003, 420000004]},
        },
        "validation": [620000000],
        "held_out": list(range(630000000, 630000032)),
    }


def test_allocation():
    plan = manifest()
    evidence.validate_manifest(plan)
    for bad in (-1, True, 610000000.5, 610000000., "610000000"):
        for split in ("validation", "held_out", "optimizer", "seeds"):
            altered = deepcopy(plan)
            group = altered if split in altered else altered["runs"]["main"]
            group[split][0] = bad
            with pytest.raises(ValueError, match="integer"):
                evidence.validate_manifest(altered)
    for seed in (410000002, 410000003, 420000001, 420000004, 620000000, 630000002):
        altered = deepcopy(plan)
        altered["runs"]["main"]["seeds"][0] = seed
        with pytest.raises(ValueError, match="overlapping"):
            evidence.validate_manifest(altered)


def test_selection(tmp_path):
    from types import SimpleNamespace

    run = tmp_path / "main"
    run.mkdir()
    spec = tmp_path / "manifest.json"
    evidence.write(spec, manifest())
    policies = [{"update": i} for i in range(6)]
    entries = []
    for policy in policies:
        evidence.write(run / "policies.jsonl", policy, append=True)
    for i, (wins, unsafe, reward) in enumerate(((0, 0, 10), (1, 1, 9), (1, 0, 1),
                                               (1, 0, 2), (1, 0, 2)), 1):
        row = dict(update=i, policy=policies[i], success=wins, unsafe=unsafe, mean_return=reward)
        evidence.write(tmp_path / "updates.jsonl", row, append=True)
        entries.append(row)
    evidence.freeze(tmp_path, run, entries, spec, "test")
    frozen = tmp_path / "frozen.json"
    args = SimpleNamespace(mode="held_out", freeze=frozen, freeze_sha=evidence.digest(frozen),
                           identity="test", manifest=spec)
    assert evaluate_policies(args, run, policies)[-1] == ("frozen", policies[4])
    with frozen.open("a") as file:
        file.write(" ")
    with pytest.raises(ValueError, match="pinned"):
        evaluate_policies(args, run, policies)
