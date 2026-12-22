"""ROS client environment checks that run without a ROS installation."""
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SETUP = "/opt/ros/jazzy/setup.bash"
# Record nested source calls instead of loading the real installation. Like the
# real scripts, the stand-in reads a variable that is normally unset.
SCRIPT = """
source() { echo "$1$AMENT_TRACE_SETUP_FILES"; [[ "$1" != /opt/ros/* ]] || ROS_DISTRO=jazzy; }
. ros2/env.bash
[[ $- == *u* ]] && echo nounset=on || echo nounset=off
"""


def source_env(preset, sim_env, flags="-ec"):
    env = {"PATH": os.environ["PATH"], "SIM_ENV": str(sim_env), **preset}
    result = subprocess.run(["bash", flags, SCRIPT], cwd=ROOT, env=env,
                            capture_output=True, text=True, check=True)
    return result.stdout.splitlines()


@pytest.mark.parametrize(
    ("preset", "loads_setup"),
    [
        ({}, True),
        ({"ROS_DISTRO": "jazzy"}, True),
        ({"AMENT_PREFIX_PATH": "/tmp/ws"}, True),
        ({"ROS_DISTRO": "jazzy", "AMENT_PREFIX_PATH": "/opt/ros/jazzy"}, False),
    ],
    ids=["clean-shell", "container-image", "distro-unset", "already-loaded"],
)
def test_setup_is_sourced_unless_ros_is_loaded(preset, loads_setup, tmp_path):
    assert (SETUP in source_env(preset, tmp_path)) is loads_setup


@pytest.mark.parametrize(("flags", "state"), [("-ec", "off"), ("-euc", "on")])
def test_nounset_is_suspended_and_restored(flags, state, tmp_path):
    output = source_env({"ROS_DISTRO": "jazzy"}, tmp_path, flags)
    assert SETUP in output
    assert output[-1] == f"nounset={state}"
