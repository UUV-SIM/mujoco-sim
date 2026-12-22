"""ROS client environment checks that run without a ROS installation."""
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SETUP = "/opt/ros/jazzy/setup.bash"
# Record nested source calls instead of loading the real installation.
SCRIPT = """
source() { echo "$1"; [[ "$1" != /opt/ros/* ]] || ROS_DISTRO=jazzy; }
. ros2/env.bash
"""


@pytest.mark.parametrize(
    ("preset", "loads_setup"),
    [
        ({}, True),
        ({"ROS_DISTRO": "jazzy"}, True),
        ({"ROS_DISTRO": "jazzy", "AMENT_PREFIX_PATH": "/opt/ros/jazzy"}, False),
    ],
    ids=["clean-shell", "container-image", "already-loaded"],
)
def test_setup_is_sourced_unless_ros_is_loaded(preset, loads_setup, tmp_path):
    env = {"PATH": os.environ["PATH"], "SIM_ENV": str(tmp_path), **preset}
    result = subprocess.run(["bash", "-ec", SCRIPT], cwd=ROOT, env=env,
                            capture_output=True, text=True, check=True)
    assert (SETUP in result.stdout.splitlines()) is loads_setup
