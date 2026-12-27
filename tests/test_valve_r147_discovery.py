"""Package discovery and command help must work with the standard library alone."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class DiscoveryTests(unittest.TestCase):
    def test_without_simulator(self):
        root = Path(__file__).resolve().parents[1]
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}

        def run(*args):
            return subprocess.run([sys.executable, "-B", "-S", *args], cwd=root, env=env,
                                  check=True, capture_output=True, text=True).stdout

        run("-c", """
import sys
import tools.standard_valve_r147 as package
import tools.standard_valve_r147.__main__
assert not hasattr(package, "load_tests")
assert not {"warp", "newton", "mujoco", "numpy"}.intersection(sys.modules)
""")
        help_text = run("-m", "tools.standard_valve_r147", "--help")
        self.assertIn("rollout", help_text)
        self.assertIn("train", help_text)
        self.assertIn("--precision", help_text)
