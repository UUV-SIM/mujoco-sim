"""Check selected files with the same parsers as the repository checks."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import agent
from validation import Checks
from workspace import PYTHON, ROOT


class SelectedFiles(unittest.TestCase):
    @unittest.skipUnless(PYTHON.is_file(), "The YAML check runs in the simulator environment")
    def test_yaml_files_may_hold_several_documents(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            (root / "lock.yaml").write_text("a: 1\n---\nb: 2\n")
            Checks("check", {}).selected(["lock.yaml"], root=root, quick=True)
            (root / "lock.yaml").write_text("a: 1\n---\nb: [\n")
            with self.assertRaises(RuntimeError):
                Checks("check", {}).selected(["lock.yaml"], root=root, quick=True)


class Syntax(unittest.TestCase):
    def check(self, name, valid, broken):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            (root / name).write_text(valid)
            Checks("review", {}).syntax([name], root)
            (root / name).write_text(broken)
            with self.assertRaises(RuntimeError):
                Checks("review", {}).syntax([name], root)

    def test_shell_syntax(self):
        self.check("run.sh", "if true; then :; fi\n", "if true; then\n")

    @unittest.skipUnless(PYTHON.is_file(), "The YAML check runs in the simulator environment")
    def test_yaml_syntax(self):
        self.check("ci.yml", "a: [1]\n", "a: [\n")

    def test_review_checks_syntax(self):
        checks = Checks("review", {}, dry=True)
        with mock.patch("agent.paths_from_request", return_value=(["run.sh"], "HEAD")), \
                mock.patch("agent.review"), mock.patch.object(checks, "syntax") as syntax:
            agent.execute("review", checks)
        syntax.assert_called_once_with(["run.sh"], ROOT)


class Environment(unittest.TestCase):
    def check(self, uv):
        checks = Checks("setup", {}, dry=True)
        with mock.patch("validation.shutil.which", return_value=uv), \
                contextlib.redirect_stdout(io.StringIO()):
            checks.environment(ROOT)
        return [c["argv"] for c in checks.record["commands"]], checks.record["skipped"]

    def test_uv_checks_the_installed_packages(self):
        commands, skipped = self.check("/usr/bin/uv")
        self.assertEqual(commands[0], ["uv", "pip", "check", "--python", str(PYTHON)])
        self.assertEqual(skipped, [])

    def test_missing_uv_is_reported_as_skipped(self):
        commands, skipped = self.check(None)
        self.assertFalse(any("uv" == argv[0] for argv in commands))
        self.assertEqual(len(skipped), 1)
        self.assertIn("uv is unavailable", skipped[0])
