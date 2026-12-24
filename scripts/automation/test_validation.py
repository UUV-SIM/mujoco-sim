"""Check selected files with the same parsers as the repository checks."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from validation import Checks
from workspace import PYTHON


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
