"""Tests for the sourced Bash logger in shell/logger.sh."""

import os
import re
import subprocess
from pathlib import Path

import pytest

LOGGER = Path(__file__).resolve().parents[1] / "shell" / "logger.sh"
SCRIPT = """
set -euo pipefail
source "$1"
source "$1"
log_info "info message"
log_warning "warning message"
log_error "error message"
log_debug "debug message"
# The source guard must keep a caller's redefinition when sourced again.
log_info() { echo "kept"; }
source "$1"
[[ "$(log_info)" == kept ]]
"""
STAMP = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"


def assert_lines(output, expected):
    lines = output.splitlines()
    assert len(lines) == len(expected), output
    for line, (level, message) in zip(lines, expected):
        assert re.fullmatch(rf"\[{level}\] {STAMP} - {message}", line), line


@pytest.mark.parametrize("debug", [None, "false", "true"])
def test_logger_format_streams_and_debug_gate(debug):
    env = {key: value for key, value in os.environ.items() if key != "DEBUG"}
    env.pop("_LOGGER_SOURCED", None)
    if debug is not None:
        env["DEBUG"] = debug

    result = subprocess.run(
        ["bash", "-c", SCRIPT, "bash", str(LOGGER)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    stdout = [("INFO", "info message"), ("WARN", "warning message")]
    if debug == "true":
        stdout.append(("DEBUG", "debug message"))
    assert_lines(result.stdout, stdout)
    assert_lines(result.stderr, [("ERROR", "error message")])
