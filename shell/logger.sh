#!/usr/bin/env bash

# Purpose: Provide logging functions with timestamps
# Generated: 2026-12-21
# Usage: source "${SCRIPT_DIR}/../shell/logger.sh"
#
# Format: [LEVEL] YYYY-MM-DD HH:MM:SS - MESSAGE
# ERROR goes to stderr; INFO, WARN and DEBUG go to stdout.
# DEBUG is printed only when DEBUG=true.

# Guard against multiple sourcing.
[[ -n "${_LOGGER_SOURCED:-}" ]] && return
readonly _LOGGER_SOURCED=1

log_info() {
  echo "[INFO] $(date +'%Y-%m-%d %H:%M:%S') - $1"
}

log_warning() {
  echo "[WARN] $(date +'%Y-%m-%d %H:%M:%S') - $1"
}

log_error() {
  echo "[ERROR] $(date +'%Y-%m-%d %H:%M:%S') - $1" >&2
}

log_debug() {
  if [[ "${DEBUG:-false}" == "true" ]]; then
    echo "[DEBUG] $(date +'%Y-%m-%d %H:%M:%S') - $1"
  fi
}
