#!/usr/bin/env bash
# Existing shell commands share the Python implementation and its defaults.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec python -B prism.py "$@"
