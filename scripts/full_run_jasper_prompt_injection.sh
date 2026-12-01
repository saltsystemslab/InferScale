#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/launch.sh
source "${SCRIPT_DIR}/launch.sh"
run_launch "${PROJECT_ROOT}/configs/launch/memory-jasper-prompt-injection.json" "$@"
