#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python prechecks/check_classical_inputs.py
python prechecks/check_eightfold_scope.py
python prechecks/verify_matching_conditions.py
python prechecks/verify_resummed_limits.py
python numerical/run_lane2.py
python scan/run_all.py
