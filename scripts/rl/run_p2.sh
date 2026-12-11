#!/usr/bin/env bash
# Run inside a dedicated WSL/Linux clone. No credential in argv or logs.
set -euo pipefail
cd "$(dirname "$0")/../.."
work="lexgym_runs/grammar-p2"
if [[ -e "$work" ]]; then
    echo "Existing run directory $work. Inspect its checkpoints before restarting." >&2
    exit 1
fi
git lfs pull --include=data/rl_training_rules/all_rl_rules.json
python3 -m venv .venv-p2
py=.venv-p2/bin/python
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
"$py" -m pip install -r requirements-tinker.txt python-dotenv pyarrow==26.0.1 socksio
if [[ ! -f data/inflection_v1/test_inflection_v1.jsonl ]]; then
    "$py" -m lexgym.restore
    "$py" -m lexgym.freeze
fi
if [[ -z "${TINKER_API_KEY:-}" ]]; then
    read -rs -p 'Tinker key (hidden): ' TINKER_API_KEY
    echo
    export TINKER_API_KEY
fi
"$py" -m lexgym.p2 --work "$work" --execute
