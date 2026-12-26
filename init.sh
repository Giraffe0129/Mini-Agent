#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
  cat <<'EOF'
Usage: bash init.sh [--demo | --mock | --real | --test | --help] [CLI options]
  --demo   Run the scripted two-session demo (default)
  --mock   Chat with the local mock, e.g. --mock --session win1
  --real   Chat using LLM_API_KEY from the environment or .env
  --test   Run offline tests, ignoring .env and LLM_API_KEY
EOF
}

mode=${1:---demo}
if (( $# )); then shift; fi
case "$mode" in
  -h|--help) usage; exit 0 ;;
  --demo|--mock) set -- "$mode" "$@" ;;
  --real|--test) ;;
  *) usage >&2; exit 2 ;;
esac

supports_python() {
  "$@" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1
}

if [[ ! -d .venv ]]; then
  for candidate in python3 python py python3.{14,13,12,11}; do
    launcher=("$candidate")
    if [[ $candidate == py ]]; then launcher+=(-3); fi
    if supports_python "${launcher[@]}"; then
      echo 'Creating .venv ...' >&2
      "${launcher[@]}" -m venv .venv
      break
    fi
  done
fi

python=.venv/bin/python
if [[ -f .venv/Scripts/python.exe ]]; then python=.venv/Scripts/python.exe; fi
if ! supports_python "$python"; then
  echo 'Python 3.11+ with venv is required. Check the interpreter and .venv for this platform.' >&2
  exit 1
fi
export PYTHONUTF8=1
if [[ ! -f .venv/.mini-agent-installed || pyproject.toml -nt .venv/.mini-agent-installed ]]; then
  echo 'Installing project dependencies ...' >&2
  "$python" -m pip install --disable-pip-version-check -q -e .
  touch .venv/.mini-agent-installed
fi

if [[ $mode == --test ]]; then
  # WSL may launch Windows Python without forwarding Bash environment changes.
  exec "$python" -c '
import os
import sys

os.environ.pop("LLM_API_KEY", None)
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
import pytest
sys.exit(pytest.main(["-q", *sys.argv[1:]]))
' "$@"
fi
exec "$python" -m mini_agent.cli "$@"
