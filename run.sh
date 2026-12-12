#!/usr/bin/env bash
# Reproduce the results of "Repairing QServe's Four-Bit KV Cache" (MIT 6.5940, Group 24).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${QSERVE_VENV:-$REPO/.venv}"
PINS=(numpy==2.3.5 tokenizers==0.15.2 matplotlib==3.9.4)
FOLLOWUPS="cutoff-and-prefill load-and-piece-size piece-size-under-load"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE

usage() {
  cat <<EOF
Usage: ./run.sh [cpu [OUTDIR]]
       ./run.sh gpu [--check] [--output ZIP]
       ./run.sh gpu-followup NAME [--check] [--output ZIP]

  cpu (default)  Regenerate every table, both figures and the follow-up summaries from the
                 raw GPU outputs in results/ on CPU, compare them with the committed copies
                 and print the headline numbers. Exits non-zero on any difference.
                 Output: OUTDIR (default out/reproduced). Creates .venv with numpy 2.3.5,
                 tokenizers 0.15.2 and matplotlib 3.9.4 (uses uv if installed, otherwise
                 Python 3.12 or 3.13 and pip; 3.11 rounds float sums differently).
  gpu            Rerun the cache-fix experiment (key-field captures and 4 x 48 GSM8K
                 replies) on one Modal L40S and print its summary.json.
  gpu-followup   Rerun one scheduling follow-up on Modal L40S GPUs and print its summary.
                 NAME: ${FOLLOWUPS// /, }.
  --check        Stage the inputs and build the Modal request without contacting Modal.
                 No Modal account is needed.

GPU modes run on your Modal account and are billed to it. They need the Modal client in
Python 3.10-3.13 ("pip install modal", then "modal setup"). The launcher looks for it in
\$QSERVE_PYTHON, .venv and python3. Result ZIPs go to out/gpu/ unless --output is given.
EOF
}

die() { echo "run.sh: $*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

python_in_range() {  # python_in_range PYTHON MINOR_MIN MINOR_MAX
  "$1" -c "import sys; sys.exit(not (3, $2) <= sys.version_info[:2] <= (3, $3))" 2>/dev/null
}

pins_installed() {
  "$VENV/bin/python" - "${PINS[@]}" <<'EOF' 2>/dev/null
import sys
from importlib.metadata import version
sys.exit(any(version(name) != wanted for name, wanted in (pin.split("==") for pin in sys.argv[1:])))
EOF
}

setup_venv() {
  if [ ! -x "$VENV/bin/python" ]; then
    echo "Creating $VENV ..."
    if have uv; then
      uv venv --quiet --python 3.12 "$VENV" || die "uv could not create $VENV with Python 3.12."
    else
      local candidate python=""
      for candidate in python3.12 python3.13 python3; do
        if have "$candidate" && python_in_range "$candidate" 12 13; then python="$candidate"; break; fi
      done
      [ -n "$python" ] || die "Need Python 3.12 or 3.13, or uv (https://docs.astral.sh/uv/)."
      "$python" -m venv "$VENV" || die "Could not create $VENV."
    fi
  fi
  python_in_range "$VENV/bin/python" 12 13 ||
    die "$VENV does not use Python 3.12 or 3.13. Remove it or set QSERVE_VENV to another path."
  if ! pins_installed; then
    echo "Installing ${PINS[*]} into $VENV ..."
    if have uv; then
      uv pip install --quiet --python "$VENV/bin/python" "${PINS[@]}"
    else
      "$VENV/bin/python" -m pip --version >/dev/null 2>&1 || "$VENV/bin/python" -m ensurepip --upgrade >/dev/null
      "$VENV/bin/python" -m pip install --quiet --disable-pip-version-check "${PINS[@]}"
    fi
    pins_installed || die "Could not install ${PINS[*]} into $VENV."
  fi
}

modal_python() {
  local candidate
  for candidate in "${QSERVE_PYTHON:-}" "$VENV/bin/python" python3; do
    [ -n "$candidate" ] && { have "$candidate" || [ -x "$candidate" ]; } || continue
    if python_in_range "$candidate" 10 13 && "$candidate" -c "import modal" 2>/dev/null; then
      echo "$candidate"; return 0
    fi
  done
  return 1
}

run_gpu() {  # run_gpu LABEL LAUNCHER [launcher options]
  local label="$1" launcher="$2" python arg check=0 output="" previous=""
  shift 2
  for arg in "$@"; do
    case "$arg" in
      --check) check=1 ;;
      --output=*) output="${arg#--output=}" ;;
    esac
    [ "$previous" = "--output" ] && output="$arg"
    previous="$arg"
  done
  python="$(modal_python)" || die "The Modal client was not found in Python 3.10-3.13.
Install it with \"pip install modal\" (or set QSERVE_PYTHON to an interpreter that has it),
then run \"modal setup\" to sign in. --check needs the client but no account."
  if [ "$check" -eq 0 ]; then
    if [ -z "${MODAL_TOKEN_ID:-}" ] && [ ! -f "${MODAL_CONFIG_PATH:-$HOME/.modal.toml}" ]; then
      die "No Modal credentials found. Run \"modal setup\" (or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET)."
    fi
    if [ -z "$output" ]; then
      mkdir -p "$REPO/out/gpu"
      output="$REPO/out/gpu/$label-$(date -u +%Y%m%dT%H%M%SZ).zip"
      set -- "$@" --output "$output"
    fi
  fi
  echo "Using $("$python" -c 'import sys, modal; print(sys.executable, "with Modal", modal.__version__)')"
  "$python" "$launcher" "$@"
  LAST_OUTPUT="$output"
  GPU_PYTHON="$python"
  return 0
}

mode="${1:-cpu}"
case "$mode" in
  -h|--help|help)
    usage ;;
  cpu|*/*)
    [ "$mode" = cpu ] && [ $# -gt 0 ] && shift
    [ $# -le 1 ] || die "cpu takes at most one argument, the output directory. See ./run.sh --help."
    setup_venv
    exec "$VENV/bin/python" "$REPO/code/reproduce.py" "${1:-$REPO/out/reproduced}" ;;
  gpu)
    shift
    run_gpu cache-fix "$REPO/code/qserve_modal_verify.py" "$@" ;;
  gpu-followup)
    shift
    name="${1:-}"
    case " $FOLLOWUPS " in
      *" $name "*) [ -n "$name" ] ;;
      *) false ;;
    esac || die "Name a follow-up: ${FOLLOWUPS// /, }."
    shift
    run_gpu "$name" "$REPO/code/followups/$name/launch.py" "$@"
    if [ -n "$LAST_OUTPUT" ]; then
      echo "Summary of $LAST_OUTPUT:"
      case "$name" in
        cutoff-and-prefill) "$GPU_PYTHON" "$REPO/code/followups/$name/verify_results.py" "$LAST_OUTPUT" ;;
        *) "$GPU_PYTHON" "$REPO/code/followups/$name/summarize.py" "$LAST_OUTPUT" ;;
      esac
    fi ;;
  *)
    die "Unknown mode \"$mode\". See ./run.sh --help (to choose an output directory: ./run.sh cpu DIR)." ;;
esac
