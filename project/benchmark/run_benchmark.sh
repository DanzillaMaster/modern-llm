#!/usr/bin/env bash
# Bash 3-compatible launcher. Dependencies are installed only in a managed venv.
set -u
set -o pipefail

script_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
python_override=""
venv_dir="$script_dir/.venv"
install_deps=0
no_install=0
has_model=0
has_predictions=0
output_dir=""
evaluator_args=()

usage() {
    cat <<'HELP'
Usage: bash run_benchmark.sh --model MODEL [options]
       bash run_benchmark.sh --predictions FILE [options]

Generate answers with Transformers, check them, and print benchmark metrics.
The current working directory is preserved, including relative model paths.
Combined output is saved as OUTPUT/run.log.

Launcher options:
  --python PATH       Use this Python interpreter (Python >= 3.10).
  --venv PATH         Managed environment location (default: SCRIPT_DIR/.venv).
  --install-deps      Set up the managed venv and install requirements again.
  --no-install        Fail with instructions if required dependencies are absent.
  -h, --help          Show this help without creating an environment.

By default an active environment with torch and transformers is preferred,
then the managed environment, then python3.12, python3, or python. If needed,
the launcher creates the managed venv and installs requirements there; it never
installs into the selected global or active environment. --predictions alone
does not require torch or transformers. Recommended Python version: 3.12.

Evaluator options (forwarded unchanged):
  --model PATH        Model checkpoint or Hugging Face model ID.
  --tokenizer PATH    Optional separate tokenizer.
  --predictions FILE  Check existing predictions instead of running a model.
  --data FILE         Dataset (default: the supplied public.jsonl).
  --output DIRECTORY  Results directory; default is a unique SCRIPT_DIR/results/run_*.
  --device NAME       auto, cpu, cuda, or mps (default: auto).
  --batch-size N      Generation batch size (default: 16).
  --max-new-tokens N  --num-beams N  --seed N
  --do-sample         Enable sampling; accepts --temperature, --top-p, --top-k.
  --repetition-penalty VALUE  --dtype NAME  --limit N

Example:
  bash run_benchmark.sh --model './my checkpoint' --device auto --batch-size 16
HELP
}

fail() { printf 'Error: %s\n' "$*" >&2; }
need_value() {
    if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        fail "$1 requires a value"
        exit 2
    fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --python) need_value "$@"; python_override="$2"; shift 2 ;;
        --python=*) python_override="${1#*=}"; [ -n "$python_override" ] || { fail '--python requires a value'; exit 2; }; shift ;;
        --venv) need_value "$@"; venv_dir="$2"; shift 2 ;;
        --venv=*) venv_dir="${1#*=}"; [ -n "$venv_dir" ] || { fail '--venv requires a value'; exit 2; }; shift ;;
        --install-deps) install_deps=1; shift ;;
        --no-install) no_install=1; shift ;;
        --model) need_value "$@"; has_model=1; evaluator_args+=("$1" "$2"); shift 2 ;;
        --model=*) has_model=1; evaluator_args+=("$1"); shift ;;
        --predictions) need_value "$@"; has_predictions=1; evaluator_args+=("$1" "$2"); shift 2 ;;
        --predictions=*) has_predictions=1; evaluator_args+=("$1"); shift ;;
        --output) need_value "$@"; output_dir="$2"; evaluator_args+=("$1" "$2"); shift 2 ;;
        --output=*) output_dir="${1#*=}"; [ -n "$output_dir" ] || { fail '--output requires a value'; exit 2; }; evaluator_args+=("$1"); shift ;;
        *) evaluator_args+=("$1"); shift ;;
    esac
done

if [ "$install_deps" -eq 1 ] && [ "$no_install" -eq 1 ]; then
    fail '--install-deps and --no-install cannot be combined'
    exit 2
fi
if [ "$has_model" -eq "$has_predictions" ]; then
    fail 'Specify exactly one of --model MODEL or --predictions FILE; use --help for usage'
    exit 2
fi
case "$venv_dir" in
    /*) ;;
    *) venv_dir="$PWD/$venv_dir" ;;
esac

if [ -z "$output_dir" ]; then
    mkdir -p -- "$script_dir/results" || exit 1
    output_dir="$(mktemp -d "$script_dir/results/run_$(date '+%Y%m%d_%H%M%S')_XXXXXX")" || exit 1
    evaluator_args+=("--output" "$output_dir")
else
    mkdir -p -- "$output_dir" || exit 1
fi
log_file="$output_dir/run.log"

find_python() {
    command -v "$1" 2>/dev/null
}

python_supported() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1
}

has_dependencies() {
    "$1" -c 'import torch; import transformers' >/dev/null 2>&1
}

run() {
    local python_cmd="" candidate="" active_prefix="" managed_python="$venv_dir/bin/python" setup_status=0
    printf 'Results: %s\nLog: %s\n' "$output_dir" "$log_file"
    if [ -n "$python_override" ]; then
        python_cmd="$(find_python "$python_override")" || {
            fail "Python interpreter not found: $python_override. Install Python 3.12 or pass --python PATH."
            return 2
        }
    else
        for active_prefix in "${VIRTUAL_ENV:-}" "${CONDA_PREFIX:-}"; do
            [ -n "$active_prefix" ] || continue
            candidate="$active_prefix/bin/python"
            if [ -x "$candidate" ] && python_supported "$candidate"; then
                if [ "$has_predictions" -eq 1 ] || has_dependencies "$candidate"; then
                    python_cmd="$candidate"
                    break
                fi
            fi
        done
        if [ -z "$python_cmd" ] && [ -x "$managed_python" ] && python_supported "$managed_python"; then
            python_cmd="$managed_python"
        fi
        if [ -z "$python_cmd" ]; then
            for candidate in python3.12 python3 python; do
                candidate="$(find_python "$candidate")" || continue
                if python_supported "$candidate"; then
                    python_cmd="$candidate"
                    break
                fi
            done
        fi
        if [ -z "$python_cmd" ]; then
            fail 'Python >= 3.10 was not found. Install Python 3.12 or pass --python PATH.'
            return 2
        fi
    fi
    if ! python_supported "$python_cmd"; then
        fail "Python >= 3.10 is required: $python_cmd. Recommended version: 3.12."
        return 2
    fi

    if [ "$install_deps" -eq 1 ] || { [ "$has_model" -eq 1 ] && ! has_dependencies "$python_cmd"; }; then
        if [ "$no_install" -eq 1 ]; then
            fail "torch and transformers are missing from $python_cmd. Run without --no-install to create $venv_dir, or use --python with an environment containing requirements.txt."
            return 2
        fi
        if [ ! -x "$managed_python" ]; then
            printf 'Creating managed environment: %s\n' "$venv_dir"
            "$python_cmd" -m venv "$venv_dir" || {
                setup_status=$?
                fail "Could not create $venv_dir. Install Python's venv support or choose a writable --venv PATH."
                return "$setup_status"
            }
        fi
        if ! python_supported "$managed_python"; then
            fail "Managed environment requires Python >= 3.10: $managed_python. Choose a new --venv PATH."
            return 2
        fi
        printf 'Installing dependencies into managed environment: %s\n' "$venv_dir"
        PIP_DISABLE_PIP_VERSION_CHECK=1 "$managed_python" -m pip install -r "$script_dir/requirements.txt" || {
            setup_status=$?
            fail 'Dependency installation failed; see the pip output above. Retry with --install-deps.'
            return "$setup_status"
        }
        python_cmd="$managed_python"
        if ! has_dependencies "$python_cmd"; then
            fail "torch and transformers still cannot be imported from $python_cmd after installation."
            return 2
        fi
    fi
    printf 'Python: %s\n' "$python_cmd"
    exec "$python_cmd" "$script_dir/evaluate.py" "${evaluator_args[@]}"
}

run 2>&1 | tee "$log_file"
pipeline_status=("${PIPESTATUS[@]}")
if [ "${pipeline_status[0]}" -ne 0 ]; then
    printf 'Benchmark failed (exit %s). Log: %s\n' "${pipeline_status[0]}" "$log_file" | tee -a "$log_file" >&2
    exit "${pipeline_status[0]}"
fi
exit "${pipeline_status[1]}"
