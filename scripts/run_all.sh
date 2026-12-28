#!/usr/bin/env bash
# Run the main comparison for one model. Extra options go to run_eval.py, e.g.
#     bash scripts/run_all.sh Qwen/Qwen2.5-1.5B --contexts 2048 8192
# Set PYTHON to choose the interpreter, e.g. PYTHON="uv run python".

model=${1:?usage: run_all.sh MODEL [run_eval.py options]}
shift
failed=0

run() {
    echo "=== $*"
    # One failing method must not stop the others.
    ${PYTHON:-python} scripts/run_eval.py --model "$model" "$@" || failed=1
}

run "$@"
run --method kivi-orig --bits 4 2 "$@"
run --method kivi-orig --bits 4 --value-bits 2 "$@"
run --method kivi-orig --bits 2 --remove-bias "$@"
run --method turbo --bits 4 --value-bits 2 "$@"
run --method turbo --bits 4 --value-bits 2 --remove-bias "$@"
run --method turbo --bits 4 3 --value-bits 2 --outliers 8 "$@"
run --method turbo --bits 4 3 --value-bits 2 --outliers 8 --remove-bias "$@"

exit $failed
