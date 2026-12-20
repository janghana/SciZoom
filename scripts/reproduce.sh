#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
: "${SCIZOOM_ROOT:?export SCIZOOM_ROOT to the directory holding scizoom_text_clean.jsonl}"
export PYTHONPATH="$ROOT/analysis:${PYTHONPATH:-}"
PY="${PY:-python}"
PYDIR="$(dirname "$(command -v "$PY")")"
export LD_LIBRARY_PATH="$(dirname "$PYDIR")/lib:${LD_LIBRARY_PATH:-}"

SECTIONS="s3_benchmark s4_main_results s4_validation s4_linguistic s4_coherence s4_era response"

usage() {
    echo "usage: reproduce.sh <section>|all"
    echo "sections: $SECTIONS"
    echo
    echo "Re-runs the CPU aggregation steps of a section from intermediates already on"
    echo "disk. The GPU stages are listed by 'reproduce.sh <section> --show-gpu' and are"
    echo "not run here; each costs tens of minutes to hours."
    exit 1
}

run() { echo "[run] ${*#$ROOT/}"; "$PY" "$@"; }

gpu_stages() {
    case "$1" in
    s3_benchmark) echo "none" ;;
    s4_main_results) echo "s4_results/generation/generate.py --model M --condition C --ids-file $SPLIT --out G.jsonl
    # 8xB200, ~40 min per system per condition; add --limit 5 for a smoke run
s4_results/generation/score_generations.py        # BERTScore on GPU" ;;
    s4_validation) echo "s4_validation/coverage/generate.py --mask-mode document   # 1xB200, ~50 min per arm
s4_validation/coverage/score.py --arm arm2                # MiniCheck and DeBERTa" ;;
    s4_linguistic) echo "none" ;;
    s4_coherence) echo "s4_findings/coherence/hierarchy.py                 # 1xB200, ~35 min
s4_findings/coherence/entailment_crosslevel.py     # DeBERTa cross-level entailment" ;;
    s4_era) echo "none" ;;
    response) echo "s4_findings/response/bodies.py                     # 8xB200, ~90 min, four conditions
s4_findings/response/crosslevel.py --gen G.jsonl --out X.csv --cases-out C.csv   # ~25 min" ;;
    esac
}

cpu_steps() {
    case "$1" in
    s3_benchmark) echo "s3_benchmark/length/body_length.py s3_benchmark/length/body_length_validate.py" ;;
    s4_main_results) echo "s4_results/aggregate/fair_comparison.py s4_results/aggregate/fair_comparison_from_existing.py s4_results/aggregate/provenance.py" ;;
    s4_validation) echo "s4_validation/audit/agreement.py s4_validation/coverage/aggregate.py:--arm:document s4_validation/controls/baseline_aggregate.py" ;;
    s4_linguistic) echo "s4_findings/linguistic/linguistic.py s4_findings/linguistic/trigram_splithalf.py s4_findings/linguistic/linguistic_extra.py s4_findings/linguistic/style_regression.py" ;;
    s4_coherence) echo "s4_findings/coherence/hierarchy_aggregate.py s4_findings/coherence/retrieval.py" ;;
    s4_era) echo "s4_findings/era/era.py" ;;
    response) echo "s4_findings/response/aggregate.py" ;;
    esac
}

one_section() {
    local sec="$1"
    echo "=== $sec"
    for step in $(cpu_steps "$sec"); do
        local script="${step%%:*}"
        local args="${step#$script}"
        args="${args//:/ }"
        run "$ROOT/analysis/$script" $args
    done
}

[ $# -ge 1 ] || usage
case "$1" in
    all) for s in $SECTIONS; do one_section "$s"; done ;;
    -h|--help) usage ;;
    *)
        found=0
        for s in $SECTIONS; do [ "$s" = "$1" ] && found=1; done
        [ $found -eq 1 ] || usage
        if [ "${2:-}" = "--show-gpu" ]; then gpu_stages "$1"; exit 0; fi
        one_section "$1" ;;
esac
echo "=== done"
