#!/bin/bash
# Run after installation and environment activation on the 12 GB card.
set -euo pipefail
: "${CONDA_PREFIX:?activate the mixedprec environment first}"
: "${MIXPREC_ROOT:?activate the mixedprec environment first}"
: "${MIXPREC_GEMMUL8_HOME:?activate the mixedprec environment first}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MIXPREC_CDERI_CACHE_MIB=0
export LD_PRELOAD="$MIXPREC_GEMMUL8_HOME/lib/libgemmul8.so"
export GEMMUL8_NUM_MOD_D_GEMM=0

passed=0
failed=0
for criteria in production tight; do
    for solvent in none smd; do
        tag="12gb_${criteria}_K1b_${solvent}"
        if [[ "$criteria" == tight ]]; then
            export MIXPREC_TIGHT=1
        else
            unset MIXPREC_TIGHT
        fi
        if MIXPREC_TEST_SYSTEMS=K1b MIXPREC_TEST_SOLVENTS="$solvent" \
            MIXPREC_TEST_TAG="$tag" \
            "$CONDA_PREFIX/bin/python" -m unittest discover \
            -s "$MIXPREC_ROOT/tests" -p test_eight.py -v; then
            passed=$((passed+1))
        else
            failed=$((failed+1))
        fi
    done
done

printf 'Summary: %d passed, %d failed (of 4 cases).\n' "$passed" "$failed"
if (( failed > 0 )); then
    exit 1
fi
printf 'All four cases passed; see JSONL for cycle counts, hook verification, '
printf 'and cderi_cache_mib=0 in each record.\n'
