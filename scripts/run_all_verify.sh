#!/usr/bin/env bash
# Run every verify_*.py in scripts/ and report pass/fail summary.
# Designed to be cheap (no GPU model required for most); the device-consistency
# test does need CUDA.

set -u
cd "$(dirname "$0")/.."

TESTS=(
    "verify_gae.py"
    "verify_batch_consistency.py"
    "verify_pipeline.py"
    "verify_ckpt_roundtrip.py"
    "verify_history_mask.py"
    "verify_model_batch_invariance.py"
    "verify_grad_accum.py"
    "verify_device_consistency.py"   # needs CUDA; auto-skips if not available
)

results=()
for t in "${TESTS[@]}"; do
    echo "================================================================"
    echo "running: $t"
    echo "================================================================"
    if timeout 240 python3 -u "scripts/$t" > "/tmp/$t.log" 2>&1; then
        tail -3 "/tmp/$t.log"
        results+=("$t PASS")
    else
        echo "FAILED — tail of log:"
        tail -15 "/tmp/$t.log"
        results+=("$t FAIL")
    fi
    echo
done

echo "================================================================"
echo "summary"
echo "================================================================"
for r in "${results[@]}"; do echo "  $r"; done
n_fail=$(printf '%s\n' "${results[@]}" | grep -c FAIL || true)
if [ "$n_fail" -gt 0 ]; then
    echo
    echo "$n_fail tests failed."
    exit 1
fi
echo
echo "All ${#TESTS[@]} tests passed."
