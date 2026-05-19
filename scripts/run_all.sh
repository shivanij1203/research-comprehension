#!/usr/bin/env bash
# End-to-end pipeline runner for the FER research comprehension system.
#
# Runs from a clean clone:
#   1. Topic feasibility check (free)
#   2. Refine corpus to strict-FER (free)
#   3. Build manifest + download PDFs + recover failures (free)
#   4. Validate PDFs and trim to top 100 (free)
#   5. Run per-paper extraction (paid, ~$3)
#   6. Build indexes: FAISS + citation graph + field_canon (free)
#   7. Run end-to-end eval (paid, ~$1)
#
# Cache layer ensures re-runs are cheap. First run takes ~60-90 minutes
# end-to-end; subsequent runs are cache-served and finish in minutes.

set -euo pipefail
cd "$(dirname "$0")/.."

# Ensure thread limits to avoid PyTorch crashes on macOS
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# Verify env
if [ ! -f .env ]; then
    echo "ERROR: .env file missing. Copy .env.example to .env and add ANTHROPIC_API_KEY."
    exit 1
fi
# shellcheck disable=SC1091
source .env
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    echo "ERROR: ANTHROPIC_API_KEY not set in .env"
    exit 1
fi

echo "=========================================================="
echo "STEP 1/7: Topic feasibility check"
echo "=========================================================="
python3 scripts/feasibility_check.py

echo "=========================================================="
echo "STEP 2/7: Refine to strict-FER candidate pool"
echo "=========================================================="
python3 scripts/refine_corpus.py

echo "=========================================================="
echo "STEP 3a/7: Build manifest"
echo "=========================================================="
python3 scripts/build_manifest.py

echo "=========================================================="
echo "STEP 3b/7: Download PDFs (resumable)"
echo "=========================================================="
python3 scripts/download_pdfs.py || true   # OK if some fail

echo "=========================================================="
echo "STEP 3c/7: Recover failed PDFs (Unpaywall + arXiv title)"
echo "=========================================================="
python3 scripts/recover_with_validation.py || true

echo "=========================================================="
echo "STEP 4/7: Validate PDFs against expected titles"
echo "=========================================================="
python3 scripts/validate_pdfs.py

echo "=========================================================="
echo "STEP 5/7: Run extraction (self-consistency, two prompts per paper)"
echo "=========================================================="
python3 scripts/extract_facts.py

echo "=========================================================="
echo "STEP 6/7: Build indexes (FAISS + citation graph + field_canon)"
echo "=========================================================="
python3 scripts/build_indexes.py

echo "=========================================================="
echo "STEP 7/7: Build evaluation set + run eval"
echo "=========================================================="
python3 scripts/build_eval_set.py
python3 scripts/run_eval.py --budget default

echo "=========================================================="
echo "DONE. Final status:"
echo "=========================================================="
python3 scripts/status.py
