#!/usr/bin/env bash
# TurboQuant Cross-Platform Validation Runner
# Tested on: DGX Spark GB10 (CUDA 13.0) and Mac Studio M4 Max (MPS)
# Usage: bash run_validation.sh

set -e

PLATFORM="unknown"
DEVICE="cpu"

# ── Detect platform ──────────────────────────────────────
if [[ "$(uname)" == "Darwin" ]]; then
    PLATFORM="macos"
    echo "Platform: macOS ($(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon'))"
    RAM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
    echo "RAM: ${RAM_GB} GB unified memory"
elif [[ -f /proc/device-tree/model ]]; then
    PLATFORM="jetson"
    echo "Platform: $(cat /proc/device-tree/model)"
    RAM_GB=$(( $(grep MemTotal /proc/meminfo | awk '{print $2}') / 1024 / 1024 ))
    echo "RAM: ${RAM_GB} GB"
else
    PLATFORM="linux"
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "No GPU")
    echo "Platform: Linux — GPU: ${GPU}"
    RAM_GB=$(( $(grep MemTotal /proc/meminfo | awk '{print $2}') / 1024 / 1024 ))
    echo "RAM: ${RAM_GB} GB"
fi

echo "─────────────────────────────────────────"

# ── Check Python + venv ───────────────────────────────────
if [[ -z "${VIRTUAL_ENV}" ]]; then
    if [[ ! -d ".venv" ]]; then
        echo "Creating virtual environment..."
        python3 -m venv .venv
    fi
    echo "Activating virtual environment..."
    source .venv/bin/activate
fi

# ── Install dependencies ──────────────────────────────────
echo "Installing dependencies..."
pip install -q torch numpy scipy

# Install turboquant if not already installed
if ! python3 -c "import turboquant" 2>/dev/null; then
    if [[ -d "../turboquant" ]]; then
        pip install -q -e ../turboquant
    else
        echo "ERROR: turboquant package not found."
        echo "Clone it first: git clone https://github.com/0xSero/turboquant ../turboquant"
        exit 1
    fi
fi

echo "─────────────────────────────────────────"

# ── Run tests ─────────────────────────────────────────────
RESULTS_FILE="results/results_${PLATFORM}_$(date +%Y%m%d_%H%M%S).json"
echo "Running validation suite..."
echo "Results will be saved to: ${RESULTS_FILE}"
echo ""

python3 scripts/validate_all.py --platform "$PLATFORM" --output "$RESULTS_FILE"

echo ""
echo "─────────────────────────────────────────"
echo "Generating charts..."
python3 scripts/generate_charts.py --input "$RESULTS_FILE"
echo "Done. Check results/ and charts/ directories."
