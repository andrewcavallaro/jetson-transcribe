#!/usr/bin/env bash
# ============================================================================
# 02_healthcheck.sh — Verify the JetPack 7 Whisper installation
# ============================================================================
# Usage:  bash 02_healthcheck.sh
# Exit:   0 = all checks passed,  1 = one or more failed
# ============================================================================

set -uo pipefail

G='\033[0;32m'; Y='\033[1;33m'; R='\033[0;31m'; C='\033[0;36m'; NC='\033[0m'
PASS=0; FAIL=0

check() {
    local label="$1"; shift
    if "$@" &>/dev/null; then
        echo -e "  ${G}✓${NC}  $label"
        PASS=$((PASS + 1))
    else
        echo -e "  ${R}✗${NC}  $label"
        FAIL=$((FAIL + 1))
    fi
}

# Self-contained: the folder holding this script is the install.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/venv"
VENV_PY="$VENV_DIR/bin/python3"

echo ""
echo -e "${C}  Whisper-Jetson health check  (JetPack 7.x)${NC}"
echo -e "${C}  ═══════════════════════════════════════════${NC}"

# ── Platform ────────────────────────────────────────────────────────────────
echo ""
echo -e "${C}  Platform${NC}"
check "Architecture is aarch64"        test "$(uname -m)" = "aarch64"
check "JetPack 7 (L4T R39)"            bash -c '
    grep -qE "R39" /etc/nv_tegra_release 2>/dev/null ||
    [[ "$(dpkg-query -W -f="\${Version}" nvidia-jetpack 2>/dev/null | cut -d. -f1)" == "7" ]]'
check "Python 3.12"                    bash -c '
    [[ "$(python3 -c "import sys;print(f\"{sys.version_info.major}.{sys.version_info.minor}\")")" == "3.12" ]]'
check "ffmpeg installed"               command -v ffmpeg
check "ffprobe installed"              command -v ffprobe
check "sox installed"                  command -v sox

# ── CUDA — same discovery order as 01_setup.sh ─────────────────────────────
echo ""
echo -e "${C}  CUDA${NC}"
CUDA_HOME=""
for candidate in /usr/local/cuda-13.2 /usr/local/cuda-13.1 /usr/local/cuda-13.0 /usr/local/cuda; do
    if [[ -x "$candidate/bin/nvcc" ]]; then
        ver=$("$candidate/bin/nvcc" --version 2>/dev/null | grep -oP 'release \K[0-9]+' || echo "")
        if [[ "$ver" == "13" ]]; then
            CUDA_HOME="$candidate"
            break
        fi
    fi
done

if [[ -n "$CUDA_HOME" ]]; then
    export CUDA_HOME
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

check "CUDA 13.x found"                test -n "$CUDA_HOME"
check "nvcc executable"                command -v nvcc
if command -v nvcc &>/dev/null; then
    echo -e "       $CUDA_HOME  (release $(nvcc --version | grep -oP 'release \K[0-9.]+'))"
fi

# ── cu132 runtime prerequisites ────────────────────────────────────────────
echo ""
echo -e "${C}  cu132 runtime libraries${NC}"
check "NVPL present"                   bash -c '
    ldconfig -p | grep -q nvpl || dpkg -l 2>/dev/null | grep -q " nvpl"'
check "cuDSS present"                  bash -c '
    ldconfig -p | grep -q libcudss || test -d /usr/lib/aarch64-linux-gnu/libcudss/13'

# ── Virtual environment ────────────────────────────────────────────────────
echo ""
echo -e "${C}  Python environment${NC}"
check "venv exists"                    test -x "$VENV_PY"
check "PyTorch importable"             "$VENV_PY" -c "import torch"

# torch must come from the venv, not a system-wide install
check "torch resolves inside venv"     "$VENV_PY" -c "
import torch, os, sys
p = os.path.realpath(torch.__file__)
v = os.path.realpath('$VENV_DIR')
sys.exit(0 if p.startswith(v + os.sep) else 1)
"
check "torch is a +cu132 build"        "$VENV_PY" -c "
import torch, sys
sys.exit(0 if 'cu132' in torch.__version__ else 1)
"
check "torch.cuda.is_available()"      "$VENV_PY" -c "
import torch, sys
sys.exit(0 if torch.cuda.is_available() else 1)
"
# The definitive test — wrong-arch wheels pass is_available() and fail here
check "real GPU kernel launch"         "$VENV_PY" -c "
import torch
a = torch.randn(256, 256, device='cuda')
b = a @ a
torch.cuda.synchronize()
assert torch.isfinite(b).all()
"
check "GPU reports sm_87 (Orin)"       "$VENV_PY" -c "
import torch, sys
sys.exit(0 if torch.cuda.get_device_capability(0) == (8, 7) else 1)
"
check "Whisper importable"             "$VENV_PY" -c "import whisper"
check "pyyaml importable"              "$VENV_PY" -c "import yaml"
check "rich importable"                "$VENV_PY" -c "import rich"

# ── Project files ──────────────────────────────────────────────────────────
echo ""
echo -e "${C}  Project layout${NC}"
check "input/ exists"                  test -d "$PROJECT_DIR/input"
check "output/ exists"                 test -d "$PROJECT_DIR/output"
check "small.en model cached"          bash -c "
    test -n \"\$(find '$PROJECT_DIR/models' -name '*.pt' 2>/dev/null | head -1)\""
check "transcribe.py present"          test -f "$PROJECT_DIR/transcribe.py"
check "batch_transcribe.py present"    test -f "$PROJECT_DIR/batch_transcribe.py"
check "monitor_gpu.sh present"         test -f "$PROJECT_DIR/monitor_gpu.sh"
check "config.yaml present"            test -f "$PROJECT_DIR/config.yaml"
check "config.yaml parses"             "$VENV_PY" -c "
import yaml; yaml.safe_load(open('$PROJECT_DIR/config.yaml'))
"
check "requirements.lock present"      test -f "$PROJECT_DIR/requirements.lock"
check "env.sh present"                 test -f "$PROJECT_DIR/env.sh"

# ── Control command ────────────────────────────────────────────────────────
echo ""
echo -e "${C}  Control command${NC}"
check "tmux installed"                 command -v tmux
check "whispertranscribectl present"   test -x "$PROJECT_DIR/whispertranscribectl"
check "whispertranscribectl runs"      bash -c "'$PROJECT_DIR/whispertranscribectl' help >/dev/null 2>&1"

# ── Details ────────────────────────────────────────────────────────────────
echo ""
echo -e "${C}  System details${NC}"
"$VENV_PY" - <<'PYEOF' 2>/dev/null || echo "  (could not query GPU)"
import torch
print(f"  torch : {torch.__version__}")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    print(f"  GPU   : {props.name}")
    print(f"  Arch  : sm_{cc[0]}{cc[1]}")
    print(f"  VRAM  : {props.total_mem / 1e9:.1f} GB (shared with system RAM)")
else:
    print("  GPU   : not available")
PYEOF

# ── Summary ────────────────────────────────────────────────────────────────
echo ""
echo -e "${C}  ───────────────────────────────────────────${NC}"
if [[ "$FAIL" -eq 0 ]]; then
    echo -e "  ${G}All $PASS checks passed. Ready to transcribe.${NC}"
    echo ""
    exit 0
else
    echo -e "  ${G}$PASS passed${NC}, ${R}$FAIL failed${NC}. Fix the failures above and re-run."
    echo ""
    exit 1
fi
