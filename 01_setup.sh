#!/usr/bin/env bash
# ============================================================================
# 01_setup.sh — Whisper small.en on Jetson Orin Nano Super 8 GB
# ============================================================================
# SCOPE: JetPack 7.x ONLY
#   L4T R39.x  |  Ubuntu 24.04  |  CUDA 13.2  |  Python 3.12  |  Orin sm_87
#
# JetPack 5 and 6 are NOT supported. Those platforms require different wheels
# (NVIDIA redist / jetson-ai-lab indexes) and a different CUDA stack. If you
# are on JP5/JP6, this script will refuse to run rather than install something
# that silently fails at the first GPU kernel launch.
#
# Run once:  chmod +x 01_setup.sh && sudo ./01_setup.sh
# ============================================================================

set -euo pipefail

# ── Secure temp handling ────────────────────────────────────────────────────
# mktemp creates unpredictable paths with 0600 perms, avoiding symlink attacks
# and collisions on the predictable /tmp names a root process must never trust.
TMPDIR_RUN="$(mktemp -d)"
LOGFILE="$(mktemp "${TMPDIR_RUN}/whisper_setup_XXXXXXXX.log")"
cleanup() { rm -rf "$TMPDIR_RUN"; }
trap cleanup EXIT

exec > >(tee -a "$LOGFILE") 2>&1

# ── colour helpers ──────────────────────────────────────────────────────────
G='\033[0;32m'; Y='\033[1;33m'; R='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${G}[INFO]${NC}  $*"; }
warn()  { echo -e "${Y}[WARN]${NC}  $*"; }
fail()  { echo -e "${R}[FAIL]${NC}  $*"; exit 1; }

# ── Pinned versions ─────────────────────────────────────────────────────────
# Pinned to the version verified working on JP7.2 / CUDA 13.2 / Python 3.12
# with a real sm_87 kernel launch. Override for testing:
#   TORCH_VERSION=2.12.1 sudo -E ./01_setup.sh
TORCH_VERSION="${TORCH_VERSION:-2.12.0}"
TORCH_INDEX="https://download.pytorch.org/whl/cu132"

# openai-whisper ships source-only (no wheels), so it is BUILT at install time.
# 20240930's setup.py does `import pkg_resources`, which setuptools 81 deprecated
# and 82+ no longer provides. pip builds in an isolated environment that always
# pulls the newest setuptools, so that pin fails with:
#     ModuleNotFoundError: No module named 'pkg_resources'
# 20250625 replaced setup.py with a pyproject.toml and drops pkg_resources
# entirely. Its API is unchanged for our purposes: available_models(),
# load_model(name, device=, download_root=), and transcribe(**decode_options)
# still accept beam_size, best_of, fp16, temperature, word_timestamps, and
# condition_on_previous_text.
WHISPER_VERSION="${WHISPER_VERSION:-20250625}"

# Everything is created inside the folder holding this script: venv, models,
# input, output, logs. Nothing is written to /opt or /usr. Removing the folder
# removes the install completely.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/venv"
SCRIPT_DIR="$PROJECT_DIR"

# ── 0. Privilege model ──────────────────────────────────────────────────────
# Run as YOUR user, not root. The venv, the model cache, and every transcript
# belong to you; a root-owned venv inside your home directory is a permissions
# problem waiting to happen. sudo is used only for the handful of apt calls
# that install system packages, and only when something is actually missing.
if [[ $(id -u) -eq 0 ]]; then
    fail "Do not run this with sudo.

Run it as your normal user:
    ./01_setup.sh

Everything is installed inside $PROJECT_DIR, which you already own. The script
will call sudo itself for the few system packages it needs (ffmpeg, tmux, the
CUDA runtime libraries), and will tell you first."
fi

# SUDO is empty when nothing needs installing, so a fully provisioned machine
# can rerun this script without any privilege escalation at all.
SUDO="sudo"
if ! command -v sudo &>/dev/null; then
    SUDO=""
    warn "sudo not found — system package installation will be skipped."
fi

echo ""
info "Whisper-Jetson setup  —  JetPack 7.x only"
info "Target: L4T R39 / Ubuntu 24.04 / CUDA 13.2 / Python 3.12 / Orin sm_87"
echo ""

# ── 1. Architecture gate ────────────────────────────────────────────────────
ARCH=$(uname -m)
[[ "$ARCH" == "aarch64" ]] || fail "Expected aarch64, got $ARCH. This script is for Jetson hardware."

# ── 2. JetPack 7 gate (hard requirement) ────────────────────────────────────
info "Detecting JetPack version …"
JP_MAJOR=""
JP_FULL=""
L4T_MAJOR=""

# Source 1: dpkg metadata (authoritative when present)
if dpkg -l nvidia-jetpack &>/dev/null; then
    JP_FULL=$(dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null || echo "")
    [[ -n "$JP_FULL" ]] && JP_MAJOR=$(echo "$JP_FULL" | cut -d. -f1)
fi

# Source 2: L4T release (R39 == JetPack 7)
if [[ -f /etc/nv_tegra_release ]]; then
    NV_REL=$(head -1 /etc/nv_tegra_release)
    L4T_MAJOR=$(echo "$NV_REL" | grep -oP '#\s*R\K[0-9]+' || echo "")
    [[ -z "$L4T_MAJOR" ]] && L4T_MAJOR=$(echo "$NV_REL" | grep -oP 'R\K[0-9]+' || echo "")
    info "L4T release line: $NV_REL"
    if [[ -z "$JP_MAJOR" ]] && [[ "$L4T_MAJOR" == "39" ]]; then
        JP_MAJOR=7
    fi
fi

if [[ -z "$JP_MAJOR" ]]; then
    fail "Could not detect a JetPack version.

This script requires JetPack 7.x (L4T R39, Ubuntu 24.04).
Verify your installation with:
    dpkg -l nvidia-jetpack
    cat /etc/nv_tegra_release

Installed NVIDIA packages:
$(dpkg -l | grep -i nvidia | head -15 || echo '  (none found)')"
fi

if [[ "$JP_MAJOR" != "7" ]]; then
    fail "Unsupported JetPack version: ${JP_FULL:-$JP_MAJOR}.x  (L4T R${L4T_MAJOR:-?})

This toolkit supports JetPack 7.x ONLY.

JetPack 5 and 6 need entirely different PyTorch wheels:
  JP6 → https://pypi.jetson-ai-lab.io/jp6/cu126
  JP5 → https://developer.download.nvidia.com/compute/redist/jp/v51/pytorch/
Installing the cu132 wheel on those platforms produces a torch that reports
CUDA available but fails at the first real kernel launch.

To use this toolkit, flash JetPack 7.2:
  https://developer.nvidia.com/embedded/jetpack"
fi

info "JetPack ${JP_FULL:-7.x} confirmed (L4T R${L4T_MAJOR:-39})."

# ── 3. Python 3.12 gate ─────────────────────────────────────────────────────
# JP7.2 ships Python 3.12. The cu132 aarch64 wheels are built for cp312.
# There is no cp313 wheel; 3.13 falls back to a source build.
PY_MAJOR=$(python3 -c 'import sys; print(sys.version_info.major)')
PY_MINOR=$(python3 -c 'import sys; print(sys.version_info.minor)')
PY_VER="${PY_MAJOR}.${PY_MINOR}"
info "System Python: $PY_VER"

if [[ "$PY_MAJOR" != "3" ]] || [[ "$PY_MINOR" != "12" ]]; then
    fail "Python 3.12 is required, found $PY_VER.

JetPack 7.2 ships Python 3.12, and the cu132 aarch64 wheels are cp312 builds.
No cu132 wheel exists for other Python versions.

If python3 points elsewhere, install and use 3.12:
    sudo apt install -y python3.12 python3.12-venv python3.12-dev"
fi

# ── 4. CUDA 13.x gate + PATH setup ─────────────────────────────────────────
# JP7.2 ships the CUDA 13.2 runtime but does NOT put it on PATH.
# "Installed" is not the same as "visible" — torch fails at runtime without it.
info "Locating CUDA 13.x …"
CUDA_DIR=""
for candidate in /usr/local/cuda-13.2 /usr/local/cuda-13.1 /usr/local/cuda-13.0 /usr/local/cuda; do
    if [[ -x "$candidate/bin/nvcc" ]]; then
        ver=$("$candidate/bin/nvcc" --version 2>/dev/null | grep -oP 'release \K[0-9]+' || echo "")
        if [[ "$ver" == "13" ]]; then
            CUDA_DIR="$candidate"
            break
        fi
    fi
done

if [[ -z "$CUDA_DIR" ]]; then
    fail "No CUDA 13.x installation found under /usr/local/.

JetPack 7.2 ships CUDA 13.2. Checked:
$(ls -d /usr/local/cuda* 2>/dev/null | sed 's/^/    /' || echo '    (no /usr/local/cuda* directories)')

Install the CUDA toolkit via JetPack SDK components, then re-run."
fi

export CUDA_HOME="$CUDA_DIR"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CUDA_VER=$("$CUDA_HOME/bin/nvcc" --version | grep -oP 'release \K[0-9.]+')
info "CUDA $CUDA_VER at $CUDA_HOME"

# ── 5. Install location ─────────────────────────────────────────────────────
# No user resolution or privilege dropping is needed: the script already runs
# as the user who will own everything, and everything lives in one folder.
info "Installing into: $PROJECT_DIR  (user: $(id -un))"
if [[ ! -w "$PROJECT_DIR" ]]; then
    fail "$PROJECT_DIR is not writable by $(id -un).
Move the folder somewhere you own, such as ~/whisper, and re-run."
fi

# ── 6. System packages ─────────────────────────────────────────────────────
# Only installed when actually missing, so a rerun on a provisioned machine
# needs no sudo at all and costs no time.
export DEBIAN_FRONTEND=noninteractive

APT_WANTED=(python3.12-venv python3.12-dev python3-pip ffmpeg libsndfile1
            libopenblas-dev curl wget ca-certificates sox mediainfo tmux)
APT_MISSING=()
for pkg in "${APT_WANTED[@]}"; do
    if ! dpkg -s "$pkg" &>/dev/null; then
        APT_MISSING+=("$pkg")
    fi
done

if [[ ${#APT_MISSING[@]} -eq 0 ]]; then
    info "All system packages already present — no sudo needed for this step."
elif [[ -z "$SUDO" ]]; then
    warn "Missing system packages and no sudo available: ${APT_MISSING[*]}"
    warn "Install them by hand, then re-run this script."
else
    info "Installing ${#APT_MISSING[@]} missing system package(s): ${APT_MISSING[*]}"
    info "(This is the step that needs sudo — you may be prompted.)"
    $SUDO apt-get update -qq
    $SUDO apt-get install -y --no-install-recommends "${APT_MISSING[@]}" \
        || fail "Could not install system packages: ${APT_MISSING[*]}"
fi

if ! command -v nvtop &>/dev/null && [[ -n "$SUDO" ]]; then
    $SUDO apt-get install -y --no-install-recommends nvtop 2>/dev/null \
        || warn "nvtop unavailable — monitor_gpu.sh will fall back to tegrastats."
fi

# ── 7. JP7.2 shared-library prerequisites (NVPL + cuDSS) ───────────────────
# The cu132 wheel links against NVPL (CPU BLAS/LAPACK) and cuDSS (sparse
# solver). A fresh JP7.2 flash includes neither, so `import torch` dies with
# a missing lib*.so before CUDA is ever reached.
info "Installing cu132 runtime prerequisites (NVPL, cuDSS) …"

if ! dpkg -s cuda-keyring &>/dev/null && [[ -n "$SUDO" ]]; then
    # This package is what makes apt trust NVIDIA's repository, so it is
    # installed as root with no signature chain of its own to fall back on.
    # It is therefore pinned by content hash and verified BEFORE dpkg -i.
    # A mismatch aborts: an unexpected payload here means a tampered download
    # or a silently republished file, and neither should be installed.
    #
    # To re-pin after NVIDIA publishes a new version, download the .deb and
    # run `sha256sum` on it, or check NVIDIA's published checksums.
    KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb"
    KEYRING_SHA256="6ea7d2737648936820e85677177957a0f6521b840d98eb0bbae0a4f003fa7249"
    # NVIDIA CUDA repository signing key (cudatools <cudatools@nvidia.com>)
    KEYRING_FPR="EB693B3035CD5710E231E123A4B469963BF863CC"

    KEYRING_DEB="$(mktemp "${TMPDIR_RUN}/cuda-keyring_XXXXXXXX.deb")"
    if wget -q -O "$KEYRING_DEB" "$KEYRING_URL"; then
        ACTUAL_SHA256=$(sha256sum "$KEYRING_DEB" | cut -d' ' -f1)
        if [[ "$ACTUAL_SHA256" != "$KEYRING_SHA256" ]]; then
            fail "cuda-keyring checksum mismatch — refusing to install it.

  URL      : $KEYRING_URL
  Expected : $KEYRING_SHA256
  Got      : $ACTUAL_SHA256

This package is installed as root and grants apt trust in an external
repository, so an unverified payload is not acceptable. Either the download
was tampered with, or NVIDIA has republished the file.

If you have confirmed the new checksum from NVIDIA, update KEYRING_SHA256
in this script. Otherwise install NVPL and cuDSS by hand and re-run."
        fi
        info "cuda-keyring checksum verified ($KEYRING_SHA256)."

        $SUDO dpkg -i "$KEYRING_DEB"

        # Defence in depth: confirm the key that landed on disk is the one
        # expected, not merely that the archive hashed correctly.
        INSTALLED_KEY="/usr/share/keyrings/cuda-archive-keyring.gpg"
        if [[ -f "$INSTALLED_KEY" ]] && command -v gpg &>/dev/null; then
            if gpg --show-keys --with-colons "$INSTALLED_KEY" 2>/dev/null \
                | grep -q "^fpr:::::::::${KEYRING_FPR}:"; then
                info "CUDA signing key fingerprint verified."
            else
                fail "Installed CUDA keyring does not contain the expected key.

  Expected fingerprint: $KEYRING_FPR
  Inspect with: gpg --show-keys --with-fingerprint $INSTALLED_KEY

Remove it with 'sudo dpkg -r cuda-keyring' before continuing."
            fi
        fi

        $SUDO apt-get update -qq
        info "NVIDIA CUDA repository added."
    else
        warn "Could not download cuda-keyring. NVPL/cuDSS may be unavailable."
    fi
fi

$SUDO apt-get install -y nvpl 2>/dev/null \
    || warn "nvpl not installed — torch import may fail on missing libnvpl*.so"

$SUDO apt-get install -y libcudss0-cuda-13 2>/dev/null \
    || warn "libcudss0-cuda-13 not installed — torch import may fail on libcudss*.so"

CUDSS_LIB="/usr/lib/aarch64-linux-gnu/libcudss/13"
if [[ -d "$CUDSS_LIB" ]] && [[ ! -f /etc/ld.so.conf.d/whisper-jetson-cudss.conf ]]; then
    if [[ -n "$SUDO" ]]; then
        echo "$CUDSS_LIB" | $SUDO tee /etc/ld.so.conf.d/whisper-jetson-cudss.conf >/dev/null
        $SUDO ldconfig
        info "cuDSS registered on the linker path."
    else
        warn "cuDSS present but not registered (no sudo). env.sh adds it to"
        warn "LD_LIBRARY_PATH instead, which is enough for this toolkit."
    fi
fi

# ── 8. Project layout + ISOLATED venv ──────────────────────────────────────
# No --system-site-packages. An inherited system torch would make the venv
# appear "already provisioned", and pip cannot uninstall a package it does
# not own — producing a rerun loop that never installs the correct wheel.
info "Creating $PROJECT_DIR …"
mkdir -p "$PROJECT_DIR"/{input,output,logs,models}

if [[ -d "$VENV_DIR" ]]; then
    # A venv hardcodes absolute paths in bin/activate and in console-script
    # shebangs, so moving or renaming the folder leaves those stale. Re-running
    # `venv` over an existing directory rewrites those scripts and pyvenv.cfg
    # while leaving site-packages alone — verified: installed packages survive.
    # Nothing here depends on the stale bits (every call goes through
    # "$VENV_PY" -m pip, never bin/pip), but repairing them keeps
    # `source env.sh` working after a move.
    info "Refreshing virtual environment scripts (packages are preserved) …"
    python3.12 -m venv "$VENV_DIR"
else
    info "Creating isolated virtual environment …"
    python3.12 -m venv "$VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python3" ]]; then
    fail "Virtual environment is unusable at $VENV_DIR.
Delete it and re-run:  rm -rf '$VENV_DIR' && ./01_setup.sh"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# CUDA must remain visible inside the venv
export CUDA_HOME="$CUDA_DIR"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

VENV_PY="$VENV_DIR/bin/python3"

info "Upgrading pip toolchain …"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel packaging

# ── 9. Install PyTorch (pinned, exact index, venv-verified) ────────────────
# --index-url (not --extra-index-url): pip gives extra indexes no priority,
# so a generic PyPI aarch64 build could win resolution and land a wheel with
# no sm_87 kernels. Making cu132 the sole index removes that race entirely.
info "Installing torch==${TORCH_VERSION}+cu132 from $TORCH_INDEX …"
info "(torchvision/torchaudio are not needed for Whisper and are skipped.)"

# Fast path: this script is rerun routinely (a failed later step, a different
# TORCH_VERSION). Re-downloading a multi-gigabyte wheel that is already correct
# wastes bandwidth and time, so an exact match is kept. The kernel-launch check
# below still runs, so a wheel that is present but broken is not trusted.
# Force a clean reinstall with FORCE_TORCH_REINSTALL=1.
INSTALLED_TORCH=$("$VENV_PY" -c "import torch; print(torch.__version__)" 2>/dev/null || echo "")

if [[ "$INSTALLED_TORCH" == "${TORCH_VERSION}+cu132" ]] \
   && [[ "${FORCE_TORCH_REINSTALL:-0}" != "1" ]]; then
    info "torch ${INSTALLED_TORCH} already present — skipping download."
    info "(Reinstall anyway with: FORCE_TORCH_REINSTALL=1 sudo -E ./01_setup.sh)"
else
    # Written as an if rather than `[[ ... ]] && info` so the branch reads
    # clearly and its exit status never leaks into the surrounding block.
    if [[ -n "$INSTALLED_TORCH" ]]; then
        info "Replacing torch $INSTALLED_TORCH …"
    fi

    # Clear anything stale that could shadow the intended install
    "$VENV_PY" -m pip uninstall -y torch torchvision torchaudio torchdata torchtext 2>/dev/null || true
    "$VENV_PY" -m pip cache purge 2>/dev/null || true

    "$VENV_PY" -m pip install --no-cache-dir \
        "torch==${TORCH_VERSION}+cu132" \
        --index-url "$TORCH_INDEX" \
    || fail "Failed to install torch==${TORCH_VERSION}+cu132.

Diagnose what the index actually offers for this interpreter:
    source $VENV_DIR/bin/activate
    pip index versions torch --index-url $TORCH_INDEX
    pip debug --verbose | grep -A 30 'Compatible tags'

You should see a cp312 / linux_aarch64 tag. To try a different pinned version:
    TORCH_VERSION=<version> sudo -E ./01_setup.sh"
fi

# ── 9a. Confirm torch belongs to THIS venv ─────────────────────────────────
# Guards against a system-wide torch being imported instead of the one we
# just installed — the failure mode that makes reruns loop forever.
info "Confirming torch resolves inside the venv …"
TORCH_PATH=$("$VENV_PY" -c "import torch, os; print(os.path.realpath(torch.__file__))" 2>/dev/null || echo "")
VENV_REAL=$(realpath "$VENV_DIR")

if [[ -z "$TORCH_PATH" ]]; then
    fail "torch failed to import after installation. See errors above."
fi

if [[ "$TORCH_PATH" != "$VENV_REAL"/* ]]; then
    fail "torch is being imported from OUTSIDE the virtual environment.

  Imported from : $TORCH_PATH
  Expected under: $VENV_REAL

A system-wide torch is shadowing the venv install. Remove it, then re-run:
    sudo pip uninstall torch          # or: sudo apt remove <torch package>
    sudo rm -rf $VENV_DIR
    sudo ./01_setup.sh"
fi
info "torch resolves to $TORCH_PATH"

# ── 9b. Verify with a REAL GPU kernel launch ───────────────────────────────
# torch.cuda.is_available() is NOT proof on Jetson. Wrong-arch wheels (sm_90/
# sm_110/sm_120) return True and then die with "no kernel image is available
# for execution on the device" on the first actual operation.
info "Verifying GPU with a real kernel launch …"
KERNEL_EXIT=0
"$VENV_PY" - <<'PYEOF' || KERNEL_EXIT=$?
import os, sys, torch

print(f"  torch: {torch.__version__}")

if not torch.cuda.is_available():
    print("FAIL: torch.cuda.is_available() returned False.")
    sys.exit(1)

name = torch.cuda.get_device_name(0)
cc = torch.cuda.get_device_capability(0)
print(f"  GPU:   {name}")
print(f"  Arch:  sm_{cc[0]}{cc[1]}  (compute {cc[0]}.{cc[1]})")

if cc != (8, 7) and os.environ.get("ALLOW_NON_ORIN_GPU") != "1":
    print(f"FAIL: expected sm_87 (Orin), found sm_{cc[0]}{cc[1]}.")
    print()
    print("  This toolkit targets Jetson Orin only. The pinned cu132 wheel is")
    print("  not validated for this architecture, and 02_healthcheck.sh checks")
    print("  for sm_87 explicitly, so continuing would fail there instead.")
    print()
    print("  To proceed anyway at your own risk:")
    print("      ALLOW_NON_ORIN_GPU=1 sudo -E ./01_setup.sh")
    sys.exit(2)

if cc != (8, 7):
    print(f"  WARNING: sm_{cc[0]}{cc[1]} is outside the supported scope; "
          f"continuing because ALLOW_NON_ORIN_GPU=1.")

try:
    a = torch.randn(512, 512, device="cuda")
    b = a @ a
    torch.cuda.synchronize()
    checksum = float(b.sum())
    print(f"  Kernel launch: OK (matmul checksum {checksum:.2f})")
except RuntimeError as e:
    print(f"FAIL: GPU kernel launch failed: {e}")
    print()
    print("  The installed wheel has no kernels for this GPU architecture.")
    sys.exit(1)

sys.exit(0)
PYEOF

if [[ "$KERNEL_EXIT" -eq 2 ]]; then
    # Unsupported GPU architecture: the wheel is fine, the hardware is out of
    # scope. Leave the install in place so the message above is actionable.
    fail "Unsupported GPU architecture — setup stopped.

This toolkit supports Jetson Orin (sm_87) only, as stated at the top of this
script. See the compute capability reported above."
fi

if [[ "$KERNEL_EXIT" -ne 0 ]]; then
    "$VENV_PY" -m pip uninstall -y torch 2>/dev/null || true
    fail "GPU verification failed — the broken wheel has been removed.

torch==${TORCH_VERSION}+cu132 does not run kernels on this device.
Check available builds:
    pip index versions torch --index-url $TORCH_INDEX
Then retry with a different pin:
    TORCH_VERSION=<version> sudo -E ./01_setup.sh"
fi

info "GPU verification passed."

# ── 10. Whisper + helpers (pinned) ─────────────────────────────────────────
info "Installing openai-whisper==${WHISPER_VERSION} and helpers …"

if ! "$VENV_PY" -m pip install --no-cache-dir "openai-whisper==${WHISPER_VERSION}"; then
    # Older whisper pins build via a setup.py that imports pkg_resources, which
    # modern setuptools no longer ships. Build isolation ignores the venv's own
    # setuptools, so the retry disables isolation and supplies a version that
    # still provides pkg_resources.
    warn "whisper build failed — retrying without build isolation …"
    "$VENV_PY" -m pip install --no-cache-dir "setuptools<81" wheel \
        || fail "Could not install a build toolchain for openai-whisper."
    "$VENV_PY" -m pip install --no-cache-dir --no-build-isolation \
        "openai-whisper==${WHISPER_VERSION}" \
    || fail "Failed to build openai-whisper==${WHISPER_VERSION}.

openai-whisper is distributed as source only, so pip must build it. If the
error mentions pkg_resources, this pin predates the setuptools removal of that
module. Use the current release instead:
    WHISPER_VERSION=20250625 sudo -E ./01_setup.sh"
fi

"$VENV_PY" -m pip install --no-cache-dir \
    "pyyaml>=6.0,<7" \
    "rich>=13.0,<14"

"$VENV_PY" -c "import whisper" \
    || fail "openai-whisper installed but cannot be imported. See errors above."
info "openai-whisper ${WHISPER_VERSION} installed."

# ── 11. Write a DIRECTLY INSTALLABLE lockfile ──────────────────────────────
# Index directives live inside the file, so `pip install -r requirements.lock`
# resolves torch from cu132 rather than failing to find +cu132 on PyPI.
info "Writing requirements.lock …"
LOCKFILE="$PROJECT_DIR/requirements.lock"
{
    echo "# Whisper-Jetson lockfile — directly installable"
    echo "#   source $VENV_DIR/bin/activate"
    echo "#   pip install -r requirements.lock"
    echo "#"
    echo "# Generated : $(date -Iseconds)"
    echo "# JetPack   : ${JP_FULL:-7.x}  (L4T R${L4T_MAJOR:-39})"
    echo "# CUDA      : $CUDA_VER"
    echo "# Python    : $PY_VER"
    echo "# GPU arch  : sm_87 (Orin)"
    echo ""
    echo "# Index directives are honoured by pip when reading a requirements file."
    echo "--index-url $TORCH_INDEX"
    echo "--extra-index-url https://pypi.org/simple"
    echo ""
    echo "# Pinned, GPU-verified PyTorch build"
    echo "torch==${TORCH_VERSION}+cu132"
    echo ""
    echo "# Application dependencies"
    "$VENV_PY" -m pip freeze --exclude-editable | grep -v '^torch==' || true
} > "$LOCKFILE"
info "Wrote $LOCKFILE"

# ── 12. Pre-download the model ─────────────────────────────────────────────
info "Pre-downloading Whisper small.en (~461 MB) …"
MODEL_DIR="$PROJECT_DIR/models" "$VENV_PY" - <<'PYEOF'
import os, whisper
d = os.environ["MODEL_DIR"]
whisper.load_model("small.en", download_root=d)
print(f"  Model cached to {d}")
PYEOF

# ── 13. Executable bits ────────────────────────────────────────────────────
# Nothing is copied anywhere. The scripts run from this folder, so what you
# edit here is exactly what runs — there is no second copy to fall out of date.
chmod 0755 "$PROJECT_DIR"/*.sh "$PROJECT_DIR/whispertranscribectl" 2>/dev/null || true
chmod 0755 "$PROJECT_DIR"/*.py 2>/dev/null || true
info "Scripts run in place from $PROJECT_DIR (nothing installed system-wide)."

# ── 14. Environment file ───────────────────────────────────────────────────
# Sourcing this is optional: whispertranscribectl sets the same variables
# itself. It exists for anyone who wants a plain activated shell.
ENV_FILE="$PROJECT_DIR/env.sh"
cat > "$ENV_FILE" <<EOF
# Source this for a shell with CUDA paths and the venv active:
#   source $ENV_FILE
export CUDA_HOME=$CUDA_DIR
export PATH=\$CUDA_HOME/bin:\$PATH
export LD_LIBRARY_PATH=\$CUDA_HOME/lib64\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
EOF

# cuDSS may not be registered with ldconfig when sudo was unavailable, so add
# it here too. Harmless when it is already on the linker path.
if [[ -d "$CUDSS_LIB" ]]; then
    echo "export LD_LIBRARY_PATH=$CUDSS_LIB\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" >> "$ENV_FILE"
fi

echo "source $VENV_DIR/bin/activate" >> "$ENV_FILE"
chmod 0644 "$ENV_FILE"
info "Wrote $ENV_FILE"

# ── 15. Optional: put whispertranscribectl on PATH ─────────────────────────
# A symlink, never a copy — it keeps pointing at this folder, so updating the
# script here updates the command. Only offered when ~/.local/bin is already
# on PATH, which is the standard user-level bin directory on Ubuntu 24.04.
LOCAL_BIN="$HOME/.local/bin"
if [[ ":$PATH:" == *":$LOCAL_BIN:"* ]]; then
    mkdir -p "$LOCAL_BIN"
    ln -sfn "$PROJECT_DIR/whispertranscribectl" "$LOCAL_BIN/whispertranscribectl"
    info "Linked whispertranscribectl into $LOCAL_BIN (symlink, not a copy)."
    CTL_HINT="whispertranscribectl"
else
    CTL_HINT="./whispertranscribectl"
    info "Run the tool as ./whispertranscribectl from $PROJECT_DIR"
    info "(or add $LOCAL_BIN to PATH and re-run to get a shortcut)."
fi

# ── 16. Persist the log where the user can read it ─────────────────────────
FINAL_LOG="$PROJECT_DIR/logs/setup_$(date +%Y%m%d_%H%M%S).log"
cp "$LOGFILE" "$FINAL_LOG" 2>/dev/null || true

echo ""
info "══════════════════════════════════════════════════════"
info " Setup complete."
info "══════════════════════════════════════════════════════"
info "  Log         : $FINAL_LOG"
info "  Project     : $PROJECT_DIR"
info "  Environment : source $ENV_FILE"
info ""
info "  Everything lives in this one folder — nothing in /opt or /usr:"
info ""
info "    $PROJECT_DIR/"
info "      venv/     models/     input/     output/     logs/"
info ""
info "  Everything runs through one command — no venv activation needed:"
info ""
info "    $CTL_HINT health      # verify the install"
info "    $CTL_HINT start       # batch run in a detached tmux session"
info "    $CTL_HINT attach      # watch it  (Ctrl-b d to detach)"
info "    $CTL_HINT status      # progress at a glance"
info "    $CTL_HINT logs -f     # follow the log"
info "    $CTL_HINT help        # everything else"
info ""
info "Drop audio into $PROJECT_DIR/input/ then run '$CTL_HINT start'."
info "Because the run lives in tmux, it keeps going after you close SSH."
info "To uninstall completely: rm -rf $PROJECT_DIR"
