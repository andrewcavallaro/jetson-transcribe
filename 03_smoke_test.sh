#!/usr/bin/env bash
# ============================================================================
# 03_smoke_test.sh — End-to-end test: synthesise audio, transcribe it
# ============================================================================
# Also runs the unit suite (04_tests.py) if present.
# Exit: 0 = pass, 1 = fail
# ============================================================================

set -uo pipefail

G='\033[0;32m'; R='\033[0;31m'; C='\033[0;36m'; NC='\033[0m'

# Self-contained: the folder holding this script is the install.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="$PROJECT_DIR/venv/bin/python3"
TESTDIR="$(mktemp -d)"
trap 'rm -rf "$TESTDIR"' EXIT

FAILED=0

echo ""
echo -e "${C}  Smoke test — Whisper on JetPack 7${NC}"
echo -e "${C}  ═══════════════════════════════════════════${NC}"

if [[ ! -x "$VENV_PY" ]]; then
    echo -e "  ${R}✗${NC}  venv interpreter not found at $VENV_PY"
    echo "     Run ./01_setup.sh first."
    exit 1
fi

# ── 1. Unit tests ──────────────────────────────────────────────────────────
echo ""
echo -e "${C}  Unit tests${NC}"
if [[ -f "$PROJECT_DIR/04_tests.py" ]]; then
    if "$VENV_PY" "$PROJECT_DIR/04_tests.py" 2>&1 | tail -4; then
        echo -e "  ${G}✓${NC}  unit suite passed"
    else
        echo -e "  ${R}✗${NC}  unit suite failed"
        FAILED=1
    fi
else
    echo "  (04_tests.py not installed — skipping)"
fi

# ── 2. End-to-end transcription ────────────────────────────────────────────
echo ""
echo -e "${C}  End-to-end transcription${NC}"
echo -e "  ${G}▸${NC}  Generating 5 s test WAV …"
if ! ffmpeg -y -f lavfi -i "sine=frequency=440:duration=5" \
        -ar 16000 -ac 1 "$TESTDIR/test_tone.wav" 2>/dev/null; then
    echo -e "  ${R}✗${NC}  ffmpeg failed to generate test audio"
    exit 1
fi

echo -e "  ${G}▸${NC}  Running transcribe.py (txt, srt, tsv, json) …"
# set -e is deliberately off in this script, so the exit status must be
# inspected explicitly. pipefail alone does nothing without a test around it.
if ! "$VENV_PY" "$PROJECT_DIR/transcribe.py" "$TESTDIR/test_tone.wav" \
        -o "$TESTDIR" -f all 2>&1 | tail -8; then
    echo -e "  ${R}✗${NC}  transcribe.py exited nonzero"
    FAILED=1
fi

echo ""
for ext in txt srt tsv json; do
    f="$TESTDIR/test_tone.$ext"
    if [[ -f "$f" ]]; then
        echo -e "  ${G}✓${NC}  test_tone.$ext  ($(wc -c < "$f") bytes)"
    else
        echo -e "  ${R}✗${NC}  test_tone.$ext  MISSING"
        FAILED=1
    fi
done

# JSON must be parseable
if [[ -f "$TESTDIR/test_tone.json" ]]; then
    if "$VENV_PY" -c "import json,sys; json.load(open(sys.argv[1]))" "$TESTDIR/test_tone.json" 2>/dev/null; then
        echo -e "  ${G}✓${NC}  JSON output is valid"
    else
        echo -e "  ${R}✗${NC}  JSON output is malformed"
        FAILED=1
    fi
fi

# No temp files should survive
if compgen -G "$TESTDIR/*.tmp" > /dev/null; then
    echo -e "  ${R}✗${NC}  stray .tmp files left behind"
    FAILED=1
else
    echo -e "  ${G}✓${NC}  no stray temp files"
fi

# ── 3. Batch mode ──────────────────────────────────────────────────────────
echo ""
echo -e "${C}  Batch mode${NC}"
mkdir -p "$TESTDIR/in" "$TESTDIR/out"
cp "$TESTDIR/test_tone.wav" "$TESTDIR/in/clip_a.wav"

if ! "$VENV_PY" "$PROJECT_DIR/batch_transcribe.py" "$TESTDIR/in" \
        -o "$TESTDIR/out" -f txt >/dev/null 2>&1; then
    echo -e "  ${R}✗${NC}  batch_transcribe.py exited nonzero"
    FAILED=1
fi
if [[ -f "$TESTDIR/out/clip_a.txt" ]]; then
    echo -e "  ${G}✓${NC}  batch produced clip_a.txt"
else
    echo -e "  ${R}✗${NC}  batch did not produce output"
    FAILED=1
fi

# Second run must skip
SECOND=$("$VENV_PY" "$PROJECT_DIR/batch_transcribe.py" "$TESTDIR/in" \
    -o "$TESTDIR/out" -f txt 2>&1)
if echo "$SECOND" | grep -qi "skipping\|nothing to transcribe"; then
    echo -e "  ${G}✓${NC}  re-run correctly skipped completed file"
else
    echo -e "  ${R}✗${NC}  re-run did not skip completed file"
    FAILED=1
fi

# Replacing the audio under the same name must invalidate the transcript
if ffmpeg -y -f lavfi -i "sine=frequency=880:duration=3" \
        -ar 16000 -ac 1 "$TESTDIR/in/clip_a.wav" 2>/dev/null; then
    THIRD=$("$VENV_PY" "$PROJECT_DIR/batch_transcribe.py" "$TESTDIR/in" \
        -o "$TESTDIR/out" -f txt 2>&1)
    if echo "$THIRD" | grep -qi "will transcribe 1"; then
        echo -e "  ${G}✓${NC}  changed audio re-transcribed, not skipped"
    else
        echo -e "  ${R}✗${NC}  changed audio was skipped as complete"
        FAILED=1
    fi
else
    echo "  (could not regenerate test audio — skipping stale-input check)"
fi

echo ""
if [[ "$FAILED" -eq 0 ]]; then
    echo -e "  ${G}Smoke test passed.${NC}"
    echo ""
    exit 0
else
    echo -e "  ${R}Smoke test failed — see output above.${NC}"
    echo ""
    exit 1
fi
