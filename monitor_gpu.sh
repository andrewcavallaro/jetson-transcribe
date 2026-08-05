#!/usr/bin/env bash
# ============================================================================
# monitor_gpu.sh — Live GPU / memory / thermal monitor for JetPack 7
# ============================================================================
# Run in a second terminal while transcribing:
#   bash monitor_gpu.sh          # 2 s interval
#   bash monitor_gpu.sh 5        # 5 s interval
# Ctrl-C to stop.
# ============================================================================

set -uo pipefail

INTERVAL="${1:-2}"
if ! [[ "$INTERVAL" =~ ^[0-9]+$ ]] || [[ "$INTERVAL" -lt 1 ]]; then
    echo "Interval must be a positive integer (seconds). Got: $INTERVAL" >&2
    exit 1
fi

echo ""
echo "  Jetson monitor — every ${INTERVAL}s  (Ctrl-C to stop)"
echo "  ─────────────────────────────────────────────────────"
echo ""

# nvtop gives the richest view when available
if command -v nvtop &>/dev/null; then
    exec nvtop
fi

# tegrastats is the Jetson-native fallback
if command -v tegrastats &>/dev/null; then
    echo "  tegrastats (RAM / SWAP / GPU% / temps):"
    echo ""
    exec sudo tegrastats --interval $((INTERVAL * 1000))
fi

# Last resort: /sys nodes. Integer arithmetic only — no bc dependency.
echo "  tegrastats not found — reading /sys directly …"
echo ""
exec watch -n "$INTERVAL" bash -c '
    echo "── Memory ──"
    free -h | head -3
    echo ""
    echo "── GPU frequency ──"
    for f in /sys/devices/platform/*.gpu/devfreq/*/cur_freq \
             /sys/devices/gpu.0/devfreq/*/cur_freq; do
        [ -r "$f" ] && echo "  $(( $(cat "$f") / 1000000 )) MHz"
    done 2>/dev/null || echo "  n/a"
    echo ""
    echo "── Thermal ──"
    for z in /sys/class/thermal/thermal_zone*/; do
        t=$(cat "$z/type" 2>/dev/null) || continue
        c=$(cat "$z/temp" 2>/dev/null) || continue
        printf "  %-18s %d.%d °C\n" "$t" "$((c / 1000))" "$(((c % 1000) / 100))"
    done
'
