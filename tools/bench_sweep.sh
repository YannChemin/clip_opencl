#!/bin/sh
# tools/bench_sweep.sh - P9 performance sweep.
#
# One TSV line per run: timestamp, power state, loadavg, label, then the
# clipcl-bench columns (stage, platform, device, profile, precision,
# iters, median_s, best_s, gflops, gflops_s_med, load_s).
#
# The conventions ask for timings with the power state logged: the AC
# state (upower, or the sysfs "online" flag, or "?" on a desktop without
# either) and the load average go on every line, so the numbers can be
# judged afterwards. Servers without a battery log "ac=?" and are only
# comparable with themselves.
#
# Usage: tools/bench_sweep.sh [outfile]      (default: stdout)
#
# Environment:
#   BENCH      the clipcl-bench binary  (default ./build/clipcl-bench)
#   ITERS      timed iterations per run (default 5)
#   CASES      space-separated "label|profile|device" triples to run
#              (device may be empty; default: the auto device, then the
#              PoCL cpu pinned with --device pocl -- the cpu profile alone
#              would not pick a cpu device: the device default is the first
#              GPU that builds, and the profile only selects the kernel
#              strategy, so "cpu|cpu|" would time the cpu kernels on the
#              GPU. Pass an explicit device for any cpu case.)
#
# Every stage is run as its own process, so a stage that cannot run (no
# streetclip weights, no gallery cache) fails alone instead of taking the
# others with it.

BENCH=${BENCH:-./build/clipcl-bench}
ITERS=${ITERS:-5}
OUT=${1:-/dev/stdout}

power_state() {
    bat=$(upower -e 2>/dev/null | grep -i bat | head -1)
    if [ -n "$bat" ]; then
        upower -i "$bat" 2>/dev/null | awk '/state:/{s=$2} /percentage:/{p=$2}
            END { printf "%s-%s", s, p }'
    fi
    for f in /sys/class/power_supply/AC*/online \
             /sys/class/power_supply/ACAD/online; do
        [ -r "$f" ] && { printf 'online=%s' "$(cat "$f")"; return 0; }
    done
    [ -n "$bat" ] || printf '?'
}

run_case() {
    # POSIX sh has no local, and $1 would be the caller's $label: use
    # names the loop above never touches.
    lbl=$1
    stg=$2
    its=$3
    prf=$4
    prc=$5
    dv=$6

    ts=$(date +%FT%T)
    pw=$(power_state)
    load=$(cut -d' ' -f1-3 /proc/loadavg)
    out=$(timeout 1800 "$BENCH" --stage "$stg" --iters "$its" --warmup 1 \
          --profile "$prf" --precision "$prc" \
          ${dv:+--device "$dv"} 2>/dev/null | tail -1)
    if [ -z "$out" ]; then
        printf '%s\t%s\tload=%s\t%s\t%s\tFAILED\n' \
            "$ts" "$pw" "$load" "$lbl" "$stg"
    else
        printf '%s\t%s\tload=%s\t%s\t%s\n' "$ts" "$pw" "$load" "$lbl" "$out"
    fi
}

{
    printf 'time\tpower\tloadavg\tlabel\tstage\tplatform\tdevice\tprofile'
    printf '\tprecision\titers\tmedian_s\tbest_s\tgflops\tgflops_s\tload_s\n'

    if [ -n "$CASES" ]; then
        cases=$(printf '%s\n' "$CASES" | tr ' ' '\n')
    else
        cases='auto|auto|
cpu|cpu|pocl'
    fi

    printf '%s\n' "$cases" | while IFS='|' read -r label prof dev; do
        [ -n "$label" ] || continue
        for prec in fp32 fp16; do
            for stage in image224 image336 text5 geolocate locenc; do
                it=$ITERS
                [ "$stage" = locenc ] && it=3
                run_case "$label-$prec-$stage" "$stage" "$it" "$prof" \
                    "$prec" "$dev"
            done
        done
    done
} >> "$OUT"
