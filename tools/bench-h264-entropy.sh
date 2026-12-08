#!/usr/bin/env bash
# The H.264 entropy spike's timing runs: FFmpeg's whole decode and upload against the
# entropy pass alone, interleaved, with a record of what else the machine was doing.
#
# usage: bench-h264-entropy.sh OUT GPU_BIN CPU_BIN CLIP.264...
#   GPU_BIN  h264_entropy built without features
#   CPU_BIN  h264_entropy built with `--features ffmpeg`
#   RUNS (5) rounds per clip. A round is CONFIGS, in order
#   CONFIGS ("cpu:16 cpu:32 gpu:1 gpu:4 gpu:8") side and FFmpeg threads or pictures in flight
#   GATE_SECONDS (900) how long to wait for an idle machine before each run
#   LOCK  a file to hold with flock for a clip's rounds, where other jobs share the GPU
#
# A run starts once three samples two seconds apart show the GPU at most 5% busy, the CPUs
# at most 10% busy and no build, test, encode or CI job. If that never happens within
# GATE_SECONDS the run goes ahead and its `.gate` file says "NOT IDLE" with the reason, so
# the numbers can be set aside. `bench-h264-entropy-summary.py OUT` reads the result.
set -u
out=$1 gpu=$2 cpu=$3
shift 3
mkdir -p "$out"

cpu_busy() { # percent of CPU time not idle over one second
    awk 'NR==FNR { for (i = 2; i <= NF; i++) a += $i; ia = $5; next }
         { for (i = 2; i <= NF; i++) b += $i; ib = $5 }
         END { printf "%d", 100 - 100 * (ib - ia) / (b - a) }' \
        <(head -1 /proc/stat) <(sleep 1; head -1 /proc/stat)
}
busy() { # prints why the machine is not idle, or nothing
    local util procs load
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    procs=$(pgrep -af 'cargo( |$)|rustc|/deps/|/release/|/debug/|Runner\.Worker|ffmpeg|ffprobe' |
        grep -v -e pgrep -e bench-h264-entropy | head -3)
    load=$(cpu_busy)
    [ "${util:-100}" -gt 5 ] && echo "GPU ${util}% busy"
    [ "$load" -gt 10 ] && echo "CPUs ${load}% busy"
    [ -n "$procs" ] && echo "running: $procs"
}
gate() {
    local deadline=$((SECONDS + ${GATE_SECONDS:-900})) idle=0
    while [ $SECONDS -lt $deadline ]; do
        if [ -z "$(busy)" ]; then
            idle=$((idle + 1))
            [ $idle -ge 3 ] && return 0
        else
            idle=0
        fi
        sleep 2
    done
    return 1
}
snapshot() {
    {
        date -Is
        uptime
        nvidia-smi
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
        ps -eo pid,user,pcpu,pmem,etime,args --sort=-pcpu | head -25
    } >"$1" 2>&1
}

for clip in "$@"; do
    name=$(basename "$clip" .264)
    if [ -n "${LOCK:-}" ]; then
        exec 9>>"$LOCK"
        flock 9
    fi
    for run in $(seq "${RUNS:-5}"); do
        for config in ${CONFIGS:-cpu:16 cpu:32 gpu:1 gpu:4 gpu:8}; do
            side=${config%:*} count=${config#*:}
            tag="$out/$name.run$run.$side$count"
            if gate; then echo "idle" >"$tag.gate"; else echo "NOT IDLE: $(busy | tr '\n' ';')" >"$tag.gate"; fi
            snapshot "$tag.before.txt"
            bin=$gpu
            [ "$side" = cpu ] && bin=$cpu
            "$bin" --bench "$side" "$count" "$clip" >"$tag.json" 2>"$tag.stderr"
            echo "exit $?" >>"$tag.gate"
            snapshot "$tag.after.txt"
            echo "$(date +%T) $tag: $(tr '\n' ' ' <"$tag.gate")"
        done
    done
    [ -n "${LOCK:-}" ] && exec 9>&-
done
