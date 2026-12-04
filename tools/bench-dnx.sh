#!/usr/bin/env bash
# Interleaved CPU/GPU timing runs of `decode_dnx --bench`, with a record of
# what else the machine was doing around each run.
#
# usage: bench-dnx.sh OUT GPU_BIN CPU_BIN FRAMES.dnx...
#   GPU_BIN  decode_dnx built without features
#   CPU_BIN  decode_dnx built with `--features ffmpeg`
#   RUNS (5) runs per side per clip, REPEATS (5) passes over the packets per run
#   STREAMS (1) copies of the clip decoded at once in each run
#   GATE_SECONDS (900) how long to wait for an idle machine before each run
#
# A run starts once three samples two seconds apart show the GPU at most 5%
# busy, the CPUs at most 10% busy and no build, test, encode or CI job. If
# that never happens within GATE_SECONDS the run goes ahead and its `.gate`
# file says "NOT IDLE" with the reason, so the numbers can be set aside.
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
        grep -v -e pgrep -e bench-dnx | head -3)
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
    name=$(basename "$clip" .dnx)
    for run in $(seq "${RUNS:-5}"); do
        for side in cpu gpu; do
            tag="$out/$name.run$run.$side"
            if gate; then echo "idle" >"$tag.gate"; else echo "NOT IDLE: $(busy | tr '\n' ';')" >"$tag.gate"; fi
            snapshot "$tag.before.txt"
            bin=$gpu
            [ $side = cpu ] && bin=$cpu
            "$bin" --bench $side "${REPEATS:-5}" --streams "${STREAMS:-1}" "$clip" >"$tag.json" 2>"$tag.stderr"
            echo "exit $?" >>"$tag.gate"
            snapshot "$tag.after.txt"
            echo "$tag: $(tr '\n' ' ' <"$tag.gate")"
        done
    done
done
