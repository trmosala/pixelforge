#!/usr/bin/env bash
# The timing runs of the H.264 and H.265 entropy spikes: FFmpeg's whole decode and upload
# against the entropy pass alone, interleaved, with a record of what else the machine was doing.
#
# usage: bench-entropy.sh OUT GPU_BIN CPU_BIN CLIP...
#   GPU_BIN  h264_entropy or h265_entropy, for the clips, built without features
#   CPU_BIN  the same built with `--features ffmpeg`
#   RUNS (5) rounds per clip. A round is CONFIGS, in order
#   CONFIGS ("cpu:16 cpu:32 gpu:1 gpu:4 gpu:8") side and FFmpeg threads or pictures in flight
#   GATE_SECONDS (900) how long to wait for an idle machine before each run
#   GPU_GATE_SECONDS (GATE_SECONDS) how long to go on waiting for the GPU alone
#   LOCK  a file to hold with flock for each round, where other jobs share the GPU
#
# A run starts once three samples two seconds apart show the GPU at most 5% busy, the CPUs
# at most 10% busy and no build, test, encode or CI job using CPU time: a job that waits
# for LOCK is not running. If that never happens within GATE_SECONDS the run goes ahead
# and its `.gate` file says "NOT IDLE" with the reason, so the numbers can be set aside.
# A desktop session can keep the GPU above 5% for as long as it draws. Once everything but
# the GPU has been quiet for three samples the gate waits GPU_GATE_SECONDS more, then lets
# the run go, marked "NOT IDLE" with the GPU's reading. `.pmon.txt` has what each process
# did on the GPU during the run. `bench-entropy-summary.py OUT` reads the result.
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
ticks() { # "pid ticks" of CPU time for each build, test, encode or CI process
    local pid
    for pid in $(pgrep -f 'cargo( |$)|rustc|/deps/|/release/|/debug/|Runner\.Worker|ffmpeg|ffprobe'); do
        [ -r "/proc/$pid/stat" ] && echo "$pid $(sed 's/.*) //' "/proc/$pid/stat" | awk '{ print $12 + $13 }')"
    done 2>/dev/null
}
busy() { # prints why the machine is not idle, or nothing
    local util procs load before
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    before=$(ticks)
    load=$(cpu_busy)
    # Those of them that used CPU time during that second.
    procs=$(awk 'NR == FNR { was[$1] = $2; next } ($1 in was) && $2 > was[$1] { print $1 }' \
        <(echo "$before") <(ticks) | head -3 | xargs -r ps -o pid=,args= -p | cut -c1-160)
    [ "${util:-100}" -gt 5 ] && echo "GPU ${util}% busy"
    [ "$load" -gt 10 ] && echo "CPUs ${load}% busy"
    [ -n "$procs" ] && echo "running: $procs"
}
gate() {
    local deadline=$((SECONDS + ${GATE_SECONDS:-900})) idle=0 quiet=0 gpu_deadline=0 why
    while [ $SECONDS -lt $deadline ]; do
        why=$(busy)
        if [ -z "$why" ]; then
            idle=$((idle + 1))
            [ $idle -ge 3 ] && return 0
        else
            idle=0
        fi
        if [ -n "$(grep -v '^GPU ' <<<"$why")" ]; then
            quiet=0
        else
            quiet=$((quiet + 1))
            [ $quiet -eq 3 ] && gpu_deadline=$((SECONDS + ${GPU_GATE_SECONDS:-${GATE_SECONDS:-900}}))
            [ $quiet -ge 3 ] && [ $SECONDS -ge $gpu_deadline ] && return 1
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
    name=$(basename "${clip%.*}")
    for run in $(seq "${RUNS:-5}"); do
        if [ -n "${LOCK:-}" ]; then
            exec 9>>"$LOCK"
            flock 9
        fi
        for config in ${CONFIGS:-cpu:16 cpu:32 gpu:1 gpu:4 gpu:8}; do
            side=${config%:*} count=${config#*:}
            tag="$out/$name.run$run.$side$count"
            if gate; then echo "idle" >"$tag.gate"; else echo "NOT IDLE: $(busy | tr '\n' ';')" >"$tag.gate"; fi
            snapshot "$tag.before.txt"
            bin=$gpu
            [ "$side" = cpu ] && bin=$cpu
            nvidia-smi pmon -d 2 -s u >"$tag.pmon.txt" 2>&1 &
            "$bin" --bench "$side" "$count" "$clip" >"$tag.json" 2>"$tag.stderr"
            echo "exit $?" >>"$tag.gate"
            kill $! 2>/dev/null
            snapshot "$tag.after.txt"
            echo "$(date +%T) $tag: $(tr '\n' ' ' <"$tag.gate" | cut -c1-200)"
        done
        [ -n "${LOCK:-}" ] && exec 9>&-
    done
done
