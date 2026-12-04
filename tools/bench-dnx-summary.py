#!/usr/bin/env python3
"""Summarize a bench-dnx.sh directory: per clip and side, the median of the
per-run medians, their range, and the 95th percentile over all frames.

usage: bench-dnx-summary.py OUT [CLIP...]   (default: every clip found)

The crossover test at the end is the one this was written for: the GPU side
wins a clip only if its median is lower and the two ranges of per-run medians
do not overlap.
"""
import glob
import json
import os
import statistics
import sys

out = sys.argv[1]
clips = sys.argv[2:] or sorted({os.path.basename(p).split(".run")[0] for p in glob.glob(f"{out}/*.json")})


def column(runs, key):
    medians = [r[key]["median"] for r in runs]
    frames = sorted(v for r in runs for v in r[key]["all"])
    p95 = frames[max(0, -(-len(frames) * 95 // 100) - 1)]
    return statistics.median(medians), min(medians), max(medians), p95


print("| Clip | Side | Runs | Frame time: median of run medians (min–max) | p95 | Decode only: median (min–max) | p95 | Idle before every run |")
print("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
verdicts = []
for clip in clips:
    sides = {}
    for side in ("cpu", "gpu"):
        paths = sorted(glob.glob(f"{out}/{clip}.run*.{side}.json"))
        runs = [json.load(open(p)) for p in paths]
        gates = [open(p[:-5] + ".gate").read().startswith("idle") for p in paths]
        frame, decode = column(runs, "frame_ms"), column(runs, "decode_ms")
        sides[side] = frame
        label = "A, FFmpeg CPU + upload" if side == "cpu" else "B, compute + GPU copy"
        idle = "yes" if all(gates) else f"NO ({gates.count(False)} of {len(gates)} not idle)"
        print(
            f"| {clip} ({runs[0]['width']}x{runs[0]['height']}, {runs[0].get('streams', 1)} x {runs[0]['frames']} frames) | {label} | {len(runs)} "
            f"| {frame[0]:.3f} ({frame[1]:.3f}–{frame[2]:.3f}) | {frame[3]:.3f} "
            f"| {decode[0]:.3f} ({decode[1]:.3f}–{decode[2]:.3f}) | {decode[3]:.3f} | {idle} |"
        )
    a, b = sides["cpu"], sides["gpu"]
    wins = b[0] < a[0] and b[2] < a[1]
    verdicts.append(wins)
    print(f"\n{clip}: B median {b[0]:.3f} ms against A {a[0]:.3f} ms; ranges "
          f"{'do not overlap' if b[2] < a[1] or a[2] < b[1] else 'overlap'}; B {'wins' if wins else 'does not win'}.\n", file=sys.stderr)
print(f"\nB wins every clip listed: {'yes' if all(verdicts) else 'no'}")
