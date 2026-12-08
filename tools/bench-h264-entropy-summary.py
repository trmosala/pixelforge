#!/usr/bin/env python3
"""Summarize a bench-h264-entropy.sh directory and read the three gates of the spike.

usage: bench-h264-entropy-summary.py OUT [CLIP...]   (default: every clip found)

A clip's frame rate is the number after its line count and "p" in its name, as in
`intra422-2160p30-cabac`.
Side B's figure for a clip is the lowest, over its counts in flight, of the median of its
runs' elapsed time per picture. The gates compare it with the frame period and with side
A's planes-ready time at its better thread count, and take the key picture latency from
the runs with one picture in flight on the 2160-line clips.
"""
import glob
import json
import os
import re
import statistics
import sys

out = sys.argv[1]
clips = sys.argv[2:] or sorted({os.path.basename(p).split(".run")[0] for p in glob.glob(f"{out}/*.json")})


def band(value, proceed, kill):
    return "continue" if value <= proceed else "kill" if value > kill else "user decides"


def load(clip, config):
    paths = sorted(glob.glob(f"{out}/{clip}.run*.{config}.json"))
    gates = [open(p[:-5] + ".gate").read() for p in paths]
    good = [g.startswith("idle") and "exit 0" in g for g in gates]
    runs = [json.loads(open(p).read() or "null") for p, ok in zip(paths, gates) if "exit 0" in ok]
    return runs, f"{sum(good)} of {len(paths)}"


def spread(values):
    return f"{statistics.median(values):.3f} ({min(values):.3f}–{max(values):.3f})"


def p95(runs, key):
    frames = sorted(v for r in runs for v in r[key]["all"])
    return frames[max(0, -(-len(frames) * 95 // 100) - 1)]


print("| Clip | Side | Elapsed per picture, ms: median of runs (min–max) | Interval between pictures ready, ms: median of run medians (min–max) | p95 of all intervals | Idle runs that exited 0 |")
print("| --- | --- | ---: | ---: | ---: | --- |")
bands = []
notes = []
for clip in clips:
    period = 1000 / int(re.search(r"\d+p(\d+)", clip).group(1))
    configs = sorted({p.rsplit(".", 2)[1] for p in glob.glob(f"{out}/{clip}.run*.json")},
                     key=lambda c: (c[:3], int(c[3:])))
    sides = {}
    for config in configs:
        runs, idle = load(clip, config)
        if not runs:
            print(f"| {clip} | {config} | no run exited 0 | | | {idle} |")
            continue
        elapsed = [r["per_picture_ms"] for r in runs]
        medians = [r["frame_ms"]["median"] for r in runs]
        sides[config] = (statistics.median(elapsed), statistics.median(medians), runs)
        label = (f"A, FFmpeg CPU with {config[3:]} frame threads, and upload" if config.startswith("cpu")
                 else f"B, entropy pass, {config[3:]} in flight")
        print(f"| {clip} | {label} | {spread(elapsed)} | {spread(medians)} | {p95(runs, 'frame_ms'):.3f} | {idle} |")
    a = min((v for c, v in sides.items() if c.startswith("cpu")), key=lambda v: v[1], default=None)
    b = min(((c, v) for c, v in sides.items() if c.startswith("gpu")), key=lambda cv: cv[1][0], default=None)
    if not a or not b:
        continue
    share, ratio, elapsed_ratio = b[1][0] / period, b[1][0] / a[1], b[1][0] / a[0]
    line = (f"{clip}: B is {b[1][0]:.3f} ms a picture at {b[0][3:]} in flight, {100 * share:.0f}% of the "
            f"{period:.3f} ms frame period ({band(share, 0.5, 1.0)}); {ratio:.2f} times A's planes-ready "
            f"{a[1]:.3f} ms ({band(ratio, 2, 8)}), and {elapsed_ratio:.2f} times A's elapsed {a[0]:.3f} ms a "
            f"picture ({band(elapsed_ratio, 2, 8)})")
    bands += [band(share, 0.5, 1.0), band(ratio, 2, 8), band(elapsed_ratio, 2, 8)]
    if "2160p" in clip and "gpu1" in sides:
        keys = [r["key_latency_ms"]["median"] for r in sides["gpu1"][2]]
        latency = statistics.median(keys)
        worst = max(v for r in sides["gpu1"][2] for v in r["key_latency_ms"]["all"])
        line += (f"; key picture latency {latency:.1f} ms, runs {min(keys):.1f}–{max(keys):.1f}, slowest "
                 f"picture {worst:.1f} ({band(latency, 250, 1000)})")
        bands.append(band(latency, 250, 1000))
    notes.append(line)
print()
for line in notes:
    print("- " + line)
verdict = "Kill" if "kill" in bands else "Continue" if bands and set(bands) == {"continue"} else "The user decides"
print(f"\nVerdict by the frozen gates: {verdict}")
