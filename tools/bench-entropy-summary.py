#!/usr/bin/env python3
"""Summarize a bench-entropy.sh directory and read the three gates of the spike.

usage: bench-entropy-summary.py OUT [CLIP...]   (default: every clip found)

A clip's frame rate is the number after its line count and "p" in its name, as in
`intra422-2160p30-cabac`.
Side B's figure for a clip is the lowest, over its counts in flight, of the median of its
runs' elapsed time per picture. The gates compare it with the frame period and with side
A's planes-ready time at its better thread count, and take the key picture latency from
the runs with one picture in flight on the 2160-line clips. A's elapsed time per picture
is printed beside its planes-ready time and decides nothing.

The verdict is the protocol's only for all its clips (six of H.264, or eight of H.265), five
runs of each of the five configurations, every run started idle and exited 0. Anything less
(fewer clips, RUNS set to another number of rounds, a run that was not idle) prints the bands
as measured, and the last line says what is missing.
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
    return runs, good


def spread(values):
    return f"{statistics.median(values):.3f} ({min(values):.3f}–{max(values):.3f})"


def p95(runs, key):
    frames = sorted(v for r in runs for v in r[key]["all"])
    return frames[max(0, -(-len(frames) * 95 // 100) - 1)]


print("| Clip | Side | Elapsed per picture, ms: median of runs (min–max) | Interval between pictures ready, ms: median of run medians (min–max) | p95 of all intervals | Idle runs that exited 0 |")
print("| --- | --- | ---: | ---: | ---: | --- |")
bands = []
notes = []
RUNS = int(os.environ.get("RUNS", 5))
CONFIGS = ["cpu16", "cpu32", "gpu1", "gpu4", "gpu8"]
# The clips of the protocol notes: H.264's of 2026-12-08 and H.265's of 2026-12-21.
H265 = [f"{kind}422-{size}-{wpp}" for kind in ("intra", "longgop") for size in ("1080p60", "2160p30")
        for wpp in ("wpp", "nowpp")]
H264 = ["intra422-1080p60-cabac", "intra422-1080p60-cavlc-10slices", "intra422-2160p30-cabac",
        "intra422-2160p30-cavlc-8slices", "longgop10-1080p60", "longgop10-2160p30"]
PROTOCOL = H265 if set(clips) & set(H265) else H264
missing = [f"no runs of {clip}" for clip in PROTOCOL if clip not in clips]
if RUNS != 5:
    missing.append(f"{RUNS} rounds, where the protocol has 5")
not_idle, total, latencies = 0, 0, []
for clip in clips:
    period = 1000 / int(re.search(r"\d+p(\d+)", clip).group(1))
    configs = sorted({p.rsplit(".", 2)[1] for p in glob.glob(f"{out}/{clip}.run*.json")},
                     key=lambda c: (c[:3], int(c[3:])))
    sides = {}
    missing += [f"{clip} has no {config} run" for config in CONFIGS if config not in configs]
    for config in configs:
        runs, good = load(clip, config)
        idle = f"{sum(good)} of {len(good)}"
        total += len(good)
        not_idle += len(good) - sum(good)
        if len(runs) != RUNS:
            missing.append(f"{clip} {config} has {len(runs)} of {RUNS} runs")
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
            f"picture, which decides nothing")
    bands += [band(share, 0.5, 1.0), band(ratio, 2, 8)]
    if "2160p" in clip and "gpu1" in sides and all(r["key_latency_ms"] for r in sides["gpu1"][2]):
        keys = [r["key_latency_ms"]["median"] for r in sides["gpu1"][2]]
        latencies.append(clip)
        latency = statistics.median(keys)
        worst = max(v for r in sides["gpu1"][2] for v in r["key_latency_ms"]["all"])
        line += (f"; key picture latency {latency:.1f} ms, runs {min(keys):.1f}–{max(keys):.1f}, slowest "
                 f"picture {worst:.1f} ({band(latency, 250, 1000)})")
        bands.append(band(latency, 250, 1000))
    notes.append(line)
print()
for line in notes:
    print("- " + line)
missing += [f"{clip} has no key picture latency" for clip in clips if "2160p" in clip and clip not in latencies]
verdict = "Kill" if "kill" in bands else "Continue" if bands and set(bands) == {"continue"} else "The user decides"
if missing:
    print(f"\nNo verdict: the runs are incomplete ({'; '.join(missing[:6])}). The bands above would give: {verdict}")
elif not_idle:
    print(f"\nBands as measured: {verdict}. Not the protocol's verdict: {not_idle} of {total} runs did not start "
          "idle and exit 0, and by the protocol such a run is not a result.")
else:
    print(f"\nVerdict by the frozen gates: {verdict}")
