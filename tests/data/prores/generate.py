#!/usr/bin/env python3
"""Write short, deterministic MOV fixtures for the compute ProRes decoder."""
import argparse
import array
from pathlib import Path
import shlex
import subprocess
import sys


def generate(directory, name, profile, encoder, width, height, quantizer, alpha=0):
    # Odd widths exercise the last chroma sample and the short macroblock row.
    half = profile < 4
    fmt = "yuva444p10le" if alpha else "yuv422p10le" if half else "yuv444p10le"
    samples = array.array("H")
    for frame in range(3):
        for plane in range(4 if alpha else 3):
            cols = (width + 1) // 2 if half and plane in (1, 2) else width
            for y in range(height):
                for x in range(cols):
                    if plane == 3:
                        # Varying slopes and repeated values, including long runs.
                        v = (x * (frame + 1) + 37 * y) % 1024 if y % 9 else 1023
                    else:
                        v = 64 + (9*x + 31*y + 173*plane + 71*frame) % 877
                    samples.append(v)
    if sys.byteorder != "little":
        samples.byteswap()
    cmd = ["/usr/bin/ffmpeg", "-nostdin", "-loglevel", "error", "-n",
           "-f", "rawvideo", "-pixel_format", fmt, "-video_size", f"{width}x{height}",
           "-framerate", "24", "-i", "pipe:0", "-c:v", encoder, "-profile:v", str(profile),
           "-qscale:v", str(quantizer)]
    if alpha:
        cmd += ["-alpha_bits", str(alpha)]
    cmd += [str(directory / f"{name}.mov")]
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, input=samples.tobytes(), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(("proxy", "lt", "422", "hq", "4444", "xq")):
        generate(directory, "odd-" + name, i, "prores_ks", 131, 35, (2, 5, 9)[i % 3])
    generate(directory, "aw-hq", 3, "prores_aw", 190, 54, 6)
    for bits in (8, 16):
        generate(directory, f"alpha-{bits}", 4, "prores_ks", 131, 32, 4, bits)
        generate(directory, f"xq-alpha-{bits}", 5, "prores_ks", 98, 54, 4, bits)
