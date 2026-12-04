"""Reduce ffmpeg trace_headers output for a VP9 stream to one line per frame
header, as the parser tests read it (src/decoder/vp9/stream_tests.rs).

Each line starts with the frame's size in bytes, then lists every syntax
element of its uncompressed header as `name=value`, in stream order, and ends
with `header_bits`, the position after the last element. A superframe index
follows its frames as an `S` line with `frames_in_superframe_minus_1` and the
frame sizes.

Usage (make_fixtures.sh does this):
    ffmpeg -i x.ivf -c copy -bsf:v trace_headers -f null - 2> x.trace
    python3 extract_trace.py x.trace > x.expected
"""

import re
import sys

LINE = re.compile(r"^\[trace_headers @ 0x[0-9a-f]+\] (.*)$")
ELEM = re.compile(r"^(\d+)\s+(\S+)\s+([01]+) = (-?\d+)$")
SKIP = {"trailing_zero_bit", "zero_bit"}


def main(path):
    out = []
    frame = None
    index = None

    def flush():
        nonlocal frame, index
        if frame is not None:
            out.append("F " + " ".join("%s=%s" % p for p in frame[1]) + " header_bits=%d" % frame[0])
        if index is not None:
            out.append("S " + " ".join("%s=%s" % p for p in index))
        frame = index = None

    for raw in open(path, errors="replace"):
        m = LINE.match(raw.rstrip("\n"))
        if not m:
            continue
        body = m.group(1).strip()
        e = ELEM.match(body)
        if not e:
            if body == "Frame":
                flush()
                frame = [0, []]
            elif body == "Superframe Index":
                flush()
                index = []
            continue
        pos, name, bits, value = int(e.group(1)), e.group(2), e.group(3), e.group(4)
        if index is not None:
            if name.startswith("frame_sizes") or name == "frames_in_superframe_minus_1":
                index.append((name, value))
        elif frame is not None and name not in SKIP:
            frame[0] = pos + len(bits)
            frame[1].append((name, value))
    flush()
    print("\n".join(out))


main(sys.argv[1])
