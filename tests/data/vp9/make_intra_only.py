"""Turn the second key frame of a VP9 IVF stream into an intra-only frame.

libvpx as ffmpeg drives it does not write intra-only frames, so this rewrites
one. A key frame and an intra-only frame code their blocks the same way
(`FrameIsIntra`); only the uncompressed header differs. The key frame becomes
a hidden intra-only frame that refreshes all eight reference slots and resets
all four probability contexts (`reset_frame_context` 3), as a key frame does,
followed in the same superframe by a `show_existing_frame` of slot 0.

The stream must be profile 0, one frame per chunk, with the key frame's
`render_and_frame_size_different` 0. `header_bits` of each frame comes from
the `.expected` file extract_trace.py wrote for the input.

Usage: make_intra_only.py in.ivf in.expected out.ivf
"""

import struct
import sys


def bits_of(data, count):
    return [(data[i >> 3] >> (7 - (i & 7))) & 1 for i in range(count)]


def number(value, width):
    return [(value >> (width - 1 - i)) & 1 for i in range(width)]


def pack(bits):
    bits = bits + [0] * (-len(bits) % 8)
    return bytes(sum(b << (7 - i) for i, b in enumerate(bits[n:n + 8])) for n in range(0, len(bits), 8))


def main(source, expected, target):
    data = open(source, "rb").read()
    header_len = struct.unpack_from("<H", data, 6)[0]
    frames = []
    pos = header_len
    while pos + 12 <= len(data):
        size, pts = struct.unpack_from("<IQ", data, pos)
        frames.append((pts, data[pos + 12:pos + 12 + size]))
        pos += 12 + size
    lines = [l.split() for l in open(expected) if l.startswith("F ")]
    assert len(lines) == len(frames), "one frame per chunk expected"
    keys = [i for i, l in enumerate(lines) if "frame_type=0" in l]
    at = keys[1]
    fields = dict(w.split("=") for w in lines[at][1:])
    assert fields["profile_low_bit"] == fields["profile_high_bit"] == "0"
    assert fields["render_and_frame_size_different"] == "0"
    header_bits = int(fields["header_bits"])
    pts, frame = frames[at]
    old = bits_of(frame, header_bits)
    error_resilient = old[7]
    # marker, profile, show_existing_frame 0, frame_type 1, show_frame 0, error_resilient_mode,
    # intra_only 1, reset_frame_context 3, sync code, refresh_frame_flags, frame_size onwards.
    new = old[:5] + [1, 0, error_resilient, 1]
    if not error_resilient:
        new += [1, 1]
    new += old[8:32] + number(0xFF, 8) + old[36:]
    hidden = pack(new) + frame[(header_bits + 7) // 8:]
    shown = bytes([0x88])  # marker, profile 0, show_existing_frame of slot 0
    marker = 0xC0 | (1 << 3) | 1  # two frames, two-byte sizes
    assert len(hidden) < 65536
    chunk = hidden + shown + bytes([marker]) + struct.pack("<HH", len(hidden), len(shown)) + bytes([marker])
    frames[at] = (pts, chunk)
    with open(target, "xb") as out:
        out.write(data[:header_len])
        for pts, frame in frames:
            out.write(struct.pack("<IQ", len(frame), pts) + frame)


main(*sys.argv[1:])
