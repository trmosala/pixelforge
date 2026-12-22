#!/usr/bin/env python3
"""Rewrite x264 streams into the long-GOP fixtures x264 cannot make itself: picture order
count type 1, wrapping frame_num and picture order count, long-term references with every
memory management operation, reference list modification and explicit weighted
bi-prediction. Only parameter sets and slice headers change; the slice data is copied, so
each fixture still decodes, though not to the picture x264 meant. Run from this directory
with an ffmpeg with libx264; it overwrites the fixtures."""
import os, subprocess, sys

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")


class Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def u(self, n):
        v = 0
        for _ in range(n):
            v = v << 1 | (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1
            self.pos += 1
        return v

    def ue(self):
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
        return (1 << zeros) - 1 + self.u(zeros)

    def se(self):
        v = self.ue()
        return (v + 1) // 2 if v & 1 else -(v // 2)

    def rest(self):
        """The bits left, as a list."""
        return [self.u(1) for _ in range(len(self.data) * 8 - self.pos)]

    def syntax(self):
        """The bits left before rbsp_trailing_bits."""
        bits = self.rest()
        while bits.pop() == 0:
            pass
        return bits


class Writer:
    def __init__(self):
        self.bits = []

    def u(self, n, v):
        self.bits += [(v >> (n - 1 - i)) & 1 for i in range(n)]

    def ue(self, v):
        n = (v + 1).bit_length()
        self.u(n - 1, 0)
        self.u(n, v + 1)

    def se(self, v):
        self.ue(2 * v - 1 if v > 0 else -2 * v)

    def trailing(self):
        self.bits.append(1)
        self.u(-len(self.bits) % 8, 0)
        return self.bytes()

    def bytes(self):
        assert len(self.bits) % 8 == 0
        return Writer.pack(self.bits)

    @staticmethod
    def pack(bits):
        bits = bits + [0] * (-len(bits) % 8)
        return bytes(int("".join(map(str, bits[i : i + 8])), 2) for i in range(0, len(bits), 8))


def nal_units(stream):
    starts = []
    i = 0
    while (i := stream.find(b"\x00\x00\x01", i)) >= 0:
        starts.append(i + 3)
        i += 3
    ends = [s - 3 for s in starts[1:]] + [len(stream)]
    return [stream[s:e].rstrip(b"\x00") if e < len(stream) else stream[s:e] for s, e in zip(starts, ends)]


def unescape(payload):
    out, zeros = bytearray(), 0
    for b in payload:
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def escape(rbsp):
    out, zeros = bytearray(), 0
    for b in rbsp:
        if zeros >= 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def parse_sps(r):
    s = {"profile": r.u(8), "constraints": r.u(8), "level": r.u(8), "id": r.ue(), "chroma": 1}
    if s["profile"] in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135):
        s["chroma"] = r.ue()
        assert s["chroma"] != 3 or r.u(1) == 0, "separate colour planes"
        s["depths"] = (r.ue(), r.ue())
        s["bypass"] = r.u(1)
        assert r.u(1) == 0, "scaling matrices"
    s["log2_frame_num"] = r.ue() + 4
    s["poc_type"] = r.ue()
    if s["poc_type"] == 0:
        s["log2_lsb"] = r.ue() + 4
    elif s["poc_type"] == 1:
        s["always_zero"] = r.u(1)
        s["offset_non_ref"], s["offset_bottom"] = r.se(), r.se()
        s["cycle"] = [r.se() for _ in range(r.ue())]
    s["refs"] = r.ue()
    s["gaps"] = r.u(1)
    s["size"] = (r.ue(), r.ue())
    assert r.u(1) == 1, "frames only"
    s["direct_8x8"] = r.u(1)
    s["crop"] = [r.ue() for _ in range(4)] if r.u(1) else None
    s["vui"] = r.syntax()  # vui_parameters_present_flag and the VUI
    return s


def set_dec_frame_buffering(vui, frames):
    """Returns the VUI bits with max_dec_frame_buffering set, x264's VUI having no HRD."""
    r = Reader(Writer.pack(vui + [1]))
    u = r.u
    assert u(1), "a VUI"
    if u(1) and u(8) == 255:
        u(32)
    if u(1):
        u(1)
    if u(1):
        u(4)
        if u(1):
            u(24)
    if u(1):
        r.ue(), r.ue()
    if u(1):
        u(65)
    assert u(1) == 0 and u(1) == 0, "HRD parameters"
    u(1)
    assert u(1), "a bitstream restriction"
    u(1)
    for _ in range(5):
        r.ue()
    start = r.pos
    r.ue()
    w = Writer()
    w.bits = vui[:start]
    w.ue(frames)
    return w.bits + vui[r.pos :]


def write_sps(s):
    w = Writer()
    w.u(8, s["profile"]), w.u(8, s["constraints"]), w.u(8, s["level"]), w.ue(s["id"])
    if "depths" in s:
        w.ue(s["chroma"])
        if s["chroma"] == 3:
            w.u(1, 0)
        w.ue(s["depths"][0]), w.ue(s["depths"][1]), w.u(1, s["bypass"]), w.u(1, 0)
    w.ue(s["log2_frame_num"] - 4)
    w.ue(s["poc_type"])
    if s["poc_type"] == 0:
        w.ue(s["log2_lsb"] - 4)
    elif s["poc_type"] == 1:
        w.u(1, s["always_zero"]), w.se(s["offset_non_ref"]), w.se(s["offset_bottom"])
        w.ue(len(s["cycle"]))
        for o in s["cycle"]:
            w.se(o)
    w.ue(s["refs"]), w.u(1, s["gaps"]), w.ue(s["size"][0]), w.ue(s["size"][1])
    w.u(1, 1), w.u(1, s["direct_8x8"])
    w.u(1, s["crop"] is not None)
    for c in s["crop"] or []:
        w.ue(c)
    w.bits += s["vui"]
    return w.trailing()


def parse_pps(r):
    p = {"id": r.ue(), "sps": r.ue(), "cabac": r.u(1), "bottom": r.u(1)}
    assert r.ue() == 0, "slice groups"
    p["active"] = (r.ue() + 1, r.ue() + 1)
    p["weighted"], p["bipred"] = r.u(1), r.u(2)
    p["qp"], p["qs"], p["cqp"] = r.se(), r.se(), r.se()
    p["deblocking"], p["constrained"], p["redundant"] = r.u(1), r.u(1), r.u(1)
    p["rest"] = r.syntax()
    return p


def write_pps(p):
    w = Writer()
    w.ue(p["id"]), w.ue(p["sps"]), w.u(1, p["cabac"]), w.u(1, p["bottom"]), w.ue(0)
    w.ue(p["active"][0] - 1), w.ue(p["active"][1] - 1)
    w.u(1, p["weighted"]), w.u(2, p["bipred"])
    w.se(p["qp"]), w.se(p["qs"]), w.se(p["cqp"])
    w.u(1, p["deblocking"]), w.u(1, p["constrained"]), w.u(1, p["redundant"])
    w.bits += p["rest"]
    return w.trailing()


def parse_weights(r, h, chroma, lists):
    t = {"denoms": [r.ue(), r.ue() if chroma else 0], "lists": []}
    for n in h["active"][:lists]:
        entries = []
        for _ in range(n):
            luma = (r.se(), r.se()) if r.u(1) else None
            colour = [(r.se(), r.se()) for _ in range(2)] if chroma and r.u(1) else None
            entries.append((luma, colour))
        t["lists"].append(entries)
    return t


def write_weights(w, t, chroma):
    w.ue(t["denoms"][0])
    if chroma:
        w.ue(t["denoms"][1])
    for entries in t["lists"]:
        for luma, colour in entries:
            w.u(1, luma is not None)
            for v in luma or ():
                w.se(v)
            if chroma:
                w.u(1, colour is not None)
                for pair in colour or ():
                    w.se(pair[0]), w.se(pair[1])


def parse_slice(r, nal, sps, pps):
    h = {"first": r.ue(), "type": r.ue(), "pps": r.ue()}
    kind = h["type"] % 5
    h["frame_num"] = r.u(sps["log2_frame_num"])
    if nal["type"] == 5:
        h["idr_id"] = r.ue()
    if sps["poc_type"] == 0:
        h["lsb"] = r.u(sps["log2_lsb"])
        assert not pps["bottom"]
    elif sps["poc_type"] == 1 and not sps["always_zero"]:
        h["delta"] = r.se()
    assert not pps["redundant"]
    if kind == 1:
        h["spatial"] = r.u(1)
    h["active"] = list(pps["active"])
    h["override"] = kind in (0, 1) and r.u(1)
    if h["override"]:
        h["active"] = [r.ue() + 1, r.ue() + 1 if kind == 1 else pps["active"][1]]
    lists = {0: 1, 1: 2}.get(kind, 0)
    h["modifications"] = []
    for _ in range(lists):
        ops = []
        if r.u(1):
            while (idc := r.ue()) != 3:
                ops.append((idc, r.ue()))
        h["modifications"].append(ops)
    if (pps["weighted"] and kind == 0) or (pps["bipred"] == 1 and kind == 1):
        h["weights"] = parse_weights(r, h, sps["chroma"] != 0, lists)
    if nal["ref_idc"]:
        if nal["type"] == 5:
            h["no_output"], h["long_term"] = r.u(1), r.u(1)
        else:
            h["mmco"] = None
            if r.u(1):
                h["mmco"] = []
                while (op := r.ue()) != 0:
                    h["mmco"].append((op, *[r.ue() for _ in range({1: 1, 2: 1, 3: 2, 4: 1, 5: 0, 6: 1}[op])]))
    if pps["cabac"] and kind != 2:
        h["cabac_init"] = r.ue()
    h["qp_delta"] = r.se()
    if pps["deblocking"]:
        h["deblock"] = [r.ue()]
        if h["deblock"][0] != 1:
            h["deblock"] += [r.se(), r.se()]
    return h


def write_slice(w, h, nal, sps, pps):
    kind = h["type"] % 5
    w.ue(h["first"]), w.ue(h["type"]), w.ue(h["pps"])
    w.u(sps["log2_frame_num"], h["frame_num"])
    if nal["type"] == 5:
        w.ue(h["idr_id"])
    if sps["poc_type"] == 0:
        w.u(sps["log2_lsb"], h["lsb"])
    elif sps["poc_type"] == 1 and not sps["always_zero"]:
        w.se(h["delta"])
    if kind == 1:
        w.u(1, h["spatial"])
    if kind in (0, 1):
        w.u(1, h["override"])
        if h["override"]:
            w.ue(h["active"][0] - 1)
            if kind == 1:
                w.ue(h["active"][1] - 1)
    for ops in h["modifications"]:
        w.u(1, bool(ops))
        if ops:
            for idc, v in ops:
                w.ue(idc), w.ue(v)
            w.ue(3)
    if (pps["weighted"] and kind == 0) or (pps["bipred"] == 1 and kind == 1):
        write_weights(w, h["weights"], sps["chroma"] != 0)
    if nal["ref_idc"]:
        if nal["type"] == 5:
            w.u(1, h["no_output"]), w.u(1, h["long_term"])
        else:
            w.u(1, h["mmco"] is not None)
            if h["mmco"] is not None:
                for op in h["mmco"]:
                    for v in op:
                        w.ue(v)
                w.ue(0)
    if pps["cabac"] and kind != 2:
        w.ue(h["cabac_init"])
    w.se(h["qp_delta"])
    if pps["deblocking"]:
        w.ue(h["deblock"][0])
        for v in h["deblock"][1:]:
            w.se(v)


def rewrite(stream, sps_edit, pps_edit, slice_edit):
    """Rewrites every parameter set and slice header through the edit callbacks, which
    change the parsed fields in place. Returns the new stream."""
    out, spss, ppss, old = [], {}, {}, {}
    picture = -1
    for unit in nal_units(stream):
        nal = {"ref_idc": unit[0] >> 5 & 3, "type": unit[0] & 31}
        rbsp = unescape(unit[1:])
        r = Reader(rbsp)
        if nal["type"] == 7:
            s = parse_sps(r)
            old[s["id"]] = dict(s)
            sps_edit(s)
            spss[s["id"]] = s
            rbsp = write_sps(s)
        elif nal["type"] == 8:
            p = parse_pps(r)
            ppss[p["id"], "old"] = dict(p)
            pps_edit(p)
            ppss[p["id"]] = p
            rbsp = write_pps(p)
        elif nal["type"] in (1, 5):
            r2 = Reader(rbsp)
            r2.ue(), r2.ue()
            pid = r2.ue()
            p_old, p = ppss[pid, "old"], ppss[pid]
            s_old, s = old[p_old["sps"]], spss[p["sps"]]
            h = parse_slice(r, nal, s_old, p_old)
            if h["first"] == 0:
                picture += 1
            slice_edit(h, nal, picture, s, p)
            w = Writer()
            write_slice(w, h, nal, s, p)
            if p["cabac"]:
                while r.pos % 8:
                    assert r.u(1) == 1
                w.u(-len(w.bits) % 8, 0xFF)
                w.bits += r.rest()
                rbsp = w.bytes()
            else:
                w.bits += r.syntax()
                rbsp = w.trailing()
        out.append(b"\x00\x00\x00\x01" + bytes([unit[0]]) + escape(rbsp))
    return b"".join(out)


def encode(frames, fmt, params, qp=26):
    return subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-f", "lavfi",
         "-i", f"testsrc2=s=176x144:r=30,noise=alls=6:allf=t,format={fmt}", "-frames:v", str(frames),
         "-c:v", "libx264", "-preset", "medium", "-threads", "1", "-qp", str(qp),
         "-x264-params", params, "-f", "h264", "-"],
        check=True, capture_output=True).stdout


def poc_type_1():
    """4:2:2 10-bit CABAC, one non-reference B between references, temporal direct and
    implicit weights. Picture order count type 1 with an uneven cycle and a per-slice
    delta, frame_num wrapping every 16 references, and one P picture kept as a long-term
    reference from early on, so later B pictures meet it in both lists."""
    def sps(s):
        assert s["poc_type"] == 0
        s.update(poc_type=1, always_zero=0, offset_non_ref=-2, offset_bottom=0, cycle=[3, 5], log2_frame_num=4)
        del s["log2_lsb"]
        # The long-term picture takes a place, so temporal direct keeps every reference
        # the colocated picture used.
        s["refs"] += 1
        s["vui"] = set_dec_frame_buffering(s["vui"], s["refs"])

    def slice_(h, nal, picture, s, p):
        h["frame_num"] %= 16
        del h["lsb"]
        h["delta"] = 0 if nal["ref_idc"] else 1
        if picture == 3:
            assert h["type"] % 5 == 0 and nal["ref_idc"], "picture 3 is a P reference"
            h["mmco"] = [(4, 1), (6, 0)]

    return rewrite(encode(40, "yuv422p10le", "keyint=60:bframes=1:b-pyramid=none:b-adapt=0:ref=3:direct=temporal:weightb=1", 38),
                   sps, lambda p: None, slice_)


def poc_wrap_explicit():
    """4:2:0 10-bit CAVLC, a B pyramid, spatial direct and weighted P. The picture order
    count wraps every 32, and every B slice carries explicit weights for both lists."""
    seed = [1]

    def rand(lo, hi):
        seed[0] = seed[0] * 1103515245 + 12345 & 0x7FFFFFFF
        return lo + seed[0] % (hi - lo + 1)

    def sps(s):
        assert s["poc_type"] == 0
        s["log2_lsb"] = 5

    def pps(p):
        p["bipred"] = 1

    def slice_(h, nal, picture, s, p):
        h["lsb"] %= 32
        if h["type"] % 5 != 1:
            return
        def entry():
            luma = (rand(20, 44), rand(-12, 12)) if rand(0, 3) else None
            colour = [(rand(4, 12), rand(-8, 8)) for _ in range(2)] if rand(0, 3) else None
            return luma, colour
        h["weights"] = {"denoms": [5, 3], "lists": [[entry() for _ in range(n)] for n in h["active"]]}

    return rewrite(encode(48, "yuv420p10le", "keyint=60:bframes=3:b-pyramid=normal:b-adapt=0:ref=4:cabac=0:weightp=2", 38),
                   sps, pps, slice_)


def long_term():
    """4:2:0 8-bit CABAC, P pictures only with one reference each. Four references are
    held, and the headers use every memory management operation, a long-term IDR picture,
    and list modification by short-term difference both ways, wrapping included, and by
    long-term number, so the one reference each picture uses is not always the last."""
    # Per picture: list modification as (how, value) and the marking operations, where
    # ("short", d) removes the picture d back and ("short", d, i) makes it long-term i.
    plan = {
        3: {"mmco": [(4, 2), (6, 0)]},
        5: {"modify": ("long", 0)},
        6: {"modify": ("short", 2)},
        8: {"mmco": [("short", 2, 1)]},
        9: {"modify": ("long", 1)},
        10: {"modify": ("wrap", 2)},
        12: {"mmco": [(2, 0)]},
        13: {"mmco": [("short", 1)]},
        14: {"modify": ("short", 3)},
        16: {"mmco": [(5,)]},
        20: {"mmco": [(4, 1), (6, 0)]},
        22: {"modify": ("long", 0)},
        26: {"mmco": [(4, 0)]},
        27: {"modify": ("wrap", 3)},
        32: {"long_term_idr": True},
        34: {"modify": ("long", 0)},
        35: {"mmco": [(4, 2), ("short", 1, 1)]},
        36: {"modify": ("long", 1)},
        37: {"mmco": [(6, 0)]},
        38: {"modify": ("long", 0)},
        40: {"modify": ("wrap", 2)},
    }
    state = {}

    def sps(s):
        s.update(refs=4, log2_frame_num=4, vui=[0])  # no VUI

    def slice_(h, nal, picture, s, p):
        step = plan.get(picture, {})
        assert h["first"] == 0, "one slice a picture"
        if nal["type"] == 5:
            state.update(base=picture, short=[], long={})
            h["long_term"] = int(step.get("long_term_idr", False))
        cur = picture - state["base"]
        h["frame_num"] = cur % 16
        if "modify" in step:
            how, v = step["modify"]
            if how == "long":
                assert v in state["long"], (picture, state)
                h["modifications"] = [[(2, v)]]
            else:
                assert cur - v in state["short"], (picture, v, state)
                # Short-term picture numbers here are frame_num less the distance back.
                h["modifications"] = [[(0, v - 1)] if how == "short" else [(1, 16 - v - 1)]]
        if nal["type"] == 5:
            state["long" if h["long_term"] else "short"] = {0: 0} if h["long_term"] else [0]
            return
        mmco = [op if op[0] != "short" else (1, op[1] - 1) if len(op) == 2 else (3, op[1] - 1, op[2])
                for op in step.get("mmco", [])]
        own = None
        for op in mmco:
            if op[0] == 1:
                state["short"].remove(cur - op[1] - 1)
            elif op[0] == 2:
                del state["long"][op[1]]
            elif op[0] == 3:
                state["short"].remove(cur - op[1] - 1)
                state["long"][op[2]] = cur - op[1] - 1
            elif op[0] == 4:
                state["long"] = {k: v for k, v in state["long"].items() if k < op[1]}
            elif op[0] == 5:
                state.update(short=[], long={}, base=picture)
                cur = 0
            elif op[0] == 6:
                own = op[1]
        # Keep at most four references, as the sliding window would.
        if len(state["short"]) + len(state["long"]) + (own not in state["long"]) > 4:
            oldest = state["short"].pop(0)
            if mmco:
                mmco.append((1, picture - state["base"] - oldest - 1))
        h["mmco"] = mmco or None
        if own is None:
            state["short"].append(cur)
        else:
            state["long"][own] = cur

    return rewrite(encode(48, "yuv420p", "keyint=32:min-keyint=32:scenecut=0:bframes=0:ref=1"),
                   sps, lambda p: None, slice_)


if __name__ == "__main__":
    for name, make in [("inter_poc1_422_10_cabac", poc_type_1), ("inter_poc_wrap_explicit_420_10_cavlc", poc_wrap_explicit),
                       ("inter_long_term_420_cabac", long_term)]:
        with open(f"{name}.264", "wb") as f:
            f.write(make())
        print(name)
