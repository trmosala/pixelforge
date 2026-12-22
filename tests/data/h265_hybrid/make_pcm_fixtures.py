#!/usr/bin/env python3
"""Small streams of I_PCM pictures for what x265 never writes. Usage: make_pcm_fixtures.py

Every coding tree block is one 16x16 I_PCM coding unit, 4:2:0 with 8 bits, and loop filtered.
"""


class Bits:
    def __init__(self):
        self.bits = []

    def u(self, count, value):
        self.bits += [value >> i & 1 for i in range(count - 1, -1, -1)]

    def flags(self, text):
        self.bits += [int(c) for c in text]

    def ue(self, *values):
        for value in values:
            self.u(2 * (value + 1).bit_length() - 1, value + 1)

    def se(self, *values):
        for value in values:
            self.ue(2 * value - 1 if value > 0 else -2 * value)

    def align(self):
        self.bits += [0] * (-len(self.bits) % 8)

    def nal(self, kind):
        payload, zeros = bytearray(), 0
        for i in range(0, len(self.bits), 8):
            byte = int("".join(map(str, self.bits[i : i + 8])), 2)
            if zeros >= 2 and byte <= 3:
                payload.append(3)
                zeros = 0
            payload.append(byte)
            zeros = zeros + 1 if byte == 0 else 0
        return bytes([0, 0, 0, 1, kind << 1, 1]) + bytes(payload)


class Arithmetic:
    """The encoder of 9.3.5, for the bins these streams have."""

    # rangeTabLps of the first two states that split_cu_flag has at a quantizer of 32 and of 51.
    LPS = {
        1: (128, 167, 197, 227),
        2: (128, 158, 187, 216),
        7: (100, 122, 144, 166),
        8: (95, 116, 137, 158),
    }

    def __init__(self, out, qp):
        # 9-4 to 9-7 for initValue 139.
        self.out, self.state = out, 63 - ((-5 * qp >> 4) + 72)
        self.start()

    def start(self):
        self.low, self.range, self.first, self.outstanding = 0, 510, True, 0

    def put(self, bit):
        if not self.first:
            self.out.u(1, bit)
        self.first = False
        self.out.flags(str(1 - bit) * self.outstanding)
        self.outstanding = 0

    def renormalize(self):
        while self.range < 256:
            if self.low < 256:
                self.put(0)
            elif self.low >= 512:
                self.low -= 512
                self.put(1)
            else:
                self.low -= 256
                self.outstanding += 1
            self.low, self.range = self.low << 1, self.range << 1

    def not_split(self):
        """split_cu_flag 0, which is the more probable bin at the quantizers used."""
        self.range -= self.LPS[self.state][self.range >> 6 & 3]
        self.state += 1
        self.renormalize()

    def terminate(self, bit):
        self.range -= 2
        if bit:
            self.low, self.range = self.low + self.range, 2
        self.renormalize()
        if bit:
            self.put(self.low >> 9 & 1)
            self.out.u(2, self.low >> 7 & 3 | 1)
            self.out.align()
            self.start()


def profile(b):
    # Main, level 1.
    b.u(8, 1)
    b.u(32, 0x60000000)
    b.flags("1001" + "0" * 44)
    b.u(8, 30)


def parameter_sets(blocks, transform, qp=32, cb_offset=0, tc_offset=0, reorder=0):
    """`transform` is the logarithm of the largest one's size."""
    vps, sps, pps = Bits(), Bits(), Bits()
    vps.u(16, 0b0000_11_000000_000_1)
    vps.u(16, 0xFFFF)
    profile(vps)
    vps.flags("1")
    vps.ue(1, reorder, 0)
    vps.u(6, 0)
    vps.ue(0)
    vps.flags("001")
    sps.u(8, 1)
    profile(sps)
    sps.ue(0, 1, 16 * blocks, 16)
    sps.flags("0")
    sps.ue(0, 0, 4)
    sps.flags("1")
    sps.ue(1, reorder, 0)
    # Coding blocks of 8 to 16, transforms of 4 and up.
    sps.ue(0, 1, 0, transform - 2, 0, 0)
    # No scaling lists, asymmetric partitions or SAO; PCM of 8 bits from 8x8 to 16x16, filtered.
    sps.flags("0001" + "0111" * 2)
    sps.ue(0, 1)
    sps.flags("0")
    sps.ue(0)
    sps.flags("000001")
    pps.ue(0, 0)
    # output_flag_present_flag alone.
    pps.flags("0100000")
    pps.ue(0, 0)
    pps.se(qp - 26)
    pps.flags("000")
    pps.se(cb_offset, 0)
    pps.flags("00000001" + "00")
    pps.se(0, tc_offset)
    pps.flags("00")
    pps.ue(0)
    pps.flags("001")
    for b in (vps, sps, pps):
        b.align()
    return vps.nal(32) + sps.nal(33) + pps.nal(34)


def idr(blocks, qp=32, shown=True):
    """`blocks` have the samples of a row of luma, and the levels of Cb and Cr."""
    b = Bits()
    # The first slice segment, no_output_of_prior_pics_flag 0, parameter set 0, an I slice,
    # pic_output_flag, slice_qp_delta 0, byte_alignment().
    b.flags("10")
    b.ue(0, 2)
    b.u(1, shown)
    b.se(0)
    b.flags("1")
    b.align()
    arithmetic = Arithmetic(b, qp)
    for i, (row, cb, cr) in enumerate(blocks):
        arithmetic.not_split()
        arithmetic.terminate(1)
        for sample in row * 16 + [cb] * 64 + [cr] * 64:
            b.u(8, sample)
        arithmetic.terminate(int(i == len(blocks) - 1))
    return b.nal(19)


def write(name, stream):
    with open(f"{name}.265", "wb") as file:
        file.write(stream)


# A coding unit larger than the largest transform, with a step in its middle.
write("pcm_inner_edge", parameter_sets(1, 3) + idr([([100] * 8 + [104] * 8, 128, 128)]))
# An edge whose chroma quantizer goes past the end of Table 8-10.
write(
    "pcm_chroma_edge",
    parameter_sets(2, 4, qp=51, cb_offset=12, tc_offset=-6)
    + idr([([100] * 16, 96, 128), ([100] * 16, 160, 128)], qp=51),
)
# A picture that waits for others to be shown before it, then a sequence that starts with one
# that is not shown.
write(
    "hidden_idr",
    parameter_sets(1, 4, reorder=1)
    + idr([([50] * 16, 128, 128)])
    + idr([([200] * 16, 128, 128)], shown=False),
)
