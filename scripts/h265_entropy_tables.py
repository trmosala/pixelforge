#!/usr/bin/env python3
"""Write src/decoder/h265/entropy/spec_tables.rs from the text of the H.265 specification.

usage: pdftotext -layout T-REC-H.265-202407-S.pdf h265.txt
       scripts/h265_entropy_tables.py h265.txt > src/decoder/h265/entropy/spec_tables.rs
       cargo fmt

The PDF is Rec. ITU-T H.265 (V10, 07/2024), free from https://www.itu.int/rec/T-REC-H.265.
Every table is checked for its size before it is written. Nothing here comes from another
decoder's source.
"""
import re
import sys

lines = open(sys.argv[1], encoding="utf-8").read().replace("−", "-").split("\n")
# The list of tables ends before the first clause.
CONTENTS = next(i for i, line in enumerate(lines) if re.fullmatch(r"1\s+Scope\s*", line))


def body(title, end=r"Table \d+-\d+ "):
    """The lines after the title of a table, to the next line that starts with `end`."""
    start = next(i for i, line in enumerate(lines) if i > CONTENTS and line.strip().startswith(title))
    stop = next(i for i in range(start + 1, len(lines)) if re.match(end, lines[i].strip()))
    return lines[start + 1:stop]


def labelled(rows, label):
    """All numbers of the rows that start with `label`, in order."""
    out = []
    for row in rows:
        cells = row.split()
        if cells and cells[0].lower() == label.lower():
            out += [int(c) for c in cells[1:]]
    return out


# Table 9-4 names the tables and says which ctxIdx each initType uses. Each entry here is a
# syntax element as the shader indexes it: a name, its table, its values in initType 0, 1
# and 2 as (first ctxIdx, count), and None where I slices do not have the element.
ELEMENTS = [
    ("SAO_MERGE", 5, [(0, 1), (1, 1), (2, 1)]),
    ("SAO_TYPE", 6, [(0, 1), (1, 1), (2, 1)]),
    ("SPLIT_CU", 7, [(0, 3), (3, 3), (6, 3)]),
    ("BYPASS", 8, [(0, 1), (1, 1), (2, 1)]),
    ("SKIP", 9, [None, (0, 3), (3, 3)]),
    ("PRED_MODE", 10, [None, (0, 1), (1, 1)]),
    ("PART_MODE", 11, [(0, 1), (1, 4), (5, 4)]),
    ("PREV_INTRA", 12, [(0, 1), (1, 1), (2, 1)]),
    ("CHROMA_MODE", 13, [(0, 1), (1, 1), (2, 1)]),
    ("ROOT_CBF", 14, [None, (0, 1), (1, 1)]),
    ("MERGE_FLAG", 15, [None, (0, 1), (1, 1)]),
    ("MERGE_IDX", 16, [None, (0, 1), (1, 1)]),
    ("INTER_PRED", 17, [None, (0, 5), (5, 5)]),
    ("REF_IDX", 18, [None, (0, 2), (2, 2)]),
    ("MVP", 19, [None, (0, 1), (1, 1)]),
    ("SPLIT_TU", 20, [(0, 3), (3, 3), (6, 3)]),
    ("CBF_LUMA", 21, [(0, 2), (2, 2), (4, 2)]),
    ("CBF_CHROMA", 22, [(0, 4), (4, 4), (8, 4)]),
    ("CBF_CHROMA_4", 22, [(12, 1), (13, 1), (14, 1)]),
    ("MVD", 23, [None, (0, 2), (2, 2)]),
    ("QP_DELTA", 24, [(0, 2), (2, 2), (4, 2)]),
    ("TSKIP", 25, [(0, 1), (1, 1), (2, 1)]),
    ("TSKIP_CHROMA", 25, [(3, 1), (4, 1), (5, 1)]),
    ("LAST_X", 26, [(0, 18), (18, 18), (36, 18)]),
    ("LAST_Y", 27, [(0, 18), (18, 18), (36, 18)]),
    ("CSBF", 28, [(0, 4), (4, 4), (8, 4)]),
    ("SIG", 29, [(0, 42), (42, 42), (84, 42)]),
    ("GREATER1", 30, [(0, 24), (24, 24), (48, 24)]),
    ("GREATER2", 31, [(0, 6), (6, 6), (12, 6)]),
    ("CHROMA_QP_FLAG", 34, [(0, 1), (1, 1), (2, 1)]),
    ("CHROMA_QP_IDX", 35, [(0, 1), (1, 1), (2, 1)]),
]
SIZES = {5: 3, 6: 3, 7: 9, 8: 3, 9: 6, 10: 2, 11: 9, 12: 3, 13: 3, 14: 2, 15: 2, 16: 2, 17: 10,
         18: 4, 19: 2, 20: 9, 21: 6, 22: 15, 23: 4, 24: 6, 25: 6, 26: 54, 27: 54, 28: 12,
         29: 132, 30: 72, 31: 18, 34: 3, 35: 3}
init = {n: labelled(body(f"Table 9-{n} – Values"), "initValue") for n in SIZES}
for n, size in SIZES.items():
    assert len(init[n]) == size, f"Table 9-{n} has {len(init[n])} values, not {size}"

print("//! Tables of Rec. ITU-T H.265 (V10, 07/2024), written by `scripts/h265_entropy_tables.py`")
print("//! from the text of the specification. Do not edit.\n")
offset, values, names = 0, [[], [], []], []
for name, table, ranges in ELEMENTS:
    count = max(r[1] for r in ranges if r)
    for init_type, r in enumerate(ranges):
        # 154 is what the tables give a context without a better guess.
        row = init[table][r[0]:r[0] + r[1]] if r else []
        values[init_type] += row + [154] * (count - len(row))
    names.append((name, offset))
    offset += count
assert all(len(v) == offset for v in values)
print("/// Where the contexts of each syntax element start, as `C_` constants of the shader.")
listed = ", ".join(f'("{name}", {at})' for name, at in names)
print(f"#[cfg(test)]\npub(super) const ELEMENTS: [(&str, usize); {len(names)}] = [{listed}];")
print(f"/// Context variables of a slice.\n#[cfg(test)]\npub(super) const CONTEXTS: usize = {offset};")
print("/// initValue of every context, by initType (Tables 9-5 to 9-35).")
print(f"pub(super) const INIT_VALUES: [[u8; {offset}]; 3] = {values};".replace("'", ""))

# Table 9-52: two halves side by side, pStateIdx then four ranges.
ranges = {}
for row in body("Table 9-52 ", r"Table 9-53 "):
    cells = row.split()
    if len(cells) == 10 and all(c.isdigit() for c in cells):
        for half in (cells[:5], cells[5:]):
            ranges[int(half[0])] = [int(c) for c in half[1:]]
assert sorted(ranges) == list(range(64))
print("/// rangeTabLps by pStateIdx and qRangeIdx (Table 9-52).")
print(f"pub(super) const RANGE_TAB_LPS: [[u8; 4]; 64] = {[ranges[i] for i in range(64)]};")
for label, name in (("transIdxLps", "TRANS_IDX_LPS"), ("transIdxMps", "TRANS_IDX_MPS")):
    row = labelled(body("Table 9-53 ", r"9\.3\.4\.3\.3"), label)
    assert len(row) == 64
    print(f"/// {label} by pStateIdx (Table 9-53).\npub(super) const {name}: [u8; 64] = {row};")
row = next(r for r in body("Table 9-50 ") if r.strip().startswith("ctxIdxMap"))
row = [int(c) for c in row.split("]")[1].split()]
assert len(row) == 15
print(f"/// ctxIdxMap (Table 9-50).\npub(super) const CTX_IDX_MAP: [u8; 15] = {row};")
# Table 8-3: modeIdx 0 to 2 map to themselves, then 3 to 17 and 18 to 34.
rows = [r.split() for r in body("Table 8-3 ", r"8\.4\.4 ") if r.strip().startswith("IntraPredModeC")]
modes = [0, 1, 2] + [int(c) for c in rows[0][2:]] + [int(c) for c in rows[1][1:]]
assert rows[0][1] == "X" and len(modes) == 35
print("/// IntraPredModeC by modeIdx when ChromaArrayType is 2 (Table 8-3).")
print(f"pub(super) const CHROMA_422_MODE: [u8; 35] = {modes};")
