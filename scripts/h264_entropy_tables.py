#!/usr/bin/env python3
"""Write src/decoder/h264/entropy/spec_tables.rs from the text of the H.264 specification.

usage: pdftotext -layout T-REC-H.264-202108-S.pdf h264.txt
       scripts/h264_entropy_tables.py h264.txt > src/decoder/h264/entropy/spec_tables.rs
       cargo fmt

The PDF is Rec. ITU-T H.264 (08/2021), free from https://www.itu.int/rec/T-REC-H.264.
Every table is checked for its size before it is written, and the Rust tests check the
variable-length codes again. Nothing here comes from another decoder's source.
"""
import re
import sys

text = open(sys.argv[1], encoding="utf-8").read().replace("−", "-")
lines = text.split("\n")
# The list of tables ends well before the first clause.
CONTENTS = next(i for i, line in enumerate(lines) if re.fullmatch(r"1\s+Scope\s*", line))


def body(title, end):
    """The lines from the first line after the contents pages that starts with `title` to the
    next line matching `end`."""
    start = min(i for i, line in enumerate(lines) if i > CONTENTS and line.strip().startswith(title))
    stop = next(i for i in range(start + 1, len(lines)) if re.match(end, lines[i].strip()))
    return lines[start:stop]


def ints(line):
    tokens = line.split()
    return [int(t) for t in tokens] if tokens and all(re.fullmatch(r"-?\d+", t) for t in tokens) else None


# Tables 9-12 to 9-33: m and n of every context, for I slices and for cabac_init_idc 0 to 2.
VARIANTS = 4
mn = [dict() for _ in range(VARIANTS)]
region = body("Table 9-12 ", r"9\.3\.1\.2\s")
tables, current = [], None
for line in region:
    title = re.match(r"\s*Table 9-(\d+) ", line)
    if title:
        current = (int(title.group(1)), [])
        tables.append(current)
    elif current:
        current[1].append(line)
for number, rows in tables:
    if number >= 18:
        # One or two blocks side by side: ctxIdx, then m n for I and for each cabac_init_idc.
        for row in rows:
            values = ints(row)
            if values and len(values) in (9, 18):
                # A misprint in the 08/2021 text: Table 9-26 repeats 484 to 527 as 528 to 571,
                # and prints the partner of 497 as 641, which Table 9-27 defines.
                if number == 26 and values[0] == 497 and values[9] == 641:
                    values[9] = 541
                for at in range(0, len(values), 9):
                    for v in range(VARIANTS):
                        mn[v][values[at]] = (values[at + 1 + 2 * v], values[at + 2 + 2 * v])
            else:
                # Anything else that is all numbers would be a cell wrapped over two lines.
                assert not values or values in ([0, 1, 2], [0, 1, 2, 0, 1, 2]) or \
                    "H.264" in row or len(values) == 1 and values[0] > 200, (number, row)
        continue
    # A row of ctxIdx values, then an m row and an n row per slice kind. A narrow cell wraps
    # its digits over several lines, so a row is every line up to the next letter, and each
    # token goes to the ctxIdx column nearest to it.
    header, which, groups = None, None, []
    for row in rows:
        found = [(m.start() + len(m.group()) / 2, m.group()) for m in re.finditer(r"\S+", row)]
        words = [word for _, word in found]
        if header is None:
            if ints(row):
                header = [(x, int(word)) for x, word in found]
            continue
        if "H.264" in row:
            continue
        letter = next((i for i, word in enumerate(words) if word in ("m", "n")), None)
        if letter is not None:
            groups.append((words[letter], words[:letter], [{} for _ in header]))
            found = found[letter + 1:]
        elif not groups:
            continue
        for x, word in found:
            assert re.fullmatch(r"-?\d+|na", word), (number, row)
            column = min(range(len(header)), key=lambda c: abs(header[c][0] - x))
            groups[-1][2][column].setdefault("text", "")
            groups[-1][2][column]["text"] += word
    for (letter, label, m_cells), (other, _, n_cells) in zip(groups[::2], groups[1::2]):
        assert (letter, other) == ("m", "n"), number
        if not label:
            which = range(VARIANTS)
        elif label[0] == "I":
            which = [0]
        else:
            which = [1 + int(label[0])]
        for (_, ctx), m, n in zip(header, m_cells, n_cells):
            if m["text"] != "na":
                for v in which:
                    mn[v][ctx] = (int(m["text"]), int(n["text"]))
# Contexts 11 to 59 belong to P and B slices, and 276 is the terminating bin.
want = [c for c in range(1024) if not 11 <= c <= 59 and c != 276]
assert sorted(mn[0]) == want, "I"
for v in (1, 2, 3):
    assert sorted(mn[v]) == [c for c in range(1024) if c != 276], v

# Table 9-44: two blocks of pStateIdx and four ranges.
range_lps = {}
for row in body("Table 9-44 ", r"Table 9-45 "):
    values = ints(row)
    if values and len(values) in (5, 10):
        for at in range(0, len(values), 5):
            range_lps[values[at]] = values[at + 1:at + 5]
assert sorted(range_lps) == list(range(64)) and range_lps[63] == [2, 2, 2, 2]

# Table 9-45.
trans = {"transIdxLPS": [], "transIdxMPS": []}
for row in body("Table 9-45 ", r"9\.3\.3\.2\.2\s"):
    tokens = row.split()
    if tokens and tokens[0] in trans:
        trans[tokens[0]] += [int(t) for t in tokens[1:]]
assert all(len(v) == 64 for v in trans.values())

# Table 9-4: codeNum to coded_block_pattern, (a) with and (b) without separate chroma bits.
cbp = [ints(row) for row in body("Table 9-4 ", r"9\.1\.2\s|9\.2\s")]
cbp = [row for row in cbp if row and len(row) == 3]
assert [row[0] for row in cbp] == list(range(48)) + list(range(16))

# Table 9-43, frame coded: levelListIdx to ctxIdxInc of significant_coeff_flag and of
# last_significant_coeff_flag. The middle column is for field macroblocks.
sig8, last8 = {}, {}
for row in body("Table 9-43 ", r"Let numDecodAbsLevelEq1"):
    values = ints(row)
    if values and len(values) in (4, 8):
        for at in range(0, len(values), 4):
            sig8[values[at]], last8[values[at]] = values[at + 1], values[at + 3]
assert sorted(sig8) == list(range(63))


def cells(row):
    """Table cells: columns are two or more spaces apart, and a code may hold single spaces."""
    return [c.replace(" ", "") for c in re.split(r"\s{2,}", row.strip()) if c]


def code_rows(source, columns, labels):
    rows = []
    for row in source:
        c = cells(row)
        if len(c) > labels and all(re.fullmatch(r"\d+", x) for x in c[:labels]) and all(
                re.fullmatch(r"[01]+|-", x) for x in c[labels:]):
            codes = c[labels:]
            # A blank cell at the left of the run_before table stands for "-".
            codes = ["-"] * (columns - len(codes)) + codes
            assert len(codes) == columns, row
            rows.append(([int(x) for x in c[:labels]], codes))
    return rows


# Table 9-5: TrailingOnes, TotalCoeff, then one code per nC class.
coeff_token = [[] for _ in range(6)]
for (trailing, total), codes in code_rows(body("Table 9-5 ", r"9\.2\.2\s"), 6, 2):
    for column, code in enumerate(codes):
        if code != "-":
            coeff_token[column].append((trailing, total, code))
assert [len(c) for c in coeff_token] == [62, 62, 62, 62, 14, 30]


def by_column(rows, columns):
    out = [[] for _ in range(columns)]
    for (value,), codes in rows:
        for column, code in enumerate(codes):
            if code != "-":
                assert len(out[column]) == value
                out[column].append(code)
    return out


total_zeros = by_column(code_rows(body("Table 9-7 ", r"Table 9-8 "), 7, 1), 7) + by_column(
    code_rows(body("Table 9-8 ", r"Table 9-9 "), 8, 1), 8)
assert [len(c) for c in total_zeros] == [16 - i for i in range(15)]
dc = body("Table 9-9 ", r"Table 9-10 ")
split = next(i for i, row in enumerate(dc) if "(b)" in row)
total_zeros_2x2 = by_column(code_rows(dc[:split], 3, 1), 3)
total_zeros_2x4 = by_column(code_rows(dc[split:], 7, 1), 7)
assert [len(c) for c in total_zeros_2x2] == [4, 3, 2]
assert [len(c) for c in total_zeros_2x4] == [8 - i for i in range(7)]
run_before = by_column(code_rows(body("Table 9-10 ", r"9\.2\.4\s"), 7, 1), 7)
assert [len(c) for c in run_before] == [2, 3, 4, 5, 6, 7, 15]

out = ["//! Tables of Rec. ITU-T H.264 (08/2021), written by `scripts/h264_entropy_tables.py`",
       "//! from the text of the specification. Do not edit by hand.", "",
       "/// Tables 9-12 to 9-33: `[m, n]` per ctxIdx, for I slices and then for `cabac_init_idc`",
       "/// 0, 1 and 2. A context the slice type never uses is `[0, 0]`.",
       "pub(super) const CONTEXT_MN: [[[i8; 2]; 1024]; 4] = ["]
for v in range(VARIANTS):
    out.append("    [")
    for at in range(0, 1024, 8):
        out.append("        " + " ".join(
            "[%d, %d]," % mn[v].get(c, (0, 0)) for c in range(at, at + 8)))
    out.append("    ],")
out.append("];")


def array(doc, name, kind, values, per_line=16):
    out.extend(["", f"/// {doc}", f"pub(super) const {name}: [{kind}; {len(values)}] = ["])
    for at in range(0, len(values), per_line):
        out.append("    " + " ".join(f"{v}," for v in values[at:at + per_line]))
    out.append("];")


array("Table 9-44: `rangeTabLPS` by pStateIdx and qCodIRangeIdx.", "RANGE_TAB_LPS", "[u8; 4]",
      [str(range_lps[s]) for s in range(64)], 4)
array("Table 9-45: `transIdxLPS`.", "TRANS_IDX_LPS", "u8", trans["transIdxLPS"])
array("Table 9-45: `transIdxMPS`.", "TRANS_IDX_MPS", "u8", trans["transIdxMPS"])
array("Table 9-4 (a): coded_block_pattern by codeNum, `[Intra_4x4 or Intra_8x8, Inter]`, for\n"
      "/// ChromaArrayType 1 and 2.", "CBP_WITH_CHROMA", "[u8; 2]", [str(r[1:]) for r in cbp[:48]], 8)
array("Table 9-4 (b): the same for ChromaArrayType 0 and 3.", "CBP_LUMA_ONLY", "[u8; 2]",
      [str(r[1:]) for r in cbp[48:]], 8)
array("Table 9-43: ctxIdxInc of significant_coeff_flag in a frame coded 8x8 block.",
      "SIGNIFICANT_8X8", "u8", [sig8[i] for i in range(63)])
array("Table 9-43: ctxIdxInc of last_significant_coeff_flag in an 8x8 block.",
      "LAST_8X8", "u8", [last8[i] for i in range(63)])
out.extend(["", "/// Table 9-5: `(TrailingOnes, TotalCoeff, code)` for 0 <= nC < 2, 2 <= nC < 4,",
            "/// 4 <= nC < 8, 8 <= nC, nC == -1 and nC == -2.",
            "pub(super) const COEFF_TOKEN: [&[(u8, u8, &str)]; 6] = ["])
for column in coeff_token:
    out.append("    &[")
    for at in range(0, len(column), 4):
        out.append("        " + " ".join(f'({t}, {n}, "{c}"),' for t, n, c in column[at:at + 4]))
    out.append("    ],")
out.append("];")


def codes(doc, name, columns):
    out.extend(["", f"/// {doc}", f"pub(super) const {name}: [&[&str]; {len(columns)}] = ["])
    for column in columns:
        out.append("    &[" + ", ".join(f'"{c}"' for c in column) + "],")
    out.append("];")


codes("Tables 9-7 and 9-8: total_zeros codes of a 4x4 block, by tzVlcIndex - 1 and then by value.",
      "TOTAL_ZEROS", total_zeros)
codes("Table 9-9 (a): total_zeros codes of a 2x2 chroma DC block.", "TOTAL_ZEROS_2X2", total_zeros_2x2)
codes("Table 9-9 (b): total_zeros codes of a 2x4 chroma DC block.", "TOTAL_ZEROS_2X4", total_zeros_2x4)
codes("Table 9-10: run_before codes, by Min(zerosLeft, 7) - 1 and then by value.", "RUN_BEFORE",
      run_before)
print("\n".join(out))
