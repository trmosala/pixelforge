#!/usr/bin/env bash
# The streams of tests/h265_hybrid.rs: small x265 encodes that between them use the slice
# data syntax and the substreams the entropy decoder reads, but tiles and dependent slice
# segments, which x265 cannot write. Needs an ffmpeg with libx265 built for 8 and 10 bits.
# Run from this directory; it overwrites the fixtures.
#
# symbols.txt has what the parser of the entropy spike (`strand-hevc-entropy-spike`,
# `tools/entropy_host.cpp`) reads from each picture of these and of the streams above this
# directory: substreams, coding tree blocks, checksum, bins and coefficient sum.
set -euo pipefail
ffmpeg=${FFMPEG:-ffmpeg}

encode() { # NAME FRAMES SIZE PIXEL_FORMAT NOISE X265_PARAMS
    "$ffmpeg" -hide_banner -nostdin -loglevel error -y -f lavfi \
        -i "testsrc2=s=$3:r=30,noise=alls=$5:allf=t,format=$4" -frames:v "$2" \
        -c:v libx265 -preset medium -x265-params "log-level=error:pools=2:frame-threads=1:info=0:$6" -f hevc "$1.265"
}

# Wavefront rows, and the same pictures as one substream each.
encode wpp_422_10 8 416x240 yuv422p10le 8 "wpp=1:crf=20:bframes=3"
encode nowpp_422_10 8 416x240 yuv422p10le 8 "wpp=0:crf=20:bframes=3"
# Rows of 16x16 units, where a row waits for the one above far more often, and three slices.
encode wpp_422_10_ctu16_slices 6 416x240 yuv422p10le 8 "wpp=1:ctu=16:max-tu-size=16:slices=3:crf=22"
# All-intra near the bit rates of a camera: long levels, and the 4:2:2 chroma scans.
encode wpp_422_10_intra 2 416x240 yuv422p10le 12 "wpp=1:keyint=1:qp=6"
# Asymmetric partitions, transform skip, scaling lists and a quantizer per 8x8 group.
encode tools_422_10 6 416x240 yuv422p10le 8 "wpp=1:ctu=32:amp=1:rect=1:tskip=1:scaling-list=default:qg-size=8:aq-mode=2:crf=24"
# cu_transquant_bypass_flag for every coding unit.
encode lossless_422_10 2 208x120 yuv422p10le 4 "wpp=1:lossless=1"
encode wpp_420 6 416x240 yuv420p 8 "wpp=1:crf=24"
encode mono 4 416x240 gray 8 "wpp=1:crf=24"
ls -l -- *.265
