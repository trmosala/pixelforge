#!/usr/bin/env bash
# The streams of tests/h264_entropy.rs: small x264 encodes that between them use every
# branch of the slice data syntax the entropy parser reads. Needs an ffmpeg with libx264
# built for 8 and 10 bits. Run from this directory; it overwrites the fixtures.
set -euo pipefail
ffmpeg=${FFMPEG:-ffmpeg}

encode() { # NAME FRAMES SIZE PIXEL_FORMAT NOISE X264_PARAMS [ENCODER_ARGS...]
    local name=$1 frames=$2 size=$3 format=$4 noise=$5 params=$6
    shift 6
    "$ffmpeg" -hide_banner -nostdin -loglevel error -y -f lavfi \
        -i "testsrc2=s=$size:r=30,noise=alls=$noise:allf=t,format=$format" -frames:v "$frames" \
        -c:v libx264 -preset medium -threads 1 -x264-params "$params" "$@" -f h264 "$name.264"
}

# Every inter partition size, four references, both cabac_init_idc values above zero.
encode high422_10_cabac 8 320x240 yuv422p10le 8 "partitions=all:ref=4:bframes=3:cabac-idc=1" -crf 20
encode high10_420_cabac_idc2 12 320x240 yuv420p10le 8 "partitions=all:ref=4:bframes=3:cabac-idc=2:8x8dct=0" -crf 24
encode high422_10_cavlc_slices 8 320x240 yuv422p10le 8 "cabac=0:slices=3:partitions=all:ref=4:bframes=3" -crf 20
# 4:4:4 codes Cb and Cr as luma is coded, with coded_block_flag for 8x8 blocks under CABAC.
encode high444_10_cabac 10 320x240 yuv444p10le 8 "partitions=all:ref=3:bframes=2" -crf 20
encode high444_cavlc 10 320x240 yuv444p 8 "cabac=0:partitions=all:ref=3:bframes=2" -crf 20
# No chroma at all.
encode high_mono_cabac 8 320x240 gray 8 "bframes=2" -crf 22
encode high_mono_cavlc 8 320x240 gray10le 8 "cabac=0:bframes=2" -crf 22
# All-intra at a low quantizer, then noise that x264 codes as I_PCM, which is smaller.
encode high422_10_intra_cabac 2 176x144 yuv422p10le 12 "keyint=1:slices=2" -qp 8
encode high422_10_intra_cavlc 2 176x144 yuv422p10le 12 "keyint=1:cabac=0" -qp 8
pcm() { # NAME PIXEL_FORMAT CABAC: noise over the left half only, so I_PCM sits beside coded macroblocks
    "$ffmpeg" -hide_banner -nostdin -loglevel error -y -f lavfi \
        -i "testsrc2=s=96x64:r=30,split[a][b];[a]noise=alls=100:allf=t,crop=48:64:0:0[n];[b][n]overlay=0:0,format=$2" \
        -frames:v 3 -c:v libx264 -preset medium -threads 1 -x264-params "psy=0:bframes=1:keyint=2:cabac=$3" \
        -qp 6 -f h264 "$1.264"
}
pcm pcm_cabac yuv420p 1
pcm pcm_422_10_cavlc yuv422p10le 0
pcm pcm_444_10_cabac yuv444p10le 1
# Fields, which the parser refuses.
encode interlaced 4 320x240 yuv420p 8 "tff=1" -crf 24
ls -l -- *.264
