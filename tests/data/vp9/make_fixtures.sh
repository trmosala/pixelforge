#!/usr/bin/env bash
# Make the VP9 fixtures of tests/data/vp9 and their trace_headers expectations.
# Needs ffmpeg with libvpx-vp9 (made with ffmpeg 8.1.3, libvpx 1.15.0). Refuses to overwrite.
# usage: make_fixtures.sh <output directory>
set -euo pipefail
out=$1
here=$(cd "$(dirname "$0")" && pwd)
enc() { # name, frames, size, pixel format, encoder options...
  local name=$1 frames=$2 size=$3 pix=$4; shift 4
  [[ ! -e $out/$name.ivf ]] || { echo "$out/$name.ivf exists" >&2; exit 1; }
  local src=(-f lavfi -i "testsrc2=size=$size:rate=30" -frames:v "$frames" -pix_fmt "$pix")
  local common=(-c:v libvpx-vp9 -b:v 0 -crf 40 -g 12 -threads 1 -row-mt 0)
  if [[ " $* " == *" -pass2 "* ]]; then
    local opts=("${@/-pass2/}"); opts=(${opts[@]})
    ffmpeg -hide_banner -loglevel error -y "${src[@]}" "${common[@]}" "${opts[@]}" \
      -pass 1 -passlogfile "$out/$name" -f null -
    ffmpeg -hide_banner -loglevel error "${src[@]}" "${common[@]}" "${opts[@]}" \
      -pass 2 -passlogfile "$out/$name" "$out/$name.ivf"
    rm -f "$out/$name"-0.log
  else
    ffmpeg -hide_banner -loglevel error "${src[@]}" "${common[@]}" "$@" "$out/$name.ivf"
  fi
  ffmpeg -hide_banner -i "$out/$name.ivf" -c copy -bsf:v trace_headers -f null - 2> "$out/$name.trace"
  python3 "$here/extract_trace.py" "$out/$name.trace" > "$out/$name.expected"
  rm "$out/$name.trace"
}
# Hidden alt-refs in superframes, golden and alt-ref references, switchable filters.
enc altref 30 176x144 yuv420p -pass2 -auto-alt-ref 1 -lag-in-frames 16 -cpu-used 4
# Multi-layer alt-refs, which libvpx shows again with show_existing_frame.
enc multiarf 30 176x144 yuv420p -pass2 -auto-alt-ref 6 -lag-in-frames 25 -cpu-used 2
# One pass, no lag: every frame shown, fixed interpolation filters, cyclic-refresh segmentation.
enc realtime 30 176x144 yuv420p -deadline realtime -cpu-used 7 -lag-in-frames 0 -aq-mode 3
# Error resilient frames, which reset the loop filter deltas and never use the last frame's motion vectors.
enc errres 20 176x144 yuv420p -deadline realtime -cpu-used 7 -lag-in-frames 0 -error-resilient default
# Two tile columns and two tile rows, and a width that is not a multiple of eight.
enc tiles 12 580x290 yuv420p -deadline good -cpu-used 5 -tile-columns 1 -tile-rows 1
# Variance segmentation with a temporally predicted map, and lossless coding.
enc segments 24 176x144 yuv420p -pass2 -auto-alt-ref 1 -lag-in-frames 12 -aq-mode 1 -cpu-used 4
enc lossless 8 176x144 yuv420p -lossless 1 -crf 0 -cpu-used 5
# Three temporal layers. The top layer's frames refresh no reference slot.
enc layers 24 176x144 yuv420p -deadline realtime -cpu-used 7 -lag-in-frames 0 -b:v 200k \
  -ts-parameters ts_number_layers=3:ts_target_bitrate=100,150,200:ts_rate_decimator=4,2,1:ts_periodicity=4:ts_layer_id=0,2,1,2:ts_layering_mode=3
# An intra-only frame, rewritten from the second key frame of a one-frame-per-chunk stream.
enc plain 16 176x144 yuv420p -deadline good -cpu-used 5 -lag-in-frames 0 -g 8
python3 "$here/make_intra_only.py" "$out/plain.ivf" "$out/plain.expected" "$out/intraonly.ivf"
ffmpeg -hide_banner -i "$out/intraonly.ivf" -c copy -bsf:v trace_headers -f null - 2> "$out/intraonly.trace"
python3 "$here/extract_trace.py" "$out/intraonly.trace" > "$out/intraonly.expected"
rm "$out/intraonly.trace" "$out/plain.ivf" "$out/plain.expected"
# Profile 2, 4:2:0 at 10 bits. `profile2` was made when the decoder refused the profile.
enc profile2 4 176x144 yuv420p10le -cpu-used 5
# Profile 2 at 10 and at 12 bits with multi-layer alt-refs: hidden frames in superframes and
# show_existing_frame. The 10-bit stream is labelled BT.2020 NCL, color_space 5.
enc p2_10_multiarf 30 176x144 yuv420p10le -pass2 -auto-alt-ref 6 -lag-in-frames 25 -cpu-used 2 \
  -colorspace bt2020nc
enc p2_12_multiarf 30 176x144 yuv420p12le -pass2 -auto-alt-ref 6 -lag-in-frames 25 -cpu-used 2
# Lossless at 12 bits, and two tile columns and rows at 10.
enc p2_12_lossless 8 176x144 yuv420p12le -lossless 1 -crf 0 -cpu-used 5
enc p2_10_tiles 12 580x290 yuv420p10le -deadline good -cpu-used 5 -tile-columns 1 -tile-rows 1
# An intra-only frame of profile 2, which carries a colour configuration of its own.
enc plain12 16 176x144 yuv420p12le -deadline good -cpu-used 5 -lag-in-frames 0 -g 8
python3 "$here/make_intra_only.py" "$out/plain12.ivf" "$out/plain12.expected" "$out/p2_12_intraonly.ivf"
ffmpeg -hide_banner -i "$out/p2_12_intraonly.ivf" -c copy -bsf:v trace_headers -f null - 2> "$out/p2_12_intraonly.trace"
python3 "$here/extract_trace.py" "$out/p2_12_intraonly.trace" > "$out/p2_12_intraonly.expected"
rm "$out/p2_12_intraonly.trace" "$out/plain12.ivf" "$out/plain12.expected"
# Profiles the decoder refuses: 4:4:4 at 8 bits (1) and at 10 bits (3).
enc profile1 4 176x144 yuv444p -cpu-used 5
enc profile3 4 176x144 yuv444p10le -cpu-used 5
