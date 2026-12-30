#!/usr/bin/env bash
set -euo pipefail
OUT="$(cd "$(dirname "$0")/.." && pwd)/tests/conformance"
if [ ! -s "$OUT/input/conformance/p0_01.j2k" ]; then
  tmp="$(mktemp -d)"
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/uclouvain/openjpeg-data "$tmp"
  git -C "$tmp" sparse-checkout set input/conformance baseline/conformance
  for dir in input baseline; do
    mkdir -p "$OUT/$dir"
    cp -R "$tmp/$dir/conformance" "$OUT/$dir/"
  done
  rm -rf "$tmp"
fi
if [ ! -s "$OUT/input/conformance/ds0_ht_01_b11.j2k" ]; then
  tmp="$(mktemp -d)"
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/osamu620/OpenHTJ2K "$tmp"
  git -C "$tmp" sparse-checkout set --no-cone '/conformance_data/ds*.j2k'
  cp "$tmp"/conformance_data/ds*.j2k "$OUT/input/conformance/"
  rm -rf "$tmp"
fi
if [ ! -d "$OUT/input/nonregression" ]; then
  tmp="$(mktemp -d)"
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/GrokImageCompression/grok-test-data "$tmp"
  {
    cut -d'|' -f2 "$OUT/../../crates/excalibur/tests/grok-decodes.txt" "$OUT/../../crates/excalibur-cli/tests/grok-encodes.txt" |
      grep '^nonregression/' | sort -u
    printf 'nonregression/%s\n' 'clusterfuzz-*' 'oom-*'
  } | sed 's#^#/input/#' | git -C "$tmp" sparse-checkout set --no-cone --stdin
  cp -R "$tmp/input/nonregression" "$OUT/input/"
  rm -rf "$tmp"
fi
echo "ISO/IEC 15444-4 conformance files in $OUT"
ls "$OUT/input/conformance" | wc -l
