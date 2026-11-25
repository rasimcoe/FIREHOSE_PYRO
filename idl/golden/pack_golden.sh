#!/usr/bin/env bash
# Package one night's golden reduction for FIREHOSE_PYRO regression tests.
#
# Usage: pack_golden.sh <name> <redux_dir> <raw_dir> [<notes_file>]
#
#   <name>       short label, e.g. 2014oct_A0V_qso
#   <redux_dir>  the IDL FIREHOSE reduction directory (contains Flat/, Arcs/, Object/, Final/, firestrct.fits)
#   <raw_dir>    the raw data directory used for the reduction
#   <notes_file> optional text file describing GUI choices made during the run
#
# Requires FIRE_GOLDEN_DIR to point at the dump directory used during the run.
# Produces <name>.tar.gz in the current directory. Raw frames are included by
# default so the bundle is self-contained; set SKIP_RAW=1 to leave them out
# (then list the raw files in the notes so they can be fetched separately).
set -euo pipefail

if [[ $# -lt 3 ]]; then
  sed -n '2,15p' "$0"; exit 2
fi
name=$1; redux=$2; raw=$3; notes=${4:-}
: "${FIRE_GOLDEN_DIR:?set FIRE_GOLDEN_DIR to the dump directory used during the run}"

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
out="$stage/$name"
mkdir -p "$out"

echo "Copying reduction directory..."
cp -R "$redux" "$out/redux"
echo "Copying golden dumps..."
cp -R "$FIRE_GOLDEN_DIR" "$out/dumps"
if [[ "${SKIP_RAW:-0}" != "1" ]]; then
  echo "Copying raw frames..."
  cp -R "$raw" "$out/raw"
fi
[[ -n "$notes" ]] && cp "$notes" "$out/NOTES.txt"

{
  echo "name: $name"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host: $(uname -a)"
  echo "FIRE_DIR: ${FIRE_DIR:-unset}"
  [[ -n "${FIRE_DIR:-}" ]] && echo "firehose_commit: $(git -C "$FIRE_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
  for v in XIDL_DIR IDLUTILS_DIR; do
    d=${!v:-}
    echo "$v: ${d:-unset}"
    if [[ -n "$d" ]]; then
      echo "${v}_version: $( (git -C "$d" rev-parse HEAD || svnversion "$d") 2>/dev/null || echo unknown)"
    fi
  done
  echo "IDL_PATH: ${IDL_PATH:-unset}"
} > "$out/PROVENANCE.txt"

tar -C "$stage" -czf "$name.tar.gz" "$name"
echo "Wrote $(pwd)/$name.tar.gz ($(du -h "$name.tar.gz" | cut -f1))"
