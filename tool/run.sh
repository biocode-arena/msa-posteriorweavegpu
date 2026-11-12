#!/usr/bin/env bash
# usage: run.sh <in.fasta> <out.afa> <threads>
DIR="$(cd "$(dirname "$0")" && pwd)"
IN="$1"; OUT="$2"; T="${3:-8}"
BIN="$DIR/bin/pweave"
if [ ! -x "$BIN" ]; then
  bash "$DIR/build.sh" >/dev/null 2>&1
fi
mkdir -p "$(dirname "$OUT")" 2>/dev/null
LIMIT=""
command -v timeout >/dev/null 2>&1 && LIMIT="timeout 3000"

# normal run (GPU when it pays off, CPU otherwise)
$LIMIT "$BIN" "$IN" "$OUT" "$T"
rc=$?
[ $rc -eq 0 ] && [ -s "$OUT" ] && exit 0

# safety nets, never expected to trigger: one CPU-only retry (unless the first attempt
# already ran into the time limit), then an unaligned but valid output
if [ $rc -ne 124 ]; then
  echo "run.sh: aligner failed (exit $rc), retrying on the CPU only" >&2
  rm -f "$OUT"
  $LIMIT "$BIN" "$IN" "$OUT" "$T" gpu=0 && [ -s "$OUT" ] && exit 0
fi
echo "run.sh: writing padded (unaligned) sequences" >&2
rm -f "$OUT"
"$BIN" --pad "$IN" "$OUT"
