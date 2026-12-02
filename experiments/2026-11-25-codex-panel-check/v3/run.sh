#!/bin/bash
# run.sh - pass 1 (annotate quarter) then pass 2 (Codex sees its own polygons and corrects them), 6 quarters in parallel.
cd "$(dirname "$0")"
one() { n=$1
  [ -s raw/$n.json ] || codex exec --skip-git-repo-check -s read-only -c model_reasoning_effort=high -i q/$n.png \
      --output-schema ../schema.json -o raw/$n.json - < prompt_q.txt > raw/$n.log 2>&1
  [ -s raw/$n.json ] || { echo "FAIL1 $n"; return; }
  [ -s fix/$n.json ] && return
  polys=$(python overlay.py $n)
  python -c "import sys;t=open('prompt_fix.txt').read();sys.stdout.write(t.replace('{POLYS}',sys.argv[1]))" "$polys" > fix/$n.prompt
  codex exec --skip-git-repo-check -s read-only -c model_reasoning_effort=high -i overlay/$n.png \
      --output-schema ../schema.json -o fix/$n.json - < fix/$n.prompt > fix/$n.log 2>&1
  [ -s fix/$n.json ] && echo "done $n" || echo "FAIL2 $n"; }
export -f one
ls q | sed 's/\.png$//' | xargs -P 6 -I{} bash -c 'one {}'
echo ALL_DONE
