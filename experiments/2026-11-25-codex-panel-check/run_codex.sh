#!/bin/bash
# run_codex.sh - ask Codex for panel polygons on every selected crop (2x image, high effort), 4 in parallel.
cd "$(dirname "$0")"
one() { n=$1; [ -s codex_raw/$n.json ] && return
  codex exec --skip-git-repo-check -s read-only -c model_reasoning_effort=high -i img2x/$n.png \
    --output-schema schema.json -o codex_raw/$n.json - < prompt2x.txt > codex_raw/$n.log 2>&1
  echo "done $n"; }
export -f one
tail -n +2 selection.csv | cut -d, -f1 | sed 's/\.png$//' | xargs -P 4 -I{} bash -c 'one {}'
echo ALL_DONE
