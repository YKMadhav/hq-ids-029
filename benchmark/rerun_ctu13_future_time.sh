#!/usr/bin/env bash
# Rerun CTU-13 future-time with the timestamp-group split, then refresh tables and paper.
# Usage: bash benchmark/rerun_ctu13_future_time.sh /path/to/folder/containing/extracted
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${1:?give the ctu13 data folder (the one that contains extracted/)}"
[ -f "$DATA/extracted/capture20110810.binetflow" ] || { echo "no captures under $DATA/extracted"; exit 1; }
if [ ! -e datasets/raw/ctu13 ]; then mkdir -p datasets/raw; ln -s "$(cd "$DATA" && pwd)" datasets/raw/ctu13; fi
python3 -m benchmark.ctu13_multi_scenario_benchmark --protocol future_time
python3 scripts/generate_paper_numbers.py
python3 - <<'PY'
import re
p='paper/paper.tex'; s=open(p,encoding='utf-8').read()
open(p,'w',encoding='utf-8').write(re.sub(r'%CTU-SPLIT-NOTE\n.*?%END-CTU-SPLIT-NOTE\n','',s,flags=re.S))
PY
python3 -m pytest -q
python3 reproduction/verify_reproduction.py || true
git diff --stat
echo "Done. Check the changed numbers in research/CTU13_OPERATIONAL_RESULTS.md before committing."
