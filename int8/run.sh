#!/bin/bash
# Simulate, score and save each conversation. Usage: run.sh s1 s2 ...   (needs $RUNS and $DRIVE, set by the notebook)
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE/../dmlsd-fdsm-code-main"
SIM=/content/venv/bin/python; PP=/content/venv-pp/bin/python; LOG=$RUNS/logs
mkdir -p "$LOG" "$DRIVE"
save() { rm -rf "$DRIVE/$1.tmp"; cp -r "$RUNS/$1" "$DRIVE/$1.tmp" && rm -rf "$DRIVE/$1" && mv "$DRIVE/$1.tmp" "$DRIVE/$1" && echo "saved $1 to Drive"; }
fail() { echo "$1 FAILED"; tail -25 "$2"; save logs; exit 1; }

for n in "$@"; do
  if [ ! -f "$RUNS/$n/manifest.json" ]; then
    SEED=${n//[^0-9]/} PYTHONPATH=src $PP -W ignore scripts/serve_duplex.py \
      --config "$HERE/configs/duplex.json" --adapter-dir "$HERE" > "$LOG/$n.server.log" 2>&1 &
    SERVER=$!
    until grep -q "server ready" "$LOG/$n.server.log"; do
      sleep 2; kill -0 $SERVER 2>/dev/null || fail "$n model server" "$LOG/$n.server.log"
    done
    $SIM -W ignore scripts/simulate.py --config "$HERE/configs/$n.json" --llm-config "$HERE/configs/llm.json" \
      --asr-config "$HERE/configs/asr.json" --output "$RUNS/$n" --episode-id "$n" > "$LOG/$n.sim.log" 2>&1 \
      || { kill $SERVER; fail "$n conversation" "$LOG/$n.sim.log"; }
    kill $SERVER; wait $SERVER 2>/dev/null
    save "$n"
  fi
  S=$RUNS/${n}_scores
  if [ ! -f "$S/scores.txt" ] || grep -q evaluator_error "$S/scores.txt"; then
    $SIM -W ignore "$HERE/score.py" "$RUNS/$n" > "$LOG/$n.scores.txt" 2> "$LOG/$n.score.log" || fail "$n scoring" "$LOG/$n.score.log"
    cp "$LOG/$n.scores.txt" "$S/scores.txt"; save "${n}_scores"; save logs
  fi
  cat "$S/scores.txt"
done
echo ALL DONE