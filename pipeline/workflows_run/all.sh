#!/bin/zsh
# The seven clips, one after another:   zsh pipeline/workflows_run/all.sh run1
cd "$(dirname "$0")/../.." && export KICK3D_KEYHELPER=${KICK3D_KEYHELPER:-http://127.0.0.1:8796}
for pair in pulisic:pulisic-bicycle-kick.mp4 ronaldo:Nt8198a0acA/source.f616.mp4 yamal:7fq5-PfVlCg/source.f299.mp4 seriea:4ow3pfN9g88/source.mp4 bellingham:yfbTTmvIGG0/source.mp4 vinicius:PfofPAS4M2I/source.mp4 debruyne:RNVDMLhgVbk/source.f137.mp4; do
  out=pipeline/workflows_run/out/$1/${pair%%:*}; mkdir -p $out
  pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/run.py video/${pair#*:} --out $out > $out/log.txt 2>&1; echo "${pair%%:*} exit $? $(tail -1 $out/events.jsonl | cut -c1-120)"
done
