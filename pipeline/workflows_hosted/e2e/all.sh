#!/bin/zsh
# All seven clips, one at a time. all.sh FOLDER-UNDER-out
cd "${0:h}/../../.."
export KICK3D_KEYHELPER=http://127.0.0.1:8796
for x in yamal:7fq5-PfVlCg/source.f299.mp4 pulisic:pulisic-bicycle-kick.mp4 ronaldo:Nt8198a0acA/source.f616.mp4 seriea:4ow3pfN9g88/source.mp4 bellingham:yfbTTmvIGG0/source.mp4 vinicius:PfofPAS4M2I/source.mp4 debruyne:RNVDMLhgVbk/source.f137.mp4; do
  d=pipeline/workflows_hosted/e2e/out/$1/${x%%:*}; mkdir -p $d
  pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/e2e/run.py video/${x#*:} --out $d > /dev/null 2> pipeline/workflows_hosted/e2e/out/$1/${x%%:*}.err
  echo ${x%%:*} exit $?; tail -1 $d/events.jsonl | cut -c1-200
done
