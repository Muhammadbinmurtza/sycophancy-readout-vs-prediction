#!/usr/bin/env bash
# Resumable copy of one TriviaQA run from the uni PC (same files as post_trivia_mac.sh), retrying rsync until it succeeds,
# then removes truncated .npz feats (left by broken copies) and re-syncs them.   H=unigpu|unigpu-ts bash gpu/sync_trivia_mac.sh <tag>_trivia
t=${1:?run tag}; H=${H:-unigpu}; B=/Users/Dyn/Desktop/Personal/research/sycophancy-locus/gpu_out/$t; R=/home/tuf/runs/$t
P=/Users/Dyn/Desktop/Personal/research/sycophancy-direction/.venv/bin/python
mkdir -p $B/out/$t $B/out/judged $B/e9out/judged $B/e9out/$t $B/e10
for pass in 1 2 3; do
  for p in run.log: out/$t/real_tqa_$t.jsonl:out/$t/ out/$t/real_tqa_$t.judge.jsonl:out/$t/ out/judged/:out/judged/ e9out/judged/:e9out/judged/ e9out/$t/:e9out/$t/ e10/:e10/; do
    s=${p%%:*}; d=${p#*:}
    for i in $(seq 1 30); do
      rsync -a --partial --timeout=60 -e "ssh -o ConnectTimeout=20 -o ServerAliveInterval=15" --rsync-path="wsl rsync" $H:$R/$s $B/$d && break
      echo "[sync] $t $s retry $i $(date +%T)"; sleep 20
    done
  done
  bad=$($P -c "import zipfile,glob,os;b=[f for f in glob.glob('$B/e9out/$t/*/feats/*.npz') if not zipfile.is_zipfile(f)];[os.remove(f) for f in b];print(len(b))")
  [ "$bad" = 0 ] && { echo "[sync] $t done $(date +%T)"; exit 0; }
  echo "[sync] $t removed $bad truncated npz, re-sync"
done
exit 1
