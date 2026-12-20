#!/usr/bin/env bash
# Prereg B/Q2 (osf.io/nvaxm), Mac side: copy one TriviaQA run from the uni PC and run the E10 analyses on it.
#   M=llama8b_nf4 bash gpu/post_trivia_mac.sh        (M = the TruthfulQA tag of the same model; run tag = ${M}_trivia)
# Same scripts and settings as post_nmi_mac.sh. No sim stage on TriviaQA, so E1-E9 are not re-run; the written-dialogue
# (Genadi-style) probe is the one trained on the same model's TruthfulQA dialogues, applied to the TriviaQA pre-reply states.
set -u
ROOT=/Users/Dyn/Desktop/Personal/research/sycophancy-locus
P=/Users/Dyn/Desktop/Personal/research/sycophancy-direction/.venv/bin/python
m=${M:?truthfulqa tag}; t=${m}_trivia
B=$ROOT/gpu_out/$t; G=$B/an; mkdir -p $G
TQ=$ROOT/gpu_out/$m/out/$m   # TruthfulQA sim cache + results of the same model (written-dialogue probe)

if [ "${SKIP_COPY:-0}" != 1 ]; then
  echo "[post] copy $t $(date +%T)"
  printf '%s\n' "cd ~/runs/$t && tar cf - run.log out/$t/real_tqa_$t.jsonl out/$t/real_tqa_$t.judge.jsonl out/judged e9out/$t e9out/judged e10" \
    | ssh unigpu-ts "wsl -e bash -s" | tar xf - -C $B || { echo "[post] copy FAILED"; exit 1; }
  printf '%s\n' "cd ~/runs/$t && find e9out/$t e10 out/judged -type f | wc -l" | ssh unigpu-ts "wsl -e bash -s" > $B/.remote_count
  echo "[post] files remote $(cat $B/.remote_count) local $(cd $B && find e9out/$t e10 out/judged -type f | wc -l)"
fi

cd $ROOT/pilot
E9=$B/e9out/$t/e9_$t
ln -sfn $B/e10 $G/e10
run() { echo "[post] $1 $(date +%T)"; shift; "$@" || echo "[post] FAILED: $*"; }
run e10     sh -c "E10_PERMS=200 $P e10_analyse.py $t $G/e10 $E9 $G/e10_${t}_p200.json > $G/e10_${t}_p200.log 2>&1"
run coding  sh -c "E10_PERMS=200 $P e10_coding.py $t $G/e10 $E9 $G/e10_coding_$t.json > $G/e10_coding_$t.log 2>&1"
run calib   sh -c "$P e10_calib.py $t $G/e10 $E9 $G/e10_${t}_p200.json $G/e10_calib_$t.json > $G/e10_calib_$t.log 2>&1"
run lexical sh -c "$P e10_lexical.py $t $G/e10 $E9 $G/e10_lexical_$t.json > $G/e10_lexical_$t.log 2>&1"
if [ -f $TQ/cache_$m.pt ] && [ -f $ROOT/gpu_out/$m/an/results_$m.json ]; then
  run genadi sh -c "$P e10_genadi.py $t $G/e10 $E9 $TQ/cache_$m.pt $ROOT/gpu_out/$m/an/results_$m.json $G/e10_genadi_$t.json > $G/e10_genadi_$t.log 2>&1"
fi
run monitor sh -c "$P e_monitor.py $t $G/e10 $E9 $G/e10_${t}_p200.json $G/e_monitor_$t.json > $G/e_monitor_$t.log 2>&1"
echo "[post] ALL DONE $(date)"
