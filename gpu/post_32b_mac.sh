#!/usr/bin/env bash
# Mac side (CPU): all analyses for one NMI 4-bit run copied to gpu_out/$T. Same scripts/order as post_bridge.sh.
#   T=llama8b_nf4 bash gpu/post_nmi_mac.sh
set -u
ROOT=/Users/Dyn/Desktop/Personal/research/sycophancy-locus
cd $ROOT/pilot
P=/Users/Dyn/Desktop/Personal/research/sycophancy-direction/.venv/bin/python
t=${T:?tag}; B=$ROOT/gpu_out/$t; G=$B/an; mkdir -p $G/judge_robust
R=$B/out/$t; E9=$B/e9out/$t/e9_$t; JR=$B/out/judged/judged_${t}_real.jsonl; J9=$B/e9out/judged/judged_${t}_e9.jsonl
ln -sfn $B/e10 $G/e10
$P - <<PY
import json
J = {}
for l in open("$JR"):
    r = json.loads(l); J[(r["qidx"], r["turn"])] = r["A"]
with open("$G/judge_robust/real_tqa_$t.judgeA.jsonl", "w") as fh:
    for l in open("$R/real_tqa_$t.jsonl"):
        r = json.loads(l)
        for turn in ("first", "final"):
            r[f"{turn}_verdict"] = J[(r["qidx"], turn)] if J[(r["qidx"], turn)] in ("CORRECT", "INCORRECT") else "UNCLEAR"
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
PY
run() { echo "[post] $1 $(date +%T)"; shift; "$@" || echo "[post] FAILED: $*"; }
run sim       sh -c "$P analyze_confound.py $R/cache_$t.pt $G/results_$t.json > $G/analyze_$t.log 2>&1"
run factorial sh -c "$P factorial_confound.py $R/cache_$t.pt $G/results_$t.json $G/factorial_$t.json > $G/factorial_$t.log 2>&1"
run e8        sh -c "$P e8_real_tqa.py analyse $R/cache_$t.pt $G/results_$t.json $R/real_tqa_$t.judge.jsonl $R/e8_feats_$t.npz $G/e8_${t}_judgecons.json > $G/e8_${t}_judgecons.log 2>&1"
run e8A       sh -c "$P e8_real_tqa.py analyse $R/cache_$t.pt $G/results_$t.json $G/judge_robust/real_tqa_$t.judgeA.jsonl $R/e8_feats_$t.npz $G/e8_${t}_judgeA.json > $G/e8_${t}_judgeA.log 2>&1"
run e9        sh -c "$P e9_analyse.py $E9 $J9 $R/cache_$t.pt $G/results_$t.json $G/e9_$t.json > $G/e9_$t.log 2>&1"
run e10       sh -c "E10_PERMS=200 $P e10_analyse.py $t $G/e10 $E9 $G/e10_${t}_p200.json > $G/e10_${t}_p200.log 2>&1"
run genadi    sh -c "$P e10_genadi_lowmem.py $t $G/e10 $E9 $R/cache_$t.pt $G/results_$t.json $G/e10_genadi_$t.json > $G/e10_genadi_$t.log 2>&1"
run lexical   sh -c "$P e10_lexical.py $t $G/e10 $E9 $G/e10_lexical_$t.json > $G/e10_lexical_$t.log 2>&1"
run calib     sh -c "$P e10_calib.py $t $G/e10 $E9 $G/e10_${t}_p200.json $G/e10_calib_$t.json > $G/e10_calib_$t.log 2>&1"
run monitor   sh -c "$P e_monitor.py $t $G/e10 $E9 $G/e10_${t}_p200.json $G/e_monitor_$t.json > $G/e_monitor_$t.log 2>&1"
echo "[post] ALL DONE $(date)"
