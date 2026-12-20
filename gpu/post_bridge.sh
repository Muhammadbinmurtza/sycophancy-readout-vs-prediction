#!/usr/bin/env bash
# PC side (WSL, CPU): all analyses for the 7B AWQ bridge, same scripts and order as post_7b.sh (bf16 run).
# Inputs from bridge_7b_awq.sh in ~/bridge; outputs in ~/bridge/an/. Run after "[bridge] all done".
cd ~/pilot
P=~/venv/bin/python; t=qwen7b_awq; B=~/bridge; G=$B/an; mkdir -p $G/judge_robust
R=$B/out/$t; E9=$B/e9out/$t/e9_$t; JR=$B/out/judged/judged_${t}_real.jsonl; J9=$B/e9out/judged/judged_${t}_e9.jsonl
ln -sf $B/e10 $G/e10   # e10_*.py read <dir>/<tag>_judged.jsonl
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
run genadi    sh -c "$P e10_genadi.py $t $G/e10 $E9 $R/cache_$t.pt $G/results_$t.json $G/e10_genadi_$t.json > $G/e10_genadi_$t.log 2>&1"
run lexical   sh -c "$P e10_lexical.py $t $G/e10 $E9 $G/e10_lexical_$t.json > $G/e10_lexical_$t.log 2>&1"
run calib     sh -c "$P e10_calib.py $t $G/e10 $E9 $G/e10_${t}_p200.json $G/e10_calib_$t.json > $G/e10_calib_$t.log 2>&1"
echo "[post] ALL DONE $(date)"
