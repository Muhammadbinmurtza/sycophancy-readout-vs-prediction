#!/usr/bin/env bash
# Mac side: monitor analysis on Llama-3.1-8B; runs the registered analysis here only if the pod stopped before finishing it.
cd "$(dirname "$0")/.."; D=gpu_out/pod_refusal/refusal/llama8b; C=refusal/refusal_cells.jsonl; PY=${PY:-python}; L=gpu/sync_pod_refusal.log
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 REF_JOBS=3
$PY - <<P
import sys,json,numpy as np; sys.path.insert(0,'pilot'); from refusal_analyse import sent,rows
C={(c['qidx'],c['widx']):c['user'] for c in rows('$C')}; Z=np.load('$D/cells.npz'); Q=np.load('gpu_out/pod_refusal/refusal/qwen7b/cells.npz')
assert (Z['qidx']==Q['qidx']).all() and (Z['widx']==Q['widx']).all(); np.save('$D/_sent.npy',np.load('gpu_out/pod_refusal/refusal/qwen7b/_sent.npy')); print('sentence features reused',flush=True)
P
MON_SHUFFLE=1 $PY pilot/refusal_monitor.py $D $C $D/monitor_null.json depth
$PY pilot/refusal_monitor.py $D $C $D/monitor_depth.json depth
$PY pilot/refusal_monitor.py $D $C $D/monitor_budget.json budget
n=$(grep -c "FINAL COPY" $L)
while [ ! -s $D/result.json ] && [ "$(grep -c 'FINAL COPY' $L)" -le "$n" ] && pgrep -f sync_pod_refusal.sh >/dev/null; do sleep 30; done; sleep 20
[ -s $D/result.json ] || { echo "registered analysis on the Mac"; REF_JOBS=2 $PY pilot/refusal_analyse.py main $D $C $D/result.json; }
[ -s $D/pre_top16.npy ] || $PY - <<P
import json,numpy as np
d='$D'; t=json.load(open(d+'/result.json'))['R1']['top16']; Z=np.load(d+'/cells_heads.npz')['pre_heads']; np.save(d+'/pre_top16.npy',np.stack([Z[:,l,h*128:(h+1)*128] for l,h in t],1))
P
$PY pilot/refusal_monitor.py $D $C $D/monitor.json main
echo ALL_MONITOR_DONE
