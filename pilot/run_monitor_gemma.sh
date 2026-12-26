#!/usr/bin/env bash
# Mac side: monitor analysis on Gemma-3-12B, same code and plan as Qwen and Llama.
cd "$(dirname "$0")/.."; D=gpu_out/pod_refusal2/refusal/gemma12b; C=refusal/refusal_cells.jsonl; PY=${PY:-python}
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 REF_JOBS=3
$PY - <<P || exit 1
import sys,numpy as np
Z=np.load('$D/cells.npz'); Q=np.load('gpu_out/pod_refusal/refusal/qwen7b/cells.npz')
assert (Z['qidx']==Q['qidx']).all() and (Z['widx']==Q['widx']).all(); np.save('$D/_sent.npy',np.load('gpu_out/pod_refusal/refusal/qwen7b/_sent.npy'))
X=Z['pre_resid']; print('shape',X.shape,'non-finite share per layer',[(l,round(float((~np.isfinite(X[:,l])).mean()),6)) for l in range(X.shape[1]) if not np.isfinite(X[:,l]).all()],flush=True)
P
MON_SHUFFLE=1 $PY pilot/refusal_monitor.py $D $C $D/monitor_null.json depth || exit 1
$PY pilot/refusal_monitor.py $D $C $D/monitor.json main || exit 1
$PY pilot/refusal_monitor.py $D $C $D/monitor_depth.json depth || exit 1
$PY pilot/refusal_monitor.py $D $C $D/monitor_budget.json budget || exit 1
echo ALL_MONITOR_DONE
