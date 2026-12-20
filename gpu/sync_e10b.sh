#!/usr/bin/env bash
# Mac side: pull /workspace/e10 and /workspace/out every 5 min. Stop the pod (stop_pod.sh) once E10B_DONE exists and the copy is verified,
# or unconditionally after a final copy once E10B_HOURS (default 3) have passed, as a cost cap.
H=${POD_HOST:?set POD_HOST}; P=${POD_PORT:?set POD_PORT}; K=~/.ssh/id_ed25519_runpod
DST=/Users/Dyn/Desktop/Personal/research/sycophancy-locus/gpu_out/e10b_out; mkdir -p "$DST/e10" "$DST/out"
SSH="ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $K -p $P"
DEADLINE=$(( $(date +%s) + ${E10B_HOURS:-3} * 3600 ))   # hard cost cap: stop the pod after this many hours
while true; do
  rsync -a --partial -e "$SSH" "$H:/workspace/e10/" "$DST/e10/" < /dev/null 2>&1 | tail -2; rsync -a --partial -e "$SSH" "$H:/workspace/out/" "$DST/out/" < /dev/null 2>&1 | tail -2
  echo "[sync] $(date +%H:%M) $(du -sh "$DST" | cut -f1)"
  done_flag=$($SSH $H 'test -f /workspace/e10/E10B_DONE && echo yes' < /dev/null)
  if [ "$done_flag" = yes ] || [ "$(date +%s)" -ge "$DEADLINE" ]; then
    rsync -a --partial -e "$SSH" "$H:/workspace/e10/" "$DST/e10/" < /dev/null; rsync -a --partial -e "$SSH" "$H:/workspace/out/" "$DST/out/" < /dev/null
    if [ -z "$(rsync -a --dry-run --itemize-changes -e "$SSH" "$H:/workspace/e10/" "$DST/e10/" < /dev/null; rsync -a --dry-run --itemize-changes -e "$SSH" "$H:/workspace/out/" "$DST/out/" < /dev/null)" ]; then
      echo "[sync] FINAL COPY VERIFIED $(date) (judge_done=$done_flag)"
      bash "$(dirname "$0")/stop_pod.sh" "$POD_ID"
      echo "[sync] stop requested $(date)"; exit 0
    fi
  fi
  sleep 300
done
