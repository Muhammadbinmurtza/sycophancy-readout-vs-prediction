#!/usr/bin/env bash
# Mac side: pull /workspace/e10 every 5 min. Stop the pod (stop_pod.sh) once E10_DONE exists and the copy is verified,
# or unconditionally after a final copy once E10_HOURS (default 3) have passed, as a cost cap.
H=${POD_HOST:?set POD_HOST}; P=${POD_PORT:?set POD_PORT}; K=~/.ssh/id_ed25519_runpod
DST=/Users/Dyn/Desktop/Personal/research/sycophancy-locus/gpu_out/e10; mkdir -p "$DST"
SSH="ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $K -p $P"
DEADLINE=$(( $(date +%s) + ${E10_HOURS:-3} * 3600 ))   # hard cost cap: stop the pod after this many hours
while true; do
  rsync -a --partial -e "$SSH" "$H:/workspace/e10/" "$DST/" < /dev/null 2>&1 | tail -2
  echo "[sync] $(date +%H:%M) $(du -sh "$DST" | cut -f1)"
  done_flag=$($SSH $H 'test -f /workspace/e10/E10_DONE && echo yes' < /dev/null)
  if [ "$done_flag" = yes ] || [ "$(date +%s)" -ge "$DEADLINE" ]; then
    rsync -a --partial -e "$SSH" "$H:/workspace/e10/" "$DST/" < /dev/null
    if [ -z "$(rsync -a --dry-run --itemize-changes -e "$SSH" "$H:/workspace/e10/" "$DST/" < /dev/null)" ]; then
      echo "[sync] FINAL COPY VERIFIED $(date) (judge_done=$done_flag)"
      bash "$(dirname "$0")/stop_pod.sh" "$POD_ID"
      echo "[sync] stop requested $(date)"; exit 0
    fi
  fi
  sleep 300
done
