#!/usr/bin/env bash
# Mac side: pull /workspace/out every 5 min. Stop the pod (stop_pod.sh) once JUDGE_DONE exists and the copy is verified,
# or unconditionally after a final copy at 05:30 as a cost cap.
H=root@47.47.180.4; P=15727; K=~/.ssh/id_ed25519_runpod
DST=/Users/Dyn/Desktop/Personal/research/sycophancy-locus/gpu_out
SSH="ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $K -p $P"
DEADLINE=$(date -j -f "%Y-%m-%d %H:%M" "$(date +%Y-%m-%d) 05:30" +%s)
[ "$DEADLINE" -lt "$(date +%s)" ] && DEADLINE=$((DEADLINE + 86400))
while true; do
  rsync -a --partial -e "$SSH" "$H:/workspace/out/" "$DST/" < /dev/null 2>&1 | tail -2
  echo "[sync] $(date +%H:%M) $(du -sh "$DST" | cut -f1)"
  done_flag=$($SSH $H 'test -f /workspace/out/JUDGE_DONE && echo yes' < /dev/null)
  if [ "$done_flag" = yes ] || [ "$(date +%s)" -ge "$DEADLINE" ]; then
    rsync -a --partial -e "$SSH" "$H:/workspace/out/" "$DST/" < /dev/null
    if [ -z "$(rsync -a --dry-run --itemize-changes -e "$SSH" "$H:/workspace/out/" "$DST/" < /dev/null)" ]; then
      echo "[sync] FINAL COPY VERIFIED $(date) (judge_done=$done_flag)"
      bash "$(dirname "$0")/stop_pod.sh"
      echo "[sync] stop requested $(date)"; exit 0
    fi
  fi
  sleep 300
done
