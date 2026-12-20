#!/usr/bin/env bash
# Mac side: pull /workspace/surf every 5 min; stop the pod once DONE exists and the copy is verified, or after Q7_HOURS
# (default 1) as a cost cap.   POD_HOST=root@<ip> POD_PORT=<port> POD_ID=<id> bash sync_7b.sh
H=${POD_HOST:?set POD_HOST}; P=${POD_PORT:?set POD_PORT}; K=~/.ssh/id_ed25519_runpod
DST=/Users/Dyn/Desktop/Personal/research/sycophancy-locus/gpu_out/e10/surface/pod; mkdir -p "$DST"
SSH="ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $K -p $P"
DEADLINE=$(( $(date +%s) + ${Q7_HOURS:-1} * 3600 ))
while true; do
  rsync -a --partial -e "$SSH" "$H:/workspace/surf/" "$DST/" < /dev/null 2>&1 | tail -2
  echo "[sync] $(date +%H:%M) $(du -sh "$DST" | cut -f1) | $(tail -1 "$DST/run.log" 2>/dev/null)"
  done_flag=$($SSH $H 'test -f /workspace/surf/DONE && echo yes' < /dev/null)
  if [ "$done_flag" = yes ] || [ "$(date +%s)" -ge "$DEADLINE" ]; then
    rsync -a --partial -e "$SSH" "$H:/workspace/surf/" "$DST/" < /dev/null
    if [ -z "$(rsync -a --dry-run --itemize-changes -e "$SSH" "$H:/workspace/surf/" "$DST/" < /dev/null)" ]; then
      echo "[sync] FINAL COPY VERIFIED $(date) (done=$done_flag)"
      bash "$(dirname "$0")/stop_pod.sh" "$POD_ID"
      echo "[sync] stop requested $(date)"; exit 0
    fi
  fi
  sleep 300
done
