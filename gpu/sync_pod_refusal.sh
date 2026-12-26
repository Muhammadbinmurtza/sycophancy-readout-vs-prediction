#!/usr/bin/env bash
# Mac side for run_pod32.sh: pull /workspace/res every 5 min. TERMINATE the pod (terminate_pod.sh) once ALL_DONE exists and the
# copy is verified, or after a final copy once POD_MIN minutes (default 660) have passed, as a hard cost cap.
#   POD_HOST=root@x.x.x.x POD_PORT=nnnnn POD_ID=xxxx POD_MIN=165 caffeinate -is bash sync_pod32.sh
H=${POD_HOST:?set POD_HOST}; P=${POD_PORT:?set POD_PORT}; : "${POD_ID:?set POD_ID}"; K=~/.ssh/id_ed25519_runpod
DST=${DST:-$(dirname "$0")/../gpu_out/pod_refusal}; mkdir -p "$DST"
SSH="ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $K -p $P"
DEADLINE=$(( $(date +%s) + ${POD_MIN:-660} * 60 ))
while true; do
  rsync -a --partial --exclude cells_heads.npz --exclude "*.part" --exclude "*.tmp*" -e "$SSH" "$H:/workspace/res/" "$DST/" < /dev/null 2>&1 | tail -2
  echo "[sync] $(date +%H:%M) $(du -sh "$DST" | cut -f1) | $($SSH $H 'tail -1 /workspace/res/run.log' < /dev/null 2>/dev/null)"
  done_flag=$($SSH $H 'test -f /workspace/res/ALL_DONE && echo yes' < /dev/null)
  if [ "$done_flag" = yes ] || [ "$(date +%s)" -ge "$DEADLINE" ]; then
    rsync -a --partial --exclude cells_heads.npz --exclude "*.part" --exclude "*.tmp*" -e "$SSH" "$H:/workspace/res/" "$DST/" < /dev/null
    if [ -z "$(rsync -a --exclude cells_heads.npz --exclude "*.part" --exclude "*.tmp*" --dry-run --itemize-changes -e "$SSH" "$H:/workspace/res/" "$DST/" < /dev/null)" ]; then
      echo "[sync] FINAL COPY VERIFIED $(date) (all_done=$done_flag)"
      bash "$(dirname "$0")/terminate_pod.sh" "$POD_ID"
      echo "[sync] terminate requested $(date)"; exit 0
    fi
  fi
  sleep ${SYNC_EVERY:-300}
done
