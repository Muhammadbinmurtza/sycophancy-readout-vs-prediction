#!/usr/bin/env bash
# Mac side: pull /workspace/out every 10 min; when ALL_DONE appears, pull once more and verify (user then stops the pod).
H=root@47.47.180.4; P=15727; K=~/.ssh/id_ed25519_runpod
DST=/Users/Dyn/Desktop/Personal/research/sycophancy-locus/gpu_out
SSH="ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $K -p $P"
while true; do
  rsync -a --partial -e "$SSH" "$H:/workspace/out/" "$DST/" 2>&1 | tail -2
  echo "[sync] $(date +%H:%M) $(du -sh "$DST" | cut -f1)"
  if $SSH $H 'test -f /workspace/out/ALL_DONE'; then
    rsync -a --partial -e "$SSH" "$H:/workspace/out/" "$DST/" && \
    rsync -a --dry-run --itemize-changes -e "$SSH" "$H:/workspace/out/" "$DST/" | grep -q . || {
      # The pod's own RUNPOD_API_KEY is not authorised to stop pods, so the user stops it in the RunPod UI.
      echo "[sync] FINAL COPY VERIFIED $(date) — pod can be stopped now"; exit 0; }
  fi
  sleep 600
done
