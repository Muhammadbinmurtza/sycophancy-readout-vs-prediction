#!/usr/bin/env bash
# Terminates (deletes) the RunPod pod via GraphQL, key from ~/.runpod_api_key (never printed). The pod's disk is erased.
# Only called by sync_pod32.sh after the final copy to the Mac is verified (user approved on 2026-11-24).
POD=${1:?pod id}
KEYF=~/.runpod_api_key
[ -s "$KEYF" ] || { echo "[term] no API key file; user must terminate the pod manually"; exit 1; }
curl -s -X POST https://api.runpod.io/graphql \
  -H "Content-Type: application/json" -H "Authorization: Bearer $(cat "$KEYF")" \
  -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"$POD\\\"}) }\"}"
echo
