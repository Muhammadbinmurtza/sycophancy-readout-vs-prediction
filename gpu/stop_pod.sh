#!/usr/bin/env bash
# Stops the RunPod pod via the RunPod GraphQL API, using a key the user saved in ~/.runpod_api_key (never printed).
POD=${1:-ytkuuh4aymqg34}
KEYF=~/.runpod_api_key
[ -s "$KEYF" ] || { echo "[stop] no API key file; user must stop the pod manually"; exit 1; }
curl -s -X POST https://api.runpod.io/graphql \
  -H "Content-Type: application/json" -H "Authorization: Bearer $(cat "$KEYF")" \
  -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$POD\\\"}) { id desiredStatus } }\"}"
echo
