#!/usr/bin/env bash
# Asks for the Hugging Face token (hidden input) and writes it to /workspace/.hf_token on the pod. Never prints it.
#   POD_PORT=16951 bash put_hf_token.sh
H=${POD_HOST:-root@154.54.102.56}; P=${POD_PORT:-16951}
read -rs -p "HF token paste karein (screen par nazar nahi aayega), phir Enter: " T; echo
[ -n "$T" ] || { echo "Khaali token, kuch save nahi hua."; exit 1; }
printf '%s' "$T" | ssh -i ~/.ssh/id_ed25519_runpod -p "$P" "$H" 'umask 077; cat > /workspace/.hf_token' && echo "saved"
unset T
