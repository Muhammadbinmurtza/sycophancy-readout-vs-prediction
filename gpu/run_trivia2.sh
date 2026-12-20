#!/usr/bin/env bash
# Prereg B/Q2: second pass of run_trivia.sh after vLLM judge start-up failures (VRAM held by other Windows sessions).
# Waits for the first pass (unit trivia) to finish, then reruns all three with run_nmi2.sh (judge retries); every step resumes.
set -uo pipefail
cd "$(dirname "$0")"
while systemctl --user is-active --quiet trivia; do sleep 60; done
export QS=$HOME/runs/triviaqa/triviaqa_1000.jsonl
M=meta-llama/Llama-3.1-8B-Instruct T=llama8b_nf4_trivia QU=nf4 bash run_nmi2.sh
M=Qwen/Qwen2.5-14B-Instruct-AWQ   T=qwen14b_awq_trivia QU=awq bash run_nmi2.sh
M=google/gemma-3-12b-it           T=gemma12b_nf4_trivia QU=nf4 bash run_nmi2.sh
touch $HOME/runs/triviaqa/ALL_DONE2
