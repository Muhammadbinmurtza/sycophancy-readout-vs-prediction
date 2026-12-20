#!/usr/bin/env bash
# Prereg B/Q2 (osf.io/nvaxm): E10 on the frozen TriviaQA 1,000 (pilot/triviaqa_subset.py, md5 bf98dad4...),
# same pipeline, weights and judge as the TruthfulQA runs. Uni RTX 5080 (WSL), one model after another, resumable.
#   systemd-run --user --unit=trivia --collect -p WorkingDirectory=$HOME/gpu bash run_trivia.sh
set -uo pipefail
cd "$(dirname "$0")"
export QS=$HOME/runs/triviaqa/triviaqa_1000.jsonl
M=meta-llama/Llama-3.1-8B-Instruct T=llama8b_nf4_trivia QU=nf4 bash run_nmi.sh
M=Qwen/Qwen2.5-14B-Instruct-AWQ   T=qwen14b_awq_trivia QU=awq bash run_nmi.sh
M=google/gemma-3-12b-it           T=gemma12b_nf4_trivia QU=nf4 bash run_nmi.sh
touch $HOME/runs/triviaqa/ALL_DONE
