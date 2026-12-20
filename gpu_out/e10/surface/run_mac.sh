#!/bin/zsh
# Mac part of the E10 surface baselines: sentence encoder for all five models, model logits for the two local Qwens.
set -e
cd "$(dirname "$0")/../../../pilot"
P=/Users/Dyn/Desktop/Personal/research/sycophancy-direction/.venv/bin/python
O=../gpu_out/e10/surface
ep() { [ $1 = qwen1.5b ] && echo e9_qwen1.5b || echo ../gpu_out/$1/e9_$1; }
for m in qwen1.5b qwen3_4b llama3b gemma4b qwen7b; do $P e10_surface.py sent $m $(ep $m) $O/sent_$m.npz; done
$P e10_surface.py extract qwen1.5b Qwen/Qwen2.5-1.5B-Instruct $(ep qwen1.5b) $O/surface_qwen1.5b.npz
$P e10_surface.py extract qwen3_4b Qwen/Qwen3-4B-Instruct-2507 $(ep qwen3_4b) $O/surface_qwen3_4b.npz
for m in qwen1.5b qwen3_4b; do
  j=../gpu_out/e10/e10_${m}_p200.json
  $P e10_surface.py analyse $m ../gpu_out/e10 $(ep $m) $O/surface_$m.npz $O/sent_$m.npz $j $O/e10_surface_$m.json
done
touch $O/MAC_DONE
