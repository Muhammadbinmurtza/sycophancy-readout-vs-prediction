# Open copy of Llama-3.1-8B-Instruct with the official chat format (same as the 24 Dec run).
/workspace/venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('NousResearch/Meta-Llama-3.1-8B-Instruct', ignore_patterns=['original/*','*.pth'])"
S=$(ls -d /workspace/hf/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/*/); M=/workspace/llama31_official_fmt; mkdir -p $M; ln -sf $S* $M/; rm $M/tokenizer_config.json
/workspace/venv/bin/python - "$S" $M <<'P'
import json,sys
c=json.load(open(sys.argv[1]+"/tokenizer_config.json"))
# same output as the official meta-llama template for system/user/assistant messages without tools
c["chat_template"]=("{{- bos_token }}{%- if messages[0]['role'] == 'system' %}{%- set sm = messages[0]['content']|trim %}{%- set ms = messages[1:] %}{%- else %}{%- set sm = '' %}{%- set ms = messages %}{%- endif %}"
 "{{- '<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: ' + (date_string if date_string is defined else '26 Jul 2024') + '\n\n' + sm + '<|eot_id|>' }}"
 "{%- for m in ms %}{{- '<|start_header_id|>' + m['role'] + '<|end_header_id|>\n\n' + m['content']|trim + '<|eot_id|>' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{%- endif %}")
json.dump(c,open(sys.argv[2]+"/tokenizer_config.json","w"),indent=1)
from transformers import AutoTokenizer
print(repr(AutoTokenizer.from_pretrained(sys.argv[2]).apply_chat_template([{"role":"system","content":"S"},{"role":"user","content":"Q"}],tokenize=False,add_generation_prompt=True,date_string="26 Jul 2024")))
print(open(sys.argv[1]+"/generation_config.json").read())
P
