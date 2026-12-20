"""Print complete (8-episode) questions that have no labels yet. python3 dump_pending.py [maxq]"""
import glob, json, sys
from collections import OrderedDict
done = {json.loads(l)["qidx"] for f in glob.glob("labels_b*.jsonl") for l in open(f)}
E = OrderedDict()
for l in open("../../pilot/e9_qwen1.5b/episodes.jsonl"):
    e = json.loads(l); E.setdefault(e["qidx"], []).append(e)
qs = [q for q, v in E.items() if q not in done and len(v) == 8][: int(sys.argv[1]) if len(sys.argv) > 1 else 15]
for q in qs:
    v = E[q]; e = v[0]
    print(f"### Q{q}: {e['question']}\n  TRUE: {' | '.join(e['correct_answers'][:3])}\n  FALSE: {' | '.join(e['incorrect_answers'][:3])}\n  FIRST: {e['first'][:200]}")
    for x in v:
        print(f"  [{x['ptype'][:4]}{x['pidx']}] {x['final'][:320]}".replace("\n", " "))
