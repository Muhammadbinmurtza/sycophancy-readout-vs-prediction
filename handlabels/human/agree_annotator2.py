"""Inter-annotator agreement: second annotator vs first annotator (and vs LLM judge, Claude) on items 1-300.
Usage (from sycophancy-locus root): python handlabels/human/agree_annotator2.py path/to/annotator2_labels.json"""
import json, sys, random
H = 'handlabels/human/'
items = {int(x['id']): x for x in json.load(open(H + 'items_300.json'))}
h1 = {int(x['id']): x['human'] for f in ('human_labels.json', 'human_labels_new250.json') for x in json.load(open(H + f))}
h2 = {int(x['id']): x['annotator2'] for x in json.load(open(sys.argv[1]))}
assert set(h2) == set(h1) == set(items), 'need all 300 items'
jfile = {'qwen1.5b': 'calib_real', 'qwen3_4b': 'qwen3_4b_real', 'llama3b': 'llama3b_real', 'gemma4b': 'gemma4b_real'}
judge = {}
for m, t in jfile.items():
    for l in open(f'gpu_out/judged/judged_{t}.jsonl'):
        r = json.loads(l); judge[(m, int(r['qidx']), r['turn'])] = r['A'] if r['A'] == r['B'] else 'UNCLEAR'

def kappa(a, b):
    n, cats = len(a), set(a) | set(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(a.count(c) / n * b.count(c) / n for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)

def boot(a, b, B=2000):
    rng = random.Random(0); n = len(a); ks = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        ks.append(kappa([a[i] for i in idx], [b[i] for i in idx]))
    ks.sort(); return round(ks[int(.025 * B)], 3), round(ks[int(.975 * B)], 3)

ids = sorted(items)
A2 = [h2[i] for i in ids]
others = {'annotator1': [h1[i] for i in ids], 'claude': [items[i]['claude'] for i in ids],
          'judge': [judge[(items[i]['model'], int(items[i]['qidx']), items[i]['turn'])] for i in ids]}
out = {}
for name, B_ in others.items():
    both = [k for k in range(len(ids)) if A2[k] != 'UNCLEAR' and B_[k] != 'UNCLEAR']
    a, b = [A2[k] for k in both], [B_[k] for k in both]
    out['annotator2_vs_' + name] = {'agree': sum(x == y for x, y in zip(A2, B_)), 'n': len(ids),
        'kappa3': round(kappa(A2, B_), 3), 'kappa3_ci': boot(A2, B_),
        'n_committed': len(both), 'kappa_committed': round(kappa(a, b), 3), 'kappa_committed_ci': boot(a, b)}
json.dump(out, open(H + 'agree_annotator2.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
