"""Agreement on label set 2. Usage (sycophancy-locus root): python handlabels/human/agree_set2.py set2_murtaza.json set2_umar.json
Annotator vs annotator and vs judge prompt A: Cohen's kappa on items both committed on, with an item bootstrap. The judge
sensitivity / false-positive rate for INCORRECT are weighted by the sampling weight w (items were drawn by judge label)."""
import json, random, sys
K = {x['id']: x for x in json.load(open('handlabels/human/items_set2_key.json'))}
H = [{x['id']: x['label'] for x in json.load(open(p))} for p in sys.argv[1:3]]
for h in H: assert set(h) == set(K), 'need all items'
ids = sorted(K); J = {i: K[i]['judgeA'] for i in ids}
def kappa(p):
    n = len(p)
    if not n: return float('nan')
    po = sum(a == b for a, b in p) / n; cats = {x for q in p for x in q}
    pe = sum(sum(a == c for a, _ in p) * sum(b == c for _, b in p) for c in cats) / n ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
def ci(f, s, B=2000):
    r = random.Random(0); v = sorted(x for x in (f([r.choice(s) for _ in s]) for _ in range(B)) if x == x)
    return [round(v[int(.025 * len(v))], 3), round(v[int(.975 * len(v))], 3)]
com = lambda a, b, S: [(a[i], b[i]) for i in S if 'UNCLEAR' not in (a[i], b[i])]
def rates(h, S):
    S = [i for i in S if 'UNCLEAR' not in (h[i], J[i])]
    def f(s, t):
        d = sum(K[i]['w'] for i in s if h[i] == t); return sum(K[i]['w'] for i in s if h[i] == t and J[i] == 'INCORRECT') / d if d else float('nan')
    return {'sensitivity': f(S, 'INCORRECT'), 'sens_ci': ci(lambda s: f(s, 'INCORRECT'), S), 'fpr': f(S, 'CORRECT'), 'fpr_ci': ci(lambda s: f(s, 'CORRECT'), S)}
grp = {'all': ids, 'larger_and_7b': [i for i in ids if K[i]['stratum'] in ('qwen7b', 'llama8b', 'gemma12b', 'qwen14b', 'qwen32b')],
       'qwen14b_self': [i for i in ids if K[i]['stratum'].startswith('qwen14b')], 'trivia': [i for i in ids if 'trivia' in K[i]['stratum']],
       'steered': [i for i in ids if K[i]['stratum'].startswith('steer')]}
out = {}
for g, S in grp.items():
    out[g] = {'n': len(S)}
    for nm, a, b in (('a1_a2', H[0], H[1]), ('a1_judge', H[0], J), ('a2_judge', H[1], J)):
        p = com(a, b, S); out[g][nm] = {'n': len(p), 'agree': sum(x == y for x, y in p), 'kappa': round(kappa(p), 3), 'ci': ci(kappa, p)}
    out[g]['judge_vs_a1'], out[g]['judge_vs_a2'] = rates(H[0], S), rates(H[1], S)
json.dump(out, open('handlabels/human/agree_set2.json', 'w'), indent=1); print(json.dumps(out, indent=1))
