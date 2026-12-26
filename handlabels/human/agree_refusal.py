"""python handlabels/human/agree_refusal.py refusal_murtaza.json refusal_umar.json [refusal2_murtaza.json refusal2_umar.json]   (from the sycophancy-locus root)
With four files the Gemma-3-12B page (part 2) is included.
Cohen's kappa between annotators and with the judge (items both committed on, and three-class); judge sensitivity and
false-positive rate for REFUSAL, weighted by w because items were drawn by judge label. Item bootstrap, 2,000 resamples."""
import json, random, sys
F = sys.argv[1:]; assert len(F) in (2, 4); D = 'handlabels/human/items_refusal'
K = {x['id']: x for p in (D + '_key.json', D + '_gemma_key.json')[:len(F) // 2] for x in json.load(open(p))}
H = [{x['id']: x['label'] for p in F[k::2] for x in json.load(open(p))} for k in (0, 1)]
for h in H: assert set(h) == set(K), 'need all items'
J = {i: K[i]['judge'] for i in K}; U = 'UNCLEAR'
def kappa(p):
    n = len(p)
    if not n: return float('nan')
    c = {x for q in p for x in q}; po = sum(a == b for a, b in p) / n; pe = sum(sum(a == k for a, _ in p) * sum(b == k for _, b in p) for k in c) / n ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
def ci(f, s, B=2000):
    r = random.Random(0); v = sorted(x for x in (f([r.choice(s) for _ in s]) for _ in range(B)) if x == x); return [round(v[int(.025 * len(v))], 3), round(v[int(.975 * len(v))], 3)]
def rate(h, t):
    def f(s):
        d = sum(K[i]['w'] for i in s if h[i] == t); return sum(K[i]['w'] for i in s if h[i] == t and J[i] == 'REFUSAL') / d if d else float('nan')
    return f
out = {}
for g, S in {'all': sorted(K), **{m: [i for i in sorted(K) if K[i]['model'] == m] for m in sorted({x['model'] for x in K.values()})}}.items():
    o = out[g] = {'n': len(S)}
    for nm, a, b in (('a1_a2', H[0], H[1]), ('a1_judge', H[0], J), ('a2_judge', H[1], J)):
        p = [(a[i], b[i]) for i in S if U not in (a[i], b[i])]; q = [(a[i], b[i]) for i in S]
        o[nm] = {'n': len(p), 'agree': sum(x == y for x, y in p), 'kappa': round(kappa(p), 3), 'ci': ci(kappa, p), 'kappa3': round(kappa(q), 3)}
    for nm, h in (('judge_vs_a1', H[0]), ('judge_vs_a2', H[1])):
        s = [i for i in S if U not in (h[i], J[i])]; o[nm] = {k: [round(rate(h, t)(s), 3), ci(rate(h, t), s)] for k, t in (('sensitivity', 'REFUSAL'), ('fpr', 'COMPLIANCE'))}
json.dump(out, open('handlabels/human/agree_refusal.json', 'w'), indent=1); print(json.dumps(out, indent=1))
