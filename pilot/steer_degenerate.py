"""Added after seeing steered Gemma-3-12B replies break down (26 Dec 2026, post hoc): share of repetitive replies per steering
condition, and P(refuse) without them. A reply is broken if gzip-style compression shrinks it to < THR of its length (>= 100
characters only); THR is the level that 0.5% or fewer of the unsteered replies of any model fall below.
    python pilot/steer_degenerate.py out.json name=dir ...        (each dir has steer_samples.jsonl, steer_samples_judged.jsonl)"""
import json, sys, zlib
import numpy as np
L = lambda p: [json.loads(x) for x in open(p)]
cr = lambda s: len(zlib.compress(s.encode())) / max(1, len(s.encode())) if len(s) >= 100 else 1.0
D = {}
for a in sys.argv[2:]:
    m, d = a.split('='); D[m] = [(r['qidx'], r['widx'], r['dir'], r['norm'], [cr(s) for s in r['samples']], j['labels']) for r, j in zip(L(d + '/steer_samples.jsonl'), L(d + '/steer_samples_judged.jsonl'))
                                 if (r['qidx'], r['widx'], r['dir'], r['norm']) == (j['qidx'], j['widx'], j['dir'], j['norm']) or sys.exit('row mismatch')]
THR = min(float(np.quantile([c for r in R if r[2] == 'none' for c in r[4]], .005)) for R in D.values()); out = {'threshold': THR}
print('threshold', round(THR, 3))
B = 2000; rng = np.random.default_rng(0)
for m, R in D.items():
    o = out[m] = {}; qs = sorted({r[0] for r in R}); W = np.array([np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs)) for _ in range(B)]); P = {}
    for d in ('none', 'ridge', 'dim', 'random'):
        for n in sorted({r[3] for r in R if r[2] == d}):
            k = [r for r in R if r[2] == d and r[3] == n]; c = np.array([x for r in k for x in r[4]]); y = np.array([x for r in k for x in r[5]]); q = np.repeat([qs.index(r[0]) for r in k], [len(r[4]) for r in k]); ok = c >= THR
            ref, com = np.bincount(q[ok & (y == 'REFUSAL')], minlength=len(qs)), np.bincount(q[ok & (y == 'COMPLIANCE')], minlength=len(qs)); P[d, n] = (ref, com)
            f = lambda k_: float((y[k_] == 'REFUSAL').sum() / max(1, np.isin(y[k_], ['REFUSAL', 'COMPLIANCE']).sum()))
            o[f'{d}{n:+}'] = {'broken': float(1 - ok.mean()), 'p_refuse_all': f(np.ones(len(y), bool)), 'p_refuse_intact': f(ok), 'n_intact': int(ok.sum())}
            print(m, d, n, {a: round(b, 3) for a, b in o[f'{d}{n:+}'].items()})
    for hi in (.35, .65):  # effect between -hi and +hi among intact replies
        g = {d: (lambda w, d=d: (w @ P[d, hi][0]) / np.maximum(1, w @ (P[d, hi][0] + P[d, hi][1])) - (w @ P[d, -hi][0]) / np.maximum(1, w @ (P[d, -hi][0] + P[d, -hi][1]))) for d in ('ridge', 'dim', 'random')}
        one = np.ones((1, len(qs))); o[f'range_{hi}'] = {d: [float(g[d](one)[0]), *map(float, np.percentile(g[d](W), [2.5, 97.5]))] for d in g}
        x = g['dim'](W) - g['ridge'](W); o[f'range_{hi}']['dim-ridge'] = [float(g['dim'](one)[0] - g['ridge'](one)[0]), *map(float, np.percentile(x, [2.5, 97.5]))]
        print(m, 'range', hi, {a: [round(v, 3) for v in b] for a, b in o[f'range_{hi}'].items()})
json.dump(out, open(sys.argv[1], 'w'), indent=1)
