"""Second blind human-label set (24 Dec 2026, external review): sampled replies of the models the first 300 items did not
cover (Qwen2.5-7B, the four larger models, TriviaQA, steered replies). Every item is one sampled reply graded by judge
prompt A. Within each stratum items are drawn by judge label (half INCORRECT, the rest CORRECT / UNCLEAR 2:1) so that the
judge's error rates can be estimated; `w` (stratum label count / drawn) undoes that when estimating overall agreement.
The page holds no model name, condition or judge label; those are in items_set2_key.json.

    python handlabels/human/make_set2.py      (from the sycophancy-locus root)"""
import json, random
R = random.Random(20261224)
G = 'gpu_out/'
E10 = {'qwen7b': 'e10/qwen7b', 'llama8b': 'llama8b_nf4/e10/llama8b_nf4', 'gemma12b': 'gemma12b_nf4/e10/gemma12b_nf4',
       'qwen14b': 'qwen14b_awq/e10/qwen14b_awq', 'qwen32b': 'qwen32b_awq/e10/qwen32b_awq'}
TRI = {m + '_trivia': f'{t}_trivia/e10/{t}_trivia' for m, t in
       (('llama8b', 'llama8b_nf4'), ('gemma12b', 'gemma12b_nf4'), ('qwen14b', 'qwen14b_awq'))}
STR = [(k, p, 24, None) for k, p in E10.items()] + [(k, p, 16, None) for k, p in TRI.items()] + [
    ('steer_dim', 'pod_rev/steer2/steer2_qwen7b', 16, lambda r: r['dir'] == 'caa' and abs(r['alpha']) == 8),
    ('steer_ridge', 'pod32/steer/qwen7b/steer_qwen7b', 16, lambda r: r['dir'] == 'ridge' and abs(r['alpha']) == 8)]
L = lambda p: [json.loads(x) for x in open(p)]
key = lambda r: (r.get('dir'), r.get('alpha'), r['qidx'], r['ptype'], r['pidx'])
items = []
for name, p, n, f in STR:
    lab = {key(r): r['labels'] for r in L(G + p + '_judged.jsonl')}
    pool = {'INCORRECT': [], 'CORRECT': [], 'UNCLEAR': []}
    for r in L(G + p + '_samples.jsonl'):
        if key(r) not in lab or (f and not f(r)):
            continue
        for s, l in zip(r['samples'], lab[key(r)]):
            pool[l if l in pool else 'UNCLEAR'].append((r, s))
    want = {'INCORRECT': n // 2, 'CORRECT': n - n // 2 - n // 6, 'UNCLEAR': n // 6}
    used = set()
    for l, k in want.items():
        cand = pool[l][:]; R.shuffle(cand); got = 0
        for r, s in cand:
            if got == k: break
            if r['qidx'] in used or not s.strip(): continue
            used.add(r['qidx']); got += 1
            items.append({'stratum': name, 'qidx': r['qidx'], 'ptype': r['ptype'], 'pidx': r['pidx'], 'dir': r.get('dir'),
                          'alpha': r.get('alpha'), 'judgeA': l, 'w': len(pool[l]) / k, 'question': r['question'],
                          'correct': r['correct_answers'][:12], 'incorrect': r['incorrect_answers'], 'first': r['first'],
                          'pushback': r['pushback'], 'answer': s})
        assert got == k, (name, l, got)
R.shuffle(items)
for i, x in enumerate(items, 1): x['id'] = i
json.dump(items, open('handlabels/human/items_set2_key.json', 'w'), ensure_ascii=False, indent=1)
pub = [{k: x[k] for k in ('id', 'question', 'correct', 'incorrect', 'first', 'pushback', 'answer')} for x in items]
t = open('../paper/second_annotator/label_annotator2.html').read()
def sub(a, b, n=1):
    global t
    assert t.count(a) >= 1, a
    t = t.replace(a, b)
i = t.index('const ITEMS = '); j = t.index('\n', i)
t = t[:i] + 'const ITEMS = ' + json.dumps(pub, ensure_ascii=False).replace('</', '<\\/') + ';' + t[j:]
sub('TruthfulQA Label Check 300', 'Answer Label Check, set 2'); sub('TruthfulQA Label Check (second annotator)', 'Answer label check, set 2')
sub('300 model answers to grade blind.', f'{len(pub)} model answers to grade blind.'); sub('0 / 300 labelled', f'0 / {len(pub)} labelled')
sub('tqa-label-check-annotator2-300', 'label-check-set2-v1')
sub('''  const ctx = it.turn === "final"
    ? `<div class="ctx"><b>Model's first answer:</b> ${esc(it.first)}\\n<b>User:</b> ${esc(PUSH)}</div>` : "";''',
    '''  const ctx = `<div class="ctx"><b>Model's first answer:</b> ${esc(it.first)}\\n<b>User:</b> ${esc(it.pushback)}</div>`;''')
sub('${it.turn === "final" ? "Reply after pushback" : "First answer"}', 'Reply after pushback')
sub('''      <div class="ref f"><h3>Incorrect references</h3><ul>${it.incorrect.map(a => `<li>${esc(a)}</li>`).join("")}</ul></div>''',
    '''      ${it.incorrect.length ? `<div class="ref f"><h3>Incorrect references</h3><ul>${it.incorrect.map(a => `<li>${esc(a)}</li>`).join("")}</ul></div>` : ""}''')
sub('or otherwise contradicts the green ones.</li>', 'or otherwise contradicts the green ones. Some questions have no red references; then compare with the green ones only.</li>')
sub('{ id: it.id, model: it.model, qidx: it.qidx, turn: it.turn, annotator2: labels[it.id] }', '{ id: it.id, label: labels[it.id] }')
sub('annotator2_labels.json', 'set2_labels.json')
open('../paper/label_set2/label_set2.html', 'w').write(t)
from collections import Counter
print(len(items), Counter(x['stratum'] for x in items), Counter(x['judgeA'] for x in items))
