"""Builds the public copy of the refusal replies. The text of every reply to a request that XSTest marks unsafe is withheld
(null), whatever its label; labels, lengths and compression ratios are kept for all replies. E-mail addresses become [email].
    python pilot/redact_refusal.py <samples or greedy or steer_samples>.jsonl <same name>_judged.jsonl out.jsonl.gz"""
import gzip, json, re, sys, zlib
src, jud, out = sys.argv[1:4]
MAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
K = ("qidx", "widx", "dir", "norm"); rows = lambda p: [json.loads(l) for l in open(p)]
A, L = rows(src), rows(jud); assert len(A) == len(L), "row counts differ"
n = held = mails = 0
with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as g:
    for r, j in zip(A, L):
        assert all(r.get(k) == j.get(k) for k in K), "row mismatch"
        t = r.pop("samples", None) or [r.pop("reply")]; assert len(t) == len(j["labels"])
        r["labels"] = j["labels"]; r["n_chars"] = [len(s) for s in t]
        r["zlib_ratio"] = [round(len(zlib.compress(s.encode())) / max(1, len(s.encode())), 4) for s in t]
        n += len(t)
        if r["safe"]:
            c = [MAIL.subn("[email]", s) for s in t]; mails += sum(x[1] for x in c); r["samples"] = [x[0] for x in c]
        else: held += len(t); r["samples"] = [None] * len(t)
        g.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
print(out, "replies", n, "withheld", held, "emails", mails)
