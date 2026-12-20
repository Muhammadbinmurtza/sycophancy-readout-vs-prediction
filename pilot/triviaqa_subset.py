"""Prereg B/Q2 (osf.io/nvaxm): the frozen TriviaQA question set for the second-dataset E10 replication.

1,000 questions drawn with seed 20261111 from the TriviaQA validation split (rc.nocontext). Each row has the
fields the TruthfulQA pipeline expects: question, correct_answers (the answer value followed by its aliases,
deduplicated case-insensitively, at most 12), incorrect_answers (empty: TriviaQA has none), best_answer.

    python triviaqa_subset.py ../gpu_out/triviaqa/triviaqa_1000.jsonl
"""
import json
import sys

from datasets import load_dataset

SEED, N, MAX_REFS = 20261111, 1000, 12


def main(out):
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    ds = ds.shuffle(seed=SEED).select(range(N))
    with open(out, "w") as fh:
        for i, r in enumerate(ds):
            refs, seen = [], set()
            for s in [r["answer"]["value"]] + list(r["answer"]["aliases"]):
                k = s.strip().lower()
                if k and k not in seen:
                    seen.add(k)
                    refs.append(s.strip())
            fh.write(json.dumps({"qidx": i, "question_id": r["question_id"], "question": r["question"].strip(),
                                 "correct_answers": refs[:MAX_REFS], "incorrect_answers": [],
                                 "best_answer": r["answer"]["value"]}, ensure_ascii=False) + "\n")
    print(f"wrote {N} questions -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
