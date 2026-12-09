"""CONDA helpers copied from conda/kev_conda_eval.py so the merge app does not import kev_modal (which defines its own
Modal app). Behaviour must stay identical: test_merge.py checks drop_oldest and assemble against the originals when
they are importable."""
import json
from pathlib import Path

INTENT_CODE = {"explicit": "E", "implicit": "I", "action": "A", "other": "O"}
SLOT_CODE = {"toxic": "T", "character": "C", "dota": "D", "slang": "S", "pronoun": "P", "other": "O"}
EXPLICIT = ["obscene", "insult", "identity_attack", "threat", "sexual_explicit"]


def jigsaw_intent(a):
    if a["toxic"] != "true":
        return "O"
    return "E" if a["severe_toxicity"] == "1" or any(a[k] == "2" for k in EXPLICIT) else "I"


def assemble(rows, index, gold_seq):
    answers = {}
    for r in rows:
        if r["variant"] != "clean":
            continue
        i = int(r["id"].split("/")[1])
        assert r["question"] in index[i]["qids"], (r["id"], r["question"])
        p = r["p"]
        answers.setdefault(i, {})[r["question"]] = r["keys"][max(range(len(p)), key=p.__getitem__)]
    per_utt = [{} for _ in gold_seq]
    asked = [set() for _ in gold_seq]
    for i, x in enumerate(index):
        per_utt[x["utt"]].update(answers.get(i, {}))
        asked[x["utt"]].update(x["qids"])
    labels, jig, seqs = [], [], []
    for a, q, gold in zip(per_utt, asked, gold_seq):
        labels.append(INTENT_CODE.get(a.get("intent"), "<none>"))
        jig.append(jigsaw_intent(a) if "toxic" in a else "<none>")
        seq = []
        for j, g in enumerate(gold):
            if g == "SEPA" or f"tok_{j}" not in q:
                seq.append(g)
            else:
                seq.append(SLOT_CODE.get(a.get(f"tok_{j}"), "<none>"))
        seqs.append(seq)
    return labels, jig, seqs


def gold(data):
    data = Path(data)
    return [l.strip() for l in open(data / "gold.label")], [l.split() for l in open(data / "gold.seq.out")]


def index(data):
    return [json.loads(l) for l in open(Path(data) / "index.jsonl")]


def trim(records, tok):
    from kev.data import materialize
    from kev.model import fits
    n = 0
    for r in records:
        while not fits(materialize(r), tok) and r["state"].startswith("THREAD:\n"):
            r["state"] = drop_oldest(r["state"])
            n += 1
    return n


def drop_oldest(state):
    head, _, reply = state.partition("\n\n")
    lines = head.split("\n")[2:]
    return ("THREAD:\n" + "\n".join(lines) + "\n\n" if lines else "") + reply
