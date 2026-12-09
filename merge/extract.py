"""Readout-feature extraction: score records with a frozen checkpoint and keep the pointer head's inputs.

For every question the pointer head sees one `<decide>` hidden state h_d [d] and one `</opt>` hidden state per option
h_o [K, d] (kev/model.py::PointerHead). Phase 1 merges heads in pointer space, so it needs exactly those vectors. We
wrap the loaded model's head with a recorder, score records through kev's own LocalPredictor (fp32, TF32 off,
temperature 1.0: the same path every published Jigsaw/CONDA number went through), and save per shard:

    rows     kev.benchmark.prediction_rows() output, raw logits included (identical to evaluate_records' rows.json)
    D        [Nq, d] fp16, the <decide> state of each row, in row order
    O        [sum K, d] fp16, the option states, concatenated in row order
    K        [Nq] option count of each row
    skipped  record ids the encoder refused (ContextOverflow), with the reason

A parity check runs per shard: logits recomputed from the stored fp16 features through the checkpoint head must match
the recorded logits (max |dz| is saved; fp16 storage costs ~1e-3).
"""
import json
import time
from pathlib import Path

import torch
from torch import nn


class RecordingHead(nn.Module):
    """Wraps a PointerHead: forwards unchanged, and appends each call's (h_decide, h_opts) to `calls`."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = []

    @property
    def temperature(self):
        return self.inner.temperature

    @temperature.setter
    def temperature(self, value):
        self.inner.temperature = value

    def forward(self, h_decide, h_opts):
        self.calls.append((h_decide.detach().float().cpu(), h_opts.detach().float().cpu()))
        return self.inner(h_decide, h_opts)

    def many(self, *a, **k):  # serving batches only; the benchmark path never calls it
        raise RuntimeError("RecordingHead does not support many(); score through LocalPredictor.__call__")


def head_state(model):
    """The checkpoint head as plain tensors (fp32), for fitting on CPU."""
    h = model.head.inner if isinstance(model.head, RecordingHead) else model.head
    return {"Wq": h.q.weight.detach().float().cpu(), "bq": h.q.bias.detach().float().cpu(),
            "Wk": h.k.weight.detach().float().cpu(), "bk": h.k.bias.detach().float().cpu(),
            "scale": float(h.scale), "temperature_checkpoint": float(h.temperature)}


def head_logits(head, D, O, K):
    """Pointer logits for many rows from stored features: z = (k(h_o) . q(h_d)) * scale, per row."""
    q = D.float() @ head["Wq"].T + head["bq"]
    k = O.float() @ head["Wk"].T + head["bk"]
    owner = torch.repeat_interleave(torch.arange(len(K)), torch.as_tensor(K))
    return (k * q[owner]).sum(-1) * head["scale"]


def extract(predictor, records, out_path, log=print):
    """Score `records` with `predictor` (a kev LocalPredictor at temperature 1.0), saving rows + features to out_path."""
    from kev.benchmark import prediction_rows
    from kev.predictors import ContextOverflow

    model = predictor.model
    if not isinstance(model.head, RecordingHead):
        model.head = RecordingHead(model.head)
    rec = model.head
    rows, D, O, K, skipped = [], [], [], [], []
    started = time.time()
    for n, record in enumerate(records, 1):
        rec.calls.clear()
        try:
            pred = predictor(record)
        except ContextOverflow as error:
            skipped.append({"id": record["_meta"]["id"], "error": str(error)}); continue
        new_rows = prediction_rows(record, pred)
        if len(rec.calls) != len(new_rows):
            raise RuntimeError(f"{record['_meta']['id']}: {len(rec.calls)} head calls for {len(new_rows)} questions")
        for row, (hd, ho) in zip(new_rows, rec.calls):
            if ho.shape[0] != len(row["keys"]):
                raise RuntimeError(f"{row['id']}/{row['question']}: {ho.shape[0]} option states for {len(row['keys'])} options")
            D.append(hd.half()); O.append(ho.half()); K.append(ho.shape[0])
        rows.extend(new_rows)
        if n % 100 == 0:
            log(f"{n}/{len(records)} records, {(time.time() - started) / n:.2f}s/record")
    D = torch.stack(D) if D else torch.zeros(0, 0, dtype=torch.float16)
    O = torch.cat(O) if O else torch.zeros(0, 0, dtype=torch.float16)
    K = torch.tensor(K, dtype=torch.long)
    parity = None
    if rows:
        z = head_logits(head_state(model), D, O, K)
        recorded = torch.tensor([v for r in rows for v in r["logits"]])
        parity = float((z - recorded).abs().max())
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".partial")
    torch.save({"rows": rows, "D": D, "O": O, "K": K, "skipped": skipped, "parity_max_abs_dlogit": parity,
                "seconds": time.time() - started}, tmp)
    tmp.rename(out_path)
    log(f"saved {out_path}: {len(rows)} rows, {len(skipped)} records skipped, parity max |dz| {parity}")
    return {"rows": len(rows), "skipped": len(skipped), "parity": parity}


def load_split(paths):
    """Concatenate shard files (in the given order) -> dict with rows, D, O, K, offsets (start of each row in O)."""
    rows, D, O, K, skipped, parity = [], [], [], [], [], []
    for p in paths:
        s = torch.load(p, weights_only=False)
        rows += s["rows"]; skipped += s["skipped"]
        if s["rows"]:
            D.append(s["D"]); O.append(s["O"]); K.append(s["K"]); parity.append(s["parity_max_abs_dlogit"])
    K = torch.cat(K)
    offsets = torch.zeros(len(K) + 1, dtype=torch.long); offsets[1:] = torch.cumsum(K, 0)
    return {"rows": rows, "D": torch.cat(D), "O": torch.cat(O), "K": K, "offsets": offsets, "skipped": skipped,
            "parity_max_abs_dlogit": max(parity) if parity else None}


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, allow_nan=False))
