"""Phase 1: merge two frozen Kev checkpoints' pointer heads, on cached readout features (merge/extract.py).

Every combiner produces one logit per option of every question; rows are kev benchmark rows with those logits, so all
metrics are kev.metrics' own (acc, NLL, Brier, ECE, coverage at 5% error; paired cluster bootstrap).

    single:<m>   each model alone, its own head, temperature fitted on Jigsaw calibration (= the published numbers)
    1a           z = z_A / T_A + z_B / T_B, then one temperature refitted on calibration            (no training)
    1b           z = w_A[g] z_A + w_B[g] z_B, g = Jigsaw question (7 weights each), unseen questions use the pooled
                 weight; fitted on calibration by NLL                                                 (16 numbers)
    1c           both heads side by side: z = a_A s (k_A(h_A,o) . q_A(h_A,d)) + a_B s (...), started from the two
                 trained heads and fine-tuned on calibration (L2 toward the start)                    (= block-diagonal
                 head over [h_A; h_B])
    1d           1c plus low-rank cross blocks: q_A also reads h_B,d and k_A also reads h_B,o (and vice versa); the
                 cross blocks start at zero, so 1d starts exactly at 1c's start
    1c-single:<m>  one head fine-tuned alone with 1c's protocol: separates "merging helps" from "fitting a head on
                 calibration helps"
    1c-trainfit  1c fitted on the training split (which the backbones were fine-tuned on): the stacking pitfall, as an
                 ablation

Protocol for 1c / 1d / 1c-single (all hyperparameters chosen without the development split):
    grouped 5-fold CV on calibration (kev.metrics.grouped_folds: a record's questions stay together) over
    lambda in LAMBDAS and epochs 1..EPOCHS -> (lambda*, E*) minimising mean held-out NLL; out-of-fold logits at
    (lambda*, E*) -> temperature (kev.metrics.fit_temperature); final head = all of calibration at (lambda*, E*).

Evaluation splits: Jigsaw development (1,000 records x 7), decision-v7 regression sample (forgetting check), CONDA
without / with context (UCA, U-F1, T-F1, JSA via conda/conda_eval.py). Reference for deltas = the pair member with the
lower calibration NLL (chosen without looking at development).
"""
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

LAMBDAS = (0.1, 1.0, 10.0)
EPOCHS = 200
LR = 1e-4   # ~2-5x the delta lrs the heads were trained with; E = 0 (keep the trained heads) is always a candidate
CROSS_RANK = 32
FOLDS = 5
SEED = 0
CHUNK = 8192
JIGSAW_QUESTIONS = ("toxic", "severe_toxicity", "obscene", "sexual_explicit", "identity_attack", "insult", "threat")
BOOT_METRICS = ("acc", "nll", "brier", "ece", "coverage_at_5pct_error")
REPORT_METRICS = ("n", "acc", "nll", "brier", "ece", "coverage_at_5pct_error", "confident_error_rate")


# --- features ------------------------------------------------------------------------------------------------------

class Feats:
    """One model's features for one split, rows in a fixed order. D [N, d] fp16, O [M, d] fp16, K [N]."""

    def __init__(self, rows, D, O, K):
        self.rows, self.D, self.O, self.K = rows, D, O, torch.as_tensor(K, dtype=torch.long)
        self.offsets = torch.zeros(len(self.K) + 1, dtype=torch.long); self.offsets[1:] = torch.cumsum(self.K, 0)
        self.z = torch.tensor([v for r in rows for v in r["logits"]], dtype=torch.float64)   # recorded raw logits

    def subset(self, idx):
        idx = torch.as_tensor(idx, dtype=torch.long)
        oidx = gather_ranges(self.offsets, idx)
        return Feats([self.rows[i] for i in idx.tolist()], self.D[idx], self.O[oidx], self.K[idx])


def gather_ranges(offsets, idx):
    """Concatenated option indices of rows `idx`."""
    starts, lens = offsets[idx], offsets[idx + 1] - offsets[idx]
    if len(idx) == 0: return torch.zeros(0, dtype=torch.long)
    base = torch.repeat_interleave(starts - torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), lens[:-1]]), 0), lens)
    return base + torch.arange(int(lens.sum()))


def key(r):
    return r["id"], r["question"]


def align(a, b):
    """Restrict two models' features to their common questions, in a's order; checks labels / options agree."""
    kb = {key(r): i for i, r in enumerate(b.rows)}
    ia, ib = [], []
    for i, r in enumerate(a.rows):
        j = kb.get(key(r))
        if j is None: continue
        o = b.rows[j]
        if r["keys"] != o["keys"] or r["label"] != o["label"]:
            raise ValueError(f"{key(r)}: options or label differ between models")
        ia.append(i); ib.append(j)
    dropped = {"a_only": len(a.rows) - len(ia), "b_only": len(b.rows) - len(ib)}
    return a.subset(ia), b.subset(ib), dropped


# --- logits ---------------------------------------------------------------------------------------------------------

def owner_of(K):
    return torch.repeat_interleave(torch.arange(len(K)), K)


def member_logits(p, F, other=None, rows=None):
    """Pointer logits of one head member on rows `rows` (slice) of features F (cross terms read `other`)."""
    lo, hi = (0, len(F.K)) if rows is None else rows
    D = F.D[lo:hi].float(); O = F.O[F.offsets[lo]:F.offsets[hi]].float()
    q = D @ p["Wq"].T + p["bq"]; k = O @ p["Wk"].T + p["bk"]
    if "Aq" in p:
        Do = other.D[lo:hi].float(); Oo = other.O[other.offsets[lo]:other.offsets[hi]].float()
        q = q + (Do @ p["Aq"].T) @ p["Bq"].T
        k = k + (Oo @ p["Ak"].T) @ p["Bk"].T
    own = owner_of(F.K[lo:hi])
    return p["alpha"] * p["scale"] * (k * q[own]).sum(-1)


def head_logits(params, feats, chunked=True):
    """Sum over members. params: list of member dicts (one or two); feats: matching list of Feats."""
    N = len(feats[0].K)
    step = CHUNK if chunked else N
    out = []
    for lo in range(0, N, step):
        hi = min(N, lo + step)
        z = 0
        for m, p in enumerate(params):
            z = z + member_logits(p, feats[m], feats[1 - m] if len(feats) == 2 else None, (lo, hi))
        out.append(z)
    return torch.cat(out) if out else torch.zeros(0)


def nll(z, K, labels):
    """Mean cross-entropy over questions with ragged option counts."""
    off = torch.zeros(len(K) + 1, dtype=torch.long); off[1:] = torch.cumsum(K, 0)
    own = owner_of(K)
    m = torch.full((len(K),), -torch.inf, dtype=z.dtype).scatter_reduce(0, own, z, "amax")
    lse = m + torch.zeros(len(K), dtype=z.dtype).index_add(0, own, torch.exp(z - m[own])).log()
    return (lse - z[off[:-1] + labels]).mean()


def labels_of(F):
    return torch.tensor([r["label"] for r in F.rows], dtype=torch.long)


# --- rows and metrics -----------------------------------------------------------------------------------------------

def rows_with_logits(rows, z, K):
    out, at = [], 0
    for r, k in zip(rows, K.tolist()):
        zz = np.asarray(z[at:at + k], dtype=float); at += k
        p = np.exp(zz - zz.max()); p /= p.sum()
        out.append({**r, "logits": zz.tolist(), "p": p.tolist(), "inference_temperature": 1.0})
    return out


def temper(rows, T):
    from kev.metrics import tempered_row
    return [tempered_row(r, T) for r in rows]


def fit_T(rows):
    from kev.metrics import TEMPERATURE_FIT, fit_temperature
    return fit_temperature(rows, **TEMPERATURE_FIT)


def report(rows_T):
    from kev.metrics import metrics, scored_rows
    m = metrics(scored_rows(rows_T))
    return {k: m[k] for k in REPORT_METRICS}


def bootstrap(cand_T, ref_T):
    from kev.metrics import paired_bootstrap
    out = {}
    for metric in BOOT_METRICS:
        b = paired_bootstrap(cand_T, ref_T, samples=1000, seed=SEED, metric=metric, aggregation="micro")
        out[metric] = {"delta": b[f"micro_{metric}_delta"], "ci95": b["ci95"]}
    return out


def conda_scores(rows_T, data):
    import conda_utils as cu
    from conda_eval import evaluate
    gl, gs = cu.gold(data)
    labels, jig, seqs = cu.assemble(rows_T, cu.index(data), gs)
    keep = ("UCA", "U-F1(E)", "U-F1(I)", "U-F1(A)", "U-F1(O)", "T-F1", "JSA")
    r = evaluate(gl, gs, labels, seqs)
    return {k: r[k] for k in keep}


# --- training -------------------------------------------------------------------------------------------------------

def start_params(heads, temps, cross=False, seed=SEED):
    """Member dicts from checkpoint heads; alpha = 1 / T. Cross blocks: A random (std 1/sqrt(d_other)), B = 0."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for m, (h, T) in enumerate(zip(heads, temps)):
        p = {"Wq": h["Wq"].clone(), "bq": h["bq"].clone(), "Wk": h["Wk"].clone(), "bk": h["bk"].clone(),
             "scale": h["scale"], "alpha": torch.tensor(1.0 / T, dtype=torch.float32)}
        if cross:
            d_other, dp = heads[1 - m]["Wq"].shape[1], h["Wq"].shape[0]
            for n in ("q", "k"):
                p["A" + n] = torch.randn(CROSS_RANK, d_other, generator=g) / math.sqrt(d_other)
                p["B" + n] = torch.zeros(dp, CROSS_RANK)
        out.append(p)
    return out


TRAINABLE = ("Wq", "bq", "Wk", "bk", "alpha", "Aq", "Bq", "Ak", "Bk")


def penalty(params, start):
    """L2 toward the start, relative to the scale of each head's own weights (dimensionless). Cross B starts at 0 and
    is measured against its member's W scale; A (random projection) is left free, B carries the cross terms."""
    total = 0
    for p, s in zip(params, start):
        for n in ("Wq", "bq", "Wk", "bk"):
            total = total + ((p[n] - s[n]) ** 2).mean() / (s[n] ** 2).mean().clamp_min(1e-12)
        for n, ref in (("Bq", "Wq"), ("Bk", "Wk")):
            if n in p:
                total = total + (p[n] ** 2).mean() / (s[ref] ** 2).mean()
    return total


def train(start, feats, lam, epochs, val=None):
    """Full-batch Adam on calibration features. Returns (params, held-out NLL per epoch or None)."""
    params = [{k: (v.clone().requires_grad_(True) if torch.is_tensor(v) and k in TRAINABLE else v) for k, v in p.items()} for p in start]
    opt = torch.optim.Adam([v for p in params for k, v in p.items() if torch.is_tensor(v) and v.requires_grad], lr=LR)
    y = labels_of(feats[0]); K = feats[0].K
    yv = labels_of(val[0]) if val else None
    curve = []
    if val:   # curve[e] = held-out NLL after e epochs; curve[0] is the start, so "no update" can win the CV
        with torch.no_grad():
            curve.append(float(nll(head_logits(params, val), val[0].K, yv)))
    for _ in range(epochs):
        opt.zero_grad()
        loss = nll(head_logits(params, feats, chunked=False), K, y) + lam * penalty(params, start)
        loss.backward(); opt.step()
        if val:
            with torch.no_grad():
                curve.append(float(nll(head_logits(params, val), val[0].K, yv)))
    return [{k: (v.detach() if torch.is_tensor(v) else v) for k, v in p.items()} for p in params], (curve or None)


def cv_fit(start, cal, log=print):
    """Grouped K-fold CV over LAMBDAS x epochs. -> (final params, T from out-of-fold logits, chosen config)."""
    from kev.metrics import grouped_folds
    fold = grouped_folds(cal[0].rows, FOLDS, SEED)
    curves = {}
    for lam in LAMBDAS:
        cs = []
        for f in range(FOLDS):
            tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            _, c = train(start, [F.subset(tr) for F in cal], lam, EPOCHS, [F.subset(va) for F in cal])
            cs.append(c)
        curves[lam] = np.mean(cs, 0)
    lam, E = min(((l, int(np.argmin(c))) for l, c in curves.items()), key=lambda t: curves[t[0]][t[1]])
    log(f"  cv: lambda {lam}, epochs {E}, held-out NLL {curves[lam][E]:.4f} (start {curves[lam][0]:.4f})")
    z_oof = torch.zeros(int(cal[0].K.sum()), dtype=torch.float64)
    for f in range(FOLDS):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        p, _ = train(start, [F.subset(tr) for F in cal], lam, E)
        with torch.no_grad():
            z_oof[gather_ranges(cal[0].offsets, torch.as_tensor(va))] = head_logits(p, [F.subset(va) for F in cal]).double()
    T = fit_T(rows_with_logits(cal[0].rows, z_oof, cal[0].K))
    final, _ = train(start, cal, lam, E)
    return final, T, {"lambda": lam, "epochs": E, "cv_nll": float(curves[lam][E]), "cv_nll_start": float(curves[lam][0]),
                      "cv_curves": {str(l): [float(x) for x in c] for l, c in curves.items()}, "oof_temperature": T}


def fit_1b(za, zb, groups, K, y, Ta, Tb, lam=1e-2):
    """w[g] = w_pooled + delta[g] per member; L2 on delta; LBFGS on NLL. Returns weight table."""
    names = list(JIGSAW_QUESTIONS)
    gi = torch.tensor([names.index(g) + 1 if g in names else 0 for g in groups])
    own = owner_of(K); gi_o = gi[own]
    base = torch.tensor([1 / Ta, 1 / Tb], dtype=torch.float64, requires_grad=True)
    delta = torch.zeros(len(names) + 1, 2, dtype=torch.float64, requires_grad=True)   # row 0 unused (pooled)
    opt = torch.optim.LBFGS([base, delta], max_iter=500, line_search_fn="strong_wolfe")

    def weights(gidx):
        d = delta.clone(); d = torch.cat([torch.zeros(1, 2, dtype=d.dtype), d[1:]])
        return base[None] + d[gidx]

    def closure():
        opt.zero_grad()
        w = weights(gi_o)
        loss = nll(w[:, 0] * za + w[:, 1] * zb, K, y) + lam * (delta[1:] ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        table = {"<pooled>": base.tolist()}
        for i, n in enumerate(names, 1): table[n] = (base + delta[i]).tolist()
    return table


def apply_1b(table, za, zb, rows, K):
    own = owner_of(K)
    w = torch.tensor([table.get(r["question"], table["<pooled>"]) for r in rows], dtype=torch.float64)[own]
    return w[:, 0] * za + w[:, 1] * zb


# --- the experiment -------------------------------------------------------------------------------------------------

def run_pair(name, members, load, heads, conda_data, out_dir, log=print, trainfit=True):
    """members: (model_a, model_b); load(model, split) -> Feats; heads[model] -> head dict.
    Writes out_dir/<name>/results.json and returns it."""
    A, B = members
    res = {"pair": name, "members": members, "combiners": {}, "alignment": {}}
    feats = {}

    def pair_split(split):
        if split not in feats:
            a, b, dropped = align(load(A, split), load(B, split))
            res["alignment"][split] = {**dropped, "n_questions": len(a.rows)}
            feats[split] = (a, b)
        return feats[split]

    def drop(split):
        feats.pop(split, None)

    cal = pair_split("jigsaw/calibration")
    ycal = labels_of(cal[0])
    T = {m: fit_T(rows_with_logits(F.rows, F.z, F.K)) for m, F in zip(members, cal)}
    cal_nll = {m: float(nll(F.z / T[m], F.K, ycal)) for m, F in zip(members, cal)}
    ref = min(members, key=cal_nll.get)
    res.update(temperatures=T, calibration_nll=cal_nll, reference=ref)
    log(f"[{name}] T {T}, calibration NLL {cal_nll}, reference {ref}")

    # every combiner: a function (pair features) -> logits, plus its temperature
    combiners = {}
    for i, m in enumerate(members):
        combiners[f"single:{m}"] = (lambda F, i=i: F[i].z, T[m], {})
    combiners["1a"] = (lambda F: F[0].z / T[A] + F[1].z / T[B], None, {})
    table = fit_1b(cal[0].z, cal[1].z, [r["question"] for r in cal[0].rows], cal[0].K, ycal, T[A], T[B])
    combiners["1b"] = (lambda F: apply_1b(table, F[0].z, F[1].z, F[0].rows, F[0].K), 1.0, {"weights": table})
    log(f"[{name}] 1b weights {json.dumps({k: [round(x, 3) for x in v] for k, v in table.items()})}")

    heads_ab = [heads[A], heads[B]]
    for label, start, idx in (("1c", start_params(heads_ab, [T[A], T[B]]), (0, 1)),
                              ("1d", start_params(heads_ab, [T[A], T[B]], cross=True), (0, 1)),
                              (f"1c-single:{A}", start_params([heads[A]], [T[A]]), (0,)),
                              (f"1c-single:{B}", start_params([heads[B]], [T[B]]), (1,))):
        log(f"[{name}] fitting {label}")
        p, Tc, cfg = cv_fit(start, [cal[i] for i in idx], log)
        combiners[label] = (lambda F, p=p, idx=idx: head_logits(p, [F[i] for i in idx]).double(), Tc, cfg)
        if label == "1c": p1c, cfg1c = p, cfg

    if trainfit:
        log(f"[{name}] fitting 1c-trainfit on the training split (lambda {cfg1c['lambda']}, epochs {cfg1c['epochs']})")
        tr = pair_split("jigsaw/train")
        p_tr, _ = train(start_params(heads_ab, [T[A], T[B]]), list(tr), cfg1c["lambda"], cfg1c["epochs"])
        drop("jigsaw/train")
        with torch.no_grad():
            T_tr = fit_T(rows_with_logits(cal[0].rows, head_logits(p_tr, list(cal)).double(), cal[0].K))
        combiners["1c-trainfit"] = (lambda F: head_logits(p_tr, list(F)).double(), T_tr, {"lambda": cfg1c["lambda"], "epochs": cfg1c["epochs"]})

    # temperatures still to fit on calibration (1a)
    for c, (fn, Tc, cfg) in list(combiners.items()):
        if Tc is None:
            with torch.no_grad():
                combiners[c] = (fn, fit_T(rows_with_logits(cal[0].rows, fn(cal), cal[0].K)), cfg)
    for c, (fn, Tc, cfg) in combiners.items():
        res["combiners"][c] = {"temperature": Tc, "config": {k: v for k, v in cfg.items() if k != "cv_curves"},
                               "cv_curves": cfg.get("cv_curves"), "splits": {}}

    for split in ("jigsaw/development", "v7/regression", "conda/noctx", "conda/ctx"):
        try:
            F = pair_split(split)
        except FileNotFoundError as e:
            log(f"[{name}] {split}: missing features ({e}); skipped"); continue
        log(f"[{name}] evaluating on {split} ({len(F[0].rows)} questions)")
        rowsT = {}
        for c, (fn, Tc, _) in combiners.items():
            with torch.no_grad():
                rowsT[c] = temper(rows_with_logits(F[0].rows, fn(F), F[0].K), Tc)
        for c in combiners:
            entry = {}
            if split.startswith("conda/"):
                entry["conda"] = conda_scores(rowsT[c], conda_data)
            else:
                entry["metrics"] = report(rowsT[c])
                if c != f"single:{ref}":
                    entry["vs_reference"] = bootstrap(rowsT[c], rowsT[f"single:{ref}"])
            if split == "jigsaw/development":
                entry["p"] = [r["p"] for r in rowsT[c]]
            res["combiners"][c]["splits"][split] = entry
        rowsT.clear(); drop(split)

    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, allow_nan=False))
    (out / "summary.md").write_text(summary_md(res))
    return res


def summary_md(res):
    ref = res["reference"]
    lines = [f"# {res['pair']}: {' + '.join(res['members'])}", "", f"Reference (lower calibration NLL): `{ref}`", ""]
    lines += ["## Jigsaw development and decision-v7", "",
              "| combiner | T | Jigsaw acc | Δacc [95% CI] | NLL | ΔNLL [95% CI] | Brier | ECE | cov@5% | v7 acc | Δv7 acc [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "–" if x is None else f"{x:.3f}"
    ci = lambda b, m: "–" if not b else f"{b[m]['delta']:+.3f} [{b[m]['ci95'][0]:+.3f}, {b[m]['ci95'][1]:+.3f}]"
    for c, e in res["combiners"].items():
        j = e["splits"].get("jigsaw/development", {}); v = e["splits"].get("v7/regression", {})
        jm, vm = j.get("metrics", {}), v.get("metrics", {})
        lines.append(f"| {c} | {e['temperature']:.3f} | {f(jm.get('acc'))} | {ci(j.get('vs_reference'), 'acc')} | {f(jm.get('nll'))} | "
                     f"{ci(j.get('vs_reference'), 'nll')} | {f(jm.get('brier'))} | {f(jm.get('ece'))} | {f(jm.get('coverage_at_5pct_error'))} | "
                     f"{f(vm.get('acc'))} | {ci(v.get('vs_reference'), 'acc')} |")
    for split in ("conda/noctx", "conda/ctx"):
        lines += ["", f"## CONDA {split.split('/')[1]}", "", "| combiner | UCA | U-F1 E | U-F1 I | U-F1 A | U-F1 O | T-F1 | JSA |", "|---|---|---|---|---|---|---|---|"]
        for c, e in res["combiners"].items():
            s = e["splits"].get(split, {}).get("conda")
            if s: lines.append(f"| {c} | " + " | ".join(f(s[k]) for k in ("UCA", "U-F1(E)", "U-F1(I)", "U-F1(A)", "U-F1(O)", "T-F1", "JSA")) + " |")
    lines += ["", "## Fitted configurations", ""]
    for c, e in res["combiners"].items():
        if e["config"]: lines.append(f"- `{c}`: {json.dumps(e['config'])}")
    lines += ["", f"Alignment: {json.dumps(res['alignment'])}"]
    return "\n".join(lines) + "\n"


def gate(results):
    """Phase 1 gate on the main pair, read against the same-family controls. A combiner passes on a split when its
    paired-bootstrap 95% CI vs the reference excludes zero in the improving direction (acc up or NLL down)."""
    out = {}
    for name, res in results.items():
        g = {}
        for c, e in res["combiners"].items():
            if c.startswith("single:"): continue
            row = {}
            for split in ("jigsaw/development", "v7/regression"):
                b = e["splits"].get(split, {}).get("vs_reference")
                if b:
                    row[split] = {"acc_up": b["acc"]["ci95"][0] > 0, "nll_down": b["nll"]["ci95"][1] < 0,
                                  "acc_delta": b["acc"]["delta"], "nll_delta": b["nll"]["delta"]}
            for split in ("conda/noctx", "conda/ctx"):
                s = e["splits"].get(split, {}).get("conda"); r = res["combiners"][f"single:{res['reference']}"]["splits"].get(split, {}).get("conda")
                if s and r: row[split] = {"UCA_delta": s["UCA"] - r["UCA"], "JSA_delta": s["JSA"] - r["JSA"], "bootstrap": False}
            g[c] = row
        out[name] = g
    main = out.get("main", {})
    passed = [c for c, row in main.items() if not c.startswith("1c-single") and c != "1c-trainfit"
              and any(v.get("acc_up") or v.get("nll_down") for k, v in row.items() if k in ("jigsaw/development", "v7/regression"))]
    return {"per_pair": out, "main_pair_combiners_with_separated_gain": passed,
            "note": "CONDA deltas are not bootstrapped. Compare each main-pair gain with the same combiner's gain on the "
                    "same-family pairs (control-qwen, control-llama) and with 1c-single before calling it a merge effect."}
