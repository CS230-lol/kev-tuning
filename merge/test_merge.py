"""Unit tests for merge/: run inside the Modal image (`modal run merge/merge_modal.py::selftest`), CPU only."""
import ast
import random
from pathlib import Path

import numpy as np
import pytest
import torch

import conda_utils as cu
import extract as X
import fit as F

HERE = Path(__file__).resolve().parent


def test_gather_ranges():
    K = torch.tensor([2, 3, 1, 4])
    off = torch.zeros(5, dtype=torch.long); off[1:] = torch.cumsum(K, 0)
    idx = torch.tensor([3, 0, 2])
    assert F.gather_ranges(off, idx).tolist() == [6, 7, 8, 9, 0, 1, 5]
    assert F.gather_ranges(off, torch.tensor([], dtype=torch.long)).tolist() == []


def test_nll_matches_cross_entropy():
    torch.manual_seed(0)
    K = torch.tensor([3, 2, 4, 3])
    z = torch.randn(int(K.sum()), dtype=torch.float64)
    y = torch.tensor([0, 1, 3, 2])
    ref, at = [], 0
    for k, l in zip(K.tolist(), y.tolist()):
        ref.append(torch.nn.functional.cross_entropy(z[at:at + k][None], torch.tensor([l])).item()); at += k
    assert abs(F.nll(z, K, y).item() - np.mean(ref)) < 1e-10


def test_recording_head_and_feature_logits_match_pointer_head():
    from kev.model import PointerHead
    torch.manual_seed(0)
    h = PointerHead(16, dp=8)
    rec = X.RecordingHead(h)
    hd, ho = torch.randn(16), torch.randn(3, 16)
    assert torch.allclose(rec(hd, ho), h(hd, ho))
    assert len(rec.calls) == 1 and torch.equal(rec.calls[0][1], ho)
    rec.temperature = 2.0
    assert h.temperature == 2.0
    D, O, K = torch.randn(4, 16), torch.randn(9, 16), torch.tensor([3, 2, 2, 2])
    z = X.head_logits(X.head_state(type("M", (), {"head": h})), D, O, K)
    at, ref = 0, []
    h.temperature = 1.0
    for i, k in enumerate(K.tolist()):
        ref.append(h(D[i], O[at:at + k])); at += k
    assert torch.allclose(z, torch.cat(ref).detach(), atol=1e-5)


# --- synthetic pair ---------------------------------------------------------------------------------------------------

def make_head(d, dp, g, P):
    """A head aligned with the latent: W @ P = R, so its logit is lat_o^T (R^T R) lat_d (PSD), informative about the label."""
    W = torch.randn(dp, P.shape[1], generator=g) @ torch.linalg.pinv(P)
    return {"Wq": W, "bq": torch.zeros(dp), "Wk": W.clone(), "bk": torch.zeros(dp), "scale": 1 / dp ** .5, "temperature_checkpoint": 1.0}


def synthetic(n_records=120, seed=0, da=16, db=12, dp=8, prefix="custom"):
    """Two 'models' whose features are noisy views of a latent; labels from the latent. Projections and heads are fixed
    (seed 1234) so every split shares them; `seed` draws the examples."""
    gp = torch.Generator().manual_seed(1234)
    Pa, Pb = torch.randn(da, 6, generator=gp), torch.randn(db, 6, generator=gp)
    ha, hb = make_head(da, dp, gp, Pa), make_head(db, dp, gp, Pb)
    g = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    rows, Da, Oa, Db, Ob, K = [], [], [], [], [], []
    for r in range(n_records):
        for q in F.JIGSAW_QUESTIONS:
            k = rng.choice([2, 3])
            lat_d, lat_o = torch.randn(6, generator=g), torch.randn(k, 6, generator=g)
            y = int((lat_o @ lat_d).argmax())
            Da.append(Pa @ lat_d + .5 * torch.randn(da, generator=g)); Oa.append(lat_o @ Pa.T + .5 * torch.randn(k, da, generator=g))
            Db.append(Pb @ lat_d + .5 * torch.randn(db, generator=g)); Ob.append(lat_o @ Pb.T + .5 * torch.randn(k, db, generator=g))
            K.append(k)
            rows.append({"id": f"{prefix}/{r}", "group": f"{prefix}/{r}", "question": q, "source": "custom", "task": q, "type": "choice",
                         "variant": "clean", "keys": [str(i) for i in range(k)], "label": y, "inference_temperature": 1.0})
    K = torch.tensor(K)
    Da, Db = torch.stack(Da).half(), torch.stack(Db).half()
    Oa, Ob = torch.cat(Oa).half(), torch.cat(Ob).half()

    def feats(rows, D, O, h):
        z = X.head_logits(h, D, O, K)
        rs, at = [], 0
        for r, k in zip(rows, K.tolist()):
            zz = z[at:at + k].double(); at += k
            rs.append({**r, "logits": zz.tolist(), "p": torch.softmax(zz, 0).tolist()})
        return F.Feats(rs, D, O, K)
    return feats(rows, Da, Oa, ha), feats(rows, Db, Ob, hb), ha, hb


def test_1c_start_is_1a_and_1d_start_is_1c():
    a, b, ha, hb = synthetic(10)
    za = F.head_logits(F.start_params([ha, hb], [2.0, 0.5]), [a, b]).double()
    assert torch.allclose(za, a.z / 2.0 + b.z / 0.5, atol=1e-4)
    zd = F.head_logits(F.start_params([ha, hb], [2.0, 0.5], cross=True), [a, b]).double()
    assert torch.allclose(zd, za, atol=1e-6)


def test_align_reorders_and_checks_labels():
    a, b, _, _ = synthetic(5)
    perm = torch.randperm(len(b.rows))
    bs = b.subset(perm)
    a2, b2, dropped = F.align(a, bs)
    assert dropped == {"a_only": 0, "b_only": 0}
    assert torch.allclose(b2.z, b.z) and torch.equal(b2.D, b.D) and torch.equal(b2.O, b.O)
    bad = b.subset(torch.arange(len(b.rows)))
    bad.rows[0] = {**bad.rows[0], "label": (bad.rows[0]["label"] + 1) % len(bad.rows[0]["keys"])}
    with pytest.raises(ValueError):
        F.align(a, bad)


def test_fit_1b_pooled_weights_move_toward_better_model():
    a, b, _, _ = synthetic(60)
    g = torch.Generator().manual_seed(0)
    noisy = a.z + 3 * torch.randn(a.z.shape, generator=g, dtype=a.z.dtype)   # model A made much worse
    t = F.fit_1b(noisy, b.z, [r["question"] for r in a.rows], a.K, F.labels_of(a), 1.0, 1.0)
    assert t["<pooled>"][1] > t["<pooled>"][0]


def test_run_pair_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 15)
    splits = {"jigsaw/calibration": synthetic(60, 1), "jigsaw/development": synthetic(80, 2),
              "jigsaw/train": synthetic(100, 3), "v7/regression": synthetic(20, 4)}
    _, _, ha, hb = splits["jigsaw/calibration"]   # heads are shared by every split (fixed seed in synthetic)

    def load(model, split):
        if split not in splits: raise FileNotFoundError(split)
        a, b, _, _ = splits[split]
        return a if model == "A" else b

    res = F.run_pair("main", ("A", "B"), load, {"A": ha, "B": hb}, tmp_path / "conda", tmp_path, log=lambda *_: None)
    assert set(res["combiners"]) >= {"single:A", "single:B", "1a", "1b", "1c", "1d", "1c-single:A", "1c-single:B", "1c-trainfit"}
    for c, e in res["combiners"].items():
        m = e["splits"]["jigsaw/development"]["metrics"]
        assert 0 <= m["acc"] <= 1 and np.isfinite(m["nll"]), c
    assert (tmp_path / "main" / "summary.md").exists()
    g = F.gate({"main": res})
    assert "main" in g["per_pair"]


def _functions(path, names):
    tree = ast.parse(Path(path).read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                node.body = node.body[1:]   # ignore docstrings
            out[node.name] = ast.dump(node)
    return out


def test_conda_helpers_identical_to_published():
    names = {"assemble", "drop_oldest", "trim", "jigsaw_intent"}
    original = HERE / "kev_conda_eval_original.py"
    if not original.exists():
        original = HERE.parent / "conda" / "kev_conda_eval.py"
    assert _functions(original, names) == _functions(HERE / "conda_utils.py", names)
    assert cu.drop_oldest("THREAD:\n> a\n> b\n\nREPLY:\nx") == "THREAD:\n> b\n\nREPLY:\nx"
