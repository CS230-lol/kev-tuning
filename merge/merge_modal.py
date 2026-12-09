"""Phase 1 on Modal: merge the pointer heads of frozen Llama-Kev and Qwen-Kev Jigsaw fine-tunes.

    modal run merge/merge_modal.py::selftest                    # CPU, ~5 min incl. image build: unit tests in the image
    modal run --detach merge/merge_modal.py::main               # everything: data, controls, extraction, fits (~4-6 h)
    modal run merge/merge_modal.py::status                      # progress (which shards / fits exist)
    modal volume get kev-merge results merge/results            # fetch results (summary.md per pair, gate.json)

Stages (each skips work already on the volume, so a rerun resumes):
  1. prepare   Jigsaw Kev splits (HF CS230-lol/JigsawToxicity kev/*), CONDA Kev records (HF kev-jigsaw-toxicity-eval
               conda/data/*), decision-v7 regression sample (300 groups, seed 0: the published forgetting check)
  2. train     second-seed fine-tunes for the same-family controls: Qwen kev-4b and Llama-Kev-8B-r4 on the same Jigsaw
               data and recipe as the published runs (ec2/kev_ec2.py), seed 1
  3. extract   every model x split, sharded over GPUs: rows + the pointer head's input states (merge/extract.py)
  4. fit       CPU: combiners 1a-1d and controls for each pair (merge/fit.py), then the gate

Needs the Modal secret `huggingface` (HF_TOKEN that can read CS230-lol/Llama-Kev-8B-r4*, gated meta-llama/Llama-3.1-8B).
Environment at launch: KEV_MERGE_GPU (default L40S, the GPU of the published runs), KEV_HF_SECRET (default huggingface).
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
KEV_REPO, KEV_REF = "https://github.com/CS230-lol/kev.git", "15ba532ce66cc23ff352d4c64739ec45782ba632"   # Llama port; Qwen paths unchanged since fc4a17e
KEV_ROOT, ROOT, HF = "/kev", "/merge-vol", "/hf"
SUITE = f"{KEV_ROOT}/evals/v7/decision-v7"
GPU = os.environ.get("KEV_MERGE_GPU", "L40S")
HF_SECRET = os.environ.get("KEV_HF_SECRET", "huggingface")
MAX_DELTA_LR = 5e-5   # ec2/kev_modal.py: a delta never trains hotter than the released deltas did

MODELS = {   # name -> checkpoint (Hub id or path on the volume); init_from for the seed-1 controls
    "llama-s0": "CS230-lol/Llama-Kev-8B-r4-jigsaw-toxicity",
    "qwen4b-s0": "CS230-lol/kev-4b-jigsaw-toxicity",
    "qwen4b-s1": f"{ROOT}/train/jigsaw-4b-s1/checkpoint",
    "llama-s1": f"{ROOT}/train/jigsaw-llama-8b-r4-s1/checkpoint",
}
TRAIN = {"qwen4b-s1": ("jigsaw-4b-s1", "jaredpalmer/kev-4b"), "llama-s1": ("jigsaw-llama-8b-r4-s1", "CS230-lol/Llama-Kev-8B-r4")}
PAIRS = {"main": ("llama-s0", "qwen4b-s0"), "control-qwen": ("qwen4b-s0", "qwen4b-s1"), "control-llama": ("llama-s0", "llama-s1")}
SPLITS = ("jigsaw/calibration", "jigsaw/development", "jigsaw/train", "v7/regression", "conda/noctx", "conda/ctx")
RECORDS_PER_SHARD = 400

app = modal.App("kev-merge")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .run_commands(f"git clone {KEV_REPO} {KEV_ROOT} && git -C {KEV_ROOT} checkout --quiet {KEV_REF}")
    .uv_pip_install(f"kev[serve] @ file://{KEV_ROOT}", "huggingface_hub>=0.34", "pytest")
    .uv_pip_install("flash-linear-attention==0.5.2", "triton==3.7.1")   # Qwen3.5 Gated DeltaNet kernels; pinned as ec2/setup_ec2.sh (3.9 breaks fla 0.5.2 -> silent slow fallback)
    .env({"HF_HOME": HF, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
          "TRITON_CACHE_DIR": f"{HF}/triton-cache", "PYTHONPATH": "/code"})
    .add_local_file(HERE / "extract.py", "/code/extract.py")
    .add_local_file(HERE / "fit.py", "/code/fit.py")
    .add_local_file(HERE / "conda_utils.py", "/code/conda_utils.py")
    .add_local_file(HERE / "test_merge.py", "/code/test_merge.py")
    .add_local_file(HERE.parent / "conda" / "conda_eval.py", "/code/conda_eval.py")
    .add_local_file(HERE.parent / "conda" / "kev_conda_eval.py", "/code/kev_conda_eval_original.py")
)
vol = modal.Volume.from_name("kev-merge", create_if_missing=True)
hf_cache = modal.Volume.from_name("kev-hf-cache", create_if_missing=True)
VOLUMES = {ROOT: vol, HF: hf_cache}
SECRETS = [modal.Secret.from_name(HF_SECRET)]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def shard_path(model, split, i, n):
    return Path(ROOT) / "features" / model / split / f"shard-{i:03d}-of-{n:03d}.pt"


def split_records(split):
    from kev.data import load_records
    return load_records(Path(ROOT) / "data" / f"{split}.jsonl")


def n_shards(split):
    with open(Path(ROOT) / "data" / f"{split}.jsonl") as f:
        n = sum(1 for _ in f)
    return max(1, math.ceil(n / RECORDS_PER_SHARD))


# --- 1. prepare ------------------------------------------------------------------------------------------------------

@app.function(image=image, cpu=2, memory=8192, timeout=1800, volumes=VOLUMES, secrets=SECRETS)
def prepare():
    import random
    import shutil
    from huggingface_hub import hf_hub_download
    from kev.suite import load_split
    vol.reload()
    data = Path(ROOT) / "data"
    for split in ("train", "calibration", "development"):
        dst = data / "jigsaw" / f"{split}.jsonl"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(hf_hub_download("CS230-lol/JigsawToxicity", f"kev/{split}.jsonl", repo_type="dataset"), dst)
    for f in ("ctx.jsonl", "noctx.jsonl", "index.jsonl", "gold.label", "gold.seq.out"):
        dst = data / "conda" / f
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(hf_hub_download("CS230-lol/kev-jigsaw-toxicity-eval", f"conda/data/{f}", repo_type="dataset"), dst)
    dst = data / "v7" / "regression.jsonl"
    if not dst.exists():   # ec2/kev_modal.py::regression_sample(300, seed=0): whole groups of the public development split
        groups = {}
        for r in load_split(SUITE, "development"): groups.setdefault(r["_meta"]["group_id"], []).append(r)
        chosen = random.Random(0).sample(sorted(groups), min(300, len(groups)))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("".join(json.dumps(r) + "\n" for g in chosen for r in groups[g]))
    vol.commit()
    counts = {}
    for p in sorted(data.rglob("*.jsonl")):
        with open(p) as f: counts[str(p.relative_to(data))] = sum(1 for _ in f)
    log(f"data: {counts}")
    return counts


# --- 2. train (same-family controls) ----------------------------------------------------------------------------------

@app.function(image=image, gpu=GPU, cpu=4, memory=(32768, 131072), timeout=4 * 3600, volumes=VOLUMES, secrets=SECRETS)
def train(model):
    """ec2/kev_ec2.py::train's kev.train command with --seed 1 (data, recipe and replay identical to the published runs)."""
    import torch
    from kev.checkpoint import Checkpoint
    vol.reload()
    name, init_from = TRAIN[model]
    out = Path(ROOT) / "train" / name
    if (out / "checkpoint" / "head.pt").exists() and (out / "DONE").exists():
        log(f"{name}: done already"); return str(out)
    import shutil
    shutil.rmtree(out / "checkpoint", ignore_errors=True)   # an earlier failed/preempted attempt: kev.train refuses an existing --out
    init = Checkpoint(init_from)
    meta, args = init.meta, init.meta.extra["args"]
    cfg = {"lr": min(args["lr"], MAX_DELTA_LR), "batch": args["batch"], "accum": args["accum"], "checkpointing": args["checkpointing"],
           "epochs": 1, "seed": 1, "replay": 2000, "p_none_pair": 0.25}
    data = Path(ROOT) / "data" / "jigsaw"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "kev.train", "--data", data / "train.jsonl", "--init_from", init_from, "--out", out / "checkpoint",
           "--device", "cuda", "--dtype", "bf16", "--base", meta.base, "--lora", meta.lora, "--head_dim", meta.head_dim,
           "--lora_targets", args["lora_targets"], "--option_isolation", int(meta.option_isolation),
           "--special_embeddings", int(meta.special_embeddings), "--weights_dtype", meta.weights_dtype,
           "--epochs", cfg["epochs"], "--lr", cfg["lr"], "--batch", cfg["batch"], "--accum", cfg["accum"],
           "--checkpointing", cfg["checkpointing"], "--seed", cfg["seed"], "--p_none_pair", cfg["p_none_pair"],
           "--suite", SUITE, "--replay", cfg["replay"]]
    if meta.base_revision: cmd += ["--base_revision", meta.base_revision]
    (out / "config.json").write_text(json.dumps({"name": name, "init_from": init_from, "base": meta.base, "config": cfg,
                                                 "kev_ref": KEV_REF, "gpu": torch.cuda.get_device_name(0)}, indent=1))
    log(f"{name}: {' '.join(map(str, cmd))}")
    with open(out / "train.log", "w") as f:
        rc = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT).returncode
    vol.commit()
    if rc: raise RuntimeError(f"{name}: kev.train exited {rc}; see {out / 'train.log'}")
    (out / "DONE").write_text("ok\n"); vol.commit()
    return str(out)


# --- 3. extract -------------------------------------------------------------------------------------------------------

@app.function(image=image, cpu=4, memory=16384, timeout=3600, volumes=VOLUMES, secrets=SECRETS)
def warm(model):
    """Download a checkpoint and its base into the shared HF cache once, before many GPU containers read them."""
    from huggingface_hub import snapshot_download
    from kev.checkpoint import Checkpoint
    from kev.model import load_tokenizer
    hf_cache.reload()
    ck = Checkpoint(MODELS[model] if model in MODELS else model)
    snapshot_download(ck.meta.base, revision=ck.meta.base_revision, ignore_patterns=["original/*", "*.pth", "*.bin", "*.gguf", "*.onnx"])
    load_tokenizer(ck.meta.base, revision=ck.meta.base_revision)
    hf_cache.commit()
    log(f"warm {model}: {ck.path} on {ck.meta.base}")
    return str(ck.path)


# --- 3b. extract -------------------------------------------------------------------------------------------------------

@app.function(image=image, gpu=GPU, cpu=4, memory=(32768, 98304), timeout=6 * 3600, volumes=VOLUMES, secrets=SECRETS)
def extract_shard(model, split, i, n):
    import torch
    from extract import extract, head_state
    from kev.checkpoint import LoadOptions
    from kev.predictors import LocalPredictor
    vol.reload()
    out = shard_path(model, split, i, n)
    if out.exists():
        return {"model": model, "split": split, "shard": i, "skipped": "exists"}
    records = split_records(split)
    lo, hi = len(records) * i // n, len(records) * (i + 1) // n
    records = records[lo:hi]
    predictor = LocalPredictor(MODELS[model], "cuda", LoadOptions(temperature=1.0))
    trimmed = 0
    if split.startswith("conda/"):
        import conda_utils as cu
        trimmed = cu.trim(records, predictor.tok)   # kev_conda_eval.trim with this model's tokenizer, as published
    head = Path(ROOT) / "features" / model / "head.pt"
    if not head.exists():
        head.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**head_state(predictor.model), "checkpoint": MODELS[model], "base": predictor.checkpoint.meta.base}, head)
    log(f"{model} {split} shard {i}/{n}: records {lo}..{hi} on {torch.cuda.get_device_name(0)}; {trimmed} context lines trimmed")
    stats = extract(predictor, records, out, log)
    vol.commit()
    return {"model": model, "split": split, "shard": i, "trimmed": trimmed, **stats}


def jobs_for(models):
    return [(m, s, i, n_shards(s)) for m in models for s in SPLITS for i in range(n_shards(s))]


# --- 4. fit -----------------------------------------------------------------------------------------------------------

@app.function(image=image, cpu=16, memory=(65536, 196608), timeout=8 * 3600, volumes=VOLUMES)
def fit(pairs=None):
    import torch
    torch.set_num_threads(16)
    import fit as F
    from extract import load_split
    vol.reload()
    feat_root = Path(ROOT) / "features"

    def load(model, split):
        paths = sorted((feat_root / model / split).glob("shard-*.pt"))
        expected = n_shards(split)
        if len(paths) != expected:
            raise FileNotFoundError(f"{model} {split}: {len(paths)}/{expected} shards")
        s = load_split(paths)
        if s["parity_max_abs_dlogit"] is not None and s["parity_max_abs_dlogit"] > 0.05:
            raise ValueError(f"{model} {split}: stored features reproduce logits only to {s['parity_max_abs_dlogit']}")
        return F.Feats(s["rows"], s["D"], s["O"], s["K"])

    heads = {m: torch.load(feat_root / m / "head.pt", weights_only=False) for m in MODELS if (feat_root / m / "head.pt").exists()}
    results = {}
    for name in (pairs or PAIRS):
        members = PAIRS[name]
        if not all(m in heads for m in members):
            log(f"{name}: features missing for {members}; skipped"); continue
        try:
            results[name] = F.run_pair(name, members, load, heads, Path(ROOT) / "data" / "conda", Path(ROOT) / "results", log)
        except FileNotFoundError as e:
            log(f"{name}: incomplete features ({e}); skipped"); continue
        vol.commit()
    g = F.gate(results)
    g["pairs_fitted"] = sorted(results)
    (Path(ROOT) / "results" / "gate.json").write_text(json.dumps(g, indent=1))
    vol.commit()
    log(f"gate: {json.dumps(g['main_pair_combiners_with_separated_gain'])}")
    return g


# --- orchestration ----------------------------------------------------------------------------------------------------

@app.function(image=image, cpu=1, memory=2048, timeout=24 * 3600, volumes=VOLUMES)
def orchestrate(skip_controls: bool = False, family: str = ""):
    """family: "" = every model; "qwen" or "llama" = only that family's models (and so only its control pair)."""
    vol.reload()
    log(f"prepare: {prepare.remote()}")
    vol.reload()
    first = ["llama-s0", "qwen4b-s0"]
    controls = [] if skip_controls else ["qwen4b-s1", "llama-s1"]
    if family:
        first = [m for m in first if m.startswith(family)]
        controls = [m for m in controls if m.startswith(family)]
        log(f"family {family}: models {first + controls}")
    for m, path in zip(first + [TRAIN[c][1] for c in controls], list(warm.map(first + [TRAIN[c][1] for c in controls]))):
        log(f"warm {m}: {path}")
    trains = [train.spawn(m) for m in controls]
    jobs = jobs_for(first)
    log(f"extracting {len(jobs)} shards for {first}")
    calls = [extract_shard.spawn(*j) for j in jobs]
    ok_controls = []
    for m, t in zip(controls, trains):
        try: log(f"trained: {t.get()}"); ok_controls.append(m)
        except Exception as e: log(f"FAILED train {m}: {e!r}; its control pair is skipped (rerun to retry)")
    vol.reload()
    jobs2 = jobs_for(ok_controls)
    log(f"extracting {len(jobs2)} shards for {ok_controls}")
    calls += [extract_shard.spawn(*j) for j in jobs2]
    failures = []
    for c, j in zip(calls, jobs + jobs2):
        try: log(f"extracted: {c.get()}")
        except Exception as e: failures.append((j, repr(e))); log(f"FAILED {j}: {e!r}")
    if failures:
        log(f"{len(failures)} shards failed; rerun to resume. Fitting what is complete.")
    vol.reload()
    return fit.remote()


@app.function(image=image, cpu=2, memory=4096, timeout=900)
def run_tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "/code/test_merge.py"], cwd="/code", capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:])
    if r.returncode: raise RuntimeError("tests failed")
    return "ok"


@app.function(image=image, cpu=1, memory=2048, timeout=300, volumes=VOLUMES)
def run_status():
    vol.reload()
    root = Path(ROOT)
    lines = []
    for m in MODELS:
        if m in TRAIN:
            t = root / "train" / TRAIN[m][0]
            lines.append(f"train {m}: {'done' if (t / 'DONE').exists() else ('running/failed' if t.exists() else 'not started')}")
    for m in MODELS:
        for s in SPLITS:
            d = root / "features" / m / s
            have = len(list(d.glob("shard-*.pt"))) if d.exists() else 0
            try: n = n_shards(s)
            except FileNotFoundError: n = "?"
            lines.append(f"features {m:10s} {s:20s} {have}/{n}")
    for p in sorted((root / "results").glob("*")) if (root / "results").exists() else []:
        lines.append(f"result {p.name}")
    return "\n".join(lines)


@app.local_entrypoint()
def main(skip_controls: bool = False, family: str = ""):
    if family not in ("", "qwen", "llama"): raise SystemExit("--family must be qwen or llama")
    print(orchestrate.remote(skip_controls, family))


@app.local_entrypoint()
def selftest():
    print(run_tests.remote())


@app.local_entrypoint()
def status():
    print(run_status.remote())


@app.local_entrypoint()
def refit(pairs: str = ""):
    print(json.dumps(fit.remote(pairs.split(",") if pairs else None), indent=1))
