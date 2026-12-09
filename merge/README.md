# Phase 1: merging Llama-Kev and Qwen-Kev pointer heads

Both backbones stay frozen. We cache what each checkpoint's pointer head reads: one `<decide>` state per question
and one `</opt>` state per option. Then we fit ways of combining the two heads on those cached vectors. Questions and
options line up one-to-one across the two models even though their tokenizers differ, so the two caches pair up.

| Step | What | Trained parameters |
|---|---|---|
| 1a | `z = z_Llama / T_Llama + z_Qwen / T_Qwen`, then one temperature refit | 1 (temperature) |
| 1b | per-question weights on each model's logits (7 Jigsaw questions + a pooled weight for any other question) | 16 |
| 1c | both heads side by side (= one block-diagonal head over `[h_Llama; h_Qwen]`), fine-tuned from the trained heads | ~2 heads |
| 1d | 1c plus rank-32 cross blocks (Llama's `<decide>` state can read Qwen's option states and vice versa), starting at zero | 1c + cross |

Controls:
- **Same-family pairs:** two Qwen-4B seeds, and two Llama-8B seeds. These show whether any two-model ensemble helps as much as the cross-family one.
- **`1c-single`:** one head fine-tuned alone with the same protocol, to separate merging from extra head fitting.
- **`1c-trainfit`:** 1c fitted on the training split, which the backbones already saw (the stacking pitfall).

Everything is fitted on the Jigsaw calibration split. The hyperparameters for 1c and 1d (L2 strength, epochs) come
from grouped 5-fold cross-validation, and their temperatures from out-of-fold logits, so the development split is
never used for fitting. Evaluation covers Jigsaw development, the decision-v7 regression sample and CONDA
(with and without context). Every delta is against the pair member with the lower calibration NLL, with paired
cluster-bootstrap 95% CIs (`kev.metrics.paired_bootstrap`).

## Run

```bash
pip install modal                                   # your Modal profile must be active
modal run merge/merge_modal.py::selftest            # unit tests inside the image (CPU, a few minutes)
modal run --detach merge/merge_modal.py::main       # full run, resumable: rerun to continue
modal run merge/merge_modal.py::status              # which shards and results exist
modal volume get kev-merge results merge/results    # results/<pair>/summary.md, results.json, gate.json
```

Needs the Modal secret `huggingface` (`HF_TOKEN`, with read access to `CS230-lol/Llama-Kev-8B-r4*` and gated
`meta-llama/Llama-3.1-8B`). GPU: `KEV_MERGE_GPU`, default L40S (the GPU of the published runs).

Files: `merge_modal.py` (Modal app), `extract.py` (records each head input while scoring through kev's
`LocalPredictor`, with a logit parity check), `fit.py` (combiners, protocol, metrics, gate), `conda_utils.py`
(CONDA helpers copied from `conda/kev_conda_eval.py`, AST-checked identical by the tests), `test_merge.py`.
