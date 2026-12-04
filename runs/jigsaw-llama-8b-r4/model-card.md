---
base_model: meta-llama/Llama-3.1-8B
base_model_relation: adapter
library_name: peft
tags: [kev, decision-model, typesafe, system-one, calibration]
---

# CS230-lol/Llama-Kev-8B-r4-jigsaw-toxicity

A [Kev](https://github.com/jaredpalmer/kev) decision model fine-tuned from `CS230-lol/Llama-Kev-8B-r4` on 2547 labelled records
for one workload, with a temperature (0.97) fitted on 449 held-out records so the served probabilities
are calibrated by default.

| development (7000 questions) | CS230-lol/Llama-Kev-8B-r4 (calibrated) | this model (calibrated) |
| --- | --- | --- |
| accuracy | 0.740 | 0.845 |
| brier | 0.375 | 0.218 |
| ece | 0.036 | 0.009 |
| coverage at 5% error | 0.02 | 0.64 |

Serve it with the Kev Llama port
([wowctchen/kev@llama-port](https://github.com/wowctchen/kev/tree/llama-port); upstream Kev has no Llama delimiters) (`uv run --extra serve python -m kev.serve --run CS230-lol/Llama-Kev-8B-r4-jigsaw-toxicity`) or the `kev-finetune` skill's Modal
endpoint. Trained with `kev.train --init_from` (LoRA delta + pointer head) at kev commit `15ba532ce66c`; `result.json`,
`training_config.json` and `train.log` are in this repo.

Built with Llama. The adapter derives from `meta-llama/Llama-3.1-8B` and is subject to the Llama 3.1 Community License
(https://www.llama.com/llama3_1/license/); you need access to the gated base weights to load it.
