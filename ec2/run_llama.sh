#!/usr/bin/env bash
# Llama-Kev-8B-r4: Jigsaw fine-tune -> CONDA eval of the untuned checkpoint -> publish (private) -> CONDA eval of the fine-tune.
# Needs a HF token in ~/.cache/huggingface/token (private CS230-lol repos, gated meta-llama base). Resumable: rerun skips finished steps.
set -eo pipefail
source ~/kev-env/bin/activate && mkdir -p ~/ec2/logs ~/conda/logs
[ "$(git -C /kev rev-parse HEAD)" = 15ba532ce66cc23ff352d4c64739ec45782ba632 ] || { echo "run setup_ec2.sh with the Llama port (KEV_REPO/KEV_REF, see its header)"; exit 1; }
INIT=CS230-lol/Llama-Kev-8B-r4; NAME=jigsaw-llama-8b-r4; REPO=CS230-lol/Llama-Kev-8B-r4-jigsaw-toxicity
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
cd ~/ec2
[ -f runs/$NAME/result.json ] || { rm -rf runs/$NAME; python kev_ec2.py train --data data --name $NAME --init-from $INIT 2>&1 | tee logs/$NAME.log; }
cd ~/conda
python kev_conda_eval.py run --job $INIT:noctx --job $INIT:ctx 2>&1 | tee -a logs/llama-base.log
cd ~/ec2
[ -f runs/$NAME/published ] || { python kev_ec2.py publish --name $NAME --repo $REPO --private 2>&1 | tee logs/$NAME.publish.log && touch runs/$NAME/published; }
cd ~/conda
python kev_conda_eval.py run --job $REPO:noctx --job $REPO:ctx 2>&1 | tee -a logs/llama-tuned.log
python kev_conda_eval.py matrix > logs/matrix.log 2>&1
echo ALL_DONE | tee ~/ec2/logs/status-llama
