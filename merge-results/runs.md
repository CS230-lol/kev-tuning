# Launch attempts

1. 2026-12-09 ~03:26 UTC, app ap-8no6hFyXf6hshlbQyxsA5H — FAILED in warm (no GPU work spawned).
   prepare OK: conda ctx/noctx/index 18380 each; jigsaw train 2547, calibration 449, development 1000; v7/regression 417.
   warm OK: CS230-lol/kev-4b-jigsaw-toxicity, jaredpalmer/kev-4b.
   warm 404 (RepositoryNotFoundError): CS230-lol/Llama-Kev-8B-r4-jigsaw-toxicity, CS230-lol/Llama-Kev-8B-r4 —
   HF_TOKEN in the Modal `huggingface` secret cannot read the private CS230-lol repos. Waiting on a new token.

2. 2026-12-09 ~03:46 UTC, app ap-wtt6N7SFkZYTkhezW7Gsk3 — FAILED in warm (no GPU work spawned).
   New HF_TOKEN reads the private CS230-lol repos (no more 404s); Qwen warms OK again.
   warm 403 GatedRepoError on base meta-llama/Llama-3.1-8B (rev d04e592): the token's account (sf-afedorov)
   has not been granted the Llama 3.1 license. Waiting on access approval on huggingface.co.

3. 2026-12-09 04:06–05:40 UTC, app ap-134g9nlBXPhXADO0Hafu5U, `--family qwen` at e197870 — COMPLETED.
   train qwen4b-s1 done 04:45; 212/212 shards extracted, 0 failed; fit wrote control-qwen + gate.json
   (main and control-llama skipped: no Llama features yet).
